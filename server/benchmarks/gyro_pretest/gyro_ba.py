"""Gyro rotations in the bundle adjustment of a standing-object scene solve (pre-test).

Runs in the pycolmap environment (tools/da3/venv: pycolmap 4.2.1 + pyceres 2.6):

    python gyro_ba.py --sparse <sfm>/scene/sparse/0 --gyro gyro.json --mpu 0.0537 --out result.json

Starts from COLMAP's solve (best case for every variant: same tracks, positions already right) and asks
what the gyro does to it. All variants use the same bundle adjustment (soft-L1 loss, intrinsics fixed):

- ``colmap_ba``     COLMAP's solve adjusted again: the reference every other variant is compared with.
- ``A_nominal``     rotations replaced by the gyro's (one global alignment, DEVICE_TO_CAMERA only) and held
                    fixed; positions and points adjusted. Variant A.
- ``A_handeye``     the same with one fitted camera-to-IMU rotation (optimistic: fitted on COLMAP's solve).
- ``B_seed_only``   rotations seeded from the gyro (with hand-eye), then a free adjustment without a gyro term.
- ``B_prior``       the same seed, free adjustment plus the gyro's relative rotations over short windows
                    (<= 1 s, sigma 0.2 deg + 0.25 deg/s, Cauchy loss at 3 sigma) as a soft prior. Variant B.
- ``prior_from_colmap`` COLMAP's solve adjusted with the same prior: how far the gyro term pulls it.

Reported per variant: seconds, mean reprojection error, rotation difference to ``colmap_ba`` (median, p90,
max), camera-centre difference after a similarity fit (mm through ``--mpu``), point count.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pycolmap
import pyceres
from scipy.spatial.transform import Rotation


def mean_rotation(Rs):
    u, _, vt = np.linalg.svd(np.sum(Rs, axis=0))
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def load(sparse: Path) -> pycolmap.Reconstruction:
    return pycolmap.Reconstruction(str(sparse))


def frames_by_name(rec):
    out = {}
    for iid, image in rec.images.items():
        out[image.name] = image.frame_id
    return out


def w2c(rec, fid) -> np.ndarray:
    return rec.frame(fid).rig_from_world.rotation.matrix()


def centre(rec, fid) -> np.ndarray:
    T = rec.frame(fid).rig_from_world
    return -T.rotation.matrix().T @ np.asarray(T.translation)


def set_rotation(rec, fid, R_w2c):
    """New rotation, same camera centre."""
    C = centre(rec, fid)
    q = Rotation.from_matrix(R_w2c).as_quat()                    # x, y, z, w (Eigen order)
    frame = rec.frame(fid)
    frame.rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(q), -R_w2c @ C)


def gyro_alignment(rec, names, gyro, fit_hand_eye: bool):
    """W (reference -> world) and X (extra camera rotation) with R_c2w ~ W G X."""
    pairs = [(fid, np.asarray(gyro[n]["R_cam_to_ref"]).reshape(3, 3)) for n, fid in names.items() if n in gyro]
    X = np.eye(3)
    for _ in range(20 if fit_hand_eye else 1):
        W = mean_rotation([w2c(rec, f).T @ (G @ X).T for f, G in pairs])
        if fit_hand_eye:
            X = mean_rotation([(W @ G).T @ w2c(rec, f).T for f, G in pairs])
    return W, X


def quat_matrix(q):
    x, y, z, w = q / np.sqrt(q @ q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def log_map(R):
    c = np.clip((R[0, 0] + R[1, 1] + R[2, 2] - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * (0.5 if th < 1e-8 else th / (2 * np.sin(th)))


class RelativeRotationPrior(pyceres.CostFunction):
    """r = log(Q^T R_i R_j^T) / sigma, R = world->camera from the frames' pose blocks (COLMAP 4: one block of
    7, quaternion x, y, z, w then translation); Q = the gyro's rotation camera j -> camera i. Numeric Jacobian
    on the quaternion part; the translation part is zero."""

    def __init__(self, Q, sigma_rad):
        super().__init__()
        self.Qt = Q.T
        self.s = sigma_rad
        self.set_num_residuals(3)
        self.set_parameter_block_sizes([7, 7])

    def _res(self, qi, qj):
        return log_map(self.Qt @ quat_matrix(qi) @ quat_matrix(qj).T) / self.s

    def Evaluate(self, parameters, residuals, jacobians):
        qi, qj = np.array(parameters[0][:4]), np.array(parameters[1][:4])
        r = self._res(qi, qj)
        residuals[:] = r
        if jacobians is not None:
            eps = 1e-7
            for b, q in enumerate((qi, qj)):
                if jacobians[b] is None:
                    continue
                J = np.zeros((3, 7))
                for k in range(4):
                    d = q.copy()
                    d[k] += eps
                    J[:, k] = ((self._res(d, qj) if b == 0 else self._res(qi, d)) - r) / eps
                jacobians[b][:] = J.ravel()
        return True


def adjust(rec, *, constant_rotation=False, prior=None):
    """One bundle adjustment of ``rec`` in place. ``prior``: list of (fid_i, fid_j, Q, sigma_rad)."""
    options = pycolmap.BundleAdjustmentOptions()
    options.refine_focal_length = False
    options.refine_principal_point = False
    options.refine_extra_params = False
    options.refine_sensor_from_rig = False
    options.constant_rig_from_world_rotation = constant_rotation
    options.print_summary = False
    options.ceres.loss_function_type = pycolmap.LossFunctionType.SOFT_L1
    options.ceres.loss_function_scale = 1.0
    options.ceres.solver_options.max_num_iterations = 100
    if prior:
        options.ceres.solver_options.num_threads = 1     # Python cost functions: threads only fight over the GIL
    config = pycolmap.BundleAdjustmentConfig()
    for iid in rec.reg_image_ids():
        config.add_image(iid)
    config.fix_gauge(pycolmap.BundleAdjustmentGauge.THREE_POINTS)
    adjuster = pycolmap.create_default_ceres_bundle_adjuster(options, config, rec)
    if prior:
        problem = adjuster.problem
        for fi, fj, Q, s in prior:
            qi = rec.frame(fi).rig_from_world.params
            qj = rec.frame(fj).rig_from_world.params
            assert problem.has_parameter_block(qi) and problem.has_parameter_block(qj)
            problem.add_residual_block(RelativeRotationPrior(Q, s), pyceres.CauchyLoss(3.0), [qi, qj])   # gyro glitches
    summary = adjuster.solve()
    return summary


def robust_alignment(A, B, Ra_list):
    """Similarity of camera centres (A -> B) and rotation-only world alignment, each fitted twice: the second
    time without the worst 10 % (a few frames registered at wrong poses must not move the yardstick)."""
    s, R, t = umeyama(A, B)
    d = np.linalg.norm((s * A @ R.T + t) - B, axis=1)
    keep = d <= np.quantile(d, 0.9)
    s, R, t = umeyama(A[keep], B[keep])
    Ra = mean_rotation(Ra_list)
    errs = np.array([angle(M @ Ra.T) for M in Ra_list])
    Ra = mean_rotation([M for M, e in zip(Ra_list, errs) if e <= np.quantile(errs, 0.9)])
    return s, R, t, Ra


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    s = np.trace(np.diag(sig) @ E) / (S ** 2).sum(1).mean()
    return s, R, mu_d - s * R @ mu_s


def reproj(rec) -> float:
    """Mean reprojection error with the point errors recomputed for the current poses."""
    rec.update_point_3d_errors()
    return float(rec.compute_mean_reprojection_error())


def compare(rec, ref, names, mpu):
    common = [f for f in names.values() if rec.exists_frame(f) and ref.exists_frame(f)
              and rec.frame(f).has_pose and ref.frame(f).has_pose]
    A = np.stack([centre(rec, f) for f in common])
    B = np.stack([centre(ref, f) for f in common])
    s, R, t, Ra = robust_alignment(A, B, [w2c(rec, f).T @ w2c(ref, f) for f in common])
    dc = np.linalg.norm((s * A @ R.T + t) - B, axis=1) * mpu * 1000
    rot = np.array([angle((w2c(rec, f) @ Ra) @ w2c(ref, f).T) for f in common])
    return {"frames": len(common), "reproj_px": reproj(rec),
            "points": rec.num_points3D(),
            "rot_deg": {"median": float(np.median(rot)), "p90": float(np.percentile(rot, 90)), "max": float(rot.max())},
            "centre_mm": {"median": float(np.median(dc)), "p90": float(np.percentile(dc, 90)), "max": float(dc.max())}}


def prior_pairs(names, gyro, X, max_dt=1.0, sigma0=0.2, sigma_rate=0.25):
    items = sorted(((gyro[n]["t"], fid, np.asarray(gyro[n]["R_cam_to_ref"]).reshape(3, 3) @ X)
                    for n, fid in names.items() if n in gyro), key=lambda x: x[0])
    out = []
    for a, (ta, fa, Ga) in enumerate(items):
        for tb, fb, Gb in items[a + 1:]:
            dt = tb - ta
            if dt > max_dt:
                break
            out.append((fa, fb, Ga.T @ Gb, np.radians(sigma0 + sigma_rate * dt)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sparse", type=Path, required=True)
    ap.add_argument("--gyro", type=Path, required=True)
    ap.add_argument("--mpu", type=float, required=True, help="metres per solve unit (the pipeline's depth scale)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    gyro = json.loads(a.gyro.read_text(encoding="utf-8"))
    base = load(a.sparse)
    names = {n: f for n, f in frames_by_name(base).items() if base.frame(f).has_pose}

    results = {}

    def run(name, rec, **kw):
        t0 = time.perf_counter()
        adjust(rec, **kw)
        results[name] = {"seconds": round(time.perf_counter() - t0, 1)}
        if name != "colmap_ba":
            model = a.out.parent / "models" / name
            model.mkdir(parents=True, exist_ok=True)
            rec.write_text(str(model))
        print(f"{name} done in {results[name]['seconds']} s", flush=True)
        return rec

    ref = run("colmap_ba", load(a.sparse))
    results["colmap_ba"].update(compare(ref, ref, names, a.mpu))

    for label, fit in (("A_nominal", False), ("A_handeye", True)):
        rec = load(a.sparse)
        W, X = gyro_alignment(rec, names, gyro, fit)
        for n, f in names.items():
            G = np.asarray(gyro[n]["R_cam_to_ref"]).reshape(3, 3)
            set_rotation(rec, f, (W @ G @ X).T)
        results[label + "_before_ba"] = compare(rec, ref, names, a.mpu)
        run(label, rec, constant_rotation=True)
        results[label].update(compare(rec, ref, names, a.mpu), hand_eye_deg=angle(X))

    W, X = gyro_alignment(load(a.sparse), names, gyro, True)
    pairs = prior_pairs(names, gyro, X)
    for label, prior in (("B_seed_only", None), ("B_prior", pairs)):
        rec = load(a.sparse)
        for n, f in names.items():
            G = np.asarray(gyro[n]["R_cam_to_ref"]).reshape(3, 3)
            set_rotation(rec, f, (W @ G @ X).T)
        run(label, rec, prior=prior)
        results[label].update(compare(rec, ref, names, a.mpu))
    rec = run("prior_from_colmap", load(a.sparse), prior=pairs)
    results["prior_from_colmap"].update(compare(rec, ref, names, a.mpu))
    results["_prior_pairs"] = len(pairs)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    for k, v in results.items():
        if isinstance(v, dict) and "rot_deg" in v:
            print(f"{k:<22} {v.get('seconds', '-'):>6} s  reproj {v['reproj_px']:.3f} px  rot med/p90/max "
                  f"{v['rot_deg']['median']:.3f} / {v['rot_deg']['p90']:.3f} / {v['rot_deg']['max']:.2f} deg  centre med/p90 "
                  f"{v['centre_mm']['median']:.2f} / {v['centre_mm']['p90']:.2f} mm  points {v['points']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
