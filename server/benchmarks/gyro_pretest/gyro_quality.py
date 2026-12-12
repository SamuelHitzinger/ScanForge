"""How good are the phone's attitude readings as camera rotations of a standing-object scan?

    python gyro_quality.py --job <job dir> --sfm <result>/sfm/scene [--json out.json]

Reference: the scene's COLMAP solve (whole frames, object and room; its rotations are the best
estimate we have, no exact poses exist for a real recording). Reported:

- time sync: the attitude samples (``motion_sample_timestamp``) are interpolated (slerp) to each
  frame's RGB time plus an offset; the offset that best fits the solve's relative rotations, and
  the error at offset 0 and at the best one;
- camera-to-IMU rotation: one fixed extra rotation of the camera axes beyond ``DEVICE_TO_CAMERA``,
  fitted on relative rotations (hand-eye), its size and what it buys;
- relative rotation error over windows of 0.25 to 30 s (what a soft prior would use);
- absolute rotation error after one global alignment (what fixing the rotations would use),
  with and without a linear heading drift removed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial.transform import Rotation, Slerp

SERVER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER))

from scanforge_server.handheld.recon import attitude as A  # noqa: E402
from scanforge_server.handheld.recon.dataset import Observations  # noqa: E402
from scanforge_server.handheld.recon.sfm import SfmResult  # noqa: E402

WINDOWS = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0)


def attitude_track(obs):
    """(sample times, Rotation of camera->reference per sample, frame id -> RGB time)."""
    axes = A.camera_axes(obs)
    rows = []
    rgb = {}
    for row in obs.manifest["frames"]:
        m = row.get("capture_metadata") or {}
        q, ts, tr = m.get("attitude"), m.get("motion_sample_timestamp"), m.get("t_rgb", row.get("timestamp_s"))
        if tr is not None:
            rgb[int(row["id"])] = float(tr)
        if q is None or ts is None:
            continue
        rows.append((float(ts), A.quaternion_matrix(q) @ axes.T))
    rows.sort(key=lambda r: r[0])
    times = np.array([r[0] for r in rows])
    keep = np.concatenate([[True], np.diff(times) > 1e-6])
    return times[keep], Rotation.from_matrix(np.stack([r[1] for r in rows])[keep]), rgb


def gyro_at(track, rgb, ids, offset):
    times, rots, _ = track
    slerp = Slerp(times, rots)
    t = np.clip(np.array([rgb[i] for i in ids]) + offset, times[0], times[-1])
    return {i: R for i, R in zip(ids, slerp(t).as_matrix())}


def rel_errors(gyro, solve, ids, times, window, X=np.eye(3)):
    """Angle between gyro and solve relative rotations for frame pairs about ``window`` s apart."""
    t = np.array([times[i] for i in ids])
    errs = []
    for a, i in enumerate(ids):
        b = np.searchsorted(t, t[a] + window)
        if b >= len(ids) or abs(t[b] - t[a] - window) > max(0.1, 0.2 * window):
            continue
        j = ids[b]
        rg = X.T @ gyro[i].T @ gyro[j] @ X
        rc = solve[i].T @ solve[j]
        errs.append(A.angle_deg(rg.T @ rc))
    return np.asarray(errs)


def stats(e):
    return None if len(e) == 0 else {"n": int(len(e)), "median": float(np.median(e)), "p90": float(np.percentile(e, 90)),
                                     "max": float(np.max(e))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--sfm", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)

    obs = Observations.open(a.job)
    track = attitude_track(obs)
    rgb = track[2]
    sfm = SfmResult.load(a.sfm / "sfm.npz")
    ids = sorted(i for i in sfm.poses if i in rgb)
    solve = {i: np.asarray(sfm.poses[i], float)[:3, :3].T for i in ids}          # camera -> scene world

    def cost(offset, X=np.eye(3), window=0.25):
        return float(np.median(rel_errors(gyro_at(track, rgb, ids, offset), solve, ids, rgb, window, X)))

    sync = {f"{o * 1000:+.0f}ms": cost(o) for o in (-0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1)}
    best = float(minimize_scalar(cost, bounds=(-0.15, 0.15), method="bounded", options={"xatol": 1e-3}).x)
    gyro = gyro_at(track, rgb, ids, best)

    def he_cost(v):
        X = Rotation.from_rotvec(v).as_matrix()
        return float(np.mean(rel_errors(gyro, solve, ids, rgb, 1.0, X)))
    v = minimize(he_cost, np.zeros(3), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6}).x
    X = Rotation.from_rotvec(v).as_matrix()

    rel = {f"{w:g}s": {"plain": stats(rel_errors(gyro, solve, ids, rgb, w)),
                       "hand_eye": stats(rel_errors(gyro, solve, ids, rgb, w, X))} for w in WINDOWS}

    # absolute: world <- reference alignment W, solve_i ~ W gyro_i X
    G = {i: gyro[i] @ X for i in ids}
    W = A.mean_rotation(np.stack([solve[i] @ G[i].T for i in ids]))
    absolute = np.array([A.angle_deg((W @ G[i]).T @ solve[i]) for i in ids])
    # heading drift: residual rotation about the world's gravity axis, linear in time
    up = W @ np.array([0, 0, 1.0])
    t = np.array([rgb[i] for i in ids]) - rgb[ids[0]]

    def drift_cost(rate):
        D = [Rotation.from_rotvec(up * np.radians(rate * ti)).as_matrix() for ti in t]
        return float(np.median([A.angle_deg((Dk @ W @ G[i]).T @ solve[i]) for Dk, i in zip(D, ids)]))
    rate = float(minimize_scalar(drift_cost, bounds=(-1, 1), method="bounded").x)
    D = [Rotation.from_rotvec(up * np.radians(rate * ti)).as_matrix() for ti in t]
    dedrift = np.array([A.angle_deg((Dk @ W @ G[i]).T @ solve[i]) for Dk, i in zip(D, ids)])
    assoc = [((r.get("capture_metadata") or {}).get("motion_association_error_s")) for r in obs.manifest["frames"]]
    assoc = np.abs(np.array([x for x in assoc if x is not None], float))

    out = {"job": str(a.job), "frames": len(ids), "duration_s": float(t[-1]),
           "motion_association_error_ms": stats(assoc * 1000),
           "sync_median_err_deg_at_0.25s": sync, "best_offset_ms": best * 1000,
           "hand_eye_deg": float(np.degrees(np.linalg.norm(v))), "hand_eye_rotvec": v.tolist(),
           "relative": rel, "absolute_deg": stats(absolute), "heading_drift_deg_per_s": rate,
           "absolute_dedrifted_deg": stats(dedrift)}
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{a.job.name}: {len(ids)} posed frames over {t[-1]:.0f} s; attitude sample vs frame "
          f"{out['motion_association_error_ms']['median']:.1f} ms median")
    print("  sync (median rel. error, 0.25 s):", {k: round(v, 3) for k, v in sync.items()}, f"best {best * 1000:+.0f} ms")
    print(f"  camera-to-IMU extra rotation {out['hand_eye_deg']:.2f} deg")
    for w, r in rel.items():
        print(f"  window {w:>5}: median/p90 {r['plain']['median']:.3f} / {r['plain']['p90']:.3f} deg"
              f"   with hand-eye {r['hand_eye']['median']:.3f} / {r['hand_eye']['p90']:.3f}  (n={r['plain']['n']})")
    print(f"  absolute after one alignment: median/p90/max {out['absolute_deg']['median']:.2f} / "
          f"{out['absolute_deg']['p90']:.2f} / {out['absolute_deg']['max']:.2f} deg; heading drift {rate * 60:.2f} deg/min, "
          f"then {out['absolute_dedrifted_deg']['median']:.2f} / {out['absolute_dedrifted_deg']['p90']:.2f} / "
          f"{out['absolute_dedrifted_deg']['max']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
