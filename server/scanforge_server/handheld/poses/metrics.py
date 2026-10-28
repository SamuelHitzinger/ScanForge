"""Pose metrics for E1 (plan §6): pose error after ONE similarity alignment fitted on the
designated calibration frames only, registration share, and loop consistency (a consistency
check, never reported as accuracy).

Frames. The estimate's object frame O' and the ground-truth object frame O differ by a
similarity x_O' = s R_s x_O + t_s (a back-end can't know the object's origin and orientation,
nor its scale without metric depth). The camera frame is the same physical frame in both, only
measured in the estimate's units: x_C' = s x_C. For a perfect estimate therefore
    R'_i = R_i R_s^T,        t'_i = s t_i - R'_i t_s,
camera centres (object-frame points, C = -R^T t) map like any object point,
C'_i = s R_s C_i + t_s, and an estimated pose is brought into the GT frame by
    R^_i = R'_i R_s,         t^_i = (R'_i t_s + t'_i) / s.
Errors: rotation = angle of R^_i R_i^T; translation = |t^_i - t_i| (the object origin's position
in the camera, i.e. the T_CO translation); centre = camera-centre error in the GT object frame.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contract import PoseResult

MM_PER_UNIT = {"m": 1000.0, "cm": 10.0, "mm": 1.0}
COLLINEAR_RATIO = 1e-2   # 2nd / 1st singular value of the calibration camera centres


@dataclass
class Similarity:
    """x_est = s R x_gt + t: GT object frame -> estimated object frame."""
    s: float
    R: np.ndarray
    t: np.ndarray

    def apply(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return self.s * x @ self.R.T + self.t

    def est_to_gt(self, T_est) -> np.ndarray:
        """Estimated T_C O' -> the same pose expressed against the GT object frame (GT units)."""
        T_est = np.asarray(T_est, dtype=float)
        T = np.eye(4)
        T[:3, :3] = T_est[:3, :3] @ self.R
        T[:3, 3] = (T_est[:3, :3] @ self.t + T_est[:3, 3]) / self.s
        return T

    def gt_to_est(self, T_gt) -> np.ndarray:
        """GT T_CO -> what a perfect estimate in the O' frame would report (inverse of est_to_gt)."""
        T_gt = np.asarray(T_gt, dtype=float)
        T = np.eye(4)
        T[:3, :3] = T_gt[:3, :3] @ self.R.T
        T[:3, 3] = self.s * T_gt[:3, 3] - T[:3, :3] @ self.t
        return T

    def to_dict(self) -> dict:
        return {"scale": float(self.s), "R": self.R.tolist(), "t": self.t.tolist()}


# ----------------------------------------------------------------------------- geometry

def umeyama(src, dst, with_scale: bool = True) -> Similarity:
    """Least-squares similarity dst ~ s R src + t (Umeyama 1991). Needs >= 3 points that are not
    all on one line for a unique rotation (checked by the callers that care)."""
    src = np.asarray(src, dtype=float).reshape(-1, 3)
    dst = np.asarray(dst, dtype=float).reshape(-1, 3)
    if len(src) != len(dst) or len(src) < 3:
        raise ValueError("umeyama needs >= 3 corresponding points")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var_s = (xs ** 2).sum() / len(src)
    if var_s <= 0:
        raise ValueError("umeyama: source points coincide")
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    return Similarity(s, R, mu_d - s * R @ mu_s)


def rotation_angle_deg(R) -> float:
    """Angle of a rotation; atan2 of sine and cosine stays exact near 0 and 180 degrees."""
    R = np.asarray(R, dtype=float)
    s = 0.5 * math.sqrt((R[2, 1] - R[1, 2]) ** 2 + (R[0, 2] - R[2, 0]) ** 2 + (R[1, 0] - R[0, 1]) ** 2)
    return math.degrees(math.atan2(s, (np.trace(R) - 1.0) / 2.0))


def rotation_mean(Rs) -> np.ndarray:
    """Chordal L2 mean of rotations (projection of their sum onto SO(3))."""
    U, _, Vt = np.linalg.svd(np.sum(np.asarray(Rs, dtype=float), axis=0))
    return U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt


def camera_centre(T) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    return -T[:3, :3].T @ T[:3, 3]


def _collinear(C: np.ndarray) -> bool:
    if len(C) < 3:
        return True
    sv = np.linalg.svd(C - C.mean(0), compute_uv=False)
    return sv[0] <= 0 or sv[1] < COLLINEAR_RATIO * sv[0]


def fit_pose_similarity(est_T, gt_T, *, with_scale: bool = True, method: str = "umeyama") -> tuple[Similarity, str]:
    """The GT -> estimate object-frame similarity from corresponding poses (same frames).

    "umeyama": Umeyama on the camera centres (both expressed in their object frames).
    "rotations": R_s = chordal mean of R'_i^T R_i, then s and t_s by least squares on the
    centres with R_s fixed. "umeyama" falls back to "rotations" when the centres lie on a line
    (the rotation about it would be undetermined); the method used is returned."""
    est_T = [np.asarray(T, dtype=float).reshape(4, 4) for T in est_T]
    gt_T = [np.asarray(T, dtype=float).reshape(4, 4) for T in gt_T]
    if len(est_T) != len(gt_T) or not est_T:
        raise ValueError("alignment needs corresponding estimated and GT poses")
    if method not in ("umeyama", "rotations"):
        raise ValueError(f"unknown alignment method {method!r}")
    C_gt = np.array([camera_centre(T) for T in gt_T])
    C_est = np.array([camera_centre(T) for T in est_T])
    if method == "umeyama" and not _collinear(C_gt):
        sim, used = umeyama(C_gt, C_est, with_scale), "umeyama"
    else:
        used = "rotations" if method == "rotations" else "rotations (calibration centres collinear)"
        R = rotation_mean([E[:3, :3].T @ G[:3, :3] for E, G in zip(est_T, gt_T)])
        a = C_gt @ R.T
        da, db = a - a.mean(0), C_est - C_est.mean(0)
        if with_scale:
            spread = float((da ** 2).sum())
            if spread <= 1e-12 * max(1.0, float((a ** 2).sum())):
                raise ValueError("scale is unobservable: the calibration camera centres coincide")
            s = float((da * db).sum() / spread)
        else:
            s = 1.0
        sim = Similarity(s, R, C_est.mean(0) - s * a.mean(0))
    if not sim.s > 0:
        raise ValueError(f"alignment failed (scale {sim.s})")
    return sim, used


# ----------------------------------------------------------------------------- metrics

def largest_component(result: PoseResult) -> int | None:
    """Component with the most valid frames (lowest id on ties); None if nothing registered."""
    counts: dict[int, int] = {}
    for f in result.frames:
        if f.valid and f.component is not None:
            counts[f.component] = counts.get(f.component, 0) + 1
    if not counts:
        return None
    return min(counts, key=lambda c: (-counts[c], c))


def registration_share(result: PoseResult, eval_ids, component: int | None = None) -> float:
    """Share of the evaluation frames registered (valid) in one component, by default the
    largest (plan §6 real gate: >= 90 % in one component)."""
    ids = list(dict.fromkeys(int(i) for i in eval_ids))
    if not ids:
        raise ValueError("no evaluation frames")
    c = largest_component(result) if component is None else component
    poses = result.poses(c) if c is not None else {}
    return sum(1 for i in ids if i in poses) / len(ids)


def _stats(values) -> dict | None:
    v = np.asarray(list(values), dtype=float)
    if not len(v):
        return None
    return {"median": float(np.median(v)), "mean": float(v.mean()), "p90": float(np.percentile(v, 90)),
            "max": float(v.max())}


def _errors(T_hat: np.ndarray, G: np.ndarray, mm: float) -> dict:
    return {"rot_deg": rotation_angle_deg(T_hat[:3, :3] @ G[:3, :3].T),
            "trans_mm": float(np.linalg.norm(T_hat[:3, 3] - G[:3, 3]) * mm),
            "centre_mm": float(np.linalg.norm(camera_centre(T_hat) - camera_centre(G)) * mm)}


def _mat(v) -> np.ndarray:
    return np.asarray(v, dtype=float).reshape(4, 4)


def pose_errors(est: PoseResult, gt_T_CO: dict, calib_ids, eval_ids, component: int | None = None, *,
                gt_units: str = "m", with_scale: bool = True, method: str = "umeyama") -> dict:
    """Per-frame pose errors of one component against ground truth (plan §6 E1 synthetic).

    ONE similarity (GT -> estimated object frame) is fitted on the registered calibration
    frames only and applied unchanged to every evaluation frame; the two sets must not
    overlap. gt_T_CO: {frame id: 4x4 or 16 floats} in gt_units. Unregistered evaluation frames
    are listed with "registered": false and count against the registration share. component:
    default the largest. with_scale=False fits a rigid alignment (metric results)."""
    if gt_units not in MM_PER_UNIT:
        raise ValueError(f"unknown GT units {gt_units!r}")
    mm = MM_PER_UNIT[gt_units]
    gt = {int(k): _mat(v) for k, v in gt_T_CO.items()}
    calib = list(dict.fromkeys(int(i) for i in calib_ids))
    evals = list(dict.fromkeys(int(i) for i in eval_ids))
    if not evals:
        raise ValueError("no evaluation frames")
    overlap = sorted(set(calib) & set(evals))
    if overlap:
        raise ValueError(f"calibration and evaluation frames overlap: {overlap[:10]}")
    missing = [i for i in calib + evals if i not in gt]
    if missing:
        raise ValueError(f"no ground truth for frames {missing[:10]}")
    c = largest_component(est) if component is None else component
    poses = est.poses(c) if c is not None else {}
    used = [i for i in calib if i in poses]
    if not used:
        raise ValueError("no calibration frame is registered in the component")
    sim, how = fit_pose_similarity([poses[i] for i in used], [gt[i] for i in used],
                                   with_scale=with_scale, method=method)

    rows = []
    for i in evals:
        if i not in poses:
            rows.append({"id": i, "registered": False})
            continue
        rows.append({"id": i, "registered": True, **_errors(sim.est_to_gt(poses[i]), gt[i], mm)})
    reg = [r for r in rows if r["registered"]]
    resid = [_errors(sim.est_to_gt(poses[i]), gt[i], mm) for i in used]
    return {
        "component": c,
        "gt_units": gt_units,
        "alignment": {**sim.to_dict(), "method": how, "with_scale": with_scale,
                      "gt_units_per_est_unit": 1.0 / sim.s,
                      "calib_frames": len(used), "calib_requested": len(calib),
                      "residual": {"rot_deg": _stats(r["rot_deg"] for r in resid),
                                   "trans_mm": _stats(r["trans_mm"] for r in resid)}},
        "frames": rows,
        "summary": {"eval_frames": len(evals), "registered": len(reg),
                    "registration_share": len(reg) / len(evals),
                    "rot_deg": _stats(r["rot_deg"] for r in reg),
                    "trans_mm": _stats(r["trans_mm"] for r in reg),
                    "centre_mm": _stats(r["centre_mm"] for r in reg)},
    }


def loop_consistency(result: PoseResult, pairs, component: int | None = None, *,
                     length: float | None = None) -> dict:
    """Loop consistency: a consistency check, NOT accuracy (plan §6).

    pairs: (i, j) or (i, j, T_ji). The result's relative camera motion T_ji^ = T_CjO T_CiO^-1
    (camera i -> camera j) is compared with an independent reference T_ji (two-view geometry,
    depth ICP, ..., in the result's units); no reference means identity, i.e. frames known to
    see the object from the same viewpoint (the start and the end of a closed loop). Reports
    the rotation discrepancy (deg) and the translation discrepancy in result units and
    relative to `length` (default: median distance of the component's camera centres from
    their mean), which keeps unscaled results comparable. Run it on a result before and after
    optimisation to report both."""
    c = largest_component(result) if component is None else component
    poses = result.poses(c) if c is not None else {}
    if length is None and len(poses) >= 2:
        C = np.array([camera_centre(T) for T in poses.values()])
        length = float(np.median(np.linalg.norm(C - C.mean(0), axis=1)))
    rows = []
    for pair in pairs:
        i, j = int(pair[0]), int(pair[1])
        ref = _mat(pair[2]) if len(pair) > 2 and pair[2] is not None else np.eye(4)
        if i not in poses or j not in poses:
            rows.append({"i": i, "j": j, "registered": False})
            continue
        rel = poses[j] @ np.linalg.inv(poses[i])
        D = np.linalg.inv(ref) @ rel
        trans = float(np.linalg.norm(rel[:3, 3] - ref[:3, 3]))
        rows.append({"i": i, "j": j, "registered": True, "rot_deg": rotation_angle_deg(D[:3, :3]),
                     "trans": trans, "trans_rel": trans / length if length else None})
    ok = [r for r in rows if r["registered"]]
    return {
        "name": "loop consistency",
        "note": "agreement between the result and independent relative poses; a consistency check, not accuracy",
        "component": c, "units": result.units, "length": length,
        "pairs": rows,
        "summary": {"pairs": len(rows), "evaluated": len(ok),
                    "rot_deg": _stats(r["rot_deg"] for r in ok),
                    "trans": _stats(r["trans"] for r in ok),
                    "trans_rel": _stats(r["trans_rel"] for r in ok if r["trans_rel"] is not None)},
    }


def read_gt_poses(path: Path) -> dict[int, np.ndarray]:
    """Generator ground truth ``gt/poses.json`` ({"frames": [{"id", "T_CO": [16]}]}) -> {id: 4x4}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(f["id"]): _mat(f["T_CO"]) for f in data["frames"]}
