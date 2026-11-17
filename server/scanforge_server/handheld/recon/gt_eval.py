"""Ground-truth scoring of a reconstruction (synthetic recordings and reference meshes).

Everything is in metres. ``accuracy`` is measured from the estimate to the truth
(is the surface we report real?), ``completeness`` from the truth to the estimate
(did we report the surface that exists?). The two frames are joined by the camera
poses when both sides have them (``pose_gauge``), so a wrong pose cannot hide behind
a mesh fit; an optional rigid ICP on top is reported separately as ``best_fit``.
"""

from __future__ import annotations

import numpy as np
import open3d as o3d

from ..poses.metrics import rotation_angle_deg, umeyama


def sample_surface(vertices, faces, count: int, seed: int = 0) -> np.ndarray:
    """Area-uniform points on a triangle mesh."""
    V = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    if not np.isfinite(area).all() or area.sum() <= 0:
        raise ValueError("Mesh has no surface area")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(F), size=count, p=area / area.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick])


def _scene(vertices, faces):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(faces, np.uint32)))
    return scene


def distance_to_mesh(points, vertices, faces) -> np.ndarray:
    """Unsigned distance from each point to the closest point of the mesh surface."""
    return _scene(vertices, faces).compute_distance(
        o3d.core.Tensor(np.asarray(points, np.float32))).numpy().astype(float)


def _stats(d, thresholds=(0.001, 0.002, 0.005)) -> dict:
    d = np.asarray(d, float)
    out = {"mean_mm": float(d.mean() * 1000), "median_mm": float(np.median(d) * 1000),
           "p90_mm": float(np.percentile(d, 90) * 1000), "p99_mm": float(np.percentile(d, 99) * 1000),
           "max_mm": float(d.max() * 1000)}
    for t in thresholds:
        out[f"within_{t * 1000:g}mm"] = float((d <= t).mean())
    return out


def apply(T, points):
    return np.asarray(points, float) @ np.asarray(T, float)[:3, :3].T + np.asarray(T, float)[:3, 3]


def compare(est_vertices, est_faces, gt_vertices, gt_faces, T_gt_est=None, *, samples: int = 200_000,
            seed: int = 0) -> dict:
    """Accuracy / completeness / F-score of the estimate against the truth.

    ``T_gt_est`` maps estimate coordinates to truth coordinates (identity if None)."""
    V = np.asarray(est_vertices, float) if T_gt_est is None else apply(T_gt_est, est_vertices)
    acc = distance_to_mesh(sample_surface(V, est_faces, samples, seed), gt_vertices, gt_faces)
    gt_samples = sample_surface(gt_vertices, gt_faces, samples, seed + 1)
    comp = distance_to_mesh(gt_samples, V, est_faces)
    out: dict = {"accuracy": _stats(acc), "completeness": _stats(comp)}
    for t in (0.001, 0.002, 0.005):
        p, r = float((acc <= t).mean()), float((comp <= t).mean())
        out[f"fscore_{t * 1000:g}mm"] = 2 * p * r / (p + r) if p + r else 0.0
    out["chamfer_mm"] = float((acc.mean() + comp.mean()) / 2 * 1000)
    e, g = np.ptp(V, axis=0), np.ptp(np.asarray(gt_vertices, float), axis=0)
    out["extent_mm"] = {"estimate": (e * 1000).tolist(), "truth": (g * 1000).tolist()}
    # Where the missing surface is: completeness per octant of the true object about its box centre
    # (a partial turn loses whole sides, which a single median hides).
    centre = (np.min(gt_vertices, axis=0) + np.max(gt_vertices, axis=0)) / 2
    region = ((gt_samples >= centre) * [1, 2, 4]).sum(axis=1)
    out["regional_completeness"] = {str(i): {"samples": int((region == i).sum()), **_stats(comp[region == i])}
                                    for i in range(8) if (region == i).any()}
    return out


def _gauge_points(radius: float = 0.05) -> np.ndarray:
    """A small symmetric point set standing in for the object when no model is given."""
    r = radius
    return np.array([[r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0], [0, 0, r], [0, 0, -r]], float)


def pose_gauge(est_T_CO: dict, gt_T_CO: dict, *, with_scale: bool = False, model_points=None,
               trim: float = 0.9, rounds: int = 3):
    """4x4 estimate-object-frame -> truth-object-frame transform from corresponding poses.

    The fit minimises the displacement of the object's own points over all frames
    (sum over frames i and points p of |T_est_i S p - k T_gt_i p|^2 with S a similarity of
    scale k), not the distance between camera centres: on a small object a camera-centre fit
    turns a little rotation noise into millimetres of fake offset through the long lever arm.
    The worst frames are trimmed so a few wrong poses do not move the gauge.

    ``k`` is the size of the estimate's world relative to truth. With ``with_scale`` False it
    is fixed to 1 (the estimate claims to be metric) and the returned transform is rigid.
    The second return value is always the freely fitted ``k`` (1.2 = everything 20 % too
    large): camera distances carry it, so it is found by a search over k, each step a closed
    rigid fit. Also returns the frame ids used."""
    from scipy.optimize import minimize_scalar

    ids = sorted(set(est_T_CO) & set(gt_T_CO))
    if len(ids) < 3:
        raise ValueError("Need at least 3 corresponding poses for the gauge")
    P = np.asarray(model_points, float) if model_points is not None else _gauge_points()
    if len(P) > 500:
        P = P[np.random.default_rng(0).choice(len(P), 500, replace=False)]
    inverse = {i: np.linalg.inv(np.asarray(est_T_CO[i], float)) for i in ids}
    in_camera = {i: apply(gt_T_CO[i], P) for i in ids}                 # truth points in each true camera

    def targets(i, k):
        """Where frame i's estimate puts the truth points, in the estimate's object frame."""
        return apply(inverse[i], k * in_camera[i])

    def fit(use, k):
        return umeyama(np.tile(k * P, (len(use), 1)), np.concatenate([targets(i, k) for i in use]), False)

    def residual(use, k):
        sim = fit(use, k)
        return float(np.mean([np.linalg.norm(sim.apply(k * P) - targets(i, k), axis=1).mean() for i in use]) / k)

    def trimmed(k):
        use = list(ids)
        for _ in range(rounds):
            sim = fit(use, k)
            err = np.array([np.linalg.norm(sim.apply(k * P) - targets(i, k), axis=1).mean() for i in ids])
            keep = [i for i, e in zip(ids, err) if e <= np.quantile(err, trim)]
            if len(keep) < 3 or set(keep) == set(use):
                break
            use = keep
        return use

    use = trimmed(1.0)
    free = float(minimize_scalar(lambda k: residual(use, k), bounds=(0.3, 3.0), method="bounded",
                                 options={"xatol": 1e-5}).x)
    k = free if with_scale else 1.0
    if with_scale:
        use = trimmed(k)
    sim = fit(use, k)                                                  # estimate = R (k truth) + t
    T = np.eye(4)
    T[:3, :3] = sim.R.T / k
    T[:3, 3] = -(sim.R.T @ sim.t) / k
    return T, free, ids


def pose_errors(est_T_CO: dict, gt_T_CO: dict, T_gt_est, model_points=None) -> dict:
    """Per-frame rotation / translation error of the object pose after the gauge. With
    ``model_points`` (truth frame) also ADD: the mean displacement of the object's own points,
    which is what a pose error does to the surface."""
    rot, trans, add = [], [], []
    A = np.linalg.inv(np.asarray(T_gt_est, float))                    # truth object -> estimate object
    scale = np.cbrt(abs(np.linalg.det(A[:3, :3])))
    for i in sorted(set(est_T_CO) & set(gt_T_CO)):
        E = np.asarray(est_T_CO[i], float) @ A                        # truth object -> camera, via estimate
        E[:3] /= scale                                                # back to truth units
        G = np.asarray(gt_T_CO[i], float)
        rot.append(rotation_angle_deg(E[:3, :3].T @ G[:3, :3]))
        trans.append(float(np.linalg.norm(E[:3, 3] - G[:3, 3])))
        if model_points is not None:
            add.append(float(np.linalg.norm(apply(E, model_points) - apply(G, model_points), axis=1).mean()))
    rot, trans = np.asarray(rot), np.asarray(trans)
    extra = {} if model_points is None else {"add_mm": {
        "median": float(np.median(add) * 1000), "p90": float(np.percentile(add, 90) * 1000),
        "max": float(np.max(add) * 1000)}}
    return {"frames": int(len(rot)), **extra,
            "rotation_deg": {"median": float(np.median(rot)), "p90": float(np.percentile(rot, 90)),
                             "max": float(rot.max())},
            "translation_mm": {"median": float(np.median(trans) * 1000),
                               "p90": float(np.percentile(trans, 90) * 1000), "max": float(trans.max() * 1000)}}


def icp_rigid(src_points, gt_vertices, gt_faces, T0=None, *, iterations: int = 40, trim: float = 0.9):
    """Trimmed point-to-surface rigid ICP of ``src_points`` onto a mesh. Returns the 4x4."""
    scene = _scene(gt_vertices, gt_faces)
    T = np.eye(4) if T0 is None else np.asarray(T0, float).copy()
    P = np.asarray(src_points, float)
    for _ in range(iterations):
        Q = apply(T, P)
        hit = scene.compute_closest_points(o3d.core.Tensor(Q.astype(np.float32)))["points"].numpy().astype(float)
        d = np.linalg.norm(Q - hit, axis=1)
        keep = d <= np.quantile(d, trim)
        a, b = Q[keep], hit[keep]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((b - cb).T @ (a - ca))
        S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = U @ S @ Vt
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = R, cb - R @ ca
        T = step @ T
        if np.linalg.norm(step[:3, 3]) < 1e-7 and rotation_angle_deg(R) < 1e-4:
            break
    return T
