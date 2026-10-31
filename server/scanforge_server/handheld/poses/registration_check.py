"""Registration consistency of a BundleSDF route result (docs/BUNDLESDF-ROUTE.md).

Every tracked frame's object depth, moved into the object frame by that frame's pose, should
lie on the reconstructed surface. On the first real capture tracking reported success on 99 %
of frames while whole phases were registered 30 mm apart (frames cut by the image border,
put down / picked up); the fused surface was a lumpy average of the two. This check measures
that, so an inconsistent model is reported instead of silently exported.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# A frame agrees with the surface when the median distance of its eroded object depth to the
# mesh is within this bound (device depth noise at 0.2-0.4 m plus the 1-2 mm surface error).
AGREE_MM = 5.0
# Below this fraction of agreeing frames the model is reported as inconsistently registered.
MIN_AGREEING = .8
SAMPLE_FRAMES = 160
POINTS_PER_FRAME = 1500
ERODE_PX = 5


def _cloud(sequence: Path, name: str, K: np.ndarray, T_CO: np.ndarray, rng) -> np.ndarray | None:
    depth = cv2.imread(str(sequence / "depth" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(sequence / "masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    if depth is None or mask is None:
        return None
    mask = cv2.erode((mask > 0).astype(np.uint8), np.ones((2 * ERODE_PX + 1,) * 2, np.uint8)).astype(bool)
    v, u = np.nonzero(mask & (depth > 0))
    if len(v) < 100:
        return None
    pick = rng.choice(len(v), min(POINTS_PER_FRAME, len(v)), replace=False)
    z = depth[v[pick], u[pick]] / 1000.
    cam = np.c_[(u[pick] - K[0, 2]) * z / K[0, 0], (v[pick] - K[1, 2]) * z / K[1, 1], z]
    C_O = np.linalg.inv(T_CO)  # camera -> object
    return cam @ C_O[:3, :3].T + C_O[:3, 3]


def registration_consistency(mesh_path: Path, sequence: Path, poses: dict[int, np.ndarray], K) -> dict:
    """Per sampled frame: median distance (mm) of its object depth to the mesh under its pose.

    ``poses`` maps frame id -> 4x4 object-in-camera pose (metres) in the mesh's gauge. Returns
    the fraction of frames within AGREE_MM, distance quantiles and the longest run of
    disagreeing sampled frames (a registration break shows as a long run, not scattered noise).
    """
    import trimesh
    from scipy.spatial import cKDTree
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    tree = cKDTree(mesh.sample(300000, seed=0))
    K = np.asarray(K, float).reshape(3, 3)
    ids = sorted(poses)
    step = max(1, len(ids) // SAMPLE_FRAMES)
    rng = np.random.default_rng(0)
    rows = []
    for fid in ids[::step]:
        points = _cloud(Path(sequence), f"f_{fid:06d}", K, np.asarray(poses[fid], float), rng)
        if points is not None:
            rows.append((fid, float(np.median(tree.query(points)[0]) * 1000)))
    if not rows:
        return {"status": "unmeasured", "frames_checked": 0}
    d = np.array([r[1] for r in rows])
    agree = d <= AGREE_MM
    run = longest = 0
    start = worst = None
    for (fid, _), ok in zip(rows, agree):
        run = 0 if ok else run + 1
        if run == 1:
            start = fid
        if run > longest:
            longest, worst = run, [start, fid]
    fraction = float(agree.mean())
    return {"status": "consistent" if fraction >= MIN_AGREEING else "inconsistent",
            "frames_checked": len(rows), "agree_mm": AGREE_MM, "agreeing_fraction": round(fraction, 3),
            "median_mm": round(float(np.median(d)), 2), "p90_mm": round(float(np.percentile(d, 90)), 2),
            "longest_disagreeing_run": longest, "longest_disagreeing_span": worst,
            "per_frame_mm": [[fid, round(v, 2)] for fid, v in rows]}
