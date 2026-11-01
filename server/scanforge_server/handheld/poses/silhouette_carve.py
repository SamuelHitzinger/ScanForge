"""Silhouette carving of the BundleSDF route mesh (docs/BUNDLESDF-ROUTE.md, "Silhouette carving").

Upstream's global refinement tells the neural SDF that space is empty only along rays within
~30 px of the object mask, and only on keyframes (17 on a 4.8 s slice). Elsewhere the SDF may close
space anywhere, and the support filters keep any surface near object depth. On a real slice 36 % of
the product surface lay where the tracked views saw through it (radiating sheets).

A surface point is CONTRADICTED by a view when it projects onto a pixel that:
- is not object, not excluded (hand / uncertain / no depth), and lies >= boundary_px from the
  object mask (pose and segmentation uncertainty);
- shows valid depth clearly BEHIND the point (missing depth is unknown, never empty).

It is SUPPORTED when it projects onto the object with depth matching it. Votes are pooled per
viewpoint group (viewing directions within group_deg), so one segmentation error repeated over
neighbouring frames counts once.

A point is carvable when >= min_empty_groups groups contradict it, two of its contradicting views
are >= group_deg apart (group labels alone could put two views 2 deg apart in different groups),
and more groups contradict than support it. Viewing directions are measured from the points'
centre, not the coordinate origin (gauge-invariant). A face is removed only when all its
corners and its centre are carvable (ambiguity keeps surface).

Views: a heuristic rejection gate (Kutulakos & Seitz 2000 assume known viewpoints): a tracked
frame carves only if the median distance of its own object depth to the mesh under its pose is
<= view_agree_mm. That rejects frames registered to another phase; it cannot prove a view is
right (a laterally shifted view of a broad surface can pass). Surface inside the visual hull is
not touched: silhouettes cannot decide it (Laurentini 1994).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CARVE_DEFAULTS = {
    "boundary_px": 8,                     # no vote within this many pixels of the object mask
    "margin_mm": 10.0, "margin_rel": .03,  # background must lie this far behind the point
    "support_mm": 5.0, "support_rel": .02,  # object depth within this of the point supports it
    "group_deg": 15.0,                    # viewpoint group size (viewing direction in the object frame)
    "min_empty_groups": 2,
    "view_agree_mm": 3.0,                 # a view carves only if its object depth fits the mesh this well
    "max_removed_fraction": .6,           # of the support-clipped product; above it the carve is not applied
}


def _read(sequence: Path, folder: str, name: str):
    image = cv2.imread(str(sequence / folder / f"{name}.png"), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"silhouette carve: missing {folder}/{name}.png")
    return image if image.ndim == 2 else image[..., 0]


def select_views(mesh_path: Path, sequence: Path, poses: dict, K, params: dict | None = None):
    """(accepted {fid: T_CO}, report): frames whose eroded object depth lies within view_agree_mm
    (median) of the mesh under their pose."""
    import trimesh
    from scipy.spatial import cKDTree
    from .registration_check import _cloud
    p = {**CARVE_DEFAULTS, **(params or {})}
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    tree = cKDTree(mesh.sample(200000, seed=0))
    K = np.asarray(K, float).reshape(3, 3)
    rng = np.random.default_rng(0)
    accepted, rejected, unmeasured = {}, [], 0
    for fid in sorted(poses):
        points = _cloud(Path(sequence), f"f_{int(fid):06d}", K, np.asarray(poses[fid], float), rng)
        if points is None:
            unmeasured += 1
            continue
        if np.median(tree.query(points)[0]) * 1000 <= p["view_agree_mm"]:
            accepted[fid] = np.asarray(poses[fid], float)
        else:
            rejected.append(int(fid))
    return accepted, {"views_offered": len(poses), "views_used": len(accepted), "views_rejected": len(rejected),
                      "views_unmeasured": unmeasured, "rejected_sample": rejected[:50]}


def _directions(views: dict, centre):
    """Unit viewing directions (object frame): from ``centre`` to each camera centre."""
    out = {}
    for fid, T in views.items():
        c = -T[:3, :3].T @ T[:3, 3] - centre
        out[fid] = c / (np.linalg.norm(c) or 1.)
    return out


def _groups(views: dict, deg: float, centre):
    """Greedy viewpoint groups: viewing directions within ``deg`` of a seed."""
    ids = sorted(views)
    direction = _directions(views, centre)
    dirs = np.array([direction[fid] for fid in ids]) if ids else np.zeros((0, 3))
    group = np.full(len(ids), -1)
    cos = np.cos(np.radians(deg))
    for i in range(len(ids)):
        if group[i] < 0:
            group[(group < 0) & (dirs @ dirs[i] >= cos)] = group.max() + 1
    return dict(zip(ids, group.tolist())), int(group.max() + 1) if len(ids) else 0


def point_states(points, sequence: Path, views: dict, K, params: dict | None = None, centre=None):
    """Per point: (contradicting groups, supporting groups, number of groups, separated) over
    ``views`` {fid: T_CO}; separated: two contradicting views >= group_deg apart (checked against
    each point's first contradicting view: conservative, it can miss a pair, never invent one)."""
    p = {**CARVE_DEFAULTS, **(params or {})}
    K = np.asarray(K, float).reshape(3, 3)
    points = np.asarray(points, float).reshape(-1, 3)
    if centre is None:
        centre = (points.min(0) + points.max(0)) / 2 if len(points) else np.zeros(3)
    group_of, n_groups = _groups(views, p["group_deg"], centre)
    direction = _directions(views, centre)
    cos_sep = np.cos(np.radians(p["group_deg"]))
    first = np.full((len(points), 3), np.nan)
    separated = np.zeros(len(points), bool)
    empty = np.zeros((n_groups, len(points)), bool)
    seen = np.zeros((n_groups, len(points)), bool)
    for fid, T in views.items():
        name = f"f_{int(fid):06d}"
        mask = _read(sequence, "masks", name) > 0
        excluded = (_read(sequence, "occluders", name) > 0) | (_read(sequence, "unavailable", name) > 0)
        depth = _read(sequence, "depth", name).astype(float) / 1000
        far = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) >= p["boundary_px"]
        H, W = mask.shape
        X = points @ T[:3, :3].T + T[:3, 3]
        z = X[:, 2]
        front = z > 1e-3
        safe = np.where(front, z, 1.)
        u = np.round(K[0, 0] * X[:, 0] / safe + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * X[:, 1] / safe + K[1, 2]).astype(int)
        i = np.nonzero(front & (u >= 0) & (u < W) & (v >= 0) & (v < H))[0]
        uu, vv, zi = u[i], v[i], z[i]
        d = depth[vv, uu]
        valid = d > 0
        g = group_of[fid]
        hit = valid & ~mask[vv, uu] & ~excluded[vv, uu] & far[vv, uu] & (
            d > zi + np.maximum(p["margin_mm"] / 1000, p["margin_rel"] * zi))
        empty[g, i] |= hit
        j = i[hit]
        fresh = np.isnan(first[j, 0])
        first[j[fresh]] = direction[fid]
        separated[j[~fresh]] |= first[j[~fresh]] @ direction[fid] <= cos_sep
        seen[g, i] |= valid & mask[vv, uu] & (np.abs(d - zi) <= np.maximum(p["support_mm"] / 1000, p["support_rel"] * zi))
    return empty.sum(0), seen.sum(0), n_groups, separated


def carve_faces(vertices, faces, sequence: Path, views: dict, K, params: dict | None = None):
    """(remove bool per face, report). A face goes when all its corners and its centre are carvable."""
    p = {**CARVE_DEFAULTS, **(params or {})}
    vertices = np.asarray(vertices, float)
    centres = np.array([vertices[f].mean(0) for f in faces]) if faces else np.zeros((0, 3))
    empty, seen, n_groups, separated = point_states(np.vstack([vertices, centres]), sequence, views, K, p)
    carvable = (empty >= p["min_empty_groups"]) & separated & (empty > seen)
    corner, centre = carvable[:len(vertices)], carvable[len(vertices):]
    remove = np.array([centre[k] and corner[f].all() for k, f in enumerate(faces)], bool)
    return remove, {"viewpoint_groups": n_groups, "faces_carved": int(remove.sum())}


def carve(mesh_path: Path, sequence: Path, poses: dict, K, params: dict | None = None):
    """(remove bool per OBJ face or None, report) for the OBJ at ``mesh_path`` (faces in file order).
    The share of the PRODUCT it removes, and whether it is applied, is decided by
    surface_support.clip_unsupported (it knows the support-clipped baseline)."""
    from .surface_support import _face_areas, read_obj_faces
    p = {**CARVE_DEFAULTS, **(params or {})}
    views, report = select_views(mesh_path, sequence, poses, K, p)
    report["params"] = p
    vertices, faces = read_obj_faces(mesh_path)
    if len(views) < 2:
        return None, {**report, "status": "too_few_views"}
    remove, more = carve_faces(vertices, faces, Path(sequence), views, K, p)
    area = _face_areas(vertices, faces)
    fraction = float(area[remove].sum() / (area.sum() or 1.))
    report.update(more, carvable_area_fraction_of_mesh=round(fraction, 4))
    return remove, {**report, "status": "computed"}
