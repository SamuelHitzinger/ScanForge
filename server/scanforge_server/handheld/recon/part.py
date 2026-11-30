"""A part of an object, selected with a lasso (docs/SCAN-MODES.md, milestone 3; user answers 1 and 2, section 6).

The whole object is tracked, posed, carved and checked as for a tap: its outlines are genuine only for the whole
object, and the lasso's edge is an artificial selection edge, never outline evidence. Only the delivered model is
the part: what of the whole object's model lies inside the lasso's viewing cone from the camera of the frame it was
drawn on. That keeps the part's back and thickness (everything the cone passes through), as the user asked, and cuts
it exactly along the cone (no cap: the cut faces were never seen as surface, and nothing is made up there).

The lasso is committed on the recording's first frame (the seed frame), before the scan; the pose solve uses the
scan's frames only (pre-scan frames are another motion at another focus, sfm.scan_frames). When the drawing frame has
no pose, the loop is moved to the nearest posed frame by the object's own tracked outline (a scale and a shift from
the two frames' object masks), the assumption the phone also makes while it carries the loop with the tracked box. A
transfer whose masks then overlap by less than MIN_TRANSFER_IOU is refused, not guessed.

Several lassos are a union of cones. A lasso that is not convex is split into triangles (ear clipping); the cut is
the union of their convex cones, so a concave outline is followed exactly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .errors import NotReconstructable

MIN_TRANSFER_IOU = 0.75
MAX_TRANSFER_S = 6.0


def requested(obs) -> dict | None:
    """The ``output_regions`` block of the dataset's mask report (output_region.py), or None."""
    manifest = getattr(obs, "manifest", None)
    revision = manifest.get("mask_revision") if isinstance(manifest, dict) else None
    if not isinstance(revision, str) or getattr(obs, "job_dir", None) is None:
        return None
    try:
        report = json.loads((Path(obs.job_dir) / "hh/masks" / revision / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    block = report.get("output_regions") if isinstance(report, dict) else None
    return block if isinstance(block, dict) and block.get("outlines") else None


def transfer(outline: dict, obs, poses: dict) -> dict:
    """The outline on a posed frame: unchanged when its own frame is posed, else moved to the nearest posed frame by
    the object's tracked masks (see the module notes). Adds a ``transfer`` record; NotReconstructable when the masks
    do not support it."""
    fid = int(outline["frame_id"])
    if fid in poses:
        return {**outline, "transfer": None}
    size = tuple(int(v) for v in outline["working_size"])
    times = {f.id: f.t for f in getattr(obs, "frames", [])}
    candidates = sorted(poses, key=lambda i: (abs((times.get(i) or 0) - (times.get(fid) or 0)) if times.get(fid) is not None
                                              else abs(i - fid), i))
    if not candidates:
        raise NotReconstructable("No view was posed, so the lassoed part cannot be located.")
    target = candidates[0]
    dt = abs((times.get(target) or 0) - (times.get(fid) or 0)) if times.get(fid) is not None else None
    from .. import labels as L

    a = obs.labels(fid, size) == L.OBJECT
    b = obs.labels(target, size) == L.OBJECT
    if a.sum() < 50 or b.sum() < 50:
        raise NotReconstructable("The object is not followed on the frame the lasso was drawn on, so the lassoed part "
                                 "cannot be located.")
    ya, xa = np.nonzero(a)
    yb, xb = np.nonzero(b)
    scale = float(np.sqrt(b.sum() / a.sum()))
    ca, cb = np.array([xa.mean(), ya.mean()]), np.array([xb.mean(), yb.mean()])
    moved_x = np.rint(cb[0] + scale * (xa - ca[0])).astype(int)
    moved_y = np.rint(cb[1] + scale * (ya - ca[1])).astype(int)
    inside = (moved_x >= 0) & (moved_x < size[0]) & (moved_y >= 0) & (moved_y < size[1])
    m = np.zeros_like(a)
    m[moved_y[inside], moved_x[inside]] = True
    import cv2

    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    iou = float((m & b).sum() / max(1, (m | b).sum()))
    record = {"from_frame": fid, "to_frame": int(target), "dt_s": dt, "scale": scale,
              "shift_px": (cb - ca).round(2).tolist(), "mask_iou": iou}
    if iou < MIN_TRANSFER_IOU or (dt is not None and dt > MAX_TRANSFER_S):
        raise NotReconstructable(
            f"The lassoed part could not be carried from the frame it was drawn on to a posed view (object outlines "
            f"overlap {iou:.0%} after the move, {dt if dt is not None else float('nan'):.1f} s apart). Hold the "
            "object and the phone still between selecting and the start of the scan.")
    polygon = cb + scale * (np.asarray(outline["polygon_px"], float) - ca)
    return {**outline, "frame_id": int(target), "polygon_px": polygon.tolist(), "transfer": record}


def triangulate(polygon: np.ndarray) -> list[np.ndarray]:
    """Ear clipping of a simple polygon (any orientation): a list of triangles (3 x 2)."""
    pts = [np.asarray(p, float) for p in polygon]
    area = 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))
    if area < 0:
        pts = pts[::-1]
    index = list(range(len(pts)))
    out = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    guard = 0
    while len(index) > 3 and guard < 10 * len(pts) ** 2:
        guard += 1
        for k in range(len(index)):
            i0, i1, i2 = index[k - 1], index[k], index[(k + 1) % len(index)]
            a, b, c = pts[i0], pts[i1], pts[i2]
            if cross(a, b, c) <= 1e-15:
                continue                                  # reflex or degenerate corner
            if any(cross(a, b, pts[j]) >= 0 and cross(b, c, pts[j]) >= 0 and cross(c, a, pts[j]) >= 0
                   for j in index if j not in (i0, i1, i2)):
                continue                                  # another vertex inside: not an ear
            out.append(np.array([a, b, c]))
            index.pop(k)
            break
        else:
            break                                         # no ear (self-intersecting outline): stop
    if len(index) == 3:
        out.append(np.array([pts[i] for i in index]))
    return out


def cone_planes(triangle_px: np.ndarray, K: np.ndarray, T_CO: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Half-spaces (normal, point) in the object frame whose intersection is the viewing cone of an image triangle."""
    K = np.asarray(K, float)
    T = np.asarray(T_CO, float)
    R, t = T[:3, :3], T[:3, 3]
    centre = -R.T @ t
    rays = [R.T @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]) for u, v in triangle_px]
    inside = sum(rays) / 3.0
    planes = []
    for a, b in zip(rays, rays[1:] + rays[:1]):
        n = np.cross(a, b)
        if n @ inside < 0:
            n = -n
        planes.append((n / np.linalg.norm(n), centre))
    forward = R.T @ np.array([0, 0, 1.0])                 # in front of the camera only
    planes.append((forward, centre))
    return planes


def cut(vertices: np.ndarray, faces: np.ndarray, attributes: np.ndarray, outlines: list[dict], poses: dict,
        K_for) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """(vertices, faces, per-vertex attribute rows, report) of the model inside the union of the lassos' cones.

    ``attributes`` is any per-vertex array (support class) carried along; a vertex made on a cut takes the value of
    the cut edge's inside end. ``K_for(size)`` gives the working image's intrinsics."""
    from .surface import clip_half_space

    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, np.int64)
    attributes = np.asarray(attributes)
    pieces, rows = [], []
    for outline in outlines:
        fid = int(outline["frame_id"])
        if fid not in poses:
            raise NotReconstructable("The frame the lasso was drawn on could not be placed among the views, so the "
                                     "selected part cannot be located. Draw it on a frame where the object is in view.")
        K = K_for(tuple(int(v) for v in outline["working_size"]))
        polygon = np.asarray(outline["polygon_px"], float)
        triangles = triangulate(polygon)
        if not triangles:
            raise NotReconstructable("The lasso's outline crosses itself; draw a simple loop round the part.")
        for tri in triangles:
            v, f = vertices, faces
            tags = np.arange(len(vertices))
            for normal, point in cone_planes(tri, K, poses[fid]):
                if not len(f):
                    break
                v, f, tags = _clip_tagged(v, f, tags, normal, point, clip_half_space)
            if len(f):
                pieces.append((v, f))
                rows.append(attributes[tags])
        rows_out = {"id": outline.get("id"), "frame_id": fid, "triangles": len(triangles),
                    "transfer": outline.get("transfer")}
        outline["_report"] = rows_out
    if not pieces:
        raise NotReconstructable("No part of the reconstructed object lies inside the lasso.")
    offset, V, F, A = 0, [], [], []
    for (v, f), a in zip(pieces, rows):
        V.append(v)
        F.append(f + offset)
        A.append(a)
        offset += len(v)
    V, F, A = np.concatenate(V), np.concatenate(F), np.concatenate(A)
    # Pieces of a split outline share their cut edges: weld coincident vertices so the part is one surface, and a
    # face kept by two overlapping cones (several lassos) is kept once.
    key = np.round(V / 1e-7).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    V, A, F_out = V[first], A[first], inverse[F]
    F_out = F_out[(F_out[:, 0] != F_out[:, 1]) & (F_out[:, 1] != F_out[:, 2]) & (F_out[:, 0] != F_out[:, 2])]
    _, keep = np.unique(np.sort(F_out, axis=1), axis=0, return_index=True)
    F_out = F_out[np.sort(keep)]
    report = {"outlines": [o.pop("_report") for o in outlines], "vertices": int(len(V)), "faces": int(len(F_out)),
              "method": "whole object reconstructed and checked; delivered part = model inside the lasso's viewing "
                        "cone from its frame's camera, cut open (no cap)"}
    return V, F_out, A, report


def _clip_tagged(vertices, faces, tags, normal, point, clip):
    """clip_half_space carrying a per-vertex tag (the original vertex index; cut vertices take the inside end's)."""
    s = (vertices - point) @ normal
    v, f = clip(vertices, faces, normal, point)
    # Recover the tags: kept original vertices keep theirs; new ones (on the plane) take their nearest inside vertex.
    inside = s >= 0
    if not len(v):
        return v, f, tags[:0]
    from scipy.spatial import cKDTree

    tree = cKDTree(vertices[inside]) if inside.any() else cKDTree(vertices)
    source = np.flatnonzero(inside) if inside.any() else np.arange(len(vertices))
    _, nearest = tree.query(v)
    return v, f, tags[source[nearest]]
