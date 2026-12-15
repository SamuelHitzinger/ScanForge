"""Which parts of a mesh did any view actually see as the chosen segment?

The visual hull keeps every voxel that no view contradicts. Volume that is always hidden
(behind a hand that never lets go, on the side resting on a table) is therefore kept
without anyone having seen it. Here every face collects direct evidence: it is counted
for a view when it is the first surface along a pixel's ray and that pixel carries the
segment's label. Faces without such views are unobserved; they can be removed or
reported, but they are not measured surface.
"""

from __future__ import annotations

import cv2
import numpy as np

from .errors import NotReconstructable
from .hull import HullView
from .render import MeshRenderer


def face_support(vertices, faces, views: list[HullView], segment: int = 1, *, erode_px: int = 1) -> dict:
    """Per-face view counts: ``seen`` at segment pixels, ``occluder`` at occluder pixels,
    ``other`` at pixels of another category (a contradiction)."""
    faces = np.asarray(faces)
    renderer = MeshRenderer(vertices, faces)
    seen = np.zeros(len(faces), np.int32)
    occluder = np.zeros(len(faces), np.int32)
    other = np.zeros(len(faces), np.int32)
    kernel = np.ones((2 * erode_px + 1,) * 2, np.uint8) if erode_px > 0 else None
    for view in views:
        size = view.labels.shape[::-1]
        depth, ids = renderer.depth(view.K, view.T_CO, size, with_ids=True)
        hit = depth > 0
        inside = (view.labels == segment).astype(np.uint8)
        if kernel is not None:
            inside = cv2.erode(inside, kernel)
        for target, mask in ((seen, hit & (inside > 0)), (occluder, hit & (view.labels == 2) & (segment != 2)),
                             (other, hit & (view.labels == 0) & (segment != 0))):
            if mask.any():
                target[np.unique(ids[mask])] += 1
    return {"seen": seen, "occluder": occluder, "other": other}


def supported_faces(vertices, faces, seen: np.ndarray, *, min_views: int = 2, grow: int = 1) -> np.ndarray:
    """Boolean per face. Pixel sampling can miss small faces, so support spreads ``grow``
    rings over vertex neighbours."""
    faces = np.asarray(faces)
    ok = seen >= min_views
    for _ in range(grow):
        vertex = np.zeros(len(vertices), bool)
        vertex[faces[ok].ravel()] = True
        ok = vertex[faces].all(axis=1) | ok
    return ok


def small_unseen(vertices, faces, seen: np.ndarray, max_fraction: float) -> np.ndarray:
    """Unseen faces in connected unseen patches whose area is under ``max_fraction`` of the mesh area: the slits
    between seen faces on steep or self-hiding surface (pixel sampling misses them), not the never-seen underside or
    the grip. Measured 2026-12-15 (quality-20261215): cutting them left 809 / 1,470 open slits on print 01."""
    import trimesh

    faces = np.asarray(faces)
    out = np.zeros(len(faces), bool)
    index = np.flatnonzero(~seen)
    if max_fraction <= 0 or len(index) == 0:
        return out
    whole = trimesh.Trimesh(np.asarray(vertices), faces, process=False)
    part = trimesh.Trimesh(np.asarray(vertices), faces[index], process=False)
    labels = trimesh.graph.connected_component_labels(part.face_adjacency, node_count=len(part.faces))
    area = np.bincount(labels, weights=part.area_faces)
    out[index[(area < max_fraction * whole.area)[labels]]] = True
    return out


def trim(vertices, faces, keep: np.ndarray, *, min_component_fraction: float = 0.02):
    """The mesh restricted to ``keep`` faces, without tiny leftover pieces.
    Returns (vertices, faces, kept face indices into the input)."""
    import trimesh

    faces = np.asarray(faces)
    index = np.flatnonzero(keep)
    mesh = trimesh.Trimesh(np.asarray(vertices), faces[index], process=False)
    if len(index) == 0:
        raise NotReconstructable("No surface of the chosen segment was observed directly")
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    area = np.bincount(labels, weights=mesh.area_faces)
    good = area >= min_component_fraction * area.max()
    index = index[good[labels]]
    used = np.unique(faces[index])
    remap = np.full(len(vertices), -1, np.int64)
    remap[used] = np.arange(len(used))
    return np.asarray(vertices)[used], remap[faces[index]], index
