"""Depth fusion of one segment into a signed-distance volume, bounded by its visual hull.

Each posed depth image votes along its rays: voxels in front of the measured surface are
free, voxels just behind it are solid (projective truncated signed distance, averaged over
views). The depth images are the photo-consistent stereo depths of the RGB views. The
phone's own depth sensor is deliberately not fused: on a small object 20 cm away its error
is several millimetres per pixel and one-sided (it reads far), and every way of fusing it
that was tried cut into the real object (docs/RECONSTRUCTION.md).

Measured depth may only carve the hull, never extend it; and it claims solid space only a
short way behind a measured surface, so the two sides of a thin part do not cancel.

All coordinates are metres in the segment frame. Fields are positive in free space.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .errors import NotReconstructable


@dataclass
class DepthView:
    id: int
    K: np.ndarray            # intrinsics of the depth grid
    T_CO: np.ndarray         # segment -> camera, metres
    depth: np.ndarray        # [h, w] metres, 0 = none
    surface: np.ndarray      # [h, w] bool: depth pixel is trusted surface of the segment


@dataclass
class Volume:
    origin: np.ndarray
    voxel: float
    tsdf: np.ndarray         # [X, Y, Z] mean truncated signed distance / truncation, in [-1, 1]
    weight: np.ndarray       # [X, Y, Z] accumulated weight
    truncation: float
    count: np.ndarray | None = None   # [X, Y, Z] number of views that voted (free or solid)
    near: np.ndarray | None = None    # [X, Y, Z] number of views whose measured surface passes close by

    def grid_shape(self):
        return self.tsdf.shape


def surface_pixels(depth: np.ndarray, labels_depth: np.ndarray, segment: int, *, erode: int = 1,
                   max_jump: float = 0.01) -> np.ndarray:
    """Depth pixels trusted as the segment's surface: inside the eroded label and not on a depth step."""
    inside = (labels_depth == segment).astype(np.uint8)
    if erode > 0:
        inside = cv2.erode(inside, np.ones((2 * erode + 1,) * 2, np.uint8))
    valid = depth > 0
    z = np.where(valid, depth, np.nan)
    pad = np.pad(z, 1, mode="edge")
    neighbours = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
    jump = np.abs(neighbours - z)
    step = np.max(np.where(np.isnan(jump), -np.inf, jump), axis=0)      # -inf: no valid neighbour at all
    return (inside > 0) & valid & np.isfinite(step) & (step <= max_jump)


def integrate(views: list[DepthView], lo, hi, *, voxel: float, truncation: float, device: str | None = None,
              chunk: int = 4_000_000, behind: float | None = None, near_band: float | None = None) -> Volume:
    """Average projective TSDF of all views over the box [lo, hi].

    ``behind`` limits how far behind a measured surface a view still claims solid space
    (default: the truncation). Views weight by the inverse squared depth: a closer view
    resolves depth better. ``near`` counts, per voxel, the views whose measured surface lies
    within ``near_band`` (default 0.8 mm, or 1.5 voxels if that is more): that, not a free-space
    vote, is what makes a surface there measured."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    dims = np.maximum(2, np.ceil((hi - lo) / voxel).astype(int) + 1)
    axes = [torch.arange(int(n), device=device, dtype=torch.float32) for n in dims]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3) * voxel
    grid += torch.as_tensor(lo, device=device, dtype=torch.float32)
    total = torch.zeros(len(grid), device=device)
    weight = torch.zeros(len(grid), device=device)
    count = torch.zeros(len(grid), dtype=torch.int16, device=device)
    near = torch.zeros(len(grid), dtype=torch.int16, device=device)
    near_band = max(1.5 * voxel, 0.0008) if near_band is None else near_band
    behind = truncation if behind is None else behind
    for view in views:
        h, w = view.depth.shape
        depth = torch.as_tensor(np.where(view.surface, view.depth, 0).astype(np.float32), device=device)
        K = torch.as_tensor(np.asarray(view.K, float), device=device, dtype=torch.float32)
        T = torch.as_tensor(np.asarray(view.T_CO, float), device=device, dtype=torch.float32)
        for s in range(0, len(grid), chunk):
            p = grid[s:s + chunk] @ T[:3, :3].T + T[:3, 3]
            z = p[:, 2]
            u = torch.round(p[:, 0] / z.clamp(min=1e-9) * K[0, 0] + K[0, 2]).long()
            v = torch.round(p[:, 1] / z.clamp(min=1e-9) * K[1, 1] + K[1, 2]).long()
            ok = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            d = depth[v.clamp(0, h - 1), u.clamp(0, w - 1)]
            sdf = d - z
            ok &= (d > 0) & (sdf >= -behind)
            wt = torch.where(ok, 1.0 / d.clamp(min=0.05) ** 2, torch.zeros_like(d))
            total[s:s + chunk] += wt * (sdf / truncation).clamp(-1, 1)
            weight[s:s + chunk] += wt
            count[s:s + chunk] += ok.to(torch.int16)
            near[s:s + chunk] += (ok & (sdf.abs() <= near_band)).to(torch.int16)
    shape = tuple(int(n) for n in dims)
    tsdf = torch.where(weight > 0, total / weight.clamp(min=1e-12), torch.ones_like(total))
    return Volume(lo.copy(), float(voxel), tsdf.reshape(shape).cpu().numpy(), weight.reshape(shape).cpu().numpy(),
                  float(truncation), count.reshape(shape).cpu().numpy(), near.reshape(shape).cpu().numpy())


def hull_field(occupied: np.ndarray, voxel: float, truncation: float) -> np.ndarray:
    """Signed distance to the hull boundary / truncation, positive outside, clipped to [-1, 1]."""
    from scipy import ndimage

    outside = ndimage.distance_transform_edt(~occupied) - 0.5
    inside = ndimage.distance_transform_edt(occupied) - 0.5
    return np.clip(np.where(occupied, -inside, outside) * voxel / truncation, -1, 1).astype(np.float32)


def carve_with(volume: Volume, hull_sdf: np.ndarray, *, min_views: int = 3, soften: float = 1.0):
    """The hull field, moved inward where enough views measured a surface inside it.

    Measured depth may only remove volume from the hull, never add to it: the hull is the
    outline evidence, and a measured surface outside it contradicts the masks. The measured
    field takes over only where at least ``min_views`` views voted (fewer move nothing); that
    gate is smoothed over ``soften`` voxels, never upward, so the surface does not step where
    measurements end. Returns (field, confidence in [0, 1])."""
    from scipy import ndimage

    if volume.count is None:
        raise ValueError("The volume has no view counts")
    confidence = (volume.count >= min_views).astype(np.float32)
    if soften > 0:
        confidence = np.minimum(confidence, ndimage.gaussian_filter(confidence, soften))
    carved = np.maximum(volume.tsdf, hull_sdf)
    field = hull_sdf + confidence * (carved - hull_sdf)
    return field.astype(np.float32), confidence


def measured_vertices(volume: Volume, origin, voxel: float, vertices, *, min_views: int = 3) -> np.ndarray:
    """Per vertex: did at least ``min_views`` views measure a surface right here? The count is
    read at the vertex's nearest voxel, so "here" means within the proximity band of
    ``integrate`` plus under one voxel."""
    if volume.near is None:
        raise ValueError("The volume has no surface-proximity counts")
    near = volume.near
    index = np.clip(np.rint((np.asarray(vertices, float) - np.asarray(origin, float)) / voxel).astype(int), 0,
                    np.array(near.shape) - 1)
    return near[index[:, 0], index[:, 1], index[:, 2]] >= min_views


def extract_mesh(field: np.ndarray, origin, voxel: float, *, smooth: float = 0.0, keep_largest: bool = True):
    """(vertices, faces) of the zero level set, outward-facing, in segment coordinates."""
    from scipy import ndimage
    from skimage import measure

    f = np.pad(field, 1, constant_values=1.0)
    if smooth > 0:
        f = ndimage.gaussian_filter(f, smooth)
    if not (f.min() < 0 < f.max()):
        raise NotReconstructable("The fused volume has no surface")
    vertices, faces, _, _ = measure.marching_cubes(f, 0.0)
    vertices = np.asarray(origin, float) + (vertices - 1) * voxel
    faces = faces.astype(np.int64)                      # skimage orients for a field that grows outward
    if keep_largest:
        import trimesh

        parts = trimesh.Trimesh(vertices, faces, process=False).split(only_watertight=False)
        if len(parts) > 1:
            best = max(parts, key=lambda m: m.area)
            vertices, faces = np.asarray(best.vertices), np.asarray(best.faces)
    return vertices, faces
