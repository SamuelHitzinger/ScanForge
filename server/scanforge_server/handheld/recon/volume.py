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

from ...tools import Cancelled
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


def _sample_depth(depth: torch.Tensor, u: torch.Tensor, v: torch.Tensor, *, sampling: str,
                  max_relative_depth_jump: float, max_depth_jump: float) -> torch.Tensor:
    """Sample a sanitized depth image, retaining nearest coverage at edges and holes."""
    h, w = depth.shape
    nearest = depth[torch.round(v).clamp(0, h - 1).long(), torch.round(u).clamp(0, w - 1).long()]
    if sampling == "nearest" or h < 2 or w < 2:
        return nearest

    # The final row/column uses the preceding cell with fraction 1. Never extrapolate
    # a plane outside the rectangle of pixel centres (nearest still covers its border).
    x = u.clamp(0, w - 1)
    y = v.clamp(0, h - 1)
    x0 = x.floor().clamp(max=w - 2).long()
    y0 = y.floor().clamp(max=h - 2).long()
    a, b = depth[y0, x0], depth[y0, x0 + 1]
    c, d = depth[y0 + 1, x0], depth[y0 + 1, x0 + 1]
    low = torch.minimum(torch.minimum(a, b), torch.minimum(c, d))
    high = torch.maximum(torch.maximum(a, b), torch.maximum(c, d))
    interpolate = ((u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
                   & (low > 0) & ((high - low) <= max_relative_depth_jump * low)
                   & ((high - low) <= max_depth_jump))
    # Scaled inverse depths avoid reciprocals of tiny depths. Replace rejected cells
    # before arithmetic: even a zero-weight corner must never introduce NaN or inf.
    a, b, c, d = [torch.where(interpolate, value, 1.0) for value in (a, b, c, d)]
    low = torch.where(interpolate, low, 1.0)
    fx, fy = x - x0, y - y0
    top = (1 - fx) * (low / a) + fx * (low / b)
    bottom = (1 - fx) * (low / c) + fx * (low / d)
    sampled = low / ((1 - fy) * top + fy * bottom)
    return torch.where(interpolate & torch.isfinite(sampled), sampled, nearest)


def integrate(views: list[DepthView], lo, hi, *, voxel: float, truncation: float, device: str | None = None,
              chunk: int = 4_000_000, behind: float | None = None, near_band: float | None = None,
              sampling: str = "inverse_depth", max_relative_depth_jump: float = 0.02, cancel=None) -> Volume:
    """Average projective TSDF of all views over the box [lo, hi].

    ``behind`` limits how far behind a measured surface a view still claims solid space
    (default: the truncation). Views weight by the inverse squared depth: a closer view
    resolves depth better. ``near`` counts, per voxel, the views whose measured surface lies
    within ``near_band`` (default 0.8 mm, or 1.5 voxels if that is more): that, not a free-space
    vote, is what makes a surface there measured.

    ``sampling="inverse_depth"`` interpolates inverse axial depth (exact on a plane)
    only between four trusted samples whose spread is at most
    ``max_relative_depth_jump`` times their minimum depth and at most the TSDF
    truncation in metres. Holes, larger steps and image borders retain nearest-pixel
    sampling. ``sampling="nearest"`` disables interpolation.
    """
    if sampling not in ("inverse_depth", "nearest"):
        raise ValueError("sampling must be 'inverse_depth' or 'nearest'")
    if not np.isfinite(max_relative_depth_jump) or max_relative_depth_jump < 0:
        raise ValueError("max_relative_depth_jump must be finite and nonnegative")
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
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        h, w = view.depth.shape
        with np.errstate(over="ignore", invalid="ignore"):
            raw_depth = np.asarray(view.depth, dtype=np.float32)
            camera_K = np.asarray(view.K, dtype=np.float32)
            camera_T = np.asarray(view.T_CO, dtype=np.float32)
        trusted = np.asarray(view.surface, dtype=bool) & np.isfinite(raw_depth) & (raw_depth > 0)
        depth = torch.as_tensor(np.where(trusted, raw_depth, 0), device=device)
        if not np.isfinite(camera_K).all() or not np.isfinite(camera_T).all():
            continue
        K = torch.as_tensor(camera_K, device=device)
        T = torch.as_tensor(camera_T, device=device)
        for s in range(0, len(grid), chunk):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            p = grid[s:s + chunk] @ T[:3, :3].T + T[:3, 3]
            projectable = torch.isfinite(p).all(dim=1) & (p[:, 2] > 1e-6)
            p = torch.where(projectable[:, None], p, 0.0)
            z = p[:, 2]
            denominator = torch.where(projectable, z, 1.0)
            u = p[:, 0] / denominator * K[0, 0] + K[0, 2]
            v = p[:, 1] / denominator * K[1, 1] + K[1, 2]
            projectable &= torch.isfinite(u) & torch.isfinite(v)
            u, v = torch.where(projectable, u, 0.0), torch.where(projectable, v, 0.0)
            rounded_u, rounded_v = torch.round(u), torch.round(v)
            ok = projectable & (rounded_u >= 0) & (rounded_u < w) & (rounded_v >= 0) & (rounded_v < h)
            d = _sample_depth(depth, u, v, sampling=sampling, max_relative_depth_jump=max_relative_depth_jump,
                              max_depth_jump=truncation)
            sdf = d - z
            ok &= (d > 0) & (sdf >= -behind)
            wt = torch.where(ok, 1.0 / d.clamp(min=0.05) ** 2, torch.zeros_like(d))
            signed = torch.where(ok, sdf, 0.0)
            total[s:s + chunk] += wt * (signed / truncation).clamp(-1, 1)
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


def _splat(points_c: np.ndarray, K, shape) -> np.ndarray:
    """Pixels covered by voxel centres in camera coordinates, dilated 3x3 so a voxel splat has no holes."""
    from scipy import ndimage

    h, w = shape
    mask = np.zeros(shape, bool)
    z = points_c[:, 2]
    front = z > 1e-6
    if front.any():
        u = np.round(points_c[front, 0] / z[front] * K[0, 0] + K[0, 2]).astype(np.int64)
        v = np.round(points_c[front, 1] / z[front] * K[1, 1] + K[1, 2]).astype(np.int64)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        mask[v[ok], u[ok]] = True
    return ndimage.binary_dilation(mask, np.ones((3, 3), bool))


def keep_outline(field: np.ndarray, hull_sdf: np.ndarray, origin, voxel: float, views, segment: int = 1, *,
                 passes: int = 3, cancel=None):
    """Undo stereo carving where it takes the object out of a view's outline.

    Stereo may remove hull voxels, but a removed voxel that projects onto a pixel of a view's
    object label which the hull covered and the carved shape no longer covers is put back
    (hull field there). A true concavity keeps its rim in every view, so it stays carved;
    erosion of the outline by view-consistent stereo errors (measured on a dark standing duck:
    a group of farther views read 2-3 mm too deep between the solve's points, lowering the head
    by 6.6 mm) is undone where it happens instead of every stereo measurement being dropped.
    Coverage is compared hull vs carved with the same voxel splat, so splat holes cancel; a
    solid's outline is its shell's, so only shell voxels are projected (and the removed ones,
    to find what to put back). Surfaces moved by less than a voxel are not seen here; the
    outline guard afterwards still judges the mesh. ``views`` are hull views (K, T_CO,
    labels). Returns (field, stats)."""
    from scipy import ndimage

    occupied = hull_sdf < 0
    field = field.copy()
    removed_before = int((occupied & (field >= 0)).sum())
    origin = np.asarray(origin, float)

    def shell(solid):
        return np.argwhere(solid & ~ndimage.binary_erosion(solid))

    def camera(index, T):
        return (index * voxel + origin) @ T[:3, :3].T + T[:3, 3]

    hull_shell = shell(occupied)
    hull_cover = {}
    lost_first, passes_run = None, 0
    for _ in range(passes):
        passes_run += 1
        solid = occupied & (field < 0)
        gone = np.argwhere(occupied & ~solid)
        if not len(gone):
            lost_first = 0 if lost_first is None else lost_first
            break
        carved_shell = shell(solid)
        back = np.zeros(len(gone), bool)
        lost_total = 0
        for view in views:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            K, T = np.asarray(view.K, float), np.asarray(view.T_CO, float)
            mask = view.labels == segment
            if view.id not in hull_cover:
                hull_cover[view.id] = _splat(camera(hull_shell, T), K, mask.shape)
            lost = hull_cover[view.id] & mask & ~_splat(camera(carved_shell, T), K, mask.shape)
            count = int(lost.sum())
            lost_total += count
            if not count:
                continue
            lost = ndimage.binary_dilation(lost, np.ones((3, 3), bool))
            p = camera(gone, T)
            z = p[:, 2]
            front = z > 1e-6
            u = np.full(len(gone), -1, np.int64)
            v = np.full(len(gone), -1, np.int64)
            u[front] = np.round(p[front, 0] / z[front] * K[0, 0] + K[0, 2]).astype(np.int64)
            v[front] = np.round(p[front, 1] / z[front] * K[1, 1] + K[1, 2]).astype(np.int64)
            ok = front & (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
            back[np.flatnonzero(ok)[lost[v[ok], u[ok]]]] = True
        if lost_first is None:
            lost_first = lost_total
        if not back.any():
            break
        r = gone[back]
        field[r[:, 0], r[:, 1], r[:, 2]] = np.minimum(hull_sdf[r[:, 0], r[:, 1], r[:, 2]], -1e-3)
    removed_after = int((occupied & (field >= 0)).sum())
    hull_voxels = int(occupied.sum())
    return field, {"removed_share_before": removed_before / max(1, hull_voxels),
                   "removed_share_after": removed_after / max(1, hull_voxels),
                   "restored_share": (1 - removed_after / removed_before) if removed_before else 0.0,
                   "outline_pixels_lost_before": int(lost_first or 0), "passes": passes_run, "views": len(views)}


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
