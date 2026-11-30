"""Tolerant visual hull of one segment from posed label maps.

Every view votes on every voxel: a voxel that projects onto a pixel of *another* category
(and not onto an occluder / uncertain / unavailable pixel) is evidence of free space. One
wrong mask or pose must not delete real surface, so a voxel is only carved when more than
a tolerated number of views agree. The hull bounds the object from outside; it cannot see
concavities. It is also the cheapest honest pose check: inconsistent poses carve away
volume that single views still show.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .errors import NotReconstructable


@dataclass
class HullView:
    id: int
    K: np.ndarray            # intrinsics of ``labels``
    T_CO: np.ndarray         # object -> camera
    labels: np.ndarray       # uint8 categorical map
    free_space_limit: np.ndarray | None = None  # axial metres; infinity where depth cannot veto a background ray


@dataclass
class Hull:
    origin: np.ndarray       # object coordinates of voxel (0, 0, 0) centre
    voxel: float
    outside: np.ndarray      # [X, Y, Z] views voting free space
    seen: np.ndarray         # [X, Y, Z] views with an opinion (inside the image, not unknown)

    def occupied(self, tolerance: float = 0.03, min_votes: int = 2, min_seen: int = 3) -> np.ndarray:
        """Voxels that at most a tolerated number of views contradict. The tolerance is a share
        of the views with an opinion; the fixed allowance of ``min_votes`` applies only where
        many views look (a voxel seen by three views must not survive two contradictions)."""
        allowed = np.rint(tolerance * self.seen)
        allowed = np.where(self.seen >= 10 * max(1, min_votes), np.maximum(min_votes, allowed), allowed)
        return (self.seen >= min_seen) & (self.outside <= allowed)

    def points(self, mask) -> np.ndarray:
        return self.origin + np.argwhere(mask) * self.voxel

    def mesh(self, tolerance: float = 0.03, min_votes: int = 2, smooth: float = 0.8):
        """(vertices, faces) of the hull surface in object coordinates."""
        from scipy import ndimage
        from skimage import measure

        occ = self.occupied(tolerance, min_votes).astype(np.float32)
        occ = np.pad(occ, 1)
        if smooth > 0:
            occ = ndimage.gaussian_filter(occ, smooth)
        if occ.max() <= 0.5:
            raise NotReconstructable("The views leave no common volume for the segment (empty visual hull)")
        v, f, _, _ = measure.marching_cubes(occ, 0.5)
        return self.origin + (v - 1) * self.voxel, f[:, ::-1].astype(np.int64)


def evidence_maps(labels: np.ndarray, segment: int = 1, margin_px: int = 1):
    """(inside-or-unknown, known) boolean maps of one label image for the chosen segment."""
    inside = labels == segment
    unknown = (labels == 3) | (labels == 255) | ((labels == 2) if segment != 2 else np.zeros_like(inside))
    keep = inside | unknown
    if margin_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin_px + 1,) * 2)
        keep = cv2.dilate(keep.astype(np.uint8), k) > 0
    return keep, ~unknown | inside


def carve(views: list[HullView], lo, hi, *, voxel: float, segment: int = 1, margin_px: int = 1,
          device: str | None = None, chunk: int = 4_000_000) -> Hull:
    """Vote volume over the box [lo, hi] (object coordinates, metres)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    dims = np.maximum(2, np.ceil((hi - lo) / voxel).astype(int) + 1)
    if np.prod(dims.astype(float)) > 6e8:
        raise ValueError("Visual hull grid is too large; increase the voxel size")
    axes = [torch.arange(int(n), device=device, dtype=torch.float32) for n in dims]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3) * voxel
    grid += torch.as_tensor(lo, device=device, dtype=torch.float32)
    outside = torch.zeros(len(grid), dtype=torch.int16, device=device)
    seen = torch.zeros(len(grid), dtype=torch.int16, device=device)
    for view in views:
        keep, known = evidence_maps(view.labels, segment, margin_px)
        h, w = keep.shape
        keep_t = torch.as_tensor(keep, device=device)
        known_t = torch.as_tensor(known, device=device)
        limit = (torch.as_tensor(view.free_space_limit, device=device)
                 if view.free_space_limit is not None else None)
        P = torch.as_tensor(np.asarray(view.K, float) @ np.asarray(view.T_CO, float)[:3], device=device,
                            dtype=torch.float32)
        for s in range(0, len(grid), chunk):
            g = grid[s:s + chunk]
            q = g @ P[:, :3].T + P[:, 3]
            z = q[:, 2]
            u = torch.round(q[:, 0] / z.clamp(min=1e-9)).long()
            v = torch.round(q[:, 1] / z.clamp(min=1e-9)).long()
            inside_image = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            u, v = u.clamp(0, w - 1), v.clamp(0, h - 1)
            opinion = inside_image & known_t[v, u]
            if limit is not None:
                # A background label says nothing about free space behind a
                # nearer measured surface (e.g. a finger crossing the box).
                opinion &= keep_t[v, u] | (z <= limit[v, u])
            seen[s:s + chunk] += opinion.to(torch.int16)
            outside[s:s + chunk] += (opinion & ~keep_t[v, u]).to(torch.int16)
    shape = tuple(int(n) for n in dims)
    return Hull(lo.copy(), float(voxel), outside.reshape(shape).cpu().numpy(), seen.reshape(shape).cpu().numpy())


def silhouette_agreement(rendered: np.ndarray, labels: np.ndarray, segment: int = 1) -> dict:
    """Compare a rendered silhouette with a label map; unknown pixels abstain."""
    inside = labels == segment
    unknown = (labels == 3) | (labels == 255) | ((labels == 2) if segment != 2 else np.zeros_like(inside))
    r, m = rendered & ~unknown, inside & ~unknown
    union = int((r | m).sum())
    return {"iou": float((r & m).sum() / union) if union else float("nan"),
            "excess": float((r & ~m).sum() / max(1, int(r.sum()))),
            "missing": float((m & ~r).sum() / max(1, int(m.sum()))),
            "mask_px": int(m.sum())}
