"""Per-view correction of the phone's depth images against the surface they are fused into.

Why this exists: at the 15-50 cm of a table-top scan the depth sensor's error is mostly one
number per image. Measured on the stationary duck recording (docs/RECONSTRUCTION.md): fused
with the poses as solved, held-out depth images differ from the surface by 9 mm (median),
almost uniformly across each image and with either sign; one depth offset per image brings
that to 3 mm.

Only that one number is estimated. Moving each view rigidly onto the surface instead (six
numbers) fits better still, 1.5 mm, and is wrong: a plain surface says nothing about sliding
along it, the views drifted by 27 mm (median) in the plane, and the features the poses were
solved from then reprojected 94 px off instead of 1.5. The poses stay as the photos gave them.

Method: the fused volume is a signed distance field, and the depth points of a view should
lie at distance zero in it. The offset along the view's own rays that brings them there is
found by Gauss-Newton with robust weights.
"""

from __future__ import annotations

import numpy as np

from .volume import DepthView, Volume


class DistanceField:
    """Trilinear look-up of signed distance (metres) and its gradient in a fused volume."""

    def __init__(self, volume: Volume, min_views: int = 1):
        # Space counts as measured where several views voted: one view alone must not be able to
        # confirm itself through the surface its own depth image put into the volume.
        self.volume = volume
        votes = volume.count if volume.count is not None else (volume.weight > 0)
        self.observed = (votes >= min_views).astype(np.float32)

    @staticmethod
    def _sample(grid: np.ndarray, index: np.ndarray) -> np.ndarray:
        from scipy import ndimage

        return ndimage.map_coordinates(grid, index.T, order=1, mode="constant", cval=0.0)

    def __call__(self, points: np.ndarray):
        """(distance [N], gradient [N, 3], usable [N], measured [N]). A point is measured when all
        voxels around it were; it is usable for fitting when it also lies inside the truncation
        band, where the field has a slope. Outside the band the distance reads as the band's width."""
        v = self.volume
        index = (np.asarray(points, float) - v.origin) / v.voxel
        distance = self._sample(v.tsdf, index) * v.truncation
        gradient = np.stack([(self._sample(v.tsdf, index + step) - self._sample(v.tsdf, index - step))
                             * v.truncation / (2 * v.voxel) for step in np.eye(3)], axis=1)
        offsets = np.array([[0, 0, 0], *np.eye(3), *-np.eye(3)])
        observed = np.min([self._sample(self.observed, index + o) for o in offsets], axis=0) > 0.999
        slope = np.linalg.norm(gradient, axis=1)
        usable = observed & (np.abs(distance) < 0.95 * v.truncation) & (slope > 0.3) & (slope < 3.0)
        return distance, gradient, usable, observed


def view_points(view: DepthView, count: int) -> np.ndarray:
    """An even subsample of the view's trusted depth pixels as points in the camera frame."""
    ys, xs = np.nonzero(view.surface)
    if len(xs) > count:
        pick = np.linspace(0, len(xs) - 1, count).round().astype(int)
        ys, xs = ys[pick], xs[pick]
    z = view.depth[ys, xs].astype(float)
    K = np.asarray(view.K, float)
    return np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], axis=1)


def depth_offset(view: DepthView, field: DistanceField, *, start: float = 0.0, points: int = 4000, iterations: int = 6,
                 sigma: float = 0.003, min_points: int = 200):
    """(offset, residual) or None: the metres to add to the view's depth so that its points lie
    on the surface in ``field``, and the median distance that remains (metres). The residual
    is taken over all of the view's points. Those the offset could not bring into the band,
    and those in space that other views did not measure, count with the band's width: a view
    that only grazes the common surface, or lies mostly behind it, is not a view that lies on
    it. (Neighbouring video frames overlap, so a good view has most of its points on surface
    that several views measured.)

    None when fewer than ``min_points`` of the view's points fall inside the field's band: the
    view does not touch the fused surface, and nothing can be said about its depth."""
    camera = view_points(view, points)
    rays = camera / camera[:, 2:3]                          # a depth change moves a point along its ray
    R, t = np.asarray(view.T_CO, float)[:3, :3], np.asarray(view.T_CO, float)[:3, 3]
    direction = rays @ R                                    # the rays in the scene frame
    offset, residual = float(start), None
    for iteration in range(iterations + 1):
        distance, gradient, usable, measured = field((camera + offset * rays - t) @ R)
        if usable.sum() < min_points:
            return None
        r = distance[usable]
        residual = float(np.median(np.where(measured, np.abs(distance), field.volume.truncation)))
        if iteration == iterations:
            break
        slope = np.einsum("ij,ij->i", gradient[usable], direction[usable])
        weight = np.minimum(1.0, 2 * sigma / np.maximum(np.abs(r), 1e-12))           # Huber
        offset -= float((weight * slope * r).sum() / max(float((weight * slope * slope).sum()), 1e-12))
    return offset, residual


def with_offset(view: DepthView, offset: float) -> DepthView:
    depth = np.where(view.depth > 0, view.depth + offset, 0).astype(np.float32)
    return DepthView(view.id, view.K, view.T_CO, depth, view.surface)
