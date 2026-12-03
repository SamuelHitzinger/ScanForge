"""Depth and silhouette rendering of a triangle mesh by CPU ray casting (Open3D).

Used for evaluation and view-consistency checks, not for display. A pose ``T_CO`` maps
object coordinates to the camera (OpenCV axes); ``K`` belongs to ``size`` = (w, h).
"""

from __future__ import annotations

import numpy as np
import open3d as o3d


class MeshRenderer:
    def __init__(self, vertices, faces):
        self.vertices = np.asarray(vertices, np.float64).reshape(-1, 3)
        used = np.unique(np.asarray(faces, np.int64).ravel()) if len(faces) else np.zeros(0, np.int64)
        # Only vertices of a face bound what a ray can hit; Open3D intersects them as float32, so the box does too.
        self.used = self.vertices.astype(np.float32).astype(np.float64)[used]
        self._corners = None
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)),
                                 o3d.core.Tensor(np.asarray(faces, np.uint32)))

    def _window(self, K, T, w, h):
        """(x0, y0, x1, y1): the pixels whose rays can hit the mesh. A triangle in front of the camera projects inside
        the box of its corners' projections, so no pixel centre outside the box of all used vertices can hit; 1 px of
        margin covers rounding. The whole image when a vertex is behind or on the camera plane (the box would not
        bound anything) or the mesh is empty. Only the vertices of the used vertices' convex hull are projected: depth is
        linear and u, v are linear-fractional in the point, so their extremes over the hull lie at its vertices. Rays
        start at a float32 camera centre: where that rounding could move the box by half a pixel (coordinates far
        from the origin, a surface very close to the camera) the whole image is cast instead."""
        if not len(self.used):
            return 0, 0, 0, 0
        if self._corners is None:
            self._corners = self.used
            if len(self.used) > 64:
                from scipy.spatial import ConvexHull, QhullError
                try:
                    self._corners = self.used[ConvexHull(self.used).vertices]
                except (QhullError, ValueError):                 # flat or degenerate: every used vertex
                    pass
        cam = self._corners @ T[:3, :3].T + T[:3, 3]
        near = cam[:, 2].min()
        if not near > 1e-6:                                             # also NaN
            return 0, 0, w, h
        origin = -T[:3, :3].T @ T[:3, 3]
        rounding = 4 * (np.spacing(np.float32(np.abs(origin).max())) + np.spacing(np.float32(np.abs(self._corners).max())))
        if rounding * max(abs(K[0, 0]), abs(K[1, 1])) / near > 0.5:
            return 0, 0, w, h
        uv = cam[:, :2] / cam[:, 2:3] @ K[:2, :2].T + K[:2, 2]
        if not np.isfinite(uv).all():
            return 0, 0, w, h
        lo = np.clip(np.floor(uv.min(axis=0)) - 1, 0, [w, h])           # clipped as floats, then cast: no overflow
        hi = np.clip(np.ceil(uv.max(axis=0)) + 2, 0, [w, h])
        return int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])

    def depth(self, K, T_CO, size, *, with_ids: bool = False):
        """Axial depth image [h, w] in the mesh's units; 0 where no surface is hit. Only the rays that can hit are
        cast (``_window``); each is the same ray as in a whole-image cast, so the result is identical."""
        w, h = int(size[0]), int(size[1])
        K = np.asarray(K, float).reshape(3, 3)
        T = np.asarray(T_CO, float).reshape(4, 4)
        z = np.zeros((h, w), np.float32)
        ids = np.full((h, w), np.iinfo(np.uint32).max, np.uint32) if with_ids else None
        x0, y0, x1, y1 = self._window(K, T, w, h)
        if x1 > x0 and y1 > y0:
            xs, ys = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
            d_cam = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], axis=1) @ np.linalg.inv(K).T
            R, t = T[:3, :3], T[:3, 3]
            origin = -R.T @ t
            d_obj = d_cam @ R                                    # row-vector form of R^T d
            rays = np.concatenate([np.broadcast_to(origin, d_obj.shape), d_obj], axis=1).astype(np.float32)
            hit = self.scene.cast_rays(o3d.core.Tensor(rays))
            part = hit["t_hit"].numpy().reshape(y1 - y0, x1 - x0)   # ray parameter == axial depth (d_cam z is 1)
            z[y0:y1, x0:x1] = np.where(np.isfinite(part), part, 0)
            if with_ids:
                ids[y0:y1, x0:x1] = hit["primitive_ids"].numpy().reshape(y1 - y0, x1 - x0)
        if with_ids:
            return z, ids
        return z

    def silhouette(self, K, T_CO, size) -> np.ndarray:
        return self.depth(K, T_CO, size) > 0
