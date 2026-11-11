"""Depth and silhouette rendering of a triangle mesh by CPU ray casting (Open3D).

Used for evaluation and view-consistency checks, not for display. A pose ``T_CO`` maps
object coordinates to the camera (OpenCV axes); ``K`` belongs to ``size`` = (w, h).
"""

from __future__ import annotations

import numpy as np
import open3d as o3d


class MeshRenderer:
    def __init__(self, vertices, faces):
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)),
                                 o3d.core.Tensor(np.asarray(faces, np.uint32)))

    def depth(self, K, T_CO, size, *, with_ids: bool = False):
        """Axial depth image [h, w] in the mesh's units; 0 where no surface is hit."""
        w, h = int(size[0]), int(size[1])
        K = np.asarray(K, float).reshape(3, 3)
        T = np.asarray(T_CO, float).reshape(4, 4)
        xs, ys = np.meshgrid(np.arange(w), np.arange(h))
        d_cam = np.stack([xs.ravel(), ys.ravel(), np.ones(w * h)], axis=1) @ np.linalg.inv(K).T
        R, t = T[:3, :3], T[:3, 3]
        origin = -R.T @ t
        d_obj = d_cam @ R                                    # row-vector form of R^T d
        rays = np.concatenate([np.broadcast_to(origin, d_obj.shape), d_obj], axis=1).astype(np.float32)
        hit = self.scene.cast_rays(o3d.core.Tensor(rays))
        z = hit["t_hit"].numpy().reshape(h, w)               # ray parameter == axial depth (d_cam z is 1)
        z = np.where(np.isfinite(z), z, 0).astype(np.float32)
        if with_ids:
            return z, hit["primitive_ids"].numpy().reshape(h, w)
        return z

    def silhouette(self, K, T_CO, size) -> np.ndarray:
        return self.depth(K, T_CO, size) > 0
