"""Weighted, bounded Open3D TSDF and a separate trusted-ray free-space oracle.

No extrapolation of occupancy: zero TSDF weight means unknown. Free-space queries
reproject into the original eroded target rays, never into a filled silhouette.
Open3D is imported only when constructing/rendering a model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Sample:
    id: int
    t: float
    labels: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    K: np.ndarray
    T: np.ndarray
    grip: str = 'unknown'
    conf: np.ndarray | None = None
    timing_s: float = 0.
    motion_m_s: float = 0.
    pose_sigma: float = 0.  # model units
    target_like: np.ndarray | None = None
    occluder_track: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)
    rotation_sigma_rad: float = 0.


def interior(sample, erode_px):
    mask = (sample.labels == 1).astype(np.uint8)
    if erode_px:
        mask = cv2.erode(mask, np.ones((2 * erode_px + 1,) * 2, np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
    valid = sample.valid & np.isfinite(sample.depth) & (sample.depth > 0)
    if sample.conf is not None:
        valid &= sample.conf > 0
    return mask.astype(bool) & valid


def unproject(z, K, T):
    y, x = np.indices(z.shape)
    xyz = np.stack(((x - K[0, 2]) / K[0, 0] * z,
                    (y - K[1, 2]) / K[1, 1] * z, z), axis=-1)
    return (xyz - T[:3, 3]) @ T[:3, :3]


def project(points, K, T, shape):
    xyz = np.asarray(points) @ T[:3, :3].T + T[:3, 3]
    z = xyz[:, 2]
    safe = np.where(z > 0, z, 1)
    u = np.rint(K[0, 0] * xyz[:, 0] / safe + K[0, 2]).astype(np.int64)
    v = np.rint(K[1, 1] * xyz[:, 1] / safe + K[1, 2]).astype(np.int64)
    inside = (z > 0) & (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    return u.clip(0, shape[1] - 1), v.clip(0, shape[0] - 1), z, inside


def tolerance(sample, scale, voxel, cfg):
    s = scale['meters_per_unit']
    sigma_depth = cfg['depth_sigma_at_30cm_m'] * (sample.depth / .3) ** 2 / s
    sigma_scale = sample.depth * scale['uncertainty'] / s**2
    timing = sample.timing_s * sample.motion_m_s / s
    angular = sample.depth / s * sample.rotation_sigma_rad
    return cfg['sigma_multiplier'] * np.sqrt(sigma_depth**2 + sigma_scale**2 +
                                            sample.pose_sigma**2 + angular**2 + timing**2) + voxel * np.sqrt(3)


def select_views(samples, cfg, meters_per_unit=1.):
    """At most one view per near-duplicate cluster; no repeated frames as evidence."""
    if not samples:
        return []
    first = samples[0]
    points = unproject(first.depth / meters_per_unit, first.K, first.T)[interior(first, cfg['erode_px'])]
    if not len(points):
        return []
    reference = np.median(points, axis=0)
    selected = []
    # Spread the cap over the entire fold, not just its beginning.
    order = np.linspace(0, len(samples) - 1, min(len(samples), cfg['max_views'] * 4), dtype=int)
    for i in order:
        sample = samples[i]
        centre = -sample.T[:3, :3].T @ sample.T[:3, 3]
        duplicate = False
        for other in selected:
            other_centre = -other.T[:3, :3].T @ other.T[:3, 3]
            a, b = centre - reference, other_centre - reference
            cosine = np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30)
            # Viewing directions around the target, not relative image rotations:
            # rolling a camera at one optical centre supplies no new evidence.
            angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            distance = np.linalg.norm(centre - other_centre)
            if angle < cfg['view_angle_deg'] and distance * meters_per_unit < cfg['view_translation_m']:
                duplicate = True
                break
        if not duplicate:
            selected.append(sample)
        if len(selected) >= cfg['max_views']:
            break
    return selected


class CoarseModel:
    def __init__(self, samples, scale, cfg):
        import open3d as o3d

        self.cfg, self.scale = cfg, scale
        candidates = [s for s in samples if interior(s, cfg['erode_px']).sum() >= cfg['min_interior_pixels']
                      and s.timing_s * s.motion_m_s <= cfg['max_timing_motion_m']]
        self.samples = select_views(candidates, cfg, scale['meters_per_unit'])
        self.reason = None
        self.scene = None
        self.voxel = cfg['voxel_m'] / scale['meters_per_unit']
        self.surface_bits = None
        self.regrip_indices = np.empty(0, dtype=np.int64)
        self.trusted = [interior(s, cfg['erode_px']) for s in self.samples]
        if len(self.samples) < cfg['min_views']:
            self.reason = 'insufficient distinct viewpoints'
            return
        points = np.concatenate([unproject(s.depth / scale['meters_per_unit'], s.K, s.T)[mask]
                                 for s, mask in zip(self.samples, self.trusted)])
        low, high = points.min(axis=0), points.max(axis=0)
        extent = float(np.max(high - low)) + 10 * self.voxel
        resolution = max(16, int(np.ceil(extent / self.voxel)))
        resolution = min(resolution, cfg['max_grid_resolution'])
        self.voxel = extent / resolution
        self.origin = (low + high) / 2 - extent / 2
        self.resolution = resolution
        # Open3D's UniformTSDFVolume indexes x * R**2 + y * R + z.
        ijk = np.indices((resolution,) * 3).reshape(3, -1).T
        centres = self.origin + (ijk + .5) * self.voxel
        n = len(centres)
        numerator, weight = np.zeros(n), np.zeros(n)
        observed = np.zeros(n, np.uint64)
        self.surface_bits = np.zeros(n, np.uint64)
        trunc = self.voxel * cfg['truncation_voxels']
        for j, (s, trusted) in enumerate(zip(self.samples, self.trusted)):
            u, v, z, inside = project(centres, s.K, s.T, s.depth.shape)
            sdf = s.depth[v, u] / scale['meters_per_unit'] - z
            good = inside & trusted[v, u] & (np.abs(sdf) <= trunc)
            sigma = tolerance(s, scale, self.voxel, cfg)[v, u]
            confidence = 1. if s.conf is None else s.conf[v, u] / 2.
            w = confidence / np.maximum(sigma, self.voxel)**2
            numerator[good] += np.clip(sdf[good] / trunc, -1, 1) * np.broadcast_to(w, (n,))[good]
            weight[good] += np.broadcast_to(w, (n,))[good]
            bit = np.uint64(1) << np.uint64(j)
            observed[good] |= bit
            self.surface_bits[good & (np.abs(sdf) <= 1.75 * self.voxel)] |= bit
        counts = np.zeros(n, np.uint8)
        for j in range(len(self.samples)):
            counts += ((observed >> np.uint64(j)) & np.uint64(1)).astype(np.uint8)
        weight[counts < cfg['min_surface_views']] = 0
        # Single-grip support alone is not a contradiction. Require trusted free rays
        # from a different, explicitly identified grip (tracklet IDs are NOT grips).
        surface_counts = np.zeros(n, np.uint8)
        for j in range(len(self.samples)):
            surface_counts += ((self.surface_bits >> np.uint64(j)) & np.uint64(1)).astype(np.uint8)
        suspect = np.flatnonzero(surface_counts >= cfg['min_surface_views'])
        grip_masks = {}
        for j, s in enumerate(self.samples):
            if s.grip != 'unknown':
                grip_masks[s.grip] = grip_masks.get(s.grip, np.uint64(0)) | (np.uint64(1) << np.uint64(j))
        flagged = []
        for grip, bits in grip_masks.items():
            unique = suspect[(self.surface_bits[suspect] & bits != 0) &
                             (self.surface_bits[suspect] & ~bits == 0)]
            if len(unique):
                free = self.observed_free(centres[unique], exclude_grip=grip)
                flagged.extend(unique[free].tolist())
        self.regrip_indices = np.asarray(sorted(set(flagged)), dtype=np.int64)
        # Do not let the flagged hand surface hide the target during rendering.
        weight[self.regrip_indices] = 0
        tsdf = np.divide(numerator, np.maximum(weight, 1e-30), out=np.zeros(n), where=weight > 0)
        volume = o3d.pipelines.integration.UniformTSDFVolume(
            extent, resolution, trunc, o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
            self.origin)
        volume.inject_volume_tsdf(o3d.utility.Vector2dVector(np.column_stack((tsdf, weight))))
        mesh = volume.extract_triangle_mesh()
        if not len(mesh.triangles):
            self.reason = 'insufficient supported TSDF surface'
            return
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    def observed_free(self, points, *, exclude_grip=None, margin=0.):
        points = np.asarray(points).reshape(-1, 3)
        counts = np.zeros(len(points), np.uint16)
        for s, trusted in zip(self.samples, self.trusted):
            if exclude_grip is not None and s.grip in (exclude_grip, 'unknown'):
                continue
            u, v, z, inside = project(points, s.K, s.T, s.depth.shape)
            tol = tolerance(s, self.scale, self.voxel, self.cfg)[v, u] + margin
            counts += inside & trusted[v, u] & (z + tol < s.depth[v, u] / self.scale['meters_per_unit'])
        return counts >= self.cfg['min_free_views']

    def regrip_candidates(self, points):
        points = np.asarray(points).reshape(-1, 3)
        if not len(self.regrip_indices):
            return np.zeros(len(points), bool)
        ijk = np.floor((points - self.origin) / self.voxel).astype(np.int64)
        valid = ((ijk >= 0) & (ijk < self.resolution)).all(axis=1)
        indices = ijk[:, 0] * self.resolution**2 + ijk[:, 1] * self.resolution + ijk[:, 2]
        return valid & np.isin(indices, self.regrip_indices)

    def render(self, sample):
        import open3d as o3d

        if self.scene is None:
            return np.zeros_like(sample.depth)
        y, x = np.indices(sample.depth.shape)
        directions = np.stack(((x - sample.K[0, 2]) / sample.K[0, 0],
                                (y - sample.K[1, 2]) / sample.K[1, 1], np.ones_like(x)), -1)
        directions = directions @ sample.T[:3, :3]
        origin = -sample.T[:3, :3].T @ sample.T[:3, 3]
        rays = np.concatenate((np.broadcast_to(origin, directions.shape), directions), axis=-1).astype(np.float32)
        z = self.scene.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
        return np.where(np.isfinite(z), z, 0.)

    def summary(self):
        return {'reason': self.reason, 'training_frames': [s.id for s in self.samples],
                'voxel_units': self.voxel, 'regrip_voxels': len(self.regrip_indices),
                'provenance_bit_frames': [{'bit': i, 'id': s.id, 'grip': s.grip}
                                          for i, s in enumerate(self.samples)]}

    def save_provenance(self, path):
        if self.surface_bits is not None:
            np.savez_compressed(path, origin=self.origin, resolution=self.resolution,
                                voxel=self.voxel, support_frame_bits=self.surface_bits,
                                regrip_indices=self.regrip_indices)
