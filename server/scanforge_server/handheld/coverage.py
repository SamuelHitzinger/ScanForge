"""Causal, bounded coverage of metric surface samples.

Points and normals live in one stable world or object frame. The tracker owns that
frame and must withhold uncertain poses and, in hand, exclude hand/background depth.
An independent view is an actual camera centre, not occupancy of an angular bin.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

STATE_NAMES = ("unknown", "red", "yellow", "green")


@dataclass(frozen=True)
class CoverageConfig:
    voxel_m: float = 0.01
    max_voxels: int = 300_000
    min_angle_deg: float = 25.0
    min_baseline_m: float = 0.01
    max_incidence_deg: float = 70.0
    max_motion_blur_px_1920: float = 4.8
    max_depth_m: float = 3.0

    def __post_init__(self):
        if (not isinstance(self.max_voxels, int) or isinstance(self.max_voxels, bool) or self.max_voxels < 1
                or not all(math.isfinite(x) and x > 0 for x in (
                    self.voxel_m, self.min_baseline_m, self.max_motion_blur_px_1920, self.max_depth_m))
                or not 0 < self.min_angle_deg < 180 or not 0 < self.max_incidence_deg < 90):
            raise ValueError("Invalid coverage thresholds or voxel budget")


def rigid_pose(value) -> np.ndarray | None:
    """Validated row-major camera transform, or None for absent/unusable telemetry."""
    if value is None:
        return None
    try:
        pose = np.asarray(value, dtype=float).reshape(4, 4)
    except (TypeError, ValueError, OverflowError):
        return None
    R = pose[:3, :3]
    if not (np.isfinite(pose).all() and np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            and np.allclose(R.T @ R, np.eye(3), atol=1e-4) and np.linalg.det(R) > 0):
        return None
    return pose


def view_quality(points, normals, camera, camera_forward, config, *, sharp_range_m, motion_blur_px_1920):
    """One quality decision per point. Focus distances are axial, in metres."""
    if sharp_range_m is None or motion_blur_px_1920 is None:
        return np.zeros(len(points), dtype=bool)
    near, far = sharp_range_m
    if not (math.isfinite(near) and math.isfinite(far) and 0 <= near < far):
        raise ValueError("Invalid locked sharp range")
    delta = camera - points
    distance = np.linalg.norm(delta, axis=1)
    z = -delta @ camera_forward
    blur = np.asarray(motion_blur_px_1920)
    return ((z > 0) & (z <= config.max_depth_m) & (z >= near) & (z <= far)
            & np.isfinite(blur) & (blur >= 0) & (blur <= config.max_motion_blur_px_1920)
            & (np.einsum("ij,ij->i", normals, delta)
               > math.cos(math.radians(config.max_incidence_deg)) * distance))


class IndependentViews:
    """At most three camera centres per stable anchor. Greedy and conservative."""

    def __init__(self, capacity: int, config: CoverageConfig):
        self.config = config
        self.centres = np.empty((capacity, 3, 3), dtype=float)
        self.state = np.zeros(capacity, dtype=np.uint8)
        self.observations = np.zeros(capacity, dtype=np.int32)

    def add(self, indices, anchors, camera):
        """Accept one quality observation per distinct index for this frame."""
        self.observations[indices] += 1
        stages = self.state[indices]
        ray = camera - anchors
        length = np.linalg.norm(ray, axis=1)
        cos_limit = math.cos(math.radians(self.config.min_angle_deg))
        for stage in range(3):
            candidates = (stages == stage) & (length > 0)
            ids = indices[candidates]
            if not len(ids):
                continue
            if stage:
                prior = self.centres[ids, :stage]
                prior_ray = prior - anchors[candidates, None, :]
                dot = np.einsum("ij,ikj->ik", ray[candidates], prior_ray)
                scale = length[candidates, None] * np.linalg.norm(prior_ray, axis=2)
                baseline = np.linalg.norm(camera - prior, axis=2)
                ok = ((dot <= cos_limit * scale + 1e-12) & (scale > 0)
                      & (baseline >= self.config.min_baseline_m - 1e-9)).all(axis=1)
                ids = ids[ok]
            self.centres[ids, stage] = camera
            self.state[ids] += 1


def depth_surface(z_depth, K, *, mask=None, stride=1, grid_size=None, ray_grid=None) -> tuple[np.ndarray, np.ndarray]:
    """Rectified OpenCV axial depth to camera points and camera-facing normals.

    Central differences require valid same-mask samples on all four sides.
    Reject depth edges so a table or hand boundary cannot supply a surface normal.
    """
    z = np.asarray(z_depth, float)
    K = np.asarray(K, float).reshape(3, 3)
    if z.ndim != 2 or stride < 1 or min(K[0, 0], K[1, 1]) <= 0 or not np.isfinite(K).all():
        raise ValueError("Depth needs a 2-D grid, rectified PINHOLE intrinsics and positive stride")
    h, w = z.shape
    if min(h, w) < 3:
        return np.empty((0, 3)), np.empty((0, 3))
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != z.shape:
            raise ValueError("Depth and surface mask shapes differ")
        z = np.where(mask, z, np.nan)
    xs, ys = np.arange(1, w - 1, stride), np.arange(1, h - 1, stride)
    if grid_size is not None:
        cols, rows = min(grid_size[0], w - 2), min(grid_size[1], h - 2)
        xs = np.clip((2 * np.arange(cols) + 1) * w // (2 * cols), 1, w - 2)
        ys = np.clip((2 * np.arange(rows) + 1) * h // (2 * rows), 1, h - 2)
    y, x = np.meshgrid(ys, xs, indexing="ij")
    if ray_grid is not None and ray_grid.shape != (h, w, 3):
        raise ValueError("Depth and ray-grid shapes differ")

    def backproject(u, v, d):
        if ray_grid is not None:
            return ray_grid[v, u] * d[:, None]
        return np.stack(((u - K[0, 2]) * d / K[0, 0], (v - K[1, 2]) * d / K[1, 1], d), axis=-1)

    center = z[y, x]
    left, right = z[y, x - 1], z[y, x + 1]
    up, down = z[y - 1, x], z[y + 1, x]
    adjacent = np.stack((left, right, up, down))
    usable = ((center > 0) & np.isfinite(center) & (adjacent > 0).all(axis=0)
              & (np.abs(adjacent - center) <= np.maximum(0.01, 0.04 * center)).all(axis=0))
    x, y, center = x[usable], y[usable], center[usable]
    horizontal = backproject(x + 1, y, right[usable]) - backproject(x - 1, y, left[usable])
    vertical = backproject(x, y + 1, down[usable]) - backproject(x, y - 1, up[usable])
    normals = np.cross(vertical, horizontal)
    length = np.linalg.norm(normals, axis=1)
    points = backproject(x, y, center)
    valid = (length > 1e-9) & np.isfinite(length)
    normals[np.einsum("ij,ij->i", normals, points) > 0] *= -1
    return points[valid], normals[valid] / length[valid, None]


class CoverageMap:
    """Incremental surface map. A saturated map keeps existing voxels and reports omissions."""

    def __init__(self, config: CoverageConfig | None = None):
        self.config = config or CoverageConfig()
        n = self.config.max_voxels
        self._indices: dict[tuple[int, int, int], list[int]] = {}
        self._count = 0
        self._anchors = np.empty((n, 3), dtype=float)
        self._normals = np.empty((n, 3), dtype=float)
        self._history = IndependentViews(n, self.config)
        self.frames_accepted = 0
        self.frames_pose_unusable = 0
        self.frames_with_quality = 0
        self.capacity_omissions = 0

    def voxel_keys(self, points):
        return np.floor(np.asarray(points) / self.config.voxel_m).astype(np.int64)

    def update(self, points_cam, normals_cam, camera_to_map, *, tracking_valid: bool,
               sharp_range_m=None, motion_blur_px_1920=None):
        """Add one frame in capture order. No geometry or coverage from an uncertain pose."""
        pose = rigid_pose(camera_to_map) if tracking_valid else None
        if pose is None:
            self.frames_pose_unusable += 1
            return
        self.frames_accepted += 1
        points = np.asarray(points_cam, float).reshape(-1, 3)
        normals = np.asarray(normals_cam, float).reshape(points.shape)
        length = np.linalg.norm(normals, axis=1)
        z = points[:, 2]
        valid = (np.isfinite(points).all(axis=1) & np.isfinite(length) & (length > 0)
                 & (z > 0) & (z <= self.config.max_depth_m))
        R, camera = pose[:3, :3], pose[:3, 3]
        points = points[valid] @ R.T + camera
        normals = (normals[valid] / length[valid, None]) @ R.T
        if not len(points):
            return
        # Keep up to four oriented layers per cell. A thin object's back must not
        # disappear because its front was observed first in the same spatial cell.
        good = view_quality(points, normals, camera, R[:, 2], self.config,
                            sharp_range_m=sharp_range_m, motion_blur_px_1920=motion_blur_px_1920)
        order = np.argsort(~good, kind="stable")
        all_keys = self.voxel_keys(points)
        preferred = {}
        picked = []
        for j in order:
            key = tuple(all_keys[j])
            prior = preferred.setdefault(key, [])
            if any(normals[j] @ normals[k] >= .5
                   and abs((points[j] - points[k]) @ normals[k]) <= self.config.voxel_m * .5 for k in prior):
                continue
            if len(prior) < 4:
                prior.append(j)
                picked.append(j)
        picks = np.asarray(picked, dtype=int)
        ids = np.full(len(picks), -1, dtype=np.int64)
        for i, j in enumerate(picks):
            key = tuple(all_keys[j])
            layers = self._indices.get(key, [])
            matches = [k for k in layers if normals[j] @ self._normals[k] >= .5
                       and abs((points[j] - self._anchors[k]) @ self._normals[k]) <= self.config.voxel_m * .5]
            index = min(matches, key=lambda k: np.sum((points[j] - self._anchors[k]) ** 2)) if matches else None
            if index is None:
                index = self._count
                if index == self.config.max_voxels or len(layers) >= 4:
                    self.capacity_omissions += 1
                    continue
                layers.append(index)
                self._indices[key] = layers
                self._count += 1
                self._anchors[index] = points[j]
                self._normals[index] = normals[j]
            ids[i] = index
        use = (ids >= 0) & good[picks]
        ids, picks = ids[use], picks[use]
        anchors, anchors_n = self._anchors[ids], self._normals[ids]
        same_surface = ((np.einsum("ij,ij->i", anchors_n, normals[picks]) >= 0.5)
                        & (np.abs(np.einsum("ij,ij->i", anchors_n, points[picks] - anchors))
                           <= self.config.voxel_m * 0.5))
        anchor_good = view_quality(anchors, anchors_n, camera, R[:, 2], self.config,
                                   sharp_range_m=sharp_range_m, motion_blur_px_1920=motion_blur_px_1920)
        good_at_anchor = same_surface & anchor_good
        if good_at_anchor.any():
            self.frames_with_quality += 1
            self._history.add(ids[good_at_anchor], anchors[good_at_anchor], camera)

    def surface(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Copies of tracked anchors, states (0..3) and good frame counts, in insertion order."""
        n = self._count
        return self._anchors[:n].copy(), self._history.state[:n].copy(), self._history.observations[:n].copy()

    def support_counts(self, points):
        """Assign each stereo point once, to the closest stored layer in its cell.

        Stereo normals are not required. Equidistant ambiguous layers get no vote.
        """
        points = np.asarray(points, float).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
        counts = np.zeros(self._count, dtype=int)
        for point, key in zip(points, map(tuple, self.voxel_keys(points))):
            layers = self._indices.get(key, [])
            if len(layers) == 1:
                counts[layers[0]] += 1
            elif len(layers) > 1:
                distance = ((self._anchors[layers] - point) ** 2).sum(axis=1)
                order = np.argsort(distance)
                if distance[order[1]] - distance[order[0]] > 1e-12:
                    counts[layers[order[0]]] += 1
        return counts

    def summary(self) -> dict:
        n = self._count
        counts = np.bincount(self._history.state[:n], minlength=len(STATE_NAMES))
        return dict(voxels=n, voxel_counts=dict(zip(STATE_NAMES, counts.tolist())),
                    seen_voxel_shares={name: float(count / n) if n else None
                                       for name, count in zip(STATE_NAMES, counts)},
                    frames_accepted=self.frames_accepted, frames_with_quality=self.frames_with_quality,
                    frames_pose_unusable=self.frames_pose_unusable, capacity_omissions=self.capacity_omissions,
                    unknown_unseen_extent=True)
