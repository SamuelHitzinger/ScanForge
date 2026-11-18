"""Bounded past-only metric keyframe adjustment without dropping the oldest gauge."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from rgbd_window import WindowConfig, optimize_window


def apply_interpolated_corrections(times, odometry, corrected, pose_times, estimates):
    if len(times) < 2 or not estimates:
        return estimates
    corrections = np.linalg.inv(odometry) @ corrected
    ids = list(estimates)
    ts = np.clip([pose_times[i] for i in ids], times[0], times[-1])
    r = Slerp(times, Rotation.from_matrix(corrections[:, :3, :3]))(ts).as_matrix()
    t = np.column_stack([np.interp(ts, times, c) for c in corrections[:, :3, 3].T])
    T = np.repeat(np.eye(4)[None], len(ids), axis=0)
    T[:, :3, :3], T[:, :3, 3] = r, t
    return dict(zip(ids, np.stack(list(estimates.values())) @ T))


@dataclass
class ObservationKeyframe:
    frame_id: int
    time: float
    pose_in_odometry: np.ndarray
    estimated_pose: np.ndarray
    updated_at: float
    K: np.ndarray
    ids: np.ndarray
    uv: np.ndarray
    z: np.ndarray
    pixel_sigma: np.ndarray
    depth_sigma: np.ndarray


class HistoricalBundleAdjustment:
    """A small map optimized at admission while the frame tracker continues in its own gauge."""

    enabled = True

    def __init__(self, depth_sigma, weighted_depth, weighted_tracks, *, capacity=40):
        self.archive = []
        self.X = {}
        self.capacity = capacity
        self.config = WindowConfig(depth_sigma_m=depth_sigma, max_iterations=4)
        self.weighted_depth, self.weighted_tracks = weighted_depth, weighted_tracks
        self.events = Counter()
        self.loops, self.links, self.results = [], [], []
        self.bridge_id = -1

    @property
    def ids(self):
        return [a.frame_id for a in self.archive]

    @property
    def times(self):
        return [a.time for a in self.archive]

    @property
    def odometry(self):
        return [a.pose_in_odometry for a in self.archive]

    @property
    def poses(self):
        return [a.estimated_pose for a in self.archive]

    @property
    def updated_at(self):
        return [a.updated_at for a in self.archive]

    def correction(self):
        if not self.archive:
            return np.eye(4)
        frame = self.archive[-1]
        return np.linalg.inv(frame.pose_in_odometry) @ frame.estimated_pose

    def _room(self):
        if len(self.archive) < self.capacity:
            return True
        candidates = []
        for i in range(1, len(self.archive) - 1):
            left, right = self.archive[i - 1], self.archive[i + 1]
            if len(np.intersect1d(left.ids, right.ids)) >= 15:
                candidates.append((right.time - left.time, i))
        if not candidates:
            return False
        _, retire = min(candidates)
        del self.archive[retire]
        self.events["nonessential_interior_keyframes_retired"] += 1
        return True

    def _revisit_factors(self, frame, revisit, correction):
        if revisit is None or revisit[4] not in self.ids:
            return
        older = self.archive[self.ids.index(revisit[4])]
        _, current_pixels, X_odo, z_current, _, _, old_pose = revisit
        X_prev_cam = X_odo @ old_pose[:3, :3].T + old_pose[:3, 3]
        projected = X_prev_cam @ older.K.T
        indices = np.arange(self.bridge_id - len(X_odo) + 1, self.bridge_id + 1)
        self.bridge_id -= len(indices)
        self.X.update(zip(indices, (X_odo - correction[:3, 3]) @ correction[:3, :3]))
        for view, pixels, z in ((older, projected[:, :2] / projected[:, 2:], X_prev_cam[:, 2]),
                                (frame, current_pixels, z_current)):
            view.ids = np.r_[view.ids, indices]
            view.uv = np.concatenate([view.uv, pixels])
            view.z = np.r_[view.z, z]
            view.pixel_sigma = np.r_[view.pixel_sigma, np.ones(len(indices))]
            view.depth_sigma = np.r_[view.depth_sigma, np.full(len(indices), 1.2 * self.config.depth_sigma_m)]
        self.loops.append({"source": older.frame_id, "target": frame.frame_id, "observations": len(indices)})

    def _fit(self, available_s):
        counts = Counter(i for view in self.archive for i in view.ids)
        shared = sorted(i for i, n in counts.items() if n >= 2)
        index = {i: j for j, i in enumerate(shared)}
        C, L, uv, z, sp, sd = [], [], [], [], [], []
        for j, view in enumerate(self.archive):
            use = np.array([i in index for i in view.ids])
            if use.sum() < 8:
                self.events["unconnected_archive_measurements"] += 1
                return
            C.extend(np.full(use.sum(), j, int))
            L.extend(index[i] for i in view.ids[use])
            uv.extend(view.uv[use])
            z.extend(view.z[use])
            sp.extend(view.pixel_sigma[use])
            sd.extend(view.depth_sigma[use])
        if not np.isfinite(z).any():
            self.events["archive_metric_information_missing"] += 1
            return
        X = np.stack([self.X[i] for i in shared])
        try:
            solution = optimize_window(np.stack(self.poses), X, C, L, uv, z,
                                       np.stack([view.K for view in self.archive]), config=self.config,
                                       pixel_sigma=sp if self.weighted_tracks else None,
                                       depth_sigma_m=sd if self.weighted_depth else None)
        except ValueError:
            self.events["unusable_archive_linearization"] += 1
            return
        self.X.update(zip(shared, solution.landmarks))
        for frame, pose in zip(self.archive, solution.poses):
            frame.estimated_pose = pose
            frame.updated_at = available_s
        self.results.append({"frame_id": self.archive[-1].frame_id, "cameras": len(self.archive), **solution.stats})

    def append(self, frame, revisit, _relocalized, *, point_positions):
        if self.archive:
            last = self.archive[-1]
            age = frame.time - last.time
            common = len(np.intersect1d(last.ids, frame.ids))
            early_bridge = 8 <= common <= 55 and age >= .45
            if age < 1.52 and not early_bridge and revisit is None:
                return False
            if common < 8 and (revisit is None or revisit[4] not in self.ids):
                self.events["no_archive_keyframe_bridge"] += 1
                return False
        if not self._room():
            self.events["archive_capacity_without_redundant_frame"] += 1
            return False
        correction = self.correction()
        reference = ObservationKeyframe(frame.id, frame.time, frame.pose.copy(), frame.pose @ correction,
                                        frame.available_s, frame.K.copy(), frame.ids.copy(), frame.pixels.copy(),
                                        frame.depths.copy(), frame.pixel_sigma.copy(), frame.depth_sigma.copy())
        for i in reference.ids:
            if i not in self.X:
                self.X[i] = (point_positions[i] - correction[:3, 3]) @ correction[:3, :3]
        self._revisit_factors(reference, revisit, correction)
        self.archive.append(reference)
        if len(self.archive) > 1:
            self._fit(frame.available_s)
        represented = {i for row in self.archive for i in row.ids}
        self.X = {i: X for i, X in self.X.items() if i in represented}
        return True

    def final(self, pose_times, estimates):
        return apply_interpolated_corrections(self.times, self.odometry, self.poses, pose_times, estimates)
