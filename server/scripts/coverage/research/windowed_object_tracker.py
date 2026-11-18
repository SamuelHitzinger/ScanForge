"""Forward-only RGB-D landmark replay with metric sliding-window adjustment.

Build 16 prepared masks and calibration are offline oracle inputs. Reference
SfM poses are opened only after estimating all poses. The same adjustment
module accepts direct camera observations from a prospective live frontend.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

from historical_keyframe_ba import HistoricalBundleAdjustment, apply_interpolated_corrections
from proto_obj6 import LK, MAX_BRIDGE_S, fit_step, image_frame, lift, load_reference, replay_inputs
from proto_obj6 import rigid_pose, rotation_deg, score_pose, score_reference_intervals
from rgbd_patch_alignment import align_plane_patches
from rgbd_pose_graph import PoseLink, optimize_pose_graph
from rgbd_window import WindowConfig, WindowFit, _choose_rgb_scale, optimize_window


@dataclass
class TrackFrame:
    id: int
    time: float
    available_s: float
    pose: np.ndarray
    K: np.ndarray
    ids: np.ndarray
    pixels: np.ndarray
    depths: np.ndarray
    pixel_sigma: np.ndarray
    depth_sigma: np.ndarray


def to_camera(pose, points):
    return points @ pose[:3, :3].T + pose[:3, 3]


def to_map(pose, points):
    return (points - pose[:3, 3]) @ pose[:3, :3]


def detect_pose(K, points, pixels, *, pixel_limit=2.5, minimum=12, consensus=.35):
    if len(points) < minimum:
        return None
    ok, r, t, selected = cv2.solvePnPRansac(points, pixels, K, None, iterationsCount=100,
                                            reprojectionError=pixel_limit, confidence=.997, flags=cv2.SOLVEPNP_EPNP)
    if not ok or selected is None or len(selected) < minimum or len(selected) / len(points) < consensus:
        return None
    i = selected.ravel()
    support = points[i]
    spread = np.linalg.svd(support - support.mean(axis=0), compute_uv=False) / np.sqrt(len(support))
    if spread[1] < .004:
        return None
    r, t = cv2.solvePnPRefineLM(support, pixels[i], K, None, r, t)
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
    if (to_camera(result, points[i])[:, 2] < .10).any():
        return None
    return result, i


def propagate(previous_image, pixels, current):
    if not len(pixels):
        return np.empty(0, int), np.empty((0, 2), np.float32)
    a = pixels.astype(np.float32, copy=False)
    b, forward, _ = cv2.calcOpticalFlowPyrLK(previous_image, current["image"], a, None, **LK)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(current["image"], previous_image, b, None, **LK)
    ok = (forward.ravel() == 1) & (reverse.ravel() == 1) & (np.linalg.norm(back - a, axis=1) < 1.)
    ids = np.flatnonzero(ok)
    x, y = np.floor(b[ids].T + .5).astype(int)
    h, w = current["mask"].shape
    inside = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    ids = ids[inside][current["mask"][y[inside], x[inside]]]
    return ids, b[ids]


def direct_patch_matches(reference_image, reference_pixels, current, projected, predicted_z):
    """Match immutable keyframe patches with a projected starting point."""
    source = reference_pixels.astype(np.float32, copy=False)
    target = projected.astype(np.float32, copy=True)
    fitted, st, photometric = cv2.calcOpticalFlowPyrLK(
        reference_image, current["image"], source, target, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(
        current["image"], reference_image, fitted, source.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
    good = ((st.ravel() == 1) & (reverse.ravel() == 1) & (photometric.ravel() <= 16)
            & (np.linalg.norm(back - source, axis=1) <= 0.8))
    positions = np.flatnonzero(good)
    u, v = np.floor(fitted[positions].T + .5).astype(int)
    h, w = current["mask"].shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    positions = positions[inside][current["mask"][v[inside], u[inside]]]
    measured = lift(fitted[positions], current["depth"], current["K"], current["inv_K"])[:, 2]
    accepted = np.abs(measured - predicted_z[positions]) <= .015
    ids = positions[accepted]
    return ids, fitted[ids], measured[accepted]


def plane_patch_matches(reference, source_uv, current, relative):
    """Align source patches using measured same-mask depth and a causal pose prediction."""
    if reference["depth"] is None or current["depth"] is None:
        return np.empty(0, int), np.empty((0, 2), np.float32), np.empty(0)
    seed = lift(source_uv, reference["depth"], reference["K"], reference["inv_K"])
    offsets = np.array([[-5., 0.], [5., 0.], [0., -5.], [0., 5.]])
    side = lift((source_uv[:, None] + offsets).reshape(-1, 2),
                reference["depth"], reference["K"], reference["inv_K"]).reshape(-1, 4, 3)
    normal = np.cross(side[:, 1] - side[:, 0], side[:, 3] - side[:, 2])
    span = np.linalg.norm(normal, axis=1)
    good = (np.isfinite(seed).all(axis=1) & np.isfinite(span) & (span > 1e-7)
            & (np.abs(normal[:, 2]) > .2 * span)
            & (np.ptp(side[:, :, 2], axis=1) <= .020))
    source_ids = np.flatnonzero(good)
    if not len(source_ids):
        return source_ids, np.empty((0, 2), np.float32), np.empty(0)
    N, points = normal[good] / span[good, None], seed[good]
    K1, K2 = np.linalg.inv(reference["inv_K"]), np.linalg.inv(current["inv_K"])
    forward, px = align_plane_patches(reference["image"], current["image"], source_uv[good],
                                      K1, K2, relative, points, N)
    measured_xyz = lift(px, current["depth"], current["K"], current["inv_K"])
    expect = to_camera(relative, points[forward])
    ok = np.isfinite(measured_xyz).all(axis=1) & (np.abs(measured_xyz[:, 2] - expect[:, 2]) <= .015)
    if not ok.any():
        return np.empty(0, int), np.empty((0, 2), np.float32), np.empty(0)
    index, px, measured_xyz = source_ids[forward[ok]], px[ok], measured_xyz[ok]
    rotated_normals = N[forward[ok]] @ relative[:3, :3].T
    reverse, back = align_plane_patches(current["image"], reference["image"], px, K2, K1,
                                       np.linalg.inv(relative), measured_xyz, rotated_normals)
    consistent = np.linalg.norm(back - source_uv[index[reverse]], axis=1) <= 1.25
    pick = reverse[consistent]
    return index[pick], px[pick], measured_xyz[pick, 2]


def axial_uncertainty(current, uv, base):
    """Assign larger uncertainty to grazed surfaces and mask boundaries."""
    if current["depth"] is None or not len(uv):
        return np.full(len(uv), 2.5 * base)
    offsets = np.array([[-5., 0.], [5., 0.], [0., -5.], [0., 5.]])
    X = lift(uv, current["depth"], current["K"], current["inv_K"])
    side = lift((uv[:, None] + offsets).reshape(-1, 2),
                current["depth"], current["K"], current["inv_K"]).reshape(-1, 4, 3)
    normal = np.cross(side[:, 1] - side[:, 0], side[:, 3] - side[:, 2])
    scale = np.linalg.norm(normal, axis=1) * np.linalg.norm(X, axis=1)
    cosine = np.abs(np.einsum("ij,ij->i", normal, X)) / np.maximum(scale, 1e-12)
    cosine = np.where(np.isfinite(cosine), cosine.clip(.25, 1.), .25)
    x, y = np.floor(uv.T + .5).astype(int)
    border = cv2.distanceTransform(current["mask"].astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    pixels_at_640 = border[y, x] * (640. / border.shape[1])
    incidence_multiplier = .65 + .83 * (1 - cosine) / cosine
    boundary_multiplier = 1 + 1.35 * np.exp(-pixels_at_640 / 9.)
    return base * np.minimum(4., incidence_multiplier * boundary_multiplier)


def sampled_depth_cloud(frame):
    """A small metric object cloud for scene-shape validation of revisit links."""
    z = frame["depth"]
    if z is None:
        return None
    y, x = np.mgrid[2:z.shape[0] - 1:5, 2:z.shape[1] - 1:5]
    samples = z[y, x]
    good = np.isfinite(samples) & (samples > .10)
    return (np.c_[x[good], y[good], np.ones(good.sum())] @ np.linalg.inv(frame["K"]).T
            * samples[good, None]).astype(np.float32)


def surface_agrees(points, depth, K, relative):
    if points is None or depth is None or len(points) < 90:
        return False
    Y = to_camera(relative, points)
    Y = Y[Y[:, 2] > .1]
    q = Y @ K.T
    x, y = np.floor((q[:, :2] / q[:, 2:]).T + .5).astype(int)
    h, w = depth.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    sampled = depth[y[inside], x[inside]]
    valid = np.isfinite(sampled) & (sampled > .1)
    errors = np.abs(sampled[valid] - Y[inside, 2][valid])
    return (len(errors) >= max(75, .50 * len(points))
            and np.median(errors) <= .006 and np.quantile(errors, .8) <= .016)


class Revisits:
    """Bounded desktop descriptor bank. Accept only metric-checked pose links."""

    def __init__(self, dense=False, descriptor_cache=None, validate_surface=False):
        self.bank = deque(maxlen=120 if dense else 36)
        self.sift = cv2.SIFT_create(nfeatures=420, contrastThreshold=.007, edgeThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.minimum_interval_s = 1.2
        self.save_interval_s = .60 if dense else self.minimum_interval_s
        self.descriptor_cache = descriptor_cache
        self.validate_surface = validate_surface

    def features(self, current):
        if current["depth"] is None:
            return None
        mask = cv2.erode(current["mask"].astype(np.uint8), np.ones((7, 7), np.uint8))
        if self.descriptor_cache is None:
            keypoints, candidates = self.sift.detectAndCompute(current["image"], mask)
            if candidates is None:
                return None
            uv = np.array([p.pt for p in keypoints], np.float32)
        else:
            key = f"xy_{current['id']}"
            if key not in self.descriptor_cache:
                return None
            uv = self.descriptor_cache[key]
            candidates = self.descriptor_cache[f"descriptor_{current['id']}"]
            u, v = np.floor(uv.T + .5).astype(int)
            h, w = mask.shape
            inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            ids = np.flatnonzero(inside)
            ids = ids[mask[v[ids], u[ids]] > 0]
            uv, candidates = uv[ids], candidates[ids]
        xyz = lift(uv, current["depth"], current["K"], current["inv_K"])
        good = np.isfinite(xyz).all(axis=1)
        if good.sum() < 16:
            return None
        return uv[good], xyz[good], candidates[good]

    def lookup(self, current, K, features):
        if features is None:
            return None
        uv, points, descriptors = features
        best = None
        surfaced = sampled_depth_cloud(current) if self.validate_surface else None
        for anchor_id, when, old_pose, old_points, old_descriptors, old_depth, old_K, old_cloud in self.bank:
            if current["time"] - when < self.minimum_interval_s:
                continue
            near = self.matcher.knnMatch(descriptors, old_descriptors, k=2)
            matching = [(a.queryIdx, a.trainIdx) for a, b in near if a.distance < .73 * b.distance]
            if len(matching) < 16:
                continue
            matching = np.asarray(matching)
            _, unique = np.unique(matching[:, 1], return_index=True)
            current_id, old_id = matching[unique].T
            fit = detect_pose(K, old_points[old_id], uv[current_id], minimum=16, consensus=.5)
            if fit is None:
                continue
            result, selected = fit
            i, j = current_id[selected], old_id[selected]
            depth_errors = np.abs(to_camera(result, old_points[j])[:, 2] - points[i, 2])
            good = depth_errors < .014
            if good.sum() < 14 or good.mean() < .75:
                continue
            if self.validate_surface:
                relative = result @ np.linalg.inv(old_pose)
                if not (surface_agrees(old_cloud, current["depth"], current["K"], relative)
                        and surface_agrees(surfaced, old_depth, old_K, np.linalg.inv(relative))):
                    continue
            if best is None or good.sum() > len(best[1]):
                best = result, uv[i[good]], old_points[j[good]], points[i[good], 2], anchor_id, when, old_pose
        return best

    def save(self, current, pose, features):
        if features is None:
            return
        _, points, descriptors = features
        if not self.bank or current["time"] - self.bank[-1][1] >= self.save_interval_s:
            z = current["depth"] if self.validate_surface else None
            K = current["K"] if self.validate_surface else None
            cloud = sampled_depth_cloud(current) if self.validate_surface else None
            self.bank.append((current["id"], current["time"], pose.copy(), to_map(pose, points), descriptors,
                              z, K, cloud))


class CoverageKeyframes:
    """Causal publication of a bounded, metric-connected coverage pose graph."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.ids, self.times, self.odometry, self.poses, self.updated_at = [], [], [], [], []
        self.links, self.loops, self.results = [], [], []
        self.index = {}
        self.interval_s = .62

    def correction(self):
        return np.linalg.inv(self.odometry[-1]) @ self.poses[-1] if self.odometry else np.eye(4)

    def append(self, frame, revisit, relocalized, *, wait_for_descriptor=False):
        candidate = revisit is not None and self.enabled and revisit[4] in self.index
        force = candidate and (not self.loops or frame.time - self.loops[-1]["timestamp"] >= .35)
        if not force and self.times:
            minimum_interval = self.interval_s + (.25 if wait_for_descriptor else 0)
            if frame.time - self.times[-1] < minimum_interval:
                return False
        if len(self.ids) >= 120:
            return False
        i = len(self.ids)
        self.index[frame.id] = i
        self.ids.append(frame.id)
        self.times.append(frame.time)
        self.updated_at.append(frame.available_s)
        self.poses.append(frame.pose @ self.correction())
        self.odometry.append(frame.pose.copy())
        if i > 0 and not relocalized:
            relative = self.odometry[-1] @ np.linalg.inv(self.odometry[-2])
            self.links.append(PoseLink(i - 1, i, relative, .050, .015))
        if candidate and (force or relocalized):
            anchor_id, old_pose = revisit[4], revisit[6]
            relative = revisit[0] @ np.linalg.inv(old_pose)
            self.links.append(PoseLink(self.index[anchor_id], i, relative, .025, .009))
            self.loops.append({"timestamp": frame.time, "anchor_id": anchor_id, "frame_id": frame.id})
            T, stats = optimize_pose_graph(self.poses, self.links)
            if stats["accepted"]:
                shift = np.linalg.norm(np.linalg.inv(T)[:, :3, 3] - np.linalg.inv(self.poses)[:, :3, 3], axis=1)
                self.poses = list(T)
                self.updated_at = [frame.available_s] * len(T)
                stats["maximum_camera_correction_cm"] = float(100 * shift.max())
            self.results.append({**stats, "frame_id": frame.id})
        return True

    def final(self, pose_times, estimates):
        """Apply the final graph's interpolated corrections for fixed-lag analysis."""
        if not self.enabled:
            return estimates
        return apply_interpolated_corrections(self.times, self.odometry, self.poses, pose_times, estimates)


class ObjectTracker:
    def __init__(self, window_size, depth_sigma, revisits, pose_graph=False, history_stride=1,
                 dense_revisits=False, freeze_mature=False, descriptor_cache=None, window_iterations=6,
                 stable_keyframes=False, keyframe_period=.30, keyframe_angle=7., direct_keyframe_flow=False,
                 initial_damping=.003, warp_keyframe_patches=False, weighted_tracks=False,
                 weighted_depth=False, scale_only_depth=False, confirm_revisits=False, global_keyframe_ba=False):
        self.window_size = window_size
        self.history_stride = history_stride
        self.config = WindowConfig(depth_sigma_m=depth_sigma, max_iterations=window_iterations,
                                   initial_damping=initial_damping)
        self.revisits = Revisits(dense_revisits, descriptor_cache, confirm_revisits) if revisits or pose_graph else None
        self.coverage = (HistoricalBundleAdjustment(depth_sigma, weighted_depth, weighted_tracks)
                         if global_keyframe_ba else CoverageKeyframes(pose_graph))
        self.frames = deque()
        self.stable_keyframes = stable_keyframes
        self.keyframe_period, self.keyframe_angle = keyframe_period, keyframe_angle
        self.adjustment_keyframes = deque(maxlen=window_size - 1)
        self.direct_keyframe_flow = direct_keyframe_flow
        self.warp_keyframe_patches = warp_keyframe_patches
        self.keyframe_images = {}
        self.weighted_tracks = weighted_tracks
        self.weighted_depth = weighted_depth
        self.scale_only_depth = scale_only_depth
        self.landmark_anchor_time = {}
        self.points = {}
        self.fixed = set()
        self.next_id = 0
        self.freeze_mature = freeze_mature
        self.previous = None
        self.online, self.refined = {}, {}
        self.online_at, self.refined_at = {}, {}
        self.diagnostics = []
        self.events = Counter()
        self.revisit_log = []
        self.confirm_revisits = confirm_revisits
        self.pending_revisit = None

    def add_points(self, points, fixed=False):
        ids = np.arange(self.next_id, self.next_id + len(points))
        self.next_id += len(ids)
        self.points.update(zip(ids, points))
        if fixed:
            self.fixed.update(ids)
        return ids

    def seed(self, current, pose, ids, uv, depth):
        remaining = max(0, 125 - len(ids))
        if not remaining:
            return ids, uv, depth
        new_uv, new_xyz = current["xy"], current["xyz"]
        if len(uv):
            keep = cKDTree(uv).query(new_uv)[0] > 5
            new_uv, new_xyz = new_uv[keep], new_xyz[keep]
        new_uv, new_xyz = new_uv[:remaining], new_xyz[:remaining]
        new_ids = self.add_points(to_map(pose, new_xyz))
        return np.r_[ids, new_ids], np.concatenate([uv, new_uv]), np.r_[depth, new_xyz[:, 2]]

    def adjust(self, window):
        # Newly lifted single-view points don't constrain a pose. Drop them from
        # the solve until another camera sees them, or use a fixed revisit point.
        counts = Counter(i for frame in window for i in frame.ids)
        shared = {i for i, count in counts.items() if count >= 2} | self.fixed
        ids = sorted(shared & counts.keys())
        compact = {i: n for n, i in enumerate(ids)}
        cameras, points, pixels, depth, poses, intrinsics, sigmas, depth_sigmas = [], [], [], [], [], [], [], []
        frames = []
        for frame in window:
            keep = np.array([i in compact for i in frame.ids])
            if keep.sum() < 8:
                continue
            cameras.extend(np.full(keep.sum(), len(frames)))
            points.extend(compact[i] for i in frame.ids[keep])
            pixels.extend(frame.pixels[keep])
            depth.extend(frame.depths[keep])
            sigmas.extend(frame.pixel_sigma[keep])
            depth_sigmas.extend(frame.depth_sigma[keep])
            poses.append(frame.pose)
            intrinsics.append(frame.K)
            frames.append(frame)
        if len(frames) < 2 or frames[-1] is not window[-1]:
            return None
        used, points = np.unique(points, return_inverse=True)
        used_ids = [ids[i] for i in used]
        fixed = [i for i, landmark in enumerate(used_ids) if landmark in self.fixed]
        if not fixed and not np.isfinite(depth).any():
            return None
        X = np.array([self.points[i] for i in used_ids])
        poses, intrinsics = np.array(poses), np.array(intrinsics)
        cams, depths, depth_sigmas = np.asarray(cameras), np.asarray(depth), np.asarray(depth_sigmas)
        options = dict(fixed_landmarks=fixed, pixel_sigma=sigmas if self.weighted_tracks else None,
                       depth_sigma_m=depth_sigmas if self.weighted_depth else None, config=self.config)
        fit = self.depth_scale_fit(poses, X, cams, points, pixels, depths, depth_sigmas, intrinsics, options)
        if fit is None:
            fit = optimize_window(poses, X, cams, points, pixels, depths, intrinsics, **options)
        return frames, used_ids, fit

    def depth_scale_fit(self, poses, X, cams, points, pixels, depths, sigma, intrinsics, options):
        if not self.scale_only_depth:
            return None
        fixed = options["fixed_landmarks"]
        centres = np.linalg.inv(poses)[:, :3, 3]
        span = np.linalg.norm(centres - centres[0], axis=1)
        widest = int(np.argmax(span))
        good = np.isfinite(depths) & (sigma < self.config.depth_sigma_m * 1.35)
        with_fixed_points = len(fixed) >= 8
        if not with_fixed_points and (widest == 0 or span[widest] < .008 or good.sum() < 30):
            self.events["scale_only_fallback_low_metric_support"] += 1
            return None
        baseline = None if with_fixed_points else (0, widest, float(span[widest]))
        args = {**options, "fixed_landmarks": fixed if with_fixed_points else [], "depth_sigma_m": None}
        fit = optimize_window(poses, X, cams, points, pixels, np.full(len(cams), np.nan),
                              intrinsics, baseline_prior=baseline, **args)
        T, points_O = fit.poses, fit.landmarks
        points_C = np.einsum("nij,nj->ni", T[cams, :3, :3], points_O[points]) + T[cams, :3, 3]
        scale = 1.
        if not with_fixed_points:
            ratios = depths[good] / points_C[good, 2]
            scale = float(np.median(ratios))
            if not .9 <= scale <= 1.1 or np.quantile(np.abs(ratios - scale), .8) > .075:
                self.events["scale_only_fallback_inconsistent_depth_scale"] += 1
                return None
            T, points_O = _choose_rgb_scale(T, points_O, 0, (0, widest, float(span[widest] * scale)))
        self.events["scale_only_accepted"] += 1
        self.events["scale_only_fixed_metric_points"] += with_fixed_points
        compared = np.isfinite(depths)
        error = np.abs(points_C[compared, 2] * scale - depths[compared])
        return WindowFit(T, points_O, {**fit.stats, "depth_observations": int(compared.sum()),
                                       "depth_median_abs_mm": float(1000 * np.median(error)) if len(error) else None,
                                       "window_depth_scale": scale})

    def select_window(self, current):
        candidates = self.frames
        spacing = self.history_stride
        if self.stable_keyframes:
            candidates = list(self.adjustment_keyframes)
            if self.frames and (not candidates or self.frames[-1] is not candidates[-1]):
                candidates.append(self.frames[-1])
            spacing = 1
        selected, shared = [current], set(current.ids)
        recent = list(candidates)[::-1]
        for j in range(0, len(recent), spacing):
            frame = recent[j]
            if len(shared.intersection(frame.ids)) < 8:
                continue
            selected.append(frame)
            shared.update(frame.ids)
            if len(selected) >= self.window_size:
                break
        return selected[::-1]

    def publish_adjustment_keyframe(self, frame, input_packet):
        if not self.adjustment_keyframes:
            self.adjustment_keyframes.append(frame)
        else:
            last = self.adjustment_keyframes[-1]
            separated = (rotation_deg(frame.pose[:3, :3] @ last.pose[:3, :3].T) >= self.keyframe_angle
                         and frame.time - last.time >= self.keyframe_period * .53)
            if not separated and frame.time - last.time < self.keyframe_period:
                return
            # Keep only keyframes with actual feature support. An old keyframe
            # can rejoin after a brief occlusion if observations persist elsewhere.
            if self.freeze_mature and len(self.adjustment_keyframes) == self.adjustment_keyframes.maxlen:
                self.keep_mature_anchors(self.adjustment_keyframes[0], frame)
            self.adjustment_keyframes.append(frame)
        self.events["adjustment_keyframes"] += 1
        if self.direct_keyframe_flow:
            self.keyframe_images[frame.id] = input_packet
            keys = {f.id for f in self.adjustment_keyframes}
            self.keyframe_images = {i: data for i, data in self.keyframe_images.items() if i in keys}

    def recover_direct_patches(self, current, init, K, ids, uv, depths):
        if current["depth"] is None or not len(ids):
            return uv, depths, np.zeros(len(ids), bool)
        Y = to_camera(init, np.array([self.points[i] for i in ids]))
        p = Y @ K.T
        px = p[:, :2] / np.maximum(p[:, 2:], .05)
        h, w = current["mask"].shape
        candidate = (Y[:, 2] > .10) & (px[:, 0] >= 0) & (px[:, 1] >= 0) & (px[:, 0] < w) & (px[:, 1] < h)
        used = np.zeros(len(ids), bool)
        for ref in self.adjustment_keyframes:
            age = current["time"] - ref.time
            if not (.14 <= age <= 1.05):
                continue
            _, ir, ic = np.intersect1d(ref.ids, ids, return_indices=True)
            take = candidate[ic] & ~used[ic]
            ir, ic = ir[take], ic[take]
            if len(ic) < 5:
                continue
            packet = self.keyframe_images[ref.id]
            if self.warp_keyframe_patches:
                relative = init @ np.linalg.inv(ref.pose)
                matched, patch, measured = plane_patch_matches(packet, ref.pixels[ir], current, relative)
            else:
                matched, patch, measured = direct_patch_matches(packet["image"], ref.pixels[ir],
                                                                 current, px[ic], Y[:, 2][ic])
            indices = ic[matched]
            sane = np.linalg.norm(patch - uv[indices], axis=1) <= 5
            indices = indices[sane]
            uv[indices], depths[indices] = patch[sane], measured[sane]
            used[indices] = True
        self.events["direct_keyframe_observations"] += int(used.sum())
        return uv, depths, used

    def keep_mature_anchors(self, oldest, latest):
        """Freeze qualified, multi-view points when their older RGB-D factors leave the window."""
        ids, ia, ib = np.intersect1d(oldest.ids, latest.ids, return_indices=True)
        if not len(ids):
            return
        support_cameras = {c.id: c for c in [*self.frames, *self.adjustment_keyframes]}
        observed = Counter(i for camera in support_cameras.values() for i in camera.ids)
        X = np.array([self.points[i] for i in ids])
        eye_a = -oldest.pose[:3, :3].T @ oldest.pose[:3, 3]
        eye_b = -latest.pose[:3, :3].T @ latest.pose[:3, 3]
        A, B = eye_a - X, eye_b - X
        norms = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
        separated = (np.einsum("ij,ij->i", A, B) < np.cos(np.deg2rad(7)) * norms)
        good = separated & np.array([i not in self.fixed and observed[i] >= 5 for i in ids])
        for frame, index in ((oldest, ia), (latest, ib)):
            Y = to_camera(frame.pose, X)
            q = Y @ frame.K.T
            delta = np.linalg.norm(q[:, :2] / q[:, 2:] - frame.pixels[index], axis=1)
            good &= (delta <= 1.3) & (np.abs(Y[:, 2] - frame.depths[index]) <= .008)
        self.fixed.update(ids[good])
        self.events["frozen_mature_landmarks"] += int(good.sum())

    def check_revisit_consistency(self, current, init, proposal):
        """Require separated old anchors and an independently measured recent motion."""
        previous = self.pending_revisit
        if previous is not None and current["time"] - previous[0]["time"] > .45:
            self.pending_revisit = None
            self.events["unconfirmed_revisit_candidates"] += 1
            previous = None
        if proposal is None:
            return None
        self.events["dense_surface_revisit_candidates"] += 1
        if previous is not None:
            packet, prior_init, prior_proposal = previous
            # Both past descriptions must have seen the same current object
            # without reusing the same historical camera/keyframe.
            if abs(proposal[5] - prior_proposal[5]) >= .30:
                if init is not None and prior_init is not None:
                    change = init @ np.linalg.inv(prior_init)
                else:
                    change, _ = fit_step(packet, current, np.random.default_rng(current["id"]))
                if change is not None:
                    predicted = change @ prior_proposal[0]
                    R = proposal[0][:3, :3] @ predicted[:3, :3].T
                    C = np.linalg.inv([proposal[0], predicted])[:, :3, 3]
                    if rotation_deg(R) <= 6 and np.linalg.norm(C[0] - C[1]) <= .025:
                        self.pending_revisit = None
                        self.events["independently_confirmed_revisits"] += 1
                        return proposal
        self.pending_revisit = (current, init, proposal)
        return None

    def process(self, current):
        K = np.linalg.inv(current["inv_K"])
        ids, uv, depths = np.empty(0, int), np.empty((0, 2), np.float32), np.empty(0)
        reanchored = np.empty(0, bool)
        init = None
        if self.previous is None:
            if len(current["xyz"]) < 20:
                self.events["initial_depth_support_missing"] += 1
                return
            init = np.eye(4)
        elif current["time"] - self.previous["time"] <= MAX_BRIDGE_S:
            guess = self.frames[-1]
            matches, uv = propagate(self.previous["image"], guess.pixels, current)
            ids = guess.ids[matches]
            reanchored = np.zeros(len(ids), bool)
            if len(ids) >= 12:
                depths = lift(uv, current["depth"], current["K"], current["inv_K"])[:, 2]
                X = np.array([self.points[i] for i in ids])
                fit = detect_pose(K, X, uv)
                if fit is not None and rotation_deg(fit[0][:3, :3] @ guess.pose[:3, :3].T) <= 20:
                    init = fit[0]
                    self.events["pnp_initializers"] += 1
                else:
                    M, _ = fit_step(self.previous, current, np.random.default_rng(current["id"]))
                    init = M @ guess.pose if M is not None else guess.pose.copy()
                    self.events["metric_initializers" if M is not None else "prior_pose_initializers"] += 1
                if self.direct_keyframe_flow:
                    uv, depths, reanchored = self.recover_direct_patches(current, init, K, ids, uv, depths)

        features, revisit = None, None
        if self.revisits is not None:
            should_save = not self.revisits.bank or current["time"] - self.revisits.bank[-1][1] >= self.revisits.save_interval_s
            if should_save or init is None or len(self.online) % 10 == 0 or self.pending_revisit is not None:
                features = self.revisits.features(current)
                revisit = self.revisits.lookup(current, K, features)
                self.events["descriptor_queries_with_metric_keypoints"] += features is not None
            if self.confirm_revisits:
                revisit = self.check_revisit_consistency(current, init, revisit)
        relocalized = False
        loop_ids = np.empty(0, int)
        if revisit is not None:
            revisit_pose, revisit_uv, revisit_points, revisit_depth, anchor_id, anchor_time, _ = revisit
            self.revisit_log.append({"id": current["id"], "baseline_s": current["time"] - anchor_time,
                                     "anchor_id": anchor_id, "inliers": len(revisit_points), "was_lost": init is None})
            if init is None:
                init = revisit_pose
                ids, uv, depths = np.empty(0, int), np.empty((0, 2), np.float32), np.empty(0)
                reanchored = np.empty(0, bool)
                self.frames.clear()
                self.adjustment_keyframes.clear()
                self.keyframe_images.clear()
                self.events["relocalized"] += 1
                relocalized = True
            else:
                self.events["revisit_constraints"] += 1
            if not self.coverage.enabled or relocalized:
                loop_ids = self.add_points(revisit_points, fixed=True)
                ids, uv, depths = np.r_[ids, loop_ids], np.concatenate([uv, revisit_uv]), np.r_[depths, revisit_depth]
                reanchored = np.r_[reanchored, np.ones(len(loop_ids), bool)]
        if init is None:
            self.events["no_connected_pose"] += 1
            return
        avail = current.get("available_s", current["time"])
        if self.weighted_tracks:
            now = current["time"]
            ages = np.array([now - self.landmark_anchor_time.get(i, now) for i in ids])
            sigma = np.minimum(2.6, 1 + 2.2 * np.maximum(ages - .07, 0))
            sigma[reanchored] = .8
        else:
            sigma = np.ones(len(ids))
        current_frame = TrackFrame(current["id"], current["time"], float(avail) if avail is not None else np.nan,
                                   init, K, ids, uv, depths, sigma,
                                   axial_uncertainty(current, uv, self.config.depth_sigma_m)
                                   if self.weighted_depth or self.scale_only_depth else np.full(len(ids), self.config.depth_sigma_m))
        if self.frames:
            window = self.select_window(current_frame)
            result = self.adjust(window) if len(window) > 1 else None
            if result is None:
                self.events["no_shared_window"] += 1
                for i in loop_ids:
                    self.points.pop(i)
                    self.fixed.discard(i)
                return
            fitted, used_ids, solution = result
            candidate = solution.poses[-1]
            corrected = dict(zip(used_ids, solution.landmarks))
            X = np.array([corrected.get(i, self.points[i]) for i in ids])
            Y = to_camera(candidate, X)
            q = Y @ K.T
            error = np.linalg.norm(q[:, :2] / q[:, 2:] - uv, axis=1)
            inliers = (Y[:, 2] > .10) & (error <= 3.5)
            if inliers.sum() < 12 or inliers.mean() < .50:
                self.events["window_reprojection_gate"] += 1
                for i in loop_ids:
                    self.points.pop(i)
                    self.fixed.discard(i)
                return
            for frame, pose in zip(fitted, solution.poses):
                frame.pose = pose
                self.refined[frame.id] = pose.copy()
                self.refined_at[frame.id] = current_frame.available_s
            self.points.update(zip(used_ids, solution.landmarks))
            ids, uv, depths = ids[inliers], uv[inliers], depths[inliers]
            sigma, reanchored = sigma[inliers], reanchored[inliers]
            current_frame.depth_sigma = current_frame.depth_sigma[inliers]
            self.diagnostics.append({**solution.stats, "id": current["id"], "active_inliers": int(inliers.sum())})
        current_frame.ids, current_frame.pixels, current_frame.depths = self.seed(
            current, current_frame.pose, ids, uv, depths)
        new_ids = current_frame.ids[len(ids):]
        current_frame.pixel_sigma = np.r_[sigma, np.ones(len(new_ids))]
        new_uv = current_frame.pixels[len(ids):]
        new_depth_sigma = (axial_uncertainty(current, new_uv, self.config.depth_sigma_m)
                           if self.weighted_depth or self.scale_only_depth else np.full(len(new_ids), self.config.depth_sigma_m))
        current_frame.depth_sigma = np.r_[current_frame.depth_sigma, new_depth_sigma]
        if self.weighted_tracks:
            for i in np.r_[ids[reanchored], new_ids]:
                self.landmark_anchor_time[i] = current_frame.time
        prefer_learned = self.revisits is not None and self.revisits.descriptor_cache is not None
        if isinstance(self.coverage, HistoricalBundleAdjustment):
            is_keyframe = self.coverage.append(current_frame, revisit, relocalized, point_positions=self.points)
        else:
            is_keyframe = self.coverage.append(current_frame, revisit, relocalized,
                                               wait_for_descriptor=prefer_learned and features is None)
        self.online[current["id"]] = current_frame.pose @ self.coverage.correction()
        self.online_at[current["id"]] = current_frame.available_s
        self.refined[current["id"]] = current_frame.pose.copy()
        self.refined_at[current["id"]] = current_frame.available_s
        self.frames.append(current_frame)
        if self.stable_keyframes:
            self.publish_adjustment_keyframe(current_frame, current)
        history = 1 if self.stable_keyframes else (self.window_size - 1) * self.history_stride + 1
        while len(self.frames) > history:
            if self.freeze_mature and not self.stable_keyframes:
                self.keep_mature_anchors(self.frames[0], current_frame)
            self.frames.popleft()
        retain = {i for frame in [*self.frames, *self.adjustment_keyframes] for i in frame.ids}
        self.points = {i: p for i, p in self.points.items() if i in retain}
        self.landmark_anchor_time = {i: t for i, t in self.landmark_anchor_time.items() if i in retain}
        self.fixed.intersection_update(retain)
        if self.revisits is not None and (is_keyframe or not self.coverage.enabled):
            before = self.revisits.bank[-1][0] if self.revisits.bank else None
            self.revisits.save(current, current_frame.pose, features)
            after = self.revisits.bank[-1][0] if self.revisits.bank else None
            self.events["stored_descriptor_keyframes"] += after != before
        self.previous = current


def run(args):
    tic = time.monotonic()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(4)
    obs, available, entries, scan_rows, limits = replay_inputs(args.job, args.revision)
    mask_grid, stream = None, None
    input_scope = "prepared_common_camera_subset"
    if args.causal_masks:
        from scanforge_server.handheld.adapter import CoordinateSpaces
        from scripts.coverage.segmentation.mask_stream import CausalMaskStream

        stream = CausalMaskStream(args.causal_masks)
        spaces_path = args.job / obs.manifest["spaces"]["path"]
        spaces = CoordinateSpaces(json.loads(spaces_path.read_text(encoding="utf-8")))

        def mask_grid(fid, size):
            return stream.common_grid(fid, obs.by_id[fid].t, spaces, size)

    if args.unmasked_inputs:
        if stream is None:
            raise ValueError("Unmasked input replay needs the timestamped causal mask stream")
        from scripts.coverage.segmentation.export_tracker_inputs import UnmaskedTrackerInputs

        raw = UnmaskedTrackerInputs(args.unmasked_inputs)
        for key in ("bundle_manifest_sha256", "frame_log_sha256"):
            if raw.manifest[key] != stream.manifest[key]:
                raise ValueError("Unmasked inputs and causal masks identify different recordings")
        obs = raw
        entries = raw.info
        available = sorted((f for f in raw.by_id.values() if f.id in scan_rows), key=lambda f: f.t)
        input_scope = "raw_derived_rgb_and_depth_on_full_causal_mask_scan_schedule"

    times = {}
    audit = Counter()
    analysis_size = (args.analysis_width, args.analysis_width * 3 // 4)
    descriptors = np.load(args.aliked_descriptors, allow_pickle=False) if args.aliked_descriptors else None
    try:
        if descriptors is not None and tuple(descriptors["image_size"]) != analysis_size:
            raise ValueError("Learned descriptors must have the same analysis RGB grid")
        tracker = ObjectTracker(args.window_size, args.depth_sigma, args.revisits, args.pose_graph, args.history_stride,
                                args.dense_revisits, args.freeze_mature, descriptors, args.window_iterations,
                                args.stable_keyframes, args.keyframe_period, args.keyframe_angle,
                                args.direct_keyframe_flow, args.initial_damping, args.warp_keyframe_patches,
                                args.weighted_tracks, args.weighted_depth, args.scale_only_depth, args.confirm_revisits,
                                args.global_keyframe_ba)
        for row in available:
            image = image_frame(obs, row.id, entries[row.id], audit, mask_grid=mask_grid,
                                analysis_size=analysis_size)
            if image is not None:
                if args.unmasked_inputs:
                    image["available_s"] = entries[row.id]["available_s"]
                times[row.id] = row.t
                tracker.process(image)
    finally:
        if descriptors is not None:
            descriptors.close()
    known_truth = args.registration.suffix.lower() == ".json"
    if known_truth:
        rows = json.loads(args.registration.read_text(encoding="utf-8"))["frames"]
        reference = {int(r["id"]): T for r in rows
                     if int(r["id"]) in scan_rows and (T := rigid_pose(r["T_CO"])) is not None}
    else:
        reference = load_reference(args.registration, scan_rows)
    ts = [limits[0], *(times[f] for f in tracker.online), limits[1]]
    metric_names = ("observations", "depth_observations", "pixel_median", "pixel_p90",
                    "depth_median_abs_mm", "active_inliers", "accepted_steps")
    residual_metrics = {}
    for key in metric_names:
        values = [row[key] for row in tracker.diagnostics if row[key] is not None]
        residual_metrics[key] = float(np.median(values)) if values else None
    final = tracker.coverage.final(times, tracker.refined)
    measurement_times = np.array([times[i] for i in tracker.online])
    report = dict(input_job=str(args.job), prepared_revision=args.revision, registration=str(args.registration),
                  reference_kind="known_synthetic_pose" if known_truth else "offline_trusted_sfm",
                  analysis_rgb_size=analysis_size,
                  pose_scope="causal_tracker_with_offline_calibration_oracle",
                  input_scope=input_scope,
                  mask_source="timestamp_matched_causal_mask_stream" if stream else "prepared_offline_mask_oracle",
                  rgb_input_frames=len(available),
                  causal_mask_scan_frames=sum(r["id"] in scan_rows and r["status"] == "accepted" and r["strict_gate_active"]
                                               for r in stream.frames) if stream else None,
                  scale_source="recorded_axial_lidar_metres", config=vars(tracker.config),
                  window_cameras=args.window_size, window_history_stride=args.history_stride,
                  stable_adjustment_keyframes=args.stable_keyframes,
                  adjustment_keyframe_period_s=args.keyframe_period if args.stable_keyframes else None,
                  adjustment_keyframe_angle_deg=args.keyframe_angle if args.stable_keyframes else None,
                  direct_keyframe_flow=args.direct_keyframe_flow,
                  weighted_tracks=args.weighted_tracks,
                  weighted_depth=args.weighted_depth,
                  scale_only_depth=args.scale_only_depth,
                  warp_keyframe_patches=args.warp_keyframe_patches,
                  descriptor_revisits_enabled=args.revisits or args.pose_graph, pose_graph_enabled=args.pose_graph,
                  independently_confirm_revisits=args.confirm_revisits,
                  dense_revisits=args.dense_revisits,
                  freeze_mature=args.freeze_mature,
                  revisit_descriptors="fresh_cpu_aliked" if args.aliked_descriptors else
                                      "sift" if args.revisits or args.pose_graph else None,
                  scan_duration_s=limits[1]-limits[0], eligible_frames=len(times), total_rgb_scan_rows=len(scan_rows),
                  tracked=len(tracker.online), longest_no_connected_pose_s=float(np.max(np.diff(ts))),
                  reference_scan_rows=len(reference), reference_eligible_rows=len(set(reference) & set(times)),
                  event_counts=dict(tracker.events), revisit_constraints=tracker.revisit_log,
                  coordinate_audit=dict(audit), window_medians=residual_metrics,
                  chronological=score_pose(reference, tracker.online, times, limits),
                  chronological_relative=score_reference_intervals(reference, tracker.online, times),
                  fixed_lag=score_pose(reference, tracker.refined, times, limits),
                  final_pose_graph=score_pose(reference, final, times, limits) if args.pose_graph else None,
                  final_historical_ba=score_pose(reference, final, times, limits) if args.global_keyframe_ba else None,
                  historical_ba_enabled=args.global_keyframe_ba,
                  historical_ba_events=dict(tracker.coverage.events) if args.global_keyframe_ba else None,
                  keyframe_count=len(tracker.coverage.ids), pose_graph_links=len(tracker.coverage.links),
                  pose_graph_loops=tracker.coverage.loops, pose_graph_updates=tracker.coverage.results,
                  elapsed_s=round(time.monotonic()-tic, 2))
    arrays = dict(frame_ids=np.array(list(tracker.online), int), measurement_times_s=measurement_times,
                  online_T_CO=np.array(list(tracker.online.values())).reshape(-1, 4, 4),
                  online_estimated_at_s=np.array([tracker.online_at[i] for i in tracker.online]),
                  refined_T_CO=np.array([tracker.refined[i] for i in tracker.online]).reshape(-1, 4, 4),
                  refined_estimated_at_s=np.array([tracker.refined_at[i] for i in tracker.online]),
                  graph_final_T_CO=np.array([final[i] for i in tracker.online]).reshape(-1, 4, 4),
                  coverage_keyframe_ids=np.array(tracker.coverage.ids, int),
                  coverage_keyframe_times_s=np.array(tracker.coverage.times),
                  coverage_keyframe_T_CO=np.array(tracker.coverage.poses).reshape(-1, 4, 4),
                  coverage_keyframe_estimated_at_s=np.array(tracker.coverage.updated_at))
    return report, arrays


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("revision")
    parser.add_argument("registration", type=Path, help="trusted registration.npz or synthetic ground-truth poses.json")
    parser.add_argument("--window-size", type=int, choices=range(3, 13), default=8)
    parser.add_argument("--depth-sigma", type=float, default=.007)
    parser.add_argument("--revisits", action="store_true")
    parser.add_argument("--pose-graph", action="store_true")
    parser.add_argument("--global-keyframe-ba", action="store_true")
    parser.add_argument("--dense-revisits", action="store_true")
    parser.add_argument("--freeze-mature", action="store_true")
    parser.add_argument("--aliked-descriptors", type=Path)
    parser.add_argument("--causal-masks", type=Path, help="use only exact accepted masks from this journal (no oracle fallback)")
    parser.add_argument("--unmasked-inputs", type=Path,
                        help="unmasked common-camera RGB and depth on the full causal mask schedule")
    parser.add_argument("--analysis-width", choices=(640, 960, 1280), type=int, default=640)
    parser.add_argument("--history-stride", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--window-iterations", type=int, choices=range(1, 25), default=6)
    parser.add_argument("--stable-keyframes", action="store_true")
    parser.add_argument("--keyframe-period", type=float, default=.30)
    parser.add_argument("--keyframe-angle", type=float, default=7.)
    parser.add_argument("--direct-keyframe-flow", action="store_true")
    parser.add_argument("--warp-keyframe-patches", action="store_true")
    parser.add_argument("--initial-damping", type=float, default=.003)
    parser.add_argument("--weighted-tracks", action="store_true")
    parser.add_argument("--weighted-depth", action="store_true")
    parser.add_argument("--scale-only-depth", action="store_true")
    parser.add_argument("--confirm-revisits", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if not (0 < args.keyframe_period <= 1 and 0 < args.keyframe_angle <= 30):
        parser.error("Adjust keyframe period to (0, 1] s and keyframe angle to (0, 30] degrees")
    if args.direct_keyframe_flow and not args.stable_keyframes:
        parser.error("--direct-keyframe-flow requires --stable-keyframes")
    if args.warp_keyframe_patches and not args.direct_keyframe_flow:
        parser.error("--warp-keyframe-patches requires --direct-keyframe-flow")
    if args.confirm_revisits and not (args.pose_graph or args.revisits):
        parser.error("--confirm-revisits requires descriptor revisit estimation")
    if args.pose_graph and args.global_keyframe_ba:
        parser.error("Compare pose graph and historical BA in separate runs")
    report, arrays = run(args)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.checkpoint:
        np.savez_compressed(args.checkpoint, **arrays)
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
