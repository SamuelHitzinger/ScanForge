"""Causal rear-camera feature odometry with metric depth and an independent gyro prior."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from stationary_inputs import lift, lut_from_spec

# Distant LiDAR returns can anchor visual tracking. Surface coverage itself remains
# capped at 3 m, and a visual pose never synthesizes missing coverage geometry.
MAX_POSE_ANCHOR_DEPTH_M = 4.6


def pose(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def centre(T):
    return -T[:3, :3].T @ T[:3, 3]


def project(X, T, K):
    Y = X @ T[:3, :3].T + T[:3, 3]
    U = Y @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return U[:, :2] / U[:, 2:], Y[:, 2]


@dataclass
class Frame:
    id: int
    time: float
    gray: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    K_depth: np.ndarray
    lens: object
    gyro: np.ndarray  # native optical camera -> motion reference

    def lift(self, xy):
        return lift(xy, self.depth, self.K, self.K_depth, self.lens, max_depth=MAX_POSE_ANCHOR_DEPTH_M)

    def has_coverage_depth(self):
        return np.count_nonzero((self.depth > .10) & (self.depth <= 3)) >= 90


def load_frames(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "frames.json").read_text(encoding="utf-8"))
    for row in metadata["frames"]:
        stem = directory / f"{row['id']:06d}"
        gray = cv2.imread(str(stem.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise OSError(f"Missing rectified image {stem}")
        yield Frame(row["id"], row["time"], gray, np.load(stem.with_suffix(".npy"), allow_pickle=False),
                    np.array(row["K_rgb"]), np.array(row["K_depth"]), lut_from_spec(row["lens"]), np.array(row["gyro_R"]))


def support(uv, image_size, bins=(6, 5)):
    ids = grid_cells(uv, image_size, bins)
    return int((np.bincount(ids, minlength=np.prod(bins)) >= 2).sum())


def grid_cells(uv, image_size, bins):
    h, w = image_size
    bins = np.array(bins)
    coords = np.clip((uv * bins / [w, h]).astype(int), 0, bins-1)
    return coords[:, 0] + coords[:, 1]*bins[0]


def refine(T, X, uv, depth, K, gyro, *, use_depth, fixed_rotation=False, iterations=6):
    R, t = T[:3, :3].copy(), T[:3, 3].copy()
    depth = np.asarray(depth)
    f = np.array([K[0, 0], K[1, 1]])
    c = K[:2, 2]
    for _ in range(iterations):
        Y = X @ R.T + t
        z = Y[:, 2]
        okay = z > .06
        if okay.sum() < 12:
            return None
        Y, z, u, d = Y[okay], z[okay], uv[okay], depth[okay]
        r = Y[:, :2] * f / z[:, None] + c - u
        derivative = np.zeros((len(z), 2, 3))
        derivative[:, 0, 0], derivative[:, 1, 1] = f[0]/z, f[1]/z
        derivative[:, :, 2] = -Y[:, :2]*f / z[:, None]**2
        J = np.concatenate([np.cross(Y[:, None, :], derivative), derivative], axis=2)
        w = np.sqrt(np.minimum(1, 1.6 / np.maximum(.00001, np.linalg.norm(r, axis=1))))
        A = (J * w[:, None, None]).reshape(-1, 6)
        b = (r*w[:, None]).ravel()
        if use_depth:
            has = np.isfinite(d)
            # Soften far/noisier depth and reject independent range disagreement robustly.
            sigma = .004 + .014*d[has]**2
            zd = (z[has] - d[has]) / sigma
            jw = np.sqrt(np.minimum(1, 2 / np.maximum(.00001, abs(zd))))
            dz = np.zeros((has.sum(), 6))
            dz[:, 0], dz[:, 1], dz[:, 5] = Y[has, 1], -Y[has, 0], 1
            A = np.r_[A, dz*(jw/sigma)[:, None]]
            b = np.r_[b, zd*jw]
        if fixed_rotation:
            A = A[:, 3:]
        else:
            # Limit visual rotation around an independent attitude measurement.
            orientation_limit = np.deg2rad(.55)
            gyro_error = Rotation.from_matrix(R @ gyro.T).as_rotvec() / orientation_limit
            A = np.r_[A, np.c_[np.eye(3) / orientation_limit, np.zeros((3, 3))]]
            b = np.r_[b, gyro_error]
        dx = np.linalg.solve(A.T @ A + np.eye(A.shape[1])*1e-6, -A.T @ b)
        if np.linalg.norm(dx) < 1e-6:
            break
        if fixed_rotation:
            t += dx
        else:
            update = Rotation.from_rotvec(dx[:3]).as_matrix()
            R, t = update @ R, update @ t + dx[3:]
    return pose(R, t)


def gyro_hypothesis(X, xy, K, R):
    """Estimate translation from two known-depth image landmarks and a measured rotation."""
    rx, ry = ((xy - K[:2, 2]) / K[[0, 1], [0, 1]]).T
    q = X @ R.T
    design = np.zeros((len(X), 2, 3))
    design[:, 0, 0], design[:, 1, 1] = 1, 1
    design[:, 0, 2], design[:, 1, 2] = -rx, -ry
    rhs = np.c_[q[:, 2]*rx-q[:, 0], q[:, 2]*ry-q[:, 1]]
    choices = np.random.default_rng(7).integers(0, len(X), (72, 2))
    choices = choices[np.linalg.norm(xy[choices[:, 0]]-xy[choices[:, 1]], axis=1) > 35]
    if not len(choices):
        return None
    A = design[choices].reshape(-1, 4, 3)
    B = rhs[choices].reshape(-1, 4, 1)
    At = A.transpose(0, 2, 1)
    candidates = np.linalg.solve(At @ A, At @ B)[..., 0]
    Y = q[None] + candidates[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        predicted = Y[:, :, :2] * K[[0, 1], [0, 1]] / Y[:, :, 2:] + K[:2, 2]
    residual = np.linalg.norm(predicted - xy[None], axis=2)
    inliers = (Y[:, :, 2] > .10) & (residual <= 4.)
    agreement = inliers.sum(axis=1)
    best = np.argmax(agreement)
    return pose(R, candidates[best]), np.flatnonzero(inliers[best])


@dataclass
class Fit:
    T: np.ndarray
    use: np.ndarray
    inliers: int
    residual_px: float
    range_matches: int
    range_residual_m: float | None


def fit_pose(frame, X, xy, guess, *, use_depth=True, fixed_rotation=False, closing=False, gyro_seed_only=False):
    minimum = 26 if closing else 16
    if len(X) < minimum:
        return None, "few_feature_matches"
    gyro = guess[:3, :3]
    measured = frame.lift(xy)[:, 2]
    reason = "weak_reprojection_consensus"
    if not gyro_seed_only:
        success, r, t, inliers = cv2.solvePnPRansac(X, xy, frame.K, None, iterationsCount=90,
            reprojectionError=2.4, confidence=.997, flags=cv2.SOLVEPNP_EPNP)
        if success and inliers is not None and len(inliers) >= minimum and len(inliers)/len(X) >= (.55 if closing else .45):
            R = cv2.Rodrigues(r)[0]
            if Rotation.from_matrix(R @ gyro.T).magnitude() <= np.deg2rad(4):
                start = pose(gyro if fixed_rotation else R, -gyro @ centre(pose(R, t.ravel())) if fixed_rotation else t.ravel())
                fit, reason = verify_fit(frame, X, xy, start, inliers.ravel(), measured, gyro, minimum,
                                        use_depth, fixed_rotation, closing)
                if fit is not None:
                    return fit, reason
            else:
                reason = "rotation_disagrees_with_gyro"
    if not closing or gyro_seed_only:
        candidate = gyro_hypothesis(X, xy, frame.K, gyro)
        if candidate is not None and len(candidate[1]) >= minimum and len(candidate[1])/len(X) >= (.55 if closing else .45):
            for fixed in (True,) if fixed_rotation else (False, True):
                fit, alternative = verify_fit(frame, X, xy, *candidate, measured, gyro, minimum,
                                              use_depth, fixed, closing)
                if fit is not None:
                    return fit, "accepted_fixed_gyro" if fixed else "accepted_gyro_hypothesis"
            return None, alternative
    return None, reason


def verify_fit(frame, X, xy, start, indices, measured, gyro, minimum, use_depth, fixed_rotation, closing):
    refined = refine(start, X[indices], xy[indices], measured[indices], frame.K, gyro,
                     use_depth=use_depth, fixed_rotation=fixed_rotation)
    if refined is None:
        return None, "invalid_refinement"
    correction = Rotation.from_matrix(refined[:3, :3] @ gyro.T).magnitude()
    if correction > np.deg2rad(4):
        return None, "rotation_disagrees_with_gyro"
    p, z = project(X, refined, frame.K)
    residual = np.linalg.norm(p-xy, axis=1)
    depth_compatible = ~np.isfinite(measured) | (abs(z-measured) < np.maximum(.025, .05*measured**2))
    keep = (z > .10) & (residual < 2.6) & depth_compatible
    if keep.sum() < minimum or keep.mean() < (.50 if closing else .4):
        return None, "poor_final_consensus"
    # A loop has an independent current metric crosscheck. Pure 2D local support
    # can persist through holes in the depth stream once landmarks have depth.
    both = keep & np.isfinite(measured)
    range_error = float(np.median(abs(z[both] - measured[both]))) if both.any() else None
    if support(xy[keep], frame.gray.shape) < 4:
        if closing or not fixed_rotation or not concentrated_support(
                xy[keep], z[keep], measured[keep], range_error, frame.K, use_depth):
            return None, "narrow_final_support"
    if closing and (both.sum() < 15 or range_error is None or range_error > .013):
        return None, "loop_depth_disagrees"
    return Fit(refined, keep, int(keep.sum()), float(np.median(residual[keep])), int(both.sum()), range_error), "accepted"


def concentrated_support(xy, z, depth, range_error, K, use_depth):
    """Accept narrower support only when gyro plus features and range directly constrain translation."""
    if len(xy) < 20:
        return False
    spread = np.linalg.svd(xy-xy.mean(0), compute_uv=False) / np.sqrt(len(xy))
    if spread[1] < 10:
        return False
    focal = K[[0, 1], [0, 1]]
    J = np.zeros((len(xy), 2, 3))
    J[:, 0, 0], J[:, 1, 1] = focal[0]/z, focal[1]/z
    J[:, :, 2] = -(xy-K[:2, 2])/z[:, None]
    H = J.reshape(-1, 3).T @ J.reshape(-1, 3)
    if use_depth and range_error is not None and range_error <= .009:
        d = depth[np.isfinite(depth)]
        if len(d) >= 12:
            H[2, 2] += np.sum(1 / (.004 + .014*d*d)**2)
    eigenvalues = np.linalg.eigvalsh(H)
    return bool(eigenvalues[0] / eigenvalues[-1] >= .008)


def flow(a, b, uv, predicted):
    xy0 = np.asarray(uv, np.float32).reshape(-1, 2)
    predicted = np.array(predicted, np.float32, order="C", copy=True).reshape(-1, 2)
    h, w = b.shape
    valid = (np.isfinite(predicted).all(axis=1) & (predicted[:, 0] >= -10) & (predicted[:, 0] < w+10)
             & (predicted[:, 1] >= -10) & (predicted[:, 1] < h+10))
    ids = np.flatnonzero(valid)
    if not len(ids):
        return ids, xy0[:0]
    lk = dict(winSize=(23, 23), maxLevel=3, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, .015),
              flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    xy1, good_f, _ = cv2.calcOpticalFlowPyrLK(a, b, xy0[ids], predicted[ids], **lk)
    back, good_b, _ = cv2.calcOpticalFlowPyrLK(b, a, xy1, xy0[ids].copy(), **lk)
    x, y = xy1.T
    keep = ((good_f.ravel() != 0) & (good_b.ravel() != 0) & (np.linalg.norm(back-xy0[ids], axis=1) < 1.25)
            & (x >= 5) & (x < w-5) & (y >= 5) & (y < h-5))
    return ids[keep], xy1[keep]


@dataclass
class Keyframe:
    time: float
    T: np.ndarray
    descriptors: np.ndarray
    points: np.ndarray
    source_id: int


@dataclass
class Observation:
    frame: Frame
    T: np.ndarray
    xy: np.ndarray
    ids: np.ndarray


@dataclass
class Tracks:
    frame: Frame
    xy: np.ndarray
    ids: np.ndarray


class Frontend:
    def __init__(self, *, use_depth=True, loop=True, fixed_rotation=False, absolute_gyro=True, gyro_seed_only=False):
        self.use_depth = use_depth
        self.loop = loop
        self.fixed_rotation = fixed_rotation
        self.absolute_gyro = absolute_gyro
        self.gyro_seed_only = gyro_seed_only
        self.anchor_gyro = None
        self.landmarks = {}
        self.new_id = 0
        self.last = None
        self.previous = None
        self.pending = None
        self.keyframes = []
        self.orb = cv2.ORB_create(nfeatures=900, edgeThreshold=16, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.counts = Counter()
        self.closures = []
        self.fit_diagnostics = []
        self.last_mode = "withheld"

    def describe(self, gray):
        points, descriptors = self.orb.detectAndCompute(gray, None)
        uv = np.array([p.pt for p in points], dtype=np.float32).reshape(-1, 2)
        return uv, descriptors

    def replenish(self, frame, T, xy, ids):
        bins = (8, 6)
        have = np.bincount(grid_cells(xy, frame.gray.shape, bins), minlength=np.prod(bins))
        if len(xy) >= 435 and np.count_nonzero(have >= 8) >= 28:
            return xy, ids
        detected = cv2.goodFeaturesToTrack(frame.gray, maxCorners=1800, qualityLevel=.002, minDistance=6, blockSize=5)
        if detected is None:
            return xy, ids
        detected = detected.reshape(-1, 2)
        if len(xy):
            detected = detected[cKDTree(xy).query(detected)[0] >= 7]
        points = frame.lift(detected)
        valid = np.isfinite(points).all(axis=1)
        detected, points = detected[valid], points[valid]
        cells = grid_cells(detected, frame.gray.shape, bins)
        # Preserve scene-wide constraints as stronger corners leave the field of view.
        chosen = []
        for i, cell in enumerate(cells):
            if have[cell] < 18:
                chosen.append((have[cell], i))
                have[cell] += 1
        chosen = [i for _, i in sorted(chosen)[:650-len(xy)]]
        detected, points = detected[chosen], points[chosen]
        fresh = np.arange(self.new_id, self.new_id+len(points), dtype=int)
        self.new_id += len(points)
        locations = (points-T[:3, 3]) @ T[:3, :3]
        self.landmarks.update(zip(fresh, locations))
        return np.concatenate([xy, detected]), np.r_[ids, fresh]

    def prediction(self, frame):
        prev = self.last
        R = (frame.gyro.T @ self.anchor_gyro if self.absolute_gyro
             else (prev.T[:3, :3].T @ prev.frame.gyro.T @ frame.gyro).T)
        c = centre(prev.T)
        if self.previous and frame.time-prev.frame.time <= .35:
            dt = max(.01, prev.frame.time-self.previous.frame.time)
            step = (c-centre(self.previous.T)) * (frame.time-prev.frame.time) / dt
            c = c + step * min(1, .065/max(1e-6, np.linalg.norm(step)))
        return pose(R, -R @ c)

    def local(self, frame, prediction):
        sources = ([self.pending] if self.pending is not None else []) + [self.last]
        carried = None
        reason = "local_gap"
        for source in sources:
            if not 0 < frame.time-source.frame.time <= .75 or len(source.ids) < 16:
                continue
            X = np.array([self.landmarks[i] for i in source.ids])
            predicted, _ = project(X, prediction, frame.K)
            links, xy = flow(source.frame.gray, frame.gray, source.xy, predicted)
            ids = source.ids[links]
            fit, reason = fit_pose(frame, X[links], xy, prediction, use_depth=self.use_depth,
                                   fixed_rotation=self.fixed_rotation, gyro_seed_only=self.gyro_seed_only)
            if fit is not None:
                if source is self.pending:
                    self.counts["recovered_carried_tracks"] += 1
                return fit, xy, ids, reason
            if len(ids) >= 16 and (carried is None or len(ids) > len(carried.ids)):
                carried = Tracks(frame, xy, ids)
        # Keep only feature associations through a failed solve. This does not create
        # a pose or a new landmark, even if the next solve can verify the link.
        self.pending = carried
        return None, None, None, reason

    def keyframe(self, frame, T, description=None):
        if not self.loop:
            return
        if self.keyframes and frame.time-self.keyframes[-1].time < .65:
            return
        uv, descriptors = self.describe(frame.gray) if description is None else description
        if descriptors is None:
            return
        points = frame.lift(uv)
        valid = np.isfinite(points).all(axis=1)
        if valid.sum() < 36:
            return
        world = (points[valid]-T[:3, 3]) @ T[:3, :3]
        self.keyframes.append(Keyframe(frame.time, T.copy(), descriptors[valid], world, frame.id))
        if len(self.keyframes) > 100:
            self.keyframes.pop(1)  # Keep the first view available for a full-turn return.

    def relocalize(self, frame, prediction, description, lost, *, minimum_age=3.5):
        uv, descriptors = description
        if descriptors is None:
            return None
        t = centre(prediction)
        viable = []
        for key in self.keyframes:
            age = frame.time-key.time
            turn = Rotation.from_matrix(key.T[:3, :3] @ prediction[:3, :3].T).magnitude()
            distance = np.linalg.norm(centre(key.T)-t)
            if age >= (0.0 if lost else minimum_age) and turn < np.deg2rad(24) and distance < (.32 if lost else .15):
                viable.append((age, turn + distance*2, key))
        results = []
        for _, _, key in sorted(viable, key=lambda item: item[1])[:5]:
            matches = self.matcher.knnMatch(key.descriptors, descriptors, k=2)
            reverse = {m.queryIdx: m.trainIdx for m in self.matcher.match(descriptors, key.descriptors)}
            matches = [m for row in matches if len(row) == 2 for m, n in [row]
                       if m.distance < 64 and m.distance < .77*n.distance and reverse.get(m.trainIdx) == m.queryIdx]
            points, pixels = key.points[[m.queryIdx for m in matches]], uv[[m.trainIdx for m in matches]]
            fit, _ = fit_pose(frame, points, pixels, prediction, use_depth=self.use_depth,
                              fixed_rotation=self.fixed_rotation, closing=True, gyro_seed_only=self.gyro_seed_only)
            if fit is not None:
                results.append((fit, points[fit.use], pixels[fit.use], key))
        if not results:
            return None
        results.sort(key=lambda result: result[0].inliers, reverse=True)
        best = results[0]
        if len(results) > 1:
            first, second = best[0], results[1][0]
            if second.inliers >= .9*first.inliers and np.linalg.norm(centre(first.T)-centre(second.T)) > .06:
                return None
        return best

    def step(self, frame):
        self.last_mode = "withheld"
        description = None
        if self.last is None:
            T = np.eye(4)
            xy, ids = np.empty((0, 2), np.float32), np.empty(0, int)
            self.counts["seed"] += 1
        else:
            previous = self.last
            prediction = self.prediction(frame)
            fit, xy, ids, reason = self.local(frame, prediction)
            self.counts[reason] += 1
            verified_loop = False
            attempt_loop = (self.loop and self.keyframes and (fit is None or frame.time-self.keyframes[-1].time > .5))
            if attempt_loop:
                description = self.describe(frame.gray)
                out = self.relocalize(frame, prediction, description, fit is None)
                if out is not None:
                    verified_loop = True
                    loop_fit, points, pixels, key = out
                    delta = float(np.linalg.norm(centre(loop_fit.T)-centre(fit.T))) if fit is not None else None
                    # A known view near the current trigger is a bridge through a lost
                    # frame; longer returns also provide an independently observed loop.
                    self.closures.append(dict(frame=frame.id, keyframe=key.source_id, seconds=frame.time-key.time,
                        metric_shift_m=delta, inliers=loop_fit.inliers, depth_m=loop_fit.range_residual_m))
                    self.counts["verified_keyframe_link"] += 1
                    fit, xy = loop_fit, pixels
                    ids = np.arange(self.new_id, self.new_id+len(points), dtype=int)
                    self.new_id += len(points)
                    self.landmarks.update(zip(ids, points))
                    # Loop fitting output is already filtered to these IDs/pixels.
                    fit = Fit(fit.T, np.ones(len(ids), bool), fit.inliers, fit.residual_px, fit.range_matches, fit.range_residual_m)
            if fit is None:
                return None
            if np.linalg.norm(centre(fit.T)-centre(previous.T)) > max(.08, (frame.time-previous.frame.time)*.5) and not verified_loop:
                self.counts["implausible_centre_step"] += 1
                return None
            T, xy, ids = fit.T, xy[fit.use], ids[fit.use]
            self.fit_diagnostics.append((fit.inliers, fit.residual_px, fit.range_residual_m))

        xy, ids = self.replenish(frame, T, xy, ids)
        if len(ids) < 16 or support(xy, frame.gray.shape) < 4:
            self.counts["insufficient_landmark_seed"] += 1
            return None
        self.keyframe(frame, T, description)
        if self.anchor_gyro is None:
            self.anchor_gyro = frame.gyro.copy()
        self.previous, self.last = self.last, Observation(frame, T, xy, ids)
        self.pending = None
        self.landmarks = {i: self.landmarks[i] for i in ids}
        self.last_mode = ("rgbd" if self.previous is None or (fit.range_matches > 0 and self.use_depth) else "mapped_rgb")
        return T
