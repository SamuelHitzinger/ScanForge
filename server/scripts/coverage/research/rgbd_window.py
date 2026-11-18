"""Small metric RGB-D bundle adjustment window with a fixed SE(3) gauge.

Poses map object/world coordinates to OpenCV camera coordinates. Each RGB
measurement contributes one pixel pair. A finite depth adds a noisy axial
range measurement of that same landmark. NaN depth leaves an RGB-only factor.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class WindowConfig:
    pixel_sigma: float = 1.0
    depth_sigma_m: float = 0.007
    robust_sigma: float = 2.5
    max_iterations: int = 6
    initial_damping: float = 0.003
    minimum_z_m: float = 0.05

    def __post_init__(self):
        if (any(not math.isfinite(s) or s <= 0 for s in (
                self.pixel_sigma, self.depth_sigma_m, self.robust_sigma, self.initial_damping, self.minimum_z_m))
                or type(self.max_iterations) is not int or self.max_iterations < 1):
            raise ValueError("Window solver settings must be positive and finite")


@dataclass(frozen=True)
class WindowFit:
    poses: np.ndarray
    landmarks: np.ndarray
    stats: dict


def _evaluate(T, X, cameras, landmarks, uv, depth, intrinsics, pixel_sigma, depth_sigma, config):
    rotations, translations = T[cameras, :3, :3], T[cameras, :3, 3]
    Y = np.einsum("nij,nj->ni", rotations, X[landmarks]) + translations
    K = intrinsics[cameras]
    z = Y[:, 2]
    q = np.einsum("nij,nj->ni", K[:, :2], Y)
    denominator = np.maximum(z, config.minimum_z_m)
    reprojection = q / denominator[:, None] - uv
    z_error = np.where(np.isfinite(depth), z - depth, 0.0)
    rp = reprojection / pixel_sigma[:, None]
    rz = z_error / depth_sigma
    squared_rp = (rp ** 2).sum(axis=1)
    scale2 = config.robust_sigma ** 2
    robust_rp = np.sqrt(1 + squared_rp / scale2)
    robust_rz = np.sqrt(1 + rz ** 2 / scale2)
    cost = float(scale2 * (robust_rp + robust_rz - 2).sum())
    return Y, np.c_[rp, rz], robust_rp, robust_rz, cost, reprojection, z_error


def _jacobians(Y, rotations, K, has_depth, free_camera, free_landmark, pixel_sigma, depth_sigma, config):
    x, y, z = Y.T
    if np.any(z <= config.minimum_z_m):
        raise ValueError("An active landmark is behind the camera near limit")
    n = len(Y)
    projection = np.zeros((n, 3, 3))
    projection[:, :2] = K[:, :2] / z[:, None, None]
    projection[:, :2, 2] -= np.einsum("nij,nj->ni", K[:, :2], Y) / z[:, None] ** 2
    projection[:, :2] /= pixel_sigma[:, None, None]
    projection[:, 2, 2] = has_depth / depth_sigma
    tangent = np.zeros((n, 3, 6))
    tangent[:, 0, 1], tangent[:, 0, 2] = z, -y
    tangent[:, 1, 0], tangent[:, 1, 2] = -z, x
    tangent[:, 2, 0], tangent[:, 2, 1] = y, -x
    tangent[:, :, 3:] = np.eye(3)
    return ((projection @ tangent) * free_camera[:, None, None],
            (projection @ rotations) * free_landmark[:, None, None])


def _normal_equations(residuals, J_c, J_l, cameras, landmarks, camera_count, landmark_count):
    H_c = np.zeros((camera_count, 6, 6))
    H_l = np.zeros((landmark_count, 3, 3))
    g_c = np.zeros((camera_count, 6))
    g_l = np.zeros((landmark_count, 3))
    shared = np.zeros((landmark_count, camera_count, 3, 6))
    cT, lT = np.swapaxes(J_c, 1, 2), np.swapaxes(J_l, 1, 2)
    np.add.at(H_c, cameras, cT @ J_c)
    np.add.at(H_l, landmarks, lT @ J_l)
    np.add.at(g_c, cameras, (cT @ residuals[..., None])[..., 0])
    np.add.at(g_l, landmarks, (lT @ residuals[..., None])[..., 0])
    np.add.at(shared, (landmarks, cameras), lT @ J_c)
    return H_c, H_l, g_c, g_l, shared.transpose(0, 2, 1, 3).reshape(landmark_count, 3, camera_count * 6)


def _schur_step(H_c, H_l, g_c, g_l, shared, damping, free):
    """Eliminate independent 3x3 landmark blocks before solving camera increments."""
    c, l = np.arange(6), np.arange(3)
    damp_l = H_l.copy()
    damp_l[:, l, l] += damping * np.maximum(H_l[:, l, l], 1.0)
    inv_l = np.linalg.inv(damp_l)
    cross = shared.reshape(-1, shared.shape[2])
    back = (inv_l @ shared).reshape(cross.shape)
    back_gradient = np.einsum("nij,nj->ni", inv_l, g_l).ravel()
    camera_block = np.zeros((H_c.shape[0] * 6, H_c.shape[0] * 6))
    for i, H in enumerate(H_c):
        block = slice(6 * i, 6 * (i + 1))
        camera_block[block, block] = H
        camera_block[6 * i + c, 6 * i + c] += damping * np.maximum(H[c, c], 1.0)
    rhs = -g_c.ravel() + cross.T @ back_gradient
    schur = camera_block - cross.T @ back
    dc = np.zeros_like(rhs)
    dc[free] = np.linalg.solve(schur[np.ix_(free, free)], rhs[free])
    dl = (-back_gradient - back @ dc).reshape(g_l.shape)
    return dc.reshape(-1, 6), dl


def _updated(T, dc):
    rotations = Rotation.from_rotvec(dc[:, :3]).as_matrix()
    out = T.copy()
    out[:, :3, :3] = rotations @ T[:, :3, :3]
    out[:, :3, 3] = np.einsum("nij,nj->ni", rotations, T[:, :3, 3]) + dc[:, 3:]
    return out


def _choose_rgb_scale(T, X, fixed_camera, baseline):
    """Fix the scale gauge of an RGB-only solution without changing its reprojections."""
    i, j, length = baseline
    R = T[:, :3, :3]
    centres = -np.einsum("nji,nj->ni", R, T[:, :3, 3])
    span = np.linalg.norm(centres[j] - centres[i])
    if span < 1e-9:
        raise ValueError("RGB-only scale anchor needs distinct camera centres")
    origin = centres[fixed_camera]
    scale = length / span
    adjusted = origin + (centres - origin) * scale
    result = T.copy()
    result[:, :3, 3] = -np.einsum("nij,nj->ni", R, adjusted)
    result[fixed_camera] = T[fixed_camera]
    return result, origin + (X - origin) * scale


def optimize_window(poses, landmarks, camera_indices, landmark_indices, pixels, depth_m, K,
                    *, fixed_cameras=(0,), fixed_landmarks=(), pixel_sigma=None, depth_sigma_m=None,
                    baseline_prior=None, config=None):
    """Refine 3-D landmarks and their observing cameras.

    Inputs are compact arrays. Every camera/landmark in the arrays must have a
    measurement. The caller keeps the window connected to a fixed camera and
    provides metric depth or fixed metric landmarks. Pixel and axial standard
    deviations may be scalars or one value per measurement. Inputs are copied.
    An independently known camera separation (i, j, metres) can instead
    constrain scale for RGB-only evaluation.
    """
    config = config or WindowConfig()
    T, X = np.array(poses, float, copy=True), np.array(landmarks, float, copy=True)
    cameras, points = np.asarray(camera_indices, int), np.asarray(landmark_indices, int)
    uv, depth = np.asarray(pixels, float), np.asarray(depth_m, float)
    intrinsics = np.broadcast_to(np.asarray(K, float), (len(T), 3, 3))
    n = len(cameras)
    if (T.shape != (len(T), 4, 4) or X.shape != (len(X), 3) or len(T) < 1 or len(X) < 1
            or cameras.shape != (n,) or points.shape != (n,) or uv.shape != (n, 2) or depth.shape != (n,)
            or n == 0 or not np.isfinite(T).all() or not np.isfinite(X).all()
            or not np.isfinite(uv).all() or not np.isfinite(intrinsics).all()
            or not np.allclose(intrinsics[:, 2], [0, 0, 1])
            or np.min(cameras) < 0 or np.max(cameras) >= len(T)
            or np.min(points) < 0 or np.max(points) >= len(X)
            or np.any(np.bincount(cameras, minlength=len(T)) == 0)
            or np.any(np.bincount(points, minlength=len(X)) == 0)):
        raise ValueError("Invalid or unused camera, landmark or measurement")
    valid_depth = np.isfinite(depth)
    if np.any(depth[valid_depth] <= config.minimum_z_m):
        raise ValueError("Finite axial depths must be in front of the near limit")
    sigma = np.broadcast_to(np.asarray(config.depth_sigma_m if depth_sigma_m is None else depth_sigma_m, float), (n,))
    if np.any(~np.isfinite(sigma[valid_depth]) | (sigma[valid_depth] <= 0)):
        raise ValueError("Depth standard deviations must be positive and finite")
    sigma = np.where(valid_depth, sigma, 1.0)
    pixel_sigma = np.broadcast_to(np.asarray(config.pixel_sigma if pixel_sigma is None else pixel_sigma, float), (n,))
    if np.any(~np.isfinite(pixel_sigma) | (pixel_sigma <= 0)):
        raise ValueError("Pixel standard deviations must be positive and finite")
    fixed_cameras, fixed_landmarks = np.asarray(fixed_cameras, int), np.asarray(fixed_landmarks, int)
    if baseline_prior is not None:
        i, j, length = baseline_prior
        if (type(i) is not int or type(j) is not int or not 0 <= i < j < len(T)
                or not math.isfinite(length) or length <= 0 or valid_depth.any()
                or len(fixed_landmarks) or len(fixed_cameras) != 1):
            raise ValueError("Invalid metric baseline prior")
    if (not len(fixed_cameras) or np.any((fixed_cameras < 0) | (fixed_cameras >= len(T)))
            or np.any((fixed_landmarks < 0) | (fixed_landmarks >= len(X)))
            or not (valid_depth.any() or len(fixed_landmarks) or len(fixed_cameras) > 1 or baseline_prior is not None)):
        raise ValueError("Window requires a fixed pose gauge and metric constraints")
    reachable = np.zeros(len(T), bool)
    reachable[fixed_cameras] = True
    while not reachable.all():
        visible_points = np.unique(points[reachable[cameras]])
        connected = reachable.copy()
        connected[cameras[np.isin(points, visible_points)]] = True
        if np.array_equal(connected, reachable):
            raise ValueError("Window has a camera component disconnected from the gauge")
        reachable = connected
    free_c, free_l = np.ones(len(T), bool), np.ones(len(X), bool)
    free_c[fixed_cameras], free_l[fixed_landmarks] = False, False
    free = np.flatnonzero(np.repeat(free_c, 6))
    if baseline_prior is not None:
        T, X = _choose_rgb_scale(T, X, fixed_cameras[0], baseline_prior)
    current = _evaluate(T, X, cameras, points, uv, depth, intrinsics, pixel_sigma, sigma, config)
    if np.min(current[0][:, 2]) <= config.minimum_z_m:
        raise ValueError("Initial window contains a landmark behind the near limit")
    initial_cost = cost = current[4]
    damping, accepted = config.initial_damping, 0
    for _ in range(config.max_iterations):
        Y, residuals, wrp, wrz = current[:4]
        Jc, Jl = _jacobians(Y, T[cameras, :3, :3], intrinsics[cameras],
                            valid_depth, free_c[cameras], free_l[points], pixel_sigma, sigma, config)
        weights = 1 / np.sqrt(np.c_[wrp, wrp, wrz])
        normal = _normal_equations(residuals * weights, Jc * weights[..., None], Jl * weights[..., None],
                                  cameras, points, len(T), len(X))
        dc, dl = _schur_step(*normal, damping, free)
        candidate_T, candidate_X = _updated(T, dc), X + dl
        if baseline_prior is not None:
            candidate_T, candidate_X = _choose_rgb_scale(candidate_T, candidate_X, fixed_cameras[0], baseline_prior)
        attempt = _evaluate(candidate_T, candidate_X, cameras, points, uv, depth, intrinsics, pixel_sigma, sigma, config)
        attempt_cost = attempt[4]
        if np.min(attempt[0][:, 2]) > config.minimum_z_m and attempt_cost < cost:
            T, X, current = candidate_T, candidate_X, attempt
            damping = max(damping * 0.3, 1e-8)
            accepted += 1
            improvement, cost = cost - attempt_cost, attempt_cost
            if improvement <= 1e-6 * max(cost, 1.0):
                break
        else:
            damping *= 8
    pixel_residuals = np.linalg.norm(current[5], axis=1)
    return WindowFit(T, X, {
        "cost_initial": initial_cost, "cost_final": cost, "accepted_steps": accepted,
        "pixel_median": float(np.median(pixel_residuals)), "pixel_p90": float(np.quantile(pixel_residuals, 0.9)),
        "depth_median_abs_mm": float(1000 * np.median(np.abs(current[6][valid_depth]))) if valid_depth.any() else None,
        "observations": n, "depth_observations": int(valid_depth.sum()),
    })
