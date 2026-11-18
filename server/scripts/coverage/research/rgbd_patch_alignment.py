"""Plane-induced patch reprojection followed by gain-robust residual alignment."""
from __future__ import annotations

import cv2
import numpy as np


def plane_homographies(source_K, current_K, relative, points, normals):
    """Map source image rays on each measured local plane into the current image."""
    signed_distance = np.einsum("ij,ij->i", points, normals)
    if np.any(np.abs(signed_distance) < 1e-7):
        raise ValueError("Plane touches the source camera centre")
    outer = relative[:3, 3][None, :, None] * normals[:, None, :] / signed_distance[:, None, None]
    return current_K @ (relative[:3, :3] + outer) @ np.linalg.inv(source_K)


def _sample(image, coordinates):
    x, y = coordinates.transpose(2, 0, 1)
    return cv2.remap(image, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)


def align_plane_patches(source_image, current_image, source_uv, source_K, current_K, relative, points, normals):
    """Return indices and current pixels after a bounded subpixel translation fit.

    Every reference patch is independently warped according to its local
    plane. A change in brightness offset or contrast is estimated per patch.
    Pixels must pass patch texture, conditioning, gain and correlation gates.
    """
    h, w = current_image.shape
    H = plane_homographies(source_K, current_K, relative, points, normals)
    p = np.einsum("nij,nj->ni", H, np.c_[source_uv, np.ones(len(source_uv))])
    centres = p[:, :2] / p[:, 2:]
    keep = (np.isfinite(centres).all(axis=1) & (p[:, 2] > .02)
            & (centres[:, 0] >= 12) & (centres[:, 0] < w - 12)
            & (centres[:, 1] >= 12) & (centres[:, 1] < h - 12))
    source_ids = np.flatnonzero(keep)
    if not len(source_ids):
        return source_ids, np.empty((0, 2), np.float32)
    centres, supported_H = centres[keep], H[keep]
    yy, xx = np.mgrid[-4:5, -4:5]
    current_grid = centres[:, None] + np.c_[xx.ravel(), yy.ravel()]
    rays = np.concatenate([current_grid, np.ones((*current_grid.shape[:2], 1))], axis=2)
    projected = rays @ np.linalg.inv(supported_H).transpose(0, 2, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        source_grid = projected[..., :2] / projected[..., 2:]
    source_h, source_w = source_image.shape
    complete = ((source_grid[..., 0] >= 1) & (source_grid[..., 0] < source_w - 2)
                & (source_grid[..., 1] >= 1) & (source_grid[..., 1] < source_h - 2)).all(axis=1)
    if not complete.any():
        return np.empty(0, int), np.empty((0, 2), np.float32)
    source_ids, centres, current_grid = source_ids[complete], centres[complete], current_grid[complete]
    template = _sample(source_image.astype(np.float32), source_grid[complete])
    template -= template.mean(axis=1, keepdims=True)
    template_square = np.maximum((template ** 2).sum(axis=1), 1.0)
    current_image = current_image.astype(np.float32)
    dx = cv2.Sobel(current_image, cv2.CV_32F, 1, 0, ksize=3, scale=1. / 8)
    dy = cv2.Sobel(current_image, cv2.CV_32F, 0, 1, ksize=3, scale=1. / 8)
    shift = np.zeros_like(centres)
    conditioned = np.ones(len(shift), bool)
    for _ in range(7):
        grid = current_grid + shift[:, None]
        values = _sample(current_image, grid)
        values -= values.mean(axis=1, keepdims=True)
        gain = np.clip((values * template).sum(axis=1) / template_square, .4, 2.5)
        error = values - gain[:, None] * template
        gradients = np.stack([_sample(dx, grid), _sample(dy, grid)], axis=2)
        gradients -= gradients.mean(axis=1, keepdims=True)
        weights = 1 / np.maximum(1, np.abs(error) / 9.)
        transpose = gradients.transpose(0, 2, 1)
        normal = transpose @ (weights[..., None] * gradients)
        gradient = (transpose @ (weights * error)[..., None])[..., 0]
        eigen = np.linalg.eigvalsh(normal)
        conditioned = (eigen[:, 0] >= 6) & (eigen[:, 0] >= .014 * eigen[:, 1])
        delta = -np.linalg.solve(normal + np.eye(2)[None] * .01, gradient[..., None])[..., 0]
        length = np.linalg.norm(delta, axis=1)
        shift[conditioned] += delta[conditioned] / np.maximum(1, length[conditioned])[:, None]
        shift = np.clip(shift, -5., 5.)
        if not conditioned.any() or np.max(length[conditioned]) < .025:
            break
    sample = _sample(current_image, current_grid + shift[:, None])
    sample -= sample.mean(axis=1, keepdims=True)
    cross = (sample * template).sum(axis=1)
    gain = cross / template_square
    correlation = cross / np.sqrt(template_square * np.maximum((sample ** 2).sum(axis=1), 1))
    good = (conditioned & (correlation > .86) & (gain >= .45) & (gain <= 2.2)
            & (template_square >= template.shape[1] * 3.5 ** 2) & (np.linalg.norm(shift, axis=1) < 4.8))
    return source_ids[good], (centres[good] + shift[good]).astype(np.float32)
