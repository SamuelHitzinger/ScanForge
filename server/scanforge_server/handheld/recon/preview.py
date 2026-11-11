"""Neutral shaded previews of a mesh (contact sheets for reports and thumbnails)."""

from __future__ import annotations

import cv2
import numpy as np

from .render import MeshRenderer


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Object -> camera transform of a camera at ``eye`` looking at ``target`` (OpenCV axes)."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ eye
    return T


def shade(depth: np.ndarray, K) -> np.ndarray:
    """Grey Lambert shading from a depth image (headlight), white background."""
    K = np.asarray(K, float)
    h, w = depth.shape
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    z = np.where(depth > 0, depth, np.nan)
    P = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], axis=-1)
    dx = np.gradient(P, axis=1)
    dy = np.gradient(P, axis=0)
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    view = -P / (np.linalg.norm(P, axis=-1, keepdims=True) + 1e-12)
    lit = np.abs((n * view).sum(-1))
    image = np.full((h, w, 3), 255, np.uint8)
    ok = np.isfinite(lit)
    image[ok] = (40 + 200 * lit[ok])[:, None].clip(0, 255).astype(np.uint8)
    image[(depth > 0) & ~ok] = 90
    return image


def contact_sheet(vertices, faces, *, size: int = 360, views=None, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Six (or the given) outside views of the mesh, same scale, in one row-wrapped image."""
    V = np.asarray(vertices, float)
    centre = (V.min(0) + V.max(0)) / 2
    radius = np.linalg.norm(V - centre, axis=1).max()
    f = size * 1.6
    K = np.array([[f, 0, (size - 1) / 2], [0, f, (size - 1) / 2], [0, 0, 1]])
    distance = radius * f / (size * 0.45)
    directions = views or [(1, 0, 0.25), (0, 1, 0.25), (-1, 0, 0.25), (0, -1, 0.25), (0.3, 0.2, 1), (0.3, 0.2, -1)]
    renderer = MeshRenderer(V, faces)
    tiles = []
    for d in directions:
        d = np.asarray(d, float) / np.linalg.norm(d)
        tiles.append(shade(renderer.depth(K, look_at(centre + d * distance, centre, up), (size, size)), K))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    return np.vstack(rows)
