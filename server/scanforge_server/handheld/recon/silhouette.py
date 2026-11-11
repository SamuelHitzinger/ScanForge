"""Pose refinement on outlines: resection of each view from its features and its silhouette.

Feature-based poses are weakest where the object has little texture, yet its outline
against the background stays sharp there. For every view the current shape (the consensus
hull) is rendered exactly, the 3D points on its outline are paired with the nearest
outline points of the view's mask (both directions), and the view's pose is re-solved
from two kinds of 2D-3D evidence at once:

  * the view's own structure-from-motion observations (keypoint <-> triangulated point),
  * the outline pairs (rim point of the shape <-> mask outline pixel).

A view with many good features hardly moves; a view with few leans on its outline. The
match / solve cycle repeats a few times, like ICP. Outline pixels next to occluder,
uncertain or unavailable pixels, or at the image border, are not object outline and are
left out.

Exact rendering matters: a blurred or splatted silhouette is slightly fatter than the true
one, and a pose answers a uniformly fatter outline by shrinking the projection (moving
away, or turning), which biases every view the same way.

Limits: masks decide; a shape error stays a shape error; a rotation the outline cannot
see (a symmetric shape) is left to the features, or to nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .hull import HullView
from .render import MeshRenderer


@dataclass(frozen=True)
class RefineConfig:
    window: int = 224                  # side of the square working window around the object, pixels
    margin: float = 0.2
    iterations: int = 6                # match / solve cycles per view
    gate: float = 0.08                 # outline pairs farther apart than this share of the window are ignored
    feature_sigma: float = 1.5         # pixels in the SfM image
    outline_sigma: float = 2.0         # window pixels (mask outline noise)
    outline_share: float = 1.0         # total weight of the outline relative to one "full" view of features
    full_features: int = 150           # a view with this many feature observations is "full"
    huber: float = 2.5                 # in sigmas
    prior_rotation_deg: float = 8.0    # weak prior on the correction, avoids runaway on degenerate outlines
    prior_translation: float = 0.01
    max_rotation_deg: float = 25.0     # corrections beyond this are rejected (a different pose, not a refinement)
    max_translation: float = 0.03


def _window(labels: np.ndarray, K, segment: int, size: int, margin: float):
    """Square window around the segment's mask: (mask, valid outline points [M, 2], K_window) or None."""
    inside = labels == segment
    ys, xs = np.nonzero(inside)
    if len(xs) < 30:
        return None
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = (1 + margin) * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) / 2
    scale = size / (2 * half)
    A = np.array([[scale, 0, scale * (half - cx) + (scale - 1) / 2],
                  [0, scale, scale * (half - cy) + (scale - 1) / 2]], float)   # image pixel centres -> window
    flags = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    mask = cv2.warpAffine(inside.astype(np.float32), A, (size, size), flags=flags) >= 0.5
    unknown = (labels == 3) | (labels == 255) | ((labels == 2) if segment != 2 else False)
    # Outside the image nothing is known either: border value 1 marks it unknown.
    unknown_w = cv2.warpAffine(unknown.astype(np.float32), A, (size, size), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=1.0) > 0.02
    near_unknown = cv2.dilate(unknown_w.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    outline = np.concatenate([c.reshape(-1, 2) for c in contours]).astype(float)
    xi, yi = outline[:, 0].astype(int), outline[:, 1].astype(int)
    ok = ~near_unknown[yi, xi] & (xi > 1) & (yi > 1) & (xi < size - 2) & (yi < size - 2)
    return mask, outline[ok], np.vstack([A, [0, 0, 1]]) @ np.asarray(K, float)


def _rim(renderer: MeshRenderer, K_window, T_CO, size: int):
    """Outline pixels of the rendered shape and their 3D points in the object frame."""
    depth = renderer.depth(K_window, T_CO, (size, size))
    contours, _ = cv2.findContours((depth > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2)), np.zeros((0, 3))
    px = np.concatenate([c.reshape(-1, 2) for c in contours])
    z = depth[px[:, 1], px[:, 0]]
    cam = np.c_[px, np.ones(len(px))] @ np.linalg.inv(K_window).T * z[:, None]
    R, t = T_CO[:3, :3], T_CO[:3, 3]
    return px.astype(float), (cam - t) @ R                # R^T (cam - t), row-vector form


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _exp(w):
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)
    k = _skew(w / theta)
    return np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * (k @ k)


def _solve(T, groups, cfg: RefineConfig, T0, centre_obj, steps: int = 8):
    """Robust Gauss-Newton resection. ``groups``: list of (X_obj [N,3], x [N,2], K, sigma, weight).
    The update acts in the camera frame about the object centre, with a weak prior towards T0."""
    T = T.copy()
    prior_r, prior_t = np.radians(cfg.prior_rotation_deg), cfg.prior_translation
    for _ in range(steps):
        c = T[:3, :3] @ centre_obj + T[:3, 3]
        JtJ, Jtr = np.zeros((6, 6)), np.zeros(6)
        for X, x, K, sigma, weight in groups:
            if len(X) == 0:
                continue
            P = X @ T[:3, :3].T + T[:3, 3]
            z = np.maximum(P[:, 2], 1e-6)
            u = np.stack([K[0, 0] * P[:, 0] / z + K[0, 2], K[1, 1] * P[:, 1] / z + K[1, 2]], axis=1)
            r = (u - x) / sigma
            norm = np.linalg.norm(r, axis=1)
            w = weight * np.where(norm <= cfg.huber, 1.0, cfg.huber / np.maximum(norm, 1e-12))
            Jp = np.zeros((len(P), 2, 3))
            Jp[:, 0, 0], Jp[:, 0, 2] = K[0, 0] / z, -K[0, 0] * P[:, 0] / z ** 2
            Jp[:, 1, 1], Jp[:, 1, 2] = K[1, 1] / z, -K[1, 1] * P[:, 1] / z ** 2
            Q = P - c                                         # rotation acts about the object centre
            dP = np.zeros((len(P), 3, 6))
            dP[:, 0, 1], dP[:, 0, 2] = Q[:, 2], -Q[:, 1]      # d(w x Q)/dw = -[Q]x
            dP[:, 1, 0], dP[:, 1, 2] = -Q[:, 2], Q[:, 0]
            dP[:, 2, 0], dP[:, 2, 1] = Q[:, 1], -Q[:, 0]
            dP[:, :, 3:] = np.eye(3)
            J = Jp @ dP / sigma                               # [N, 2, 6]
            JtJ += np.einsum("n,nij,nik->jk", w, J, J)
            Jtr += np.einsum("n,nij,ni->j", w, J, r)
        # Prior on the total correction relative to T0 (rotation about the centre, centre shift).
        dR = T[:3, :3] @ T0[:3, :3].T
        angle = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
        axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        rot_vec = axis / (2 * np.sin(angle)) * angle if angle > 1e-9 else np.zeros(3)
        shift = c - (T0[:3, :3] @ centre_obj + T0[:3, 3])
        prior = np.r_[rot_vec / prior_r, shift / prior_t]
        Jprior = np.diag(np.r_[np.full(3, 1 / prior_r), np.full(3, 1 / prior_t)])
        JtJ += Jprior.T @ Jprior
        Jtr += Jprior.T @ prior
        delta = np.linalg.solve(JtJ + 1e-9 * np.eye(6), -Jtr)
        R_step = _exp(delta[:3])
        new_c = c + delta[3:]
        T[:3, :3] = R_step @ T[:3, :3]
        T[:3, 3] = new_c - T[:3, :3] @ centre_obj
        if np.linalg.norm(delta[:3]) < 1e-6 and np.linalg.norm(delta[3:]) < 1e-7:
            break
    return T


def refine_poses(views: list[HullView], vertices, faces, *, segment: int = 1, features=None, feature_K=None,
                 config: RefineConfig | None = None) -> dict:
    """Refine every view against the shape (vertices, faces: object frame, metres).

    ``features``: optional {view id: (X_obj [N, 3], xy [N, 2])} SfM observations in an image
    with intrinsics ``feature_K``. Returns {"poses", "rotation_deg", "translation_m",
    "outline_px": {id: (before, after)}} — the outline distance is the median over outline
    pairs in window pixels. A view whose correction exceeds the limits keeps its pose."""
    cfg = config or RefineConfig()
    renderer = MeshRenderer(vertices, faces)
    centre = np.asarray(vertices, float).mean(axis=0)
    out = {"poses": {}, "rotation_deg": {}, "translation_m": {}, "outline_px": {}}
    gate = cfg.gate * cfg.window
    for view in views:
        T0 = np.asarray(view.T_CO, float)
        out["poses"][view.id] = T0.copy()
        prepared = _window(view.labels, view.K, segment, cfg.window, cfg.margin)
        if prepared is None:
            continue
        _, outline, Kw = prepared
        if len(outline) < 20:
            continue
        tree = cKDTree(outline)
        feats = features.get(view.id) if features else None
        T, first, last = T0.copy(), None, None
        for _ in range(cfg.iterations):
            rim_px, rim_X = _rim(renderer, Kw, T, cfg.window)
            if len(rim_px) < 20:
                break
            d1, j = tree.query(rim_px)                        # shape outline -> mask outline
            a = d1 <= gate
            d2, i = cKDTree(rim_px).query(outline)            # mask outline -> shape outline
            b = d2 <= gate
            X = np.concatenate([rim_X[a], rim_X[i[b]]])
            x = np.concatenate([outline[j[a]], outline[b]])
            if len(X) < 20:
                break
            distance = float(np.median(np.concatenate([d1[a], d2[b]])))
            first = distance if first is None else first
            last = distance
            groups = [(X, x, Kw, cfg.outline_sigma, cfg.outline_share * cfg.full_features / len(X))]
            if feats is not None and len(feats[0]):
                groups.append((feats[0], feats[1], np.asarray(feature_K, float), cfg.feature_sigma, 1.0))
            T = _solve(T, groups, cfg, T0, centre)
        if first is None:
            continue
        dR = T[:3, :3] @ T0[:3, :3].T
        angle = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
        shift = float(np.linalg.norm((T[:3, :3] @ centre + T[:3, 3]) - (T0[:3, :3] @ centre + T0[:3, 3])))
        out["outline_px"][view.id] = (first, last)
        if angle <= cfg.max_rotation_deg and shift <= cfg.max_translation:
            out["poses"][view.id] = T
            out["rotation_deg"][view.id] = angle
            out["translation_m"][view.id] = shift
    return out
