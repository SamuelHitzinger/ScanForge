"""Bounded metric SE(3) pose graph for causal loop closure.

Each edge is camera-b <- camera-a from the sensor frontend. No reference
poses enter the graph. The first map-to-camera transform defines the gauge.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class PoseLink:
    source: int
    target: int
    relative: np.ndarray
    rotation_sigma: float
    translation_sigma: float
    anchor: np.ndarray | None = None


def optimize_pose_graph(poses, links, max_evaluations=35):
    """Refine global camera centres and rotations from metric relative constraints."""
    base = np.asarray(poses, float)
    if len(base) < 2 or not links:
        return base.copy(), {"accepted": False, "reason": "empty_graph"}
    pairs = np.array([(link.source, link.target) for link in links])
    i, j = pairs.T
    observed = np.stack([link.relative for link in links])
    sigma_r = np.asarray([link.rotation_sigma for link in links])
    sigma_t = np.asarray([link.translation_sigma for link in links])
    if ((i < 0) | (i >= j) | (j >= len(base))).any() or not (
            (sigma_r > 0).all() and (sigma_t > 0).all()):
        raise ValueError("Invalid relative pose graph link")
    orig_r = base[:, :3, :3]
    orig_c = -np.einsum("nji,nj->ni", orig_r, base[:, :3, 3])
    observed_r, observed_t = observed[:, :3, :3], observed[:, :3, 3]
    observed_c = -np.einsum("nji,nj->ni", observed_r, observed_t)
    anchored = np.array([link.anchor is not None for link in links])
    anchors = np.array([link.anchor if link.anchor is not None else np.zeros(3) for link in links])
    targets = np.einsum("nij,nj->ni", observed_r, anchors) + observed_t
    jacobian = lil_matrix((len(links) * 6, (len(base) - 1) * 6), dtype=bool)
    for row, (a, b) in enumerate(pairs):
        output = slice(6 * row, 6 * (row + 1))
        if a > 0:
            jacobian[output, 6 * (a - 1):6 * a] = True
        jacobian[output, 6 * (b - 1):6 * b] = True

    def decode(x):
        delta = np.vstack([np.zeros(6), x.reshape(-1, 6)])
        return Rotation.from_rotvec(delta[:, :3]).as_matrix() @ orig_r, orig_c + delta[:, 3:]

    def residual(x):
        rot, centre = decode(x)
        rotation_error = observed_r.transpose(0, 2, 1) @ rot[j] @ rot[i].transpose(0, 2, 1)
        dr = Rotation.from_matrix(rotation_error).as_rotvec() / sigma_r[:, None]
        dt = (np.einsum("nij,nj->ni", rot[i], centre[j] - centre[i]) - observed_c) / sigma_t[:, None]
        if anchored.any():
            world = np.einsum("nji,nj->ni", rot[i], anchors) + centre[i]
            prediction = np.einsum("nij,nj->ni", rot[j], world - centre[j])
            dt[anchored] = ((prediction - targets) / sigma_t[:, None])[anchored]
        return np.c_[dr, dt].ravel()

    x0 = np.zeros((len(base) - 1) * 6)
    initial = residual(x0)
    fit = least_squares(residual, x0, jac_sparsity=jacobian.tocsr(), tr_solver="lsmr",
                        loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=max_evaluations,
                        ftol=1e-5, xtol=1e-5, gtol=1e-5)
    before = float(4 * (np.sqrt(1 + (initial / 2) ** 2) - 1).sum())
    stats = {"accepted": bool(np.isfinite(fit.cost) and fit.cost < before),
             "cost_initial": before, "cost_final": float(fit.cost), "evaluations": int(fit.nfev)}
    if not stats["accepted"]:
        return base.copy(), stats
    R, c = decode(fit.x)
    result = base.copy()
    result[:, :3, :3] = R
    result[:, :3, 3] = -np.einsum("nij,nj->ni", R, c)
    return result, stats
