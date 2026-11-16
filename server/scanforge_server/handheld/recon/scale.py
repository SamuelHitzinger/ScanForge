"""Metric scale of a structure-from-motion result from the phone's depth sensor.

SfM geometry is accurate in shape but has no unit. The depth sensor is metric but coarse
and noisy per pixel (several millimetres on a small close object). One number, the
metres-per-SfM-unit ratio, is therefore estimated from thousands of sparse surface
points seen in many frames: per frame the median ratio of sensor depth to SfM depth, and
over frames the median of those. Per-pixel sensor error averages out; a constant sensor
bias does not, so the result inherits the phone's absolute calibration.
"""

from __future__ import annotations

import numpy as np

from .dataset import Observations
from .errors import NotReconstructable
from .sfm import SfmResult


def sample_depth(depth: np.ndarray, K_depth, xy, K_image, *, max_spread: float = 0.015) -> np.ndarray:
    """Bilinear sensor depth at image pixels ``xy`` (given in an image with ``K_image``).

    NaN where any of the four neighbours is missing or they disagree by more than
    ``max_spread`` metres (a depth edge, where interpolated values belong to no surface)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    rays = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(np.asarray(K_image, float)).T
    uv = rays @ np.asarray(K_depth, float).T
    u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
    h, w = depth.shape
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0, y0 = np.clip(x0, 0, w - 2), np.clip(y0, 0, h - 2)
    ax, ay = u - x0, v - y0
    z = np.stack([depth[y0, x0], depth[y0, x0 + 1], depth[y0 + 1, x0], depth[y0 + 1, x0 + 1]])
    ok &= (z > 0).all(0) & np.isfinite(z).all(0) & (z.max(0) - z.min(0) <= max_spread)
    out = z[0] * (1 - ax) * (1 - ay) + z[1] * ax * (1 - ay) + z[2] * (1 - ax) * ay + z[3] * ax * ay
    return np.where(ok, out, np.nan)


# The frames' own scales of a sound solve agree: the median absolute deviation over frames was at most 2.4 %
# of the scale in all 99 finished runs on record (2026-11-14; median 0.8 %). A solve whose points sit at the
# cameras in some frames gives scales that differ by eight orders of magnitude (suite case exit_reentry: 100 %,
# 5.7 million metres per unit, and a box of 1.2e8 m that stopped the run). Ten times the worst sound run.
MAX_RELATIVE_MAD = 0.25


def metric_scale(obs: Observations, sfm: SfmResult, *, min_points: int = 15, max_error_px: float = 2.0,
                 max_relative_mad: float = MAX_RELATIVE_MAD) -> dict:
    """Metres per SfM unit, with its spread over frames. Raises NotReconstructable without enough depth,
    and when the frames disagree on it by more than ``max_relative_mad``: then the solve is no shape."""
    good_point = sfm.point_error_px <= max_error_px
    per_frame, distance, samples = {}, {}, 0
    for fid, T in sfm.poses.items():
        sensor = obs.depth(fid)
        if sensor is None:
            continue
        xy, index = sfm.observations[fid]
        keep = good_point[index]
        if keep.sum() < min_points:
            continue
        z_sfm = (sfm.points[index[keep]] @ T[:3, :3].T + T[:3, 3])[:, 2]
        z_sensor = sample_depth(sensor["depth"], sensor["K"], xy[keep], sfm.K)
        valid = np.isfinite(z_sensor) & (z_sfm > 1e-9)
        if valid.sum() < min_points:
            continue
        per_frame[fid] = float(np.median(z_sensor[valid] / z_sfm[valid]))
        distance[fid] = float(np.median(z_sensor[valid]))
        samples += int(valid.sum())
    if len(per_frame) < 3:
        raise NotReconstructable("Too few frames have depth on the reconstructed surface for a metric scale")
    ids = sorted(per_frame)
    values = np.array([per_frame[i] for i in ids])
    scale = float(np.median(values))
    mad = float(np.median(np.abs(values - scale)))
    if not np.isfinite(scale) or scale <= 0 or mad > max_relative_mad * scale:
        raise NotReconstructable(
            f"The views disagree on the size of the reconstructed surface (the depth sensor's scale differs by "
            f"{100 * mad / scale if scale > 0 else float('inf'):.0f} % between frames, at most "
            f"{100 * max_relative_mad:.0f} % is expected): the camera poses do not describe one rigid shape")
    # Neighbouring frames share pose and sensor errors, so the uncertainty of the median is
    # estimated by resampling blocks of consecutive frames, not single frames.
    block = max(1, min(len(ids) // 5, 15))
    blocks = [values[i:i + block] for i in range(0, len(values), block)]
    rng = np.random.default_rng(0)
    medians = [np.median(np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]))
               for _ in range(400)]
    # Does the ratio depend on how far the object was? A sensor offset (not a pure scale error) shows here.
    z = np.array([distance[i] for i in ids])
    order = np.argsort(z)
    thirds = [order[k * len(order) // 3:(k + 1) * len(order) // 3] for k in range(3)]
    by_distance = [{"distance_m": float(np.median(z[t])), "relative_scale": float(np.median(values[t]) / scale)}
                   for t in thirds if len(t)]
    return {"metres_per_unit": scale, "frames": len(values), "samples": samples,
            "relative_mad": mad / scale, "relative_block_se": float(np.std(medians) / scale),
            "relative_p05_p95": [float(np.percentile(values, 5) / scale), float(np.percentile(values, 95) / scale)],
            "by_distance": by_distance,
            "per_frame": per_frame,
            "source": "median over frames of per-frame median sensor-depth / SfM-depth at sparse surface points",
            "limits": "a constant offset of the depth sensor changes this scale; no physical reference is involved"}


def apply_scale(sfm: SfmResult, metres_per_unit: float) -> SfmResult:
    """A copy of the result in metres."""
    s = float(metres_per_unit)
    poses = {}
    for fid, T in sfm.poses.items():
        M = np.array(T, float)
        M[:3, 3] *= s
        poses[fid] = M
    return SfmResult(sfm.size, sfm.K, poses, sfm.points * s, sfm.point_error_px, sfm.observations,
                     {**sfm.stats, "metres_per_unit": s})
