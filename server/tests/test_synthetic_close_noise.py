"""iphone_lidar_close depth-noise preset: statistics measured on the real phone at ~20 cm.

Fast, CPU only. The scene is a duck-sized ellipsoid (~64 x 84 mm) at 21.5 cm in front of a
desk ~40 cm away, plus a hand-like blob just behind it, at the 320 x 240 depth resolution.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
from scipy import ndimage

from scanforge_server.handheld import synthetic as S

PRESET = "iphone_lidar_close"


def _ellipsoid_z(rays, centre, semi):
    d = rays / semi
    o = -np.asarray(centre) / semi
    a = (d * d).sum(-1)
    b = 2 * (d * o).sum(-1)
    c = (o * o).sum() - 1
    disc = b * b - 4 * a * c
    t = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
    return np.where(disc > 0, t, np.inf)


def _scene(w=320, h=240):
    f = w / (2 * np.tan(np.radians(65) / 2))
    cx, cy = (w - 1) / 2, (h - 1) / 2
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - cx) / f, (v - cy) / f, np.ones_like(u, float)], -1)
    zb = 0.40 + 0.0006 * (v - cy)
    zo = _ellipsoid_z(rays, (0.0, 0.0, 0.215), np.array([0.032, 0.042, 0.030]))
    zh = _ellipsoid_z(rays, (0.045, 0.045, 0.235), np.array([0.03, 0.02, 0.025]))
    z = np.minimum(np.minimum(zo, zh), zb)
    lab = np.where(z == zo, 1, np.where(z == zh, 2, 0))
    return z.astype(np.float32), lab


@pytest.fixture(scope="module")
def scene():
    return _scene()


def _corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def _error_field(z, obj, frame, seed=0):
    nz, _ = S.noisy_depth(z, frame, PRESET, seed)
    return np.where(obj & (nz > 0), nz - z, np.nan)


def test_object_error_distribution_matches_phone(scene):
    z, lab = scene
    obj = lab == 1
    # Independent field keys (blob_frames apart) and several seeds: stable statistics.
    e = np.concatenate([e[np.isfinite(e)] for seed in range(4) for i in range(0, 400, 20)
                        for e in [_error_field(z, obj, i, seed)]]) * 1000
    med = np.median(e)
    mad = np.median(np.abs(e - med))
    p05, p95 = np.percentile(e, [5, 95])
    assert 3.8 <= mad <= 5.2, mad
    assert 3.8 <= np.median(np.abs(e)) <= 5.4
    assert -12.0 <= p05 <= -8.0, p05
    assert 10.0 <= p95 <= 14.0, p95
    assert p95 + p05 > 0                    # pulled towards the (farther) surroundings


def test_error_is_spatially_smooth_over_about_ten_pixels(scene):
    z, lab = scene
    fields = [_error_field(z, lab == 1, i) for i in range(0, 200, 20)]
    c1 = np.mean([_corr(f[:, :-1], f[:, 1:]) for f in fields])
    c10 = np.mean([_corr(f[:, :-10], f[:, 10:]) for f in fields])
    c25 = np.mean([_corr(f[:, :-25], f[:, 25:]) for f in fields])
    assert c1 > 0.9                         # not white noise
    assert 0.2 < c10 < 0.6
    assert abs(c25) < 0.2


def test_error_is_correlated_between_neighbouring_frames(scene):
    z, lab = scene
    obj = lab == 1
    f = [_error_field(z, obj, i) for i in range(0, 61)]
    assert np.mean([_corr(f[i], f[i + 1]) for i in range(0, 60, 5)]) > 0.9
    assert abs(np.mean([_corr(f[i], f[i + 40]) for i in range(0, 20, 5)])) < 0.3
    # deterministic per (seed, frame), independent of call order
    a, _ = S.noisy_depth(z, 7, PRESET, 1)
    b, _ = S.noisy_depth(z, 7, PRESET, 1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, S.noisy_depth(z, 7, PRESET, 2)[0])


def test_silhouettes_mix_object_and_background_over_two_to_three_pixels(scene):
    z, lab = scene
    obj = lab == 1
    nz, _ = S.noisy_depth(z, 0, PRESET, 0)
    ring1 = ndimage.binary_dilation(obj) & ~obj & (lab == 0)
    ring2 = ndimage.binary_dilation(obj, iterations=2) & ~ndimage.binary_dilation(obj) & (lab == 0)
    ring4 = ndimage.binary_dilation(obj, iterations=6) & ~ndimage.binary_dilation(obj, iterations=4) & (lab == 0)

    def mixed(r):  # strictly between the object (~0.2 m) and the desk (~0.4 m)
        v = nz[r & (nz > 0)]
        return float(np.mean((v > 0.23) & (v < z[r & (nz > 0)] - 0.05)))

    assert mixed(ring1) > 0.25
    assert mixed(ring1 | ring2) > 0.15
    assert mixed(ring4) < 0.1


def test_close_preset_has_no_confidence_map_in_pack_default():
    import inspect
    assert inspect.signature(S.pack).parameters["confidence"].default is False
    assert S.noise_dict(S.NOISE_PRESETS[PRESET])["blob_frames"] > 0


def test_older_presets_unchanged(scene):
    z, _ = scene
    h = hashlib.sha256()
    for i in range(3):
        d, c = S.noisy_depth(z, i, "iphone_lidar", 5)
        h.update(d.tobytes())
        h.update(c.tobytes())
    # Pinned with the pre-change implementation (git HEAD 418584d) on this scene.
    assert h.hexdigest() == "0575d3d082acc707b3c99b49aec7bdc9e72f11c9846c12553c55d078b6c5e533"
    assert set(S.noise_dict(S.NOISE_PRESETS["iphone_lidar"])) == {
        "sigma_at_30cm_m", "correlation_px", "edge_rel_jump", "edge_px", "flying_fraction", "hole_fraction",
        "max_range_m"}
    assert S.noise_dict(None) is None
