"""Analytic depth-fusion checks: ray/plane intersections, gaps and visibility."""

import numpy as np
import pytest
import torch

from scanforge_server.handheld.recon import volume as V


def plane_case():
    # z = offset + slope_x*x + slope_y*y. Intersect each pixel ray analytically.
    K = np.array([[120.0, 0, 12.3], [0, 120.0, 11.7], [0, 0, 1]])
    yy, xx = np.indices((26, 26))
    depth = 0.3 / (1 - 0.35 * (xx - K[0, 2]) / K[0, 0] + 0.2 * (yy - K[1, 2]) / K[1, 1])
    view = V.DepthView(0, K, np.eye(4), depth.astype(np.float32), np.ones(depth.shape, bool))
    return view


def fuse_point(depth, uv, z, *, surface=None, sampling="inverse_depth", **kwargs):
    """Read the volume at a world point whose projection is exactly uv."""
    point = np.array([uv[0] * z, uv[1] * z, z])
    view = V.DepthView(0, np.eye(3), np.eye(4), np.asarray(depth, np.float32),
                       np.ones_like(depth, bool) if surface is None else surface)
    volume = V.integrate([view], point, point, voxel=0.001, truncation=1.0,
                         sampling=sampling, device="cpu", **kwargs)
    return volume


def test_tilted_plane_fractional_projections_remove_nearest_pixel_bias():
    view = plane_case()
    lo, hi, voxel = np.array([-0.02, -0.02, 0.285]), np.array([0.02, 0.02, 0.315]), 0.002
    results = {mode: V.integrate([view], lo, hi, voxel=voxel, truncation=0.05, device="cpu", sampling=mode)
               for mode in ("nearest", "inverse_depth")}
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in results["nearest"].tsdf.shape], indexing="ij"), -1)
    xyz = lo + grid * voxel
    # Ray/plane intersection computed independently of image sampling.
    ray_depth = 0.3 / (1 - 0.35 * xyz[..., 0] / xyz[..., 2] + 0.2 * xyz[..., 1] / xyz[..., 2])
    expected = ray_depth - xyz[..., 2]
    errors = {mode: np.mean(np.abs(volume.tsdf * volume.truncation - expected))
              for mode, volume in results.items()}
    assert all(np.all(volume.count == 1) for volume in results.values())
    assert errors["nearest"] > 0.00015
    assert errors["inverse_depth"] < 1e-7
    assert errors["inverse_depth"] < errors["nearest"] / 100


@pytest.mark.parametrize("uv", [(8.25, 7.7), (13.6, 16.2), (20.4, 10.15)])
def test_known_tilted_plane_surface_has_zero_distance(uv):
    view = plane_case()
    ray = np.linalg.solve(view.K, [*uv, 1])
    z = 0.3 / (1 - 0.35 * ray[0] + 0.2 * ray[1])
    point = ray * z
    volume = V.integrate([view], point, point, voxel=0.001, truncation=0.01,
                         near_band=1e-6, device="cpu")
    assert abs(volume.tsdf[0, 0, 0] * volume.truncation) < 1e-7
    assert volume.count[0, 0, 0] == volume.near[0, 0, 0] == 1


@pytest.mark.parametrize("u, expected", [(1.4, 0.3), (1.6, 0.6)])
def test_depth_step_keeps_each_side_without_a_mixed_surface(u, expected):
    depth = np.full((4, 4), 0.3, np.float32)
    depth[:, 2:] = 0.6
    volume = fuse_point(depth, (u, 1.3), 0.3)
    assert volume.tsdf[0, 0, 0] == pytest.approx(expected - 0.3, abs=1e-7)
    assert volume.count[0, 0, 0] == 1


@pytest.mark.parametrize("hole", [0.0, -1.0, np.nan, np.inf, -np.inf, "masked"])
def test_gap_does_not_interpolate_and_keeps_valid_nearest_sample(hole):
    depth = np.array([[0.3, 0.302], [0.304, 0.306]], np.float32)
    surface = np.ones((2, 2), bool)
    if hole == "masked":
        surface[1, 1] = False
    else:
        depth[1, 1] = hole
    volume = fuse_point(depth, (0.4, 0.3), 0.3, surface=surface)
    assert volume.tsdf[0, 0, 0] == pytest.approx(0.0, abs=1e-7)
    assert volume.count[0, 0, 0] == 1
    # Projecting onto the excluded pixel itself cannot borrow depth from its neighbours.
    excluded = fuse_point(depth, (0.8, 0.8), 0.3, surface=surface)
    assert excluded.count[0, 0, 0] == excluded.weight[0, 0, 0] == 0


@pytest.mark.parametrize("u, expected", [(1.4, -0.002), (1.6, 0.002)])
def test_small_ledge_larger_than_truncation_is_not_interpolated(u, expected):
    # A 4 mm ledge is below 2% at this distance, but blending it would reverse
    # the solid/free classification on one side at a 3 mm reconstruction scale.
    depth = np.full((4, 4), 0.3, np.float32)
    depth[:, 2:] = 0.304
    point = np.array([u * 0.302, 1.3 * 0.302, 0.302])
    view = V.DepthView(0, np.eye(3), np.eye(4), depth, np.ones_like(depth, bool))
    result = V.integrate([view], point, point, voxel=0.001, truncation=0.003, device="cpu")
    assert result.tsdf[0, 0, 0] * result.truncation == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("sampling", ["nearest", "inverse_depth"])
def test_nonfinite_depth_and_invalid_projections_cannot_poison_volume(sampling):
    depth = np.array([[np.nan, np.inf, 0.3], [-np.inf, -1, 0], [0.3, 0.3, 0.3]], np.float32)
    view = V.DepthView(0, np.eye(3), np.eye(4), depth, np.ones(depth.shape, bool))
    # Includes camera-plane and behind-camera voxels, plus trusted nonfinite depths.
    volume = V.integrate([view], [-0.2, -0.2, -0.1], [0.7, 0.7, 0.4], voxel=0.1,
                         truncation=0.1, chunk=37, sampling=sampling, device="cpu")
    assert np.isfinite(volume.tsdf).all() and np.isfinite(volume.weight).all()
    assert volume.count.max() == 1 and volume.weight.max() > 0
    assert np.all(volume.tsdf[volume.count == 0] == 1)
    invalid = np.eye(4)
    invalid[0, 3] = np.nan
    view.T_CO = invalid
    empty = V.integrate([view], [0, 0, 0.2], [0.1, 0.1, 0.3], voxel=0.1,
                        truncation=0.1, sampling=sampling, device="cpu")
    assert np.all(empty.tsdf == 1) and not empty.weight.any()


def test_sparse_pixel_survives_without_filling_missing_nearest_pixels():
    depth = np.zeros((5, 5), np.float32)
    depth[2, 2] = 0.3
    kept = fuse_point(depth, (2.3, 1.7), 0.3)
    missing = fuse_point(depth, (2.7, 1.7), 0.3)
    assert kept.count[0, 0, 0] == 1 and abs(kept.tsdf[0, 0, 0]) < 1e-7
    assert missing.count[0, 0, 0] == 0


def test_explicit_relative_threshold_controls_interpolation():
    depth = np.array([[0.3, 0.303], [0.3, 0.303]], np.float32)
    interpolated = fuse_point(depth, (0.4, 0.3), 0.3)
    limited = fuse_point(depth, (0.4, 0.3), 0.3, max_relative_depth_jump=0.005)
    assert interpolated.tsdf[0, 0, 0] > 0.001
    assert abs(limited.tsdf[0, 0, 0]) < 1e-7


@pytest.mark.parametrize("uv", [(-0.2, 1.3), (3.2, 1.3), (1.3, -0.2), (1.3, 3.2)])
def test_border_uses_nearest_without_extrapolating_a_plane(uv):
    yy, xx = np.indices((4, 4))
    depth = (0.3 / (1 + 0.004 * xx + 0.003 * yy)).astype(np.float32)
    volume = fuse_point(depth, uv, 0.3)
    x, y = np.rint(uv).astype(int)
    assert volume.tsdf[0, 0, 0] == pytest.approx(float(depth[y, x]) - 0.3, abs=1e-7)
    assert volume.count[0, 0, 0] == 1


@pytest.mark.parametrize("shape", [(1, 4), (4, 1), (1, 1)])
def test_single_pixel_dimension_preserves_nearest_coverage(shape):
    volume = fuse_point(np.full(shape, 0.3, np.float32), (0.2, 0.2), 0.3)
    assert volume.count[0, 0, 0] == 1 and abs(volume.tsdf[0, 0, 0]) < 1e-7


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cpu_and_gpu_agree_on_plane_steps_holes_and_chunk_boundaries():
    view = plane_case()
    view.depth[8:12, 8:12] = 0
    view.depth[:, 16:] *= 1.5
    view.depth[13, 13] = np.nan
    view.surface[6, 6] = False
    args = dict(voxel=0.003, truncation=0.05, chunk=127)
    cpu = V.integrate([view], [-0.02, -0.02, 0.285], [0.02, 0.02, 0.315], device="cpu", **args)
    gpu = V.integrate([view], [-0.02, -0.02, 0.285], [0.02, 0.02, 0.315], device="cuda", **args)
    np.testing.assert_allclose(cpu.tsdf, gpu.tsdf, atol=2e-6)
    np.testing.assert_allclose(cpu.weight, gpu.weight, rtol=2e-6)
    np.testing.assert_array_equal(cpu.count, gpu.count)
    np.testing.assert_array_equal(cpu.near, gpu.near)


@pytest.mark.parametrize("options", [{"sampling": "bilinear"}, {"max_relative_depth_jump": -0.1},
                                    {"max_relative_depth_jump": np.nan}])
def test_invalid_sampling_options_are_rejected(options):
    with pytest.raises(ValueError):
        V.integrate([], [0, 0, 0], [0.01, 0.01, 0.01], voxel=0.01, truncation=0.01, **options)
