"""Saved-pose TSDF correctness: gauge, exclusions, boundaries, train-only export."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scanforge_server.handheld.poses import rgbd_fusion as fusion


def _scene(tmp_path, n=6, *, applied_rejections=False):
    route = tmp_path / "route-synthetic"
    h, w, focal = 96, 128, 160.
    K = np.array([[focal, 0, 63.5], [0, focal, 47.5], [0, 0, 1.]])
    ids = list(range(n))
    frames = []
    v, u = np.indices((h, w))
    rays = np.stack([(u - K[0, 2]) / focal, (v - K[1, 2]) / focal, np.ones((h, w))], -1)
    for folder in ("rgb", "depth", "masks", "occluders", "unavailable"):
        (route / "input/0" / folder).mkdir(parents=True)
    for fid in ids:
        angle = np.radians((fid % 3 - 1) * 12)
        R = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, [0, 0, .3]
        scale = (R[:, 2] @ T[:3, 3]) / (rays @ R[:, 2])
        cam = rays * scale[..., None]
        obj = (cam - T[:3, 3]) @ R
        mask = (np.abs(obj[..., 0]) < .055) & (np.abs(obj[..., 1]) < .04)
        depth = np.rint(np.where(mask, cam[..., 2], .65) * 1000).astype(np.uint16)
        color = np.zeros((h, w, 3), np.uint8)
        color[:] = [20, 45, 220]  # saved BGR -> fused RGB 220,45,20
        name = f"f_{fid:06d}.png"
        for folder, data in (("rgb", color), ("depth", depth), ("masks", (mask * 255).astype(np.uint8)),
                             ("occluders", np.zeros((h, w), np.uint8)),
                             ("unavailable", np.zeros((h, w), np.uint8))):
            assert cv2.imwrite(str(route / "input/0" / folder / name), data)
        frames.append({"id": fid, "valid": True, "T_CO": T.ravel().tolist()})
    manifest = {"components": [{"id": 0, "frame_ids": ids}],
                "intrinsics": {"K": K.ravel().tolist(), "width": w, "height": h},
                "working_intrinsics": {"K": (K * 3).ravel().tolist(), "width": w * 3, "height": h * 3},
                "options": {"depth_consistency": {} if applied_rejections else None}}
    native = {"units": "m", "route": "bundlesdf", "components": [{"id": 0, "frames": frames}]}
    (route / "output/0").mkdir(parents=True)
    (route / "input/manifest.json").write_text(json.dumps(manifest))
    (route / "output/result.json").write_text(json.dumps(native))
    if applied_rejections:
        drop = np.zeros((h, w), bool)
        drop[42:54, 58:70] = True
        packed = {f"f_{fid:06d}": np.packbits(drop) for fid in ids}
        np.savez(route / "output/0/scanforge_depth_rejected.npz", __shape__=[h, w], **packed)
        (route / "output/0/scanforge_depth_filter.json").write_text('{"status":"applied"}')
    return route


@pytest.fixture
def o3d():
    return pytest.importorskip("open3d")


def test_temporal_split_uses_manifest_indices_including_invalid_poses():
    ids = list(range(100, 228, 2))
    valid = set(ids) - {100, 102, 104, 132, 164, 190}
    result = fusion.temporal_split(ids, valid, block_size=16, max_eval=7)
    assert result["train_frame_ids"] == [x for i, x in enumerate(ids) if i // 16 % 2 == 0 and x in valid]
    assert not set(result["train_frame_ids"]) & set(result["heldout_frame_ids"])
    assert len(result["eval_frame_ids"]) == 7
    assert result["eval_frame_ids"][0] == result["heldout_frame_ids"][0]
    assert result["eval_frame_ids"][-1] == result["heldout_frame_ids"][-1]
    # Cross-module contract, including rounding rather than flooring eval indices.
    from scanforge_server.handheld.poses.reconstruction_eval import temporal_split
    assert result == temporal_split(ids, valid, block_size=16, max_eval=7)


def test_masks_override_object_and_depth_rejections_are_mandatory():
    z = np.full((30, 40), .3, np.float32)
    obj, hand, unknown, rejected = [np.zeros(z.shape, bool) for _ in range(4)]
    obj[3:27, 3:37] = True
    hand[10, 10], unknown[10, 20], rejected[20, 20] = True, True, True
    z[20, 30] = np.nan
    copy = z.copy()
    result, counts = fusion.prepare_depth(z, obj, hand, unknown, rejected)
    assert result[10, 10] == result[10, 20] == result[20, 20] == result[20, 30] == 0
    assert np.all(result[6:15, 6:15] == 0)  # conservative hand dilation
    assert result[22, 10] == pytest.approx(.3)
    assert counts["integrated_px"] > 0
    np.testing.assert_equal(z, copy)
    assert obj[10, 10]  # full silhouettes are not overwritten by geometry filtering


def test_depth_boundaries_never_average_foreground_and_background():
    z = np.full((30, 40), .3, np.float32)
    z[:, 20:] = .5
    masks = [np.zeros(z.shape, bool) for _ in range(3)]
    masks[0][:] = True
    p = fusion.FusionParams(mask_erode_px=0, occluder_dilate_px=0, unavailable_dilate_px=0)
    result, _ = fusion.prepare_depth(z, *masks, params=p)
    assert not result[:, 18:22].any()
    assert result[10, 10] == pytest.approx(.3) and result[10, 30] == pytest.approx(.5)
    z[10, 10] = 0
    result, _ = fusion.prepare_depth(z, *masks, params=p)
    assert not result[8:13, 8:13].any()


def test_loader_uses_image_intrinsics_and_never_promotes_tracking_poses(tmp_path):
    route = _scene(tmp_path)
    native_path = route / "output/result.json"
    native = json.loads(native_path.read_text())
    f = native["components"][0]["frames"][1]
    f["valid"] = False
    f["tracking_T_CO"] = f.pop("T_CO")
    native_path.write_text(json.dumps(native))
    inputs = fusion.load_saved_inputs(route)
    assert inputs.width == 128 and inputs.height == 96
    assert inputs.K[0, 0] == 160.
    assert 1 not in inputs.poses
    with pytest.raises(ValueError, match="valid refined"):
        inputs.read_frame(1)
    (route / "input/0/occluders/f_000000.png").unlink()
    with pytest.raises(FileNotFoundError):
        inputs.read_frame(0)


def test_loader_verifies_revision_and_requires_applied_depth_rejections(tmp_path):
    route = _scene(tmp_path, applied_rejections=True)
    revision = tmp_path / "revision"
    revision.mkdir()
    (revision / "native_result.json").write_bytes((route / "output/result.json").read_bytes())
    inputs = fusion.load_saved_inputs(route, revision_dir=revision)
    assert inputs.rejected[0][45, 60]
    (revision / "native_result.json").write_text('{}')
    with pytest.raises(ValueError, match="revision"):
        fusion.load_saved_inputs(route, revision_dir=revision)
    (route / "output/0/scanforge_depth_rejected.npz").unlink()
    with pytest.raises(FileNotFoundError):
        fusion.load_saved_inputs(route)


def test_tsdf_recovers_metric_plane_and_rgb(o3d, tmp_path):
    inputs = fusion.load_saved_inputs(_scene(tmp_path))
    mesh, report = fusion.fuse_saved(inputs, inputs.poses)
    vertices = np.asarray(mesh.vertices)
    assert len(mesh.triangles) > 1000  # catches zero-voxel legacy integration on Windows
    assert np.percentile(np.abs(vertices[:, 2]), 99) < .0015
    assert np.max(np.abs(vertices[:, :2])) < .057
    np.testing.assert_allclose(np.asarray(mesh.vertex_colors).mean(0), np.array([220, 45, 20]) / 255, atol=.01)
    assert report["device"] == "CPU:0" and report["integrated_frames"] == 6


def test_tsdf_preserves_object_gauge_under_rigid_reparameterization(o3d, tmp_path):
    from scipy.spatial import cKDTree
    inputs = fusion.load_saved_inputs(_scene(tmp_path))
    mesh, _ = fusion.fuse_saved(inputs, inputs.poses)
    a = .7
    G = np.eye(4)
    G[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    G[:3, 3] = [.31, -.17, .11]
    inputs.poses = {fid: T @ np.linalg.inv(G) for fid, T in inputs.poses.items()}
    shifted, _ = fusion.fuse_saved(inputs, inputs.poses)
    vertices = np.asarray(shifted.vertices)
    original_gauge = (vertices - G[:3, 3]) @ G[:3, :3]
    assert np.percentile(np.abs(original_gauge[:, 2]), 99) < .0015
    assert np.percentile(cKDTree(np.asarray(mesh.vertices)).query(original_gauge)[0], 95) < .002


@pytest.mark.parametrize("kind", ["occluders", "unavailable", "no_depth", "background", "rejected"])
@pytest.mark.parametrize("free_space", [False, True])
def test_unknown_or_hand_observations_never_erase_or_create_surface(o3d, tmp_path, kind, free_space):
    from scipy.spatial import cKDTree
    inputs = fusion.load_saved_inputs(_scene(tmp_path))
    p = fusion.FusionParams(integrate_free_space=free_space)
    reference, _ = fusion.fuse_saved(inputs, [0, 1, 2], p)
    for fid in (3, 4, 5):
        folder = {"no_depth": "depth", "background": "masks"}.get(kind, kind)
        if kind == "rejected":
            inputs.rejected[fid] = np.ones((inputs.height, inputs.width), bool)
            continue
        path = inputs.sequence / folder / f"f_{fid:06d}.png"
        image = cv2.imread(str(path), -1)
        image[:] = 0 if kind in ("no_depth", "background") else 255
        cv2.imwrite(str(path), image)
    # A missing mask labels the old plane as background. Its depth is AT the plane,
    # not behind it, so positive-only free-space must still not erase the plane.
    actual, report = fusion.fuse_saved(inputs, inputs.poses, p)
    assert report["integrated_frames"] == 3
    assert len(actual.triangles) == len(reference.triangles)
    assert cKDTree(np.asarray(reference.vertices)).query(np.asarray(actual.vertices))[0].max() < 1e-7


def test_free_space_is_positive_only_and_requires_measured_depth_behind_voxel():
    coords = np.array([[0., 0, .3], [.01, 0, .3], [.02, 0, .3], [.03, 0, .3], [.04, 0, .3]])
    K = np.array([[30., 0, 0], [0, 30., 0], [0, 0, 1.]])
    # First is genuine background. Second unknown, third same-depth, fourth in
    # front (occluding), fifth nonfinite: only the first may add positive evidence.
    background = np.array([[.5, 0, .3, .2, np.nan]])
    values = np.array([-.5, -.5, -.5, -.5, -.5], np.float32)
    weights = np.ones(5, np.float32)
    updates = fusion.positive_background_update(coords, np.arange(5), values, weights,
                                                 background, K, np.eye(4), observation_weight=.1)
    assert updates == 1 and values[0] > -.5 and weights[0] == pytest.approx(1.1)
    np.testing.assert_array_equal(values[1:], -.5)
    np.testing.assert_array_equal(weights[1:], 1.)
    values[:] = 0
    weights[:] = 0
    fusion.positive_background_update(coords, np.arange(5), values, weights, background, K, np.eye(4))
    assert values[0] == 1. and not np.any(values < 0)  # unknown cannot create a surface


def test_free_space_preserves_plane_activates_no_background_and_is_order_independent(o3d, tmp_path):
    from scipy.spatial import cKDTree
    inputs = fusion.load_saved_inputs(_scene(tmp_path))
    # On this low-resolution render the real-data 8 px band is 15 mm wide,
    # outside the object blocks. A 1 px band exercises positive voxel updates.
    p = fusion.FusionParams(integrate_free_space=True, free_space_boundary_px=1)
    mesh, report = fusion.fuse_saved(inputs, inputs.poses, p)
    reverse, _ = fusion.fuse_saved(inputs, reversed(inputs.poses), p)
    vertices = np.asarray(mesh.vertices)
    assert np.percentile(np.abs(vertices[:, 2]), 99) < .0015
    assert np.max(np.abs(vertices[:, :2])) < .057
    assert report["free_space"]["positive_only"]
    assert report["free_space"]["two_pass_fixed_activation"]
    assert report["free_space"]["positive_voxel_updates"] > 0
    assert len(mesh.triangles) == len(reverse.triangles)
    assert cKDTree(vertices).query(np.asarray(reverse.vertices))[0].max() < 1e-6


def test_train_only_export_never_reads_heldout_images_and_refuses_overwrites(o3d, tmp_path):
    route = _scene(tmp_path)
    inputs = fusion.load_saved_inputs(route)
    split = fusion.temporal_split(inputs.frame_ids, inputs.poses, block_size=3)
    for fid in split["heldout_frame_ids"]:
        for folder in ("rgb", "depth", "masks", "occluders", "unavailable"):
            (inputs.sequence / folder / f"f_{fid:06d}.png").unlink()
    out = tmp_path / "fused"
    report = fusion.reconstruct(route, out, split=split)
    assert report["frame_ids"] == [0, 1, 2]
    assert len(report["source_images_sha256"]) == 15
    import trimesh
    mesh = trimesh.load(out / "model.glb", force="mesh", process=False)
    assert mesh.visual.kind == "vertex" and len(mesh.faces) > 1000
    assert (out / "report.json").exists() and (out / "model.ply").exists()
    with pytest.raises(FileExistsError):
        fusion.reconstruct(route, out, split=split)
    with pytest.raises(ValueError, match="immutable"):
        fusion.reconstruct(route, route / "bad-output", split=split)
    with pytest.raises(ValueError, match="provenance"):
        fusion.reconstruct(route, tmp_path / "wrong-source", split={**split, "result_sha256": "wrong-source"})
    split["heldout_frame_ids"].append(0)
    with pytest.raises(ValueError, match="partition"):
        fusion.reconstruct(route, tmp_path / "bad-split", split=split)


@pytest.mark.parametrize("kwargs", [{"voxel_m": 0}, {"truncation_m": .0001}, {"far_m": .05},
                                   {"mask_erode_px": -1}, {"min_weight": float("nan")}])
def test_invalid_parameters_fail_early(kwargs):
    with pytest.raises(ValueError):
        fusion.FusionParams(**kwargs)
