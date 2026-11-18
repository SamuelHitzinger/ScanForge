import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from scanforge_server.handheld.coverage import CoverageConfig, CoverageMap, depth_surface
from scripts.coverage import replay
from recording_fixtures import make_bundle


def add_view(coverage, angle, *, distance=0.25, point=(0.002, 0.002, 0.002),
             normal=(0, 0, -1), tracking=True, blur=1.0, sharp=(0.15, 0.4)):
    theta = math.radians(angle)
    c, s = math.cos(theta), math.sin(theta)
    pose = np.eye(4)
    pose[:3, :3] = [[c, 0, -s], [0, 1, 0], [s, 0, c]]
    pose[:3, 3] = point - distance * pose[:3, 2]
    n = np.asarray(normal, dtype=float) @ pose[:3, :3]
    # Multiple depth pixels in one cell cannot create extra observations.
    coverage.update([[0, 0, distance], [0, 0, distance]], [n, n], pose,
                    tracking_valid=tracking, motion_blur_px_1920=blur, sharp_range_m=sharp)


def test_coverage_requires_three_pairwise_independent_real_views():
    coverage = CoverageMap(CoverageConfig(max_voxels=10))
    for a in (0, 12, 13, 22, 24):
        add_view(coverage, a)
    assert coverage.surface()[1].tolist() == [1]
    add_view(coverage, 30)
    assert coverage.surface()[1].tolist() == [2]
    add_view(coverage, 24)  # Near the first and second accepted view.
    assert coverage.surface()[1].tolist() == [2]
    add_view(coverage, -28)
    assert coverage.surface()[1].tolist() == [3]
    assert coverage.surface()[2].tolist() == [8]


def test_coverage_checks_baseline_even_with_enough_angle():
    coverage = CoverageMap(CoverageConfig(max_voxels=10, min_baseline_m=0.1))
    add_view(coverage, 0, distance=0.17)
    add_view(coverage, 30, distance=0.17)
    assert coverage.surface()[1].tolist() == [1]
    add_view(coverage, 36, distance=0.17)
    assert coverage.surface()[1].tolist() == [2]


def test_coverage_pauses_if_pose_uncertain_and_leaves_quality_unknown():
    coverage = CoverageMap(CoverageConfig(max_voxels=3))
    add_view(coverage, 0, tracking=False)
    assert coverage.summary()["voxels"] == 0
    assert coverage.summary()["seen_voxel_shares"]["green"] is None
    add_view(coverage, 0, blur=None)
    add_view(coverage, 0, sharp=None)
    add_view(coverage, 10, blur=4.81)
    add_view(coverage, 10, sharp=(0.26, 0.4))
    add_view(coverage, 72)
    assert coverage.surface()[1].tolist() == [0]
    assert coverage.surface()[2].tolist() == [0]
    add_view(coverage, 0)
    add_view(coverage, 35, tracking=False)
    assert coverage.surface()[1].tolist() == [1]
    assert coverage.summary()["frames_pose_unusable"] == 2
    assert coverage.summary()["unknown_unseen_extent"] is True


def test_full_map_keeps_existing_surface_and_rejects_opposite_normals():
    coverage = CoverageMap(CoverageConfig(max_voxels=1))
    add_view(coverage, 0)
    add_view(coverage, 30, point=(0.02, 0, 0))
    add_view(coverage, 180, normal=(0, 0, 1))
    assert coverage.surface()[1].tolist() == [1]
    assert coverage.summary()["capacity_omissions"] == 2
    add_view(coverage, -30)
    assert coverage.surface()[1].tolist() == [2]


def test_thin_front_and_back_keep_independent_surface_histories():
    coverage = CoverageMap(CoverageConfig(max_voxels=4))
    add_view(coverage, 0, point=(.004, .004, .004))
    add_view(coverage, 180, point=(.004, .004, .007), normal=(0, 0, 1))
    assert coverage.summary()["voxels"] == 2
    assert coverage.surface()[1].tolist() == [1, 1]
    add_view(coverage, 30, point=(.004, .004, .004))
    assert coverage.surface()[1].tolist() == [2, 1]
    assert coverage.support_counts([[.004, .004, .004], [.004, .004, .007],
                                    [.004, .004, .0055]]).tolist() == [1, 1]


def test_depth_surface_rejects_occlusion_and_mask_edges():
    depth = np.full((7, 7), 0.25)
    depth[:, 4:] = 0.5
    K = [[4, 0, 3], [0, 4, 3], [0, 0, 1]]
    points, normals = depth_surface(depth, K)
    assert len(points) == 15  # Three columns with all four neighbors on the same surface.
    np.testing.assert_allclose(normals, np.tile([0, 0, -1], (15, 1)))
    mask = np.zeros_like(depth, dtype=bool)
    mask[1:6, 0:3] = True
    points, _ = depth_surface(depth, K, mask=mask)
    assert len(points) == 3
    assert (points[:, 2] == 0.25).all()


def test_live_pose_matching_requires_exact_unique_timestamp_and_component():
    row = {"id": 10, "seg": 0, "t_rgb": 2.5}
    pose = {"timestamp": 2.5, "camera_to_map": np.eye(4).ravel().tolist(), "tracking": True,
            "coordinate_frame": "object", "component_id": 0}
    sample = {"rgb_time": 2.5, "live_pose": pose}
    bundle = SimpleNamespace(frames=[row], manifest={"coverage": {"samples": [sample]}})
    assert replay.live_samples(bundle) == {10: sample}
    assert replay.exact_live_pose(sample, 2.5, "object") is not None
    assert replay.exact_live_pose(sample, 2.51, "object") is None
    assert replay.exact_live_pose(sample, 2.5, "world") is None
    assert replay.exact_live_pose({**sample, "live_pose": {**pose, "component_id": 1}}, 2.5, "object") is None
    assert replay.exact_live_pose({**sample, "live_pose": {**pose, "tracking": False}}, 2.5, "object") is None
    bundle.manifest["coverage"]["samples"].append(sample)
    assert replay.live_samples(bundle) == {}


def test_live_depth_matching_never_substitutes_a_nearby_unlogged_sample():
    row = {"id": 10, "t_rgb": 2.5}
    near = {"frame_id": 9, "chunk": 0, "chunk_frame": 8, "t": 2.49}
    assert replay.paired_live_depth(row, {}, [near], np.array([2.49])) is None
    assert replay.paired_live_depth(row, {"depth_time": 2.491}, [near], np.array([2.49])) is None
    exact = replay.paired_live_depth(row, {"depth_time": 2.49}, [near], np.array([2.49]))
    assert exact["frame_id"] == 9
    assert exact["dt_ms"] == pytest.approx(-10)


def test_in_hand_mask_evaluates_native_rgb_coordinates_and_rejects_invalid_payload():
    mask = {"width": 80, "height": 60, "values_rle": [40, 0, 40, 1] * 60}
    uv = np.array([[[0.8, 0.1], [0.2, 0.1]], [[1.0, 0.25], [0.8, 0.7]]])
    assert replay.native_object_mask(mask, uv).tolist() == [[True, False], [False, True]]
    assert replay.native_object_mask({**mask, "values_rle": [4_801, 1]}, uv) is None


@pytest.mark.parametrize("missing", [None, "depth_to_rgb_kind", "intrinsics_reference", "distortion_center", "rgb_pixel_origin"])
def test_replay_applies_recorded_quality_gate_to_exact_live_samples(tmp_path, missing):
    root = make_bundle(tmp_path / "recording", frames=2, distance=0.25, noise=0)
    frame_path, manifest_path = root / "frames.jsonl", root / "manifest.json"
    frames = [json.loads(line) for line in frame_path.read_text(encoding="utf-8").splitlines()]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    transform = np.eye(4).ravel().tolist()
    samples = []
    for frame, eligible in zip(frames, (False, True)):
        frame["K_pixel_origin"] = "top_left_pixel_corner"
        frame["depth_cal"] = {
            "version": 2, "source": "AVCameraCalibrationData", "pixel_origin": "top_left_pixel_corner",
            "registered_to_rgb": True, "depth_to_rgb_direction": "depth_to_rgb", "depth_to_rgb_units": "m",
            "depth_to_rgb": transform, "depth_to_rgb_kind": "already_registered",
            "depth_intrinsics_reference": [64, 48], "intrinsics_reference": [64, 48], "distortion_center": [32, 24],
            "depth_intrinsics": [50, 0, 32, 0, 50, 24, 0, 0, 1], "rectified": True,
        }
        if missing == "rgb_pixel_origin":
            del frame["K_pixel_origin"]
        elif missing:
            del frame["depth_cal"][missing]
        samples.append({
            "rgb_time": frame["t_rgb"], "depth_time": frame["t_depth"],
            "observation_eligible": eligible, "predicted_blur_px_1920": 0.5, "sharp_range_m": [0.2, 0.3],
            "live_pose": {"timestamp": frame["t_rgb"], "camera_to_map": transform,
                          "tracking": True, "coordinate_frame": "world", "component_id": 0},
        })
    manifest.update(rgb_format={"width": 640, "height": 480, "fps": 30},
                    depth_format={"width": 64, "height": 48, "fps": 30, "units": "m", "type": "z",
                                  "dtype": "float32", "registered_to_rgb": True},
                    coverage={"mode": "world", "samples": samples})
    frame_path.write_text("\n".join(map(json.dumps, frames)), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    args = SimpleNamespace(recording=root, reconstruction=None, job=None, target=None, stereo_points=None, focus_range=None,
                           voxel_m=None, frame_stride=1, motion_warning_proxy=False)
    result = replay.bundle_report(args)
    if missing:
        assert result["status"] == "unavailable"
        assert result["coverage"]["frames_with_quality"] == 0
        assert result["frames"]["unavailable_calibrated_depth_or_mask"] == 2
        return
    assert result["status"] == "estimated"
    assert result["device_validated"] is False
    assert result["pose_source"] == "recorded_live_tracking"
    assert result["motion_sources"] == {"recorded_live_quality_gate_rejected": 1, "recorded_live_predicted_blur": 1}
    assert result["coverage"]["frames_with_quality"] == 1
    assert result["coverage"]["voxel_counts"]["red"] > 0
    assert result["coverage"]["voxel_counts"]["yellow"] == 0


def test_synthetic_visibility_and_empty_state_completeness():
    points = np.array([[0, 0, 0.25], [0, 0, 0.35], [2, 0, 0.25]])
    K = np.array([[4, 0, 2], [0, 4, 2], [0, 0, 1]])
    z = np.full((5, 5), 0.25)
    labels = np.ones_like(z, dtype=np.uint8)
    assert replay.visible_samples(points, np.eye(4), K, z, labels, K).tolist() == [0]
    labels[2, 2] = 2
    assert not len(replay.visible_samples(points, np.eye(4), K, z, labels, K))
    stats, comparisons = replay.completeness(np.array([0, 1, 3]), np.array([0.003, 0.002, 0.0008]))
    assert stats["unknown"]["within_2mm"] == 0
    assert stats["red"]["within_2mm"] == 1
    assert stats["yellow"]["within_1mm"] is None
    assert comparisons["within_1mm"]["monotonic"] is None
    assert comparisons["within_1mm"]["green_minus_red"] == pytest.approx(1)
