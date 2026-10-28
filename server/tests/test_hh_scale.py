"""Scale is a claim about calibration, not about how closely two depth maps agree."""
import json
import threading

import cv2
import numpy as np
import pytest

from scanforge_server.config import settings
from scanforge_server.handheld import calibration, orient, scale
from scanforge_server.handheld.bundle import Bundle, R_CAM_FROM_DEVICE
from scanforge_server.handheld.poses.contract import Component, FramePose, Points, PoseResult, backend_block
from scanforge_server.handheld.provenance import StageProvenance, atomic_json
from scanforge_server.pipeline.stages import Context


FMT = {"mode": "avf-lidar", "width": 128, "height": 96, "filtered": False}


def entry(**changes):
    value = {"device_model": "test-phone", "depth_format": FMT.copy(), "distance_band_m": [.2, .8],
             "bias": {"scale_factor": 1., "offset_m": 0.}, "uncertainty_m": .001,
             "reference_count": 1, "date": "2026-10-28", "source": "E3",
             "references": [{"id": "measured-print", "kind": "printed", "measurement_method": "calipers",
                             "measured_dimensions_m": {"length": .1002},
                             "manufacturing_error_m": {"length": .0002}}]}
    value.update(changes)
    return value


@pytest.fixture(autouse=True)
def isolated_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "home", tmp_path / "home")


def fixture_job(tmp_path, *, factor=.025, metric=False, bias=(1., 0.), withheld_bias=0., camera_position="back"):
    root = tmp_path / "job"
    job = {"input_type": "handheld", "handheld": {"frames": 10}}
    ctx = Context(root, job, threading.Event(), lambda *args: None, lambda value: job.update(value))
    K = np.array([[100., 0., 63.5], [0., 100., 47.5], [0., 0., 1.]])
    cam = {"width": 128, "height": 96, "K": K.ravel().tolist(), "model": "PINHOLE", "camera_position": camera_position}
    atomic_json(root / "hh/camera.json", cam)
    atomic_json(root / "bundle/rec/manifest.json", {"device": {"model": "test-phone"}, "mode": FMT["mode"], "depth_format": FMT})
    atomic_json(root / "hh/ingest.json", {"recording_root": "bundle/rec"})
    frames, poses = [], []
    x, y = np.meshgrid(np.linspace(-.08, .08, 9), np.linspace(-.055, .055, 7))
    points = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]) / factor
    folder = root / "poses/test"
    folder.mkdir(parents=True)
    np.save(folder / "points.npy", points)
    rng = np.random.default_rng(8)
    for i in range(10):
        angle = .03*i
        R = np.array([[np.cos(angle), -np.sin(angle), 0.], [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
        T = np.eye(4)
        T[:3, :3] = R
        distance = .48+.002*i
        T[:3, 3] = [0., 0., distance/factor]
        poses.append(FramePose(i, 0, True, T))
        gravity = np.asarray(R_CAM_FROM_DEVICE[camera_position]).T @ (-R @ np.array([0., 1., 0.]))
        frames.append({"id": i, "phase": "upright" if i < 3 else "scan", "gravity": gravity.tolist()})
        d = np.full((96, 128), (distance-bias[1])/bias[0], np.float32)
        d += rng.normal(0., .0002, d.shape).astype(np.float32)
        if i >= 7:
            d += withheld_bias
        (root / "hh/depth").mkdir(exist_ok=True)
        np.savez(root / f"hh/depth/f_{i:06d}.npz", depth=d, valid=np.ones_like(d, bool), K=K)
        lab = np.zeros((96, 128), np.uint8)
        lab[8:-8, 8:-8] = 1
        (root / "hh/labels").mkdir(exist_ok=True)
        cv2.imwrite(str(root / f"hh/labels/f_{i:06d}.png"), lab)
    atomic_json(root / "hh/frames.json", {"frames": frames, "calibration_frames": list(range(7)), "eval_frames": [7, 8, 9]})
    units = "m" if metric else "model"
    result = PoseResult(backend_block("test", "synthetic", {}), units, "metric" if metric else "similarity",
                        {k: v for k, v in cam.items() if k != "camera_position"},
                        [Component(0, 10, len(points), geometry={"file": "points.npy", "units": units})], poses)
    result.write(folder / "poses.json")
    atomic_json(root / "poses/selected.json", {"backend": "test", "component": 0, "pass": 1})
    return ctx


def read(ctx, name):
    return json.loads((ctx.job_dir / name).read_text())


def test_calibration_missing_is_normal():
    assert calibration.load() == {"version": 1, "entries": {}}
    assert calibration.lookup("test-phone", FMT, .4) is None
    assert not calibration.table_path().exists()


def test_calibration_roundtrip_and_matching():
    path = calibration.save_entry(entry())
    assert path == settings.data / "calibration/depth_calibration.json"
    assert calibration.validate(calibration.load())
    assert calibration.lookup({"model": "test-phone"}, FMT, .4) == entry()
    assert calibration.lookup("other-phone", FMT, .4) is None
    assert calibration.lookup("test-phone", {**FMT, "filtered": True}, .4) is None
    assert calibration.lookup("test-phone", {**FMT, "mode": "avf-truedepth"}, .4) is None
    assert calibration.lookup("test-phone", {**FMT, "width": 256}, .4) is None
    assert calibration.lookup("test-phone", FMT, .8) is None
    assert calibration.lookup("test-phone", FMT, .2) is not None
    assert calibration.lookup("test-phone", {}, .4) is None


@pytest.mark.parametrize("change", [
    {"uncertainty_m": -1}, {"uncertainty_m": float("nan")}, {"reference_count": 0},
    {"source": "guessed"}, {"date": "unknown"}, {"references": []},
    {"bias": {"scale_factor": -1, "offset_m": 0}}, {"distance_band_m": [.8, .2]},
])
def test_reject_invalid_calibration(change):
    with pytest.raises(ValueError):
        calibration.save_entry(entry(**change))
    assert not calibration.table_path().exists()


def test_printed_reference_requires_manufacturing_error():
    value = entry()
    del value["references"][0]["manufacturing_error_m"]
    with pytest.raises(ValueError):
        calibration.save_entry(value)


def test_overlapping_calibration_bands_rejected_atomically():
    calibration.save_entry(entry())
    before = calibration.table_path().read_bytes()
    with pytest.raises(ValueError, match="overlap"):
        calibration.save_entry(entry(distance_band_m=[.7, .9]))
    assert calibration.table_path().read_bytes() == before


def test_similarity_without_calibration_never_applies_estimate(tmp_path):
    ctx = fixture_job(tmp_path)
    scale.st_scale(ctx)
    report = read(ctx, "scale.json")
    assert report["scale_source"] == "similarity_fit"
    assert report["scale_status"] == "unscaled"
    assert report["validation_status"] == "consistency_only"
    assert "meters_per_unit" not in report
    assert report["uncalibrated_estimate"]["meters_per_unit"] == pytest.approx(.025, rel=.001)
    assert report["uncalibrated_estimate"]["uncertainty"] > 0
    assert report["consistency"]["status"] == "evaluated"
    assert report["consistency"]["frames_used"] == [7, 8, 9]
    assert report["consistency"]["median_abs_m"] < .001
    assert "never surface accuracy" in report["consistency"]["note"]
    assert ctx.job["handheld"]["scale"] == report
    assert ctx.job["handheld"]["frames"] == 10


def test_calibrated_similarity_applies_bias_and_reports_uncertainty(tmp_path):
    ctx = fixture_job(tmp_path, bias=(1.02, .004))
    calibration.save_entry(entry(bias={"scale_factor": 1.02, "offset_m": .004}))
    scale.st_scale(ctx)
    report = read(ctx, "scale.json")
    assert report["scale_status"] == "metric"
    assert report["validation_status"] == "calibrated"
    assert report["meters_per_unit"] == pytest.approx(.025, rel=.001)
    assert report["uncalibrated_estimate"] is None
    assert report["uncertainty"] > .00004
    assert report["calibration"]["entries"] == [entry(bias={"scale_factor": 1.02, "offset_m": .004})]
    assert report["consistency"]["bias_corrected"]
    assert report["consistency"]["median_abs_m"] < .001


def test_colmap_sparse_tracks_are_used_for_scale(tmp_path):
    ctx = fixture_job(tmp_path)
    folder = ctx.job_dir / "poses/test"
    result = PoseResult.read(folder / "poses.json")
    points = np.load(folder / "points.npy")
    tracks = [[] for _ in points]
    for frame in result.frames:
        X = points @ frame.R.T + frame.t
        uv = X @ result.K.T
        uv = uv[:, :2] / uv[:, 2:]
        for track, xy in zip(tracks, uv):
            track.append((frame.id, *xy))
    result.to_colmap(0, folder / "colmap/0", Points(points, tracks))
    # Prove that the sparse observations, not the optional geometry alias, supply the fit.
    result.component(0).geometry = None
    result.write(folder / "poses.json")
    scale.st_scale(ctx)
    assert read(ctx, "scale.json")["uncalibrated_estimate"]["meters_per_unit"] == pytest.approx(.025, rel=.001)


def test_depth_resolution_and_boundary_exclusion(tmp_path):
    from scanforge_server.handheld.adapter import scaled_K
    ctx = fixture_job(tmp_path)
    for path in (ctx.job_dir / "hh/depth").glob("*.npz"):
        with np.load(path) as sample:
            z = cv2.resize(sample["depth"], (64, 48), interpolation=cv2.INTER_NEAREST_EXACT)
            K = scaled_K(sample["K"], (128, 96), (64, 48))
        np.savez(path, depth=z, valid=np.ones_like(z, bool), K=K)
    scale.st_scale(ctx)
    assert read(ctx, "scale.json")["uncalibrated_estimate"]["meters_per_unit"] == pytest.approx(.025, rel=.001)
    # At most one-pixel object stripes are all boundaries, never scale evidence.
    for path in (ctx.job_dir / "hh/labels").glob("*.png"):
        lab = np.zeros((96, 128), np.uint8)
        lab[:, ::2] = 1
        cv2.imwrite(str(path), lab)
    scale.st_scale(ctx)
    assert read(ctx, "scale.json")["scale_source"] == "none"


def test_no_calibration_extrapolation_on_withheld_frames(tmp_path):
    ctx = fixture_job(tmp_path, withheld_bias=.1)
    calibration.save_entry(entry(distance_band_m=[.2, .55]))
    scale.st_scale(ctx)
    report = read(ctx, "scale.json")
    assert report["scale_status"] == "metric"
    assert report["consistency"]["status"] == "unavailable"
    assert report["consistency"]["frames_used"] == []
    assert "outside" in report["consistency"]["unavailable_reason"]


def test_withheld_depth_never_changes_fit(tmp_path):
    ctx = fixture_job(tmp_path, withheld_bias=.05)
    calibration.save_entry(entry())
    scale.st_scale(ctx)
    report = read(ctx, "scale.json")
    assert report["meters_per_unit"] == pytest.approx(.025, rel=.001)
    assert report["consistency"]["median_abs_m"] > .049
    assert set(report["calibration_frames_used"]).isdisjoint(report["consistency"]["frames_used"])


@pytest.mark.parametrize("calibrated", [False, True])
def test_metric_backend_still_requires_calibration(tmp_path, calibrated):
    ctx = fixture_job(tmp_path, factor=1., metric=True)
    if calibrated:
        calibration.save_entry(entry())
    scale.st_scale(ctx)
    report = read(ctx, "scale.json")
    assert report["scale_source"] == "metric_depth"
    assert report["scale_status"] == ("metric" if calibrated else "unscaled")
    assert report["validation_status"] == ("calibrated" if calibrated else "consistency_only")
    if calibrated:
        assert report["meters_per_unit"] == 1.
    else:
        assert "meters_per_unit" not in report
        assert report["uncalibrated_estimate"]["meters_per_unit"] == 1.


def test_metric_without_geometry_calibrates_sensor_but_cannot_claim_consistency(tmp_path):
    ctx = fixture_job(tmp_path, factor=1., metric=True)
    result = PoseResult.read(ctx.job_dir / "poses/test/poses.json")
    result.component(0).geometry = None
    result.write(ctx.job_dir / "poses/test/poses.json")
    calibration.save_entry(entry(bias={"scale_factor": 1.01, "offset_m": .002}))
    scale.st_scale(ctx)
    report = read(ctx, "scale.json")
    assert report["scale_status"] == "metric"
    assert report["meters_per_unit"] == pytest.approx(1.01+.002/.486, rel=.0001)
    assert report["consistency"]["status"] == "unavailable"
    assert report["consistency"]["samples"] == 0


def test_wrong_distance_band_does_not_certify_scale(tmp_path):
    ctx = fixture_job(tmp_path)
    calibration.save_entry(entry(distance_band_m=[.2, .4]))
    scale.st_scale(ctx)
    assert read(ctx, "scale.json")["scale_status"] == "unscaled"


def test_no_model_correspondences_is_none(tmp_path):
    ctx = fixture_job(tmp_path)
    for p in (ctx.job_dir / "hh/labels").glob("*.png"):
        cv2.imwrite(str(p), np.zeros((96, 128), np.uint8))
    scale.st_scale(ctx)
    report = read(ctx, "scale.json")
    assert (report["scale_source"], report["scale_status"], report["validation_status"]) == ("none", "unscaled", "none")
    assert report["consistency"]["status"] == "unavailable"


@pytest.mark.parametrize("status", [{"identity_status": "uncertain"}, {"identity_status": "tracking", "excluded": True}])
def test_nontracking_frames_are_not_scale_evidence(tmp_path, status):
    ctx = fixture_job(tmp_path)
    atomic_json(ctx.job_dir / "hh/seg/report.json", {"frames": [{"id": i, **status} for i in range(10)]})
    scale.st_scale(ctx)
    assert read(ctx, "scale.json")["scale_source"] == "none"


def test_manual_override_precedence_and_downstream_resolver(tmp_path):
    ctx = fixture_job(tmp_path)
    calibration.save_entry(entry())
    scale.st_scale(ctx)
    ctx.job["manual_scale"] = {"meters_per_unit": .04, "validation_status": "calibrated", "note": "wrong"}
    effective = scale.resolve_scale(ctx.job_dir, ctx.job)
    assert effective["scale_source"] == "manual"
    assert effective["validation_status"] == "manual_single_length"
    assert effective["meters_per_unit"] == .04
    assert "doesn't validate the whole surface" in effective["note"]
    assert "calibration" not in effective
    scale.st_scale(ctx)
    assert read(ctx, "scale.json") == effective


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True])
def test_invalid_manual_scale_rejected(value):
    with pytest.raises(ValueError):
        scale.manual_scale({"meters_per_unit": value})


def test_robust_scale_mad_handles_outliers():
    rng = np.random.default_rng(41)
    z = rng.uniform(8., 15., 1000)
    sensor = .03*z + rng.normal(0, .0002, len(z))
    sensor[:120] *= 1.8
    fit = scale.fit_depth_scale(np.column_stack([z, sensor]))
    assert fit["meters_per_unit"] == pytest.approx(.03, rel=.001)
    assert fit["inliers"] < 900
    assert fit["uncertainty"] > 0


def test_overlapping_frame_split_is_rejected():
    with pytest.raises(ValueError, match="disjoint"):
        scale.split_frames(range(10), {}, {"calibration_frames": [0, 1], "withheld_frames": [1, 2]})


def test_split_can_name_only_withheld_frames():
    assert scale.split_frames(range(5), {}, {"withheld_frames": [3, 4]}) == ([0, 1, 2], [3, 4], "explicit")


def test_calibration_file_is_a_provenance_dependency(tmp_path):
    ctx = fixture_job(tmp_path)
    before = StageProvenance(ctx, "scale", scale.st_scale).fingerprint
    calibration.save_entry(entry())
    after = StageProvenance(ctx, "scale", scale.st_scale).fingerprint
    assert before["config"]["calibration_sha256"] is None
    assert after["config"]["calibration_sha256"]


def test_manual_edits_preserve_earlier_stage_cache_keys(tmp_path):
    ctx = fixture_job(tmp_path)
    before_scale = StageProvenance(ctx, "scale", scale.st_scale).fingerprint
    before_orient = StageProvenance(ctx, "orient", orient.st_orient).fingerprint
    ctx.job["manual_scale"] = {"meters_per_unit": .03}
    ctx.job["orient_override"] = {"up_model": [1., 0., 0.]}
    assert StageProvenance(ctx, "scale", scale.st_scale).fingerprint == before_scale
    assert StageProvenance(ctx, "orient", orient.st_orient).fingerprint == before_orient


@pytest.mark.parametrize("position", ["back", "front"])
def test_upright_up_uses_device_camera_and_object_rotations(tmp_path, position):
    ctx = fixture_job(tmp_path, camera_position=position)
    orient.st_orient(ctx)
    report = read(ctx, "orient.json")
    np.testing.assert_allclose(report["up"], [0., 1., 0.], atol=1e-8)
    assert report["source"] == "upright_frames"
    assert report["frames_used"] == [0, 1, 2]
    assert report["spread_deg"] < 1
    assert report["status"] == "ok"


def test_no_upright_in_selected_component_requests_manual(tmp_path):
    ctx = fixture_job(tmp_path)
    result = PoseResult.read(ctx.job_dir / "poses/test/poses.json")
    result.components.append(Component(1, 3))
    for f in result.frames[:3]:
        f.component = 1
    result.recount()
    result.write(ctx.job_dir / "poses/test/poses.json")
    orient.st_orient(ctx)
    report = read(ctx, "orient.json")
    assert report["status"] == "needs_manual"
    assert report["up"] is None and report["source"] == "none"
    assert not report["frames_used"]
    assert "manually" in ctx.warnings[0]


def test_orientation_manual_override_precedes_upright(tmp_path):
    ctx = fixture_job(tmp_path)
    ctx.job["orient_override"] = {"up_model": [1., 0., 0.], "up": [0., 0., 1.]}
    orient.st_orient(ctx)
    report = read(ctx, "orient.json")
    assert report["up"] == [1., 0., 0.]
    assert report["source"] == "manual" and report["status"] == "ok"
    assert report["frames_used"] == []


def test_output_frame_override_uses_inverse_linear_transform(tmp_path):
    ctx = fixture_job(tmp_path)
    transform = np.array([[0., -3., 0., 12.], [3., 0., 0., 14.], [0., 0., 3., 18.], [0., 0., 0., 1.]])
    atomic_json(ctx.job_dir / "output/report.json", {"transform_model_to_output": transform.tolist()})
    ctx.job["orient_override"] = {"up": [0., 1., 0.]}
    orient.st_orient(ctx)
    report = read(ctx, "orient.json")
    np.testing.assert_allclose(report["up"], [1., 0., 0.])
    assert ctx.job["orient_override"]["up_model"] == report["up"]
    atomic_json(ctx.job_dir / "output/report.json", {"transform_model_to_output": np.eye(4).tolist()})
    assert orient.resolve_orientation(ctx.job_dir, ctx.job)["up"] == report["up"]


def test_robust_orientation_rejects_one_outlier():
    vectors = [[0., 1., 0.], [.001, 1., 0.], [-.001, 1., 0.], [1., 0., 0.]]
    vectors = np.asarray(vectors)
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    up, keep, spread = orient.robust_up(vectors)
    assert list(keep) == [True, True, True, False]
    assert spread < 1
    np.testing.assert_allclose(up, [0., 1., 0.], atol=1e-8)


def test_synthetic_make_scene_upright_gt(tmp_path):
    from scanforge_server.handheld import synthetic
    spec = synthetic.SceneSpec(fps=10, settle_s=.1, upright_s=.3, scan_s=.3,
                               rgb_size=(96, 72), depth_size=(24, 18), noise="none")
    scene = synthetic.make_scene(tmp_path / "scene", spec)
    bundle = Bundle.load(scene / "recording")
    gt = json.loads((scene / "gt/poses.json").read_text())["frames"]
    root = tmp_path / "orientation"
    frames = []
    for f in bundle.frames:
        phase = bundle.phase_at(f["t_rgb"])
        frames.append({**f, "phase": phase})
    atomic_json(root / "hh/frames.json", {"frames": frames})
    atomic_json(root / "hh/camera.json", {"camera_position": bundle.orientation["camera_position"]})
    poses = [FramePose(f["id"], 0, True, np.asarray(f["T_CO"]).reshape(4, 4)) for f in gt]
    result = PoseResult(backend_block("test", "GT", {}), "m", "metric",
                        {"width": 96, "height": 72, "K": [80., 0., 47.5, 0., 80., 35.5, 0., 0., 1.], "model": "PINHOLE"},
                        [Component(0, len(poses))], poses)
    result.write(root / "poses/test/poses.json")
    atomic_json(root / "poses/selected.json", {"backend": "test", "component": 0, "pass": 1})
    job = {}
    ctx = Context(root, job, threading.Event(), lambda *a: None, lambda v: job.update(v))
    orient.st_orient(ctx)
    report = read(ctx, "orient.json")
    # Generator's object reference frame is z-up, with the object upright in this phase.
    assert np.degrees(np.arccos(np.clip(np.dot(report["up"], [0., 0., 1.]), -1, 1))) < 1
    assert report["frames_used"]
