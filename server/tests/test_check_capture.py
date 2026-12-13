import json

from scripts import check_capture


def test_frame_quality_uses_stored_rgb_and_keeps_missing_noise_unknown():
    rows = [{"seg": 0, "t_rgb": 1, "frame_quality": {"version": 1, "mean": 100}, "iso": 400},
            {"t_rgb": 2, "frame_quality": {"version": 1, "mean": 5}, "next_iso_request": 428},
            {"seg": 1, "t_rgb": 3, "iso": 428, "gain_hold": "readback_timeout"}]
    result = check_capture.frame_quality(rows)
    assert result["stored"] == 2 and result["measured"] == 1
    assert result["centre"]["mean"]["median"] == 100
    assert result["centre"]["flat_noise_rms"] is None
    assert result["camera"]["iso"]["max"] == 428
    assert result["gain_requests"] == 1 and result["gain_hold_reasons"] == ["readback_timeout"]
    assert check_capture.frame_quality(rows[2:]) is None


def test_check_reports_each_drop_and_cadence_gap(tmp_path):
    manifest = {
        "rgb_format": {"width": 4032, "height": 3024, "fps": 30},
        "rgb_delivered_size": [4032, 3024], "depth_format": {"fps": 30},
        "stats": {"rgb_frames": 1000, "duration_s": 1000 / 30,
                  "rgb_source_dropped": 1, "rgb_writer_dropped": 1, "depth_source_dropped": 1},
        "capture_settings": {"auto_setup": {"version": 1, "focus": {"sharp_range_m": [0.2, 0.3]}}},
        "coverage": {"mode": "world", "samples": [{"live_pose": {"tracking": True}},
                                                 {"live_pose": {"tracking": False}}, {"live_pose": {}}]},
    }
    rows = [
        {"id": 1, "seg": 0, "t_rgb": 1.0, "t_depth": 1.0, "warning_moving_too_fast": False},
        {"id": 2, "rgb_dropped": True, "rgb_sync_state": "flagged_drop",
         "depth_sync_state": "flagged_drop", "depth_missing": True},
        {"id": 3, "seg": 0, "t_rgb": 1 + 2 / 30, "t_depth": 1 + 2 / 30},
        {"id": 4, "rgb_dropped": True, "rgb_sync_state": "delivered", "rgb_storage_state": "encoder_rejected"},
        {"id": 5, "seg": 0, "t_rgb": 1.4, "t_depth": 1.4},
        {"id": 6, "seg": 0, "t_rgb": 1.4, "t_depth": 1.41},
        {"id": 7, "seg": 0, "t_depth": 1.44},
    ]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "frames.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    result = check_capture.check(tmp_path)
    assert [event["frame_id"] for event in result["drops"]["events"]] == [2, 4]
    assert [event["after_frame_id"] for event in result["cadence"]["rgb"]["gaps"]] == [1, 3]
    assert len(result["cadence"]["rgb"]["nonincreasing_intervals"]) == 1
    assert result["cadence"]["rgb"]["invalid_timestamp_frame_ids"] == [7]
    assert len(result["cadence"]["depth"]["gaps"]) == 2
    assert "RGB source drops 1" in result["problems"]
    assert "RGB writer drops 1" in result["problems"]
    assert "depth source drops 1" in result["problems"]
    assert result["auto_setup"]["focus"]["sharp_range_m"] == [0.2, 0.3]
    assert result["coverage"]["pose_samples"] == 3
    assert result["coverage"]["pose_sample_tracked_share"] == 0.5
    assert "samples" not in result["coverage"]


def test_older_recordings_leave_new_metrics_unknown(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "frames.jsonl").write_text('{"id":10,"t_rgb":3.0}\n{"id":11,"t_rgb":3.1}\n', encoding="utf-8")
    result = check_capture.check(tmp_path)
    assert result["cadence"]["rgb"]["gaps"] is None
    assert result["drops"]["counts"] is None
    assert result["frames"]["rgb_dropped_source"] is None
    assert result["frames"]["depth_gap_max_frames"] is None
    assert result["heat"] == {"thermal_max": None, "system_pressure_max": None}
    assert result["auto_setup"] is None
    assert result["coverage"] is None
    assert "coverage: unknown" in check_capture.show(result)


def test_per_sample_duration_precedes_declared_cadence():
    rows = [{"id": 1, "t_rgb": 100, "rgb_sample_duration_s": 0.05}, {"id": 2, "t_rgb": 100.06}]
    assert check_capture.timestamp_check(rows, "rgb", 30)["gaps"] == []


def test_coverage_checks_exact_committed_samples_and_mask_times():
    rows = [{"seg": 0, "t_rgb": 10.0, "chunk": 0, "t_depth": 10.001},
            {"seg": 0, "t_rgb": 10.2, "chunk": 0, "t_depth": 10.201},
            {"rgb_dropped": True, "t_rgb": 10.3, "t_depth": 10.301}]
    def sample(t, d, mask):
        return {"rgb_time": t, "depth_time": d, "mask_time": mask,
                "live_pose": {"timestamp": t, "tracking": True},
                "processing_ms": 20, "mask_processing_age_s": 0.08, "observation_eligible": True}
    result = check_capture.coverage_metrics({"samples": [sample(10, 10.001, 10),
        sample(10.2, 10.201, 10.1), sample(10.3, 10.301, 10.3)]}, rows)
    assert result["sample_integrity_faults"] == [
        {"sample_index": 1, "rgb_time": 10.2, "issues": ["mask_timestamp_mismatch"]},
        {"sample_index": 2, "rgb_time": 10.3, "issues": ["rgb_not_committed", "depth_not_committed"]}]
    assert abs(result["tracked_interval_max_s"] - 0.2) < 1e-8
    assert result["worker_processing_median_ms"] == 20
    assert result["qualified_surface_samples"] == 3


def test_coverage_rgb_only_pose_has_no_invented_depth():
    raw = {"samples": [{"rgb_time": 1, "live_pose": {"timestamp": 1, "tracking": True},
                        "geometry_available": False, "mask_time": 1}]}
    assert check_capture.coverage_metrics(raw, [{"seg": 0, "t_rgb": 1}])["sample_integrity_faults"] == []
    raw["samples"][0]["geometry_available"] = True
    assert check_capture.coverage_metrics(raw, [{"seg": 0, "t_rgb": 1}])["sample_integrity_faults"][0]["issues"] == ["geometry_without_depth"]


def test_mesh_uses_committed_past_rgb_and_reports_capacity():
    rows = [{"seg": 0, "t_rgb": 1}, {"seg": 0, "t_rgb": 2}]
    samples = [
        {"rgb_time": 2, "surface_mesh": {"source_rgb_time": 1, "revision": 1}},
        {"rgb_time": 2, "surface_mesh": {"source_rgb_time": 1, "revision": 1}},
        {"rgb_time": 2, "surface_mesh": {"source_rgb_time": 3, "revision": 2, "triangle_capacity_reached": True}},
    ]
    report = check_capture.coverage_metrics({"samples": samples}, rows)
    assert report["mesh_age_max_s"] == 1
    assert report["mesh_publications_observed"] == 2
    assert report["mesh_capacity_reached"] is True
    assert report["mesh_source_faults"] == [
        {"source_rgb_time": 3, "issue": "mesh_rgb_not_committed"},
        {"source_rgb_time": 3, "issue": "mesh_from_future_frame"},
    ]


def test_revisit_evidence_must_use_two_committed_past_frames():
    rows = [{"seg": 0, "t_rgb": 1}, {"seg": 0, "t_rgb": 2}, {"seg": 0, "t_rgb": 3}]
    samples = [
        {"rgb_time": 3, "object_revisits": {"source_rgb_time": 2, "candidate_source_time": 1, "accepted_loops": 2},
         "surface_mesh": {"source_rgb_time": 1, "global_pose_revision": 2}},
        {"rgb_time": 3, "object_revisits": {"source_rgb_time": 4, "candidate_source_time": 4}},
    ]
    report = check_capture.coverage_metrics({"samples": samples}, rows)
    assert report["accepted_revisit_corrections"] == 2
    assert report["mesh_global_pose_revision"] == 2
    assert report["revisit_source_faults"] == [
        {"source_rgb_time": 4, "issue": "revisit_rgb_not_committed"},
        {"source_rgb_time": 4, "issue": "revisit_from_future_frame"},
        {"source_rgb_time": 4, "issue": "invalid_revisit_reference"},
    ]
