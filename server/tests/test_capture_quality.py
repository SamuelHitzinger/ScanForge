import cv2
import numpy as np
import pytest
from scanforge_server.handheld import adapter, quality, refine_frames
from scanforge_server.handheld.recon.color import balance_views, reject_glare


def test_apple_log_neutral_and_monotonic():
    # Independent black and middle grey code points in the Apple Log profile.
    assert quality.inverse_log(0.150477) == pytest.approx(0, abs=1e-4)
    assert quality.inverse_log(0.488272) == pytest.approx(.18, abs=.001)
    x = np.linspace(0, 65535, 1024).astype(np.uint16)
    rgb = quality.log_to_display(np.repeat(x[None, :, None], 3, axis=2))
    assert np.all(np.diff(rgb[0].astype(int), axis=0) >= 0)
    assert np.ptp(rgb[0].astype(int), axis=1).max() <= 1


def test_downsampling_does_not_alias_checkerboard():
    image = ((np.indices((128, 128)).sum(0) % 2) * 255).astype(np.uint8)
    y, x = np.indices((32, 32)).astype(np.float32) * 4
    x[0] = -10000
    result = quality.remap(image, x, y)
    assert np.all(result[0] == 0)
    assert abs(float(result[2:-2, 2:-2].mean()) - 127.5) <= 1


def test_scores_do_not_pick_glare_occlusion_or_motion_over_subject():
    frames = [dict(flow_px=0.1, exposure_s=0.01) for _ in range(5)]
    frames[2]["gyro_rad_s"] = 1.5
    frames[4]["focus_transition"] = True
    scores = {i: dict(detail=300, area=1000, clipped=0) for i in range(5)}
    scores[0]["area"] = 80
    scores[1]["clipped"] = 0.7
    scores[3]["detail"] = 30
    assert quality.choose(0, range(5), scores, frames) == 3
    assert quality.choose(1, range(5), {}, frames) == 1


def test_macro_motion_groups_keep_seed_and_skip_focus_sweep():
    rows = [dict(id=i, phase="scan", t=i/30, use=dict(track=True, pose=i%4 == 0), focus_transition=i==7)
            for i in range(36)]
    parts = list(refine_frames.groups(rows, 0))
    assert len(parts) == 8
    assert [i for _, group in parts for i in group] == [i for i in range(1, 36) if i != 7]
    assert 7 not in adapter.working_frames(rows, range(36), 0, 16)


def test_burst_reduces_noise_without_painting_over_edges_or_hands():
    rng = np.random.default_rng(33)
    image = np.full((256, 256, 3), 100, np.uint8)
    cv2.circle(image, (128, 110), 52, (200, 200, 200), -1)
    def noisy():
        return np.clip(image + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8)
    inside = np.ones(image.shape[:2], bool)
    support = inside.copy()
    support[:32] = False
    base = noisy()
    result, used = quality.merge_burst(base, [(noisy(), support), (noisy(), support)], inside)
    assert used == 2
    assert np.array_equal(result[:32], base[:32])
    assert np.array_equal(result[110, 180], base[110, 180])
    assert result[36:52].std() < base[36:52].std() * 0.85
    assert quality.merge_burst(base, [(255 - base, inside)], inside)[1] == 0


def test_overlapping_colour_correction_and_genuine_white():
    vertices = np.tile(np.arange(100), 3)
    frames = np.repeat(np.arange(3), 100)
    pixels = np.repeat(np.array([90, 100, 120]), 300).reshape(-1, 3).astype(np.uint8)
    unchanged = balance_views(vertices, frames, pixels, np.ones(3), 100)
    assert np.array_equal(unchanged, pixels)
    balanced = balance_views(vertices, frames, pixels, np.array([0.8, 1., 1.4]), 100)
    assert np.ptp(balanced) <= 1
    samples = np.repeat(np.array([60, 253, 249, 253], np.uint8)[:, None], 3, axis=1)
    weights = reject_glare(np.array([0, 0, 1, 1]), samples, np.ones(4), 2)
    assert weights[1] < 0.1 and np.all(weights[[0, 2, 3]] == 1)


def test_refinement_replaces_only_its_slot_and_keeps_ingest(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scanforge_server.handheld.provenance import sha256

    mask = tmp_path / "mask"
    (mask / "labels_track").mkdir(parents=True)
    staging = tmp_path / "staging"
    staging.mkdir()
    (tmp_path / "capture").mkdir()
    images = []
    records, frames, statuses = [], [], {}
    for i in range(6):
        image = np.full((96, 96, 3), 110, np.uint8)
        if i == 2:
            image[::4] = 145
        images.append((i, image))
        frames.append(dict(id=i, t=i/30, phase="scan", use=dict(pose=i in (0, 1, 5), track=True),
                           frame_quality={"version": 1}, iso=200))
        records.append(dict(id=i, rgb_working="initial" if i in (0, 1, 5) else None, selection={}))
        statuses[i] = {"identity_status": "tracking"}
        cv2.imwrite(str(mask / f"labels_track/f_{i:06d}.png"), np.ones((96, 96), np.uint8))
    monkeypatch.setattr(refine_frames.Bundle, "load", lambda root: SimpleNamespace(mode="avf-lidar"))
    monkeypatch.setattr(adapter, "decode_rgb", lambda *args, **kwargs: (pair for pair in images))
    y, x = np.indices((96, 96), dtype=np.float32)
    spaces = SimpleNamespace(data={"tracking": [96, 96]}, convert=lambda xy, *a: xy,
                             remap=lambda *a: (x, y))
    stats = refine_frames.refine(tmp_path, staging, tmp_path / "prepared", records,
        {"frames": frames, "seed": {"frame_id": 0}}, {"recording_root": "capture", "recording_sha256": {}},
        mask, statuses, spaces, None)
    assert stats == dict(version=1, slots=2, changed=1, denoised=0)
    assert frames[1]["use"]["pose"] and not frames[2]["use"]["pose"]
    assert records[0]["rgb_working"] == records[5]["rgb_working"] == "initial"
    assert records[1]["rgb_working"] is None
    ref = records[2]["rgb_working"]
    assert ref["path"] == "prepared/quality_000002.jpg"
    assert ref["sha256"] == sha256(staging / "quality_000002.jpg")


def test_lower_depth_cadence_is_distinct_from_real_drops():
    from scripts.check_capture import drop_rows, timestamp_check
    data = [dict(id=0, t_depth=0., target_depth_fps=15),
            dict(id=1, depth_sync_state="nil_synchronized_data", depth_missing=True, expected_depth_share=0.5),
            dict(id=2, t_depth=1/15, target_depth_fps=15),
            dict(id=3, depth_sync_state="flagged_drop", depth_missing=True, expected_depth_share=0.5),
            dict(id=4, t_depth=3/15, target_depth_fps=15)]
    assert [row["frame_id"] for row in drop_rows(data)["events"]] == [3]
    assert [row["after_frame_id"] for row in timestamp_check(data, "depth", 30)["gaps"]] == [2]


def test_log_decoding_actual_hevc_main10(tmp_path):
    import shutil
    import subprocess
    from types import SimpleNamespace

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg unavailable")
    movie = tmp_path / "test.mov"
    subprocess.run([ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i", "color=gray:size=128x96:rate=30",
                    "-frames:v", "2", "-pix_fmt", "yuv420p10le", "-c:v", "libx265", "-x265-params",
                    "pools=1:log-level=error", str(movie)], check=True)
    bundle = SimpleNamespace(root=tmp_path, manifest={"rgb_format": {"encoding": "apple_log_10bit_bt2020"},
        "video_segments": [dict(index=0, file=movie.name, width=128, height=96, frames=2, complete=True)]},
        frames=[dict(id=i, seg=0, seg_frame=i) for i in range(2)])
    decoded = list(adapter.decode_rgb(bundle))
    assert len(decoded) == 2
    assert decoded[0][1].shape == (96, 128, 3)
    assert np.ptp(decoded[0][1].astype(int)) <= 3
    assert 100 < decoded[0][1].mean() < 150


def test_stationary_bins_follow_orbit_not_roll_or_turn_in_hand():
    frames = []
    for t in range(100):
        a = max(0, t-49) * 0.015
        frames.append(dict(attitude=[0, np.sin(a), 0, np.cos(a)], frame_quality={"version": 1}))
    scan = list(range(100))
    parts = adapter.view_bins(frames, scan, 20, True)
    assert len(parts) == 20 and all(len(p) for p in parts)
    assert list(np.concatenate(parts)) == scan
    assert sum(p[0] >= 50 for p in parts) > 10
    assert all(len(p) == 5 for p in adapter.view_bins(frames, scan, 20, False))
    frames[15].pop("attitude")
    assert all(len(p) == 5 for p in adapter.view_bins(frames, scan, 20, True))


def test_log_preserves_black_and_maps_saturation_to_white():
    image = np.array([[[0, 0, 9800], [65535, 65535, 65535]]], dtype=np.uint16)
    assert quality.log_to_display(image).tolist() == [[[0, 0, 0], [255, 255, 255]]]


def test_unknown_noise_cannot_win_on_detail_alone():
    scores = {0: dict(area=200, detail=40, clipped=0), 1: dict(area=210, detail=None, clipped=0)}
    assert quality.choose(0, [0, 1], scores, [{}, {}]) == 0
    assert quality.choose(1, [0, 1], scores, [{}, {}]) == 1


def test_cadence_for_intentional_step_and_real_gap():
    from scanforge_server.handheld.capture_cadence import capture_cadence
    class Bundle:
        manifest = {"rgb_format": {"fps": 30}}
        phases = []
        frames = [dict(id=i, t_depth=t/30, chunk=0, seg=0, t_rgb=t/30,
                       target_rgb_fps=15 if i >= 2 else 30, target_depth_fps=15 if i >= 2 else 30)
                  for i, t in enumerate((0, 1, 2, 4, 6, 10))]
        def depth_frames(self):
            return self.frames
    result = capture_cadence(Bundle())["whole"]
    for stream in ("rgb", "depth"):
        assert result[stream]["slot_model"]["inferred_missing_slots"] == 1
