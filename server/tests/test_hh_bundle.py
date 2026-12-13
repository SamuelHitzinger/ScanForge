"""Handheld v1 contracts, including crash checkpoints and lab compatibility."""
import hashlib
import json
import shutil

import numpy as np
import pytest

from scanforge_server.handheld.bundle import Bundle, R_CAM_FROM_DEVICE, _gaps
from scanforge_server.handheld.synthetic import SceneSpec, make_scene
from recording_fixtures import make_bundle


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return make_scene(tmp_path_factory.mktemp("hh-bundle"), SceneSpec(
        fps=10, settle_s=.2, upright_s=.2, scan_s=3.2, rgb_size=(96, 72),
        depth_size=(24, 18), noise="none", segment_seconds=3, confidence=True))


@pytest.fixture
def rec(scene, tmp_path):
    return shutil.copytree(scene / "recording", tmp_path / "recording")


def manifest(rec, change):
    p = rec / "manifest.json"
    m = json.loads(p.read_text())
    change(m)
    p.write_text(json.dumps(m))


def checkpoint(rec, name, data=None):
    data = (rec / name).read_bytes() if data is None else data
    return {"bytes": len(data), "lines": len(data.splitlines()), "sha256": hashlib.sha256(data).hexdigest()}


def test_adaptive_exposure_preserves_focus_timestamp_and_per_sample_values(rec):
    path = rec / "frames.jsonl"
    frames = [json.loads(line) for line in path.read_text().splitlines()]
    for index, row in enumerate(frames):
        row.update(iso=400 if index < 20 else 428, iso_relative_to_lock=1 if index < 20 else 1.07,
                   frame_quality={"version": 1, "mean": 135, "scope": "whole"})
    path.write_bytes(b"".join((json.dumps(row) + "\n").encode() for row in frames))

    def update(m):
        m["rgb_format"]["locks"].update(exposure_scope="verified_initial_exposure_fixed_shutter_bounded_iso")
        m["checksums"]["frames.jsonl"] = m["metadata"]["frames.jsonl"] = checkpoint(rec, "frames.jsonl")

    manifest(rec, update)
    recording = Bundle.load(rec)
    assert recording.validate_for_handheld(recording.verify()) == []
    assert recording.rgb_format["locks"]["t_locked"] == recording.manifest["rgb_format"]["locks"]["t_locked"]
    assert recording.frames[21]["iso"] == 428
    assert recording.frames[21]["frame_quality"]["mean"] == 135


def test_round_trip(scene):
    b = Bundle.load(scene / "recording")
    r = b.verify()
    assert r["ok"], r["errors"]
    assert b.validate_for_handheld(r) == []
    assert r["frames"] == r["depth_frames"] == 36
    assert r["checksums"]["verified"] >= 8
    assert b.manifest["checksums"]["frames.jsonl"] == b.manifest["metadata"]["frames.jsonl"]
    assert b.capture_mode == "handheld" and b.seed_frame()["id"] == b.seed["frame_id"]
    assert [p["name"] for p in b.phases] == ["settle", "upright", "scan"]
    for f in b.frames:
        clean = np.load(scene / "raw" / "depth" / f"f_{f['id']:06d}.npy")
        np.testing.assert_array_equal(np.nan_to_num(b.depth(f)), clean)
    assert len(b.depth_samples()) == 36
    assert b.motion()[1]["t"] - b.motion()[0]["t"] == pytest.approx(.01)


@pytest.mark.parametrize("name", ["depth/chunk_0000.bin", "video/seg_0000.mov", "frames.jsonl", "motion.jsonl", "calibration.json"])
def test_checksum_damage(rec, name):
    with (rec / name).open("ab") as f:
        f.write(b" ")
    r = Bundle.load(rec).verify(decode_depth=False)
    assert not r["ok"] and name in r["checksums"]["mismatched"]


@pytest.mark.parametrize("name", ["calibration.json", "capabilities.json", "video/seg_0000.mov", "depth/chunk_0000.bin"])
def test_partial_bundle_rejects_prefix_hash_for_whole_payload(rec, name):
    prefix = checkpoint(rec, name, (rec / name).read_bytes()[:1])
    def truncate_hash(m):
        m["status"] = "interrupted"
        m["checksums"][name] = prefix
        if name == "calibration.json":
            m["metadata"][name] = prefix
        for entry in m["depth_chunks"] + m["video_segments"]:
            if entry["file"] == name:
                entry.pop("sha256", None)
    manifest(rec, truncate_hash)
    report = Bundle.load(rec).verify(False)
    assert not report["ok"], report
    assert any(name in error for error in report["errors"])


@pytest.mark.parametrize("name", ["depth/chunk_0000.bin", "video/seg_0000.mov", "frames.jsonl", "motion.jsonl", "calibration.json", "capabilities.json"])
def test_missing_required_hash(rec, name):
    def remove(m):
        m["checksums"].pop(name, None)
        m.get("metadata", {}).pop(name, None)
        for entry in m["depth_chunks"] + m["video_segments"]:
            if entry["file"] == name:
                entry.pop("sha256", None)
    manifest(rec, remove)
    r = Bundle.load(rec).verify(False)
    assert not r["ok"] and name in r["checksums"]["unlisted"]


def test_interrupted_prefix(rec):
    rows = (rec / "frames.jsonl").read_bytes().splitlines(keepends=True)
    prefix = b"".join(rows[:30])
    def interrupt(m):
        m.update(status="interrupted", stop_reason="interrupted")
        m["depth_chunks"] = m["depth_chunks"][:1]
        m["video_segments"] = m["video_segments"][:1]
        m["metadata"]["frames.jsonl"] = checkpoint(rec, "frames.jsonl", prefix)
        m["checksums"] = {k: v for k, v in m["checksums"].items()
                          if k not in ("depth/chunk_0001.bin", "conf/chunk_0001.bin", "video/seg_0001.mov")}
        m["checksums"]["frames.jsonl"] = m["metadata"]["frames.jsonl"]
    manifest(rec, interrupt)
    with (rec / "frames.jsonl").open("ab") as f:
        f.write(b'{"id": 36,')
    b = Bundle.load(rec)
    assert len(b.frames) == 30 and b.bad_frame_lines == 0
    assert b.verify()["ok"], b.verify()["errors"]
    assert b.validate_for_handheld() == []
    assert any("partial recording" in w.lower() for w in b.handheld_warnings())
    manifest(rec, lambda m: m["seed"].update(frame_id=35))
    assert Bundle.load(rec).seed is None


def test_interrupted_unpublished_half_is_omitted(rec):
    def interrupt(m):
        m.update(status="interrupted", stop_reason="interrupted")
        m["depth_chunks"] = m["depth_chunks"][:1]
        for name in ("depth/chunk_0001.bin", "conf/chunk_0001.bin"):
            m["checksums"].pop(name)
    manifest(rec, interrupt)
    b = Bundle.load(rec)
    assert len(b.frames) == 36 and len(b.depth_samples()) == 30
    assert all("chunk" not in f and "t_depth" not in f and f["depth_missing"] for f in b.frames[30:])
    assert b.verify()["ok"], b.verify()["errors"]


def test_checkpoint_line_count_is_verified(rec):
    manifest(rec, lambda m: m["metadata"]["motion.jsonl"].update(lines=1))
    assert any("line count" in e for e in Bundle.load(rec).verify()["errors"])


def test_complete_prefix_hash_rejects_unhashed_suffix(rec):
    manifest(rec, lambda m: m["checksums"].update({"frames.jsonl": m["metadata"]["frames.jsonl"]}))
    with (rec / "frames.jsonl").open("ab") as f:
        f.write(b" ")
    r = Bundle.load(rec).verify(False)
    assert "frames.jsonl" in r["checksums"]["mismatched"]


@pytest.mark.parametrize("name", ["motion.jsonl", "calibration.json", "conf/chunk_0000.bin"])
def test_committed_missing_file_is_error_even_without_depth_decode(rec, name):
    (rec / name).unlink()
    r = Bundle.load(rec).verify(False)
    assert not r["ok"] and name in r["checksums"]["missing_files"]


def test_partial_motion_ignores_tail(rec):
    manifest(rec, lambda m: m.update(status="recording"))
    original = Bundle.load(rec).motion()
    with (rec / "motion.jsonl").open("ab") as f:
        f.write(b'{"t": 99999}\n{"t":')
    b = Bundle.load(rec)
    assert b.motion() == original and b.verify()["ok"]


def test_partial_ignores_uncommitted_hash_entries(rec):
    def interrupt(m):
        m.update(status="interrupted")
        m["depth_chunks"] = m["depth_chunks"][:1]
    manifest(rec, interrupt)
    (rec / "depth/chunk_0001.bin").unlink()
    assert Bundle.load(rec).verify()["ok"]


@pytest.mark.parametrize("field,value", [("orientation", {"mirrored": False, "camera_position": "left"}),
                                         ("rgb_format", {"width": -1}), ("depth_format", {"type": "z"}),
                                         ("phases", [{"name": "upright", "t0": 4, "t1": 3}]),
                                         ("clock_domain", "wall_clock"), ("stop_reason", "bad")])
def test_invalid_handheld_metadata_blocks(rec, field, value):
    manifest(rec, lambda m: m.update({field: value}))
    assert Bundle.load(rec).validate_for_handheld()


def test_seed_coordinate_contract(rec):
    b = Bundle.load(rec)
    assert b.seed["space"] == "native_norm" and b.seed["image_revision"] == "native-v1"


def test_explicit_null_half_is_invalid(rec):
    b = Bundle.load(rec)
    rows = b.frames
    rows[0]["chunk"] = None
    (rec / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert Bundle.load(rec).invalid_frame_lines == 1


@pytest.mark.parametrize("change,needle", [
    (lambda m: m.update(capture_mode="lab"), "not a handheld"),
    (lambda m: m.pop("seed"), "no tap"),
    (lambda m: m["seed"].update(frame_id=999), "tapped frame"),
    (lambda m: m.update(video_segments=[]), "no readable video"),
    (lambda m: m.update(depth_chunks=[]), "no depth frames"),
    (lambda m: m.update(status="failed"), "failed on the phone"),
])
def test_blocking_cases(rec, change, needle):
    manifest(rec, change)
    assert any(needle in e for e in Bundle.load(rec).validate_for_handheld())


def test_no_intrinsics_blocks(rec):
    b = Bundle.load(rec)
    for f in b.frames:
        f.pop("K")
        f.pop("K_ref")
    (rec / "calibration.json").write_text("{}")
    assert any("no camera intrinsics" in e for e in b.validate_for_handheld())


def test_garbage_video_is_not_decodable(rec):
    (rec / "video/seg_0000.mov").write_bytes(b"not a movie")
    (rec / "video/seg_0001.mov").write_bytes(b"not a movie either")
    b = Bundle.load(rec)
    report = b.verify(False)
    report["checksums"]["mismatched"] = []  # test decoding independently of hashes
    assert any("no readable video" in e for e in b.validate_for_handheld(report))


@pytest.mark.parametrize("field,value", [("frame_id", -1), ("frame_id", True), ("x", 1.1), ("y", "0.5"),
                                         ("t", "bad"), ("roi", [0, 0, 2, 1]), ("prompt", 12)])
def test_malformed_seed_blocks(rec, field, value):
    manifest(rec, lambda m: m["seed"].update({field: value}))
    b = Bundle.load(rec)
    assert b.seed is None
    assert any("seed" in e for e in b.validate_for_handheld())


def test_gap_threshold_is_exactly_twice_median():
    assert _gaps([0, 1, 2, 4.1, 5.1, 6.1], list(range(6)))["count"] == 1


def test_lab_without_hashes_is_unchanged(tmp_path):
    b = Bundle.load(make_bundle(tmp_path / "lab"))
    assert b.capture_mode == "lab" and b.verify()["ok"]


@pytest.mark.parametrize("position,columns", [("back", [[0, -1, 0], [-1, 0, 0], [0, 0, -1]]),
                                              ("front", [[0, -1, 0], [1, 0, 0], [0, 0, 1]])])
def test_device_basis(position, columns):
    R = np.asarray(R_CAM_FROM_DEVICE[position])
    np.testing.assert_array_equal((R @ np.eye(3)).T, columns)
    assert np.linalg.det(R) == pytest.approx(1)


def _undeclare_calibration(m):
    m.pop("calibration_file", None)
    m["metadata"].pop("calibration.json", None)
    m["checksums"].pop("calibration.json", None)


def test_interrupted_before_calibration_commit_ignores_uncommitted_file(rec):
    """The phone writes calibration.json once at the first depth frame and publishes its hash
    with the next checkpoint; an interruption in between leaves an uncommitted file."""
    manifest(rec, lambda m: (m.update(status="interrupted", stop_reason="interrupted"), _undeclare_calibration(m)))
    (rec / "calibration.json").write_text('{"intrinsics": "half-written"')
    b = Bundle.load(rec)
    r = b.verify()
    assert r["ok"], r["errors"]
    assert b.calibration is None


def test_declared_calibration_is_still_verified_when_interrupted(rec):
    manifest(rec, lambda m: m.update(status="interrupted", stop_reason="interrupted"))
    with (rec / "calibration.json").open("a", encoding="utf-8") as f:
        f.write(" ")
    r = Bundle.load(rec).verify()
    assert not r["ok"] and any("calibration.json" in e for e in r["errors"])


def test_complete_recording_requires_calibration_metadata(rec):
    manifest(rec, _undeclare_calibration)
    r = Bundle.load(rec).verify()
    assert not r["ok"] and any("calibration.json" in e for e in r["errors"])
