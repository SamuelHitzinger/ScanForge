"""All committed callback/stream inventory; uncommitted bytes are not observations."""

import hashlib, json
from types import SimpleNamespace
import pytest
from scanforge_server.handheld.source_catalog import (
    build_catalog,
    file_record,
    probe_video,
)
from scanforge_server.tools import ToolError


@pytest.fixture
def recording(tmp_path):
    source = tmp_path / "bundle"
    source.mkdir()
    (source / "video").mkdir()
    (source / "depth").mkdir()
    (source / "conf").mkdir()
    frame_prefix = b'{"id":0,"seg":0,"seg_frame":0,"t_rgb":1}\n'
    motion_prefix = b'{"t":1,"q":[0,0,0,1]}\n'
    for name, data in [
        ("frames.jsonl", frame_prefix + b"UNCOMMITTED"),
        ("motion.jsonl", motion_prefix + b"UNCOMMITTED"),
        ("video/seg_0000.mov", b"encoded-video"),
        ("depth/chunk_0000.bin", b"compressed-depth"),
        ("conf/chunk_0000.bin", b"confidence"),
        ("capabilities.json", b"{}"),
        ("calibration.json", b"{}"),
    ]:
        (source / name).write_bytes(data)
    manifest = {
        "status": "interrupted",
        "device": {"model": "test-model", "identifier": "not-a-capture-field"},
        "metadata": {
            "frames.jsonl": {"bytes": len(frame_prefix)},
            "motion.jsonl": {"bytes": len(motion_prefix)},
        },
        "video_segments": [{"index": 0, "file": "video/seg_0000.mov"}],
        "depth_chunks": [
            {
                "index": 0,
                "file": "depth/chunk_0000.bin",
                "conf_file": "conf/chunk_0000.bin",
            }
        ],
        "motion_format": {"quaternion": "xyzw", "direction": "reference_to_device"},
        "clock_domain": "host_uptime_s",
    }
    (source / "manifest.json").write_text(json.dumps(manifest))
    rows = [
        {"id": 0, "seg": 0, "seg_frame": 0, "t_rgb": 1.0, "color": {"primaries": "P3"}},
        {
            "id": 1,
            "chunk": 0,
            "chunk_frame": 0,
            "t_depth": 0.97,
            "depth_cal": {"own_sample": "calibration"},
        },
        {"id": 2, "thermal": "nominal"},
    ]
    # Metadata-only without callback_id: omitted by the partial processing reader.
    frame_prefix = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    (source / "frames.jsonl").write_bytes(frame_prefix + b"UNCOMMITTED")
    manifest["metadata"]["frames.jsonl"]["bytes"] = len(frame_prefix)
    (source / "manifest.json").write_text(json.dumps(manifest))
    bundle = SimpleNamespace(
        root=source,
        manifest=manifest,
        frames=rows[:2],
        _partial=True,
        calibration=None,
        mode="avf-lidar",
        invalid_frame_lines=0,
        bad_frame_lines=0,
        _metadata_limit=lambda name: manifest["metadata"].get(name, {}).get("bytes"),
    )
    return tmp_path, bundle


def test_catalog_preserves_rgb_depth_only_metadata_and_motion_prefix(recording):
    root, bundle = recording
    before = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in bundle.root.rglob("*")
        if p.is_file()
    }
    catalog = build_catalog(bundle, root, probe=False)
    assert catalog["source_row_count"] == 3
    assert catalog["frames"][1]["source_rgb"] is None
    assert catalog["frames"][1]["source_depth_callback"]["chunk_frame"] == 0
    assert catalog["frames"][2]["capture_metadata"]["thermal"] == "nominal"
    assert catalog["frames"][0]["capture_metadata"]["color"]["primaries"] == "P3"
    assert catalog["capture"]["device_model"] == "test-model"
    assert "identifier" not in catalog["capture"]
    paths = {s["path"] for s in catalog["source_streams"]}
    assert (
        "bundle/capabilities.json" not in paths
        and "bundle/calibration.json" not in paths
    )
    assert "bundle/conf/chunk_0000.bin" in paths
    motion = catalog["motion"]
    data = (root / motion["path"]).read_bytes()[: motion["bytes"]]
    assert b"UNCOMMITTED" not in data and motion["lines"] == 1
    assert motion["sha256"] == hashlib.sha256(data).hexdigest()
    assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before}


def test_complete_catalog_uses_whole_declared_stream(recording):
    root, bundle = recording
    bundle._partial = False
    bundle._metadata_limit = lambda name: None
    catalog = build_catalog(bundle, root, probe=False)
    assert catalog["committed_prefix_only"] is False
    assert catalog["motion"]["bytes"] == (bundle.root / "motion.jsonl").stat().st_size


def test_prefix_limits_and_recording_boundaries_are_enforced(recording):
    root, bundle = recording
    with pytest.raises(ToolError):
        file_record(root, bundle.root / "frames.jsonl", role="test", limit=10**9)
    (root / "outside.bin").write_bytes(b"not source")
    bundle.manifest["video_segments"][0]["file"] = "../outside.bin"
    with pytest.raises(ToolError, match="escaped"):
        build_catalog(bundle, root, probe=False)


def test_probe_failure_is_explicit_and_does_not_discard_source(monkeypatch, tmp_path):
    def absent(*a, **k):
        raise FileNotFoundError()

    monkeypatch.setattr(
        "scanforge_server.handheld.source_catalog.subprocess.run", absent
    )
    assert probe_video(tmp_path / "video.mov")["state"] == "unavailable"
