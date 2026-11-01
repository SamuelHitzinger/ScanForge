"""Sensor Lab recordings ("scanforge-rgbd" v1): reader checks, E0 analysis on synthetic depth,
and the lab upload route. Bundles are written exactly like RGBDRecordingWriter.swift does."""
from __future__ import annotations

import hashlib
import importlib
import io
import json
import math
import sys
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest

from scanforge_server.handheld import bundle as hb
from scanforge_server.handheld import e0

W, H, FX = 64, 48, 50.0  # depth map; intrinsics given at RGB 640x480 (fx 500) like the phone


def deflate(raw: bytes) -> bytes:
    c = zlib.compressobj(wbits=-15)
    return c.compress(raw) + c.flush()


def make_bundle(root: Path, frames: int = 60, distance: float = 0.40, tilt_deg: float = 0.0,
                noise: float = 0.001, status: str = "complete", per_chunk: int = 30, conf: bool = False) -> Path:
    root.mkdir(parents=True)
    (root / "depth").mkdir()
    (root / "conf").mkdir()
    (root / "video").mkdir()
    rng = np.random.default_rng(1)
    a = math.radians(tilt_deg)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    cx, cy = (W - 1) / 2, (H - 1) / 2
    xr = (xs - cx) / FX
    plane = distance * math.cos(a) / (math.sin(a) * xr + math.cos(a))   # plane through (0,0,D), normal tilted about y
    lines, chunks = [], []
    t0 = 1000.0
    for c0 in range(0, frames, per_chunk):
        n = min(per_chunk, frames - c0)
        depth = np.stack([plane + rng.normal(0, noise, plane.shape) for _ in range(n)]).astype("<f4")
        depth[:, 0, 0] = 0.0  # one invalid pixel per frame
        idx = len(chunks)
        (root / f"depth/chunk_{idx:04d}.bin").write_bytes(deflate(depth.tobytes()))
        entry = {"index": idx, "file": f"depth/chunk_{idx:04d}.bin", "frames": n, "first_frame_id": c0,
                 "width": W, "height": H, "bytes_raw": depth.nbytes, "conf_file": None}
        if conf:
            (root / f"conf/chunk_{idx:04d}.bin").write_bytes(deflate(np.full((n, H, W), 2, np.uint8).tobytes()))
            entry["conf_file"] = f"conf/chunk_{idx:04d}.bin"
        chunks.append(entry)
        for k in range(n):
            i = c0 + k
            t = t0 + i / 30
            lines.append({"id": i, "t_rgb": t, "seg": 0, "seg_frame": i, "t_depth": t + 0.001, "chunk": idx,
                          "chunk_frame": k, "K": [500.0, 0, 319.5, 0, 500.0, 239.5, 0, 0, 1], "K_ref": [640, 480],
                          "exposure_s": 0.01, "iso": 100, "thermal": 0})
    (root / "video/seg_0000.mov").write_bytes(b"not a real movie")
    (root / "frames.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    (root / "motion.jsonl").write_text("".join(json.dumps({"t": t0 + i / 100, "q": [0, 0, 0, 1], "gravity": [0, -1, 0]}) + "\n"
                                               for i in range(frames * 3)), encoding="utf-8")
    manifest = {"format": "scanforge-rgbd", "version": 1, "status": status, "mode": "avf-lidar",
                "tags": {"target": "flat target", "distance_cm": round(distance * 100), "angle_deg": tilt_deg},
                "depth_chunks": chunks,
                "video_segments": [{"index": 0, "file": "video/seg_0000.mov", "frames": frames, "width": 640,
                                    "height": 480, "complete": True}],
                "stats": {"frames": frames, "duration_s": (frames - 1) / 30}}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_verify_consistent_recording(tmp_path):
    b = hb.Bundle.load(make_bundle(tmp_path / "rec", conf=True))
    r = b.verify()
    assert r["ok"], r["errors"]
    assert r["frames"] == r["depth_frames"] == 60
    assert r["timing"]["rgb_fps"] == pytest.approx(30, rel=0.01)
    assert r["timing"]["rgb_depth_offset_median_ms"] == pytest.approx(1.0, abs=0.01)
    assert r["motion_hz"] == pytest.approx(100, rel=0.01)
    d = b.depth(b.frames[5])
    assert d.shape == (H, W) and np.isnan(d[0, 0]) and np.nanmedian(d) == pytest.approx(0.40, abs=0.002)
    assert b.confidence(b.frames[5]).max() == 2
    fx, fy, cx, cy = b.depth_intrinsics(b.frames[0], (H, W))
    assert fx == pytest.approx(FX) and cx == pytest.approx((W - 1) / 2)


def test_bundle_root_found_inside_job_folder(tmp_path):
    make_bundle(tmp_path / "job" / "bundle" / "20261028-120000-avf-lidar")
    assert hb.Bundle.load(tmp_path / "job").root.name == "20261028-120000-avf-lidar"


def test_missing_chunk_is_warning_when_interrupted_error_when_complete(tmp_path):
    for status, ok in (("interrupted", True), ("complete", False)):
        root = make_bundle(tmp_path / status, status=status)
        manifest = json.loads((root / "manifest.json").read_text())
        manifest["depth_chunks"] = manifest["depth_chunks"][:1]  # crash before the 2nd checkpoint
        (root / "manifest.json").write_text(json.dumps(manifest))
        r = hb.Bundle.load(root).verify()
        assert r["ok"] is ok
        assert r["depth_frames"] == 30


def test_corrupt_chunk_and_torn_line_reported(tmp_path):
    root = make_bundle(tmp_path / "rec")
    (root / "depth/chunk_0001.bin").write_bytes(deflate(b"\0" * 100))
    with open(root / "frames.jsonl", "a", encoding="utf-8") as f:
        f.write('{"id": 60, "t_rgb": 10')  # torn last line
    r = hb.Bundle.load(root).verify()
    assert not r["ok"]
    assert any("decoded size" in e for e in r["errors"])
    assert any("torn" in w for w in r["warnings"])


def test_e0_flat_target_statistics(tmp_path):
    r = e0.analyse(hb.Bundle.load(make_bundle(tmp_path / "rec", noise=0.002)), with_sharpness=False)
    assert r["valid_fraction"] > 0.99
    assert r["centre_depth_m"] == pytest.approx(0.40, abs=0.001)
    assert r["temporal_noise_mm"] == pytest.approx(2.0, rel=0.15)
    p = r["plane"]
    assert abs(p["bias_vs_tag_mm"]) < 1.0
    assert p["tilt_deg"] < 1.0
    assert p["rms_mm"] < 1.0               # median over 60 frames averages the noise down
    assert p["single_frame_rms_mm"] == pytest.approx(2.0, rel=0.2)


def test_e0_tilted_target(tmp_path):
    r = e0.analyse(hb.Bundle.load(make_bundle(tmp_path / "rec", tilt_deg=30, noise=0.0005)), with_sharpness=False)
    assert r["plane"]["tilt_deg"] == pytest.approx(30, abs=0.5)
    assert r["plane"]["axis_distance_m"] == pytest.approx(0.40, abs=0.001)


def test_e0_table_and_cli(tmp_path, capsys):
    root = make_bundle(tmp_path / "rec")
    out = tmp_path / "e0.json"
    assert e0.main([str(root), "--no-sharpness", "--json", str(out)]) == 0
    assert "flat target" in capsys.readouterr().out
    assert json.loads(out.read_text())[0]["plane"]["tilt_deg"] < 1


def zip_bundle(root: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for p in root.rglob("*"):
            if p.is_file():
                z.write(p, f"{root.name}/{p.relative_to(root).as_posix()}")
    return buf.getvalue()


def test_extract_rejects_path_traversal(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil.txt", "x")
    archive = tmp_path / "evil.zip"
    archive.write_bytes(buf.getvalue())
    with pytest.raises(hb.BundleError):
        hb.extract_zip(archive, tmp_path / "out")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SCANFORGE_HOME", str(tmp_path / "home"))
    for mod in [m for m in sys.modules if m.startswith("scanforge_server")]:
        del sys.modules[mod]
    from fastapi.testclient import TestClient
    app_mod = importlib.import_module("scanforge_server.app")
    c = TestClient(app_mod.app, base_url="https://testserver")
    c.post("/api/pair", json={"token": app_mod.settings.token()})
    c.app_mod = app_mod
    return c


def test_lab_upload_is_stored_and_verified(client, tmp_path):
    data = zip_bundle(make_bundle(tmp_path / "20261028-120000-avf-lidar"))
    job = client.post("/api/jobs", json={"name": "Lab", "input_type": "lab"}).json()
    fp = hashlib.sha256(data).hexdigest()
    fid = client.post(f"/api/jobs/{job['id']}/files", json={"name": "rec.zip", "size": len(data), "fingerprint": fp}).json()["file_id"]
    r = client.put(f"/api/jobs/{job['id']}/files/{fid}?offset=0", content=data,
                   headers={"X-Chunk-SHA256": hashlib.sha256(data).hexdigest()})
    assert r.status_code == 200
    assert client.post(f"/api/jobs/{job['id']}/files/{fid}/complete").status_code == 200
    assert client.post(f"/api/jobs/{job['id']}/start").status_code == 200
    got = client.get(f"/api/jobs/{job['id']}").json()
    assert got["status"] == "stored", got
    assert got["lab"]["ok"] and got["lab"]["depth_frames"] == 60
    assert got["stages"] == []
    job_dir = client.app_mod.store.dir(job["id"])
    assert not list((job_dir / "upload").rglob("*.zip"))          # zip removed after unpacking
    assert hb.Bundle.load(job_dir).verify()["ok"]
    assert client.app_mod.worker.current is None                   # never sent to the GPU worker


def test_lab_upload_garbage_fails_cleanly(client):
    data = b"PK\x03\x04 not really a zip"
    job = client.post("/api/jobs", json={"name": "Lab", "input_type": "lab"}).json()
    fp = hashlib.sha256(data).hexdigest()
    fid = client.post(f"/api/jobs/{job['id']}/files", json={"name": "rec.zip", "size": len(data), "fingerprint": fp}).json()["file_id"]
    client.put(f"/api/jobs/{job['id']}/files/{fid}?offset=0", content=data, headers={"X-Chunk-SHA256": hashlib.sha256(data).hexdigest()})
    client.post(f"/api/jobs/{job['id']}/files/{fid}/complete")
    client.post(f"/api/jobs/{job['id']}/start")
    got = client.get(f"/api/jobs/{job['id']}").json()
    assert got["status"] == "failed" and "Couldn't read the recording" in got["error"]


# ----------------------------------------------------------------------------- hardening (review r1)

def test_out_of_range_and_duplicate_offsets_fail_verification(tmp_path):
    root = make_bundle(tmp_path / "rec")
    lines = [json.loads(x) for x in (root / "frames.jsonl").read_text().splitlines()]
    lines[3]["chunk_frame"] = 999
    lines[4]["seg_frame"] = lines[5]["seg_frame"]
    (root / "frames.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    b = hb.Bundle.load(root)
    r = b.verify()
    assert not r["ok"]
    assert any("chunk_frame" in e for e in r["errors"]) and any("seg_frame" in e for e in r["errors"])
    assert b.depth(lines[3]) is None          # no IndexError for E0


def test_manifest_paths_cannot_escape_the_recording(tmp_path):
    root = make_bundle(tmp_path / "rec")
    m = json.loads((root / "manifest.json").read_text())
    m["depth_chunks"][0]["file"] = "../../secret.bin"
    m["video_segments"][0]["file"] = "../outside.mov"
    (root / "manifest.json").write_text(json.dumps(m))
    r = hb.Bundle.load(root).verify()
    assert not r["ok"]
    assert sum("invalid file name" in e for e in r["errors"]) == 2


def test_decompression_is_bounded(tmp_path):
    root = make_bundle(tmp_path / "rec")
    # A tiny chunk that inflates far beyond what the manifest declares (zip-bomb style).
    (root / "depth/chunk_0000.bin").write_bytes(deflate(b"\0" * (64 * 1024 * 1024)))
    r = hb.Bundle.load(root).verify()
    assert not r["ok"] and any("decoded size" in e for e in r["errors"])
    m = json.loads((root / "manifest.json").read_text())
    m["depth_chunks"][1]["width"] = 100_000
    (root / "manifest.json").write_text(json.dumps(m))
    hb._load_chunk.cache_clear()
    assert any("implausible" in e for e in hb.Bundle.load(root).verify()["errors"])


def test_tags_are_typed(tmp_path):
    root = make_bundle(tmp_path / "rec")
    m = json.loads((root / "manifest.json").read_text())
    m["tags"] = {"target": "<img src=x>", "distance_cm": "<img src=x onerror=alert(1)>", "angle_deg": True}
    (root / "manifest.json").write_text(json.dumps(m))
    tags = hb.Bundle.load(root).tags
    assert tags["distance_cm"] is None and tags["angle_deg"] is None and tags["target"] == "<img src=x>"


def test_failed_recording_is_an_error(tmp_path):
    root = make_bundle(tmp_path / "rec", status="failed")
    m = json.loads((root / "manifest.json").read_text())
    m["disk_error"] = "Saving failed: disk full"
    (root / "manifest.json").write_text(json.dumps(m))
    r = hb.Bundle.load(root).verify()
    assert not r["ok"] and any("disk full" in e for e in r["errors"])


def test_e0_cli_continues_after_a_corrupt_recording(tmp_path, capsys):
    good = make_bundle(tmp_path / "good")
    bad = make_bundle(tmp_path / "bad")
    (bad / "depth/chunk_0000.bin").write_bytes(b"garbage")
    hb._load_chunk.cache_clear()
    assert e0.main([str(bad), str(good), "--no-sharpness"]) == 1   # failure reported…
    out = capsys.readouterr()
    assert "good" in out.out                                       # …but the good one is analysed
    assert "bad" in out.err


def test_lab_jobs_never_reach_review_scale_or_worker(client, tmp_path):
    job = client.post("/api/jobs", json={"name": "Lab", "input_type": "lab"}).json()
    assert client.post(f"/api/jobs/{job['id']}/review", json={"action": "confirm"}).status_code == 409
    assert client.post(f"/api/jobs/{job['id']}/scale", json={"length_mm": 10}).status_code == 409
    client.app_mod.worker.enqueue(job["id"])                       # direct call is a no-op too
    assert client.app_mod.store.get(job["id"])["status"] == "uploading"
    assert job["id"] not in client.app_mod.worker._queued


# ----------------------------------------------------------------------------- hardening (review r2)

def test_malformed_frame_fields_are_rejected_not_crashing(tmp_path, capsys):
    bad = make_bundle(tmp_path / "bad")
    lines = [json.loads(x) for x in (bad / "frames.jsonl").read_text().splitlines()]
    lines[2]["chunk_frame"] = None
    lines[7]["t_rgb"] = "soon"
    (bad / "frames.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    r = hb.Bundle.load(bad).verify()
    assert not r["ok"] and any("invalid field types" in e for e in r["errors"])
    good = make_bundle(tmp_path / "good")
    assert e0.main([str(bad), str(good), "--no-sharpness"]) == 1
    assert "good" in capsys.readouterr().out


def test_e0_exit_status_reflects_verification_errors(tmp_path):
    root = make_bundle(tmp_path / "rec", status="failed")
    assert e0.main([str(root), "--no-sharpness"]) == 1
    assert e0.main([str(make_bundle(tmp_path / "ok")), "--no-sharpness"]) == 0


def test_malformed_manifest_is_a_bundle_error(tmp_path):
    root = make_bundle(tmp_path / "rec")
    m = json.loads((root / "manifest.json").read_text())
    m["depth_chunks"][0]["frames"] = "30"
    (root / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(hb.BundleError):
        hb.Bundle.load(root)


def test_lab_upload_with_malformed_manifest_fails_cleanly(client, tmp_path):
    root = make_bundle(tmp_path / "20261028-120000-avf-lidar")
    m = json.loads((root / "manifest.json").read_text())
    m["depth_chunks"][0]["width"] = None
    (root / "manifest.json").write_text(json.dumps(m))
    data = zip_bundle(root)
    job = client.post("/api/jobs", json={"name": "Lab", "input_type": "lab"}).json()
    fp = hashlib.sha256(data).hexdigest()
    fid = client.post(f"/api/jobs/{job['id']}/files", json={"name": "rec.zip", "size": len(data), "fingerprint": fp}).json()["file_id"]
    client.put(f"/api/jobs/{job['id']}/files/{fid}?offset=0", content=data, headers={"X-Chunk-SHA256": hashlib.sha256(data).hexdigest()})
    client.post(f"/api/jobs/{job['id']}/files/{fid}/complete")
    assert client.post(f"/api/jobs/{job['id']}/start").status_code == 200
    got = client.get(f"/api/jobs/{job['id']}").json()
    assert got["status"] == "failed" and "Malformed manifest" in got["error"]


# ----------------------------------------------------------------------------- hardening (review r3)

def test_failed_video_segment_is_an_error(tmp_path):
    root = make_bundle(tmp_path / "rec")
    m = json.loads((root / "manifest.json").read_text())
    m["video_segments"][0].update(complete=False, error="The operation couldn't be completed")
    (root / "manifest.json").write_text(json.dumps(m))
    r = hb.Bundle.load(root).verify()
    assert not r["ok"] and any("couldn't finish" in e for e in r["errors"])
    assert e0.main([str(root), "--no-sharpness"]) == 1


def test_non_text_mode_is_rejected_and_batch_continues(tmp_path, capsys):
    bad = make_bundle(tmp_path / "bad")
    m = json.loads((bad / "manifest.json").read_text())
    m["mode"] = 123
    (bad / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(hb.BundleError):
        hb.Bundle.load(bad)
    good = make_bundle(tmp_path / "good")
    assert e0.main([str(bad), str(good), "--no-sharpness"]) == 1
    assert "good" in capsys.readouterr().out


def test_invalid_intrinsics_are_reported_not_divided_by(tmp_path, capsys):
    bad = make_bundle(tmp_path / "bad")
    lines = [json.loads(x) for x in (bad / "frames.jsonl").read_text().splitlines()]
    for x in lines:
        x["K_ref"] = [0, 480]
    (bad / "frames.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    b = hb.Bundle.load(bad)
    assert b.depth_intrinsics(b.frames[0], (H, W)) is None
    r = b.verify()
    assert not r["ok"] and any("invalid intrinsics" in e for e in r["errors"])
    good = make_bundle(tmp_path / "good")
    assert e0.main([str(bad), str(good), "--no-sharpness"]) == 1   # bad one has errors, no crash
    out = capsys.readouterr().out
    assert "good" in out and "bad" in out


def test_depth_one_row_late_is_paired_by_time_not_reported_as_offset(tmp_path):
    """AVFoundation's synchronizer delivers each LiDAR map one frame after its colour frame; ingest
    pairs by nearest time, so the check must not warn about a 33 ms offset."""
    root = make_bundle(tmp_path / "rec")
    rows = [json.loads(l) for l in (root / "frames.jsonl").read_text().splitlines() if l.strip()]
    times = [r["t_rgb"] for r in rows]
    for i, r in enumerate(rows):  # depth stored one row late: each row carries the previous frame's depth time
        if "t_depth" in r:
            r["t_depth"] = times[i - 1] if i else times[0] - 1 / 30
    (root / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    r = hb.Bundle.load(root).verify()
    assert r["timing"]["rgb_depth_offset_max_ms"] < 1
    assert r["timing"]["same_row_offset_median_ms"] == pytest.approx(-1000 / 30, abs=0.5)
    assert not any("timestamps differ" in w for w in r["warnings"])
