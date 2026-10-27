"""Regression tests for review findings (Sol round 1)."""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
import threading
import zipfile

import numpy as np
import pytest


@pytest.fixture()
def app_mod(tmp_path, monkeypatch):
    monkeypatch.setenv("SCANFORGE_HOME", str(tmp_path))
    for mod in [m for m in sys.modules if m.startswith("scanforge_server")]:
        del sys.modules[mod]
    return importlib.import_module("scanforge_server.app")


def _client(app_mod):
    from fastapi.testclient import TestClient
    c = TestClient(app_mod.app, base_url="https://testserver")
    c.post("/api/pair", json={"token": app_mod.settings.token()})
    return c


def test_concurrent_registration_keeps_all_files(app_mod):
    c = _client(app_mod)
    job = c.post("/api/jobs", json={"name": "t", "input_type": "photos"}).json()
    errors = []

    def reg(i):
        try:
            r = c.post(f"/api/jobs/{job['id']}/files",
                       json={"name": f"{i}.jpg", "size": 10 + i, "fingerprint": hashlib.sha256(bytes([i])).hexdigest()})
            assert r.status_code == 200
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=reg, args=(i,)) for i in range(16)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert len(app_mod.store.get(job["id"])["files"]) == 16


def test_oversized_chunk_rejected(app_mod):
    c = _client(app_mod)
    job = c.post("/api/jobs", json={"name": "t", "input_type": "photos"}).json()
    big = app_mod.settings.chunk_bytes * 2 + 1
    reg = c.post(f"/api/jobs/{job['id']}/files", json={"name": "a", "size": big, "fingerprint": "a" * 64}).json()
    data = b"x" * big
    r = c.put(f"/api/jobs/{job['id']}/files/{reg['file_id']}?offset=0", content=data,
              headers={"X-Chunk-SHA256": hashlib.sha256(data).hexdigest()})
    assert r.status_code == 413


def test_complete_recovers_after_rename_crash(app_mod):
    c = _client(app_mod)
    job = c.post("/api/jobs", json={"name": "t", "input_type": "photos"}).json()
    data = b"hello world" * 100
    reg = c.post(f"/api/jobs/{job['id']}/files", json={"name": "a.jpg", "size": len(data), "fingerprint": "b" * 64}).json()
    c.put(f"/api/jobs/{job['id']}/files/{reg['file_id']}?offset=0", content=data,
          headers={"X-Chunk-SHA256": hashlib.sha256(data).hexdigest()})
    f = app_mod.store.get(job["id"])["files"][reg["file_id"]]
    part = app_mod._part_path(job["id"], reg["file_id"], f)
    part.rename(part.with_suffix(""))  # simulate: renamed, then the server died before saving
    assert c.post(f"/api/jobs/{job['id']}/files/{reg['file_id']}/complete").status_code == 200
    assert app_mod.store.get(job["id"])["files"][reg["file_id"]]["complete"] is True


def test_cancel_is_not_overwritten_by_done(app_mod, monkeypatch):
    jobs = sys.modules["scanforge_server.jobs"]
    store = app_mod.store
    job = store.create("t", "photos")
    gate = threading.Event()

    def slow_stage(ctx):
        gate.wait(5)

    monkeypatch.setitem(jobs.STAGE_FUNCS, "ingest", slow_stage)
    for name in jobs.STAGE_NAMES[1:]:
        monkeypatch.setitem(jobs.STAGE_FUNCS, name, lambda ctx: None) if name != "review" else None
    w = app_mod.worker
    w.enqueue(job["id"])
    for _ in range(100):
        if store.get(job["id"])["status"] == "running":
            break
        threading.Event().wait(0.02)
    w.cancel(job["id"])
    gate.set()
    for _ in range(100):
        if w.current is None:
            break
        threading.Event().wait(0.02)
    assert store.get(job["id"])["status"] == "cancelled"


def test_native_manifest_cannot_escape_capture(app_mod, tmp_path):
    from scanforge_server.pipeline import ingest
    from scanforge_server.pipeline.tools import ToolError
    outside = tmp_path / "secret.jpg"
    outside.write_bytes(b"x")
    archive = tmp_path / "cap.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("Cap_PC/manifest.json", json.dumps({"images": [
            {"file": str(outside), "pass": 0}, {"file": "../../secret.jpg", "pass": 0}]}))
        z.writestr("Cap_PC/evil.exe", b"MZ")
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    with pytest.raises(ToolError, match="usable photos"):
        ingest.ingest_native(job_dir, archive, lambda f, t: None)
    assert not (job_dir / "native" / "Cap_PC" / "evil.exe").exists()


def test_plane_fit_handles_many_points():
    from scanforge_server.pipeline import scale
    rng = np.random.default_rng(0)
    n = 200_000  # a full SVD would need an n x n matrix (~300 GB)
    pts = np.c_[rng.uniform(-1, 1, (n, 2)), rng.normal(0, 1e-4, n)]

    class P:  # minimal stand-ins for the COLMAP model
        def __init__(self, xyz):
            self.xyz = xyz

    class Im:
        center = np.array([0.0, 0.0, 1.0])

    class M:
        points = {i: P(p) for i, p in enumerate(pts)}
        images = {0: Im()}

    up = scale.estimate_up(M())
    assert abs(up[2]) > 0.999 and up[2] > 0


def test_dimensions_keep_thin_flange():
    import trimesh
    from scanforge_server.pipeline.export import dimensions_mm
    flange = trimesh.creation.box((0.2, 0.001, 0.2))          # 200 x 1 x 200 mm plate on the table
    flange.apply_translation((0, 0.0005, 0))
    shaft = trimesh.creation.cylinder(0.01, 0.1)               # 20 mm wide, 100 mm tall shaft
    shaft.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
    shaft.apply_translation((0, 0.05, 0))
    d = dimensions_mm(trimesh.util.concatenate([flange, shaft]))
    assert abs(d["length_mm"] - 200) < 1 and abs(d["width_mm"] - 200) < 1 and abs(d["height_mm"] - 100) < 1
    assert d["above_base"]["length_mm"] < 25


def test_reopen_review_after_failure(app_mod):
    c = _client(app_mod)
    job = c.post("/api/jobs", json={"name": "t", "input_type": "photos"}).json()
    d = app_mod.store.dir(job["id"])
    (d / "seg").mkdir()
    (d / "seg" / "keyframes.json").write_text(json.dumps({"keyframes": [{"name": "a"}], "status": "ok"}))
    (d / "stages").mkdir()
    for s in ("ingest", "sfm", "scale", "keyframes", "review"):
        (d / "stages" / f"{s}.done").touch()
    app_mod.store.update(job["id"], {"status": "failed", "stage": "allmasks", "error": "too few seeds"})
    assert c.post(f"/api/jobs/{job['id']}/review", json={"action": "reopen"}).status_code == 200
    j = app_mod.store.get(job["id"])
    assert j["status"] == "review" and j["error"] is None
    assert not (d / "stages" / "review.done").exists() and (d / "stages" / "keyframes.done").exists()


def test_dimensions_keep_extremities_drop_specks():
    import trimesh
    from scanforge_server.pipeline.export import dimensions_mm
    body = trimesh.creation.box((0.08, 0.1, 0.08))
    body.apply_translation((0, 0.05, 0))
    handle = trimesh.creation.box((0.05, 0.02, 0.01))       # connected protrusion to x = +0.09
    handle.apply_translation((0.065, 0.05, 0))
    speck = trimesh.creation.icosphere(radius=0.001)          # disconnected noise 0.3 m away
    speck.apply_translation((0.3, 0.05, 0.3))
    connected = trimesh.Trimesh(*trimesh.util.append_faces(  # merge into one connected piece
        [body.vertices, handle.vertices], [body.faces, handle.faces]))
    connected.merge_vertices()
    d = dimensions_mm(trimesh.util.concatenate([connected, speck]))
    assert abs(d["length_mm"] - 130) < 1          # -40 .. +90 mm: the protrusion tip counts
    assert abs(d["height_mm"] - 100) < 0.5        # the speck is ignored


def test_footprint_mug_and_box():
    from scanforge_server.pipeline.export import _footprint
    ang = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    circle = np.c_[0.04 * np.cos(ang), 0.04 * np.sin(ang)]
    handle = np.array([[x, y] for x in np.linspace(0.04, 0.0855, 20) for y in (-0.0075, 0.0075)])
    length, width = _footprint(np.vstack([circle, handle]))
    assert abs(length - 0.1255) < 0.0005 and abs(width - 0.080) < 0.0005
    rng = np.random.default_rng(3)
    box = rng.uniform([-0.1, -0.05], [0.1, 0.05], (2000, 2)) @ np.array([[np.cos(0.4), np.sin(0.4)], [-np.sin(0.4), np.cos(0.4)]])
    length, width = _footprint(box)
    assert abs(length - 0.2) < 0.003 and abs(width - 0.1) < 0.003


def test_dimensions_unchanged_by_split_vertices():
    """Textured meshes duplicate vertices along UV seams; dimensions must not change."""
    import trimesh
    from scanforge_server.pipeline.export import dimensions_mm
    box = trimesh.creation.box((0.2, 0.1, 0.08))
    box.apply_translation((0, 0.05, 0))
    shared = dimensions_mm(box)
    split = box.copy()
    split.unmerge_vertices()                    # every face gets its own vertices
    split = trimesh.Trimesh(split.vertices, split.faces, process=False)
    d = dimensions_mm(split)
    for k in ("length_mm", "width_mm", "height_mm"):
        assert abs(d[k] - shared[k]) < 1e-6, k
    assert abs(d["length_mm"] - 200) < 0.5 and abs(d["width_mm"] - 80) < 0.5 and abs(d["height_mm"] - 100) < 0.5
