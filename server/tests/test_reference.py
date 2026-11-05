"""Reference dataset contracts. All storage is temporary; no GPU/tools/real jobs are used."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import io
import json
from pathlib import Path
import queue
import sys
import threading
from types import SimpleNamespace
from uuid import uuid4
import zipfile

from PIL import Image
import pytest


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("SCANFORGE_HOME", str(tmp_path))
    monkeypatch.delenv("SCANFORGE_INSPECTOR_ONLY", raising=False)
    for name in list(sys.modules):
        if name.startswith("scanforge_server"):
            del sys.modules[name]
    mod = importlib.import_module("scanforge_server.app")
    # No real processing in API tests, but persist the same queued transition.
    calls = []
    def enqueue(job_id):
        calls.append(job_id)
        mod.store.update(job_id, {"status": "queued", "error": None})
    mod.worker = SimpleNamespace(enqueue=enqueue, current=None, cancel=lambda _: None)
    from fastapi.testclient import TestClient
    client = TestClient(mod.app, base_url="https://testserver")
    client.headers["Authorization"] = f"Bearer {mod.settings.token()}"
    return client, mod, calls


def reserve(client, **changes):
    body = {"capture_id": str(uuid4()), "object_id": str(uuid4()), "label": "mug", **changes}
    response = client.post("/api/reference/captures", json=body)
    assert response.status_code == 200, response.text
    return response.json(), body


def upload(client, job, data=b"immutable complete source", complete=True):
    sample = data[:1 << 20] + data[max(0, len(data) - (1 << 20)):] + f"|{len(data)}".encode()
    body = {"name": "source.zip", "size": len(data), "fingerprint": hashlib.sha256(sample).hexdigest()}
    reg = client.post(f"/api/jobs/{job['id']}/files", json=body)
    assert reg.status_code == 200, reg.text
    fid = reg.json()["file_id"]
    r = client.put(f"/api/jobs/{job['id']}/files/{fid}?offset=0", content=data,
                   headers={"X-Chunk-SHA256": hashlib.sha256(data).hexdigest()})
    assert r.status_code == 200
    if complete:
        assert client.post(f"/api/jobs/{job['id']}/files/{fid}/complete").status_code == 200
    return body, fid


def test_100_concurrent_reservations_restart_and_lost_response(api):
    c, mod, _ = api
    with ThreadPoolExecutor(max_workers=8) as pool:
        captures = list(pool.map(lambda _: reserve(c)[0], range(100)))
    assert sorted(j["reference"]["number"] for j in captures) == list(range(1, 101))
    job = captures[0]
    body = {k: job["reference"][k] for k in ("capture_id", "object_id", "label")}
    from scanforge_server.jobs import JobStore
    mod.store = JobStore(mod.store.root)  # a new instance, no in-memory idempotency cache
    assert c.post("/api/reference/captures", json=body).json() == job
    assert len(mod.store.list()) == 100
    assert job["quality"] == "max" and job["input_type"] == "native" and job["auto_confirm"]
    assert job["reference"]["capture_mode"] == "static_object_walkaround"
    assert reserve(c)[0]["reference"]["number"] == 101


def test_identity_conflicts_and_retention(api):
    c, mod, _ = api
    job, body = reserve(c)
    for changes in ({"label": "different"}, {"object_id": str(uuid4())}):
        assert c.post("/api/reference/captures", json={**body, **changes}).status_code == 409
    assert c.post("/api/reference/captures", json={**body, "capture_id": str(uuid4())}).status_code == 409
    assert c.post("/api/reference/captures", json={**body, "capture_id": "../bad"}).status_code == 400
    assert c.delete(f"/api/jobs/{job['id']}").status_code == 409
    with pytest.raises(ValueError, match="retained"):
        mod.store.delete(job["id"])
    assert mod.store.get(job["id"]) == job


def test_upload_retry_integrity_and_idempotent_start(api):
    c, mod, calls = api
    job, _ = reserve(c)
    assert c.post(f"/api/jobs/{job['id']}/start").status_code == 409
    body, fid = upload(c, job, complete=False)
    # Crash after disk write but before updating job.json: disk is authoritative on re-registration.
    mod.store.mutate(job["id"], lambda j: j["files"][fid].update(received=0))
    reg = c.post(f"/api/jobs/{job['id']}/files", json=body).json()
    assert reg["received"] == body["size"]
    assert c.post(f"/api/jobs/{job['id']}/files", json={**body, "size": body["size"] + 1}).status_code == 409
    assert c.post(f"/api/jobs/{job['id']}/files", json={**body, "fingerprint": "f" * 64}).status_code == 409
    f = mod.store.get(job["id"])["files"][fid]
    part = mod._part_path(job["id"], fid, f)
    part.rename(part.with_suffix(""))  # crash between final rename and metadata save
    for _ in range(2):
        assert c.post(f"/api/jobs/{job['id']}/files/{fid}/complete").status_code == 200
    digest = hashlib.sha256(b"immutable complete source").hexdigest()
    assert mod.store.get(job["id"])["files"][fid]["sha256"] == digest
    for state in ("uploading", "queued", "running", "review", "done", "failed", "cancelled"):
        mod.store.update(job["id"], {"status": state})
        for _ in range(2):
            assert c.post(f"/api/jobs/{job['id']}/start").status_code == 200
    assert calls == [job["id"]]  # even failed/done jobs need explicit retry, never an accidental /start
    assert c.post(f"/api/jobs/{job['id']}/retry").status_code == 200
    assert len(calls) == 2
    assert c.post(f"/api/jobs/{job['id']}/retry").status_code == 409
    catalog = c.get("/api/reference").json()["captures"][0]
    assert catalog["source_sha256"] == digest
    assert len(catalog["assets"]) == 1
    response = c.get(f"/api/reference/captures/{job['reference']['capture_id']}/assets/{catalog['assets'][0]}")
    assert response.content == b"immutable complete source"
    assert c.get(f"/api/reference/captures/{job['reference']['capture_id']}/assets/job.json").status_code == 404


def test_storage_pressure_and_fingerprint_rejection(api, monkeypatch):
    c, mod, _ = api
    job, _ = reserve(c)
    monkeypatch.setattr(mod.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    assert c.post(f"/api/jobs/{job['id']}/files", json={"name":"x.zip", "size":100, "fingerprint":"b"*64}).status_code == 507
    monkeypatch.undo()
    _, fid = upload(c, job, complete=False)
    f = mod.store.get(job["id"])["files"][fid]
    mod._part_path(job["id"], fid, f).write_bytes(b"X" * f["size"])
    assert c.post(f"/api/jobs/{job['id']}/files/{fid}/complete").status_code == 409
    assert not mod.store.get(job["id"])["files"][fid]["complete"]


def test_cancelled_capture_cannot_be_queued_without_source(api):
    c, mod, calls = api
    job, _ = reserve(c)
    path = f"/api/reference/captures/{job['reference']['capture_id']}/abandon"
    assert c.post(path).status_code == 200
    assert c.post(path).status_code == 200
    assert mod.store.get(job["id"])["status"] == "cancelled"
    assert c.post(f"/api/jobs/{job['id']}/retry").status_code == 409
    assert not calls


def test_catalog_never_confirms_a_missing_or_truncated_source_for_phone_cleanup(api):
    c, mod, _ = api
    job, _ = reserve(c)
    _, fid = upload(c, job)
    record = mod.store.get(job["id"])["files"][fid]
    final = mod._part_path(job["id"], fid, record).with_suffix("")
    assert c.get("/api/reference").json()["captures"][0]["source_sha256"]
    final.write_bytes(b"truncated")
    assert c.get("/api/reference").json()["captures"][0]["source_sha256"] is None
    final.unlink()
    assert c.get("/api/reference").json()["captures"][0]["source_sha256"] is None


def test_concurrent_starts_and_retries_queue_once(api):
    c, mod, calls = api
    job, _ = reserve(c)
    upload(c, job)
    with ThreadPoolExecutor(max_workers=8) as pool:
        statuses = list(pool.map(lambda _: c.post(f"/api/jobs/{job['id']}/start").status_code, range(16)))
    assert statuses == [200] * 16 and calls == [job["id"]]
    mod.store.update(job["id"], {"status":"failed", "stage":"ingest"})
    with ThreadPoolExecutor(max_workers=8) as pool:
        statuses = list(pool.map(lambda _: c.post(f"/api/jobs/{job['id']}/retry").status_code, range(16)))
    assert statuses.count(200) == 1 and statuses.count(409) == 15
    assert calls == [job["id"], job["id"]]


def test_slow_completion_keeps_catalog_chunks_and_health_responsive(api, monkeypatch):
    c, mod, _ = api
    first, _ = reserve(c)
    _, fid = upload(c, first, complete=False)
    second, _ = reserve(c)
    data = b"next object's source"
    fp = hashlib.sha256(data + data + f"|{len(data)}".encode()).hexdigest()
    reg = c.post(f"/api/jobs/{second['id']}/files", json={"name":"next.zip", "size":len(data), "fingerprint":fp}).json()
    entered, release = threading.Event(), threading.Event()
    digest = mod._upload_digest
    def slow_digest(*args):
        entered.set()
        assert release.wait(5), "test did not release checksum gate"
        return digest(*args)
    monkeypatch.setattr(mod, "_upload_digest", slow_digest)
    with ThreadPoolExecutor(max_workers=4) as pool:
        completing = pool.submit(c.post, f"/api/jobs/{first['id']}/files/{fid}/complete")
        assert entered.wait(2)
        try:
            chunk = pool.submit(c.put, f"/api/jobs/{second['id']}/files/{reg['file_id']}?offset=0", content=data,
                                headers={"X-Chunk-SHA256":hashlib.sha256(data).hexdigest()})
            assert chunk.result(timeout=2).status_code == 200
            assert pool.submit(c.get, "/api/reference").result(timeout=2).status_code == 200
            assert pool.submit(c.get, "/api/health").result(timeout=2).status_code == 200
        finally:
            release.set()
        assert completing.result(timeout=2).status_code == 200


def native_archive(root, identity, bad=None, count=20):
    manifest = {"images": [], "reference": {k: str(v) for k, v in identity.items()}}
    archive = root / "capture.zip"
    originals = {}
    with zipfile.ZipFile(archive, "w") as z:
        for i in range(count):
            im = io.BytesIO()
            Image.new("RGB", (37, 23), (i % 256, 80, 150)).save(im, format="JPEG")
            jpeg = im.getvalue()
            raw = b"original HEIC bytes " + str(i).encode()
            name = f"IMG_{i:04d}"
            rel = f"pass_{i//10}/{name}.jpg"
            if bad == "duplicate" and i == 10:
                rel = "pass_1/IMG_0000.jpg"
            record = {"file": rel, "original": name + ".HEIC", "pass": i//10,
                      "fileSHA256": hashlib.sha256(jpeg).hexdigest(), "originalSHA256": hashlib.sha256(raw).hexdigest()}
            manifest["images"].append(record)
            z.writestr("capture/" + rel, jpeg)
            if not (bad == "missing" and i == 0):
                z.writestr("capture/originals/" + name + ".HEIC", b"corrupt" if bad == "hash" and i == 0 else raw)
            originals[name + ".HEIC"] = raw
        if bad == "identity":
            manifest["reference"]["capture_id"] = str(uuid4())
        z.writestr("capture/manifest.json", json.dumps(manifest))
    return archive, originals


@pytest.mark.parametrize("bad", [None, "missing", "hash", "identity", "duplicate"])
def test_reference_ingest_all_static_passes_full_pixels_and_originals(api, bad):
    c, mod, _ = api
    job, _ = reserve(c)
    root = mod.store.dir(job["id"])
    archive, originals = native_archive(root, job["reference"], bad=bad)
    from scanforge_server.pipeline.ingest import ingest_native
    from scanforge_server.pipeline.tools import ToolError
    if bad:
        with pytest.raises(ToolError):
            ingest_native(root, archive, lambda *_: None, reference=job["reference"])
        assert archive.exists()  # never discard the source of a failed validation
        return
    result = ingest_native(root, archive, lambda *_: None, reference=job["reference"])
    assert len(result["meta"]) == 20  # both heights/pass IDs, rather than only ten photos
    for name, info in result["meta"].items():
        assert (info["width"], info["height"]) == (37, 23)
        assert Image.open(root / "images" / name).size == (37, 23)
    for name, data in originals.items():
        assert (root / "native/capture/originals" / name).read_bytes() == data
    nonreference = ingest_native(root, archive, lambda *_: None)
    assert len(nonreference["meta"]) == 10  # ordinary flipped-pass behavior is preserved


def test_working_image_cap_keeps_all_source_originals(api):
    c, mod, _ = api
    job, _ = reserve(c)
    root = mod.store.dir(job["id"])
    archive, originals = native_archive(root, job["reference"], count=320)
    from scanforge_server.pipeline.ingest import ingest_native
    result = ingest_native(root, archive, lambda *_: None, reference=job["reference"])
    assert len(result["meta"]) == mod.settings.max_images == 300
    assert any("limit 300" in warning for warning in result["warnings"])
    assert len(list((root / "native").rglob("*.HEIC"))) == len(originals) == 320


def worker_without_thread(store):
    from scanforge_server.jobs import Worker
    worker = object.__new__(Worker)
    worker.store = store
    worker.queue = queue.Queue()
    worker.cancel_events = {}
    worker.current = None
    worker._queued = set()
    worker._lock = threading.Lock()
    return worker


def test_worker_restart_markers_review_and_max_queue(api, monkeypatch):
    c, mod, _ = api
    a, _ = reserve(c)
    b, _ = reserve(c)
    from scanforge_server import jobs
    calls = []
    def fake(ctx):
        calls.append((ctx.job["id"], ctx.job["stage"], ctx.quality))
        if ctx.job["stage"] == "keyframes":
            ctx.write_json("seg/keyframes.json", {"status":"ok"})
    for stage in jobs.STAGE_FUNCS:
        monkeypatch.setitem(jobs.STAGE_FUNCS, stage, fake)
    mod.store.update(a["id"], {"status":"running"})
    mod.store.update(b["id"], {"status":"queued"})
    done = mod.store.dir(a["id"]) / "stages"
    done.mkdir()
    (done / "ingest.done").touch()
    worker = worker_without_thread(mod.store)
    worker.resume_pending()
    assert [worker.queue.get_nowait(), worker.queue.get_nowait()] == [a["id"], b["id"]]
    worker._process(a["id"])
    assert mod.store.get(a["id"])["status"] == "done"
    assert all(quality == "max" for _, _, quality in calls)
    assert not any(stage == "ingest" for _, stage, _ in calls)
    length = len(calls)
    worker._process(a["id"])  # stale duplicate queue entry
    assert len(calls) == length
    kf = mod.store.dir(b["id"]) / "seg/keyframes.json"
    kf.parent.mkdir()
    kf.write_text('{"status":"needs_review"}')
    assert not jobs.review_passes(mod.store.get(b["id"]), mod.store.dir(b["id"]))


def test_max_reference_mesh_requests_full_texture_and_refuses_degraded_fallback(api, monkeypatch):
    c, mod, _ = api
    job, _ = reserve(c)
    from scanforge_server.pipeline import stages
    from scanforge_server.pipeline.tools import ToolError
    monkeypatch.setattr(stages, "ply_vertex_count", lambda _: 3000)
    monkeypatch.setattr(stages, "_check_openmvs_import", lambda *_: None)
    commands = []
    def command(*args, **kwargs):
        commands.append(args)
    ctx = stages.Context(job_dir=mod.store.dir(job["id"]), job=job, cancel=threading.Event(),
                         report_progress=lambda *_: None, update_job=lambda _: None)
    monkeypatch.setattr(ctx, "openmvs", command)
    stages.st_mesh(ctx)
    for tool in ("RefineMesh", "TextureMesh"):
        args = next(args for args in commands if args[1] == tool)
        assert args[args.index("--resolution-level") + 1] == "0"
    assert stages._dense_size(ctx) == -1
    def fail(*args, **kwargs):
        if args[1] == "RefineMesh":
            raise ToolError("synthetic failure")
    monkeypatch.setattr(ctx, "openmvs", fail)
    with pytest.raises(ToolError, match="source retained"):
        stages.st_mesh(ctx)


def test_phone_entrypoint_and_web_assets(api):
    c, _, _ = api
    assert "Reference scans" in c.get("/references.html").text
    assert c.get("/references.js").status_code == 200
    repo = Path(__file__).resolve().parents[2]
    library = (repo / "ScanForge/Views/LibraryView.swift").read_text(encoding="utf-8")
    assert "ReferenceBatchView()" in library
    view = (repo / "ScanForge/Views/ReferenceBatchView.swift").read_text(encoding="utf-8")
    assert "CaptureView(" in view and "ReconstructionView(" not in view
    assert "scenePhase" in (repo / "ScanForge/App/ScanForgeApp.swift").read_text()
    assert "project.reference == nil" in (repo / "ScanForge/Capture/CaptureView.swift").read_text(encoding="utf-8")


def test_reference_endpoints_respect_existing_inspector_mode(api, monkeypatch):
    c, mod, _ = api
    job, body = reserve(c)
    monkeypatch.setattr(mod, "INSPECTOR_ONLY", True)
    monkeypatch.setattr(mod, "worker", None)
    assert c.get("/api/reference").status_code == 200
    for path, payload in (("/api/reference/captures", body),
                          (f"/api/reference/captures/{body['capture_id']}/abandon", None),
                          (f"/api/jobs/{job['id']}/start", None),
                          (f"/api/jobs/{job['id']}/retry", None)):
        assert c.post(path, json=payload).status_code == 409
