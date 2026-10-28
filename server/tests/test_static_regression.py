"""Regression smoke test (plan §10): static photo / video / native scans are unchanged by the
handheld stage list. Stage names, order, weights, labels and functions are hard-coded here as
they were before handheld jobs existed; runs use monkeypatched stage functions (no GPU)."""
from __future__ import annotations

import importlib
import json
import sys
import threading

import pytest

OLD_STAGES = [
    ("ingest", 0.03, "Preparing photos"),
    ("sfm", 0.14, "Placing the photos in 3D"),
    ("scale", 0.03, "Measuring scale"),
    ("keyframes", 0.06, "Finding the object"),
    ("review", 0.0, "Waiting for you to confirm the object"),
    ("allmasks", 0.10, "Isolating the object in every photo"),
    ("dense", 0.38, "Computing depth"),
    ("mesh", 0.20, "Building the surface"),
    ("export", 0.06, "Exporting the model"),
]
OLD_FUNCS = {"ingest": "st_ingest", "sfm": "st_sfm", "scale": "st_scale", "keyframes": "st_keyframes",
             "allmasks": "st_allmasks", "dense": "st_dense", "mesh": "st_mesh", "export": "st_export"}
RUN_ORDER = [n for n, _, _ in OLD_STAGES if n != "review"]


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


def _wait(app_mod, job_id, timeout=10.0):
    """Until the worker has left the job in a resting state."""
    for _ in range(int(timeout / 0.02)):
        j = app_mod.store.get(job_id)
        if j["status"] in ("done", "failed", "cancelled", "review") and app_mod.worker.current != job_id:
            return j
        threading.Event().wait(0.02)
    raise AssertionError(f"job still {app_mod.store.get(job_id)['status']}")


def _fake_stages(monkeypatch, calls, keyframes_status="ok"):
    jobs = sys.modules["scanforge_server.jobs"]
    for name in jobs.STAGE_FUNCS:
        def fn(ctx, _n=name):
            calls.append(_n)
            if _n == "keyframes":
                ctx.write_json("seg/keyframes.json", {"status": keyframes_status, "keyframes": []})
        monkeypatch.setitem(jobs.STAGE_FUNCS, name, fn)


def test_static_stage_list_is_unchanged(app_mod):
    jobs = sys.modules["scanforge_server.jobs"]
    from scanforge_server.pipeline import stages
    assert jobs.STAGES == OLD_STAGES
    assert jobs.STAGE_NAMES == [n for n, _, _ in OLD_STAGES]
    assert jobs.STAGE_FUNCS == {k: getattr(stages, v) for k, v in OLD_FUNCS.items()}
    for kind in ("photos", "video", "native"):
        assert jobs.stages_for({"input_type": kind}) is jobs.STAGES
        assert jobs.stage_func({"input_type": kind}, "dense") is stages.st_dense
    assert jobs.stages_for({}) is jobs.STAGES  # old job.json without input_type


@pytest.mark.parametrize("kind", ["photos", "video", "native"])
def test_static_job_runs_old_order(app_mod, monkeypatch, kind):
    calls = []
    _fake_stages(monkeypatch, calls)
    job = app_mod.store.create("t", kind, auto_confirm=True)
    app_mod.worker.enqueue(job["id"])
    j = _wait(app_mod, job["id"])
    assert j["status"] == "done" and j["progress"] == 1.0 and j["error"] is None
    assert calls == RUN_ORDER
    done = sorted(p.stem for p in (app_mod.store.dir(job["id"]) / "stages").glob("*.done"))
    assert done == sorted(n for n, _, _ in OLD_STAGES)


def test_static_review_gate_unchanged(app_mod, monkeypatch):
    calls = []
    _fake_stages(monkeypatch, calls)
    c = _client(app_mod)
    job = app_mod.store.create("t", "photos", auto_confirm=False)  # no auto-confirm: always pauses
    app_mod.worker.enqueue(job["id"])
    j = _wait(app_mod, job["id"])
    assert (j["status"], j["stage"], j["stage_text"]) == ("review", "review", "Waiting for you to confirm the object")
    assert j["progress"] == pytest.approx(0.03 + 0.14 + 0.03 + 0.06)
    assert calls == ["ingest", "sfm", "scale", "keyframes"]
    assert c.post(f"/api/jobs/{job['id']}/review", json={"action": "confirm"}).status_code == 200
    assert _wait(app_mod, job["id"])["status"] == "done"
    assert calls == RUN_ORDER


def test_static_review_gate_needs_ok_status(app_mod, monkeypatch):
    calls = []
    _fake_stages(monkeypatch, calls, keyframes_status="low_confidence")
    job = app_mod.store.create("t", "video", auto_confirm=True)
    app_mod.worker.enqueue(job["id"])
    assert _wait(app_mod, job["id"])["status"] == "review"


def test_static_get_job_stage_list(app_mod):
    c = _client(app_mod)
    for kind in ("photos", "video", "native"):
        job = c.post("/api/jobs", json={"name": "t", "input_type": kind}).json()
        got = c.get(f"/api/jobs/{job['id']}").json()
        assert got["stages"] == [{"name": n, "label": label} for n, _, label in OLD_STAGES]
        assert "handheld" not in got and got["mask_thumbs"] == []
    summary = c.get("/api/jobs").json()[0]
    assert set(summary) == {"id", "name", "created", "status", "stage", "stage_text", "progress", "error",
                            "input_type", "prompt", "image_count", "result", "thumbnail"}


def test_static_retry_resets_from_failed_stage(app_mod, monkeypatch):
    c = _client(app_mod)
    monkeypatch.setattr(app_mod.worker, "enqueue", lambda job_id: None)
    job = app_mod.store.create("t", "photos")
    d = app_mod.store.dir(job["id"])
    (d / "stages").mkdir()
    for n in ("ingest", "sfm", "scale", "keyframes", "review", "allmasks"):
        (d / "stages" / f"{n}.done").touch()
    app_mod.store.update(job["id"], {"status": "failed", "stage": "keyframes"})
    assert c.post(f"/api/jobs/{job['id']}/retry").status_code == 200
    assert sorted(p.stem for p in (d / "stages").glob("*.done")) == ["ingest", "scale", "sfm"]


def test_static_review_points_and_scale_unchanged(app_mod, monkeypatch):
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)
    job = app_mod.store.create("t", "photos")
    d = app_mod.store.dir(job["id"])
    (d / "seg").mkdir()
    (d / "seg" / "keyframes.json").write_text(json.dumps(
        {"status": "ok", "keyframes": [{"name": "a.jpg", "raw_size": [400, 300], "orientation": 1}]}))
    (d / "stages").mkdir()
    for n, _, _ in OLD_STAGES:
        (d / "stages" / f"{n}.done").touch()
    app_mod.store.update(job["id"], {"status": "done"})
    r = c.post(f"/api/jobs/{job['id']}/review", json={"action": "points", "points": {"a.jpg": [[0.5, 0.25, 1]]}})
    assert r.status_code == 200
    prompts = json.loads((d / "seg" / "prompts.json").read_text())
    assert prompts["keyframes"] == {"a.jpg": {"points": [[200.0, 75.0, 1]]}}
    assert sorted(p.stem for p in (d / "stages").glob("*.done")) == ["ingest", "scale", "sfm"]

    for n, _, _ in OLD_STAGES:
        (d / "stages" / f"{n}.done").touch()
    (d / "output").mkdir()
    (d / "output" / "report.json").write_text(json.dumps({"output_units_per_model_unit": 2.0}))
    r = c.post(f"/api/jobs/{job['id']}/scale", json={"model_distance": 0.1, "real_mm": 50})
    assert r.status_code == 200
    assert app_mod.store.get(job["id"])["manual_scale"] == {"meters_per_unit": pytest.approx(1.0)}
    assert not (d / "stages" / "export.done").exists() and (d / "stages" / "mesh.done").exists()
    assert queued == [job["id"], job["id"]]


def test_handheld_only_endpoints_reject_static_and_lab(app_mod):
    c = _client(app_mod)
    for kind in ("photos", "lab"):
        job = c.post("/api/jobs", json={"name": "t", "input_type": kind}).json()
        assert c.post(f"/api/jobs/{job['id']}/component", json={"component": 1}).status_code == 409
        assert c.post(f"/api/jobs/{job['id']}/orient", json={"up": [0, 1, 0]}).status_code == 409


def test_lab_unchanged(app_mod):
    c = _client(app_mod)
    job = c.post("/api/jobs", json={"name": "Lab", "input_type": "lab"}).json()
    assert c.get(f"/api/jobs/{job['id']}").json()["stages"] == []
    app_mod.worker.enqueue(job["id"])                       # never reaches the worker
    assert app_mod.store.get(job["id"])["status"] == "uploading"
    assert job["id"] not in app_mod.worker._queued
    assert c.post(f"/api/jobs/{job['id']}/review", json={"action": "confirm"}).status_code == 409
