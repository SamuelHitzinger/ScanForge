"""Handheld job runner and API (HANDHELD-IMPL §7-§8): stage order with fake stage modules, the
review gate, edit invalidation (plan §10 "Mask edits invalidate poses onward"), bundle checks at
/start (plan §10 "Corrupt or missing bundle data is rejected with a clear error"), retries,
the clear error for stages not built yet, the GET "handheld" block and the CLI."""
from __future__ import annotations

import hashlib
import importlib
import io
import json
import sys
import threading
import types
import zipfile

import numpy as np
import pytest

EXPECTED_STAGES = [
    ("ingest", 0.04, "Unpacking the recording"),
    ("masks", 0.14, "Following the object in every frame"),
    ("review", 0.0, "Waiting for you to confirm the object"),
    ("poses", 0.16, "Tracking the object's position"),
    ("identity", 0.10, "Checking the outline against the object's shape"),
    ("scale", 0.02, "Measuring scale"),
    ("orient", 0.01, "Finding which way is up"),
    ("dense", 0.30, "Computing depth"),
    ("mesh", 0.15, "Building the surface"),
    ("evidence", 0.04, "Marking measured and missing surfaces"),
    ("export", 0.04, "Exporting the model"),
]
EXPECTED_FUNCS = {
    "ingest": "ingest:st_ingest", "masks": "masks:st_masks", "poses": "poses.runner:st_poses",
    "identity": "geomcheck:st_identity", "scale": "scale:st_scale", "orient": "orient:st_orient",
    "dense": "dense:st_dense", "mesh": "mesh:st_mesh", "evidence": "evidence:st_evidence",
    "export": "export:st_export",
}
# IMPL §7 "edits reset from" (plus the component picker of §8)
EXPECTED_RESET = {
    "ingest": "ingest", "review": "masks", "poses": "poses", "identity": "identity", "component": "identity",
    "scale": "export", "orient": "export", "dense": "dense", "mesh": "mesh", "evidence": "export",
}
NAMES = [n for n, _, _ in EXPECTED_STAGES]
RUN_ORDER = [n for n in NAMES if n != "review"]
PKG = "scanforge_server.handheld"


@pytest.fixture()
def app_mod(tmp_path, monkeypatch):
    monkeypatch.setenv("SCANFORGE_HOME", str(tmp_path))
    for mod in [m for m in sys.modules if m.startswith("scanforge_server")]:
        del sys.modules[mod]
    return importlib.import_module("scanforge_server.app")


@pytest.fixture()
def hh(app_mod):
    return sys.modules[f"{PKG}.stages"]


@pytest.fixture()
def hb(app_mod):
    return sys.modules[f"{PKG}.bundle"]


def _client(app_mod):
    from fastapi.testclient import TestClient
    c = TestClient(app_mod.app, base_url="https://testserver")
    c.post("/api/pair", json={"token": app_mod.settings.token()})
    return c


def _wait(app_mod, job_id, timeout=10.0):
    for _ in range(int(timeout / 0.02)):
        j = app_mod.store.get(job_id)
        if j["status"] in ("done", "failed", "cancelled", "review") and app_mod.worker.current != job_id:
            return j
        threading.Event().wait(0.02)
    raise AssertionError(f"job still {app_mod.store.get(job_id)['status']}")


def _fake_modules(monkeypatch, hh, calls, seg_status="ok", skip=()):
    """Stand-ins for the handheld stage modules, imported through the real lazy map."""
    for name, spec in hh.STAGE_FUNCS.items():
        if name in skip:
            continue
        module, func = spec.split(":")
        m = types.ModuleType(f"{PKG}.{module}")

        def fn(ctx, _n=name):
            calls.append(_n)
            if _n == "masks" and seg_status is not None:
                ctx.write_json("hh/seg/report.json", {"status": seg_status, "counts": {"object": 1}})

        setattr(m, func, fn)
        monkeypatch.setitem(sys.modules, f"{PKG}.{module}", m)


def _markers(app_mod, job_id) -> set[str]:
    return {p.stem for p in (app_mod.store.dir(job_id) / "stages").glob("*.done")}


def _finished_job(app_mod, **fields) -> dict:
    """A handheld job that has run every stage, with the files the edits look at."""
    job = app_mod.store.create("hh", "handheld")
    d = app_mod.store.dir(job["id"])
    (d / "stages").mkdir()
    for n in NAMES:
        (d / "stages" / f"{n}.done").touch()

    def put(rel, data):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(json.dumps(data), encoding="utf-8")

    put("hh/frames.json", {"version": 1, "rgb": {"width": 1920, "height": 1440}, "frames": [
        {"id": i, "t": 1000 + i / 30, "use": {"pose": i % 2 == 0, "dense": i % 4 == 0}} for i in range(10)]})
    put("hh/seg/report.json", {"status": "ok", "counts": {"object": 10}, "frames": [{"id": i} for i in range(10)]})
    put("poses/selected.json", {"backend": "colmap_masked", "component": 0, "pass": 2})
    put("poses/colmap_masked/poses.json", {"format": "scanforge-poses", "components": [
        {"id": 0, "frames": 7, "points": 900}, {"id": 1, "frames": 3, "points": 200}]})
    put("output/report.json", {"output_units_per_model_unit": 2.0, "transform_model_to_output":
                               [[0, 0, 2, 0], [2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 1]],
                               "scale": {"scale_source": "similarity_fit", "scale_status": "unscaled",
                                         "validation_status": "none", "meters_per_unit": None, "extra": 1},
                               "evidence": {"counts": {"observed": 5, "weak": 2, "inferred": 1}}})
    return app_mod.store.update(job["id"], {"status": "done", **fields})


def _recording_zip(manifest_extra=None) -> bytes:
    buf = io.BytesIO()
    manifest = {"format": "scanforge-rgbd", "version": 1, "status": "complete", "capture_mode": "handheld",
                **(manifest_extra or {})}
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Rec_1/manifest.json", json.dumps(manifest))
        z.writestr("Rec_1/frames.jsonl", json.dumps({"id": 0, "t_rgb": 1000.0, "seg": 0, "seg_frame": 0}) + "\n")
    return buf.getvalue()


def _upload(c, job_id, data, name):
    fp = hashlib.sha256(name.encode() + data).hexdigest()
    fid = c.post(f"/api/jobs/{job_id}/files", json={"name": name, "size": len(data), "fingerprint": fp}).json()["file_id"]
    c.put(f"/api/jobs/{job_id}/files/{fid}?offset=0", content=data, headers={"X-Chunk-SHA256": hashlib.sha256(data).hexdigest()})
    assert c.post(f"/api/jobs/{job_id}/files/{fid}/complete").status_code == 200


VERIFY_REPORT = {"ok": True, "errors": [], "warnings": [], "status": "complete"}


def _validator(monkeypatch, hb, errors, warnings=()):
    """Bundle checks with fixed results (the real ones are the bundle builder's and tested there);
    both must receive the one verify() report."""
    seen = []

    def verify(self, *a, **k):
        seen.append(self.root)
        return dict(VERIFY_REPORT)

    def validate(self, report=None):
        assert report == VERIFY_REPORT
        return list(errors)

    def handheld_warnings(self, report=None):
        assert report == VERIFY_REPORT
        return list(warnings)

    monkeypatch.setattr(hb.Bundle, "verify", verify)
    monkeypatch.setattr(hb.Bundle, "validate_for_handheld", validate, raising=False)
    monkeypatch.setattr(hb.Bundle, "handheld_warnings", handheld_warnings, raising=False)
    return seen


# ----------------------------------------------------------------------------- stage table

def test_stage_table_matches_impl(app_mod, hh):
    jobs = sys.modules["scanforge_server.jobs"]
    assert hh.HANDHELD_STAGES == EXPECTED_STAGES
    assert sum(w for _, w, _ in hh.HANDHELD_STAGES) == pytest.approx(1.0)
    assert hh.STAGE_FUNCS == EXPECTED_FUNCS
    assert hh.RESET_FROM == EXPECTED_RESET
    assert jobs.stages_for({"input_type": "handheld"}) is hh.HANDHELD_STAGES
    assert jobs.stage_names_for({"input_type": "handheld"}) == NAMES


@pytest.mark.parametrize("edit", sorted(EXPECTED_RESET))
def test_invalidate_resets_exactly_the_table(app_mod, hh, edit):
    job = _finished_job(app_mod)
    assert hh.invalidate(app_mod.store, job["id"], edit) == EXPECTED_RESET[edit]
    assert _markers(app_mod, job["id"]) == set(NAMES[:NAMES.index(EXPECTED_RESET[edit])])


# ----------------------------------------------------------------------------- worker

def test_handheld_stages_run_in_order(app_mod, hh, monkeypatch):
    calls = []
    _fake_modules(monkeypatch, hh, calls)
    job = app_mod.store.create("hh", "handheld", auto_confirm=True)
    app_mod.worker.enqueue(job["id"])
    j = _wait(app_mod, job["id"])
    assert (j["status"], j["progress"], j["error"]) == ("done", 1.0, None)
    assert calls == RUN_ORDER
    assert _markers(app_mod, job["id"]) == set(NAMES)
    assert set(j["timings"]) == set(RUN_ORDER)


def test_review_gate_pauses_then_continues(app_mod, hh, monkeypatch):
    calls = []
    _fake_modules(monkeypatch, hh, calls)
    c = _client(app_mod)
    job = app_mod.store.create("hh", "handheld", auto_confirm=False)
    app_mod.worker.enqueue(job["id"])
    j = _wait(app_mod, job["id"])
    assert (j["status"], j["stage"], j["stage_text"]) == ("review", "review", "Waiting for you to confirm the object")
    assert j["progress"] == pytest.approx(0.04 + 0.14)
    assert calls == ["ingest", "masks"]
    assert c.post(f"/api/jobs/{job['id']}/review", json={"action": "confirm"}).status_code == 200
    assert _wait(app_mod, job["id"])["status"] == "done"
    assert calls == RUN_ORDER


@pytest.mark.parametrize("seg_status", ["needs_review", "unknown", None])
def test_review_gate_pauses_unless_ok(app_mod, hh, monkeypatch, seg_status):
    calls = []
    _fake_modules(monkeypatch, hh, calls, seg_status=seg_status)  # None: no report written
    job = app_mod.store.create("hh", "handheld", auto_confirm=True)
    app_mod.worker.enqueue(job["id"])
    assert _wait(app_mod, job["id"])["status"] == "review"
    assert calls == ["ingest", "masks"]


def test_corrupt_seg_report_pauses(app_mod, hh, monkeypatch):
    calls = []
    _fake_modules(monkeypatch, hh, calls, seg_status=None)
    job = app_mod.store.create("hh", "handheld", auto_confirm=True)
    d = app_mod.store.dir(job["id"])
    (d / "hh" / "seg").mkdir(parents=True)
    (d / "hh" / "seg" / "report.json").write_text("{torn")
    app_mod.worker.enqueue(job["id"])
    assert _wait(app_mod, job["id"])["status"] == "review"


def test_missing_stage_module_fails_clearly_and_retry_resumes(app_mod, hh, monkeypatch):
    calls = []
    _fake_modules(monkeypatch, hh, calls)
    monkeypatch.setitem(hh.STAGE_FUNCS, "poses", "not_built_yet_xyz.runner:st_poses")
    c = _client(app_mod)
    job = app_mod.store.create("hh", "handheld", auto_confirm=True)
    app_mod.worker.enqueue(job["id"])
    j = _wait(app_mod, job["id"])
    assert j["status"] == "failed" and j["stage"] == "poses"
    assert j["error"] == "The handheld 'poses' step (not_built_yet_xyz.runner:st_poses) is not available in this version."
    assert calls == ["ingest", "masks"]
    monkeypatch.setitem(hh.STAGE_FUNCS, "poses", EXPECTED_FUNCS["poses"])  # the part gets built
    assert c.post(f"/api/jobs/{job['id']}/retry").status_code == 200
    assert _wait(app_mod, job["id"])["status"] == "done"
    assert calls == RUN_ORDER                                              # ingest/masks not run again


def test_missing_stage_function_fails_clearly(app_mod, hh, monkeypatch):
    calls = []
    _fake_modules(monkeypatch, hh, calls)
    monkeypatch.setitem(sys.modules, f"{PKG}.dense", types.ModuleType(f"{PKG}.dense"))  # no st_dense
    job = app_mod.store.create("hh", "handheld", auto_confirm=True)
    app_mod.worker.enqueue(job["id"])
    j = _wait(app_mod, job["id"])
    assert j["status"] == "failed" and j["stage"] == "dense" and "is not available in this version" in j["error"]


def test_missing_dependency_is_not_reported_as_missing_stage(app_mod, hh, monkeypatch, tmp_path):
    from scanforge_server.pipeline.tools import ToolError
    pkg = sys.modules[PKG]
    (tmp_path / "hh_fake_dep_stage.py").write_text("import scanforge_missing_dependency_xyz\n")
    monkeypatch.setattr(pkg, "__path__", [*pkg.__path__, str(tmp_path)])
    importlib.invalidate_caches()
    monkeypatch.setitem(hh.STAGE_FUNCS, "dense", "hh_fake_dep_stage:st_dense")
    with pytest.raises(ModuleNotFoundError) as e:
        hh.resolve("dense")
    assert e.value.name == "scanforge_missing_dependency_xyz"
    monkeypatch.setitem(hh.STAGE_FUNCS, "dense", "not_built_xyz:st_dense")
    with pytest.raises(ToolError, match="is not available in this version"):
        hh.resolve("dense")


def test_lab_jobs_still_never_reach_worker(app_mod):
    job = app_mod.store.create("lab", "lab")
    app_mod.worker.enqueue(job["id"])
    assert app_mod.store.get(job["id"])["status"] == "uploading"


# ----------------------------------------------------------------------------- edits

def test_mask_edits_invalidate_poses_onward(app_mod, monkeypatch):
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)
    job = _finished_job(app_mod, manual_scale={"meters_per_unit": 0.01}, orient_override={"up": [0, 1, 0]})
    d = app_mod.store.dir(job["id"])
    pts = {"2": [[0.5, 0.25, "object"], [0.9, 0.9, "occluder"]], "4": [[0.0, 1.0, "background"]]}
    assert c.post(f"/api/jobs/{job['id']}/review", json={"action": "points", "points": pts}).status_code == 200
    assert _markers(app_mod, job["id"]) == {"ingest"}
    assert queued == [job["id"]]
    clicks = json.loads((d / "hh" / "review_clicks.json").read_text())
    assert clicks["points"] == pts and clicks["coords"] == "normalised" and clicks["image"] == "native_landscape"
    j = app_mod.store.get(job["id"])
    assert "manual_scale" not in j and "orient_override" not in j   # measured on the old poses
    assert any("cleared" in w for w in j["warnings"])
    # per-frame replace: frame 2 changes, frame 4 is cleared, other frames' clicks stay
    more = {"2": [[0.1, 0.1, "object"]], "4": [], "6": [[0.3, 0.3, "occluder"]]}
    assert c.post(f"/api/jobs/{job['id']}/review", json={"action": "points", "points": more}).status_code == 200
    assert json.loads((d / "hh" / "review_clicks.json").read_text())["points"] == {
        "2": [[0.1, 0.1, "object"]], "6": [[0.3, 0.3, "occluder"]]}


@pytest.mark.parametrize("points", [
    {"99": [[0.5, 0.5, "object"]]},                 # not a frame of this recording
    {"abc": [[0.5, 0.5, "object"]]},
    {"2": [[0.5, 0.5, "hand"]]},                    # labels are object | occluder | background
    {"2": [[1.2, 0.5, "object"]]},                  # normalised: 0..1
    {"2": [[float("nan"), 0.5, "object"]]},
    {"2": [[True, 0.5, "object"]]},
    {"2": [[0.5, 0.5]]},
    {"2": [[0.5, 0.5, "object"]] * 21},
    {},
    [[0.5, 0.5, "object"]],
])
def test_review_points_validated(app_mod, monkeypatch, points):
    c = _client(app_mod)
    monkeypatch.setattr(app_mod.worker, "enqueue", lambda job_id: None)
    job = _finished_job(app_mod)
    r = c.post(f"/api/jobs/{job['id']}/review", content=json.dumps({"action": "points", "points": points}),
               headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert _markers(app_mod, job["id"]) == set(NAMES)
    assert not (app_mod.store.dir(job["id"]) / "hh" / "review_clicks.json").exists()


def test_reopen_and_confirm(app_mod, monkeypatch):
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)
    job = _finished_job(app_mod)
    assert c.post(f"/api/jobs/{job['id']}/review", json={"action": "reopen"}).status_code == 200
    j = app_mod.store.get(job["id"])
    assert (j["status"], j["stage"]) == ("review", "review")
    assert _markers(app_mod, job["id"]) == set(NAMES) - {"review"}   # nothing else is redone
    assert queued == []
    assert c.post(f"/api/jobs/{job['id']}/review", json={"action": "confirm"}).status_code == 200
    assert _markers(app_mod, job["id"]) == set(NAMES) and queued == [job["id"]]
    assert c.post(f"/api/jobs/{job['id']}/review", json={"action": "prompt", "prompt": "x"}).status_code == 400


def test_review_needs_masks(app_mod):
    c = _client(app_mod)
    job = app_mod.store.create("hh", "handheld")
    for body in ({"action": "confirm"}, {"action": "reopen"}, {"action": "points", "points": {"0": []}}):
        assert c.post(f"/api/jobs/{job['id']}/review", json=body).status_code == 409


def test_component_resets_from_identity(app_mod, monkeypatch):
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)
    job = _finished_job(app_mod, manual_scale={"meters_per_unit": 0.01})
    d = app_mod.store.dir(job["id"])
    assert c.post(f"/api/jobs/{job['id']}/component", json={"component": 7}).status_code == 400
    assert c.post(f"/api/jobs/{job['id']}/component", json={"component": "1"}).status_code == 400
    assert c.post(f"/api/jobs/{job['id']}/component", json={"component": 0}).status_code == 200  # unchanged
    assert _markers(app_mod, job["id"]) == set(NAMES) and queued == []
    assert c.post(f"/api/jobs/{job['id']}/component", json={"component": 1}).status_code == 200
    assert _markers(app_mod, job["id"]) == {"ingest", "masks", "review", "poses"}
    sel = json.loads((d / "poses" / "selected.json").read_text())
    assert sel == {"backend": "colmap_masked", "component": 1, "pass": 2, "manual": True}
    assert "manual_scale" not in app_mod.store.get(job["id"]) and queued == [job["id"]]


def test_component_needs_poses(app_mod):
    c = _client(app_mod)
    job = app_mod.store.create("hh", "handheld")
    assert c.post(f"/api/jobs/{job['id']}/component", json={"component": 0}).status_code == 409


def test_orient_resets_from_export(app_mod, monkeypatch):
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)
    job = _finished_job(app_mod, manual_scale={"meters_per_unit": 0.01})
    for bad in ([0, 0, 0], [1, 2], "up", [1, "x", 0], None):
        assert c.post(f"/api/jobs/{job['id']}/orient", json={"up": bad}).status_code == 400
    assert c.post(f"/api/jobs/{job['id']}/orient", json={"up": [0, 0, 3]}).status_code == 200
    assert _markers(app_mod, job["id"]) == set(NAMES) - {"export"}
    j = app_mod.store.get(job["id"])
    o = j["orient_override"]
    assert o["up"] == [0.0, 0.0, 1.0] and o["frame"] == "output"
    assert np.allclose(o["up_model"], [0, 1, 0])      # output z = 2 * model y in the report's transform
    assert j["manual_scale"] == {"meters_per_unit": 0.01} and queued == [job["id"]]


def test_scale_is_manual_single_length(app_mod, monkeypatch):
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)
    job = _finished_job(app_mod)
    url = f"/api/jobs/{job['id']}/scale"
    assert c.post(url, json={"sheet_line_mm": 100}).status_code == 400
    assert c.post(url, json={"model_distance": -1, "real_mm": 50}).status_code == 400
    assert c.post(url, json={"model_distance": 0.1}).status_code == 400
    assert _markers(app_mod, job["id"]) == set(NAMES)
    assert c.post(url, json={"model_distance": 0.1, "real_mm": 50}).status_code == 200
    ms = app_mod.store.get(job["id"])["manual_scale"]
    assert ms["meters_per_unit"] == pytest.approx(0.05 * 2.0 / 0.1)
    assert (ms["scale_source"], ms["validation_status"], ms["scale_status"]) == ("manual", "manual_single_length", "metric")
    assert "doesn't validate the whole surface" in ms["note"]
    assert _markers(app_mod, job["id"]) == set(NAMES) - {"export"} and queued == [job["id"]]
    # a report without the unit conversion can't be measured
    rep = app_mod.store.dir(job["id"]) / "output" / "report.json"
    rep.write_text(json.dumps({"scale": {}}))
    assert c.post(url, json={"model_distance": 0.1, "real_mm": 50}).status_code == 409


def test_edits_rejected_while_busy(app_mod):
    c = _client(app_mod)
    job = _finished_job(app_mod)
    app_mod.store.update(job["id"], {"status": "running"})
    base = f"/api/jobs/{job['id']}"
    assert c.post(base + "/review", json={"action": "confirm"}).status_code == 409
    assert c.post(base + "/component", json={"component": 1}).status_code == 409
    assert c.post(base + "/orient", json={"up": [0, 1, 0]}).status_code == 409
    assert c.post(base + "/scale", json={"model_distance": 0.1, "real_mm": 50}).status_code == 409
    assert _markers(app_mod, job["id"]) == set(NAMES)


# ----------------------------------------------------------------------------- /start and retry

def test_start_rejects_corrupt_zip(app_mod, hb, monkeypatch):
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)
    _validator(monkeypatch, hb, [])
    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    _upload(c, job["id"], b"PK\x03\x04 definitely not a zip" * 10, "rec.zip")
    r = c.post(f"/api/jobs/{job['id']}/start")
    assert r.status_code == 200 and r.json()["job"]["status"] == "failed"
    j = app_mod.store.get(job["id"])
    assert j["status"] == "failed" and j["error"].startswith("Couldn't use the recording: Not a valid zip file")
    assert queued == []


def test_start_rejects_missing_recording(app_mod, hb, monkeypatch):
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)
    _validator(monkeypatch, hb, [])
    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    _upload(c, job["id"], b"\0" * 1000, "clip.mov")
    c.post(f"/api/jobs/{job['id']}/start")
    j = app_mod.store.get(job["id"])
    assert j["status"] == "failed" and j["error"] == ("Couldn't use the recording: No recording was uploaded "
                                                      "(expected the recording .zip).")
    # a zip without a scanforge-rgbd manifest
    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Rec_1/notes.txt", "hello")
    _upload(c, job["id"], buf.getvalue(), "rec.zip")
    c.post(f"/api/jobs/{job['id']}/start")
    j = app_mod.store.get(job["id"])
    assert j["status"] == "failed" and "No scanforge-rgbd manifest.json" in j["error"]
    assert queued == []


def test_start_rejects_invalid_recording(app_mod, hb, monkeypatch):
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)
    errors = ["Checksum mismatch for depth/chunk_0000.bin.", "The tap seed is missing."]
    seen = _validator(monkeypatch, hb, errors)
    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    _upload(c, job["id"], _recording_zip(), "rec.zip")
    c.post(f"/api/jobs/{job['id']}/start")
    j = app_mod.store.get(job["id"])
    assert j["status"] == "failed" and j["error"] == "Couldn't use the recording: " + " ".join(errors)
    assert j["recording"]["errors"] == errors and j["recording"]["root"] == "bundle/Rec_1"
    assert seen and seen[0].name == "Rec_1" and queued == []
    # a corrupt manifest is a clear error too
    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Rec_1/manifest.json", '{"format": "scanforge-rgbd", "version": "x"')
    _upload(c, job["id"], buf.getvalue(), "rec.zip")
    c.post(f"/api/jobs/{job['id']}/start")
    j = app_mod.store.get(job["id"])
    assert j["status"] == "failed" and j["error"].startswith("Couldn't use the recording: ")


def test_start_real_check_rejects_incomplete_recording(app_mod, hb, monkeypatch):
    """No stubs: the bundle module's own checks on a recording with no video, depth or intrinsics."""
    if not hasattr(hb.Bundle, "validate_for_handheld"):
        pytest.skip("validate_for_handheld not built yet")
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)
    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    _upload(c, job["id"], _recording_zip(), "rec.zip")
    assert c.post(f"/api/jobs/{job['id']}/start").status_code == 200
    j = app_mod.store.get(job["id"])
    assert j["status"] == "failed" and j["error"].startswith("Couldn't use the recording: ") and queued == []
    assert j["recording"]["errors"] and all(isinstance(e, str) for e in j["recording"]["errors"])


def test_start_without_validator_fails_clearly(app_mod, hb, monkeypatch):
    c = _client(app_mod)
    monkeypatch.setattr(app_mod.worker, "enqueue", lambda job_id: None)
    monkeypatch.delattr(hb.Bundle, "validate_for_handheld", raising=False)
    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    _upload(c, job["id"], _recording_zip(), "rec.zip")
    c.post(f"/api/jobs/{job['id']}/start")
    j = app_mod.store.get(job["id"])
    assert j["status"] == "failed" and "can't check handheld recordings" in j["error"]


def test_start_survives_a_crashing_validator(app_mod, hb, monkeypatch):
    c = _client(app_mod)
    monkeypatch.setattr(app_mod.worker, "enqueue", lambda job_id: None)
    _validator(monkeypatch, hb, [])

    def crash(self, report=None):
        raise RuntimeError("bug")

    monkeypatch.setattr(hb.Bundle, "validate_for_handheld", crash)
    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    _upload(c, job["id"], _recording_zip(), "rec.zip")
    assert c.post(f"/api/jobs/{job['id']}/start").status_code == 200
    j = app_mod.store.get(job["id"])
    assert j["status"] == "failed" and j["error"] == "Couldn't use the recording: The check itself failed (RuntimeError: bug)."


@pytest.mark.parametrize("warnings", [[], ["Partial recording (thermal): only the data up to the phone's last checkpoint is used."]])
def test_start_validates_then_enqueues(app_mod, hb, monkeypatch, warnings):
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)
    seen = _validator(monkeypatch, hb, [], warnings)
    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    _upload(c, job["id"], _recording_zip(), "rec.zip")
    assert c.post(f"/api/jobs/{job['id']}/start").status_code == 200
    assert queued == [job["id"]]
    d = app_mod.store.dir(job["id"])
    assert (d / "bundle" / "Rec_1" / "manifest.json").exists() and not list((d / "upload").rglob("*.zip"))
    j = app_mod.store.get(job["id"])
    assert j["error"] is None and j["warnings"] == warnings and j["recording"]["warnings"] == warnings
    assert len(seen) == 1                                   # one verify() pass for errors and warnings
    app_mod.store.update(job["id"], {"status": "running"})
    c.post(f"/api/jobs/{job['id']}/start")                  # a repeated /start doesn't re-check or re-queue
    assert queued == [job["id"]] and len(seen) == 1


def test_concurrent_start_checks_once(app_mod, hb, monkeypatch):
    c = _client(app_mod)
    queued = []

    def enqueue(job_id):
        queued.append(job_id)
        app_mod.store.update(job_id, {"status": "queued"})

    monkeypatch.setattr(app_mod.worker, "enqueue", enqueue)
    gate = threading.Event()
    seen = _validator(monkeypatch, hb, [])

    def slow_validate(self, report=None):
        gate.wait(2)
        return []

    monkeypatch.setattr(hb.Bundle, "validate_for_handheld", slow_validate)
    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    _upload(c, job["id"], _recording_zip(), "rec.zip")
    results = []
    threads = [threading.Thread(target=lambda: results.append(c.post(f"/api/jobs/{job['id']}/start").status_code))
               for _ in range(2)]
    for t in threads:
        t.start()
    threading.Event().wait(0.3)
    gate.set()
    for t in threads:
        t.join(5)
    assert results == [200, 200] and len(seen) == 1 and queued == [job["id"]]


def test_retry_after_failed_check_checks_again(app_mod, hb, monkeypatch):
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)
    _validator(monkeypatch, hb, ["The tap seed is missing."])
    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    _upload(c, job["id"], _recording_zip(), "rec.zip")
    c.post(f"/api/jobs/{job['id']}/start")
    assert app_mod.store.get(job["id"])["status"] == "failed" and queued == []
    assert c.post(f"/api/jobs/{job['id']}/retry").status_code == 200   # still invalid
    assert app_mod.store.get(job["id"])["status"] == "failed" and queued == []
    _validator(monkeypatch, hb, [])                                   # e.g. a fixed server version
    assert c.post(f"/api/jobs/{job['id']}/retry").status_code == 200
    assert queued == [job["id"]] and app_mod.store.get(job["id"])["error"] is None


@pytest.mark.parametrize("failed", ["ingest", "poses", "identity", "dense", "export"])
def test_retry_resets_from_failed_handheld_stage(app_mod, monkeypatch, failed):
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)
    job = _finished_job(app_mod)
    (app_mod.store.dir(job["id"]) / "stages" / f"{failed}.done").unlink()
    app_mod.store.update(job["id"], {"status": "failed", "stage": failed, "error": "boom"})
    assert c.post(f"/api/jobs/{job['id']}/retry").status_code == 200
    assert _markers(app_mod, job["id"]) == set(NAMES[:NAMES.index(failed)]) and queued == [job["id"]]


def test_start_with_real_synthetic_recording(app_mod, hb, monkeypatch, tmp_path):
    """The real validator on a synthetic bundle: accepted as recorded, rejected once a depth chunk
    is damaged. Runs once handheld.synthetic and Bundle.validate_for_handheld exist."""
    synthetic = pytest.importorskip(f"{PKG}.synthetic")
    if not hasattr(hb.Bundle, "validate_for_handheld") or not hasattr(synthetic, "make_scene"):
        pytest.skip("validate_for_handheld / make_scene not built yet")
    try:
        spec = synthetic.SceneSpec()
    except TypeError:
        pytest.skip("SceneSpec has no defaults")
    synthetic.make_scene(tmp_path / "scene", spec)
    rec = hb.find_root(tmp_path / "scene" / "recording")
    c = _client(app_mod)
    queued = []
    monkeypatch.setattr(app_mod.worker, "enqueue", queued.append)

    def zipped() -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for p in sorted(rec.rglob("*")):
                if p.is_file():
                    z.write(p, f"{rec.name}/{p.relative_to(rec).as_posix()}")
        return buf.getvalue()

    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    _upload(c, job["id"], zipped(), "rec.zip")
    c.post(f"/api/jobs/{job['id']}/start")
    j = app_mod.store.get(job["id"])
    assert j["error"] is None and queued == [job["id"]], j["error"]
    chunk = sorted((rec / "depth").glob("chunk_*.bin"))[0]
    data = bytearray(chunk.read_bytes())
    data[len(data) // 2] ^= 0xFF
    chunk.write_bytes(bytes(data))
    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    _upload(c, job["id"], zipped(), "rec.zip")
    c.post(f"/api/jobs/{job['id']}/start")
    j = app_mod.store.get(job["id"])
    assert j["status"] == "failed" and j["error"].startswith("Couldn't use the recording: ")
    assert len(queued) == 1                                          # the damaged one is not queued


# ----------------------------------------------------------------------------- GET + files

def test_get_job_handheld_block(app_mod):
    c = _client(app_mod)
    job = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld"}).json()
    got = c.get(f"/api/jobs/{job['id']}").json()
    assert got["stages"] == [{"name": n, "label": label} for n, _, label in EXPECTED_STAGES]
    assert got["handheld"] == {"frames": None, "selected": None, "components": [], "component": None,
                               "backend": None, "pass": None, "scale": None, "evidence": None, "review": [],
                               "clicks": {}, "seg": None}

    job = _finished_job(app_mod)
    d = app_mod.store.dir(job["id"])
    (d / "hh" / "review").mkdir(parents=True)
    (d / "hh" / "review" / "f_000004.jpg").write_bytes(b"jpg4")
    (d / "hh" / "review" / "notes.txt").write_text("not an image")
    (d / "hh" / "seg" / "thumbs").mkdir(parents=True)
    (d / "hh" / "seg" / "thumbs" / "t_000004.jpg").write_bytes(b"thumb")
    (d / "hh" / "review_clicks.json").write_text(json.dumps({"points": {"4": [[0.5, 0.5, "object"]]}}))
    h = c.get(f"/api/jobs/{job['id']}").json()
    assert h["mask_thumbs"] == ["t_000004.jpg"]
    hb_ = h["handheld"]
    assert hb_["frames"] == 10 and hb_["selected"] == {"pose": 5, "dense": 3}
    assert [k["id"] for k in hb_["components"]] == [0, 1]
    assert (hb_["component"], hb_["backend"], hb_["pass"]) == (0, "colmap_masked", 2)
    assert hb_["scale"] == {"scale_source": "similarity_fit", "scale_status": "unscaled",
                            "validation_status": "none", "meters_per_unit": None}
    assert hb_["evidence"] == {"observed": 5, "weak": 2, "inferred": 1}
    assert hb_["review"] == [{"name": "f_000004.jpg", "frame": 4}]
    assert hb_["clicks"] == {"4": [[0.5, 0.5, "object"]]}
    assert hb_["seg"] == {"status": "ok", "counts": {"object": 10}}
    # handheld review images and thumbnails come from hh/, safely
    assert c.get(f"/api/jobs/{job['id']}/review/f_000004.jpg").content == b"jpg4"
    assert c.get(f"/api/jobs/{job['id']}/thumbs/t_000004.jpg").content == b"thumb"
    assert c.get(f"/api/jobs/{job['id']}/review/..%2F..%2Fjob.json").status_code == 404
    assert c.get(f"/api/jobs/{job['id']}/thumbs/..%2Freport.json").status_code == 404
    assert c.get(f"/api/jobs/{job['id']}/review/missing.jpg").status_code == 404


def test_get_job_falls_back_to_stage_outputs(app_mod):
    c = _client(app_mod)
    job = _finished_job(app_mod)
    d = app_mod.store.dir(job["id"])
    (d / "output" / "report.json").unlink()
    (d / "scale.json").write_text(json.dumps({"scale_source": "metric_depth", "scale_status": "metric",
                                              "validation_status": "calibrated", "meters_per_unit": 1.0}))
    (d / "evidence").mkdir()
    (d / "evidence" / "evidence.json").write_text(json.dumps({"counts": {"observed": 1, "weak": 0, "inferred": 0}}))
    (d / "poses" / "selected.json").write_text(json.dumps({"backend": "colmap_masked", "component": 0, "pass": 1}))
    (d / "poses" / "colmap_masked_pass1").mkdir()
    (d / "poses" / "colmap_masked_pass1" / "poses.json").write_text(json.dumps({"components": [{"id": 0}]}))
    (d / "hh" / "frames.json").write_text("{torn")                     # unreadable: no count, no crash
    hb_ = c.get(f"/api/jobs/{job['id']}").json()["handheld"]
    assert hb_["scale"]["validation_status"] == "calibrated" and hb_["evidence"]["observed"] == 1
    assert hb_["components"] == [{"id": 0}] and hb_["frames"] is None


def test_handheld_job_accepted_by_create(app_mod):
    c = _client(app_mod)
    r = c.post("/api/jobs", json={"name": "hh", "input_type": "handheld", "auto_confirm": True})
    assert r.status_code == 200 and r.json()["input_type"] == "handheld" and r.json()["auto_confirm"] is True
    assert c.post("/api/jobs", json={"input_type": "bogus"}).status_code == 400


# ----------------------------------------------------------------------------- CLI

def test_cli_run_handheld(app_mod, hb, monkeypatch, tmp_path):
    from scanforge_server import cli
    followed = []
    monkeypatch.setattr(cli, "follow", lambda store, job_id: followed.append(job_id))
    _validator(monkeypatch, hb, [])
    jobs_dir = tmp_path / "jobs"
    # a folder that contains the recording
    rec = tmp_path / "phone" / "Rec_1"
    rec.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(_recording_zip())) as z:
        for n in ("manifest.json", "frames.jsonl"):
            (rec / n).write_bytes(z.read(f"Rec_1/{n}"))
    (tmp_path / "phone" / "unrelated.bin").write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", ["cli", "run", str(tmp_path / "phone"), "--handheld", "--jobs-dir", str(jobs_dir)])
    cli.main()
    store = sys.modules["scanforge_server.jobs"].JobStore(jobs_dir)
    job = store.get(followed[0])
    assert job["input_type"] == "handheld" and job["auto_confirm"] is True and job["recording"]["root"] == "bundle/Rec_1"
    assert (store.dir(job["id"]) / "bundle" / "Rec_1" / "manifest.json").exists()
    assert not (store.dir(job["id"]) / "bundle" / "unrelated.bin").exists()
    # a zip
    archive = tmp_path / "rec.zip"
    archive.write_bytes(_recording_zip())
    monkeypatch.setattr(sys, "argv", ["cli", "run", str(archive), "--handheld", "--jobs-dir", str(jobs_dir)])
    cli.main()
    job = store.get(followed[1])
    assert job["name"] == "rec" and (store.dir(job["id"]) / "bundle" / "Rec_1" / "manifest.json").exists()
    # an invalid recording stops before processing
    _validator(monkeypatch, hb, ["The tap seed is missing."])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 1 and len(followed) == 2
    n_jobs = len(store.list())
    (tmp_path / "empty").mkdir()
    (tmp_path / "clip.mov").write_bytes(b"\0")
    for not_a_recording in (tmp_path / "empty", tmp_path / "clip.mov", tmp_path / "missing.zip"):
        monkeypatch.setattr(sys, "argv", ["cli", "run", str(not_a_recording), "--handheld", "--jobs-dir", str(jobs_dir)])
        with pytest.raises(SystemExit) as e:
            cli.main()
        assert e.value.code != 0
    assert len(store.list()) == n_jobs and len(followed) == 2   # no job made for them
