"""The model stage: publication, reuse, unavailable models, invalidation, API and CLI.

The reconstruction library itself is replaced by a fake that writes tiny files and a report,
so these tests run on the CPU without COLMAP in well under a minute."""

import functools
import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest

from scanforge_server.handheld import provenance as p
from scanforge_server.handheld import observations as obs_module

from test_v2_pipeline import api, prepared, publish  # noqa: F401  (fixtures)


def M(name):
    """The currently loaded module. Other test files drop scanforge_server from sys.modules,
    and the worker's lazy imports then load a new generation; tests must use that one."""
    return importlib.import_module("scanforge_server." + name)

FILES = {
    "model.glb": b"glTF-binary-model",
    "model_support.glb": b"glTF-support",
    "model.ply": b"ply\nformat binary_little_endian 1.0\n",
    "model.stl": b"solid-in-mm",
    "thumbnail.jpg": b"\xff\xd8thumbnail",
}


# Listed and hash-checked like the deliverables, so a published revision cannot change unnoticed.
EVIDENCE = {"preview.jpg": b"jpeg preview", "registration.npz": b"poses", "support.npz": b"classes",
            "surface_object.ply": b"ply object frame"}


@pytest.fixture
def pipeline(monkeypatch):
    """The real pipeline module with `reconstruct` replaced; `.calls` records each run."""
    module = M("handheld.recon.pipeline")
    state = {"calls": [], "fail": None}

    def reconstruct(obs, out, config, *, progress=None, cancel=None, reuse_sfm=True):
        out = Path(out)
        state["calls"].append(config.segment)
        # Built in a fresh staging folder, never in place of the published revision.
        assert out.name.startswith(".building-") and out.parent.name == "reconstruction"
        progress(0.25, "Solving camera poses")
        if state["fail"] is not None:
            state["fail"](cancel)
        for folder, names in {"sfm": ["sfm.npz", "colmap.log", "database.db", "images/f_000000.jpg"],
                              "mvs": ["colmap.log", "inputs.sha256", "dense/stereo/depth.bin"]}.items():
            for name in names:
                (out / folder / name).parent.mkdir(parents=True, exist_ok=True)
                (out / folder / name).write_bytes(b"work " + name.encode())
        records = {}
        for name, data in FILES.items():
            (out / name).write_bytes(data)
            records[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in {"preview.jpg": b"\xff\xd8preview", "registration.npz": b"poses", "support.npz": b"classes",
                           "surface_object.ply": b"ply object frame"}.items():
            (out / name).write_bytes(data)
            records[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        report = {
            "schema": module.SCHEMA, "dataset_revision": obs.revision, "segment": config.segment,
            "registration": {"frames_registered": 12},
            "scale": {"metres_per_unit": 0.01, "relative_mad": 0.02},
            "consensus": {"trusted": 10},
            "stereo": {"used": True, "fill_median": 0.7},
            "surface": {"extent_mm": [80.4, 50.2, 30.1], "unobserved_area_fraction": 0.01,
                        "support_vertex_fraction": {"unobserved": 0.0, "silhouette": 0.4, "stereo": 0.6}},
            "files": records, "export_checks": {"ok": True},
            "limits": ["Scale inherits the phone depth sensor's calibration."],
            "timings_s": {},
        }
        (out / "report.json").write_text(json.dumps(report), encoding="utf-8")
        progress(1.0, "Model ready")
        return report

    monkeypatch.setattr(module, "reconstruct", reconstruct)
    return state


@pytest.fixture
def scan(prepared, monkeypatch, pipeline):
    """A job whose ingest/segmentation are stand-ins, so only the CPU publication and the
    (fake) model really run. Returns (store, root, job id, worker, ingest/segmentation calls)."""
    store, root, ctx = prepared
    calls = []

    def run(context):
        calls.append(context.provenance.name)

    monkeypatch.setattr(M("handheld.stages"), "resolve", lambda name, job: run)
    return store, root, ctx.job["id"], M("jobs").Worker(store, start=False), calls


def model_dir(root, job):
    return root / job["model"]["report"].rpartition("/")[0]


def test_stage_list_new_jobs_have_a_model_stored_jobs_keep_two(tmp_path):
    jobs = M("jobs")
    stages_for, operations_for = jobs.stages_for, jobs.operations_for
    store = jobs.JobStore(tmp_path)
    job = store.create("scan", "handheld")
    assert job["reconstruction"] == {"enabled": True, "segment": "focus"}
    assert [s[0] for s in stages_for(job)] == ["ingest", "segmentation", "reconstruction"]
    assert sum(s[1] for s in stages_for(job)) == pytest.approx(1.0)
    operations = operations_for(job)
    assert [o[0] for o in operations][-1] == "reconstruction" and operations[-1][3:] == (0.5, 0.5)
    assert operations[2][3] + operations[2][4] == pytest.approx(0.5)
    stored = {k: v for k, v in job.items() if k != "reconstruction"}
    for old in (stored, {**job, "reconstruction": {"enabled": False, "segment": "focus"}}):
        assert [s[0] for s in stages_for(old)] == ["ingest", "segmentation"]
        assert [o[0] for o in operations_for(old)] == ["ingest", "segmentation", "observations"]
        assert operations_for(old)[-1][3] + operations_for(old)[-1][4] == pytest.approx(1.0)


def test_code_fingerprint_covers_the_reconstruction_package():
    roots = p.code_roots(M("handheld.recon.stage").st_reconstruct)[0]
    names = {f.relative_to(p.PACKAGE_DIR).as_posix() for f in p.code_closure(roots)}
    for module in ("pipeline", "sfm", "mvs", "hull", "volume", "export", "color", "dataset", "stage"):
        assert f"handheld/recon/{module}.py" in names


def test_publish_pointer_last_prunes_work_and_reuses_identical_revision(scan, pipeline, monkeypatch):
    store, root, job_id, worker, calls = scan
    recon = M("handheld.recon.stage")
    pointer_writes = []
    original = recon.atomic_json

    def watched(path, value):
        if Path(path).name == "current.json":
            target = Path(path).parent / value["revision"]
            pointer_writes.append(((target / "report.json").is_file(),
                                   list(Path(path).parent.glob(".building-*"))))
        return original(path, value)

    monkeypatch.setattr(recon, "atomic_json", watched)
    worker._process(job_id)
    job = store.get(job_id)
    assert job["status"] == "done" and job["stage_text"] == "3D model and segmented scan data ready"
    assert job["result"] == obs_module.result_from_current(root)
    assert pointer_writes == [(True, [])]
    model = job["model"]
    pointer = json.loads((root / "reconstruction/current.json").read_text())
    assert pointer == {"revision": model["revision"], "dataset_revision": job["result"]["revision"],
                       "segment": "focus"}
    assert model["status"] == "ready" and model["segment"] == "focus"
    assert model["report"] == f"reconstruction/{model['revision']}/report.json"
    assert model["files"] == {n: f"reconstruction/{model['revision']}/{n}" for n in {**FILES, **EVIDENCE}}
    assert model["summary"] == {
        "extent_mm": [80.4, 50.2, 30.1], "frames_registered": 12, "frames_trusted": 10,
        "scale": {"metres_per_unit": 0.01, "relative_mad": 0.02}, "stereo_fill": 0.7,
        "support": {"unobserved": 0.0, "silhouette": 0.4, "stereo": 0.6}, "unobserved_fraction": 0.01}
    folder = model_dir(root, job)
    kept = sorted(f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file())
    assert [f for f in kept if f.startswith(("sfm/", "mvs/"))] == ["mvs/colmap.log", "sfm/colmap.log", "sfm/sfm.npz"]
    assert {"preview.jpg", "report.json", *FILES} <= set(kept)
    assert job["progress"] == 1.0 and "reconstruction" in job["timings"]
    record = p.StageProvenance(type("C", (), {"job_dir": root, "job": job})(), "reconstruction", recon.st_reconstruct)
    assert record.valid()

    # Same dataset, settings and code: the folder is reused, never rewritten or recomputed.
    stamp = (folder / "report.json").stat().st_mtime_ns
    store.request_model(job_id)
    assert store.get(job_id)["model"] is None and not (root / "reconstruction/current.json").exists()
    worker._process(job_id)
    job = store.get(job_id)
    assert pipeline["calls"] == ["focus"] and calls == ["ingest", "segmentation"]
    assert job["model"]["revision"] == model["revision"]
    assert (folder / "report.json").stat().st_mtime_ns == stamp
    # A plain rerun with everything valid skips the stage and restores the block.
    worker._process(job_id)
    assert pipeline["calls"] == ["focus"] and store.get(job_id)["model"] == job["model"]


def test_refusal_keeps_what_explains_it(scan, pipeline):
    """The staging folder goes; the logs, the solved cameras and the pose solve's diagnosis stay."""
    store, root, job_id, worker, _ = scan
    error = M("handheld.recon.errors").NotReconstructable("too few views connect (2 of 40)")

    def fail(cancel):
        staging, = (root / "reconstruction").glob(".building-*")
        for name, data in {"sfm/colmap.log": b"mapper log", "sfm/diagnosis.json": b"{}", "sfm/scene/sfm.npz": b"poses",
                           "sfm/database.db": b"large", "sfm/images/f_000000.jpg": b"image"}.items():
            (staging / name).parent.mkdir(parents=True, exist_ok=True)
            (staging / name).write_bytes(data)
        raise error

    pipeline["fail"] = fail
    worker._process(job_id)
    assert store.get(job_id)["model"] == {"status": "unavailable", "reason": str(error)}
    assert list((root / "reconstruction").iterdir()) == []
    kept = root / "diagnostics/reconstruction"
    assert sorted(p.relative_to(kept).as_posix() for p in kept.rglob("*") if p.is_file()) == [
        "refusal.json", "sfm/colmap.log", "sfm/diagnosis.json", "sfm/scene/sfm.npz"]
    record = json.loads((kept / "refusal.json").read_text())
    assert record["reason"] == str(error) and record["segment"] == "focus"
    # A later attempt replaces the record instead of piling up.
    store.request_model(job_id)
    worker._process(job_id, only="reconstruction")
    assert len(list(kept.rglob("refusal.json"))) == 1


def test_database_summary_tells_no_detail_from_no_overlap(tmp_path):
    import sqlite3

    sfm = M("handheld.recon.sfm")

    def database(name, features, pairs):
        path = tmp_path / name
        con = sqlite3.connect(path)
        con.execute("create table images (image_id integer primary key, name text)")
        con.execute("create table keypoints (image_id integer primary key, rows integer)")
        con.execute("create table two_view_geometries (pair_id integer primary key, rows integer)")
        for k, count in enumerate(features, start=1):
            con.execute("insert into images values (?, ?)", (k, f"f_{k:06d}.jpg"))
            con.execute("insert into keypoints values (?, ?)", (k, count))
        for (a, b), inliers in pairs.items():
            con.execute("insert into two_view_geometries values (?, ?)", (a * 2147483647 + b, inliers))
        con.commit()
        con.close()
        return path

    plain = sfm.database_summary(database("plain.db", [0, 2, 1, 3, 0, 200], {(5, 6): 4}))
    assert plain["images"] == 6 and plain["images_without_features"] == 2 and plain["pairs_connected"] == 0
    assert plain["components"] == {"count": 6, "largest": [1, 1, 1, 1, 1], "single_images": 6}
    assert "almost no surface detail" in sfm.explain_refusal(plain)
    fast = sfm.database_summary(database("fast.db", [400] * 6, {(1, 2): 90, (2, 3): 3, (3, 4): 5, (4, 5): 80, (5, 6): 2}))
    assert fast["components"]["largest"][:2] == [2, 2] and fast["consecutive_pairs_connected"] == 2
    assert "consecutive views" in sfm.explain_refusal(fast)
    joined = sfm.database_summary(database("joined.db", [400] * 4, {(1, 2): 90, (2, 3): 70, (3, 4): 60, (1, 4): 30}))
    assert joined["components"]["count"] == 1 and sfm.explain_refusal(joined) == ""
    assert sfm.database_summary(tmp_path / "missing.db") is None and sfm.explain_refusal(None) == ""


@pytest.mark.parametrize("victim", ["model.glb", "registration.npz", "surface_object.ply", "report.json"])
def test_modified_revision_is_refused_not_reused(scan, victim):
    """Deliverables, the evidence behind them and the report itself: none may change in place."""
    store, root, job_id, worker, _ = scan
    worker._process(job_id)
    folder = model_dir(root, store.get(job_id))
    if victim == "report.json":
        report = json.loads((folder / victim).read_text())
        report["scale"]["metres_per_unit"] = 0.02
        (folder / victim).write_text(json.dumps(report), encoding="utf-8")
    else:
        (folder / victim).write_bytes(b"tampered")
    store.request_model(job_id)
    worker._process(job_id)
    job = store.get(job_id)
    assert job["status"] == "failed" and "modified" in job["error"] and job["model"] is None


@pytest.mark.parametrize("message", ["The camera poses could not be solved: too few views connect (2 of 40)",
                                     "Only 12 of 40 views agree on the object's outline"])
def test_unavailable_model_keeps_dataset_and_ends_done(scan, pipeline, message):
    store, root, job_id, worker, _ = scan
    error = M("handheld.recon.errors").NotReconstructable(message)

    def fail(cancel):
        raise error

    pipeline["fail"] = fail
    worker._process(job_id)
    job = store.get(job_id)
    assert job["status"] == "done" and job["error"] is None
    assert job["result"] == obs_module.result_from_current(root)
    assert job["model"] == {"status": "unavailable", "reason": str(error)}
    assert f"No 3D model: {error}" in job["warnings"]
    assert job["stage_text"] == "Segmented scan data ready; no 3D model"
    assert not (root / "stages/reconstruction.done").exists()
    assert not (root / "reconstruction/current.json").exists()
    assert list((root / "reconstruction").iterdir()) == []


@pytest.mark.parametrize("kind", ["tool", "value"])
def test_a_software_failure_fails_the_job_but_keeps_the_dataset(scan, pipeline, kind):
    """Only outcomes of the capture are "no model"; a crashing tool or a bug is a failure. The
    dataset was published before the model stage and stays available either way."""
    store, root, job_id, worker, _ = scan
    error = M("tools").ToolError("colmap.exe failed (exit 1)") if kind == "tool" else ValueError("bad array shape")

    def fail(cancel):
        raise error

    pipeline["fail"] = fail
    worker._process(job_id)
    job = store.get(job_id)
    assert job["status"] == "failed" and str(error) in job["error"] and job["model"] is None
    assert job["result"] == obs_module.result_from_current(root)
    assert (root / "prepared/current.json").exists()
    assert not (root / "stages/reconstruction.done").exists()
    assert list((root / "reconstruction").iterdir()) == []


def test_missing_dataset_is_an_unavailable_model(scan, pipeline):
    store, root, job_id, worker, _ = scan
    worker._process(job_id)
    (root / "prepared/current.json").unlink()
    store.request_model(job_id)
    worker._process(job_id, only="reconstruction")
    job = store.get(job_id)
    assert job["status"] == "done" and job["model"]["status"] == "unavailable"
    assert "No published observation dataset" in job["model"]["reason"]


def test_cancellation_during_reconstruction(scan, pipeline):
    store, root, job_id, worker, _ = scan

    def cancel(event):
        event.set()
        raise M("tools").Cancelled()

    pipeline["fail"] = cancel
    worker._process(job_id)
    job = store.get(job_id)
    assert job["status"] == "cancelled" and job["model"] is None
    assert job["result"] == obs_module.result_from_current(root)      # the finished dataset stays
    assert not (root / "stages/reconstruction.done").exists()
    assert list((root / "reconstruction").iterdir()) == []
    # Retry resumes: earlier stages stay valid and only the model is built.
    pipeline["fail"] = None
    store.update(job_id, {"status": "queued"})
    worker._process(job_id)
    assert store.get(job_id)["model"]["status"] == "ready"


def test_segmentation_rerun_invalidates_the_model(scan):
    store, root, job_id, worker, _ = scan
    worker._process(job_id)
    folder = model_dir(root, store.get(job_id))
    M("handheld.stages").invalidate(store, job_id, "corrections")
    job = store.get(job_id)
    assert job["model"] is None and job["result"] is None
    assert not (root / "reconstruction/current.json").exists()
    assert not (root / "stages/reconstruction.done").exists()
    assert not (root / "stages/segmentation.done").exists()
    assert (folder / "report.json").is_file()  # revisions are retained


def test_post_reconstruct_other_segment_without_rerunning_segmentation(scan, pipeline, api, monkeypatch):
    store, root, job_id, worker, calls = scan
    client, module = api
    monkeypatch.setattr(module, "store", store)
    url = f"/api/jobs/{job_id}"
    assert client.get(url + "/model").status_code == 404
    worker._process(job_id)
    first = store.get(job_id)["model"]
    assert client.post(url + "/reconstruct", json={"segment": "hand"}).status_code == 400
    store.update(job_id, {"status": "running"})
    assert client.post(url + "/reconstruct", json={}).status_code == 409
    store.update(job_id, {"status": "done"})
    response = client.post(url + "/reconstruct", json={"segment": "occluder"})
    assert response.status_code == 200 and response.json()["segment"] == "occluder"
    job = store.get(job_id)
    assert job["reconstruction"] == {"enabled": True, "segment": "occluder"} and job["model"] is None
    assert (root / "stages/segmentation.done").exists() and (root / "stages/observations.done").exists()
    worker._process(job_id)
    second = store.get(job_id)["model"]
    assert calls == ["ingest", "segmentation"] and pipeline["calls"] == ["focus", "occluder"]
    assert second["segment"] == "occluder" and second["revision"] != first["revision"]
    assert (root / first["report"]).is_file() and (root / second["report"]).is_file()
    body = client.get(url + "/model").json()
    assert body["model"] == second and body["report"]["segment"] == "occluder"
    # A body is optional: the stored choice is kept.
    assert client.post(url + "/reconstruct").json()["segment"] == "occluder"


def test_model_file_downloads_are_listed_hash_checked_and_contained(scan, api, monkeypatch):
    store, root, job_id, worker, _ = scan
    client, module = api
    monkeypatch.setattr(module, "store", store)
    worker._process(job_id)
    base = f"/api/jobs/{job_id}/model/files/"
    response = client.get(base + "model.glb")
    assert response.status_code == 200 and response.content == FILES["model.glb"]
    assert response.headers["content-type"] == "model/gltf-binary"
    assert client.get(base + "model.stl").headers["content-type"] == "model/stl"
    assert client.get(base + "thumbnail.jpg").headers["content-type"] == "image/jpeg"
    assert "attachment" in client.get(base + "model.ply?download=1").headers["content-disposition"]
    for name in ("report.json", "colmap.log", "sfm.npz", "..%2F..%2Fjob.json", "%2E%2E%5Cjob.json"):
        assert client.get(base + name).status_code == 404, name
    model_dir(root, store.get(job_id)).joinpath("model.stl").write_bytes(b"solid-in-cm")
    assert client.get(base + "model.stl").status_code == 409
    store.update(job_id, {"model": {"status": "unavailable", "reason": "Too few views"}})
    response = client.get(f"/api/jobs/{job_id}/model")
    assert response.status_code == 404 and "Too few views" in response.json()["detail"]


def test_cli_reconstruct_matches_worker_publication(scan, pipeline, monkeypatch, capsys):
    store, root, job_id, worker, calls = scan
    store.mutate(job_id, lambda job: job.pop("reconstruction"))  # a job stored before the stage
    worker._process(job_id)
    assert "model" not in store.get(job_id) and pipeline["calls"] == []
    monkeypatch.setattr(sys, "argv", ["cli", "reconstruct", job_id, "--jobs-dir", str(store.root)])
    M("cli").main()
    out = capsys.readouterr().out
    assert "100.0% 3D model and segmented scan data ready" in out  # polled progress lines
    assert "done 3D model and segmented scan data ready" in out
    job = store.get(job_id)
    assert job["model"]["status"] == "ready" and job["reconstruction"]["segment"] == "focus"
    assert (root / "stages/reconstruction.done").exists()
    # The worker sees the same revision as current and skips the stage.
    worker._process(job_id)
    assert pipeline["calls"] == ["focus"] and store.get(job_id)["model"] == job["model"]
    assert calls == ["ingest", "segmentation"]
    monkeypatch.setattr(sys, "argv", ["cli", "reconstruct", job_id, "--segment", "background",
                                      "--jobs-dir", str(store.root)])
    M("cli").main()
    assert store.get(job_id)["model"]["segment"] == "background" and pipeline["calls"] == ["focus", "background"]


def test_cli_reconstruct_refuses_unfinished_scan(scan, monkeypatch, capsys):
    store, root, job_id, worker, _ = scan
    store.update(job_id, {"status": "failed"})
    monkeypatch.setattr(sys, "argv", ["cli", "reconstruct", job_id, "--jobs-dir", str(store.root)])
    with pytest.raises(SystemExit):
        M("cli").main()
    assert "not ready" in capsys.readouterr().err


def test_web_quality_line():
    import subprocess

    source = (Path(__file__).parents[2] / "web/app.js").read_text(encoding="utf-8")
    source = source.rstrip().removesuffix("route();")
    script = """
const assert=require('node:assert/strict');
const document={getElementById(){return {};}};
const window={addEventListener(){}};
""" + source + """
assert.equal(modelQuality({extent_mm:[80.4,50.2,30.1],frames_registered:12,frames_trusted:10,
 scale:{relative_mad:0.02},support:{stereo:0.6}}),
 '80 × 50 × 30 mm · 10 of 12 registered views used · scale spread ±2.0 % · 60 % of the surface stereo-supported');
assert.equal(modelQuality({}),'');
assert.equal(modelQuality({support:{stereo:0.6,learned:0.25}}),
 '60 % of the surface stereo-supported · 25 % of the surface inferred with AffineGS');
"""
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "vendor/model-viewer.min.js" in (Path(__file__).parents[2] / "web/index.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("damage", ["seal deleted", "evidence edited", "file added", "report and seal edited apart"])
def test_a_published_revision_is_exactly_what_was_sealed(scan, damage):
    """Everything retained in a revision (also the solved cameras and logs) is in the inventory
    written before publication; a folder that differs from it, or has none, is not reused."""
    store, root, job_id, worker, _ = scan
    worker._process(job_id)
    folder = model_dir(root, store.get(job_id))
    seal = folder.parent / f"{folder.name}.seal.json"
    assert set(json.loads(seal.read_text())["files"]) >= {"report.json", "model.glb", "sfm/sfm.npz", "sfm/colmap.log"}
    if damage == "seal deleted":
        seal.unlink()
    elif damage == "evidence edited":
        (folder / "sfm/sfm.npz").write_bytes(b"other cameras")
    elif damage == "file added":
        (folder / "extra.bin").write_bytes(b"x")
    else:
        report = json.loads((folder / "report.json").read_text())
        report["limits"] = []
        (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
    store.request_model(job_id)
    worker._process(job_id)
    job = store.get(job_id)
    assert job["status"] == "failed" and job["model"] is None
    assert "modified" in job["error"] and not (root / "reconstruction/current.json").exists()
    assert job["result"] == obs_module.result_from_current(root)


def test_a_rebuilt_dataset_deselects_the_old_model(scan, pipeline):
    """Only the CPU publication reruns (same masks): the model of the previous dataset must not
    stay selected or be served while the new one is prepared."""
    store, root, job_id, worker, _ = scan
    recon = M("handheld.recon.stage")
    worker._process(job_id)
    first = store.get(job_id)["model"]
    assert first["status"] == "ready" and recon.model_from_current(root) == first
    pointer = json.loads((root / "reconstruction/current.json").read_text())
    (root / "reconstruction/current.json").write_text(json.dumps({**pointer, "dataset_revision": "f" * 16}))
    assert recon.model_from_current(root) is None           # a pointer to another dataset's model is stale
    (root / "reconstruction/current.json").write_text(json.dumps(pointer))
    (root / "stages/observations.done").unlink()
    seen = []
    current = M("handheld.observations")                    # the generation the worker will import
    original = current.st_observations

    @functools.wraps(original)                              # same tracked stage and code identity, only observed
    def watched(ctx):
        seen.append((store.get(job_id).get("model"), (root / "reconstruction/current.json").exists()))
        return original(ctx)

    current.st_observations = watched
    try:
        worker._process(job_id)
    finally:
        current.st_observations = original
    assert seen == [(None, False)]                          # deselected before the dataset was rebuilt
    assert store.get(job_id)["model"]["status"] == "ready"  # and selected again for the new dataset


def test_dataset_stays_readable_after_a_failed_model_stage(scan, pipeline, api, monkeypatch):
    store, root, job_id, worker, _ = scan
    client, module = api
    monkeypatch.setattr(module, "store", store)

    def fail(cancel):
        raise M("tools").ToolError("colmap.exe failed (exit 1)")

    pipeline["fail"] = fail
    worker._process(job_id)
    assert store.get(job_id)["status"] == "failed"
    response = client.get(f"/api/jobs/{job_id}/dataset")
    assert response.status_code == 200 and response.json()["revision"] == store.get(job_id)["result"]["revision"]
    # While segmentation is being redone there is no dataset to serve.
    store.reset_from(job_id, "segmentation")
    obs_module.clear_selection(root)
    store.update(job_id, {"status": "running", "result": None})
    assert client.get(f"/api/jobs/{job_id}/dataset").status_code == 409


def test_a_dataset_that_cannot_be_read_fails_the_job_only_a_missing_one_is_no_model(scan, pipeline):
    """Nothing published is an outcome of the capture; a published dataset with a broken or
    unsupported manifest is a fault and must not be reported as "no model"."""
    store, root, job_id, worker, _ = scan
    worker._process(job_id)
    pointer = json.loads((root / "prepared/current.json").read_text())
    manifest = root / "prepared" / pointer["revision"] / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["schema"] = "something-newer"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    store.request_model(job_id)
    worker._process(job_id, only="reconstruction")
    job = store.get(job_id)
    assert job["status"] == "failed" and "Unsupported observation schema" in job["error"] and job["model"] is None


def test_deleting_the_seal_invalidates_the_finished_stage(scan):
    """The seal is an output of the stage: without it a plain rerun does not skip the stage as
    valid, and the unsealed folder is refused instead of being served again."""
    store, root, job_id, worker, _ = scan
    worker._process(job_id)
    folder = model_dir(root, store.get(job_id))
    (folder.parent / f"{folder.name}.seal.json").unlink()
    worker._process(job_id)
    job = store.get(job_id)
    assert job["status"] == "failed" and "no seal" in job["error"] and job["model"] is None
