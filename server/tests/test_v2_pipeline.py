"""v2 boundaries: no reconstruction, truthful coordinates, revision-bound reviewed data."""

import hashlib
import json
import queue
import threading
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import pytest
from scanforge_server.jobs import JobStore, Worker, stages_for
from scanforge_server.handheld import adapter, stages, review, provenance as p
from scanforge_server.runtime import Context


def test_only_three_active_stages_and_legacy_routes_are_read_only(tmp_path):
    store = JobStore(tmp_path)
    job = store.create("scan", "handheld")
    assert [s[0] for s in stages_for(job)] == ["ingest", "segmentation", "review"]
    assert all(
        "poses" not in name and "export" not in name for name in stages.STAGE_FUNCS
    )
    for kind in ["photos", "video", "native", "lab"]:
        with pytest.raises(ValueError):
            store.create("no", kind)
    for old in (
        {"input_type": "handheld", "hh_route": "bundlesdf"},
        {"input_type": "handheld"},
        {"input_type": "photos"},
    ):
        assert not stages.is_active(old)
        assert stages_for(old) == []


def test_legacy_store_and_worker_do_not_change_any_bytes(tmp_path, monkeypatch):
    store = JobStore(tmp_path)
    root = tmp_path / "old"
    (root / "stages").mkdir(parents=True)
    job = {
        "id": "old",
        "input_type": "handheld",
        "hh_route": "bundlesdf",
        "status": "queued",
        "created": 1,
    }
    p.atomic_json(root / "job.json", job)
    (root / "stages/bundlesdf.done").write_bytes(b"original")
    before = {
        f.relative_to(root).as_posix(): f.read_bytes()
        for f in root.rglob("*")
        if f.is_file()
    }
    monkeypatch.setattr(Worker, "_loop", lambda self: None)
    worker = Worker(store)
    assert worker.enqueue("old") is False
    worker.resume_pending()
    worker._process("old")
    for action in [
        lambda: store.update("old", {"status": "running"}),
        lambda: store.reset_from("old", "ingest"),
        lambda: store.delete("old"),
        lambda: worker.cancel("old"),
    ]:
        with pytest.raises(ValueError):
            action()
    assert before == {
        f.relative_to(root).as_posix(): f.read_bytes()
        for f in root.rglob("*")
        if f.is_file()
    }


def test_points_use_own_k_pixel_centres_and_preserve_labels():
    depth = {
        "depth": np.array([[1, 2], [0, np.nan]], np.float32),
        "K": np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]]),
    }
    xyz, xy, labels = review.camera_points(depth, np.array([[1, 2], [0, 3]], np.uint8))
    np.testing.assert_allclose(xyz, [[-0.25, -0.25, 1], [0.5, -0.5, 2]])
    np.testing.assert_array_equal(xy, [[0, 0], [1, 0]])
    assert labels.tolist() == [1, 2]
    assert review.camera_points(depth, None)[2].tolist() == [255, 255]


def test_bad_calibration_is_not_replaced_by_guessed_rays():
    with pytest.raises(ValueError):
        review.camera_points({"depth": np.ones((2, 2)), "K": np.zeros((3, 3))}, None)


def test_v2_frame_selection_keeps_rgb_without_depth_and_has_no_tracking_rate_gate():
    cfg = SimpleNamespace(hh_track_hard_cap=3, hh_max_pose_frames=2)
    fs = [{"id": i, "t": float(i), "depth": None} for i in range(5)]
    rows, budget = adapter.select_route_frames(fs, 1, cfg)
    assert len(rows) == 5 and sum(r["use"]["track"] for r in rows) == 3
    assert rows[1]["use"]["track"] and rows[1]["use"]["pose"]
    assert not any(r["use"]["dense"] for r in rows)
    assert budget["route"] == "v2"


@pytest.fixture
def prepared(tmp_path):
    store = JobStore(tmp_path / "jobs")
    job = store.create("scan", "handheld")
    root = store.dir(job["id"])
    for sub in [
        "hh/depth",
        "hh/track",
        "images",
        "hh/masks/0123456789abcdef/labels_track",
        "stages",
        "bundle",
    ]:
        (root / sub).mkdir(parents=True, exist_ok=True)
    cam = {
        "width": 4,
        "height": 4,
        "K": [4, 0, 1.5, 0, 4, 1.5, 0, 0, 1],
        "model": "PINHOLE",
        "image_revision": "image1",
    }
    frames = [
        {
            "id": 0,
            "t": 1.0,
            "t_rgb": 1.0,
            "phase": "scan",
            "K": [1] * 9,
            "use": {"track": True, "pose": False},
            "arkit_camera_to_world": np.eye(4).ravel().tolist(),
            "arkit_tracking": "normal",
        },
        {"id": 1, "t": 2.0, "use": {"track": False, "pose": False}},
    ]
    p.atomic_json(
        root / "hh/frames.json", {"image_revision": "image1", "frames": frames}
    )
    p.atomic_json(root / "hh/camera.json", cam)
    p.atomic_json(root / "hh/spaces.json", {"image_revision": "image1"})
    p.atomic_json(
        root / "hh/ingest.json",
        {
            "recording_root": "bundle",
            "recording_sha256": {"calibration.json": "original"},
        },
    )
    mask = root / "hh/masks/0123456789abcdef"
    cv2.imwrite(str(mask / "labels_track/f_000000.png"), np.ones((4, 4), np.uint8))
    p.atomic_json(
        mask / "report.json",
        {
            "status": "ok",
            "frames": [{"id": 0, "identity_status": "tracking", "excluded": False}],
        },
    )
    p.atomic_json(root / "hh/masks/current.json", {"revision": mask.name})
    cv2.imwrite(str(root / "hh/track/f_000000.jpg"), np.full((4, 4, 3), 128, np.uint8))
    np.savez_compressed(
        root / "hh/depth/f_000000.npz",
        depth=np.ones((2, 2), np.float32),
        K=np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]]),
    )
    job = store.update(
        job["id"],
        {
            "review_approval": {"gate": "review", "mask_revision": mask.name},
            "status": "review",
        },
    )
    ctx = Context(
        root,
        job,
        threading.Event(),
        lambda *a: None,
        lambda changes: store.update(job["id"], changes),
    )
    ctx.provenance = p.StageProvenance(ctx, "review", review.st_review)
    return store, root, ctx


def test_review_output_has_explicit_camera_frames_no_invented_object_poses(prepared):
    store, root, ctx = prepared
    review.st_review(ctx)
    ctx.provenance.publish()
    selected = json.loads((root / "prepared/current.json").read_text())
    manifest = json.loads(
        (root / "prepared" / selected["revision"] / "manifest.json").read_text()
    )
    assert (
        manifest["object_poses"] == "unresolved"
        and manifest["coordinate_frame"] == "each_frame_camera"
    )
    first, last = manifest["frames"]
    assert (
        first["object_pose"] is None
        and first["camera_to_world_arkit"]["source"] == "recorded_arkit"
    )
    assert first["capture_metadata"]["phase"] == "scan"
    assert first["labels_working"] is None and first["labels_tracking"] is not None
    assert last["points"] is None and last["support"] == "no_depth"
    with np.load(root / first["points"]["path"]) as cloud:
        np.testing.assert_allclose(cloud["points_camera_m"][0], [-0.25, -0.25, 1])
        assert cloud["labels"].tolist() == [1, 1, 1, 1]
        assert cloud["usable_object"].all()
    for frame in manifest["frames"]:
        for key in [
            "rgb_working",
            "rgb_tracking",
            "labels_working",
            "labels_tracking",
            "depth",
            "points",
        ]:
            if frame[key]:
                assert p.sha256(root / frame[key]["path"]) == frame[key]["sha256"]
    assert p.StageProvenance(ctx, "review", review.st_review).valid()


def test_stale_approval_cannot_publish_a_dataset(prepared):
    _, root, ctx = prepared
    ctx.job["review_approval"]["mask_revision"] = "fedcba9876543210"
    with pytest.raises(Exception, match="approval"):
        review.st_review(ctx)
    assert not (root / "prepared/current.json").exists()


def test_reopen_invalidation_preserves_immutable_dataset(prepared):
    store, root, ctx = prepared
    review.st_review(ctx)
    ctx.provenance.publish()
    selected = json.loads((root / "prepared/current.json").read_text())
    target = root / "prepared" / selected["revision"] / "manifest.json"
    before = target.read_bytes()
    stages.invalidate(store, ctx.job["id"], "review")
    assert not (root / "prepared/current.json").exists()
    assert (
        store.get(ctx.job["id"])["review_approval"] is None
        and store.get(ctx.job["id"])["result"] is None
    )
    assert target.read_bytes() == before


def test_worker_runs_only_three_stages_and_manual_review_then_preparation(
    prepared, monkeypatch
):
    store, root, ctx = prepared
    calls = []
    worker = object.__new__(Worker)
    worker.store = store
    worker.cancel_events = {}
    for name in ["ingest", "segmentation"]:
        p.atomic_json(root / "stages" / f"{name}.done", {})
    original = stages.resolve

    def resolve(name, job):
        if name == "review":
            return original(name, job)

        def execute(ctx):
            calls.append(name)

        return execute

    monkeypatch.setattr(stages, "resolve", resolve)
    worker._process(ctx.job["id"])
    assert calls == ["ingest", "segmentation"]
    assert store.get(ctx.job["id"])["status"] == "done"
    assert (root / "prepared/current.json").is_file()


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("SCANFORGE_INSPECTOR_ONLY", "1")
    from scanforge_server import app as a
    from fastapi.testclient import TestClient

    monkeypatch.setattr(a, "store", JobStore(tmp_path / "jobs"))
    monkeypatch.setattr(a, "INSPECTOR_ONLY", False)
    monkeypatch.setattr(a, "_authorised", lambda request: True)

    class WorkerStub:
        def enqueue(self, job_id):
            return True

        def cancel(self, job_id):
            pass

    monkeypatch.setattr(a, "worker", WorkerStub())
    return TestClient(a.app, base_url="https://testserver"), a


def test_api_accepts_only_handheld_and_removed_endpoints_are_gone(api):
    client, a = api
    job = client.post("/api/jobs", json={"name": "v2", "input_type": "handheld"}).json()
    assert job["pipeline_version"] == 2
    for kind in ["photos", "native", "lab", "video"]:
        assert client.post("/api/jobs", json={"input_type": kind}).status_code == 400
    assert [
        s["name"] for s in client.get("/api/jobs/" + job["id"]).json()["stages"]
    ] == ["ingest", "segmentation", "review"]
    for action in ["orient", "component", "scale"]:
        assert (
            client.post(f"/api/jobs/{job['id']}/{action}", json={}).status_code == 404
        )
    assert client.post("/api/reference/captures", json={}).status_code == 404


@pytest.mark.parametrize(
    "endpoint",
    ["start", "retry", "cancel", "review", "files", "orient", "scale", "component"],
)
def test_legacy_api_mutations_are_rejected_and_reads_work(api, endpoint):
    client, a = api
    root = a.store.root / "old"
    root.mkdir()
    job = {
        "id": "old",
        "name": "old",
        "input_type": "handheld",
        "hh_route": "bundlesdf",
        "status": "done",
        "created": 0,
        "files": {},
    }
    p.atomic_json(root / "job.json", job)
    before = (root / "job.json").read_bytes()
    assert client.get("/api/jobs/old").json()["read_only"] is True
    assert client.post("/api/jobs/old/" + endpoint, json={}).status_code == 409
    assert (root / "job.json").read_bytes() == before


def test_manual_review_can_requeue_before_worker_releases_current(tmp_path):
    store = JobStore(tmp_path)
    job = store.create("scan", "handheld")
    store.update(job["id"], {"status": "review"})
    worker = object.__new__(Worker)
    worker.store, worker.current = store, job["id"]
    worker.queue, worker._queued, worker._lock = queue.Queue(), set(), threading.Lock()
    assert worker.enqueue(job["id"]) is True
    assert worker.queue.get_nowait() == job["id"]


def test_dataset_api_rejects_stale_selection_and_limits_file_access(
    prepared, api, monkeypatch
):
    store, root, ctx = prepared
    client, module = api
    monkeypatch.setattr(module, "store", store)
    review.st_review(ctx)
    store.update(ctx.job["id"], {"status": "done"})
    url = "/api/jobs/" + ctx.job["id"] + "/dataset"
    manifest = client.get(url).json()
    assert manifest["object_poses"] == "unresolved"
    path = manifest["frames"][0]["points"]["path"]
    assert client.get(url + "/files/" + path).status_code == 200
    assert client.get(url + "/files/job.json").status_code == 404
    p.atomic_json(root / "hh/masks/current.json", {"revision": "fedcba9876543210"})
    assert client.get(url).status_code == 409


def test_ingest_and_segmentation_code_do_not_import_retired_estimators():
    from scanforge_server.handheld.ingest import st_ingest
    from scanforge_server.handheld.masks import st_masks

    for fn in (st_ingest, st_masks):
        names = {
            f.relative_to(p.PACKAGE_DIR).as_posix()
            for f in p.code_closure(p.code_roots(fn)[0])
        }
        assert not any(
            "bundlesdf" in n or n.endswith("/orient.py") or n.endswith("/export.py")
            for n in names
        )


def test_handheld_upload_is_resumable_checked_and_direct_job_link_works(api):
    client, module = api
    job = client.post("/api/jobs", json={"input_type": "handheld"}).json()
    data = b"handheld-recording-placeholder"
    fingerprint = hashlib.sha256(data + data + f"|{len(data)}".encode()).hexdigest()
    url = "/api/jobs/" + job["id"]
    registration = {
        "name": "recording.zip",
        "size": len(data),
        "fingerprint": fingerprint,
    }
    file = client.post(url + "/files", json=registration).json()
    path = url + "/files/" + file["file_id"]
    headers = {
        "Content-Type": "application/octet-stream",
        "X-Chunk-SHA256": hashlib.sha256(data).hexdigest(),
    }
    assert (
        client.put(
            path + "?offset=0",
            content=data,
            headers={**headers, "X-Chunk-SHA256": "0" * 64},
        ).status_code
        == 400
    )
    assert client.put(path + "?offset=0", content=data, headers=headers).json()[
        "received"
    ] == len(data)
    assert client.post(url + "/files", json=registration).json()["received"] == len(
        data
    )
    assert client.put(path + "?offset=0", content=data, headers=headers).json()[
        "received"
    ] == len(data)
    assert client.post(path + "/complete").status_code == 200
    assert (
        module.store.get(job["id"])["files"][file["file_id"]]["sha256"]
        == hashlib.sha256(data).hexdigest()
    )
    assert client.get("/job/" + job["id"]).status_code == 200


@pytest.mark.parametrize("automatic", [False, True])
def test_review_is_manual_by_default_and_explicit_automation_is_labelled(
    prepared, monkeypatch, automatic
):
    from scanforge_server import jobs

    store, root, ctx = prepared
    store.update(ctx.job["id"], {"review_approval": None})
    monkeypatch.setattr(
        Worker._process.__globals__["settings"], "handheld_auto_review", automatic
    )
    resolve = stages.resolve

    def only_review(name, job):
        if name == "review":
            return resolve(name, job)
        return lambda context: None

    monkeypatch.setattr(stages, "resolve", only_review)
    worker = object.__new__(Worker)
    worker.store = store
    worker.cancel_events = {}
    worker._process(ctx.job["id"])
    job = store.get(ctx.job["id"])
    if automatic:
        assert job["status"] == "done" and job["review_approval"]["auto"] is True
        selected = json.loads((root / "prepared/current.json").read_text())
        manifest = json.loads(
            (root / "prepared" / selected["revision"] / "manifest.json").read_text()
        )
        assert manifest["approval"]["auto"] is True
    else:
        assert job["status"] == "review" and job["review_approval"] is None
        assert not (root / "prepared/current.json").exists()


def test_default_config_requires_manual_review(tmp_path):
    import os, subprocess, sys

    env = {k: v for k, v in os.environ.items() if k != "SCANFORGE_HH_AUTO_REVIEW"}
    env["SCANFORGE_HOME"] = str(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from scanforge_server.config import settings;print(settings.handheld_auto_review)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False"


def test_review_gate_name_is_part_of_approval(prepared):
    from scanforge_server.jobs import review_passes

    _, root, ctx = prepared
    assert review_passes(ctx.job, root)
    assert not review_passes(ctx.job, root, "review2")
    ctx.job["review_approval"]["gate"] = "other"
    assert not review_passes(ctx.job, root)


def test_cancelling_done_scan_does_not_hide_dataset(prepared, api, monkeypatch):
    store, root, ctx = prepared
    client, module = api
    monkeypatch.setattr(module, "store", store)
    review.st_review(ctx)
    store.update(ctx.job["id"], {"status": "done"})
    worker = object.__new__(Worker)
    worker.store = store
    worker.cancel_events = {}
    assert worker.cancel(ctx.job["id"]) is False
    assert store.get(ctx.job["id"])["status"] == "done"
    assert client.get("/api/jobs/" + ctx.job["id"] + "/dataset").status_code == 200


def test_dataset_files_reject_tampering_and_missing_spaces(prepared, api, monkeypatch):
    store, root, ctx = prepared
    client, module = api
    monkeypatch.setattr(module, "store", store)
    review.st_review(ctx)
    store.update(ctx.job["id"], {"status": "done"})
    url = "/api/jobs/" + ctx.job["id"] + "/dataset"
    manifest = client.get(url).json()
    path = manifest["frames"][0]["points"]["path"]
    (root / path).write_bytes(b"changed")
    assert client.get(url + "/files/" + path).status_code == 409
    selected = json.loads((root / "prepared/current.json").read_text())
    manifest["spaces"] = None
    p.atomic_json(root / "prepared" / selected["revision"] / "manifest.json", manifest)
    assert client.get(url + "/files/" + path).status_code == 409
