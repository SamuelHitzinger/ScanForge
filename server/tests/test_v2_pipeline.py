"""Automatic scan observations (ingest -> segmentation), without weaker target/occluder segmentation.
The model stage that follows them has its own tests in test_v2_reconstruction.py."""

import hashlib, json, queue, threading
from pathlib import Path
from types import SimpleNamespace
import cv2, numpy as np, pytest
from scanforge_server.jobs import JobStore, Worker, stages_for
from scanforge_server.handheld import adapter, stages, observations as obs, provenance as p
from scanforge_server.handheld.source_catalog import file_record
from scanforge_server.runtime import Context


@pytest.fixture
def prepared(tmp_path):
    store = JobStore(tmp_path / "jobs")
    job = store.create("scan", "handheld")
    root = store.dir(job["id"])
    for sub in ["hh/depth", "hh/track", "images", "hh/masks/0123456789abcdef/labels_track", "stages", "bundle"]:
        (root / sub).mkdir(parents=True, exist_ok=True)
    camera = {
        "width": 4,
        "height": 4,
        "K": [4, 0, 1.5, 0, 4, 1.5, 0, 0, 1],
        "model": "PINHOLE",
        "image_revision": "image1",
    }
    derived = [
        {
            "id": 0,
            "t": 1.0,
            "t_rgb": 1.0,
            "phase": "scan",
            "use": {"track": True, "pose": False},
            "depth": {"t": 0.97, "frame_id": 2},
        },
        {"id": 1, "t": 2.0, "use": {"track": False, "pose": False}},
    ]
    p.atomic_json(root / "hh/frames.json", {"image_revision": "image1", "frames": derived})
    p.atomic_json(root / "hh/camera.json", camera)
    p.atomic_json(root / "hh/spaces.json", {"image_revision": "image1"})
    p.atomic_json(
        root / "hh/ingest.json",
        {
            "recording_root": "bundle",
            "recording_sha256": {},
            "budget": {"policy": "bounded", "track": 1, "pose": 0},
            "warnings": ["Physical lens registration remains unvalidated"],
        },
    )
    mask = root / "hh/masks/0123456789abcdef"
    label = np.ones((4, 4), np.uint8)
    label[:2, 2:] = 2
    cv2.imwrite(str(mask / "labels_track/f_000000.png"), label)
    p.atomic_json(
        mask / "report.json",
        {"status": "ok", "frames": [{"id": 0, "identity_status": "tracking", "tracklet_id": 0, "excluded": False}]},
    )
    p.atomic_json(root / "hh/masks/current.json", {"revision": mask.name})
    cv2.imwrite(str(root / "hh/track/f_000000.jpg"), np.full((4, 4, 3), [10, 20, 30], np.uint8))
    np.savez_compressed(
        root / "hh/depth/f_000000.npz",
        depth=np.ones((2, 2), np.float32),
        K=np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]]),
        conf=np.array([[0, 1], [2, 1]], np.uint8),
        source_xy=np.array([[[7, 9], [8, 9]], [[7, 10], [8, 10]]], np.int32),
        t=0.97,
        dt_ms=-30.0,
        t_unc_ms=36.0,
    )
    prefix = b'{"t":0,"q":[0,0,0,1]}\n'
    motion = root / "bundle/motion.jsonl"
    motion.write_bytes(prefix + b"UNCOMMITTED_TAIL")
    motion_ref = file_record(root, motion, role="full_rate_motion", limit=len(prefix))
    video = root / "bundle/video.bin"
    video.write_bytes(b"native_encoded_video")
    video_ref = file_record(root, video, role="native_encoded_rgb")
    raw0 = {
        "id": 0,
        "t_rgb": 1.0,
        "t_depth": 0.8,
        "roi": [0, 0, 1, 1],
        "color": {"primaries": "P3"},
        "arkit_camera_to_world": np.eye(4).ravel().tolist(),
        "arkit_tracking": "normal",
    }
    source = [
        {
            "id": 0,
            "capture_metadata": raw0,
            "source_rgb": {"stream_path": video_ref["path"], "segment": 0, "segment_frame": 0, "pts_s": 1.0},
            "source_depth_callback": {"timestamp_s": 0.8},
        },
        {
            "id": 1,
            "capture_metadata": {"id": 1, "t_rgb": 2.0},
            "source_rgb": {"stream_path": video_ref["path"], "segment_frame": 1},
            "source_depth_callback": None,
        },
        {
            "id": 2,
            "capture_metadata": {"id": 2, "t_depth": 0.97, "chunk": 0, "chunk_frame": 0},
            "source_rgb": None,
            "source_depth_callback": {"chunk": 0, "chunk_frame": 0},
        },
        {
            "id": 3,
            "capture_metadata": {"id": 3, "callback_id": 3, "thermal": "nominal"},
            "source_rgb": None,
            "source_depth_callback": None,
        },
    ]
    p.atomic_json(
        root / "hh/source.json",
        {
            "version": 3,
            "capture": {
                "clock_domain": "host_uptime_s",
                "orientation": {"mirrored": False},
                "motion_format": {"direction": "reference_to_device"},
            },
            "source_streams": [motion_ref, video_ref],
            "motion": motion_ref,
            "source_row_count": 4,
            "frames": source,
        },
    )
    ctx = Context(root, job, threading.Event(), lambda *a: None, lambda changes: store.update(job["id"], changes))
    return store, root, ctx


def publish(prepared):
    store, root, ctx = prepared
    ctx.job = store.get(ctx.job["id"])
    ctx.provenance = p.StageProvenance(ctx, "observations", obs.st_observations)
    obs.st_observations(ctx)
    ctx.provenance.publish()
    store.update(ctx.job["id"], {"status": "done"})
    pointer = json.loads((root / "prepared/current.json").read_text())
    return json.loads((root / "prepared" / pointer["revision"] / "manifest.json").read_text())


def test_public_stages_and_previous_contract_is_read_only(tmp_path):
    store = JobStore(tmp_path)
    job = store.create("scan", "handheld")
    assert stages.is_active(job)
    assert job["pipeline_version"] == 3
    assert "auto_confirm" not in job and "review_approval" not in job
    assert [s[0] for s in stages_for(job)] == ["ingest", "segmentation", "reconstruction"]
    stored = {k: v for k, v in job.items() if k != "reconstruction"}
    assert [s[0] for s in stages_for(stored)] == ["ingest", "segmentation"]
    assert not stages.is_active({"input_type": "handheld", "hh_route": "v2", "pipeline_version": 2})


def test_automatic_output_preserves_raw_callbacks_color_depth_and_metadata(prepared):
    store, root, ctx = prepared
    manifest = publish(prepared)
    assert manifest["schema"] == obs.SCHEMA and manifest["publication"] == "automatic"
    assert manifest["human_review"] == "none" and "approval" not in manifest
    assert manifest["object_poses"] == "unresolved" and manifest["frame_count"] == 4
    row = manifest["frames"][0]
    assert row["capture_metadata"]["color"]["primaries"] == "P3"
    assert row["object_pose"] is None and row["scene_object_identities"] is None
    assert row["time"]["depth_minus_rgb_ms"] == pytest.approx(-30)
    assert row["time"]["callback_depth_s"] == 0.8 and row["time"]["associated_depth_s"] == 0.97
    assert row["capture_feedback"]["role"] == "capture_feedback_only"
    focus = next(s for s in row["segments"] if s["role"] == "focus")
    assert focus["tracklet_id"] == 0 and focus["selection_id"] == "focus:0"
    with np.load(root / row["points"]["path"]) as cloud:
        np.testing.assert_allclose(cloud["points_camera_m"][0], [-0.25, -0.25, 1])
        assert cloud["confidence"].tolist() == [0, 1, 2, 1]
        np.testing.assert_array_equal(cloud["source_depth_xy"][0], [7, 9])
        assert cloud["rgb_valid"].all()
        np.testing.assert_allclose(cloud["rgb_preview_u8"], [[30, 20, 10]] * 4, atol=2)
        assert set(cloud["labels"]) == {1, 2}
    assert manifest["frames"][2]["source_rgb"] is None
    assert manifest["frames"][2]["source_depth_callback"]["chunk"] == 0
    assert manifest["frames"][2]["availability"]["depth"] == "processed_for_other_rgb"
    assert manifest["frames"][2]["depth_consumed_by_rgb_frame_ids"] == [0]
    assert manifest["frames"][1]["availability"]["rgb"] == "decoded_not_selected"
    assert manifest["ingest_warnings"] == ["Physical lens registration remains unvalidated"]
    assert manifest["frames"][3]["capture_metadata"]["thermal"] == "nominal"
    assert manifest["frames"][1]["availability"]["segmentation"] == "not_segmented"
    assert manifest["segmentation_scope"]["other_object_discovery"] == "not_estimated"
    assert manifest["label_values"]["other_or_background"] == 0
    assert any(s["role"] == "occluder" and s["object_class"] == "unresolved" for s in row["segments"])
    assert p.StageProvenance(ctx, "observations", obs.st_observations).valid()


def test_flagged_segmentation_is_published_without_approval(prepared):
    _, root, _ = prepared
    directory = p.mask_directory(root)
    p.atomic_json(
        directory / "report.json",
        {"status": "needs_review", "frames": [{"id": 0, "identity_status": "uncertain", "tracklet_id": 0}]},
    )
    cv2.imwrite(str(directory / "labels_track/f_000000.png"), np.full((4, 4), 3, np.uint8))
    manifest = publish(prepared)
    assert manifest["segmentation_flags"]["report_status"] == "needs_review"
    assert manifest["frames"][0]["object_confident_machine"] is False
    with np.load(root / manifest["frames"][0]["points"]["path"]) as cloud:
        assert not cloud["focus_confident_machine"].any()
        assert set(cloud["labels"]) == {3}


def test_undecoded_source_rgb_is_not_reported_as_unselected(prepared):
    _, root, _ = prepared
    table = p._read(root / "hh/frames.json")
    table["frames"] = [row for row in table["frames"] if row["id"] != 1]
    p.atomic_json(root / "hh/frames.json", table)
    manifest = publish(prepared)
    assert manifest["frames"][1]["source_rgb"] is not None
    assert manifest["frames"][1]["availability"]["rgb"] == "decode_unavailable"


def test_frozen_coordinates_and_source_catalog_survive_later_mutation(prepared):
    _, root, _ = prepared
    manifest = publish(prepared)
    before = (root / manifest["spaces"]["path"]).read_bytes()
    p.atomic_json(root / "hh/spaces.json", {"newer": "metadata"})
    assert (root / manifest["spaces"]["path"]).read_bytes() == before
    assert (root / manifest["source_catalog"]["path"]).is_file()


def test_worker_two_stages_and_cpu_rebuild_do_not_rerun_gpu(prepared, monkeypatch):
    # API-isolation tests reload package modules. Patch the module the worker's
    # lazy import actually resolves, rather than a collection-time reference.
    import importlib

    runtime_obs = importlib.import_module("scanforge_server.handheld.observations")
    store, root, ctx = prepared
    # A job stored before the model stage existed: two stages, as before.
    store.mutate(ctx.job["id"], lambda job: job.pop("reconstruction"))
    calls = []

    def run(context):
        calls.append(context.provenance.name)

    monkeypatch.setattr(stages, "resolve", lambda name, job: run)
    worker = object.__new__(Worker)
    worker.store = store
    worker.cancel_events = {}
    worker._process(ctx.job["id"])
    assert store.get(ctx.job["id"])["status"] == "done"
    assert calls == ["ingest", "segmentation"]
    first = json.loads((root / "prepared/current.json").read_text())["revision"]
    original = runtime_obs.st_observations

    def updated(context):
        return original(context)

    updated.__provenance__ = {**original.__provenance__, "code_version": "new_cpu_publisher"}
    monkeypatch.setattr(runtime_obs, "st_observations", updated)
    worker._process(ctx.job["id"])
    second = json.loads((root / "prepared/current.json").read_text())["revision"]
    assert first != second and calls == ["ingest", "segmentation"]
    assert (root / "prepared" / first / "manifest.json").is_file()


def test_optional_corrections_invalidate_only_selection_not_old_dataset(prepared):
    store, root, ctx = prepared
    manifest = publish(prepared)
    original = (root / "prepared" / manifest["revision"] / "manifest.json").read_bytes()
    stages.invalidate(store, ctx.job["id"], "corrections")
    assert not (root / "prepared/current.json").exists()
    assert (root / "prepared" / manifest["revision"] / "manifest.json").read_bytes() == original


def test_dataset_api_prefixes_integrity_and_no_review_endpoint(prepared, api, monkeypatch):
    store, root, ctx = prepared
    client, module = api
    monkeypatch.setattr(module, "store", store)
    manifest = publish(prepared)
    url = "/api/jobs/" + ctx.job["id"]
    assert client.post(url + "/review", json={"action": "confirm"}).status_code == 404
    assert client.get(url + "/dataset").status_code == 200
    report = next(r for r in manifest["segmentation_artifacts"] if r["path"].endswith("/report.json"))
    assert client.get(url + "/dataset/files/" + report["path"]).status_code == 200
    motion = manifest["motion"]
    response = client.get(url + "/dataset/files/" + motion["path"])
    assert response.status_code == 200 and b"UNCOMMITTED_TAIL" not in response.content
    assert len(response.content) == motion["bytes"]
    assert client.get(url + "/dataset/files/job.json").status_code == 404
    assert len(client.get(url + "/datasets").json()) == 1
    assert client.get(url + "/datasets/" + manifest["revision"]).status_code == 200
    ingest_ref = manifest["ingest_diagnostics"]
    assert client.get(url + "/dataset/files/" + ingest_ref["path"]).json()["warnings"] == manifest["ingest_warnings"]
    (root / "prepared/current.json").unlink()
    assert (
        client.get(url + "/datasets/" + manifest["revision"] + "/files/" + motion["path"]).content == response.content
    )
    p.atomic_json(root / "prepared/current.json", {"revision": manifest["revision"]})
    artifact = root / manifest["frames"][0]["points"]["path"]
    artifact.write_bytes(b"changed")
    assert client.get(url + "/dataset/files/" + artifact.relative_to(root).as_posix()).status_code == 409


def test_old_approved_dataset_remains_read_only_and_readable(api):
    client, module = api
    root = module.store.root / "old"
    (root / "prepared/0123456789abcdef").mkdir(parents=True)
    (root / "hh").mkdir()
    job = {
        "id": "old",
        "name": "old",
        "created": 0,
        "status": "done",
        "input_type": "handheld",
        "pipeline_version": 2,
        "hh_route": "v2",
        "review_approval": {"gate": "review", "mask_revision": "fedcba9876543210"},
    }
    p.atomic_json(root / "job.json", job)
    p.atomic_json(root / "hh/frames.json", {"image_revision": "old-image"})
    p.atomic_json(root / "hh/masks/current.json", {"revision": "fedcba9876543210"})
    p.atomic_json(root / "prepared/current.json", {"revision": "0123456789abcdef"})
    p.atomic_json(
        root / "prepared/0123456789abcdef/manifest.json",
        {
            "schema": "scanforge-segmented-observations-v2",
            "image_revision": "old-image",
            "mask_revision": "fedcba9876543210",
            "approval": job["review_approval"],
            "frames": [],
        },
    )
    before = (root / "job.json").read_bytes()
    assert client.get("/api/jobs/old/dataset").status_code == 200
    assert client.get("/api/jobs/old").json()["read_only"] is True
    assert client.post("/api/jobs/old/retry").status_code == 409
    assert (root / "job.json").read_bytes() == before


def test_legacy_store_and_worker_do_not_change_any_bytes(tmp_path, monkeypatch):
    store = JobStore(tmp_path)
    root = tmp_path / "old"
    (root / "stages").mkdir(parents=True)
    job = {"id": "old", "input_type": "handheld", "hh_route": "bundlesdf", "status": "queued", "created": 1}
    p.atomic_json(root / "job.json", job)
    (root / "stages/bundlesdf.done").write_bytes(b"original")
    before = {f.relative_to(root).as_posix(): f.read_bytes() for f in root.rglob("*") if f.is_file()}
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
    assert before == {f.relative_to(root).as_posix(): f.read_bytes() for f in root.rglob("*") if f.is_file()}


def test_points_use_own_k_pixel_centres_and_preserve_labels():
    depth = {"depth": np.array([[1, 2], [0, np.nan]], np.float32), "K": np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]])}
    xyz, xy, labels = obs.camera_points(depth, np.array([[1, 2], [0, 3]], np.uint8))
    np.testing.assert_allclose(xyz, [[-0.25, -0.25, 1], [0.5, -0.5, 2]])
    np.testing.assert_array_equal(xy, [[0, 0], [1, 0]])
    assert labels.tolist() == [1, 2]
    assert obs.camera_points(depth, None)[2].tolist() == [255, 255]


def test_bad_calibration_is_not_replaced_by_guessed_rays():
    with pytest.raises(ValueError):
        obs.camera_points({"depth": np.ones((2, 2)), "K": np.zeros((3, 3))}, None)


def test_v2_frame_selection_keeps_rgb_without_depth_and_has_no_tracking_rate_gate():
    cfg = SimpleNamespace(hh_track_hard_cap=3, hh_max_pose_frames=2)
    fs = [{"id": i, "t": float(i), "depth": None} for i in range(5)]
    rows, budget = adapter.select_route_frames(fs, 1, cfg)
    assert len(rows) == 5 and sum(r["use"]["track"] for r in rows) == 3
    assert rows[1]["use"]["track"] and rows[1]["use"]["pose"]
    assert not any(r["use"]["dense"] for r in rows)
    assert budget["route"] == "v2"


def test_capture_quality_respects_motion_missing_fields_and_seed():
    normal = dict(version=1, scope="tracked_core", mean=120, subject_mean=110, bright=0, subject_bright=0,
                  p95=180, subject_p95=175, laplacian_variance=25, flat_noise_rms=0.5)
    def choose(a, b, motion=0.11):
        return adapter._working_frame([dict(flow_px=0.1, frame_quality=a),
                                       dict(flow_px=motion, frame_quality=b)], [0, 1])

    assert choose(dict(normal, mean=230, bright=.3), normal) == 0  # background
    assert choose(dict(normal, mean=230, bright=.3, subject_mean=210, subject_bright=.2), normal) == 1
    dark = dict(normal, p95=20, subject_p95=25, mean=10, subject_mean=10)
    assert choose(dark, normal) == 1
    assert choose(dark, normal, motion=4) == 0  # even exposure can't excuse a smear
    assert choose(dict(dark, scope="whole"), normal) == 0  # lost box
    assert choose(dict(dark, scope="scene"), dict(normal, scope="scene")) == 1
    assert choose(dark, dark) == 0
    assert choose(normal, dict(normal, laplacian_variance=60)) == 1
    assert choose(normal, dict(normal, laplacian_variance=60, flat_noise_rms=2)) == 0
    assert choose(normal, dict(normal, laplacian_variance=60), motion=0.3) == 0
    detailed = dict(normal, laplacian_variance=60)
    assert adapter._working_frame([dict(flow_px=0.1, frame_quality=normal),
                                   dict(flow_px=0.14, frame_quality=detailed),
                                   dict(flow_px=0.11, frame_quality=detailed)], [0, 1, 2]) == 2
    for missing in (None, {}, dict(normal, p95="bad"), dict(normal, version=2)):
        assert choose(dark, missing) == 0
    fs = [dict(phase="scan", flow_px=0.2, frame_quality=dark if i % 2 == 0 else normal)
          for i in range(24)]
    assert adapter.working_frames(fs, list(range(24)), 0, 12) == {0, *range(3, 24, 2)}


def test_working_frames_come_from_the_scan_phase_and_prefer_the_steadiest():
    """Pre-roll (aiming, focus lock, countdown) is tracked but gets none of the reconstruction budget,
    except the tapped frame; inside the scan each time bin gives its frame with the least motion."""
    cfg = SimpleNamespace(hh_track_hard_cap=200, hh_max_pose_frames=20)
    fs = [
        {
            "id": i,
            "t": i / 30,
            "depth": None,
            "phase": None if i < 40 else "settle" if i < 60 else "scan",
            "flow_px": 0.5 if i % 6 == 3 else 4.0,
            "sharpness": 10.0,
        }
        for i in range(180)
    ]
    rows, budget = adapter.select_route_frames(fs, 45, cfg)
    working = [r["id"] for r in rows if r["use"]["pose"]]
    assert budget["track"] == 180 and budget["pose"] == len(working) == 20
    assert working[0] == 45 and all(i >= 60 for i in working[1:])  # the tap, then the scan only
    assert all(i % 6 == 3 for i in working[1:])  # the steady frame of each bin of six
    assert max(b - a for a, b in zip(working[1:], working[2:])) <= 12  # still spread over the whole scan
    # The object's own motion decides where the phone's tracking box gives it: the frame in which the
    # object is steady wins over the frame in which only the background is.
    moving = [dict(f, flow_object_px=0.2 if f["id"] % 6 == 1 else 6.0) for f in fs]
    rows, _ = adapter.select_route_frames(moving, 45, cfg)
    assert all(r["id"] % 6 == 1 for r in rows if r["use"]["pose"] and r["id"] >= 60)
    # A recording without phases (older bundles) keeps the even spread over everything.
    plain, _ = adapter.select_route_frames([{k: v for k, v in f.items() if k != "phase"} for f in fs], 45, cfg)
    spread = [r["id"] for r in plain if r["use"]["pose"]]
    assert len(spread) == 20 and spread[0] < 10 and spread[-1] > 170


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
    assert job["pipeline_version"] == 3
    for kind in ["photos", "native", "lab", "video"]:
        assert client.post("/api/jobs", json={"input_type": kind}).status_code == 400
    assert [s["name"] for s in client.get("/api/jobs/" + job["id"]).json()["stages"]] == [
        "ingest",
        "segmentation",
        "reconstruction",
    ]
    for action in ["orient", "component", "scale"]:
        assert client.post(f"/api/jobs/{job['id']}/{action}", json={}).status_code == 404
    assert client.post("/api/reference/captures", json={}).status_code == 404


@pytest.mark.parametrize(
    "endpoint", ["start", "retry", "cancel", "review", "files", "orient", "scale", "component", "reconstruct"]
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


def test_ingest_and_segmentation_code_do_not_import_retired_estimators():
    from scanforge_server.handheld.ingest import st_ingest
    from scanforge_server.handheld.masks import st_masks

    for fn in (st_ingest, st_masks):
        names = {f.relative_to(p.PACKAGE_DIR).as_posix() for f in p.code_closure(p.code_roots(fn)[0])}
        assert not any("bundlesdf" in n or n.endswith("/orient.py") or n.endswith("/export.py") for n in names)
        assert "handheld/observations.py" not in names


def test_handheld_upload_is_resumable_checked_and_direct_job_link_works(api):
    client, module = api
    job = client.post("/api/jobs", json={"input_type": "handheld"}).json()
    data = b"handheld-recording-placeholder"
    fingerprint = hashlib.sha256(data + data + f"|{len(data)}".encode()).hexdigest()
    url = "/api/jobs/" + job["id"]
    registration = {"name": "recording.zip", "size": len(data), "fingerprint": fingerprint}
    file = client.post(url + "/files", json=registration).json()
    path = url + "/files/" + file["file_id"]
    headers = {"Content-Type": "application/octet-stream", "X-Chunk-SHA256": hashlib.sha256(data).hexdigest()}
    assert (
        client.put(path + "?offset=0", content=data, headers={**headers, "X-Chunk-SHA256": "0" * 64}).status_code == 400
    )
    assert client.put(path + "?offset=0", content=data, headers=headers).json()["received"] == len(data)
    assert client.post(url + "/files", json=registration).json()["received"] == len(data)
    assert client.put(path + "?offset=0", content=data, headers=headers).json()["received"] == len(data)
    assert client.post(path + "/complete").status_code == 200
    assert module.store.get(job["id"])["files"][file["file_id"]]["sha256"] == hashlib.sha256(data).hexdigest()
    assert client.get("/job/" + job["id"]).status_code == 200


def test_full_depth_grid_colors_and_confidence_exceed_remap_row_limit():
    height, width = 240, 320
    K = np.array([[233.0, 0, 159.5], [0, 233.0, 119.5], [0, 0, 1]])
    yy, xx = np.indices((height, width))
    depth = dict(
        depth=np.full((height, width), 0.25, np.float32),
        K=K,
        conf=(xx % 3).astype(np.uint8),
        source_xy=np.stack([xx, yy], axis=-1),
    )
    image = np.full((height, width, 3), [10, 20, 30], np.uint8)
    labels = (xx % 4).astype(np.uint8)
    result = obs.point_payload(depth, labels, K, {"K": K}, image, K)
    assert len(result["points_camera_m"]) == 76800
    np.testing.assert_array_equal(result["labels"], labels.ravel())
    np.testing.assert_array_equal(result["confidence"], (xx % 3).ravel())
    np.testing.assert_array_equal(result["source_depth_xy"], np.stack([xx, yy], axis=-1).reshape(-1, 2))
    np.testing.assert_array_equal(
        result["rgb_preview_u8"][result["rgb_valid"]], np.tile([30, 20, 10], (result["rgb_valid"].sum(), 1))
    )
    assert result["rgb_valid"].mean() > 0.98


def test_categorical_mapping_matches_centre_resize_on_rounded_grids():
    from scanforge_server.handheld.capture_calibration import scaled_K

    for source_size, depth_size in [
        ((1024, 768), (320, 240)),
        ((1920, 1440), (320, 240)),
        ((640, 480), (320, 240)),
        ((101, 77), (31, 23)),
    ]:
        w, h = source_size
        dw, dh = depth_size
        K = np.array([[700.0, 0, w / 2 - 0.5], [0, 701.0, h / 2 - 0.5], [0, 0, 1]])
        label = (np.indices((h, w)).sum(axis=0) % 4).astype(np.uint8)
        own_K = scaled_K(K, source_size, depth_size)
        depth = dict(depth=np.full((dh, dw), 0.25, np.float32), K=own_K)
        _, _, actual = obs.camera_points(depth, label, K)
        expected = cv2.resize(label, depth_size, interpolation=cv2.INTER_NEAREST_EXACT)
        np.testing.assert_array_equal(actual.reshape(dh, dw), expected)
