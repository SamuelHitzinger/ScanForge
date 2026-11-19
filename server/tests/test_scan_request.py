"""The normalised reconstruction request at the server boundary (docs/SCAN-MODES.md, milestone 1).

Legacy equivalence (a single-tap job keeps its stage fingerprints, revisions and caches), malformed requests (400),
conflicting sources (409), unsupported requests (422) refused before any stage runs, and requests of every mode that
the schema must be able to express for the later milestones."""

import copy
import importlib
import json
import shutil

import pytest

from scanforge_server.handheld import scan_request as R


@pytest.fixture(autouse=True)
def _multi_tap_experiment(request, monkeypatch):
    """The multi-tap tests run with the experiment switch on; ``default_off`` tests see the shipped default."""
    if "default_off" not in request.keywords:
        from scanforge_server.config import settings
        monkeypatch.setattr(settings, "hh_multi_tap", True)
from scanforge_server.handheld.synthetic import SceneSpec, make_scene

from test_v2_pipeline import api, prepared, publish  # noqa: F401  (fixtures)
from test_v2_reconstruction import pipeline, scan  # noqa: F401  (fixtures)


def M(name):
    return importlib.import_module("scanforge_server." + name)


def tap(**changes):
    selection = {"id": "s1", "kind": "tap", "frame_id": 5, "t": 1.5, "geometry": {"point": [0.5, 0.4]},
                 "operation": "include", "roles": ["tracking", "output"], "scope": "whole_object"}
    selection.update(changes)
    return selection


def request(mode="normal_object", selections=None, groups=None, target=None, tracking=None):
    """A request; with several calibration groups every selection names the first one unless it names its own."""
    selections = [tap()] if selections is None else copy.deepcopy(selections)
    if groups and len(groups) > 1:
        for s in selections:
            s.setdefault("group", groups[0]["id"])
    raw = {"schema": R.SCHEMA, "mode": mode,
           "target": target or {"id": "t1", "kind": "rigid_object" if mode in R.OBJECT_MODES else "static_world"},
           "selections": selections, "calibration_groups": groups or [{"id": "g1", "frames": "all"}]}
    if tracking is not None:
        raw["tracking"] = {"source": tracking}
    return raw


LASSO = [[0.2, 0.2], [0.6, 0.2], [0.6, 0.7], [0.2, 0.7]]
RECT = {"corners": [[0.1, 0.1], [0.9, 0.12], [0.88, 0.8], [0.12, 0.78]],
        "plane": {"frame": "camera", "normal": [0.0, 0.0, -1.0], "offset_m": 0.6, "rms_m": 0.002,
                  "inlier_fraction": 0.93, "points": 4000}}


# --------------------------------------------------------------------------- what the schema expresses

EXPRESSIBLE = {
    # milestone 2: several taps are one rigid target
    "multi_tap": request(selections=[tap(), tap(id="s2", geometry={"point": [0.7, 0.6]})]),
    # milestone 3: a partial lasso selects the physical part; whole-object pixels may track it (user, 2026-11-19)
    "part_lasso": request(selections=[
        tap(roles=["tracking"]),
        {"id": "s2", "kind": "lasso", "frame_id": 5, "geometry": {"polygon": LASSO}, "roles": ["output"],
         "scope": "part", "evidence": {"mask": {"path": "selections/s2_mask.png", "sha256": "a" * 64}}}]),
    "exclusion": request(selections=[tap(), {"id": "x1", "kind": "lasso", "frame_id": 9, "operation": "exclude",
                                              "geometry": {"polygon": LASSO}, "roles": ["output"], "scope": "region"}]),
    # milestone 3: a surface rectangle with the phone's plane fit
    "surface": request("surface", selections=[{"id": "r1", "kind": "rectangle", "frame_id": 3, "geometry": RECT,
                                               "roles": ["tracking", "output"]}]),
    # milestone 4/5: flip passes and a focus change, each its own calibration group
    "small_flip": request("small_object", groups=[
        {"id": "g1", "pass_id": "AAAA", "camera": "back", "focus": {"locked": True, "lens_position": 0.82}, "frames": "all"},
        {"id": "g2", "pass_id": "bbbb", "frames": "all"}]),
    "focus_change": request("large_object", groups=[
        {"id": "g1", "pass_id": "p1", "frames": {"first_id": 0, "last_id": 99}},
        {"id": "g2", "pass_id": "p1", "frames": {"first_id": 100, "last_id": 250}}]),
    # milestone 7: a scene has no selection tool
    "scene": request("scene", selections=[]),
}


RUNS_NOW = {"multi_tap"}                                            # milestone 2


@pytest.mark.parametrize("name", EXPRESSIBLE)
def test_every_mode_can_be_stated_and_parses_to_a_fixed_point(name):
    canonical = R.parse(EXPRESSIBLE[name])
    assert R.parse(canonical) == canonical
    assert json.loads(json.dumps(canonical)) == canonical          # plain JSON, stored on the job as is
    if name in RUNS_NOW:
        R.check_intent(canonical)
        return
    with pytest.raises(R.RequestError) as refused:                  # the rest does not run on this server yet
        R.check_intent(canonical)
    assert refused.value.status == 422


def test_pass_ids_are_normalised_like_the_capture_identity():
    groups = R.parse(EXPRESSIBLE["small_flip"])["calibration_groups"]
    assert [g["pass_id"] for g in groups] == ["aaaa", "bbbb"]


# --------------------------------------------------------------------------- malformed: 400 with the field

def _set(path, value):
    def change(r):
        node = r
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        return r
    return change


MALFORMED = {
    "wrong schema": (_set(["schema"], "v0"), "schema"),
    "unknown field": (_set(["colour"], "red"), "colour"),
    "unknown mode": (_set(["mode"], "huge_object"), "mode"),
    "bool as frame id": (_set(["selections", 0, "frame_id"], True), "frame_id"),
    "negative frame id": (_set(["selections", 0, "frame_id"], -1), "frame_id"),
    "NaN point": (_set(["selections", 0, "geometry"], {"point": [float("nan"), 0.2]}), "point"),
    "point outside the image": (_set(["selections", 0, "geometry"], {"point": [1.2, 0.2]}), "point"),
    "bool as coordinate": (_set(["selections", 0, "geometry"], {"point": [True, 0.2]}), "point"),
    "no roles": (_set(["selections", 0, "roles"], []), "roles"),
    "unknown role": (_set(["selections", 0, "roles"], ["output", "texture"]), "roles"),
    "repeated role": (_set(["selections", 0, "roles"], ["output", "output"]), "roles"),
    "tap of a part": (_set(["selections", 0, "scope"], "part"), "scope"),
    "lasso of two points": (_set(["selections", 0], {"id": "s1", "kind": "lasso", "frame_id": 1, "roles": ["output", "tracking"],
                                                     "geometry": {"polygon": [[0.1, 0.1], [0.2, 0.2]]}}), "polygon"),
    "lasso without area": (_set(["selections", 0], {"id": "s1", "kind": "lasso", "frame_id": 1, "roles": ["output", "tracking"],
                                                    "geometry": {"polygon": [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]]}}), "polygon"),
    "rectangle in an object mode": (_set(["selections", 0], {"id": "s1", "kind": "rectangle", "frame_id": 1,
                                                             "roles": ["output", "tracking"], "geometry": RECT}), "kind"),
    "no tracking selection": (_set(["selections", 0, "roles"], ["output"]), "selections"),
    "only an exclusion": (_set(["selections", 0, "operation"], "exclude"), "selections"),
    "duplicate selection ids": (lambda r: {**r, "selections": [tap(), tap()]}, "selections"),
    "object mode with a world target": (_set(["target", "kind"], "static_world"), "target.kind"),
    "bad target id": (_set(["target", "id"], "../t"), "target.id"),
    "no calibration group": (_set(["calibration_groups"], []), "calibration_groups"),
    "overlapping groups": (_set(["calibration_groups"], [
        {"id": "g1", "pass_id": "p", "frames": {"first_id": 0, "last_id": 50}},
        {"id": "g2", "pass_id": "p", "frames": {"first_id": 50, "last_id": 90}}]), "calibration_groups"),
    "all and a split in one pass": (_set(["calibration_groups"], [
        {"id": "g1", "pass_id": "p", "frames": "all"},
        {"id": "g2", "pass_id": "p", "frames": {"first_id": 5, "last_id": 9}}]), "calibration_groups"),
    "reversed span": (_set(["calibration_groups", 0, "frames"], {"first_id": 9, "last_id": 2}), "frames"),
    "lens position as text": (_set(["calibration_groups", 0, "focus"], {"locked": True, "lens_position": "near"}), "lens_position"),
    "evidence outside the recording": (_set(["selections", 0, "evidence"], {"mask": {"path": "../job.json", "sha256": "a" * 64}}), "path"),
    "evidence without a hash": (_set(["selections", 0, "evidence"], {"mask": {"path": "m.png", "sha256": "x"}}), "sha256"),
    "not an object": (lambda r: [r], "scan_request"),
}


@pytest.mark.parametrize("name", MALFORMED)
def test_malformed_requests_are_refused_with_the_field(name):
    change, field = MALFORMED[name]
    with pytest.raises(R.RequestError) as refused:
        R.parse(change(copy.deepcopy(request())))
    assert refused.value.status == 400 and refused.value.code == "malformed"
    assert field in refused.value.path


def test_world_modes_have_their_own_tools():
    with pytest.raises(R.RequestError):                             # a scene has no selection tool
        R.parse(request("scene"))
    with pytest.raises(R.RequestError):                             # two surface rectangles
        rect = {"id": "r1", "kind": "rectangle", "frame_id": 3, "geometry": RECT, "roles": ["output", "tracking"]}
        R.parse(request("surface", selections=[rect, {**rect, "id": "r2"}]))
    bent = {"id": "r1", "kind": "rectangle", "frame_id": 3, "roles": ["output", "tracking"],
            "geometry": {"corners": [[0.1, 0.1], [0.9, 0.1], [0.3, 0.3], [0.1, 0.9]]}}
    with pytest.raises(R.RequestError, match="convex"):
        R.parse(request("surface", selections=[bent]))
    tilted = copy.deepcopy(EXPRESSIBLE["surface"])
    tilted["selections"][0]["geometry"]["plane"]["normal"] = [0.0, 0.5, -0.5]
    with pytest.raises(R.RequestError, match="unit vector"):
        R.parse(tilted)


# --------------------------------------------------------------------------- unsupported: 422 before any work

UNSUPPORTED = {
    "small object": (request("small_object"), "mode_unsupported"),
    "large object": (request("large_object"), "mode_unsupported"),
    "scene": (request("scene", selections=[]), "mode_unsupported"),
    "surface": (EXPRESSIBLE["surface"], "mode_unsupported"),
    "taps on two images": (request(selections=[tap(), tap(id="s2", frame_id=9)]), "selection_unsupported"),
    "nine taps": (request(selections=[tap(id=f"s{k}", geometry={"point": [0.05 + 0.1 * k, 0.4]}) for k in range(9)]),
                  "selection_unsupported"),
    "whole-object lasso": (request(selections=[{"id": "s1", "kind": "lasso", "frame_id": 1, "roles": ["output", "tracking"],
                                                "geometry": {"polygon": LASSO}}]), "selection_unsupported"),
    "separate tracking and output": (EXPRESSIBLE["part_lasso"], "selection_unsupported"),
    "an exclusion": (EXPRESSIBLE["exclusion"], "selection_unsupported"),
    "two passes": (request(groups=[{"id": "g1", "pass_id": "a", "frames": "all"},
                                   {"id": "g2", "pass_id": "b", "frames": "all"}]), "calibration_groups_unsupported"),
    "part of a pass": (request(groups=[{"id": "g1", "frames": {"first_id": 0, "last_id": 9}}]), "calibration_groups_unsupported"),
}


@pytest.mark.parametrize("name", UNSUPPORTED)
def test_unsupported_requests_are_refused_by_reason(name):
    raw, code = UNSUPPORTED[name]
    with pytest.raises(R.RequestError) as refused:
        R.check_intent(R.parse(raw))
    assert refused.value.status == 422 and refused.value.code == code
    assert "not supported yet" in refused.value.message


def test_the_one_supported_request_is_a_whole_object_tap():
    R.check_intent(R.parse(request()))


# --------------------------------------------------------------------------- sources and the recording

def test_sources_must_agree_and_none_means_legacy():
    stated = request()
    assert R.explicit(None, {"seed": {}}) == (None, None)
    assert R.explicit(stated, {})[1] == "api"
    assert R.explicit(None, {R.MANIFEST_KEY: stated})[1] == "manifest"
    assert R.explicit(stated, {R.MANIFEST_KEY: copy.deepcopy(stated)}) == (R.parse(stated), "manifest+api")
    other = request(selections=[tap(geometry={"point": [0.51, 0.4]})])
    with pytest.raises(R.RequestError) as refused:
        R.explicit(other, {R.MANIFEST_KEY: stated})
    assert refused.value.status == 409 and refused.value.path == "selections[0].geometry.point[0]"


def test_binding_to_the_recording():
    stated = R.parse(request())
    seed = {"frame_id": 5, "x": 0.5, "y": 0.4}
    R.check_recording(stated, seed=seed, pass_id=None, frame_ids={4, 5, 6})
    with pytest.raises(R.RequestError) as refused:
        R.check_recording(stated, seed=seed, pass_id=None, frame_ids={4, 6})
    assert refused.value.status == 400
    with pytest.raises(R.RequestError) as refused:
        R.check_recording(stated, seed={**seed, "x": 0.52}, pass_id=None, frame_ids=None)
    assert refused.value.status == 409 and refused.value.code == "seed_disagrees"
    other_pass = R.parse(request(groups=[{"id": "g1", "pass_id": "q", "frames": "all"}]))
    with pytest.raises(R.RequestError) as refused:
        R.check_recording(other_pass, seed=seed, pass_id="p", frame_ids=None)
    assert refused.value.status == 422


def test_legacy_seed_becomes_a_normal_object_request():
    seed = {"frame_id": 125, "x": 0.64, "y": 0.43, "t": 76557.17, "image_revision": "native-v1", "prompt": None,
            "roi": [0.41, 0.27, 1.0, 1.0], "space": "native_norm"}
    legacy = R.from_legacy(seed, {"pass_id": "10c6"}, {"camera_position": "back"},
                           {"locks": {"focus": True, "exposure": True}})
    assert legacy["mode"] == "normal_object" and legacy["target"]["kind"] == "rigid_object"
    (s,) = legacy["selections"]
    assert (s["kind"], s["frame_id"], s["geometry"]["point"], s["roles"], s["scope"], s["roi"]) == (
        "tap", 125, [0.64, 0.43], ["output", "tracking"], "whole_object", [0.41, 0.27, 1.0, 1.0])
    assert legacy["calibration_groups"] == [{"id": "g1", "pass_id": "10c6", "camera": "back",
                                             "focus": {"locked": True, "lens_position": None}, "frames": "all"}]
    R.check_intent(legacy)
    R.check_recording(legacy, seed=seed, pass_id="10c6", frame_ids={125})


# --------------------------------------------------------------------------- admission of real recordings

@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    scene = make_scene(tmp_path_factory.mktemp("scan-request"), SceneSpec(
        fps=10, settle_s=.2, upright_s=.2, scan_s=1.2, rgb_size=(96, 72), depth_size=(24, 18), noise="none",
        segment_seconds=3, confidence=True))
    return scene / "recording"


def _job(tmp_path, recording, change=None, **create):
    store = M("jobs").JobStore(tmp_path / "jobs")
    job = store.create("scan", "handheld", **create)
    target = store.dir(job["id"]) / "bundle" / "recording"
    shutil.copytree(recording, target)
    if change is not None:
        path = target / "manifest.json"
        manifest = json.loads(path.read_text())
        change(manifest)
        path.write_text(json.dumps(manifest))
    return store, job["id"]


def _seed_request(manifest, **changes):
    s = manifest["seed"]
    return request(selections=[tap(frame_id=s["frame_id"], t=s["t"], geometry={"point": [s["x"], s["y"]]})], **changes)


def test_a_legacy_recording_is_admitted_as_a_normal_object(tmp_path, recording):
    store, job_id = _job(tmp_path, recording)
    assert R.prepare_and_admit(store, job_id, M("handheld.stages").prepare)
    stored = store.get(job_id)[R.JOB_KEY]
    manifest = json.loads((recording / "manifest.json").read_text())
    assert stored["status"] == "accepted" and stored["source"] == "legacy"
    assert stored["request"]["selections"][0]["geometry"]["point"] == [manifest["seed"]["x"], manifest["seed"]["y"]]
    assert store.get(job_id)["status"] == "uploading" and not store.get(job_id)["error"]


def test_a_stated_request_equal_to_the_seed_is_admitted(tmp_path, recording):
    store, job_id = _job(tmp_path, recording, lambda m: m.update({R.MANIFEST_KEY: _seed_request(m)}))
    assert R.prepare_and_admit(store, job_id, M("handheld.stages").prepare)
    assert store.get(job_id)[R.JOB_KEY]["source"] == "manifest"


def test_a_scene_recording_without_a_tap_is_refused_for_its_mode(tmp_path, recording):
    def scene(m):
        m.pop("seed")
        m[R.MANIFEST_KEY] = request("scene", selections=[])
    store, job_id = _job(tmp_path, recording, scene)
    assert not R.prepare_and_admit(store, job_id, M("handheld.stages").prepare)
    job = store.get(job_id)
    assert job["status"] == "failed" and "Scene mode is not supported" in job["error"]
    assert job[R.JOB_KEY]["code"] == "mode_unsupported" and job[R.JOB_KEY]["source"] == "manifest"


@pytest.mark.parametrize("change, code", [
    (lambda m: m.update({R.MANIFEST_KEY: _seed_request(m, mode="large_object")}), "mode_unsupported"),
    (lambda m: m.update({R.MANIFEST_KEY: {**_seed_request(m), "schema": "x"}}), "malformed"),
    (lambda m: m.update({R.MANIFEST_KEY: request(selections=[tap(frame_id=m["seed"]["frame_id"])])}), "seed_disagrees"),
    (lambda m: m.update({R.MANIFEST_KEY: request(selections=[tap(frame_id=99999)])}), "malformed"),
])
def test_unrunnable_recordings_are_refused_before_queueing(tmp_path, recording, change, code):
    store, job_id = _job(tmp_path, recording, change)
    assert not R.prepare_and_admit(store, job_id, M("handheld.stages").prepare)
    job = store.get(job_id)
    assert job["status"] == "failed" and job[R.JOB_KEY]["code"] == code
    assert not (store.dir(job_id) / "stages").exists() and not (store.dir(job_id) / "hh").exists()


def test_api_and_recording_requests_must_agree(tmp_path, recording):
    manifest = json.loads((recording / "manifest.json").read_text())
    store, job_id = _job(tmp_path, recording, lambda m: m.update({R.MANIFEST_KEY: _seed_request(m)}),
                         scan_request=R.parse(request(selections=[tap(frame_id=manifest["seed"]["frame_id"],
                                                                      geometry={"point": [0.1, 0.1]})])))
    assert not R.prepare_and_admit(store, job_id, M("handheld.stages").prepare)
    assert store.get(job_id)[R.JOB_KEY]["code"] == "sources_disagree"


# --------------------------------------------------------------------------- legacy equivalence and the worker

def _fingerprints(root):
    return {p.stem: {k: v for k, v in json.loads(p.read_text()).items() if k != "outputs"}
            for p in sorted((root / "stages").glob("*.json"))}


def test_admitted_legacy_job_keeps_fingerprints_revisions_and_reruns_nothing(scan, pipeline):
    store, root, job_id, worker, calls = scan
    worker._process(job_id)
    before = (_fingerprints(root), store.get(job_id)["model"], (root / "reconstruction/current.json").read_bytes(),
              (root / "prepared/current.json").read_bytes())
    assert calls == ["ingest", "segmentation"] and pipeline["calls"] == ["focus"]
    # What admission adds to the job (and a request stated through the API) is read by no stage.
    stored = R.from_legacy({"frame_id": 0, "x": 0.5, "y": 0.5}, None)
    store.update(job_id, {R.JOB_KEY: {"status": "accepted", "source": "legacy", "request": stored}})
    worker._process(job_id)
    after = (_fingerprints(root), store.get(job_id)["model"], (root / "reconstruction/current.json").read_bytes(),
             (root / "prepared/current.json").read_bytes())
    assert after == before
    assert calls == ["ingest", "segmentation"] and pipeline["calls"] == ["focus"]     # every stage reused
    # The same through the API: an explicit rebuild with the stored choice reuses the revision.
    store.request_model(job_id, None)
    worker._process(job_id)
    assert pipeline["calls"] == ["focus"] and store.get(job_id)["model"] == before[1]


def test_the_worker_refuses_an_unrunnable_stated_request_without_touching_the_job(scan, pipeline):
    store, root, job_id, worker, calls = scan
    worker._process(job_id)
    model = store.get(job_id)["model"]
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != "job.json")
    store.update(job_id, {R.API_KEY: R.parse(request("surface", selections=EXPRESSIBLE["surface"]["selections"])),
                          "status": "queued"})
    worker._process(job_id)
    job = store.get(job_id)
    assert job["status"] == "failed" and "Surface mode is not supported" in job["error"]
    assert job["model"] == model and calls == ["ingest", "segmentation"] and pipeline["calls"] == ["focus"]
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != "job.json") == files


def test_rebuilding_a_stated_request_keeps_its_focus_segment(scan, pipeline):
    store, root, job_id, worker, _ = scan
    worker._process(job_id)
    store.update(job_id, {R.JOB_KEY: {"status": "accepted", "source": "manifest", "request": R.parse(request())}})
    with pytest.raises(R.RequestError) as refused:
        store.request_model(job_id, "background")
    assert refused.value.status == 422
    assert (root / "stages/reconstruction.done").exists()            # nothing was forgotten
    store.request_model(job_id, "focus")
    # A legacy job keeps every segment it had.
    store.update(job_id, {R.JOB_KEY: {"status": "accepted", "source": "legacy", "request": R.parse(request())}})
    store.request_model(job_id, "background")


def test_the_module_is_in_no_stage_fingerprint():
    p = M("handheld.provenance")
    functions = [M("handheld.ingest").st_ingest, M("handheld.masks").st_masks,
                 M("handheld.observations").st_observations, M("handheld.recon.stage").st_reconstruct, None]
    for fn in functions:
        closure = [f.as_posix() for f in p.code_closure(p.code_roots(fn)[0])]
        assert not any(f.endswith(("/scan_request.py", "/jobs.py", "/app.py", "/cli.py")) for f in closure), fn


# --------------------------------------------------------------------------- the API

def test_create_job_refuses_before_a_job_exists(api):
    client, module = api
    before = len(module.store.list())
    malformed = client.post("/api/jobs", json={"input_type": "handheld", "scan_request": {"schema": R.SCHEMA}})
    unsupported = client.post("/api/jobs", json={"input_type": "handheld", "scan_request": request("scene", selections=[])})
    assert malformed.status_code == 400 and "malformed" in malformed.json()["detail"]
    assert unsupported.status_code == 422 and "Scene mode" in unsupported.json()["detail"]
    assert len(module.store.list()) == before
    job = client.post("/api/jobs", json={"input_type": "handheld", "scan_request": request()}).json()
    assert job[R.API_KEY] == R.parse(request())
    plain = client.post("/api/jobs", json={"input_type": "handheld"}).json()
    assert R.API_KEY not in plain and R.JOB_KEY not in plain


def test_reconstruct_endpoint_maps_refusals(scan, api, monkeypatch):
    store, root, job_id, worker, _ = scan
    client, module = api
    monkeypatch.setattr(module, "store", store)
    # Other test files drop scanforge_server from sys.modules; the app must catch the RequestError of the module
    # generation the store raises (in the server there is one generation).
    monkeypatch.setattr(module, "hh_request", type(store).request_model.__globals__["hsr"])
    worker._process(job_id)
    store.update(job_id, {R.JOB_KEY: {"status": "accepted", "source": "api", "request": R.parse(request())}})
    response = client.post(f"/api/jobs/{job_id}/reconstruct", json={"segment": "background"})
    assert response.status_code == 422 and "focus object" in response.json()["detail"]
    assert client.post(f"/api/jobs/{job_id}/reconstruct", json={"segment": "focus"}).status_code == 200


# --------------------------------------------------------------------------- after the cross-provider review (2026-11-19)

@pytest.mark.parametrize("roles", [[{}], [["output"]], [None], [1]])
def test_role_values_of_any_type_are_malformed_not_a_crash(roles):
    with pytest.raises(R.RequestError) as refused:
        R.parse(request(selections=[tap(roles=roles)]))
    assert refused.value.status == 400


def test_garbage_anywhere_is_malformed():
    for raw in ({"schema": R.SCHEMA, "mode": "normal_object", "target": [], "calibration_groups": [{}]},
                {**request(), "calibration_groups": [{"id": "g1", "frames": []}]},
                {**request(), "selections": [None]}):
        with pytest.raises(R.RequestError) as refused:
            R.parse(raw)
        assert refused.value.status == 400


def test_tracking_source_states_automatic_whole_object_support():
    # User answer 2: the part is output, the whole object found automatically is tracked; no tracking selection.
    part = {"id": "s1", "kind": "lasso", "frame_id": 5, "geometry": {"polygon": LASSO}, "roles": ["output"], "scope": "part"}
    stated = R.parse(request(selections=[part], tracking="automatic_whole_object"))
    assert stated["tracking"] == {"source": "automatic_whole_object"}
    with pytest.raises(R.RequestError) as refused:
        R.check_intent(stated)
    assert refused.value.status == 422
    with pytest.raises(R.RequestError):                             # without it, the part alone cannot track
        R.parse(request(selections=[part]))
    with pytest.raises(R.RequestError):                             # world modes track the static world
        R.parse(request("scene", selections=[], tracking="selections"))
    with pytest.raises(R.RequestError):
        R.parse(request(tracking="static_world"))
    assert R.parse(request())["tracking"] == {"source": "selections"}
    assert R.parse(request("scene", selections=[]))["tracking"] == {"source": "static_world"}


def test_selections_name_their_group_when_there_are_several():
    groups = [{"id": "g1", "pass_id": "a", "frames": "all"}, {"id": "g2", "pass_id": "b", "frames": "all"}]
    stated = R.parse(request(groups=groups, selections=[tap(), tap(id="s2", group="g2")]))
    assert [s["group"] for s in stated["selections"]] == ["g1", "g2"]
    raw = request(groups=groups)
    raw["selections"][0].pop("group")
    with pytest.raises(R.RequestError, match="must name its calibration group"):
        R.parse(raw)
    with pytest.raises(R.RequestError, match="names no calibration group"):
        R.parse(request(selections=[tap(group="g9")]))


SEED = {"frame_id": 5, "x": 0.5, "y": 0.4, "t": 1.5, "image_revision": "native-v1", "prompt": None, "roi": None}


@pytest.mark.parametrize("change, recording, field", [
    (lambda r: r["selections"][0].update(prompt="a cup"), {}, "prompt"),
    (lambda r: r["selections"][0].update(image_revision="rectified-v2"), {}, "image_revision"),
    (lambda r: r["selections"][0].update(roi=[0.1, 0.1, 0.9, 0.9]), {}, "roi"),
    (lambda r: r["selections"][0].update(t=9.0), {}, ".t"),
    (lambda r: r["calibration_groups"][0].update(camera="front"), {"camera": "back"}, "camera"),
    (lambda r: r["calibration_groups"][0].update(focus={"locked": False}), {"focus_locked": True}, "focus.locked"),
    (lambda r: r["calibration_groups"][0].update(focus={"lens_position": 0.2}), {"lens_positions": {5: 0.8}}, "lens_position"),
])
def test_stated_fields_must_be_what_the_recording_holds(change, recording, field):
    raw = request()
    change(raw)
    with pytest.raises(R.RequestError) as refused:
        R.check_recording(R.parse(raw), seed=SEED, pass_id=None, frame_ids={5}, **recording)
    assert refused.value.status == 409 and field in refused.value.path
    # left out, nothing is claimed and nothing is checked
    R.check_recording(R.parse(request()), seed=SEED, pass_id=None, frame_ids={5}, **recording)


def test_evidence_must_be_in_the_recording(tmp_path):
    import hashlib
    (tmp_path / "m.png").write_bytes(b"mask")
    good = hashlib.sha256(b"mask").hexdigest()
    for item, ok in (({"path": "m.png", "sha256": good}, True), ({"path": "m.png", "sha256": "0" * 64}, False),
                     ({"path": "absent.png", "sha256": good}, False)):
        stated = R.parse(request(selections=[tap(evidence={"mask": item})]))
        if ok:
            R.check_recording(stated, seed=SEED, pass_id=None, frame_ids={5}, folder=tmp_path)
        else:
            with pytest.raises(R.RequestError) as refused:
                R.check_recording(stated, seed=SEED, pass_id=None, frame_ids={5}, folder=tmp_path)
            assert refused.value.status == 400


def test_a_stated_request_builds_the_focus_object_whatever_the_default_segment(tmp_path, recording):
    store, job_id = _job(tmp_path, recording, lambda m: m.update({R.MANIFEST_KEY: _seed_request(m)}))
    store.mutate(job_id, lambda job: job["reconstruction"].update(segment="background"))   # a server default
    assert R.prepare_and_admit(store, job_id, M("handheld.stages").prepare)
    assert store.get(job_id)["reconstruction"]["segment"] == "focus"
    store.mutate(job_id, lambda job: job["reconstruction"].update(segment="background"))   # changed behind its back
    refusal = R.gate(store.get(job_id), store.dir(job_id))
    assert refusal is not None and refusal.code == "segment_unsupported"
    with pytest.raises(R.RequestError):                             # a rebuild with the stored choice
        R.check_model_request(store.get(job_id), None)


def test_a_legacy_job_keeps_the_default_segment(tmp_path, recording):
    store, job_id = _job(tmp_path, recording)
    store.mutate(job_id, lambda job: job["reconstruction"].update(segment="background"))
    assert R.prepare_and_admit(store, job_id, M("handheld.stages").prepare)
    job = store.get(job_id)
    assert job["reconstruction"]["segment"] == "background" and R.gate(job, store.dir(job_id)) is None
    R.check_model_request(job, None)


def test_the_worker_binds_a_pending_request_to_its_recording(tmp_path, recording):
    """A job queued before a restart (never admitted by this code) naming a frame the recording does not have:
    the worker refuses it before any stage runs."""
    store, job_id = _job(tmp_path, recording)
    assert M("handheld.stages").prepare(store, job_id)              # the unchanged check alone, no admission
    store.update(job_id, {R.API_KEY: R.parse(request(selections=[tap(frame_id=99999)])), "status": "queued"})
    M("jobs").Worker(store, start=False)._process(job_id)
    job = store.get(job_id)
    assert job["status"] == "failed" and job[R.JOB_KEY]["code"] == "malformed" and "99999" in job["error"]
    assert not (store.dir(job_id) / "stages").exists() and not (store.dir(job_id) / "hh").exists()


def test_the_gate_never_raises_and_honours_a_stored_refusal(tmp_path, recording):
    store, job_id = _job(tmp_path, recording)
    assert M("handheld.stages").prepare(store, job_id)
    store.update(job_id, {R.API_KEY: {"roles": [{}]}, "status": "queued"})      # stored by anything, never parsed
    M("jobs").Worker(store, start=False)._process(job_id)
    assert store.get(job_id)["status"] == "failed"
    store.update(job_id, {R.API_KEY: None, R.JOB_KEY: {"status": "refused", "code": "mode_unsupported",
                                                        "http_status": 422, "reason": "Scene mode is not supported yet."},
                          "status": "queued"})
    M("jobs").Worker(store, start=False)._process(job_id)
    job = store.get(job_id)
    assert job["status"] == "failed" and "Scene mode" in job["error"]
    assert not (store.dir(job_id) / "stages").exists()


def test_a_refused_recording_is_admitted_after_it_is_fixed(tmp_path, recording):
    store, job_id = _job(tmp_path, recording, lambda m: m.update({R.MANIFEST_KEY: _seed_request(m, mode="large_object")}))
    assert not R.prepare_and_admit(store, job_id, M("handheld.stages").prepare)
    path = next((store.dir(job_id) / "bundle").rglob("manifest.json"))
    manifest = json.loads(path.read_text())
    manifest[R.MANIFEST_KEY]["mode"] = "normal_object"
    path.write_text(json.dumps(manifest))
    assert R.prepare_and_admit(store, job_id, M("handheld.stages").prepare)
    assert store.get(job_id)[R.JOB_KEY]["status"] == "accepted"


def test_cli_run_refuses_an_unsupported_recording(tmp_path, recording, monkeypatch, capsys):
    import sys
    source = tmp_path / "surface-recording"
    shutil.copytree(recording, source)
    manifest = json.loads((source / "manifest.json").read_text())
    manifest[R.MANIFEST_KEY] = request("surface", selections=EXPRESSIBLE["surface"]["selections"])
    (source / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(sys, "argv", ["cli", "run", str(source), "--handheld", "--jobs-dir", str(tmp_path / "jobs")])
    with pytest.raises(SystemExit):
        M("cli").main()
    assert "Surface mode is not supported yet" in capsys.readouterr().err
    (job_dir,) = (tmp_path / "jobs").iterdir()
    assert not (job_dir / "stages").exists() and not (job_dir / "hh").exists()


# --------------------------------------------------------------------------- milestone 2: several taps

def test_several_taps_on_the_seed_image_are_one_rigid_target():
    stated = R.parse(EXPRESSIBLE["multi_tap"])
    R.check_intent(stated)
    R.check_recording(stated, seed=SEED, pass_id=None, frame_ids={5})
    other_revision = R.parse(request(selections=[tap(), tap(id="s2", geometry={"point": [0.7, 0.6]},
                                                         image_revision="rectified-v2")]))
    with pytest.raises(R.RequestError) as refused:
        R.check_recording(other_revision, seed=SEED, pass_id=None, frame_ids={5})
    assert refused.value.status == 409 and "selections[1]" in refused.value.path
    first_not_seed = R.parse(request(selections=[tap(geometry={"point": [0.7, 0.6]}), tap(id="s2")]))
    with pytest.raises(R.RequestError) as refused:
        R.check_recording(first_not_seed, seed=SEED, pass_id=None, frame_ids={5})
    assert refused.value.code == "seed_disagrees"


@pytest.mark.default_off
def test_several_taps_are_refused_unless_the_experiment_is_on():
    from scanforge_server.config import settings
    assert settings.hh_multi_tap is False
    with pytest.raises(R.RequestError) as refused:
        R.check_intent(R.parse(EXPRESSIBLE["multi_tap"]))
    assert refused.value.status == 422 and "Several tapped objects are not supported yet" in refused.value.message
    R.check_intent(R.parse(request()))                     # one tap is unaffected
