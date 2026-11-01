"""BundleSDF route (docs/BUNDLESDF-ROUTE.md) on the CPU: route stage list and route-aware
resets/overrides/resume, dense RGB-D frame selection, the one-video upstream input (track-grid
K, depth registration, omission counts, cadence/gap), FAIL-skip result conversion, the textured
OBJ/MTL/PNG round trip through publish -> export, and the container runner/patch fragments.
No GPU results are simulated as BundleSDF output: native results here are hand-written."""
from __future__ import annotations

import importlib
import importlib.util
import io
import json
import sys
import textwrap
import threading
import types
import zipfile
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/bundlesdf"
PKG = "scanforge_server.handheld"
ROUTE_NAMES = ["ingest", "masks", "review", "bundlesdf", "orient", "export"]


def script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------------- route plumbing

@pytest.fixture()
def app_mod(tmp_path, monkeypatch):
    monkeypatch.setenv("SCANFORGE_HOME", str(tmp_path))
    for mod in [m for m in sys.modules if m.startswith("scanforge_server")]:
        del sys.modules[mod]
    return importlib.import_module("scanforge_server.app")


@pytest.fixture()
def hh(app_mod):
    return sys.modules[f"{PKG}.stages"]


def test_the_code_default_route_is_bundlesdf():
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "SCANFORGE_HH_ROUTE"}
    out = subprocess.run([sys.executable, "-c", "from scanforge_server.config import settings; print(settings.handheld_route)"],
                         env=env, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "bundlesdf"


def test_new_handheld_jobs_get_the_default_route_and_stored_jobs_stay_classic(app_mod, hh, monkeypatch):
    jobs = sys.modules["scanforge_server.jobs"]
    monkeypatch.setattr(jobs.settings, "handheld_route", "bundlesdf")
    job = app_mod.store.create("hh", "handheld")
    assert job["hh_route"] == "bundlesdf"
    assert jobs.stages_for(job) is hh.BUNDLESDF_STAGES
    assert jobs.stage_names_for(job) == ROUTE_NAMES
    assert "hh_route" not in app_mod.store.create("photos", "photos")
    assert app_mod.store.create("hh", "handheld", hh_route="classic")["hh_route"] == "classic"
    with pytest.raises(ValueError):
        app_mod.store.create("hh", "handheld", hh_route="nope")
    legacy = {"input_type": "handheld"}  # stored before routes existed
    assert hh.route(legacy) == "classic" and jobs.stages_for(legacy) is hh.HANDHELD_STAGES


def test_route_tables_are_complete(hh):
    assert [n for n, _, _ in hh.BUNDLESDF_STAGES] == ROUTE_NAMES
    assert sum(w for _, w, _ in hh.BUNDLESDF_STAGES) == pytest.approx(1.0)
    assert set(hh.BUNDLESDF_FUNCS) == set(ROUTE_NAMES) - {"review"}
    assert set(hh.BUNDLESDF_RESET_FROM) >= set(hh.RESET_FROM)  # every API edit has a route meaning
    assert set(hh.BUNDLESDF_RESET_FROM.values()) <= set(ROUTE_NAMES)
    job = {"input_type": "handheld", "hh_route": "bundlesdf"}
    assert hh.resolve("bundlesdf", job).__name__ == "st_bundlesdf"
    assert hh.resolve("export", job).__name__ == "st_export_textured"
    assert hh.resolve("export").__name__ == "st_export"
    assert hh.pose_stage(job) == "bundlesdf" and hh.pose_stage({}) == "poses"


def _finished_route_job(app_mod, **fields):
    job = app_mod.store.create("hh", "handheld", hh_route="bundlesdf")
    d = app_mod.store.dir(job["id"])
    (d / "stages").mkdir()
    for n in ROUTE_NAMES:
        (d / "stages" / f"{n}.done").touch()
    return app_mod.store.update(job["id"], {"status": "done", **fields})


@pytest.mark.parametrize("edit, stage, dropped", [
    ("review", "masks", True), ("component", "orient", False), ("orient", "export", False),
    ("scale", "export", False), ("poses", "bundlesdf", True), ("identity", "bundlesdf", True),
    ("evidence", "export", False), ("ingest", "ingest", True)])
def test_route_invalidate_resets_and_overrides(app_mod, hh, edit, stage, dropped):
    overrides = {"manual_scale": {"meters_per_unit": 1.01}, "orient_override": {"up_model": [0, 0, 1]}}
    job = _finished_route_job(app_mod, **overrides)
    assert hh.invalidate(app_mod.store, job["id"], edit) == stage
    markers = {p.stem for p in (app_mod.store.dir(job["id"]) / "stages").glob("*.done")}
    assert markers == set(ROUTE_NAMES[:ROUTE_NAMES.index(stage)])
    after = app_mod.store.get(job["id"])
    assert ("manual_scale" not in after and "orient_override" not in after) == dropped


def test_route_worker_runs_the_route_stages_in_order(app_mod, hh, monkeypatch):
    calls = []
    for name, spec in hh.BUNDLESDF_FUNCS.items():
        module, func = spec.split(":")
        m = types.ModuleType(f"{PKG}.{module}")

        def fn(ctx, _n=name):
            calls.append(_n)
            if _n == "masks":
                ctx.write_json("hh/seg/report.json", {"status": "ok", "counts": {"object": 1}})
        setattr(m, func, fn)
        monkeypatch.setitem(sys.modules, f"{PKG}.{module}", m)
    job = app_mod.store.create("hh", "handheld", auto_confirm=True, hh_route="bundlesdf")
    app_mod.worker.enqueue(job["id"])
    for _ in range(500):
        j = app_mod.store.get(job["id"])
        if j["status"] in ("done", "failed", "review") and app_mod.worker.current != job["id"]:
            break
        threading.Event().wait(.02)
    assert (j["status"], j["progress"], j["error"]) == ("done", 1.0, None)
    assert calls == ["ingest", "masks", "bundlesdf", "orient", "export"]
    assert {p.stem for p in (app_mod.store.dir(job["id"]) / "stages").glob("*.done")} == set(ROUTE_NAMES)


# ----------------------------------------------------------------------------- dense selection

def _rows(n, *, fps=60, depth_every=2, seed=0, phase=None):
    rows = []
    for i in range(n):
        depth = None
        if i % depth_every == 0 or depth_every == 1:
            depth = {"t": i / fps, "chunk": 0, "chunk_frame": i // depth_every, "dt_ms": 0.0}
        elif depth_every == 2:  # odd RGB frames pair with the previous depth sample, further away
            depth = {"t": (i - 1) / fps, "chunk": 0, "chunk_frame": (i - 1) // 2, "dt_ms": -1000 / fps}
        rows.append({"id": i, "t": i / fps, "depth": depth, "phase": phase, "sharpness": 1., "roi": None})
    return rows


def test_route_selection_is_the_depth_rate_stream(monkeypatch):
    from scanforge_server.config import Settings
    from scanforge_server.handheld import adapter
    cfg = Settings()
    rows = _rows(120)  # 2 s of 60 fps RGB with 30 fps depth
    fs, budget = adapter.select_route_frames(rows, 7, cfg)
    track = [f["id"] for f in fs if f["use"]["track"]]
    assert track == sorted({*range(0, 120, 2), 7})  # one RGB frame per depth sample, seed kept
    assert budget["route"] == "bundlesdf" and budget["rgbd_frames"] == 60
    assert budget["cadence_fps"] == pytest.approx(30, rel=.05) and not budget["thinned"]
    assert all(f["use"]["track"] for f in fs if f["use"]["pose"])
    cfg.hh_track_hard_cap = 30
    fs, budget = adapter.select_route_frames(rows, 7, cfg)
    assert budget["thinned"] and budget["track"] == 30 and 7 in [f["id"] for f in fs if f["use"]["track"]]
    assert budget["warnings"] and "thinned uniformly" in budget["warnings"][0]
    cfg.hh_track_hard_cap = 6
    from scanforge_server.pipeline.tools import ToolError
    with pytest.raises(ToolError, match="at least 10 RGB-D frames per second"):
        adapter.select_route_frames(rows, 7, cfg)
    with pytest.raises(ToolError, match="paired depth"):
        adapter.select_route_frames([dict(r, depth=None) for r in rows], 7, Settings())


# ----------------------------------------------------------------------------- input video

WORKING_K = [100, 0, 3.5, 0, 100, 2.5, 0, 0, 1]
TRACK_K = [[50, 0, 1.5], [0, 50, 1.0], [0, 0, 1]]


def route_job(tmp_path):
    """Working grid 8x6, tracking grid 4x3. Frames: 0, 1 usable (tracklet change between
    them), 2 identity lost, 3 no depth, 4 no object depth, 5, 6 usable, 7 not a tracking sample."""
    from scanforge_server.handheld import labels
    root = tmp_path / "job"
    rev = "0123456789abcdef"
    masks = root / f"hh/masks/{rev}"
    for p in [root / "hh/track", root / "hh/depth", masks / "labels_track", masks / "labels"]:
        p.mkdir(parents=True)
    (root / "hh/camera.json").write_text(json.dumps(dict(width=8, height=6, K=WORKING_K, model="PINHOLE")))
    (root / "hh/masks/current.json").write_text(json.dumps({"revision": rev}))
    frames = [dict(id=i, t=i / 30, depth=None if i == 3 else {"t": i / 30}, use={"track": i != 7, "pose": i in (0, 5)})
              for i in range(8)]
    (root / "hh/frames.json").write_text(json.dumps({"frames": frames, "tracking": {"width": 4, "height": 3}}))
    statuses = [dict(id=i, identity_status="lost" if i == 2 else "tracking", tracklet_id=0 if i == 0 else 1)
                for i in range(8)]
    (masks / "report.json").write_text(json.dumps({"frames": statuses}))
    (masks / "events.jsonl").write_text("")
    lab = np.array([[1, 1, 2, 0], [1, 1, 3, 0], [0, 0, 0, 0]], np.uint8)
    for i in range(8):
        Image.fromarray(np.full((3, 4, 3), 30 * i, np.uint8)).save(root / f"hh/track/f_{i:06d}.jpg")
        labels.save(masks / f"labels_track/f_{i:06d}.png", lab)
        z = np.full((3, 4), .5, np.float32)
        if i == 4:
            z[:2, :2] = 0
        np.savez(root / f"hh/depth/f_{i:06d}.npz", depth=z, valid=z > 0, K=np.array(TRACK_K, float))
    return root


def test_prepare_route_input_writes_one_video_on_the_track_grid(tmp_path):
    from scanforge_server.handheld.poses import bundlesdf_route as route
    root = route_job(tmp_path)
    manifest = route.prepare_route_input(root, root / "hh/work/input")
    assert manifest["route"] == "bundlesdf"
    assert manifest["components"] == [{"id": 0, "frame_ids": [0, 1, 5, 6], "tracklet_id": None}]
    seq = root / "hh/work/input/0"
    np.testing.assert_allclose(np.loadtxt(seq / "cam_K.txt"), TRACK_K)
    np.testing.assert_allclose(np.array(manifest["track_intrinsics"]["K"]).reshape(3, 3), TRACK_K)
    assert manifest["working_intrinsics"]["K"] == WORKING_K
    assert np.array(Image.open(seq / "depth/f_000000.png")).tolist() == [[500] * 4] * 3
    assert np.array(Image.open(seq / "masks/f_000000.png")).tolist() == [[255, 255, 0, 0], [255, 255, 0, 0], [0, 0, 0, 0]]
    assert np.array(Image.open(seq / "unavailable/f_000000.png")).tolist() == [[0, 0, 255, 0], [0, 0, 255, 0], [0] * 4]
    assert sorted(p.name for p in (seq / "rgb").iterdir()) == [f"f_{i:06d}.png" for i in (0, 1, 5, 6)]
    stream = manifest["stream"]
    assert stream["omitted"] == {"identity_not_tracking": 1, "no_paired_depth": 1, "no_valid_object_depth": 1}
    assert stream["tracking_frames"] == 7 and stream["input_frames"] == 4
    assert stream["cadence_fps"] == pytest.approx(15)
    assert stream["longest_gap_s"] == pytest.approx(4 / 30) and stream["longest_gap_after"] == 1
    assert manifest["excluded"]["7"] == "not_tracking_sample"
    assert f"hh/masks/0123456789abcdef/labels_track/f_000005.png" in manifest["input_fingerprint"]
    assert manifest["options"]["n_train_image"] == 500 and manifest["options"]["texture"] is True


def test_prepare_route_input_scales_K_and_depth_to_max_side(tmp_path):
    from scanforge_server.handheld.poses import bundlesdf_route as route
    root = route_job(tmp_path)
    manifest = route.prepare_route_input(root, root / "hh/work/input", {"max_side": 2})
    assert (manifest["intrinsics"]["width"], manifest["intrinsics"]["height"]) == (2, 2)
    expected = route._pixel_centre_scale(TRACK_K, (4, 3), (2, 2))
    np.testing.assert_allclose(np.loadtxt(root / "hh/work/input/0/cam_K.txt"), expected)
    assert np.array(Image.open(root / "hh/work/input/0/depth/f_000000.png")).shape == (2, 2)


def test_prepare_route_refuses_a_stream_thinned_below_min_fps_by_omissions(tmp_path):
    # Ingest accepted the recorded cadence; lost identity can still leave too few frames.
    from scanforge_server.handheld.poses import bundlesdf_route as route
    root = route_job(tmp_path)
    report = root / "hh/masks/0123456789abcdef/report.json"
    data = json.loads(report.read_text())
    for f in data["frames"]:
        if f["id"] in (1, 5):
            f["identity_status"] = "lost"
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="needs at least 10 fps"):
        route.prepare_route_input(root, root / "hh/work/input")


def test_prepare_route_requires_track_labels(tmp_path):
    import shutil
    from scanforge_server.handheld.poses import bundlesdf_route as route
    root = route_job(tmp_path)
    shutil.rmtree(root / "hh/masks/0123456789abcdef/labels_track")
    with pytest.raises(ValueError, match="labels_track"):
        route.prepare_route_input(root, root / "hh/work/input")


# ----------------------------------------------------------------------------- conversion

def textured_obj(folder: Path, offset=(0, 0, .4)):
    import trimesh
    mesh = trimesh.creation.box(extents=(.1, .06, .04))
    mesh.apply_translation(offset)
    uv = np.c_[np.linspace(0, 1, len(mesh.vertices)), np.linspace(1, 0, len(mesh.vertices))]
    texture = np.zeros((8, 8, 3), np.uint8)
    texture[:4] = (200, 30, 30)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(texture))
    folder.mkdir(parents=True, exist_ok=True)
    mesh.export(folder / "textured_mesh.obj")
    return mesh


def native_route(manifest, out: Path, *, refined=(0, 5), failed=(1,), first_failed=False):
    from scanforge_server.handheld.poses.bundlesdf import UPSTREAM_COMMIT
    textured_obj(out / "0")
    frames = []
    for fid in manifest["components"][0]["frame_ids"]:
        T = np.eye(4)
        T[0, 3] = fid * .001
        if fid in failed:
            frames.append({"id": fid, "failed": True, "reason": "trans_diff 0.02 too big, FAIL"})
        elif fid in refined:
            frames.append({"id": fid, "valid": True, "T_CO": T.reshape(-1).tolist()})
        else:
            frames.append({"id": fid, "valid": False, "tracking_T_CO": T.reshape(-1).tolist(),
                           "reason": "not_a_globally_refined_keyframe"})
    native = {"upstream_commit": UPSTREAM_COMMIT, "units": "m", "route": "bundlesdf", "deviations": ["d"],
              "components": [{"id": 0, "geometry": "0/textured_mesh.obj", "frames": frames,
                              "settings": {"SCANFORGE_N_TRAIN_IMAGE": "500"}, "processed": len(frames),
                              "first_frame_failed": first_failed}]}
    (out / "result.json").write_text(json.dumps(native))
    return native


def test_fail_frames_are_skipped_not_fatal_and_only_refined_poses_are_valid(tmp_path):
    from scanforge_server.handheld.poses import bundlesdf_route as route
    root = route_job(tmp_path)
    manifest = route.prepare_route_input(root, root / "hh/work/input")
    out = root / "hh/work/output"
    native_route(manifest, out)
    result = route.convert_route_output(manifest, out, {})
    assert [f.id for f in result.component_frames(0)] == [0, 5]
    one, six, two = result.frame(1), result.frame(6), result.frame(2)
    assert not one.valid and one.T_CO is None and one.diagnostics["reason"] == "tracking_failed"
    assert "too big" in one.diagnostics["detail"]
    assert not six.valid and six.component == 0 and six.diagnostics["reason"] == "tracking_pose_provisional"
    assert two.diagnostics["reason"] == "identity_not_tracking"
    d = result.component(0).diagnostics
    assert d["coverage"] == {"input_frames": 4, "refined_keyframes": 2, "tracked_frames": 3, "failed_frames": 1,
                             "refined_fraction": .5, "tracked_fraction": .75, "longest_fail_run": 1}
    assert d["failed_frames"] == [{"id": 1, "reason": "trans_diff 0.02 too big, FAIL"}]
    assert (d["scale_source"], d["export_scale_status"], d["validation_status"]) == ("metric_depth", "depth_metric", "none")
    assert result.component(0).geometry == {"file": "geometry/textured_mesh.obj", "units": "m"}
    assert d["texture_files"] == ["geometry/material.mtl", "geometry/material_0.png"]
    assert result.intrinsics["K"] == WORKING_K and d["inference_intrinsics"]["width"] == 4


@pytest.mark.parametrize("case, match", [("one_refined", "only 1 keyframe"), ("first_failed", "first frame"),
                                         ("no_texture", "no texture")])
def test_route_hard_failures(tmp_path, case, match):
    from scanforge_server.handheld.poses import bundlesdf_route as route
    root = route_job(tmp_path)
    manifest = route.prepare_route_input(root, root / "hh/work/input")
    out = root / "hh/work/output"
    native_route(manifest, out, refined=(0,) if case == "one_refined" else (0, 5), first_failed=case == "first_failed")
    if case == "no_texture":
        obj = out / "0/textured_mesh.obj"
        obj.write_text("".join(line for line in obj.read_text().splitlines(True) if not line.startswith("mtllib")))
    with pytest.raises((RuntimeError, ValueError), match=match):
        route.convert_route_output(manifest, out, {})


def _publish_route(tmp_path):
    from scanforge_server.handheld.poses import bundlesdf_route as route, contract
    root = route_job(tmp_path)
    manifest = route.prepare_route_input(root, root / "hh/work/input")
    out = root / "hh/work/output"
    native_route(manifest, out)
    result = route.convert_route_output(manifest, out, {})
    path = route.publish_route_result(root, manifest, out, result)
    contract.write_selected(root / "poses", "bundlesdf", result.revision, 0)
    return root, path, result


def test_publish_keeps_obj_mtl_png_under_original_names(tmp_path):
    from scanforge_server.handheld.poses import contract
    root, path, result = _publish_route(tmp_path)
    folder = path.parent
    assert sorted(p.name for p in (folder / "geometry").iterdir()) == ["material.mtl", "material_0.png", "textured_mesh.obj"]
    assert "mtllib material.mtl" in (folder / "geometry/textured_mesh.obj").read_text()
    assert (folder / "native_result.json").is_file()
    published = contract.read_revision(root / "poses", "bundlesdf", result.revision)
    assert published.component(0).diagnostics["route"] == "bundlesdf"


def test_stale_route_publication_refused(tmp_path):
    from scanforge_server.handheld.poses import bundlesdf_route as route
    root = route_job(tmp_path)
    manifest = route.prepare_route_input(root, root / "hh/work/input")
    out = root / "hh/work/output"
    native_route(manifest, out)
    result = route.convert_route_output(manifest, out, {})
    (root / "hh/masks/0123456789abcdef/labels_track/f_000005.png").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="inputs changed"):
        route.publish_route_result(root, manifest, out, result)


# ----------------------------------------------------------------------------- export

def _ctx(root, job=None):
    from scanforge_server.pipeline.stages import Context
    updates = {}
    return Context(root, dict(job or {}), threading.Event(), lambda *a: None, updates.update), updates


def test_textured_export_round_trip_same_transform_in_every_format(tmp_path):
    import trimesh
    from scanforge_server.handheld import export
    root, path, result = _publish_route(tmp_path)
    (root / "orient.json").write_text(json.dumps({"up": [0, -1, 0], "source": "upright_frames", "status": "ok"}))
    ctx, updates = _ctx(root)
    export.st_export_textured(ctx)
    out = root / "output"
    report = json.loads((out / "report.json").read_text())
    assert {"model.glb", "model_web.glb", "model_obj.zip", "model.stl", "thumbnail.jpg", "report.json"} <= set(report["files"])
    assert "model_evidence.glb" not in report["files"] and report["evidence"] is None
    assert report["usdz"] is None and "USDZ" in report["usdz_note"]
    assert (report["scale"]["scale_source"], report["scale"]["export_scale_status"]) == ("metric_depth", "depth_metric")
    assert report["scaled"] and report["output_units"] == "m" and report["output_units_per_model_unit"] == 1.0
    T = np.array(report["transform_model_to_output"])
    source = trimesh.load(path.parent / "geometry/textured_mesh.obj", force="mesh", process=False)
    expected = trimesh.transform_points(source.vertices, T)
    glb = trimesh.load(out / "model.glb", force="mesh", process=False)
    assert glb.visual.kind == "texture" and glb.visual.material is not None
    np.testing.assert_allclose(np.sort(glb.vertices, axis=0), np.sort(expected, axis=0), atol=1e-6)
    with zipfile.ZipFile(out / "model_obj.zip") as z:
        names = set(z.namelist())
        assert {"model.obj", "model.mtl"} <= names and any(n.endswith(".png") for n in names)
        obj = trimesh.load(io.BytesIO(z.read("model.obj")), file_type="obj", force="mesh", process=False)
    np.testing.assert_allclose(np.sort(obj.vertices, axis=0), np.sort(expected, axis=0), atol=1e-6)
    stl = trimesh.load(out / "model.stl", force="mesh")
    assert stl.extents.max() == pytest.approx(1000 * np.ptp(expected, axis=0).max(), rel=1e-6)
    # Up [0,-1,0] in the model is +Y in the output; the object stands on y=0.
    assert expected[:, 1].min() == pytest.approx(0, abs=1e-9)
    assert updates["result"]["scaled"] is True


def test_textured_export_applies_a_manual_scale(tmp_path):
    from scanforge_server.handheld import export
    root, _, _ = _publish_route(tmp_path)
    ctx, _ = _ctx(root, {"manual_scale": {"meters_per_unit": 1.1, "scale_source": "manual"}})
    export.st_export_textured(ctx)
    report = json.loads((root / "output/report.json").read_text())
    assert report["meters_per_unit"] == 1.1 and report["scale"]["validation_status"] == "manual_single_length"


def test_textured_export_refuses_a_classic_revision(tmp_path):
    from scanforge_server.handheld import export
    from scanforge_server.handheld.poses import contract as pc
    root = tmp_path / "job"
    result = pc.PoseResult(pc.backend_block("colmap_masked", "t", {}), "model", "similarity",
                           {"width": 8, "height": 6, "K": WORKING_K, "model": "PINHOLE"},
                           [pc.Component(0, 2, 1)], [pc.FramePose(i, 0, True, np.eye(4)) for i in range(2)])
    pc.write_revision(result, root / "poses", input_fingerprint={}, model_revisions={}, code_version="t")
    pc.write_selected(root / "poses", "colmap_masked", result.revision, 0)
    ctx, _ = _ctx(root)
    with pytest.raises(ValueError, match="no BundleSDF textured mesh"):
        export.st_export_textured(ctx)


# ----------------------------------------------------------------------------- container side

def runner(monkeypatch):
    monkeypatch.setitem(sys.modules, "patch_occ", script("patch_occ"))
    return script("runner")


def test_runner_route_environment_defaults_to_upstream(monkeypatch):
    r = runner(monkeypatch)
    env, deviations = r.route_environment({})
    assert env["SCANFORGE_FAIL_POLICY"] == "skip" and env["SCANFORGE_TEXTURE"] == "1"
    assert env["SCANFORGE_FREE_SPACE"] == "dilated" and env["SCANFORGE_N_TRAIN_IMAGE"] == "500"
    assert "SCANFORGE_N_RAND" not in env and env["SCANFORGE_REFINE_STEPS"] == "2000"
    assert deviations == r.FIXED_DEVIATIONS
    env, deviations = r.route_environment({"n_train_image": 128, "n_rand": 1024, "refine_steps": 50})
    assert env["SCANFORGE_N_RAND"] == "1024"
    assert {"n_train_image=128 (upstream 500)", "n_rand=1024 (upstream 2048)", "refine_steps=50 (upstream 2000)"} <= set(deviations)
    assert "SCANFORGE_KEYFRAME_MIN_ROT" not in env and "SCANFORGE_ONLINE_DOWN_SCALE" not in env
    env, deviations = r.route_environment({"keyframe_min_rot": 10, "online_down_scale": 2})
    assert env["SCANFORGE_KEYFRAME_MIN_ROT"] == "10" and env["SCANFORGE_ONLINE_DOWN_SCALE"] == "2"
    assert {"keyframe_min_rot=10 (upstream 5)", "online_down_scale=2 (upstream 1)"} <= set(deviations)
    env, deviations = r.route_environment({"keyframe_min_rot": 5, "online_down_scale": 1})
    assert deviations == r.FIXED_DEVIATIONS
    assert r.CLASSIC_ENV["SCANFORGE_FAIL_POLICY"] == "raise" and r.CLASSIC_ENV["SCANFORGE_TEXTURE"] == "0"


def test_runner_collects_fail_reasons_and_route_frames(monkeypatch, tmp_path):
    r = runner(monkeypatch)
    reasons = r.FailReasons()
    for line in ["INFO process frame f_000001", "trans_diff 0.0213367 too big, FAIL",
                 "INFO process frame f_000002", "all good", "INFO process frame f_000003",
                 "frame f_000003 has not suitable ref_frame, mark as FAIL"]:
        reasons(line)
    assert reasons.reasons == {"f_000001": "trans_diff 0.0213367 too big, FAIL",
                               "f_000003": "frame f_000003 has not suitable ref_frame, mark as FAIL"}
    (tmp_path / "ob_in_cam").mkdir()
    np.savetxt(tmp_path / "ob_in_cam/f_000002.txt", np.eye(4))
    (tmp_path / "scanforge_track.json").write_text(json.dumps({"frames": ["f_000000", "f_000001", "f_000002", "f_000003"],
                                                                "failed": ["f_000001", "f_000003"]}))
    (tmp_path / "scanforge_refined.json").write_text(json.dumps({"frames": [{"name": "f_000000", "T_CO": np.eye(4).ravel().tolist()}]}))
    frames, track = r.route_frames(tmp_path, [0, 1, 2, 3], reasons.reasons)
    assert track == {"processed": 4, "first_frame_failed": False}
    assert frames[0]["valid"] and frames[1]["failed"] and frames[3]["reason"].endswith("mark as FAIL")
    assert frames[2] == {"id": 2, "valid": False, "tracking_T_CO": np.eye(4).ravel().tolist(),
                         "reason": "not_a_globally_refined_keyframe"}


def test_runner_runs_upstream_in_scratch_and_exports_results_and_debug_tree(monkeypatch, tmp_path):
    import tarfile
    r = runner(monkeypatch)
    native = tmp_path / "scratch/0"
    (native / "ob_in_cam").mkdir(parents=True)
    (native / "f_000001/nerf").mkdir(parents=True)
    for name in ["textured_mesh.obj", "material.mtl", "material_0.png", "scanforge_track.json",
                 "scanforge_refined.json", "ob_in_cam/f_000001.txt", "f_000001/f_000001_match_f_000000_BA_uvs.txt",
                 "f_000001/nerf/config.yml"]:
        (native / name).write_text(name)
    dest = tmp_path / "output/0"
    r.export_scratch(native, dest)
    assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()) == [
        r.DEBUG_ARCHIVE, "material.mtl", "material_0.png", "ob_in_cam/f_000001.txt", "scanforge_refined.json",
        "scanforge_track.json", "textured_mesh.obj"]
    with tarfile.open(dest / r.DEBUG_ARCHIVE) as tar:   # the whole upstream tree, unchanged
        assert tar.extractfile("0/f_000001/nerf/config.yml").read() == b"f_000001/nerf/config.yml"
        assert "0/f_000001/f_000001_match_f_000000_BA_uvs.txt" in tar.getnames()
    # A run that died before upstream created its folder still leaves an (empty) output dir.
    r.export_scratch(tmp_path / "missing", tmp_path / "output/1")
    assert (tmp_path / "output/1").is_dir()

    # A failed archive (diagnostics only) is reported, leaves no partial file and keeps the results.
    def broken_tar(*a, **k):
        raise OSError("No space left on device")
    with monkeypatch.context() as m:
        m.setattr(tarfile, "open", broken_tar)
        r.export_scratch(native, tmp_path / "output/2")
    assert sorted(p.name for p in (tmp_path / "output/2").iterdir()) == [
        "material.mtl", "material_0.png", "ob_in_cam", "scanforge_refined.json", "scanforge_track.json", "textured_mesh.obj"]

    calls = []

    def fake_run_checked(args, on_line=None, fail=None, **kwargs):
        out = Path(args[args.index("--out_folder") + 1])
        calls.append(out)
        (out / "ob_in_cam").mkdir(parents=True)
        np.savetxt(out / "ob_in_cam/f_000001.txt", np.eye(4))
        (out / "scanforge_track.json").write_text(json.dumps({"frames": ["f_000000", "f_000001"], "failed": []}))
        (out / "scanforge_refined.json").write_text(json.dumps({"frames": [{"name": "f_000000", "T_CO": np.eye(4).ravel().tolist()}]}))
        if fail:
            raise RuntimeError(fail)

    def work_dir(name):
        work = tmp_path / name
        (work / "input").mkdir(parents=True)
        (work / "input/manifest.json").write_text(json.dumps({"route": "bundlesdf", "components": [{"id": 0, "frame_ids": [0, 1]}]}))
        return work
    monkeypatch.setattr(r, "run_checked", fake_run_checked)
    monkeypatch.setattr(r.re, "fullmatch", lambda *a: True)   # tmp_path is not a Linux path on Windows
    # Success: upstream writes only to scratch; results, tracking poses and the archive are exported.
    monkeypatch.setattr(r, "SCRATCH", tmp_path / "scratch_ok")
    work = work_dir("work_ok")
    r.run(work, "/opt/BundleSDF")
    assert calls == [tmp_path / "scratch_ok/0"]
    result = json.loads((work / "output/result.json").read_text())
    assert [f.get("valid") for f in result["components"][0]["frames"]] == [True, False]
    assert result["components"][0]["frames"][1]["tracking_T_CO"] == np.eye(4).ravel().tolist()
    assert (work / "output/0" / r.DEBUG_ARCHIVE).is_file()
    # Upstream failure: still exported (the debug tree is the diagnosis), upstream's error propagates.
    monkeypatch.setattr(r, "SCRATCH", tmp_path / "scratch_fail")
    monkeypatch.setattr(r, "run_checked", lambda args, **k: fake_run_checked(args, fail="worker died"))
    work = work_dir("work_fail")
    with pytest.raises(RuntimeError, match="worker died"):
        r.run(work, "/opt/BundleSDF")
    assert (work / "output/0/scanforge_track.json").is_file() and (work / "output/0" / r.DEBUG_ARCHIVE).is_file()
    # Upstream AND export fail: upstream's error is the one raised, not the export's.
    monkeypatch.setattr(r, "SCRATCH", tmp_path / "scratch_both")

    def broken_export(native, dest):
        raise OSError("disk full")
    monkeypatch.setattr(r, "export_scratch", broken_export)
    with pytest.raises(RuntimeError, match="worker died"):
        r.run(work_dir("work_both"), "/opt/BundleSDF")
    # The scratch root must not overlap the exported work dir.
    work = work_dir("work_overlap")
    monkeypatch.setattr(r, "SCRATCH", work / "scratch")
    with pytest.raises(ValueError, match="must not overlap"):
        r.run(work, "/opt/BundleSDF")


def test_runner_scratch_path_must_be_shell_safe(monkeypatch):
    r = runner(monkeypatch)
    monkeypatch.setattr(r, "SCRATCH", PurePosixPath("/tmp/scratch; rm -rf x"))
    with pytest.raises(ValueError, match="shell metacharacters"):
        r.scratch_dir(PurePosixPath("/job"))
    monkeypatch.setattr(r, "SCRATCH", PurePosixPath("/tmp/scanforge-route"))
    assert r.scratch_dir(PurePosixPath("/job")) == PurePosixPath("/tmp/scanforge-route")
    with pytest.raises(ValueError, match="must not overlap"):
        r.scratch_dir(PurePosixPath("/tmp"))


def test_route_patch_checks_exact_snippets_and_drift():
    patch = script("patch_route")
    exact = script("patch_occ").patched_text
    for name, before, after in patch.PATCHES:
        assert exact(before, before, after) == after
        assert exact(after, before, after) == after
        with pytest.raises(ValueError, match="upstream drift"):
            exact("different upstream revision", before, after)
    # Every route hunk starts from text the earlier ScanForge patches produced or upstream kept.
    occ = script("patch_occ")
    produced = "\n".join(after for _, _, after in occ.PATCHES) + script("patch_continual").EXPORT_AFTER
    for before in [b for n, b, _ in patch.PATCHES if "tracker.run(" in b or "N_rand" in b or "n_train_image" in b
                   or "get_texture=False" in b or "self.masks[frame_id]" in b]:
        assert before.strip().splitlines()[-1].strip() in produced


def _fail_fragment(policy, statuses, monkeypatch):
    patch = script("patch_route")
    fragment = next(after for _, before, after in patch.PATCHES if "refusing an unverified connection" in before)
    monkeypatch.setenv("SCANFORGE_FAIL_POLICY", policy)
    import os
    finished = []
    state = SimpleNamespace(_status=0)
    tracker = SimpleNamespace(bundler=SimpleNamespace(_newframe=state), on_finish=lambda: finished.append(True))
    scope = dict(os=os, my_cpp=SimpleNamespace(Frame=SimpleNamespace(FAIL=1)), scanforge_frames=[],
                 scanforge_failed=[], color=None, depth=None, K=None, mask=None, occ_mask=None, pose_in_model=None)
    for i, status in enumerate(statuses):
        tracker.run = lambda *a, _s=status, **k: setattr(state, "_status", _s)
        exec(textwrap.dedent(fragment), dict(scope, tracker=tracker, id_str=f"f_{i:06d}"))
    return scope, finished


def test_fail_frames_continue_like_upstream(monkeypatch):
    scope, finished = _fail_fragment("skip", [0, 1, 0, 1, 1, 0], monkeypatch)
    assert scope["scanforge_failed"] == ["f_000001", "f_000003", "f_000004"]
    assert len(scope["scanforge_frames"]) == 6 and not finished
    with pytest.raises(RuntimeError, match="first frame"):
        _fail_fragment("skip", [1, 0], monkeypatch)
    with pytest.raises(RuntimeError, match="refusing an unverified connection"):
        _fail_fragment("raise", [0, 1], monkeypatch)


def test_free_space_uses_the_dilated_mask_unless_classic(monkeypatch):
    import os
    patch = script("patch_route")
    fragment = next(after for name, _, after in patch.PATCHES if name == "nerf_runner.py" and "FREE_SPACE" in after)

    def rays(policy):
        monkeypatch.setenv("SCANFORGE_FREE_SPACE", policy)
        scope = dict(np=np, os=os, self=SimpleNamespace(masks=np.array([[[1, 0], [0, 1]]]), H=2, W=2),
                     frame_id=0, mask=np.ones((2, 2)))
        exec(textwrap.dedent(fragment), scope)
        return list(zip(scope["vs"].tolist(), scope["us"].tolist()))
    assert len(rays("dilated")) == 4           # background rays stay free-space supervision
    assert rays("object_only") == [(0, 0), (1, 1)]


def test_memory_overrides_keep_upstream_unless_set(monkeypatch):
    helper = script("scanforge_route")
    for name in ("SCANFORGE_N_RAND", "SCANFORGE_CHUNK", "SCANFORGE_NETCHUNK"):
        monkeypatch.delenv(name, raising=False)
    assert helper.memory_overrides({"N_rand": 2048, "chunk": 9, "netchunk": 7}) == {"N_rand": 2048, "chunk": 9, "netchunk": 7}
    monkeypatch.setenv("SCANFORGE_N_RAND", "512")
    assert helper.memory_overrides({"N_rand": 2048})["N_rand"] == 512


def test_trimesh5_compat_fragments_run_on_the_installed_trimesh():
    import trimesh
    patch = script("patch_route")
    mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 2, 2]],
                           faces=[[0, 1, 2], [0, 1, 2], [0, 0, 1]], process=False)
    for name, _, after in patch.PATCHES:
        if "update_faces" in after:
            lines = [line for line in textwrap.dedent(after).splitlines() if "update_faces" in line]
            scope = {"mesh": mesh.copy()}
            exec("\n".join(lines), scope)
            assert len(scope["mesh"].faces) == (1 if "nondegenerate" in after else 2)


def test_stage_selects_the_revision_and_reports_coverage(tmp_path, monkeypatch):
    from scanforge_server.handheld import bundlesdf_stage
    from scanforge_server.handheld.poses import bundlesdf_route as route, contract
    from scanforge_server.pipeline.tools import ToolError
    root = route_job(tmp_path)

    def fake_run(job_dir, cfg, progress=None, cancel=None):
        assert cfg["n_train_image"] == 500 and cfg["refine_steps"] == 7
        manifest = route.prepare_route_input(job_dir, Path(job_dir) / "hh/work/input", cfg)
        out = Path(job_dir) / "hh/work/output"
        native_route(manifest, out)
        result = route.convert_route_output(manifest, out, cfg)
        route.publish_route_result(job_dir, manifest, out, result)
        return result
    monkeypatch.setattr(route, "run_route", fake_run)
    monkeypatch.setattr(route, "image_id", lambda cfg=None: "sha256:test")
    ctx, updates = _ctx(root, {"input_type": "handheld", "hh_route": "bundlesdf", "bundlesdf_config": {"refine_steps": 7}})
    result = bundlesdf_stage.st_bundlesdf(ctx)
    assert contract.read_selected(root / "poses") == {"backend": "bundlesdf", "revision": result.revision,
                                                      "component": 0, "pass": 1, "manual": False}
    record = json.loads((root / "stages/bundlesdf.json").read_text())
    assert record["model_revisions"]["bundlesdf_image"] == "sha256:test"
    assert record["config"] == {"route": "bundlesdf", "bundlesdf": route.route_config({"refine_steps": 7})}
    assert any(p.startswith(f"poses/bundlesdf/{result.revision}/") for p in record["outputs"])
    assert updates["handheld"]["bundlesdf"]["coverage"]["failed_frames"] == 1
    assert any("lost track of 1 of 4 frames" in w for w in ctx.warnings)

    def blocked(*a, **k):
        raise route.EnvironmentBlocked("not evaluated — environment blocked: docker unavailable")
    monkeypatch.setattr(route, "run_route", blocked)
    ctx, _ = _ctx(root, {"input_type": "handheld", "hh_route": "bundlesdf"})
    with pytest.raises(ToolError, match="BundleSDF is not available"):
        bundlesdf_stage.st_bundlesdf(ctx)


def test_route_orient_uses_provisional_tracking_poses_of_the_upright_phase(tmp_path, monkeypatch):
    from scanforge_server.handheld import orient
    root, _, _ = _publish_route(tmp_path)
    table = json.loads((root / "hh/frames.json").read_text())
    for f in table["frames"]:
        f["phase"] = "upright" if f["id"] == 6 else "scan"  # 6 has only a tracking pose
    (root / "hh/frames.json").write_text(json.dumps(table))
    camera = json.loads((root / "hh/camera.json").read_text())
    (root / "hh/camera.json").write_text(json.dumps({**camera, "camera_position": "back"}))
    monkeypatch.setattr(orient, "gravity_in_camera", lambda frame, position: np.array([0., 1., 0.]))
    ctx, _ = _ctx(root, {"input_type": "handheld", "hh_route": "bundlesdf"})
    orient.st_orient(ctx)
    report = json.loads((root / "orient.json").read_text())
    assert report["status"] == "ok" and report["frames_used"] == [6]
    np.testing.assert_allclose(report["up"], [0, -1, 0])
    assert report["upright_pose_source"] == "refined_and_provisional_tracking"


# ----------------------------------------------------------------------------- memory phases (verify_route)

def test_phase_markers_precede_each_phase_setup(capsys):
    from scanforge_server.handheld.poses import bundlesdf_route as route
    helper, patch, verify = script("scanforge_route"), script("patch_route"), script("verify_route")
    assert helper.PHASE_MARKER == route.PHASE_MARKER == verify.PHASE_MARKER
    assert helper.PHASES == verify.PHASES == ("tracking", "global_refinement", "texturing")
    helper.phase("texturing")
    assert capsys.readouterr().out == "SCANFORGE_PHASE texturing\n"
    with pytest.raises(ValueError):
        helper.phase("other")
    setups = {"tracking": "tracker = BundleSdf(cfg_track_dir=cfg_track_dir, cfg_nerf_dir=cfg_nerf_dir, start_nerf_keyframes=5, use_gui",
              "global_refinement": "run_one_video_global_nerf(out_folder=out_folder)",
              "texturing": "mesh = nerf.mesh_texture_from_train_images("}
    for name, setup in setups.items():
        after = next(a for _, _, a in patch.PATCHES if f"phase('{name}')" in a)
        assert after.index(f"phase('{name}')") < after.index(setup)
        assert verify.marker_phase(f"SCANFORGE_PHASE {name}\n") == name
    # upstream's own messages come after the setup and no longer switch phases
    assert verify.marker_phase("Start training") is None and verify.marker_phase("project train_images 0/5") is None


def test_memory_sampler_reads_only_the_current_attempts_log(tmp_path):
    verify = script("verify_route")
    work = tmp_path / "hh/bundlesdf_work"
    (work / "route-old").mkdir(parents=True)
    (work / "route-old/run.log").write_text("SCANFORGE_PHASE texturing\n")
    sampler = verify.MemorySampler(tmp_path, tmp_path / "memory.csv")
    sampler._advance_phase()
    assert sampler.phase == "startup" and sampler.log is None   # previous attempt ignored
    (work / "route-new").mkdir()
    log = work / "route-new/run.log"
    log.write_bytes(b"process frame f_000000\nSCANFORGE_PHASE tracking\nSCANFORGE_PHASE glob")
    sampler._advance_phase()
    assert sampler.phase == "tracking" and sampler.log == log
    with log.open("ab") as out:
        out.write(b"al_refinement\nStart training\n")
    sampler._advance_phase()
    assert sampler.phase == "global_refinement"
    with log.open("ab") as out:
        out.write(b"SCANFORGE_PHASE tracking\n")          # never moves backwards
    sampler._advance_phase()
    assert sampler.phase == "global_refinement"


# ----------------------------------------------------------------------------- honest surface wiring

def test_route_conversion_reports_insufficient_support_and_keeps_the_native_mesh(tmp_path):
    from scanforge_server.handheld import bundlesdf_stage
    from scanforge_server.handheld.poses import bundlesdf_route as route
    root = route_job(tmp_path)
    manifest = route.prepare_route_input(root, root / "hh/work/input")
    out = root / "hh/work/output"
    native_route(manifest, out)
    result = route.convert_route_output(manifest, out, {})   # 4x3 frames: nothing survives erosion
    support = result.component(0).diagnostics["surface_support"]
    assert support["status"] == "insufficient_support" and support["unclipped"] == "geometry/textured_mesh.obj"
    assert result.component(0).geometry["file"] == "geometry/textured_mesh.obj"
    assert any("supported by observed object depth" in w for w in bundlesdf_stage.warnings_for(result))
    import shutil
    shutil.rmtree(root / "hh/work/input/0/depth")
    with pytest.raises(ValueError, match="input is missing"):
        route.convert_route_output(manifest, out, {})


def test_route_publishes_the_supported_mesh_and_keeps_the_unclipped_one(tmp_path, monkeypatch):
    import shutil
    from scanforge_server.handheld import export
    from scanforge_server.handheld.poses import bundlesdf_route as route, contract, surface_support
    calls = {}

    def fake_clip(obj_path, destination, sequence, poses, K, params=None):
        calls.update(sequence=sequence, poses=sorted(poses), K=K)
        lines = obj_path.read_text().splitlines()
        shutil.copyfile(obj_path, destination)
        return {"status": "applied", "file": destination.name, "removed_area_fraction": .25,
                "removed_face_fraction": .3, "faces": sum(l.startswith("f ") for l in lines), "faces_removed": 0,
                "vertices": 8, "vertices_supported": 8, "vertices_kept": 8, "frames": len(poses),
                "pose_source": "global_refinement", "observed_points": 10, "params": {}}
    monkeypatch.setattr(surface_support, "clip_unsupported", fake_clip)
    root, path, result = _publish_route(tmp_path)
    assert calls["poses"] == [0, 5] and calls["sequence"] == root / "hh/work/input/0"
    assert calls["K"] == result.component(0).diagnostics["inference_intrinsics"]["K"]
    comp = result.component(0)
    assert comp.geometry["file"] == "geometry/textured_mesh_supported.obj"
    assert comp.diagnostics["surface_support"]["unclipped"] == "geometry/textured_mesh.obj"
    assert sorted(p.name for p in (path.parent / "geometry").iterdir()) == [
        "material.mtl", "material_0.png", "textured_mesh.obj", "textured_mesh_supported.obj"]
    published = contract.read_revision(root / "poses", "bundlesdf", result.revision)
    assert published.component(0).geometry["file"] == "geometry/textured_mesh_supported.obj"
    ctx, _ = _ctx(root)
    export.st_export_textured(ctx)
    report = json.loads((root / "output/report.json").read_text())
    assert report["texture"]["source"] == "geometry/textured_mesh_supported.obj"
    assert report["surface_support"]["status"] == "applied"
    assert report["surface_support"]["removed_area_fraction"] == .25
    assert report["surface_support"]["unclipped"] == "geometry/textured_mesh.obj"


def test_tool_log_shows_each_line_while_the_tool_runs(tmp_path):
    """The memory sampler follows run.log during the run: a quiet phase after a marker must not
    leave the marker in a file buffer (verify_route saw no global_refinement samples)."""
    from scanforge_server.pipeline.tools import run
    log = tmp_path / "run.log"
    seen = []

    def on_line(line):
        if line.startswith("SCANFORGE_PHASE"):
            seen.append(line.strip() in log.read_text(encoding="utf-8").splitlines())
    run([sys.executable, "-u", "-c", "import time; print('SCANFORGE_PHASE global_refinement'); time.sleep(.3); print('x')"],
        log, on_line=on_line)
    assert seen == [True]


def test_textured_export_declares_its_own_provenance():
    # The decorator once sat on a helper, so the stage inherited classic export inputs and a
    # changed thumbnail source or pose revision could resume a stale export.
    from scanforge_server.handheld import export
    spec = export.st_export_textured.__provenance__
    assert {"orient.json", "poses", "hh/seg/thumbs", "hh/review", "images"} <= set(spec["inputs"])
    assert spec["outputs"] == ["output"]
    assert not hasattr(export._support_report, "__provenance__")


def test_refined_poses_are_exported_in_the_mesh_gauge_even_with_a_large_anchor_offset(tmp_path):
    """Upstream right-multiplies poses by the frame-0 anchor offset but moves the mesh from the
    left; the exported pose must map MESH points to what the camera saw."""
    from scipy.spatial.transform import Rotation
    patch = script("patch_route")
    fragment = next(after for _, before, after in patch.PATCHES if "scanforge_refined.json" in before)
    rng = np.random.default_rng(3)
    def rigid(scale):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec(rng.normal(size=3) * scale).as_matrix()
        T[:3, 3] = rng.normal(size=3) * .1
        return T
    F = np.diag([1., -1., -1., 1.])                          # glcam_in_cvcam
    X = [rigid(1.) for _ in range(3)]                         # optimised gl cam_in_ob (pre-anchor)
    original = [rigid(1.) for _ in range(3)]                  # tracking gl cam_in_ob
    O = np.linalg.inv(X[0]) @ original[0]                     # upstream's anchor offset (large here)
    scope = dict(np=np, glcam_in_cvcam=F, offset=O, frame_ids=["f_000000", "f_000001", "f_000002"],
                 optimized_cvcam_in_obs=[x @ O @ F for x in X], cam_in_obs=[o @ F for o in original],
                 self=SimpleNamespace(debug_dir=str(tmp_path)))
    exec(textwrap.dedent(fragment), scope)
    out = json.loads((tmp_path / "scanforge_refined.json").read_text())
    assert out["gauge"] == "mesh" and np.allclose(np.reshape(out["offset"], (4, 4)), O)
    w = np.r_[rng.normal(size=3) * .05, 1.]                  # a surface point before mesh_to_real_world
    mesh_point = O @ w                                        # mesh_to_real_world applies the offset
    for frame, x in zip(out["frames"], X):
        seen = F @ np.linalg.inv(x) @ w                       # what that camera observed (OpenCV frame)
        assert np.allclose(np.reshape(frame["T_CO"], (4, 4)) @ mesh_point, seen)
        assert not np.allclose(np.reshape(frame["upstream_T_CO"], (4, 4)) @ mesh_point, seen)


def test_tracking_poses_are_moved_into_the_mesh_gauge(monkeypatch, tmp_path):
    r = runner(monkeypatch)
    O = np.eye(4)
    O[:3, 3] = [.01, .02, .03]
    T = np.eye(4)
    T[:3, 3] = [0, 0, .4]
    (tmp_path / "ob_in_cam").mkdir()
    np.savetxt(tmp_path / "ob_in_cam/f_000001.txt", T)
    (tmp_path / "scanforge_track.json").write_text(json.dumps({"frames": ["f_000000", "f_000001"], "failed": []}))
    (tmp_path / "scanforge_refined.json").write_text(json.dumps({"offset": O.ravel().tolist(), "frames": [
        {"name": "f_000000", "T_CO": np.eye(4).ravel().tolist()}]}))
    frames, info = r.route_frames(tmp_path, [0, 1], {})
    assert np.allclose(np.reshape(frames[1]["tracking_T_CO"], (4, 4)), T @ np.linalg.inv(O))
    assert info["refinement_offset"] == O.ravel().tolist()


def test_video_starts_at_the_first_whole_view(tmp_path):
    """Leading frames whose object is cut by the border or small are left out; later ones stay."""
    from scanforge_server.handheld import labels
    from scanforge_server.handheld.poses.bundlesdf_route import _lead_start, route_config
    masks = tmp_path / "masks"
    (masks / "labels_track").mkdir(parents=True)
    def frame(fid, box):
        lab = np.zeros((60, 80), np.uint8)
        y0, y1, x0, x1 = box
        lab[y0:y1, x0:x1] = labels.OBJECT
        labels.save(masks / f"labels_track/f_{fid:06d}.png", lab)
    frame(0, (40, 60, 30, 50))       # cut by the bottom border
    frame(1, (20, 26, 30, 36))       # whole but tiny
    frame(2, (15, 40, 25, 50))       # first whole view
    frame(3, (0, 20, 30, 50))        # later border cut: not a lead frame
    frame(4, (15, 40, 25, 50))
    frames = [{"id": i, "t": i, "use": {"track": True}} for i in range(5)]
    statuses = {i: {"id": i, "identity_status": "tracking", "tracklet_id": "t0"} for i in range(5)}
    assert _lead_start(frames, statuses, masks, (80, 60), route_config({"lead_min_area_fraction": .7})) == 2
    statuses[2]["identity_status"] = "uncertain"
    assert _lead_start(frames, statuses, masks, (80, 60), route_config({"lead_min_area_fraction": .7})) == 4


def test_stage_retries_an_inconsistent_registration_and_keeps_the_most_consistent(tmp_path, monkeypatch):
    from scanforge_server.handheld import bundlesdf_stage
    from scanforge_server.handheld.poses import bundlesdf_route as route, contract
    root = route_job(tmp_path)
    outcomes = iter([("inconsistent", .12), ("inconsistent", .40), ("consistent", .93)])
    calls = []

    def fake_run(job_dir, cfg, progress=None, cancel=None):
        n = len(calls)
        manifest = route.prepare_route_input(job_dir, Path(job_dir) / f"hh/work{n}/input", cfg)
        out = Path(job_dir) / f"hh/work{n}/output"
        native_route(manifest, out)
        result = route.convert_route_output(manifest, out, cfg)
        status, fraction = next(outcomes)
        result.component(0).diagnostics["registration"] = {"status": status, "agreeing_fraction": fraction,
                                                          "agree_mm": 5.0, "longest_disagreeing_span": [1, 2]}
        result.revision = f"{n:016x}"
        calls.append(result.revision)
        progress(.5, "Tracking frame 1/4")
        return result
    monkeypatch.setattr(route, "run_route", fake_run)
    monkeypatch.setattr(route, "image_id", lambda cfg=None: "sha256:test")
    monkeypatch.setattr(contract, "write_selected", lambda poses, backend, revision, component, pass_number: calls.append(("selected", revision)))
    monkeypatch.setattr(bundlesdf_stage, "declare", lambda *a, **k: None)
    texts = []
    ctx, updates = _ctx(root, {"input_type": "handheld", "hh_route": "bundlesdf"})
    ctx.progress = lambda f, text="": texts.append(text)
    bundlesdf_stage.st_bundlesdf(ctx)
    # Default 2 attempts: both inconsistent, the more consistent (40 %) is selected.
    assert calls[:2] == ["0" * 16, "0" * 15 + "1"] and ("selected", "0" * 15 + "1") in calls
    assert any("attempt 2/2" in t for t in texts)
    assert [t["agreeing_fraction"] for t in updates["handheld"]["bundlesdf"]["attempts"]] == [.12, .40]
    assert any("ran 2 times" in w and "12%, 40%" in w for w in ctx.warnings)
    assert any("disagree with its own surface" in w for w in ctx.warnings)


def test_runner_finds_a_dead_worker_as_a_zombie_child(monkeypatch, tmp_path):
    r = runner(monkeypatch)
    proc = tmp_path / "proc"
    for pid, comm, state, ppid in ((60, "python", "S", 1), (130, "python (nerf)", "Z", 60),
                                   (131, "sh", "Z", 99), (93, "python", "S", 60)):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "stat").write_text(f"{pid} ({comm}) {state} {ppid} 0 0 0")
    assert r.zombie_children(60, proc) == {130}
    assert r.zombie_children(99, proc) == {131}
    assert r.zombie_children(1, proc) == set()


def test_stage_retries_with_lighter_settings_when_a_worker_dies(tmp_path, monkeypatch):
    from scanforge_server.handheld import bundlesdf_stage
    from scanforge_server.handheld.poses import bundlesdf_route as route, contract
    root = route_job(tmp_path)
    seen = []

    def fake_run(job_dir, cfg, progress=None, cancel=None):
        seen.append((cfg["keyframe_min_rot"], cfg["online_down_scale"]))
        if len(seen) == 1:
            raise route.WorkerDied("a BundleSDF worker died without a traceback")
        manifest = route.prepare_route_input(job_dir, Path(job_dir) / "hh/work/input", cfg)
        out = Path(job_dir) / "hh/work/output"
        native_route(manifest, out)
        result = route.convert_route_output(manifest, out, cfg)
        result.component(0).diagnostics["registration"] = {"status": "consistent", "agreeing_fraction": .95}
        result.revision = "0" * 16
        return result
    monkeypatch.setattr(route, "run_route", fake_run)
    monkeypatch.setattr(route, "image_id", lambda cfg=None: "sha256:test")
    monkeypatch.setattr(contract, "write_selected", lambda *a, **k: None)
    monkeypatch.setattr(bundlesdf_stage, "declare", lambda *a, **k: None)
    ctx, updates = _ctx(root, {"input_type": "handheld", "hh_route": "bundlesdf"})
    bundlesdf_stage.st_bundlesdf(ctx)
    assert seen == [(10, 2), (15, 4)]
    assert [t["status"] for t in updates["handheld"]["bundlesdf"]["attempts"]] == ["worker_died", "consistent"]
    assert any("ran out of GPU memory and was rerun" in w and "15 deg" in w for w in ctx.warnings)

    def always_dies(job_dir, cfg, progress=None, cancel=None):
        raise route.WorkerDied("dead")
    monkeypatch.setattr(route, "run_route", always_dies)
    ctx, _ = _ctx(root, {"input_type": "handheld", "hh_route": "bundlesdf"})
    from scanforge_server.pipeline.tools import ToolError
    with pytest.raises(ToolError, match="out of GPU memory on every attempt"):
        bundlesdf_stage.st_bundlesdf(ctx)
