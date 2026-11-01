"""CPU contract tests; the opt-in smoke test never substitutes simulated GPU results."""
import importlib.util
import json
import os
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

# This checkout has no registered slow marker yet; keep the requested marker
# without emitting a collection-time warning or changing another builder's config.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", pytest.PytestUnknownMarkWarning)
    slow = pytest.mark.slow


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/bundlesdf"


def backend():
    from scanforge_server.handheld.poses import bundlesdf
    return bundlesdf


def job(tmp_path):
    root = tmp_path / "job"
    masks = root / "hh/masks/0123456789abcdef"
    for p in [root / "images", root / "hh/depth", masks / "labels"]:
        p.mkdir(parents=True)
    K = [100, 0, 1.5, 0, 110, .5, 0, 0, 1]
    (root / "hh/camera.json").write_text(json.dumps(dict(width=4, height=2, K=K, model="PINHOLE")))
    (root / "hh/masks/current.json").write_text('{"revision":"0123456789abcdef"}')
    frames = [dict(id=i, t=i*.1, depth={}, use={"pose": True}) for i in range(4)]
    (root / "hh/frames.json").write_text(json.dumps({"frames": frames}))
    statuses = [dict(id=i, identity_status="tracking" if i != 2 else "lost", tracklet_id=0 if i < 2 else 1) for i in range(4)]
    (masks / "report.json").write_text(json.dumps({"frames": statuses}))
    (masks / "events.jsonl").write_text("")
    for i in range(4):
        Image.fromarray(np.full((2, 4, 3), 127, np.uint8)).save(root / f"images/f_{i:06d}.jpg")
        Image.fromarray(np.array([[1, 2, 3, 0], [1, 1, 1, 1]], np.uint8)).save(masks / f"labels/f_{i:06d}.png")
        np.savez(root / f"hh/depth/f_{i:06d}.npz", depth=np.array([[.1234, .2, .3, .4], [0, np.nan, -.5, .6546]], np.float32), valid=np.array([[1, 1, 1, 1], [1, 1, 1, 1]], bool), K=np.array(K).reshape(3, 3))
    return root


def test_layout_mm_masks_camera_and_identity_splits(tmp_path):
    b = backend()
    root = job(tmp_path)
    manifest = b.prepare_input(root, root / "hh/bundlesdf_work/input")
    assert [c["frame_ids"] for c in manifest["components"]] == [[0, 1], [3]]
    seq = root / "hh/bundlesdf_work/input/0"
    depth = np.array(Image.open(seq / "depth/f_000000.png"))
    assert depth.tolist() == [[123, 200, 300, 400], [0, 0, 0, 655]]
    assert np.array(Image.open(seq / "masks/f_000000.png")).tolist() == [[255, 0, 0, 0], [255, 255, 255, 255]]
    assert np.array(Image.open(seq / "occluders/f_000000.png")).tolist() == [[0, 255, 0, 0], [0, 0, 0, 0]]
    assert np.array(Image.open(seq / "unavailable/f_000000.png")).tolist() == [[0, 255, 255, 0], [255, 255, 255, 0]]
    np.testing.assert_allclose(np.loadtxt(seq / "cam_K.txt"), [[100, 0, 1.5], [0, 110, .5], [0, 0, 1]])
    assert manifest["excluded"]["2"] == "identity_not_tracking"
    assert "hh/masks/0123456789abcdef/labels/f_000000.png" in manifest["input_fingerprint"]


def continuous_sample(root, *, failed_sample=False):
    frames = [dict(id=i, t=i*.1, depth={}, use={'track': i != 1 or failed_sample, 'pose': i != 1}) for i in range(4)]
    (root / 'hh/frames.json').write_text(json.dumps({'frames': frames}))
    rows = [dict(id=i, identity_status='tracking', tracklet_id=0) for i in (0, 2, 3)]
    if failed_sample:
        rows.append(dict(id=1, identity_status='lost'))
    (root / 'hh/masks/0123456789abcdef/report.json').write_text(json.dumps({'frames': rows}))


@pytest.mark.parametrize('failed_sample', [False, True])
def test_sampling_does_not_split_but_sampled_identity_failure_does(tmp_path, failed_sample):
    root = job(tmp_path)
    continuous_sample(root, failed_sample=failed_sample)
    manifest = backend().prepare_input(root, root / 'hh/work')
    assert [c['frame_ids'] for c in manifest['components']] == ([[0], [2, 3]] if failed_sample else [[0, 2, 3]])


def test_label_count_regrip_splits_before_bundlesdf_execution(tmp_path):
    root = job(tmp_path)
    continuous_sample(root)
    path = root / 'hh/masks/0123456789abcdef/report.json'
    report = json.loads(path.read_text())
    for row in report['frames']:
        row['label_counts'] = {'object': 80 if row['id'] == 0 else 30, 'occluder': 20 if row['id'] == 0 else 70}
    path.write_text(json.dumps(report))
    manifest = backend().prepare_input(root, root / 'hh/work')
    assert [c['frame_ids'] for c in manifest['components']] == [[0], [2, 3]]
    assert manifest['transitions'][0]['type'] == 'regrip'
    assert manifest['transitions'][0]['accepted'] is False


def test_reduced_inference_camera_publishes_common_camera_accepted_by_dense(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scanforge_server.handheld import dense
    from scanforge_server.handheld.poses import contract
    root = job(tmp_path)
    continuous_sample(root)
    path = root / 'hh/camera.json'
    common = json.loads(path.read_text())
    common['rectified'] = True
    path.write_text(json.dumps(common))
    b = backend()
    manifest = b.prepare_input(root, root / 'hh/work', {'max_side': 2})
    out = root / 'hh/native'
    out.mkdir()
    (out / 'mesh.obj').write_text('v 0 0 1\nv .01 0 1\nv 0 .01 1\nf 1 2 3\n')
    poses = []
    for fid in (0, 2, 3):
        T = np.eye(4)
        T[0, 3] = fid * .01
        poses.append({'id': fid, 'valid': True, 'T_CO': T.reshape(-1).tolist()})
    (out / 'result.json').write_text(json.dumps({'upstream_commit': b.UPSTREAM_COMMIT, 'units': 'm',
        'components': [{'id': 0, 'geometry': 'mesh.obj', 'frames': poses}]}))
    result = b.convert_output(manifest, out, {})
    assert result.intrinsics == {k: common[k] for k in ('width', 'height', 'K', 'model')}
    assert result.component(0).diagnostics['inference_intrinsics']['width'] == 2
    b.publish_result(root, manifest, out, result)
    contract.write_selected(root / 'poses', 'bundlesdf', result.revision, 0)
    class CameraAccepted(Exception):
        pass
    def reached_geometry(*a):
        raise CameraAccepted
    monkeypatch.setattr(dense, '_sparse_points', reached_geometry)
    ctx = SimpleNamespace(job_dir=root, job={}, cancel=None)
    with pytest.raises(CameraAccepted):
        dense.st_dense(ctx)


def test_depth_resampling_uses_K_and_nearest_not_interpolation(tmp_path):
    b = backend()
    root = job(tmp_path)
    np.savez(root / "hh/depth/f_000000.npz", depth=np.array([[.1, .9]], np.float32), valid=np.array([[1, 0]], bool), K=np.array([[50, 0, .5], [0, 55, 0], [0, 0, 1]]))
    b.prepare_input(root, root / "hh/work")
    assert np.array(Image.open(root / "hh/work/0/depth/f_000000.png")).tolist() == [[100, 100, 0, 0], [100, 100, 0, 0]]


def test_requires_current_mask_revision_and_rejects_overflow(tmp_path):
    b = backend()
    root = job(tmp_path)
    np.savez(root / "hh/depth/f_000000.npz", depth=np.full((2, 4), 70.), valid=np.ones((2, 4), bool), K=np.array([[100, 0, 1.5], [0, 110, .5], [0, 0, 1]]))
    with pytest.raises(ValueError, match="uint16"):
        b.prepare_input(root, root / "hh/work")
    (root / "hh/masks/current.json").unlink()
    with pytest.raises(ValueError, match="mask revision"):
        b.prepare_input(root, root / "hh/work2")


def test_declared_regrip_splits_even_with_same_identity(tmp_path):
    b = backend()
    root = job(tmp_path)
    (root / "hh/masks/0123456789abcdef/events.jsonl").write_text('{"type":"regrip","frame_range":[1,1]}\n')
    manifest = b.prepare_input(root, root / "hh/work")
    assert [c["frame_ids"] for c in manifest["components"]] == [[0], [3]]
    assert manifest["excluded"]["1"] == "unverified_transition"


def test_review_exclusion_uses_the_shared_identity_gate(tmp_path):
    b = backend()
    root = job(tmp_path)
    path = root / 'hh/masks/0123456789abcdef/report.json'
    report = json.loads(path.read_text())
    report['frames'][1]['excluded'] = True  # Appearance still says tracking.
    path.write_text(json.dumps(report))
    manifest = b.prepare_input(root, root / 'hh/work')
    assert [c['frame_ids'] for c in manifest['components']] == [[0], [3]]
    assert manifest['excluded']['1'] == 'identity_not_tracking'


def test_output_units_geometry_revision_and_reprojection(tmp_path):
    from scanforge_server.handheld.poses.contract import read_revision, reprojection_check
    b = backend()
    root = job(tmp_path)
    manifest = b.prepare_input(root, root / "hh/work")
    out = root / "hh/native"
    manifest["transitions"] = [{"type": "regrip", "frame_range": [0, 1]}]
    out.mkdir()
    (out / "mesh.obj").write_text("v 0 0 0\nv 100 0 0\nv 0 100 0\nf 1 2 3\n")
    T = np.eye(4)
    T[2, 3] = 1000
    native = {"upstream_commit": b.UPSTREAM_COMMIT, "units": "mm", "components": [{"id": 0, "geometry": "mesh.obj", "frames": [{"id": 0, "valid": True, "T_CO": T.reshape(-1).tolist()}, {"id": 1, "valid": False, "reason": "not_refined"}]}]}
    (out / "result.json").write_text(json.dumps(native))
    result = b.convert_output(manifest, out, {})
    result.validate()
    assert result.frame(0).t[2] == 1
    assert not result.frame(1).valid and not result.frame(2).valid
    assert result.units == "m" and result.scale_status == "metric"
    assert result.component(0).diagnostics["export_scale_status"] == "unscaled"
    assert result.component(0).geometry["units"] == "m"
    assert result.component(0).diagnostics["transitions"]["events"] == [{"type": "regrip", "frame_range": [0, 1]}]
    import trimesh
    mesh = trimesh.load(out / result.component(0).geometry["file"], process=False)
    np.testing.assert_allclose(mesh.vertices[1], [.1, 0, 0])
    reprojection_check(result, np.array([[0, 0, 0], [.1, 0, 0], [0, .1, 0]]), 0)
    b.publish_result(root, manifest, out, result)
    published = read_revision(root / "poses", "bundlesdf")
    assert published.revision == result.revision
    assert published.component(0).revision == result.revision


@pytest.mark.parametrize('dependency', ['shared_source', 'backend_script'])
def test_bundlesdf_revision_changes_with_implementation_dependencies(tmp_path, monkeypatch, dependency):
    import shutil
    from scanforge_server.handheld import provenance
    b = backend()
    root = job(tmp_path)
    manifest = b.prepare_input(root, root / 'hh/input')
    out = root / 'hh/native'
    out.mkdir()
    (out / 'mesh.obj').write_text('v 0 0 1\nv .01 0 1\nv 0 .01 1\nf 1 2 3\n')
    (out / 'result.json').write_text(json.dumps({'upstream_commit': b.UPSTREAM_COMMIT, 'units': 'm',
        'components': [{'id': 0, 'geometry': 'mesh.obj', 'frames': [
            {'id': fid, 'valid': True, 'T_CO': np.eye(4).reshape(-1).tolist()} for fid in (0, 1)]}]}))
    scripts = tmp_path / 'scripts'
    shutil.copytree(b.SCRIPTS, scripts)
    monkeypatch.setattr(b, 'SCRIPTS', scripts)
    monkeypatch.setattr(provenance, 'stage_code_version', lambda *a, **k: 'source-before')
    first = b.convert_output(manifest, out, {})
    b.publish_result(root, manifest, out, first)
    if dependency == 'shared_source':
        monkeypatch.setattr(provenance, 'stage_code_version', lambda *a, **k: 'source-after')
    else:
        # A nested helper is implementation too, not just the top-level runner.
        (scripts / 'helpers').mkdir()
        (scripts / 'helpers/geometry.py').write_text('NEW_IMPLEMENTATION = True\n')
    second = b.convert_output(manifest, out, {})
    b.publish_result(root, manifest, out, second)
    assert first.revision != second.revision


def test_probe_missing_runtime_is_clean(monkeypatch):
    b = backend()
    def missing(*args, **kwargs):
        raise FileNotFoundError("docker unavailable")
    monkeypatch.setattr(b.subprocess, "run", missing)
    report = b.probe_environment({"runtime": "docker"})
    assert report["ok"] is False
    assert report["status"].startswith("not evaluated — environment blocked:")
    assert "docker unavailable" in report["status"]


def test_probe_timeout_bytes_and_malformed_response_are_blocked(monkeypatch):
    from types import SimpleNamespace
    b = backend()
    def timeout(cmd, **kwargs):
        if "run" in cmd:
            raise b.subprocess.TimeoutExpired(cmd, 1, stderr=b"CUDA probe timed out")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(b.subprocess, "run", timeout)
    assert "CUDA probe timed out" in b.probe_environment({})["status"]
    monkeypatch.setattr(b.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="unstructured diagnostic"))
    assert not b.probe_environment({})["ok"]
    monkeypatch.setattr(b.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="SCANFORGE_PROBE=[]"))
    assert not b.probe_environment({})["ok"]
    def native_abort(cmd, **kwargs):
        raise b.subprocess.CalledProcessError(134, cmd, output='SCANFORGE_PROBE={"ok":false,"reason":"missing pandas"}', stderr="free(): invalid pointer")
    monkeypatch.setattr(b.subprocess, "run", native_abort)
    assert "missing pandas" in b.probe_environment({})["status"]


def script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_patch_checks_exact_snippets_and_drift():
    patch = script("patch_occ")
    for name, before, after in patch.PATCHES:
        assert patch.patched_text(before, before, after) == after
        assert patch.patched_text(after, before, after) == after
        with pytest.raises(ValueError, match="upstream drift"):
            patch.patched_text("different upstream revision", before, after)


def test_occlusion_reaches_tracking_online_sdf_and_global_refinement(tmp_path, monkeypatch):
    """Execute patched transport with instrumented consumers, no neural/CUDA imports."""
    import sys
    import textwrap
    from types import SimpleNamespace
    b = backend()
    root = job(tmp_path)
    b.prepare_input(root, root / "hh/work")
    seq = root / "hh/work/0"
    reader = SimpleNamespace(video_dir=str(seq), H=2, W=4, color_files=[str(seq / "rgb/f_000000.png")],
                             get_mask=lambda i: np.array(Image.open(seq / "masks/f_000000.png")))
    helper = script("scanforge_occ")
    monkeypatch.setitem(sys.modules, "scanforge_occ", helper)
    patch = script("patch_occ")
    calls = []
    tracker = SimpleNamespace(run=lambda *args, **kwargs: calls.append(kwargs), bundler=SimpleNamespace(_newframe=SimpleNamespace(_status=0)))
    scope = dict(reader=reader, i=0, mask=reader.get_mask(0), tracker=tracker, color=None, depth=None, K=None,
                 id_str="f_000000", pose_in_model=np.eye(4), my_cpp=SimpleNamespace(Frame=SimpleNamespace(FAIL=1)))
    replacement = next(after for _, before, after in patch.PATCHES if "occ_mask=None" in before)
    exec(textwrap.dedent(replacement), scope)
    occ = calls[0]["occ_mask"]
    assert occ.tolist() == [[0, 255, 255, 0], [255, 255, 255, 0]]
    # The actual patched dictionary fragment handed to the online SDF queue.
    queue = next(after for _, before, after in patch.PATCHES if "'occ_mask': None" in before)
    queued = eval("{" + queue + "}", dict(np=np, occ_mask=occ, H=2, W=4))
    np.testing.assert_array_equal(queued["occ_mask"], occ)
    assert not np.shares_memory(queued["occ_mask"], occ)
    global_fragment = next(after for _, before, after in patch.PATCHES if before == "        masks.append(reader.get_mask(id))")
    scope = dict(reader=reader, id=0, masks=[], occ_masks=[])
    exec(textwrap.dedent(global_fragment), scope)
    np.testing.assert_array_equal(scope["occ_masks"][0], occ)
    assert not scope["masks"][0][occ > 0].any()
    saved_fragment = next(after for _, before, after in patch.PATCHES
                          if before.startswith("        masks.append(mask)"))
    saved_fragment = saved_fragment.split("\n\n    glcam_in_obs")[0]
    scope = dict(mask=reader.get_mask(0), masks=[], occ_masks=[], frame_id="f_000000",
                 self=SimpleNamespace(debug_dir=str(seq)),
                 cv2=SimpleNamespace(imread=lambda *args: occ.copy()))
    exec(textwrap.dedent(saved_fragment), scope)
    np.testing.assert_array_equal(scope["occ_masks"][0], occ)
    assert not scope["masks"][0][occ > 0].any()
    (seq / "occluders/f_000000.png").unlink()
    with pytest.raises(ValueError, match="explicit occluders"):
        helper.load_exclusion(reader, 0)


def test_unavailable_rays_never_become_free_space():
    import textwrap
    from types import SimpleNamespace
    patch = script("patch_occ")
    fragment = next(after for name, _, after in patch.PATCHES if name == "nerf_runner.py")
    scope = dict(np=np, self=SimpleNamespace(masks=np.array([[[1, 0], [0, 1]]]), H=2, W=2),
                 frame_id=0, mask=np.ones((2, 2)), rays=np.arange(8).reshape(2, 2, 2), n=2)
    exec(textwrap.dedent(fragment), scope)
    assert scope["cur_rays"].tolist() == [[0, 1], [6, 7]]


def test_continual_update_keeps_current_masks_after_history_is_cleared():
    import textwrap
    patch = script("patch_continual")
    current = [np.array([[0, 255], [255, 0]], np.uint8)]
    scope = dict(np=np, cfg_nerf={"continual": True}, occ_masks=current,
                 occ_masks_all=[], rgbs=[np.zeros((2, 2, 3))])
    # Reproduce the exact upstream failure: later updates erase valid masks.
    exec(textwrap.dedent(patch.BEFORE), scope)
    assert scope["occ_masks"] is None
    scope["occ_masks"] = current
    exec(textwrap.dedent(patch.AFTER), scope)
    np.testing.assert_array_equal(scope["occ_masks"], current)
    scope.update(cfg_nerf={"continual": False}, occ_masks_all=current)
    exec(textwrap.dedent(patch.AFTER), scope)
    np.testing.assert_array_equal(scope["occ_masks"], current)
    scope["occ_masks_all"] = []
    with pytest.raises(RuntimeError, match="missing occlusion"):
        exec(textwrap.dedent(patch.AFTER), scope)
    exact = script("patch_occ").patched_text
    assert exact(patch.BEFORE, patch.BEFORE, patch.AFTER) == patch.AFTER
    assert exact(patch.AFTER, patch.BEFORE, patch.AFTER) == patch.AFTER


def test_runner_stops_after_worker_traceback(monkeypatch, capsys):
    import sys
    import time
    monkeypatch.setitem(sys.modules, 'patch_occ', script('patch_occ'))
    runner = script('runner')
    started = time.monotonic()
    with pytest.raises(RuntimeError, match='worker traceback'):
        runner.run_checked([sys.executable, '-u', '-c',
            "import time; print('Traceback (most recent call last):\\nIndexError: worker died', flush=True); time.sleep(30)"])
    assert time.monotonic() - started < 10
    assert 'IndexError: worker died' in capsys.readouterr().out


def test_stale_publication_refused(tmp_path):
    b = backend()
    root = job(tmp_path)
    manifest = b.prepare_input(root, root / "hh/work")
    (root / "hh/masks/current.json").write_text('{"revision":"fedcba9876543210"}')
    with pytest.raises(RuntimeError, match="inputs changed"):
        b.publish_result(root, manifest, root, None)


def test_command_is_argv_and_wsl_paths_are_translated(monkeypatch, tmp_path):
    b = backend()
    docker = b._command({}, ["--work", "/job"], work=tmp_path / "space in job")
    assert "--gpus" in docker
    assert any("space in job,target=/job" in arg for arg in docker)
    from types import SimpleNamespace
    monkeypatch.setattr(b.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="/mnt/c/with space/runner.py\n"))
    wsl = b._command({"runtime": "wsl"}, ["--probe"])
    assert "/mnt/c/with space/runner.py" in wsl
    assert "bash" not in wsl


def test_real_synthetic_decoder_to_bundlesdf_layout(tmp_path):
    from scanforge_server.handheld.synthetic import SceneSpec
    smoke = script("synthetic_smoke")
    root = smoke.prepare_scene(tmp_path / "synthetic", SceneSpec(fps=10, settle_s=.2, upright_s=.2,
                              scan_s=.6, rgb_size=(160, 120), depth_size=(40, 30), noise="none"))
    manifest = backend().prepare_input(root, root / "hh/layout")
    assert len(manifest["components"]) == 1
    first = manifest["components"][0]["frame_ids"][0]
    seq = root / "hh/layout/0"
    depth = np.array(Image.open(seq / f"depth/f_{first:06d}.png"))
    mask = np.array(Image.open(seq / f"masks/f_{first:06d}.png")) > 0
    assert np.any(depth[mask] > 0)
    assert .15 < np.median(depth[mask & (depth > 0)]) / 1000 < .5
    assert np.any(np.array(Image.open(seq / f"occluders/f_{first:06d}.png")) > 0)


@slow
@pytest.mark.skipif(os.environ.get("SCANFORGE_SLOW") != "1", reason="set SCANFORGE_SLOW=1")
def test_real_environment():
    b = backend()
    cfg = json.loads(os.environ.get("SCANFORGE_BUNDLESDF_CONFIG", "{}"))
    report = b.probe_environment(cfg)
    if not report["ok"]:
        pytest.skip(report["status"])
    root = os.environ.get("SCANFORGE_BUNDLESDF_JOB")
    if not root:
        pytest.skip("set SCANFORGE_BUNDLESDF_JOB to an ingested synthetic job with current masks")
    result = b.run_bundlesdf(Path(root), cfg)
    result.validate()
    assert any(f.valid for f in result.frames)
    assert any(c.geometry for c in result.components)
