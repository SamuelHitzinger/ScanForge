import json
import subprocess
import os

import numpy as np
import pytest
import trimesh
from PIL import Image

from scanforge_server.handheld.provenance import atomic_json, sha256
from scanforge_server.handheld.evidence import encode_labels
from scanforge_server.handheld.poses.contract import (
    Component, FramePose, PoseResult, backend_block, write_revision, write_selected,
)


def irregular_mesh():
    rng = np.random.default_rng(17)
    vertices = rng.normal(size=(45, 3)) * [1, .65, .3]
    return trimesh.convex.convex_hull(vertices)


def test_static_registration_recovers_similarity():
    from scanforge_server.handheld.merge_static import register_similarity
    target = irregular_mesh()
    T = trimesh.transformations.rotation_matrix(.73, [.3, .5, .8])
    T[:3, :3] *= 2.3
    T[:3, 3] = [.2, -.5, .3]
    source = target.copy()
    source.apply_transform(np.linalg.inv(T))
    result = register_similarity(source, target)
    np.testing.assert_allclose(result['transform'], T, atol=2e-4)
    assert result['checks']['mutual_inlier_ratio'] > .95


def test_static_registration_rejects_symmetry():
    from scanforge_server.handheld.merge_static import register_similarity
    box = trimesh.creation.box(extents=[1, 2, 3])
    with pytest.raises(ValueError, match='ambig'):
        register_similarity(box, box.copy())


def test_static_merge_new_output_and_uncertainty(tmp_path):
    from scanforge_server.handheld.merge_static import merge_jobs
    hh, static = tmp_path / 'handheld', tmp_path / 'static'
    for root in (hh, static):
        (root / 'output').mkdir(parents=True)
    mesh = irregular_mesh()
    mesh.export(hh / 'output/model.ply')
    metric = mesh.copy()
    metric.apply_scale(.1)
    metric.export(static / 'output/model.ply')
    atomic_json(hh / 'output/report.json', {'output_units': 'normalized'})
    atomic_json(hh / 'output/evidence.json', {'mesh_sha256': sha256(hh / 'output/model.ply'),
                'labels': encode_labels(np.zeros(len(mesh.faces), np.uint8))})
    atomic_json(static / 'output/report.json', {'scaled': True, 'scale': {'method': 'aruco', 'rel_uncertainty': .005},
                'transform_model_to_output': np.eye(4).tolist()})
    atomic_json(static / 'orient.json', {'up': [0, 1, 0], 'table_offset': 0})
    before = {p.name: p.read_bytes() for p in (hh / 'output').iterdir()}
    out = merge_jobs(hh, static)
    assert out != hh / 'output'
    report = json.loads((out / 'report.json').read_text())
    assert report['scale']['scale_source'] == 'static_merge'
    assert report['scale']['inherited_rel_uncertainty'] == .005
    for name, content in before.items():
        assert (hh / 'output' / name).read_bytes() == content


def pose_job(root):
    K = [20, 0, 7.5, 0, 20, 7.5, 0, 0, 1]
    camera = {'width': 16, 'height': 16, 'K': K, 'model': 'PINHOLE'}
    frames = []
    for i in range(3):
        T = np.eye(4)
        T[:3, 3] = [i * .1, 0, 2]
        frames.append(FramePose(i, 0, True, T))
        rgb = root / f'images/f_{i:06d}.jpg'
        rgb.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (16, 16), (120, 80, 30)).save(rgb)
        lab = root / f'hh/labels/f_{i:06d}.png'
        lab.parent.mkdir(parents=True, exist_ok=True)
        values = np.ones((16, 16), np.uint8)
        values[:3] = 2
        Image.fromarray(values).save(lab)
    result = PoseResult(backend_block('colmap_masked', 'test', {}), 'model', 'similarity', camera,
                        [Component(0, 3)], frames)
    write_revision(result, root / 'poses', input_fingerprint={}, model_revisions={}, code_version='test')
    write_selected(root / 'poses', 'colmap_masked', result.revision, 0)
    atomic_json(root / 'hh/camera.json', camera)
    atomic_json(root / 'hh/frames.json', {'frames': [{'id': i, 't': i * .1, 'use': {'pose': True}} for i in range(3)]})
    atomic_json(root / 'hh/seg/report.json', {'frames': [{'id': i, 'identity_status': 'tracking', 'tracklet_id': 0} for i in range(3)]})
    return result


def test_refine_exports_fixed_component_and_surface_masks(tmp_path):
    from scanforge_server.handheld.refine import prepare_input
    result = pose_job(tmp_path)
    validation = {'pose_revision': result.revision, 'component': 0, 'status': 'validated',
                  'checks': {'reprojection': 'passed'}, 'reviewer': 'test'}
    manifest = prepare_input(tmp_path, tmp_path / 'refine_input', validation=validation)
    assert manifest['fixed_poses'] is True
    assert (tmp_path / 'refine_input/sparse/0/images.txt').exists()
    mask = np.array(Image.open(tmp_path / 'refine_input/masks/f_000000.jpg.png'))
    assert not mask[:3].any() and mask[3:].all()
    assert (tmp_path / 'images/f_000000.jpg').read_bytes() == (tmp_path / 'refine_input/images/f_000000.jpg').read_bytes()


def test_refine_refuses_unvalidated_poses(tmp_path):
    from scanforge_server.handheld.refine import prepare_input
    pose_job(tmp_path)
    with pytest.raises(ValueError, match='validat'):
        prepare_input(tmp_path, tmp_path / 'refine_input')


def test_refine_seed_geometry_is_not_lost_without_sfm_tracks(tmp_path):
    from scanforge_server.handheld.refine import prepare_input
    result = pose_job(tmp_path)
    mesh = irregular_mesh()
    mesh.export(tmp_path / 'measured.ply')
    atomic_json(tmp_path / 'mesh.json', {'textured': 'measured.ply'})
    atomic_json(tmp_path / 'evidence/evidence.json', {'mesh_sha256': sha256(tmp_path / 'measured.ply'),
                'pose_revision': result.revision, 'component': 0})
    manifest = prepare_input(tmp_path, tmp_path / 'input', validation={'status': 'validated',
                'pose_revision': result.revision, 'component': 0, 'checks': {'reference': True}})
    seed = trimesh.load(tmp_path / 'input/sparse/0/points3D.ply', process=False)
    assert len(seed.vertices) == manifest['seed_points'] > 0


def test_refine_recentres_intrinsics_without_changing_poses_or_originals(tmp_path):
    from scanforge_server.handheld.refine import prepare_input
    result = pose_job(tmp_path)
    result.intrinsics['K'][2] = 6.5
    write_revision(result, tmp_path / 'poses', input_fingerprint={}, model_revisions={}, code_version='offcentre')
    write_selected(tmp_path / 'poses', 'colmap_masked', result.revision, 0)
    original = (tmp_path / 'images/f_000000.jpg').read_bytes()
    manifest = prepare_input(tmp_path, tmp_path / 'input', validation={'status': 'validated',
                'pose_revision': result.revision, 'component': 0, 'checks': {'reference': True}})
    assert manifest['intrinsics']['K'][2] == 7.5
    assert manifest['image_transform'][0][2] == 1
    assert manifest['frames'][0]['T_CO'] == result.frames[0].T_CO.tolist()
    assert (tmp_path / 'images/f_000000.jpg').read_bytes() == original
    assert (tmp_path / 'input/originals/f_000000.jpg').read_bytes() == original
    mask = np.array(Image.open(tmp_path / 'input/masks/f_000000.jpg.png'))
    assert not mask[:, 0].any()
    assert (tmp_path / 'input/images/f_000000.png').exists()


def test_environment_probe_blocked_is_explicit(monkeypatch):
    from scanforge_server.handheld import refine
    def unavailable(*a, **kw):
        raise FileNotFoundError('docker missing')
    monkeypatch.setattr(subprocess, 'run', unavailable)
    probe = refine.probe_environment()
    assert not probe['ok']
    assert 'not evaluated' in probe['status'] and 'docker missing' in probe['status']


def test_feedforward_requires_documented_failure(tmp_path):
    from scanforge_server.handheld.poses.feedforward import require_recovery
    with pytest.raises(ValueError, match='failure'):
        require_recovery(tmp_path)
    assert require_recovery(tmp_path, force=True)['forced'] is True


@pytest.mark.parametrize('failed_sample', [False, True])
def test_feedforward_skips_unsampled_frames_but_splits_sampled_failures(tmp_path, failed_sample):
    from scanforge_server.handheld.poses.feedforward import prepare_input
    pose_job(tmp_path)
    frames = [{'id': i, 't': i*.1, 'use': {'track': i != 1 or failed_sample, 'pose': i != 1}} for i in range(3)]
    # Add a second usable view after the gap so recovery has a multi-frame component.
    frames.append({'id': 3, 't': .3, 'use': {'track': True, 'pose': True}})
    import shutil
    for folder, suffix in [('images', 'jpg'), ('hh/labels', 'png')]:
        shutil.copyfile(tmp_path / folder / f'f_000002.{suffix}', tmp_path / folder / f'f_000003.{suffix}')
    atomic_json(tmp_path / 'hh/frames.json', {'frames': frames})
    rows = [{'id': i, 'identity_status': 'tracking', 'tracklet_id': 0} for i in (0, 2, 3)]
    if failed_sample:
        rows.append({'id': 1, 'identity_status': 'lost'})
    atomic_json(tmp_path / 'hh/seg/report.json', {'frames': rows})
    manifest = prepare_input(tmp_path, tmp_path / 'recovery', backend='mapanything', force=True)
    assert [c['frame_ids'] for c in manifest['components']] == ([[0], [2, 3]] if failed_sample else [[0, 2, 3]])


def test_feedforward_shared_regrip_detector_splits_same_tracklet(tmp_path):
    from scanforge_server.handheld.poses.feedforward import prepare_input
    pose_job(tmp_path)
    rows = [{'id': i, 'identity_status': 'tracking', 'tracklet_id': 0,
        'label_counts': {'object': 80 if i == 0 else 30, 'occluder': 20 if i == 0 else 70}} for i in range(3)]
    atomic_json(tmp_path / 'hh/seg/report.json', {'frames': rows})
    manifest = prepare_input(tmp_path, tmp_path / 'recovery', backend='mapanything', force=True)
    assert [c['frame_ids'] for c in manifest['components']] == [[0], [1, 2]]
    assert manifest['transitions'][0]['accepted'] is False


def test_feedforward_records_verified_failure_and_layout(tmp_path):
    from scanforge_server.handheld.poses.feedforward import record_failure, require_recovery, prepare_input
    pose_job(tmp_path)
    atomic_json(tmp_path / 'poses/failure_report.json', {'status': 'registration_failed', 'registered': 1, 'total': 3})
    record_failure(tmp_path, 'colmap_masked', tmp_path / 'poses/failure_report.json', reason='registration failed')
    assert require_recovery(tmp_path)['backend'] == 'colmap_masked'
    manifest = prepare_input(tmp_path, tmp_path / 'recovery_input', backend='mapanything')
    assert manifest['intrinsics']['width'] == 16
    assert len(manifest['components'][0]['frame_ids']) == 3
    assert (tmp_path / 'recovery_input/masks/f_000000.png').exists()
    atomic_json(tmp_path / 'poses/failure_report.json', {'status': 'ok'})
    with pytest.raises(ValueError, match='failure'):
        require_recovery(tmp_path)


def test_feedforward_mapanything_output_is_provisional_metric(tmp_path):
    from scanforge_server.handheld.poses.feedforward import convert_output
    pose_job(tmp_path)
    camera = json.loads((tmp_path / 'hh/camera.json').read_text())
    manifest = {'backend': 'mapanything', 'intrinsics': camera, 'frame_ids': [0, 1],
                'components': [{'id': 0, 'frame_ids': [0, 1]}]}
    result = convert_output(manifest, {'camera_to_world': [np.eye(4).tolist()] * 2,
                'frame_ids': [0, 1], 'intrinsics': camera, 'units': 'm', 'version': 'test'})
    result.validate()
    assert result.scale_status == 'metric'
    assert result.components[0].scale['uncertainty'] is None
    assert result.frames[0].diagnostics['export_calibration'] == 'required'


def recovery_execution(root, monkeypatch, *, textured=True, stationary=False):
    """Only isolated neural inference is replaced; geometry uses real images/SIFT."""
    from types import SimpleNamespace
    from scanforge_server.handheld.poses import feedforward as ff
    original = pose_job(root)
    camera = {'width': 256, 'height': 256, 'K': [200, 0, 127.5, 0, 200, 127.5, 0, 0, 1], 'model': 'PINHOLE', 'rectified': True}
    atomic_json(root / 'hh/camera.json', camera)
    rgb = np.random.default_rng(42).integers(0, 256, (256, 256, 3), dtype=np.uint8) if textured else np.full((256, 256, 3), 127, np.uint8)
    poses = []
    for fid in range(3):
        shift = 0 if stationary else fid * 12
        Image.fromarray(np.roll(rgb, shift, axis=1)).save(root / f'images/f_{fid:06d}.jpg', quality=100)
        mask = np.zeros((256, 256), np.uint8)
        mask[16:240, 16:240] = 1
        Image.fromarray(mask).save(root / f'hh/labels/f_{fid:06d}.png')
        T = np.eye(4)
        T[0, 3] = shift / 100  # fx=200, plane z=2 -> 12 px / .12 units.
        poses.append(np.linalg.inv(T).tolist())
    camera.pop('rectified')
    output = {'frame_ids': [0, 1, 2], 'camera_to_world': poses, 'intrinsics': camera, 'units': 'm'}
    monkeypatch.setattr(ff, 'probe_environment', lambda *a: {'ok': True, 'environment': {'image_id': 'test-neural-runtime'}})
    def execute(backend, cfg, args, *, work, **kw):
        atomic_json(work / 'output.json', output)
        return SimpleNamespace(stdout='neural inference fixture', stderr='')
    monkeypatch.setattr(ff, '_execute', execute)
    return ff, original


def test_feedforward_publishes_triangulated_geometry_in_component_gauge(tmp_path, monkeypatch):
    from scanforge_server.handheld import dense
    from scanforge_server.handheld.poses.contract import read_selected, read_revision, revision_path, colmap_points
    ff, original = recovery_execution(tmp_path, monkeypatch)
    result = ff.run_feedforward(tmp_path, force=True)
    assert result is not None
    component = result.component(0)
    assert component.geometry is not None
    assert component.points >= 8
    base = revision_path(tmp_path / 'poses', 'mapanything', result.revision).parent
    cloud = trimesh.load(base / component.geometry['file'], process=False)
    np.testing.assert_allclose(np.asarray(cloud.vertices)[:, 2], 2., atol=.03)
    tracked = colmap_points(base / 'colmap/0')
    for frame in result.component_frames(0):
        points_C = tracked.xyz @ frame.R.T + frame.t
        assert np.all(points_C[:, 2] > 0)
    assert component.diagnostics['geometry_validation']['status'] == 'validated'
    assert read_selected(tmp_path / 'poses')['revision'] == original.revision
    write_selected(tmp_path / 'poses', 'mapanything', result.revision, 0)
    published = read_revision(tmp_path / 'poses', 'mapanything', result.revision)
    maps = {fid: np.array(Image.open(tmp_path / f'hh/labels/f_{fid:06d}.png')) for fid in range(3)}
    points = dense._sparse_points(tmp_path, read_selected(tmp_path / 'poses'), published, 0, maps)
    assert len(points.xyz) >= 8


@pytest.mark.parametrize('textured,stationary', [(False, False), (True, True)])
def test_feedforward_blocks_pose_only_candidate_without_observable_geometry(tmp_path, monkeypatch, textured, stationary):
    ff, original = recovery_execution(tmp_path, monkeypatch, textured=textured, stationary=stationary)
    result = ff.run_feedforward(tmp_path, force=True)
    assert result is None
    assert not (tmp_path / 'poses/mapanything/current.json').exists()
    report = json.loads(next((tmp_path / 'alternatives/feedforward').glob('*/report.json')).read_text())
    assert 'triangulated geometry' in report['status']
    assert 'cannot be selected' in report['status']


@pytest.mark.parametrize('dependency', ['shared_source', 'backend_script'])
def test_feedforward_revision_changes_with_implementation_dependencies(tmp_path, monkeypatch, dependency):
    from scanforge_server.handheld import provenance
    import shutil
    ff, _ = recovery_execution(tmp_path, monkeypatch)
    scripts = tmp_path / 'scripts'
    shutil.copytree(ff.SCRIPTS, scripts)
    monkeypatch.setattr(ff, 'SCRIPTS', scripts)
    monkeypatch.setattr(provenance, 'stage_code_version', lambda *a, **k: 'source-before')
    first = ff.run_feedforward(tmp_path, force=True)
    assert first is not None
    if dependency == 'shared_source':
        monkeypatch.setattr(provenance, 'stage_code_version', lambda *a, **k: 'source-after')
    else:
        with (scripts / 'Dockerfile').open('a') as f:
            f.write('\n# build implementation changed\n')
    second = ff.run_feedforward(tmp_path, force=True)
    assert second is not None
    assert first.revision != second.revision


def test_object_crop_excludes_occluder_and_preserves_pixel_coordinates():
    from scanforge_server.handheld.poses.feedforward import valid_rectangle
    valid = np.ones((12, 18), bool)
    valid[:, 7:10] = False
    valid[7:, 2:4] = False
    x0, y0, x1, y1 = valid_rectangle(valid)
    assert valid[y0:y1, x0:x1].all()
    assert (x1-x0)*(y1-y0) == 8*12
    K = np.array([[100, 0, 9], [0, 100, 6], [0, 0, 1.]], float)
    adjusted = K.copy()
    adjusted[:2, 2] -= [x0, y0]
    point = np.array([.05, .04, 2])
    original_pixel = K @ point
    cropped_pixel = adjusted @ point
    np.testing.assert_allclose(cropped_pixel[:2]/cropped_pixel[2] + [x0, y0], original_pixel[:2]/original_pixel[2])


@pytest.mark.parametrize('backend', ['vggt', 'mast3r_slam'])
def test_external_feedforward_conversion_and_saved_revision_remain_supported(tmp_path, backend):
    from scanforge_server.handheld.poses.feedforward import convert_output, prepare_input
    from scanforge_server.handheld.poses.contract import read_revision
    result = pose_job(tmp_path)
    prepared = prepare_input(tmp_path, tmp_path / 'external-input', backend=backend, force=True)
    assert prepared['backend'] == backend
    manifest = {'backend': backend, 'intrinsics': result.intrinsics, 'frame_ids': [0, 1, 2],
                'components': [{'id': 0, 'frame_ids': [0, 1]}, {'id': 1, 'frame_ids': [2]}]}
    native = {'frame_ids': [0, 1, 2], 'camera_to_world': [np.eye(4).tolist()]*3,
              'intrinsics': result.intrinsics, 'units': 'model'}
    converted = convert_output(manifest, native)
    assert [f.component for f in converted.frames] == [0, 0, 1]
    assert converted.joins == []
    write_revision(converted, tmp_path / 'poses', input_fingerprint={}, model_revisions={}, code_version='external-bridge')
    saved = read_revision(tmp_path / 'poses', backend, converted.revision)
    assert saved.backend['name'] == backend
    assert [f.component for f in saved.frames] == [0, 0, 1]
    native['units'] = 'm'
    with pytest.raises(ValueError, match='scale'):
        convert_output(manifest, native)


def test_feedforward_nonrigid_pose_rejected(tmp_path):
    from scanforge_server.handheld.poses.feedforward import convert_output
    result = pose_job(tmp_path)
    T = np.eye(4)
    T[0, 0] = 2
    manifest = {'backend': 'mapanything', 'intrinsics': result.intrinsics, 'frame_ids': [0],
                'components': [{'id': 0, 'frame_ids': [0]}]}
    with pytest.raises(ValueError):
        convert_output(manifest, {'frame_ids': [0], 'camera_to_world': [T.tolist()], 'units': 'm', 'intrinsics': result.intrinsics})


def test_refinement_blocked_run_persists_report(tmp_path, monkeypatch):
    from scanforge_server.handheld import refine
    def missing(*a, **kw):
        raise FileNotFoundError('test missing Docker')
    monkeypatch.setattr(subprocess, 'run', missing)
    dest = refine.run_refinement(tmp_path)
    report = json.loads((dest / 'report.json').read_text())
    assert 'not evaluated' in report['status']
    assert not (tmp_path / 'output').exists()


def test_mapanything_probe_reports_missing_runtime(monkeypatch):
    from scanforge_server.handheld.poses.feedforward import probe_environment
    def unavailable(*a, **kw):
        raise FileNotFoundError('isolated runtime unavailable')
    monkeypatch.setattr(subprocess, 'run', unavailable)
    report = probe_environment('mapanything')
    assert not report['ok'] and 'not evaluated' in report['status']


@pytest.mark.parametrize('backend', ['vggt', 'mast3r_slam'])
@pytest.mark.parametrize('entrypoint', ['probe_environment', 'run_feedforward', '_execute'])
def test_retired_native_backends_rejected_before_process_or_gate(tmp_path, monkeypatch, backend, entrypoint):
    from scanforge_server.handheld.poses import feedforward as ff
    def unexpected(*a, **kw):
        pytest.fail('A retired native backend reached a recovery gate or spawned a process')
    monkeypatch.setattr(subprocess, 'run', unexpected)
    monkeypatch.setattr(ff, 'require_recovery', unexpected)
    with pytest.raises(ValueError, match='Unsupported native recovery backend'):
        if entrypoint == 'probe_environment':
            ff.probe_environment(backend)
        elif entrypoint == 'run_feedforward':
            ff.run_feedforward(tmp_path, backend)
        else:
            ff._execute(backend, {}, ['--probe'])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('backend', ['vggt', 'mast3r_slam'])
def test_feedforward_cli_rejects_retired_native_backend(monkeypatch, backend):
    import sys
    from scanforge_server.handheld.poses import feedforward as ff
    def unexpected(*a, **kw):
        pytest.fail('Retired CLI selection reached a native backend')
    monkeypatch.setattr(ff, 'probe_environment', unexpected)
    monkeypatch.setattr(ff, 'run_feedforward', unexpected)
    monkeypatch.setattr(sys, 'argv', ['feedforward', '--probe', '--backend', backend])
    with pytest.raises(SystemExit) as error:
        ff.main()
    assert error.value.code == 2


@pytest.fixture
def native_feedforward_runner():
    import importlib.util
    from pathlib import Path
    script = Path(__file__).parents[1] / 'scripts/feedforward/runner.py'
    spec = importlib.util.spec_from_file_location('phase3_mapanything_runner', script)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


@pytest.mark.parametrize('backend', ['vggt', 'mast3r_slam'])
def test_native_runner_rejects_retired_backend_before_torch(tmp_path, monkeypatch, backend, native_feedforward_runner):
    import builtins
    import sys
    imported = builtins.__import__
    def guarded(name, *a, **kw):
        if name == 'torch' or name.startswith('torch.'):
            pytest.fail('A retired native backend imported torch before rejecting the selection')
        return imported(name, *a, **kw)
    monkeypatch.setattr(builtins, '__import__', guarded)
    runner = native_feedforward_runner
    with pytest.raises(ValueError, match='Unsupported native recovery backend'):
        runner.probe(backend)
    atomic_json(tmp_path / 'input/manifest.json', {'backend': backend})
    with pytest.raises(ValueError, match='Unsupported native recovery backend'):
        runner.run(tmp_path / 'input', tmp_path / 'output.json')
    assert not (tmp_path / 'output.json').exists()
    monkeypatch.setattr(sys, 'argv', ['runner', '--probe', '--backend', backend])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2


def test_native_runner_retains_mapanything_probe_cli(monkeypatch, capsys, native_feedforward_runner):
    import sys
    calls = []
    def probe(backend):
        calls.append(backend)
        return {'ok': True, 'backend': backend}
    monkeypatch.setattr(native_feedforward_runner, 'probe', probe)
    monkeypatch.setattr(sys, 'argv', ['runner', '--probe', '--backend', 'mapanything'])
    native_feedforward_runner.main()
    assert calls == ['mapanything']
    assert json.loads(capsys.readouterr().out.split('=', 1)[1])['backend'] == 'mapanything'


def test_feedforward_gating_happens_before_environment_launch(tmp_path, monkeypatch):
    from scanforge_server.handheld.poses.feedforward import run_feedforward
    def unexpected(*a, **kw):
        pytest.fail('an ungated recovery tried to launch a process')
    monkeypatch.setattr(subprocess, 'run', unexpected)
    with pytest.raises(ValueError, match='failure'):
        run_feedforward(tmp_path)


def test_refine_refuses_stale_validation_record(tmp_path):
    from scanforge_server.handheld.refine import prepare_input
    pose_job(tmp_path)
    with pytest.raises(ValueError, match='validat'):
        prepare_input(tmp_path, tmp_path / 'input', validation={'status': 'validated', 'component': 0,
                      'pose_revision': '0'*16, 'checks': {'reprojection': 'passed'}})


def test_static_base_fusion_requires_and_retains_measurement_provenance(tmp_path):
    from scanforge_server.handheld.merge_static import merge_jobs
    hh, static = tmp_path / 'hh', tmp_path / 'static'
    for root in (hh, static):
        (root / 'output').mkdir(parents=True)
    mesh = trimesh.convex.convex_hull([[-.9, 0, -.3], [.7, 0, -.4], [.2, 0, .5],
                                     [-.6, .5, -.2], [.3, 1, .2], [.4, .7, -.3]])
    mesh.export(hh / 'output/model.ply')
    mesh.apply_scale(.1)
    mesh.export(static / 'output/model.ply')
    for root in (hh, static):
        atomic_json(root / 'output/evidence.json', {'mesh_sha256': sha256(root / 'output/model.ply'),
                    'labels': encode_labels(np.zeros(len(mesh.faces), np.uint8))})
    atomic_json(static / 'output/report.json', {'scaled': True,
                'scale': {'method': 'aruco', 'rel_uncertainty': .004}, 'transform_model_to_output': np.eye(4).tolist()})
    atomic_json(static / 'orient.json', {'up': [0, 1, 0], 'table_offset': 0})
    dest = merge_jobs(hh, static, fuse_base=True)
    report = json.loads((dest / 'report.json').read_text())
    assert report['base_faces']
    assert report['provenance']['static_base_source_face_ids']
    assert report['scale']['validation_status'] == 'consistency_only'
    assert report['real_size_ar'] is False
    merged = trimesh.load(dest / 'model.ply', process=False)
    assert len(merged.faces) == len(mesh.faces) + len(report['base_faces'])


def test_feedforward_native_reprojection_matches_pose_contract(tmp_path):
    from scanforge_server.handheld.poses.feedforward import convert_output
    original = pose_job(tmp_path)
    manifest = {'backend': 'mapanything', 'intrinsics': original.intrinsics, 'frame_ids': [0, 1, 2],
                'components': [{'id': 0, 'frame_ids': [0, 1, 2]}]}
    result = convert_output(manifest, {'frame_ids': [0, 1, 2], 'units': 'm', 'intrinsics': original.intrinsics,
                            'camera_to_world': [np.linalg.inv(f.T_CO).tolist() for f in original.frames]})
    points = np.array([[0, 0, 0], [.1, .1, 0], [-.1, .1, .1]])
    result.to_colmap(0, tmp_path / 'roundtrip')
    check = result.reprojection_check(points, 0, colmap_dir=tmp_path / 'roundtrip')
    assert check['max_px'] < 1e-6


def test_mapanything_pose_fit_uses_fixed_calibrated_intrinsics(native_feedforward_runner):
    runner = native_feedforward_runner
    yy, xx = np.indices((32, 32))
    K = np.array([[40, 0, 15.5], [0, 40, 15.5], [0, 0, 1.]])
    depth = 2 + .1*np.sin(xx/4)*np.cos(yy/4)
    world = np.stack([(xx-15.5)/40*depth, (yy-15.5)/40*depth, depth], -1)
    fitted, stats = runner.fit_calibrated_pose(world, np.ones((32, 32), bool), K, np.eye(4))
    np.testing.assert_allclose(fitted, np.eye(4), atol=1e-5)
    assert stats['inlier_ratio'] > .99
    with pytest.raises(ValueError, match='support'):
        runner.fit_calibrated_pose(world, np.zeros((32, 32), bool), K, np.eye(4))


@pytest.mark.skipif(os.getenv('SCANFORGE_SLOW') != '1', reason='isolated GPU environment test')
def test_real_2dgs_cuda_environment():
    from scanforge_server.handheld.refine import probe_environment
    result = probe_environment()
    assert result['ok'], result['status']


@pytest.mark.skipif(os.getenv('SCANFORGE_SLOW') != '1', reason='isolated GPU environment test')
def test_real_mapanything_cuda_environment():
    from scanforge_server.handheld.poses.feedforward import probe_environment
    result = probe_environment()
    assert result['ok'], result['status']
