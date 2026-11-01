"""Join safety: known transforms, independent evidence, immutable publication."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def cloud(seed=8, n=900):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    p /= np.linalg.norm(p, axis=1)[:, None]
    p *= (1 + .19 * p[:, 0] * p[:, 1] + .13 * p[:, 2]**3)[:, None]
    return p * [.13, .08, .06]


def transform():
    T = np.eye(4)
    T[:3, :3] = 1.7 * Rotation.from_euler('xyz', [24, -31, 58], degrees=True).as_matrix()
    T[:3, 3] = [.2, -.13, .05]
    return T


def move(p, T):
    return p @ T[:3, :3].T + T[:3, 3]


def test_geometric_registrar_recovers_noisy_partial_similarity():
    from scanforge_server.handheld.poses.join import geometric_candidates
    a = cloud()
    T = transform()
    b = move(a, np.linalg.inv(T))
    b = b[np.random.default_rng(2).choice(len(b), 740, replace=False)]
    b += np.random.default_rng(4).normal(0, .00015, b.shape)
    candidates = geometric_candidates(b, a)
    assert candidates
    error = np.sqrt(np.mean(np.sum((move(b, candidates[0].T) - move(b, T))**2, axis=1)))
    assert error < .001, error


def test_symmetric_shape_has_distinct_low_cost_solutions():
    from scanforge_server.handheld.poses.join import geometric_candidates, symmetry_ambiguity, check_candidate
    # An ellipsoid has four exactly equivalent proper rotations.
    p = cloud(n=240)
    p = np.concatenate([p * s for s in ([1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1])])
    candidates = geometric_candidates(p, p)
    assert symmetry_ambiguity(candidates, p, p)['ambiguous']
    report = check_candidate(p, p, candidates[0], candidates=candidates, reverse=candidates[0])
    assert not report['accepted'] and 'symmetry' in report['reasons']


def test_mutual_inconsistency_rejected():
    from scanforge_server.handheld.poses.join import Candidate, check_candidate
    a = cloud()
    bad_reverse = np.eye(4)
    bad_reverse[0, 3] = .2
    report = check_candidate(a, a, Candidate(np.eye(4)), reverse=Candidate(bad_reverse))
    assert not report['accepted']
    assert 'mutual_consistency' in report['reasons']


def test_missing_image_or_free_space_evidence_never_accepts():
    from scanforge_server.handheld.poses.join import Candidate, check_candidate
    a = cloud()
    report = check_candidate(a, a, Candidate(np.eye(4)), reverse=Candidate(np.eye(4)))
    assert not report['accepted']
    assert {'image_evidence', 'free_space'} <= set(report['reasons'])


def test_foundationpose_pose_conversion_preserves_similarity_direction():
    from scanforge_server.handheld.poses.foundationpose import candidate_from_poses
    T = transform()
    sa, sb = .2, .34
    frames = []
    native = []
    for fid in range(3):
        B = np.eye(4)
        B[:3, 3] = [.01 * fid, 0, .8]
        # C metres <- B model, A model <- B model (known T).
        C_B = B.copy()
        C_B[:3, :] *= sb
        C_A = C_B @ np.linalg.inv(T)
        C_A[:3, :3] /= sa
        frames.append({'id': fid, 'T_CO': B.reshape(-1).tolist()})
        native.append({'id': fid, 'T_CO': C_A.reshape(-1).tolist()})
    out = candidate_from_poses(native, frames, sa, sb)
    np.testing.assert_allclose(out['T'], T, atol=1e-10)
    assert out['consistency']['max_translation_units'] < 1e-10


def test_foundationpose_probe_reports_missing_runtime():
    from scanforge_server.handheld.poses.foundationpose import probe_environment
    out = probe_environment({'docker': 'scanforge-nonexistent-docker-command', 'probe_timeout_s': 1})
    assert out['ok'] is False
    assert 'not evaluated' in out['status']


def evidence(points, *, behind=0.):
    """Real z-buffered observations of an asymmetric surface, in metres."""
    from scanforge_server.handheld.coarse_model import Sample, project
    K = np.array([[125., 0, 47.5], [0, 125., 47.5], [0, 0, 1.]])
    samples = []
    for fid, tx in enumerate((-.035, 0., .035)):
        T = np.eye(4)
        T[:3, 3] = [tx, 0, .45]
        u, v, z, inside = project(points, K, T, (96, 96))
        depth = np.full((96, 96), np.inf)
        np.minimum.at(depth, (v[inside], u[inside]), z[inside]+behind)
        depth[~np.isfinite(depth)] = 0
        label = (depth > 0).astype(np.uint8)
        samples.append(Sample(fid, fid*.2, label, depth, depth > 0, K, T))
    return samples


EVIDENCE_CONFIG = {'foundationpose': False, 'geometry': {'erode_px': 0, 'max_grid_resolution': 32,
                                                        'voxel_m': .005, 'min_views': 3}}


def test_positive_free_space_conflict_rejected_by_real_coarse_model():
    from scanforge_server.handheld.poses.join import Candidate, check_candidate
    from scanforge_server.handheld.coarse_model import CoarseModel
    from scanforge_server.handheld.geomcheck import DEFAULTS
    points = cloud(n=1800)
    samples = evidence(points, behind=.10)
    scale = {'meters_per_unit': 1., 'uncertainty': .001}
    model = CoarseModel(samples, scale, {**DEFAULTS, **EVIDENCE_CONFIG['geometry']})
    report = check_candidate(points, points, Candidate(np.eye(4)), reverse=Candidate(np.eye(4)),
                             candidates=[Candidate(np.eye(4), cost=0, inlier_ratio=1)],
                             source_model=model, target_model=model, source_samples=samples,
                             target_samples=samples, source_scale=scale, target_scale=scale, config=EVIDENCE_CONFIG)
    assert not report['accepted']
    assert 'free_space' in report['reasons']
    assert max(report['free_space']['conflict_fractions']) > .1


def test_contradictory_masks_reject_even_with_perfect_geometry():
    from scanforge_server.handheld.poses.join import Candidate, check_candidate
    from scanforge_server.handheld.coarse_model import CoarseModel
    from scanforge_server.handheld.geomcheck import DEFAULTS
    points = cloud(n=1800)
    samples = evidence(points)
    scale = {'meters_per_unit': 1., 'uncertainty': .001}
    model = CoarseModel(samples, scale, {**DEFAULTS, **EVIDENCE_CONFIG['geometry']})
    import copy
    bad = copy.deepcopy(samples)
    for s in bad:
        s.labels[:] = 0
    report = check_candidate(points, points, Candidate(np.eye(4)), reverse=Candidate(np.eye(4)),
                             candidates=[Candidate(np.eye(4), cost=0, inlier_ratio=1)],
                             source_model=model, target_model=model, source_samples=bad,
                             target_samples=samples, source_scale=scale, target_scale=scale, config=EVIDENCE_CONFIG)
    assert not report['accepted']
    assert 'image_evidence' in report['reasons']


def make_job(root, *, two_components=False, dense_plane=False):
    import cv2
    import open3d as o3d
    from scanforge_server.handheld.poses.contract import Component, FramePose, PoseResult, backend_block, write_revision, write_selected
    from scanforge_server.handheld.provenance import publish_masks
    points = cloud(n=1800)
    samples = evidence(points)
    if dense_plane:
        for sample in samples:
            sample.depth[:] = .4
            sample.valid[:] = True
            sample.labels[:] = 1
    root.mkdir(parents=True, exist_ok=True)
    stage = root/'mask-staging'
    (stage/'labels').mkdir(parents=True)
    (root/'hh/depth').mkdir(parents=True)
    (root/'images').mkdir()
    components, frames, table, rows, artifacts = [], [], [], [], {}
    for cid in range(2 if two_components else 1):
        gauge = transform() if cid == 1 else np.eye(4)
        pc = move(points, np.linalg.inv(gauge))
        unit = np.linalg.norm(gauge[:3, 0])
        geometry = root/f'points{cid}.ply'
        o3d.io.write_point_cloud(str(geometry), o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc)))
        artifacts[f'points/{cid}.ply'] = geometry
        components.append(Component(cid, frames=3, points=len(pc), geometry={'file': f'points/{cid}.ply', 'units': 'model'},
                                    scale={'status': 'similarity', 'provisional_meters_per_unit': unit, 'uncertainty': .001*unit}))
        for sample in samples:
            fid = cid*3+sample.id
            pose = sample.T @ gauge
            pose[:3, :] /= unit
            frames.append(FramePose(fid, cid, True, pose))
            table.append({'id': fid, 't': fid*.2, 'use': {'pose': True}, 'depth': {'t': fid*.2}})
            rows.append({'id': fid, 'identity_status': 'tracking', 'tracklet_id': cid})
            cv2.imwrite(str(stage/f'labels/f_{fid:06d}.png'), sample.labels)
            cv2.imwrite(str(root/f'images/f_{fid:06d}.jpg'), np.full((96, 96, 3), 127, np.uint8))
            np.savez(root/f'hh/depth/f_{fid:06d}.npz', depth=sample.depth, valid=sample.valid, K=sample.K, t_unc_ms=0.)
    (stage/'report.json').write_text(json.dumps({'frames': rows}))
    (stage/'events.jsonl').write_text('')
    publish_masks(root, stage, dict(inputs={}, config={}, model_revisions={}, code_version='test'))
    (root/'hh/frames.json').write_text(json.dumps({'frames': table}))
    intrinsics = {'width': 96, 'height': 96, 'K': samples[0].K.reshape(-1).tolist(), 'model': 'PINHOLE'}
    (root/'hh/camera.json').write_text(json.dumps(intrinsics))
    result = PoseResult(backend_block('test', '1', {}), 'model', 'similarity', intrinsics, components, frames)
    path = write_revision(result, root/'poses', input_fingerprint={'test': 1}, model_revisions={}, code_version='test', artifacts=artifacts)
    write_selected(root/'poses', 'test', result.revision, 0)
    return result, path


@pytest.mark.parametrize('dependency', ['shared_source', 'backend_script'])
def test_join_revision_changes_with_implementation_dependencies(tmp_path, monkeypatch, dependency):
    import copy
    from scanforge_server.handheld import provenance
    from scanforge_server.handheld.poses import join, foundationpose
    import shutil
    result, _ = make_job(tmp_path)
    source = join._source(tmp_path, result)
    artifacts = join._artifacts(tmp_path, result)
    scripts = tmp_path / 'scripts'
    shutil.copytree(foundationpose.SCRIPTS, scripts)
    monkeypatch.setattr(foundationpose, 'SCRIPTS', scripts)
    monkeypatch.setattr(provenance, 'stage_code_version', lambda *a, **k: 'source-before')
    first = join._publish(tmp_path, copy.deepcopy(result), [source], {}, artifacts)
    if dependency == 'shared_source':
        monkeypatch.setattr(provenance, 'stage_code_version', lambda *a, **k: 'source-after')
    else:
        with (scripts / 'Dockerfile').open('a') as f:
            f.write('\n# build implementation changed\n')
    second = join._publish(tmp_path, copy.deepcopy(result), [source], {}, artifacts)
    assert first.revision != second.revision


def test_accepted_join_published_immutably_and_selection_unchanged(tmp_path):
    from scanforge_server.handheld.poses.join import join_components
    from scanforge_server.handheld.poses.contract import PoseResult, revision_path
    result, original = make_job(tmp_path, two_components=True)
    before = {p: p.read_bytes() for p in original.parent.rglob('*') if p.is_file()}
    selection = (tmp_path/'poses/selected.json').read_bytes()
    out = join_components(tmp_path, result, config=EVIDENCE_CONFIG)
    assert out.joins[0]['accepted'], out.joins[0]['checks']
    np.testing.assert_allclose(np.array(out.joins[0]['T']).reshape(4, 4), transform(), atol=1e-6)
    assert out.revision != result.revision
    PoseResult.read(revision_path(tmp_path/'poses', 'joined', out.revision)).validate()
    assert all(p.read_bytes() == content for p, content in before.items())
    assert (tmp_path/'poses/selected.json').read_bytes() == selection


def test_separate_recordings_cli_preserves_sources_and_frame_ids(tmp_path):
    a, b = tmp_path/'a', tmp_path/'b'
    _, pa = make_job(a)
    _, pb = make_job(b)
    before_a, before_b = pa.read_bytes(), pb.read_bytes()
    config = tmp_path/'config.json'
    config.write_text(json.dumps(EVIDENCE_CONFIG))
    proc = subprocess.run([sys.executable, '-m', 'scanforge_server.handheld.poses.join', str(a), '--with', str(b), '--config', str(config)],
                          capture_output=True, text=True, timeout=120, env={**os.environ, 'OMP_NUM_THREADS': '2'})
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.splitlines()[-1])
    assert out['accepted'] == 1, out
    assert pa.read_bytes() == before_a and pb.read_bytes() == before_b
    from scanforge_server.handheld.poses.contract import PoseResult
    poses = PoseResult.read(Path(out['path']))
    assert [f.id for f in poses.frames] == [0, 1, 2]
    assert poses.components[-1].frames == 0
    assert poses.components[-1].diagnostics['source']['job'] == str(b.resolve())


def test_provisional_scale_is_fitted_when_pose_backend_has_none(tmp_path):
    from scanforge_server.handheld.poses.join import _context, _config
    result, _ = make_job(tmp_path)
    result.components[0].scale = {'status': 'similarity', 'provisional_meters_per_unit': None, 'uncertainty': None}
    context = _context(tmp_path, result, _config(EVIDENCE_CONFIG))[0]
    assert context['scale'] is not None
    assert context['scale']['meters_per_unit'] == pytest.approx(1, abs=.01)
    assert result.components[0].scale['provisional_meters_per_unit'] is None


def test_occluder_pixels_are_unavailable_not_positive_image_evidence():
    from scanforge_server.handheld.poses.join import _image_check, _config
    from scanforge_server.handheld.geomcheck import DEFAULTS
    points = cloud()
    samples = evidence(points)
    for s in samples:
        s.labels[:] = 2
    report = _image_check(points, samples, {'meters_per_unit': 1, 'uncertainty': .001}, DEFAULTS, _config())
    assert report['points'] == 0 and not report['ok']


def test_foundationpose_inconsistent_frame_poses_cannot_be_a_candidate():
    from scanforge_server.handheld.poses.foundationpose import candidate_from_poses
    rows = [{'id': i, 'T_CO': np.eye(4).tolist()} for i in range(3)]
    native = [{'id': i, 'T_CO': np.eye(4).tolist()} for i in range(3)]
    native[2]['T_CO'][0][3] = 1.
    out = candidate_from_poses(native, rows, 1, 1)
    assert not out['consistency']['ok']
    assert out['consistency']['max_translation_units'] == pytest.approx(1.)


def test_foundationpose_can_use_supported_tsdf_surface():
    from scanforge_server.handheld.poses.foundationpose import mesh_from_tsdf
    from scanforge_server.handheld.coarse_model import CoarseModel, Sample
    from scanforge_server.handheld.geomcheck import DEFAULTS
    K = np.array([[60., 0, 15.5], [0, 60., 15.5], [0, 0, 1.]])
    depth = np.full((32, 32), .4)
    samples = []
    for i, x in enumerate([-.02, 0, .02]):
        T = np.eye(4)
        T[0, 3] = x
        samples.append(Sample(i, i*.2, np.ones((32, 32), np.uint8), depth, depth > 0, K, T))
    model = CoarseModel(samples, {'meters_per_unit': 1., 'uncertainty': .001},
                        {**DEFAULTS, 'max_grid_resolution': 32, 'voxel_m': .005})
    mesh = mesh_from_tsdf(model)
    assert len(mesh.faces) > 20
    assert np.max(np.abs(mesh.vertices[:, 2]-.4)) < .01


def test_rejected_join_still_publishes_separate_components(tmp_path):
    from scanforge_server.handheld.poses.join import join_components
    result, _ = make_job(tmp_path, two_components=True)
    (tmp_path/'hh/masks/current.json').unlink()
    out = join_components(tmp_path, result, config=EVIDENCE_CONFIG)
    assert not out.joins[0]['accepted']
    assert 'image_evidence' in out.joins[0]['checks']['reasons']
    assert [f.component for f in out.frames] == [0, 0, 0, 1, 1, 1]
    assert len(out.components) == 2


def test_changed_join_evidence_aborts_publication(tmp_path):
    from scanforge_server.handheld.poses.join import _source, _publish, _config, _artifacts
    result, _ = make_job(tmp_path)
    source = _source(tmp_path, result)
    (tmp_path/'hh/depth/f_000000.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='evidence changed'):
        _publish(tmp_path, result, [source], _config(EVIDENCE_CONFIG), _artifacts(tmp_path, result))
    assert not (tmp_path/'poses/joined/current.json').exists()


def test_tsdf_only_component_supplies_geometric_registration_surface(tmp_path):
    from scanforge_server.handheld.poses.join import _context, _config
    result, _ = make_job(tmp_path, dense_plane=True)
    result.components[0].geometry = None
    context = _context(tmp_path, result, _config(EVIDENCE_CONFIG))[0]
    assert len(context['points']) > 20
    assert np.max(np.abs(context['points'][:, 2]+.05)) < .02


@pytest.mark.skipif(os.environ.get('SCANFORGE_SLOW') != '1', reason='slow: real COLMAP and scene rendering')
@pytest.mark.parametrize('scenario', ['regrip', 'setdown'])
def test_join_real_colmap_splits_against_gt(tmp_path, monkeypatch, scenario):
    """Reuse the existing real-COLMAP scene harness; never manufacture splits.

    The original test creates make_scene, oracle masks, ingest and actual COLMAP
    estimates. A run with fewer than two components reports that fact explicitly.
    GT is consumed only after joining. No estimate is replaced by a GT pose.
    """
    import copy
    from test_hh_colmap import test_real_colmap_synthetic
    from scanforge_server.handheld.poses import contract, metrics
    from scanforge_server.handheld.poses.join import join_components
    root = Path(os.environ.get('SCANFORGE_JOIN_RESULTS', tmp_path))
    monkeypatch.setenv('SCANFORGE_COLMAP_RESULTS', str(root))
    test_real_colmap_synthetic(tmp_path, scenario)
    scene = root/scenario
    job = scene/'job'
    poses = contract.read_revision(job/'poses', 'colmap_masked')
    joined = join_components(job, poses, config={'foundationpose': False})
    gt = metrics.read_gt_poses(scene/'scene/gt/poses.json')
    meta = json.loads((scene/'scene/gt/meta.json').read_text())
    aliases = {'regrip': 'regrip', 'setdown': 'setdown', 'set_down': 'setdown',
               'pick_up': 'setdown', 'release': 'regrip', 'recontact': 'regrip'}
    events = [{'type': aliases[e['name']], 'frame_range': e['frames']} for e in meta.get('events', []) if e['name'] in aliases]
    audit = []
    for j in joined.joins:
        if not j['accepted']:
            continue
        T = np.array(j['T']).reshape(4, 4)
        s = np.linalg.norm(T[:3, 0])
        merged, _ = contract.change_gauge(copy.deepcopy(joined), j['from'], np.empty((0, 3)),
                                           scale=s, R=T[:3, :3]/s, t=T[:3, 3])
        for f in merged.frames:
            if f.component == j['from']:
                f.component = j['to']
        # These are metric-audit copies only, never a published merged model.
        for c in merged.components:
            c.diagnostics.pop('transitions', None)
        merged.recount()
        try:
            measurement = metrics.transition_metrics(merged, gt, events, meta['calibration_frames'], meta['eval_frames'],
                                                      component=j['to'], rot_threshold_deg=1., trans_threshold_mm=1.)
            audit.append({'from': j['from'], 'to': j['to'], 'metrics': measurement})
        except ValueError as exc:
            audit.append({'from': j['from'], 'to': j['to'], 'not_evaluable': str(exc)})
    evaluable = [r['metrics']['summary'] for r in audit if 'metrics' in r and r['metrics']['summary']['evaluable_events']]
    wrong = sum(r['wrong_joins'] for r in evaluable) if evaluable else None
    report = {'scenario': scenario, 'components': len(poses.components), 'joins': joined.joins,
              'accepted': sum(j['accepted'] for j in joined.joins), 'audit': audit, 'wrong_joins': wrong,
              'note': 'No accepted/evaluable joins means wrong_joins=null, not a measured zero.'}
    (scene/'join-measurement.json').write_text(json.dumps(report, indent=2))
    print('JOIN_MEASUREMENT='+json.dumps(report))
    assert wrong in (None, 0), report


@pytest.mark.skipif(os.environ.get('SCANFORGE_SLOW') != '1', reason='slow: real FoundationPose GPU registration')
def test_foundationpose_actual_registration():
    import importlib.util
    script = Path(__file__).parents[1]/'scripts/foundationpose/synthetic_smoke.py'
    spec = importlib.util.spec_from_file_location('foundationpose_smoke', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from scanforge_server.handheld.poses.foundationpose import probe_environment
    probe = probe_environment()
    if not probe['ok']:
        pytest.skip(probe['status'])
    report = module.run()
    assert report['status'] == 'evaluated'
    assert report['registration']['consistency']['frames'] == 3
    assert np.isfinite(np.asarray(report['registration']['T'])).all()
    print('FOUNDATIONPOSE_MEASUREMENT='+json.dumps(report))
