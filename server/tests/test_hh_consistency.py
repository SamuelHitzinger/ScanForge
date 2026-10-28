"""Phase 3 safety contracts and deliberately injected synthetic faults."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import trimesh

from scanforge_server.handheld import consistency as c, record
from scanforge_server.handheld.evidence import encode_labels, geometry_sha256
from scanforge_server.handheld.provenance import atomic_json, sha256


def recording(tmp_path):
    root = tmp_path / 'bundle/rec'
    root.mkdir(parents=True)
    (root / 'raw.bin').write_bytes(b'immutable observations')
    atomic_json(tmp_path / 'hh/ingest.json', dict(recording_root='bundle/rec',
                recording_sha256={'raw.bin': sha256(root / 'raw.bin')}))
    frames = [dict(id=i, t=i*.1, use=dict(track=True, pose=i % 5 == 0)) for i in range(30)]
    atomic_json(tmp_path / 'hh/frames.json', dict(frames=frames))
    return tmp_path


@pytest.mark.parametrize('change', ['modify', 'add', 'delete'])
def test_recording_tamper_refused(tmp_path, change):
    job = recording(tmp_path)
    assert record.verify_recording(job)['verified']
    p = job / 'bundle/rec/raw.bin'
    if change == 'modify':
        p.write_bytes(b'changed')
    elif change == 'add':
        p.with_name('extra').write_bytes(b'added')
    else:
        p.unlink()
    with pytest.raises(ValueError, match='recording'):
        record.verify_recording(job)


def test_frozen_temporal_splits_are_disjoint_and_reject_changes(tmp_path):
    job = recording(tmp_path)
    split = c.freeze_splits(job, block_size=4)
    assert split['validation'] and split['test']
    assert not set(split['validation']) & set(split['test'])
    assert not any(i % 5 == 0 for i in split['validation'] + split['test'])
    assert c.freeze_splits(job, block_size=4) == split
    data = json.loads((job / 'hh/frames.json').read_text())
    data['frames'][1]['use']['pose'] = True
    atomic_json(job / 'hh/frames.json', data)
    with pytest.raises(ValueError, match='frozen'):
        c.freeze_splits(job, block_size=4)


def synthetic_fault(kind):
    depth = np.zeros((96, 96), np.float32)
    depth[24:72, 24:72] = .3
    rendered = depth.copy()
    labels = (depth > 0).astype(np.uint8)
    reproj = .2
    if kind in ('pose', 'combined'):
        rendered = np.roll(rendered, 7, axis=1)
        rendered[rendered > 0] += .025
        reproj = 7.
    if kind in ('mask', 'combined'):
        labels[32:64, 72:82] = 1
    if kind in ('depth', 'combined'):
        depth[depth > 0] += .055
    return c.frame_residuals(labels, depth, rendered, .006, reprojection_px=reproj,
                             inliers=60, matches=65)


@pytest.mark.parametrize('kind, expected', [('pose', 'pose'), ('mask', 'mask'),
                                           ('depth', 'depth'), ('combined', 'ambiguous')])
def test_synthetic_fault_attribution(kind, expected):
    result = c.attribute_fault(synthetic_fault(kind))
    assert result['fault'] == expected, result
    assert set(result['scores']) == {'pose', 'mask', 'depth'}
    assert result['calibrated_probabilities'] is False


def test_missing_evidence_abstains_and_occluders_do_not_become_faults():
    z = np.full((20, 20), .3)
    r = c.frame_residuals(np.full(z.shape, 2, np.uint8), z, z, .01,
                          reprojection_px=None, inliers=0, matches=0)
    assert c.attribute_fault(r)['fault'] == 'insufficient_evidence'


def test_acceptance_refuses_observed_region_degradation():
    baseline = dict(loss=.4, observed_loss=.02, support=100)
    candidate = dict(loss=.1, observed_loss=.08, support=100)
    assert not c.acceptance_decision([baseline], [candidate])['accepted']
    candidate['observed_loss'] = .02
    assert c.acceptance_decision([baseline], [candidate])['accepted']
    candidate['support'] = 0
    assert not c.acceptance_decision([baseline], [candidate])['accepted']


def test_fixed_map_pnp_registers_without_changing_points():
    rng = np.random.default_rng(6)
    points = rng.uniform(-.1, .1, (100, 3))
    old = points.copy()
    K = np.array([[400., 0, 160], [0, 400, 120], [0, 0, 1]])
    xyz = points + [0, 0, .6]
    pixels = xyz[:, :2] / xyz[:, 2:] * 400 + [160, 120]
    pixels[:15] += 35
    p = c.register_pnp(points, pixels, K)
    assert p['registered'] and p['inliers'] >= 80
    assert np.linalg.norm(np.asarray(p['T_CO'])[:3, 3] - [0, 0, .6]) < 1e-4
    assert np.array_equal(points, old)


def measured_job(tmp_path):
    from scanforge_server.handheld.poses.contract import (PoseResult, Component, FramePose,
        backend_block, write_revision, write_selected)
    job = recording(tmp_path)
    K = np.array([[100., 0, 48], [0, 100, 48], [0, 0, 1]])
    T = np.eye(4); T[2, 3] = .4
    poses = PoseResult(backend_block('colmap_masked', 'test', {}), 'm', 'metric',
        dict(width=96, height=96, K=K.ravel().tolist(), model='PINHOLE'),
        [Component(0)], [FramePose(i, 0, True, T.copy()) for i in range(0, 30, 5)])
    poses.recount()
    write_revision(poses, job / 'poses', input_fingerprint={'fixture': 'test'},
                   model_revisions={}, code_version='test')
    write_selected(job / 'poses', 'colmap_masked', poses.revision, 0)
    mask = 'a'*16
    atomic_json(job / 'hh/masks/current.json', dict(revision=mask))
    atomic_json(job / f'hh/masks/{mask}/report.json', dict(frames=[]))
    (job / 'output').mkdir()
    mesh = trimesh.creation.box(extents=[.1, .1, .1])
    mesh.export(job / 'output/model.ply')
    mesh = trimesh.load(job / 'output/model.ply', process=False)
    atomic_json(job / 'output/evidence.json', dict(mesh_sha256=sha256(job / 'output/model.ply'),
                geometry_sha256=geometry_sha256(mesh), labels=encode_labels(np.zeros(len(mesh.faces))),
                transform_model_to_output=np.eye(4).tolist()))
    atomic_json(job / 'output/report.json', dict(pose_revision=poses.revision, selected_component=0,
                transform_model_to_output=np.eye(4).tolist(), meters_per_unit=1.))
    return job


def test_estimate_snapshot_and_inferred_layer_are_separate_and_verified(tmp_path):
    job = measured_job(tmp_path)
    estimate = record.snapshot_estimate(job)
    revision = estimate['revision']
    old = sha256(job / 'output/model.ply')
    inferred = record.write_inferred(job, job / 'output/model.ply', measured_revision=revision,
                                      provenance={'method': 'synthetic test'})
    assert inferred['hypothetical'] and inferred['layer'] == 'inferred'
    from scanforge_server.handheld.evidence import decode_labels
    assert np.all(decode_labels(inferred['face_labels'], 12) == 2)
    inferred_mesh = job / f'inferred/{inferred["revision"]}/mesh.ply'
    assert b'property uchar evidence' in inferred_mesh.read_bytes()
    assert record.read_inferred(job, inferred['revision']) == inferred
    assert sha256(job / 'output/model.ply') == old
    assert record.inspect_estimate(job, revision)['revision'] == revision
    (job / f'inferred/{inferred["revision"]}/mesh.ply').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='changed'):
        record.read_inferred(job, inferred['revision'])


def test_validation_never_evaluates_test_and_acceptance_is_single_use(tmp_path):
    job = measured_job(tmp_path)
    estimate = record.snapshot_estimate(job)
    seen = []
    def evaluator(ids, revision):
        seen.extend(ids)
        return [dict(id=i, loss=.2, observed_loss=.01, support=100,
                     residuals=synthetic_fault('depth')) for i in ids]
    result = c.run_validation(job, estimate_revision=estimate['revision'], evaluator=evaluator, block_size=4)
    split = c.freeze_splits(job, block_size=4)
    assert set(seen) == set(split['validation'])
    assert not set(seen) & set(split['test'])
    c.acceptance(job, estimate['revision'], validation_revision=result['revision'], evaluator=evaluator)
    assert set(split['test']) <= set(seen)
    with pytest.raises(ValueError, match='consumed'):
        c.acceptance(job, estimate['revision'], validation_revision=result['revision'], evaluator=evaluator)


def test_descriptor_support_excludes_nearby_occluder():
    labels = np.ones((100, 100), np.uint8)
    labels[:, 60:] = 2
    key = cv2.KeyPoint(50., 50., 4.)
    assert not c._key_supported(labels, key)
    assert c._key_supported(labels, cv2.KeyPoint(25., 50., 2.))


def test_renderer_returns_camera_z_and_face_ids():
    mesh = trimesh.creation.box(extents=[.1, .1, .1])
    renderer = c.MeshRenderer(mesh)
    T = np.eye(4); T[2, 3] = .4
    z, faces = renderer.render(np.array([[100., 0, 48], [0, 100., 48], [0, 0, 1]]), T, (96, 96))
    assert z[48, 48] == pytest.approx(.35)
    assert 0 <= faces[48, 48] < len(mesh.faces)
    assert z[0, 0] == 0


def test_frozen_split_detects_changed_derived_observation(tmp_path):
    job = recording(tmp_path)
    (job / 'hh/track').mkdir()
    frame = job / 'hh/track/f_000001.jpg'
    frame.write_bytes(b'original derived image')
    c.freeze_splits(job, block_size=4)
    frame.write_bytes(b'replaced derived image')
    with pytest.raises(ValueError, match='frozen'):
        c.freeze_splits(job, block_size=4)


def textured_job(tmp_path):
    """Real image features, COLMAP text tracks, PnP and rasterized planar depth."""
    from scanforge_server.handheld.poses.contract import (PoseResult, Points, write_revision,
                                                         write_selected)
    from scanforge_server.handheld.labels import save
    job = measured_job(tmp_path)
    selected = record.read_json(job / 'poses/selected.json')
    poses = PoseResult.read(job / 'poses/colmap_masked' / selected['revision'] / 'poses.json')
    K = np.array([[200., 0, 127.5], [0, 200., 127.5], [0, 0, 1]])
    poses.intrinsics.update(width=256, height=256, K=K.ravel().tolist())
    image = np.random.default_rng(37).integers(0, 256, (256, 256), dtype=np.uint8)
    (job / 'images').mkdir()
    (job / 'hh/track').mkdir()
    (job / 'hh/depth').mkdir()
    for fid in range(30):
        cv2.imwrite(str(job / 'hh/track' / f'f_{fid:06d}.jpg'), image)
        if fid % 5 == 0:
            cv2.imwrite(str(job / 'images' / f'f_{fid:06d}.jpg'), image)
        np.savez(job / 'hh/depth' / f'f_{fid:06d}.npz', depth=np.full((256, 256), .39, np.float32),
                 valid=np.ones((256, 256), bool), K=K, t_unc_ms=np.asarray(1.))
    decoded = cv2.imread(str(job / 'images/f_000000.jpg'), cv2.IMREAD_GRAYSCALE)
    keys, _ = cv2.SIFT_create(nfeatures=6000).detectAndCompute(decoded, None)
    xy = np.asarray([k.pt for k in keys])
    xyz = np.column_stack(((xy[:, 0] - K[0, 2]) / K[0, 0] * .39,
                           (xy[:, 1] - K[1, 2]) / K[1, 1] * .39, np.full(len(xy), -.01)))
    points = Points(xyz, [[(i, x, y) for i in range(0, 30, 5)] for x, y in xy])
    model = job / 'fixture-model'
    poses.to_colmap(0, model, points)
    poses.revision = None
    for comp in poses.components:
        comp.revision = None
    write_revision(poses, job / 'poses', input_fingerprint={'fixture': 'textured'}, model_revisions={},
                   code_version='test', artifacts={f'colmap/0/{p.name}': p for p in model.iterdir()})
    write_selected(job / 'poses', 'colmap_masked', poses.revision, 0)
    mask = job / ('hh/masks/' + 'a'*16)
    for i in range(30):
        save(mask / 'labels_track' / f'f_{i:06d}.png', np.ones((256, 256), np.uint8))
        if i % 5 == 0:
            save(mask / 'labels' / f'f_{i:06d}.png', np.ones((256, 256), np.uint8))
    atomic_json(mask / 'report.json', dict(frames=[dict(id=i, identity_status='tracking') for i in range(30)]))
    mesh = trimesh.creation.box(extents=[.6, .6, .02])
    mesh.export(job / 'output/model.ply')
    mesh = trimesh.load(job / 'output/model.ply', process=False)
    side = record.read_json(job / 'output/evidence.json')
    side.update(mesh_sha256=sha256(job / 'output/model.ply'), geometry_sha256=geometry_sha256(mesh))
    atomic_json(job / 'output/evidence.json', side)
    report = record.read_json(job / 'output/report.json')
    report['pose_revision'] = poses.revision
    atomic_json(job / 'output/report.json', report)
    return job


def test_real_sift_pnp_validation_does_not_decode_test_frames(tmp_path, monkeypatch):
    from scanforge_server.handheld import adapter
    job = textured_job(tmp_path)
    loaded = []
    actual_load = adapter.load_depth
    def load(job_dir, fid):
        loaded.append(fid)
        return actual_load(job_dir, fid)
    monkeypatch.setattr(adapter, 'load_depth', load)
    result = c.run_validation(job, block_size=4)
    split = c.freeze_splits(job, block_size=4)
    assert set(loaded) == set(split['validation'])
    assert not set(loaded) & set(split['test'])
    assert all(row['registration']['inliers'] >= 12 for row in result['frames'])
    assert all(row['observed_loss'] < .001 for row in result['frames'])
    verdict = c.acceptance(job, result['estimate_revision'], validation_revision=result['revision'])
    assert not verdict['accepted']  # identical estimate is not an improvement
    assert set(split['test']) <= set(loaded)


def test_observed_geometry_guard_rejects_deleted_measured_surface(tmp_path):
    job = measured_job(tmp_path)
    baseline = record.snapshot_estimate(job)['revision']
    mesh = trimesh.load(job / 'output/model.ply', process=False)
    mesh.update_faces(np.arange(len(mesh.faces)) != 0)
    mesh.export(job / 'output/model.ply')
    mesh = trimesh.load(job / 'output/model.ply', process=False)
    side = record.read_json(job / 'output/evidence.json')
    side.update(mesh_sha256=sha256(job / 'output/model.ply'), geometry_sha256=geometry_sha256(mesh),
                labels=encode_labels(np.zeros(len(mesh.faces))))
    atomic_json(job / 'output/evidence.json', side)
    candidate = record.snapshot_estimate(job)['revision']
    assert not c._observed_geometry_guard(job, baseline, candidate)['passed']


def test_acceptance_cannot_hide_local_observed_damage_in_frame_average():
    baseline = dict(loss=.5, observed_loss=.1, support=100)
    candidate = dict(loss=.1, observed_loss=.05, support=100, observed_degraded_pixels=1)
    assert not c.acceptance_decision([baseline], [candidate])['accepted']


def test_snapshot_refuses_heldout_frames_in_training_poses(tmp_path):
    from scanforge_server.handheld.poses.contract import (PoseResult, FramePose, write_revision, write_selected)
    job = measured_job(tmp_path)
    selected = record.read_json(job / 'poses/selected.json')
    poses = PoseResult.read(job / 'poses/colmap_masked' / selected['revision'] / 'poses.json')
    poses.frames.append(FramePose(1, 0, True, poses.frames[0].T_CO.copy()))
    poses.recount()
    write_revision(poses, job / 'poses', input_fingerprint={'bad': True}, model_revisions={}, code_version='test')
    write_selected(job / 'poses', 'colmap_masked', poses.revision, 0)
    report = record.read_json(job / 'output/report.json'); report['pose_revision'] = poses.revision
    atomic_json(job / 'output/report.json', report)
    with pytest.raises(ValueError, match='held-out'):
        record.snapshot_estimate(job)


def test_inferred_patch_can_be_checked_without_promoting_it_to_measured(tmp_path):
    job = measured_job(tmp_path)
    baseline = record.snapshot_estimate(job)['revision']
    patch = trimesh.Trimesh(vertices=[[1, 1, 1], [1, 2, 1], [2, 1, 1]], faces=[[0, 1, 2]], process=False)
    patch.export(job / 'patch.ply')
    layer = record.write_inferred(job, job / 'patch.ply', measured_revision=baseline,
                                   provenance={'method': 'test patch'})
    candidate = dict(inferred_revision=layer['revision'], mesh_role='patch')
    merged = c.candidate_mesh(job, candidate)
    base, _, _ = record.estimate_mesh(job, baseline)
    assert len(merged.faces) == len(base.faces) + 1
    assert c._observed_geometry_guard(job, baseline, candidate)['passed']
    assert record.read_inferred(job, layer['revision'])['hypothetical']
    assert sha256(job / 'output/model.ply') == record.read_json(job / 'output/evidence.json')['mesh_sha256']


def test_real_pipeline_phase3_integration_when_available(tmp_path):
    import os
    import shutil
    if os.environ.get('SCANFORGE_SLOW') != '1':
        pytest.skip('pending real pipeline integration: set SCANFORGE_SLOW=1 and SCANFORGE_HH_PHASE3_JOB')
    source = os.environ.get('SCANFORGE_HH_PHASE3_JOB')
    if not source:
        pytest.skip('pending integration: no completed real handheld job supplied')
    source = Path(source)
    required = ['hh/ingest.json', 'hh/frames.json', 'poses/selected.json', 'output/model.ply', 'output/evidence.json']
    if any(not (source / name).exists() for name in required):
        pytest.skip('pending integration: real job has not completed all prerequisite stages')
    # Work only on a copy; this test must not consume a user's real untouched test.
    job = tmp_path / 'real-job'
    for name in ['hh', 'poses', 'images', 'output']:
        shutil.copytree(source / name, job / name)
    root = record.read_json(source / 'hh/ingest.json')['recording_root']
    shutil.copytree(record.inside(source, root), record.inside(job, root))
    from scanforge_server.handheld.coverage import run_coverage
    coverage = run_coverage(job)
    result = c.run_validation(job)
    assert coverage['used_frames']
    assert any(row['status'] == 'evaluated' for row in result['frames'])
