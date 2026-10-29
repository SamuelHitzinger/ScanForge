"""Masked SfM safety tests and opt-in, measured COLMAP synthetic experiments."""
import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scanforge_server.handheld import labels, transitions
from scanforge_server.handheld.poses import colmap_masked as cm, runner, contract


def selection_revision(root, mask_revision, groups, *, version):
    camera = dict(width=64, height=48, K=[50., 0, 31.5, 0, 50., 23.5, 0, 0, 1.], model='PINHOLE')
    result = contract.PoseResult(contract.backend_block('colmap_masked', 'test', {}), 'model', 'similarity', camera,
        [contract.Component(cid, len(ids)) for cid, ids in groups.items()],
        [contract.FramePose(fid, cid, True, np.eye(4)) for cid, ids in groups.items() for fid in ids])
    contract.write_revision(result, root / 'poses',
        input_fingerprint={f'hh/masks/{mask_revision}/report.json': version},
        model_revisions={}, code_version=version)
    return result


def test_manual_selection_remaps_to_corrected_mask_pose_revision(tmp_path):
    old = selection_revision(tmp_path, 'a'*16, {0: [0, 1, 2], 1: [3, 4]}, version='old')
    contract.write_selected(tmp_path / 'poses', 'colmap_masked', old.revision, 0, manual=True)
    corrected = selection_revision(tmp_path, 'b'*16, {7: [0, 1, 2], 0: [3, 4]}, version='new')
    runner._select(tmp_path, corrected, 1)
    selected = contract.read_selected(tmp_path / 'poses')
    assert selected['revision'] == corrected.revision
    assert selected['component'] == 7 and selected['manual']
    remap = json.loads((tmp_path / 'poses/selection_remap.json').read_text())
    assert remap['from']['revision'] == old.revision
    assert remap['to']['revision'] == corrected.revision
    assert remap['overlap_frames'] == [0, 1, 2]


def test_manual_selection_requests_review_when_corrected_component_splits(tmp_path):
    old = selection_revision(tmp_path, 'a'*16, {0: [0, 1, 2, 3]}, version='old')
    contract.write_selected(tmp_path / 'poses', 'colmap_masked', old.revision, 0, manual=True)
    corrected = selection_revision(tmp_path, 'b'*16, {0: [0, 1], 1: [2, 3]}, version='new')
    with pytest.raises(runner.ToolError, match='select.*component'):
        runner._select(tmp_path, corrected, 1)
    assert not (tmp_path / 'poses/selected.json').exists()
    pending = contract.read_selection_required(tmp_path / 'poses')
    assert pending['revision'] == corrected.revision
    # Both direct selection and the reusable runner remain gated on retries.
    with pytest.raises(runner.ToolError, match='select.*component'):
        runner._select(tmp_path, corrected, 1)
    with pytest.raises(runner.ToolError, match='select.*component'):
        runner.run_poses(tmp_path, tmp_path / 'labels')
    assert not (tmp_path / 'poses/selected.json').exists()


def test_manual_selection_keeps_revision_while_mask_inputs_still_apply(tmp_path):
    old = selection_revision(tmp_path, 'a'*16, {0: [0, 1, 2]}, version='old')
    contract.write_selected(tmp_path / 'poses', 'colmap_masked', old.revision, 0, manual=True)
    recomputed = selection_revision(tmp_path, 'a'*16, {1: [0, 1, 2]}, version='new')
    runner._select(tmp_path, recomputed, 1)
    assert contract.read_selected(tmp_path / 'poses')['revision'] == old.revision


def test_transition_detector_ignores_unsampled_source_frames():
    table = {'frames': [{'id': i, 't': i * .6, 'use': {'track': i % 2 == 0}} for i in range(5)]}
    report = {'frames': [{'id': i, 'identity_status': 'tracking', 'tracklet_id': 0} for i in (0, 2, 4)]}
    assert transitions.detect_events(table, report) == []
    report['frames'][1]['identity_status'] = 'lost'
    assert any(e['type'] == 'exit' for e in transitions.detect_events(table, report))


def test_manual_selection_does_not_preserve_stale_masks_even_for_same_pose_revision(tmp_path):
    old = selection_revision(tmp_path, 'a'*16, {0: [0, 1, 2]}, version='old')
    contract.write_selected(tmp_path / 'poses', 'colmap_masked', old.revision, 0, manual=True)
    from scanforge_server.handheld.provenance import atomic_json
    atomic_json(tmp_path / 'hh/masks/current.json', {'revision': 'b'*16})
    with pytest.raises(runner.ToolError, match='select.*component'):
        runner._select(tmp_path, old, 1)
    assert not (tmp_path / 'poses/selected.json').exists()


def test_manual_joined_selection_remaps_using_its_local_mask_source(tmp_path):
    camera = dict(width=64, height=48, K=[50., 0, 31.5, 0, 50., 23.5, 0, 0, 1.], model='PINHOLE')
    old = contract.PoseResult(contract.backend_block('joined', 'test', {}), 'model', 'similarity', camera,
        [contract.Component(0, 3)], [contract.FramePose(fid, 0, True, np.eye(4)) for fid in range(3)])
    contract.write_revision(old, tmp_path / 'poses', input_fingerprint=[{'job': str(tmp_path), 'mask_revision': 'a'*16}],
                            model_revisions={}, code_version='old')
    contract.write_selected(tmp_path / 'poses', 'joined', old.revision, 0, manual=True)
    new = selection_revision(tmp_path, 'b'*16, {5: [0, 1, 2]}, version='new')
    runner._select(tmp_path, new, 1)
    assert contract.read_selected(tmp_path / 'poses')['revision'] == new.revision
    assert contract.read_selected(tmp_path / 'poses')['component'] == 5


@pytest.mark.parametrize('backend', ['bundlesdf', 'both'])
@pytest.mark.parametrize('script', ['runner.py', 'Dockerfile', 'fix.patch', 'nested/helper.sh'])
def test_pose_resume_invalidated_by_backend_implementation(tmp_path, monkeypatch, backend, script):
    from scanforge_server.handheld.poses import bundlesdf
    from scanforge_server.handheld.provenance import StageProvenance
    scripts = tmp_path / 'backend'
    target = scripts / script
    target.parent.mkdir(parents=True)
    target.write_text('implementation v1')
    monkeypatch.setattr(bundlesdf, 'SCRIPTS', scripts)
    image = ['sha256:image1']
    monkeypatch.setattr(bundlesdf, 'probe_environment', lambda cfg: {
        'ok': True, 'environment': {'image_id': image[0]}})
    monkeypatch.setattr(cm, 'colmap_version', lambda: 'test-colmap')
    root = tmp_path / 'job'
    result = selection_revision(root, 'a'*16, {0: [0, 1, 2]}, version='old')
    contract.write_selected(root / 'poses', 'colmap_masked', result.revision, 0)
    ctx = SimpleNamespace(job_dir=root, job={'pose_backend': backend})
    record = StageProvenance(ctx, 'poses', runner.st_poses)
    record.declare(outputs=[contract.revision_path(root / 'poses', 'colmap_masked', result.revision).parent.relative_to(root)])
    record.publish()
    assert StageProvenance(ctx, 'poses', runner.st_poses).valid()
    (scripts / 'probe.json').write_text('{"status":"new observation"}')
    assert StageProvenance(ctx, 'poses', runner.st_poses).valid()
    target.write_text('implementation v2')
    assert not StageProvenance(ctx, 'poses', runner.st_poses).valid()
    target.write_text('implementation v1')
    assert StageProvenance(ctx, 'poses', runner.st_poses).valid()
    image[0] = 'sha256:image2'
    assert not StageProvenance(ctx, 'poses', runner.st_poses).valid()


@pytest.mark.parametrize('span', [[2, 1], ['1', '2'], [1], None])
def test_shared_transition_policy_rejects_malformed_explicit_events(span):
    table = [{'id': i, 't': i*.1} for i in range(4)]
    report = {'frames': [{'id': i, 'identity_status': 'tracking'} for i in range(4)]}
    with pytest.raises(ValueError, match='frame_range'):
        transitions.unverified_backend_events(table, report, [{'type': 'regrip', 'frame_range': span}])


def test_shared_transition_merge_keeps_explicit_interval_excluded():
    table = [{'id': i, 't': i*.1} for i in range(4)]
    report = {'frames': [{'id': i, 'identity_status': 'tracking', 'occluder_fraction': .1 if i == 0 else .5} for i in range(4)]}
    decisions = transitions.unverified_backend_events(table, report, [{'type': 'regrip', 'frame_range': [1, 1]}])
    assert any(e['exclude_range'] and e['exclude_range'][0] <= 1 <= e['exclude_range'][1] for e in decisions)


def feature_db(path, keypoints):
    with sqlite3.connect(path) as db:
        db.executescript('''CREATE TABLE images(image_id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
        CREATE TABLE descriptors(image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
        CREATE TABLE matches(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
        CREATE TABLE two_view_geometries(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER);''')
        db.execute('INSERT INTO images VALUES(1, ?)', ('f_000000.jpg',))
        k = np.asarray(keypoints, np.float32)
        db.execute('INSERT INTO keypoints VALUES(1, ?, ?, ?)', (*k.shape, k.tobytes()))
        d = np.arange(len(k) * 128, dtype=np.uint8).reshape(-1, 128)
        db.execute('INSERT INTO descriptors VALUES(1, ?, 128, ?)', (len(d), d.tobytes()))
    return d


def test_support_filter_rewrites_descriptors_and_uses_corner_offset(tmp_path):
    path = tmp_path / 'db.db'
    original = feature_db(path, [[20.5, 20.5, 1, 0, 0, 1],
                                 [5.5, 20.5, 1, 0, 0, 1],
                                 [20.5, 20.5, 4, 0, 0, .25]])
    mask = np.ones((42, 42), np.uint8)
    mask[:, 32] = labels.BACKGROUND  # Half-pixel subtraction changes the support decision.
    stats = cm.filter_keypoint_support(path, {0: mask})
    assert stats[0] == {'before': 3, 'after': 1}
    with sqlite3.connect(path) as db:
        assert db.execute('SELECT rows FROM keypoints').fetchone()[0] == 1
        assert db.execute('SELECT data FROM descriptors').fetchone()[0] == original[:1].tobytes()


def test_support_filter_refuses_already_matched_database(tmp_path):
    path = tmp_path / 'db.db'
    feature_db(path, [[20, 20, 1, 0]])
    with sqlite3.connect(path) as db:
        db.execute('INSERT INTO matches VALUES(3, 1, 2, ?)', (b'12345678',))
    with pytest.raises(ValueError, match='before matching'):
        cm.filter_keypoint_support(path, {0: np.ones((42, 42), np.uint8)})


def test_short_recording_keeps_available_temporal_support():
    from scanforge_server.config import Settings
    from scanforge_server.handheld.adapter import select_frames
    frames = [{'id': i, 't': i / 15, 'phase': 'upright' if 45 <= i < 67 else 'scan',
               'sharpness': 1.} for i in range(225)]
    selected, budget = select_frames(frames, 22, Settings())
    assert [f['id'] for f in selected if f['use']['pose']] == list(range(225))
    assert budget['track'] == 225


def test_duplicate_views_require_direct_full_support_and_respect_groups(tmp_path):
    path = tmp_path / 'db.db'
    xy = np.column_stack([np.arange(40) + 20.5, np.full(40, 20.5)])
    feature_db(path, np.column_stack([xy, np.ones(40), np.zeros(40)]))
    with sqlite3.connect(path) as db:
        for iid, offset in [(2, .2), (3, .4), (4, 8.), (5, .1)]:
            k = np.column_stack([xy + [offset, 0], np.ones(40), np.zeros(40)]).astype(np.float32)
            db.execute('INSERT INTO images VALUES(?, ?)', (iid, contract.frame_name(iid-1)))
            db.execute('INSERT INTO keypoints VALUES(?,40,4,?)', (iid, k.tobytes()))
        # A-B and B-C are duplicate views. A-C has no observed connection:
        # suppressing B must not suppress C by a transitive chain.
        for i, j in [(1, 2), (2, 3), (1, 4), (1, 5)]:
            matches = np.column_stack([np.arange(40), np.arange(40)]).astype(np.uint32)
            db.execute('INSERT INTO two_view_geometries VALUES(?,40,2,?,6)',
                       (i*2147483647+j, matches.tobytes()))
    groups, duplicate_of = cm.mapping_frames(path, [[0, 1, 2, 3], [4]])
    assert groups == [[0, 2, 3], [4]]
    assert duplicate_of == {1: 0}


def test_selection_prefers_triangulated_support_to_duplicate_frame_count(tmp_path):
    intr = dict(width=64, height=48, K=[50., 0., 31.5, 0., 50., 23.5, 0., 0., 1.], model='PINHOLE')
    result = contract.PoseResult(contract.backend_block('colmap_masked', 'test', {}), 'model',
                                 'similarity', intr, [contract.Component(0, 15, 40), contract.Component(1, 7, 571)],
                                 [contract.FramePose(i, 0 if i < 15 else 1, True, np.eye(4)) for i in range(22)])
    contract.write_revision(result, tmp_path / 'poses', input_fingerprint={}, model_revisions={}, code_version='test')
    runner._select(tmp_path, result, 1)
    assert contract.read_selected(tmp_path / 'poses')['component'] == 1


def test_deferred_duplicates_use_independent_registration_inside_their_component(tmp_path):
    import shutil
    intr = dict(width=64, height=48, K=[50., 0., 31.5, 0., 50., 23.5, 0., 0., 1.], model='PINHOLE')
    def fixture(ids, folder):
        frames = []
        for i in ids:
            T = np.eye(4)
            T[0, 3] = .02 * i
            frames.append(contract.FramePose(i, 0, True, T))
        result = contract.PoseResult(contract.backend_block('colmap_masked', 'test', {}), 'model',
                                     'similarity', intr, [contract.Component(0, len(ids), 40)], frames)
        xyz = np.column_stack([np.linspace(-.1, .1, 40), np.linspace(-.05, .05, 40), np.ones(40)])
        points = contract.Points(xyz, [[(i, 50*(x+.02*i)+31.5, 50*y+23.5) for i in ids] for x, y, z in xyz])
        return contract.to_colmap(result, 0, folder, points)
    initial = fixture([0, 2], tmp_path / 'initial')
    registered = fixture([0, 1, 2], tmp_path / 'registered_fixture')
    def command(op, *args):
        opts = dict(zip(args[::2], args[1::2]))
        if op == 'image_registrator':
            assert Path(opts['--Mapper.image_list_path']).read_text().splitlines() == [contract.frame_name(i) for i in [0, 1, 2]]
            assert opts['--Mapper.structure_less_registration_fallback'] == 0
            for name in ('focal_length', 'principal_point', 'extra_params', 'sensor_from_rig'):
                assert opts['--Mapper.ba_refine_' + name] == 0
        elif op == 'model_converter':
            shutil.copytree(registered, opts['--output_path'], dirs_exist_ok=True)
        else:
            pytest.fail(f'Unexpected recovery operation: {op}')
    output = cm.register_duplicates(command, tmp_path / 'database.db', initial, initial,
                                    [0, 1, 2, 4], {1: 0, 3: 0, 4: 99}, cm.configuration())
    result = contract.from_colmap([output], None, contract.backend_block('colmap_masked', 'test', {}),
                                  frame_ids=list(range(5)), intrinsics=intr)
    assert result.frame(1).valid and result.frame(1).T_CO[0, 3] == pytest.approx(.02)
    assert not result.frame(3).valid and not result.frame(4).valid


def test_detect_identity_gap_hand_and_support_changes():
    frames = [{'id': i, 't': i * .5} for i in range(8)]
    rows = [{'id': i, 'identity_status': 'tracking', 'tracklet_id': 0,
             'hand_track_id': 0, 'support_contact': False} for i in range(8)]
    rows[2]['identity_status'] = rows[3]['identity_status'] = 'lost'
    for row in rows[4:]:
        row.update(tracklet_id=1, hand_track_id=1, support_contact=True)
    events = transitions.detect_events(frames, {'frames': rows})
    assert {'exit', 'regrip', 'setdown'} <= {e['type'] for e in events}


def test_brief_identity_loss_is_still_an_exit_event():
    frames = [{'id': i, 't': i * .1} for i in range(3)]
    rows = [{'id': i, 'identity_status': 'lost' if i == 1 else 'tracking', 'tracklet_id': 0}
            for i in range(3)]
    events = transitions.detect_events(frames, {'frames': rows})
    assert any(e['type'] == 'exit' and e['frame_range'] == [1, 1] for e in events)


def test_occluder_changes_use_published_label_counts():
    frames = [{'id': i, 't': i * .1} for i in range(2)]
    rows = [{'id': 0, 'identity_status': 'tracking',
             'label_counts': {'object': 80, 'occluder': 20, 'background': 900}},
            {'id': 1, 'identity_status': 'tracking',
             'label_counts': {'object': 40, 'occluder': 60, 'background': 900}}]
    assert any(e['type'] == 'regrip' for e in transitions.detect_events(frames, {'frames': rows}))


def test_rejected_transition_partitions_without_bypass():
    frames = [{'id': i, 't': float(i)} for i in range(10)]
    events = [{'type': 'regrip', 'frame_range': [4, 5]}]
    # A remote edge must not rescue missing local observable overlap.
    links = [{'frames': [0, 9], 'inliers': 100}, {'frames': [3, 6], 'inliers': 4}]
    decision = transitions.verify_events(events, frames, links,
                                          config={'window_s': 2., 'min_inliers': 20})
    groups = transitions.partition_frames(list(range(10)), decision)
    assert len(groups) == 2
    assert all(not (0 in g and 9 in g) for g in groups)
    assert decision[0]['accepted'] is False


def test_verified_transition_stays_connected():
    frames = [{'id': i, 't': float(i)} for i in range(8)]
    events = [{'type': 'regrip', 'frame_range': [3, 4]}]
    links = [{'frames': [2, 5], 'inliers': 40}, {'frames': [1, 6], 'inliers': 40}]
    decision = transitions.verify_events(events, frames, links)
    assert decision[0]['accepted'] is True
    assert transitions.partition_frames(list(range(8)), decision) == [list(range(8))]


def test_two_view_data_uses_inlier_blob_not_raw_match_count(tmp_path):
    path = tmp_path / 'db.db'
    feature_db(path, [[20, 20, 1, 0]])
    with sqlite3.connect(path) as db:
        db.execute('INSERT INTO images VALUES(8, ?)', ('f_000007.jpg',))
        db.execute('INSERT INTO two_view_geometries VALUES(?, 2, 2, ?, 2)',
                   (2147483647 + 8, np.array([[0, 0], [1, 1]], np.uint32).tobytes()))
    assert transitions.read_connections(path) == [{'frames': [0, 7], 'inliers': 2}]


@pytest.mark.parametrize('backend', ['colmap_masked', 'both', 'bundlesdf'])
def test_runner_backend_selection(monkeypatch, tmp_path, backend):
    calls = []
    monkeypatch.setattr(runner, '_run_colmap', lambda *a, **k: calls.append('colmap_masked') or 'colmap')
    monkeypatch.setattr(runner, '_run_bundlesdf', lambda *a, **k: calls.append('bundlesdf') or 'bundle')
    monkeypatch.setattr(runner, '_select', lambda *a, **k: None)
    result = runner.run_poses(tmp_path, tmp_path / 'labels', backend=backend)
    assert calls == (['colmap_masked', 'bundlesdf'] if backend == 'both' else [backend])
    assert result == ('bundle' if backend == 'bundlesdf' else 'colmap')


def test_runner_rejects_unknown_backend(tmp_path):
    with pytest.raises(ValueError, match='pose backend'):
        runner.run_poses(tmp_path, tmp_path, backend='invented')


def test_publication_preserves_manual_selection_and_pass2(tmp_path):
    intr = dict(width=64, height=48, K=[50., 0., 31.5, 0., 50., 23.5, 0., 0., 1.], model='PINHOLE')
    result = contract.PoseResult(contract.backend_block('colmap_masked', 'test', {}), 'model',
                                 'similarity', intr, [contract.Component(0, 2)],
                                 [contract.FramePose(i, 0, True, np.eye(4)) for i in range(2)])
    contract.write_revision(result, tmp_path / 'poses', input_fingerprint={},
                            model_revisions={}, code_version='test')
    runner._select(tmp_path, result, 1)
    assert contract.read_selected(tmp_path / 'poses')['revision'] == result.revision
    contract.write_selected(tmp_path / 'poses', 'colmap_masked', result.revision, 0, manual=True)
    runner._select(tmp_path, result, 2)
    assert contract.read_selected(tmp_path / 'poses')['manual'] is True


def test_both_reports_unavailable_contender(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, '_run_colmap', lambda *a, **k: 'result')
    monkeypatch.setattr(runner, '_select', lambda *a, **k: None)
    def unavailable(*args, **kwargs):
        raise runner.BackendUnavailable('environment blocked')
    monkeypatch.setattr(runner, '_run_bundlesdf', unavailable)
    warnings = []
    assert runner.run_poses(tmp_path, tmp_path, backend='both', warnings=warnings) == 'result'
    assert warnings == ['environment blocked']
    with pytest.raises(runner.BackendUnavailable):
        runner.run_poses(tmp_path, tmp_path, backend='bundlesdf')


def test_both_still_attempts_contender_after_colmap_abstains(monkeypatch, tmp_path):
    def no_geometry(*args, **kwargs):
        raise runner.ToolError('no object geometry')
    monkeypatch.setattr(runner, '_run_colmap', no_geometry)
    calls = []
    monkeypatch.setattr(runner, '_run_bundlesdf', lambda *a, **k: calls.append('bundle'))
    with pytest.raises(runner.ToolError, match='no object geometry'):
        runner.run_poses(tmp_path, tmp_path, backend='both')
    assert calls == ['bundle']


def test_pass2_does_not_select_by_default(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, '_run_colmap', lambda *a, **k: 'result')
    calls = []
    monkeypatch.setattr(runner, '_select', lambda *a, **k: calls.append(a))
    runner.run_poses(tmp_path, tmp_path, pass_number=2)
    assert not calls


def test_pass1_backend_config_can_be_replayed_for_geomcheck():
    cfg = {**cm.configuration(), 'pass_number': 1}
    assert cm.configuration(cfg) == cm.configuration()


def test_split_diagnostics_valid_endpoints():
    intr = dict(width=64, height=48, K=[50., 0., 31.5, 0., 50., 23.5, 0., 0., 1.], model='PINHOLE')
    result = contract.PoseResult(contract.backend_block('colmap_masked', 'test', {}), 'model',
                                 'similarity', intr, [contract.Component(0, 2), contract.Component(1, 2)],
                                 [contract.FramePose(i, i // 2, True, np.eye(4)) for i in range(4)])
    decisions = transitions.verify_events([{'type': 'regrip', 'frame_range': [1, 1]}],
                                           [{'id': i, 't': float(i)} for i in range(4)], [])
    transitions.attach_diagnostics(result, decisions)
    result.validate()
    assert result.components[0].diagnostics['transitions']['splits'][0]['frames'] == [1, 2]


def test_structureless_registration_is_not_valid_geometry():
    intr = dict(width=64, height=48, K=[50., 0., 31.5, 0., 50., 23.5, 0., 0., 1.], model='PINHOLE')
    result = contract.PoseResult(contract.backend_block('colmap_masked', 'test', {}), 'model',
                                 'similarity', intr, [contract.Component(0, 2, 0)],
                                 [contract.FramePose(i, 0, True, np.eye(4), {'inliers': 0}) for i in range(2)])
    cm.reject_unsupported_poses(result)
    assert all(not f.valid for f in result.frames)
    assert result.components[0].frames == 0
    result.validate()


def test_colmap_pipeline_fixed_camera_identity_gate_and_publication(tmp_path, monkeypatch):
    from scanforge_server.handheld.provenance import atomic_json
    from scanforge_server.pipeline.colmap_model import read_model
    import shutil
    from contextlib import closing
    intr = dict(width=64, height=48, K=[50., 0., 31.5, 0., 50., 23.5, 0., 0., 1.], model='PINHOLE')
    atomic_json(tmp_path / 'hh/camera.json', intr)
    atomic_json(tmp_path / 'hh/frames.json', {'frames': [{'id': i, 't': i * .1, 'use': {'pose': True}}
                                                      for i in range(4)]})
    masks = tmp_path / 'hh/masks/test'
    atomic_json(masks / 'report.json', {'frames': [{'id': i, 'identity_status': 'uncertain' if i == 1 else 'tracking'}
                                                  for i in range(4)]})
    (masks / 'labels').mkdir()
    (tmp_path / 'images').mkdir()
    for i in range(4):
        labels.save(masks / 'labels' / f'f_{i:06d}.png', np.ones((48, 64), np.uint8))
        (tmp_path / 'images' / contract.frame_name(i)).write_bytes(b'fake image read by fake tool')
    ids = [0, 2, 3]
    source = contract.PoseResult(contract.backend_block('colmap_masked', 'test', {}), 'model', 'similarity', intr,
                                 [contract.Component(0, 3, 20)], [contract.FramePose(i, 0, True, np.eye(4)) for i in ids])
    xyz = np.column_stack([np.linspace(-.1, .1, 20), np.linspace(-.05, .05, 20), np.ones(20)])
    points = contract.Points(xyz, [[(i, 50*x+31.5, 50*y+23.5) for i in ids] for x, y, z in xyz])
    fixture = contract.to_colmap(source, 0, tmp_path / 'fixture', points)
    calls = []
    monkeypatch.setattr(cm, 'colmap_version', lambda: 'COLMAP 4.2.1 test')
    def fake_run(command, *args, **kwargs):
        op = command[1]
        opts = dict(zip(command[2::2], command[3::2]))
        calls.append((op, opts))
        db_path = opts.get('--database_path')
        if op == 'database_creator':
            with closing(sqlite3.connect(db_path)) as db, db:
                db.executescript('''CREATE TABLE cameras(camera_id,model,width,height,params,prior_focal_length);
                    CREATE TABLE rigs(rig_id,ref_sensor_id,ref_sensor_type); CREATE TABLE frames(frame_id,rig_id);
                    CREATE TABLE frame_data(frame_id,data_id,sensor_id,sensor_type);
                    CREATE TABLE images(image_id INTEGER PRIMARY KEY,name,camera_id);
                    CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY,rows,cols,data);
                    CREATE TABLE descriptors(image_id INTEGER PRIMARY KEY,rows,cols,data);
                    CREATE TABLE matches(pair_id,rows,cols,data);
                    CREATE TABLE two_view_geometries(pair_id,rows,cols,data,config);''')
        elif op == 'feature_extractor':
            assert Path(opts['--image_list_path']).read_text().splitlines() == [contract.frame_name(i) for i in ids]
            with closing(sqlite3.connect(db_path)) as db, db:
                assert db.execute('SELECT image_id FROM images ORDER BY image_id').fetchall() == [(1,), (3,), (4,)]
                params = db.execute('SELECT params FROM cameras').fetchone()[0]
                np.testing.assert_array_equal(np.frombuffer(params, np.float64), [50, 50, 32, 24])
                for i in ids:
                    k = np.array([[20.5, 20.5, 1, 0, 0, 1], [2, 2, 1, 0, 0, 1]], np.float32)
                    db.execute('INSERT INTO keypoints VALUES(?,2,6,?)', (i+1, k.tobytes()))
                    db.execute('INSERT INTO descriptors VALUES(?,2,128,?)', (i+1, bytes(256)))
        elif op == 'exhaustive_matcher':
            with closing(sqlite3.connect(db_path)) as db:
                assert db.execute('SELECT rows FROM keypoints').fetchall() == [(1,), (1,), (1,)]
        elif op == 'mapper':
            for name in ('focal_length', 'principal_point', 'extra_params'):
                assert opts['--Mapper.ba_refine_' + name] == '0'
            assert opts['--Mapper.structure_less_registration_fallback'] == '0'
            output = Path(opts['--output_path']) / '0'
            output.mkdir()
            (output / 'images.bin').write_bytes(b'converted by fake tool')
        elif op == 'model_converter':
            shutil.copytree(fixture, opts['--output_path'], dirs_exist_ok=True)
    monkeypatch.setattr(cm, 'run', fake_run)
    result = runner.run_poses(tmp_path, masks / 'labels')
    assert result.frame(1).valid is False
    assert result.frame(1).diagnostics['excluded'] == 'identity_not_usable'
    selected = contract.read_selected(tmp_path / 'poses')
    assert selected['revision'] == result.revision
    published = contract.revision_path(tmp_path / 'poses', 'colmap_masked', result.revision).parent
    assert (published / 'points/0.ply').exists()
    assert (published / 'database.db').exists()
    assert (published / 'database_stats.json').exists()
    assert set(read_model(published / 'colmap/0').images) == {1, 3, 4}
    assert [name for name, opts in calls] == ['database_creator', 'feature_extractor', 'exhaustive_matcher', 'mapper', 'model_converter']


slow = pytest.mark.skipif(os.environ.get('SCANFORGE_SLOW') != '1', reason='slow')


@slow
@pytest.mark.parametrize('scenario', ['turntable_hand', 'both', 'regrip', 'setdown', 'co_motion'])
def test_real_colmap_synthetic(tmp_path, scenario):
    """Development measurements, not claims that the frozen E1 accuracy gates pass.

    Every report includes failures/abstentions; no tuning from evaluation scenes.
    SCANFORGE_COLMAP_RESULTS optionally preserves all experiment artifacts.
    """
    import shutil
    import threading
    import time
    from scanforge_server.handheld.synthetic import make_scene, SceneSpec
    from scanforge_server.handheld.ingest import st_ingest
    from scanforge_server.handheld.provenance import publish_masks, atomic_json
    from scanforge_server.handheld.poses import metrics
    from scanforge_server.pipeline.stages import Context
    from scanforge_server.pipeline.tools import ToolError

    root = Path(os.environ.get('SCANFORGE_COLMAP_RESULTS', tmp_path)) / scenario
    root.mkdir(parents=True, exist_ok=True)
    job = root / 'job'
    started = time.monotonic()
    if not (root / 'scene/gt/meta.json').exists():
        make_scene(root / 'scene', SceneSpec(scenario=scenario, rgb_size=(1280, 960),
                   depth_size=(80, 60), fps=10., settle_s=.3, upright_s=.3,
                   scan_s=float(os.environ.get('SCANFORGE_COLMAP_SCAN_SECONDS', '4'))))
    job.mkdir(exist_ok=True)
    if not (job / 'bundle').exists():
        shutil.copytree(root / 'scene/recording', job / 'bundle')
    ctx = Context(job, {'input_type': 'handheld'}, threading.Event(), lambda *a: None, lambda *a: None)
    st_ingest(ctx)
    table = json.loads((job / 'hh/frames.json').read_text())
    camera = json.loads((job / 'hh/camera.json').read_text())
    assert (camera['width'], camera['height']) == (1280, 960)
    gt_meta = json.loads((root / 'scene/gt/meta.json').read_text())
    oracle = job / 'hh/oracle'
    (oracle / 'labels').mkdir(parents=True, exist_ok=True)
    for frame in table['frames']:
        truth = labels.load_instances(root / 'scene/gt/labels' / f'f_{frame["id"]:06d}.png')
        mask = np.where(truth == 1, labels.OBJECT,
                        np.where(np.isin(truth, [2, 4]), labels.OCCLUDER, labels.BACKGROUND)).astype(np.uint8)
        labels.save(oracle / 'labels' / f'f_{frame["id"]:06d}.png', mask)
    atomic_json(oracle / 'report.json', {'frames': [{'id': f['id'], 'identity_status': 'tracking',
                                                  'tracklet_id': 0} for f in table['frames']]})
    aliases = {'regrip': 'regrip', 'setdown': 'setdown', 'set_down': 'setdown',
               'pick_up': 'setdown', 'release': 'regrip', 'recontact': 'regrip'}
    events = [{'type': aliases[e['name']], 'frame_range': e['frames']} for e in gt_meta.get('events', [])
              if e['name'] in aliases]
    (oracle / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events), encoding='utf-8')
    publish_masks(job, oracle, {'inputs': {}, 'config': {'oracle': True}, 'model_revisions': {}, 'code_version': 'test'})
    pose_start = time.monotonic()
    failure = None
    try:
        result = runner.st_poses(ctx)
    except ToolError as exc:
        failure = str(exc)
        result = contract.read_revision(job / 'poses', 'colmap_masked')
    runtime = time.monotonic() - pose_start
    result.validate()
    gt = metrics.read_gt_poses(root / 'scene/gt/poses.json')
    calibration, evaluation = gt_meta['calibration_frames'], gt_meta['eval_frames']
    report = {'scenario': scenario, 'failure': failure, 'pose_runtime_s': runtime,
              'total_runtime_s': time.monotonic() - started, 'components': len(result.components),
              'registration_share': metrics.registration_share(result, evaluation),
              'warnings': ctx.warnings, 'revision': result.revision,
              'splits': list({tuple(s['frames']): s for c in result.components
                              for s in c.diagnostics['transitions']['splits']}.values()),
              'wrong_joins': None}
    try:
        report['pose_errors'] = metrics.pose_errors(result, gt, calibration, evaluation)
    except ValueError as exc:
        report['metrics_unavailable'] = str(exc)
    if events:
        try:
            report['transitions'] = metrics.transition_metrics(result, gt, events, calibration, evaluation,
                                                               rot_threshold_deg=1., trans_threshold_mm=1.)
            if report['transitions']['summary']['evaluable_events'] == len(events):
                report['wrong_joins'] = report['transitions']['summary']['wrong_joins']
        except ValueError as exc:
            report['transition_metrics_unavailable'] = str(exc)
    atomic_json(root / 'measurement.json', report)
    print('\nCOLMAP_MEASUREMENT=' + json.dumps({k: v for k, v in report.items() if k not in ('pose_errors', 'transitions')}))
    if 'pose_errors' in report:
        print('POSE_ERRORS=' + json.dumps(report['pose_errors']['summary']))
    if 'transitions' in report:
        print('TRANSITIONS=' + json.dumps(report['transitions']['summary']))
    assert (contract.revision_path(job / 'poses', 'colmap_masked', result.revision).parent / 'database_stats.json').exists()


def test_pending_candidate_from_other_stage_inputs_is_never_reused(tmp_path, monkeypatch):
    """Worker stopped after the selection gate was written but before pose provenance
    committed; then the back-end/config changed. The stale candidate must not be certified."""
    old = selection_revision(tmp_path, 'a'*16, {0: [0, 1, 2, 3]}, version='old')
    contract.write_selected(tmp_path / 'poses', 'colmap_masked', old.revision, 0, manual=True)
    split = selection_revision(tmp_path, 'b'*16, {0: [0, 1], 1: [2, 3]}, version='new')
    with pytest.raises(runner.ToolError, match='select.*component'):
        runner._select(tmp_path, split, 1, 'key-old')
    assert contract.read_selection_required(tmp_path / 'poses')['revision'] == split.revision
    # Same inputs: the pending gate is reused without recomputation.
    monkeypatch.setattr(runner, '_run_colmap', lambda *a, **k: pytest.fail('recomputed with unchanged inputs'))
    with pytest.raises(runner.ToolError, match='select.*component'):
        runner.run_poses(tmp_path, tmp_path / 'labels', stage_key='key-old')
    # Changed inputs: restore the replaced manual choice, recompute, remap or ask again.
    recomputed = selection_revision(tmp_path, 'b'*16, {5: [0, 1, 2, 3]}, version='newer')
    calls = []
    monkeypatch.setattr(runner, '_run_colmap', lambda *a, **k: calls.append(1) or recomputed)
    runner.run_poses(tmp_path, tmp_path / 'labels', stage_key='key-new')
    assert calls == [1]
    assert contract.read_selection_required(tmp_path / 'poses') is None
    selected = contract.read_selected(tmp_path / 'poses')
    assert selected['revision'] == recomputed.revision and selected['component'] == 5 and selected['manual']


def test_pending_candidate_without_restorable_choice_asks_again(tmp_path, monkeypatch):
    split = selection_revision(tmp_path, 'b'*16, {0: [0, 1], 1: [2, 3]}, version='new')
    (tmp_path / 'poses' / 'selection_required.json').write_text(json.dumps({
        'backend': 'colmap_masked', 'revision': split.revision, 'pass': 1, 'reason': 'choose',
        'previous_selection': None, 'stage_key': 'key-old'}))
    recomputed = selection_revision(tmp_path, 'c'*16, {0: [0, 1], 1: [2, 3]}, version='newer')
    monkeypatch.setattr(runner, '_run_colmap', lambda *a, **k: recomputed)
    with pytest.raises(runner.ToolError, match='select.*component'):
        runner.run_poses(tmp_path, tmp_path / 'labels', stage_key='key-new')
    pending = contract.read_selection_required(tmp_path / 'poses')
    assert pending['revision'] == recomputed.revision          # never an automatic selection
    assert not (tmp_path / 'poses/selected.json').exists()
