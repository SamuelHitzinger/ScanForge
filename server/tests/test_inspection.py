"""Read-only pipeline inspection: coordinate correctness and API isolation."""
import importlib
import json
import sys

import numpy as np
import pytest


def test_rgbd_points_use_object_transform_and_only_valid_object_pixels():
    from scanforge_server.inspection import observation_points
    depth = dict(depth=np.array([[2., 2.], [np.nan, 2.]]), valid=np.ones((2, 2), bool), K=np.eye(3))
    label = np.array([[1, 2], [1, 3]], np.uint8)
    rgb = np.full((2, 2, 3), 123, np.uint8)
    T = np.eye(4); T[0, 3] = 3
    xyz, colours = observation_points(depth, label, rgb, T, 2., 100)
    np.testing.assert_allclose(xyz, [[-3, 0, 1]])
    np.testing.assert_equal(colours, [[123, 123, 123]])


def test_invalid_scale_cannot_mix_metres_and_model_units():
    from scanforge_server.inspection import observation_points
    depth = dict(depth=np.ones((2, 2)), valid=np.ones((2, 2), bool), K=np.eye(3))
    for scale in (None, 0, float('nan'), -1):
        with pytest.raises(ValueError):
            observation_points(depth, np.ones((2, 2), np.uint8), np.zeros((2, 2, 3)), np.eye(4), scale, 10)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv('SCANFORGE_HOME', str(tmp_path))
    for name in list(sys.modules):
        if name.startswith('scanforge_server'):
            del sys.modules[name]
    from fastapi.testclient import TestClient
    module = importlib.import_module('scanforge_server.app')
    c = TestClient(module.app, base_url='https://testserver')
    c.headers['Authorization'] = 'Bearer ' + module.settings.token()
    p = tmp_path / 'data/jobs/example'
    (p / 'hh').mkdir(parents=True)
    (p / 'job.json').write_text(json.dumps(dict(id='example', name='Test', input_type='handheld', status='review')))
    (p / 'hh/frames.json').write_text(json.dumps(dict(frames=[dict(id=7, t=10., use=dict(track=True))])))
    c.job_dir = p
    return c


def test_inspector_requires_pairing_and_does_not_expose_arbitrary_paths(client):
    assert client.get('/api/inspect/runs', headers={'Authorization': ''}).status_code == 401
    runs = client.get('/api/inspect/runs').json()
    assert len(runs) == 1
    assert 'path' not in runs[0]
    assert client.get('/api/inspect/runs/not-a-run').status_code == 404
    assert client.get('/api/inspect/runs/' + runs[0]['id'] + '/artifact?name=../token.txt').status_code == 404


def test_partial_pipeline_has_explicit_missing_outputs_and_stale_view_is_rejected(client):
    run = client.get('/api/inspect/runs').json()[0]['id']
    base = '/api/inspect/runs/' + run
    r = client.get(base)
    assert r.status_code == 200
    data = r.json()
    assert data['frames'][0]['id'] == 7
    assert data['frames'][0]['pose_valid'] is False
    geometry = client.get(base + '/geometry', params={'view': data['view']}).json()
    assert geometry['points'] == [] and geometry['reason']
    (client.job_dir / 'hh/frames.json').write_text(json.dumps(dict(frames=[dict(id=8, t=11.)])))
    assert client.get(base + '/geometry', params={'view': data['view']}).status_code == 409


def test_catalog_includes_only_declared_dev_runs(client):
    data = client.job_dir.parents[1]
    for group in ('v4-dev-candidate-0', 'heldout-do-not-open'):
        p = data / 'experiments/final-gates-20261029' / group / 'jobs/fixture'
        (p / 'hh').mkdir(parents=True)
        (p / 'hh/frames.json').write_text('{"frames": []}')
        (p / 'job.json').write_text(json.dumps(dict(name=group)))
    runs = client.get('/api/inspect/runs').json()
    assert {r['name'] for r in runs} == {'Test', 'v4-dev-candidate-0'}


def test_job_progress_does_not_invalidate_pinned_observations(client):
    run = client.get('/api/inspect/runs').json()[0]['id']
    base = '/api/inspect/runs/' + run
    before = client.get(base).json()['view']
    (client.job_dir / 'job.json').write_text(json.dumps(dict(name='Test', status='running', progress=.5)))
    assert client.get(base).json()['view'] == before


def test_accumulation_keeps_components_separate_and_abstains_on_lost_identity(tmp_path, monkeypatch):
    from PIL import Image
    from scanforge_server import inspection as module
    from scanforge_server.handheld.poses.contract import PoseResult, Component, FramePose, backend_block
    root = tmp_path
    for folder in ('hh/depth', 'hh/labels', 'images'):
        (root / folder).mkdir(parents=True)
    poses = []
    for fid in range(3):
        name = f'f_{fid:06d}'
        np.savez(root / 'hh/depth' / (name+'.npz'), depth=np.ones((2, 2)), valid=np.ones((2, 2), bool), K=np.eye(3))
        Image.fromarray(np.ones((2, 2), np.uint8)).save(root / 'hh/labels' / (name+'.png'))
        Image.fromarray(np.ones((2, 2, 3), np.uint8)*150).save(root / 'images' / (name+'.jpg'))
        poses.append(FramePose(fid, 1 if fid == 2 else 0, True, np.eye(4)))
    result = PoseResult(backend_block('test', '1', {}), 'm', 'metric', {},
                        components=[Component(0), Component(1)], frames=poses)
    ctx = dict(root=root, frames=[dict(id=i) for i in range(3)], mask=root/'hh', poses=result,
               selection=dict(component=0), pose_error=None,
               rows={i:dict(identity_status='lost' if i == 1 else 'tracking') for i in range(3)})
    monkeypatch.setattr(module, 'context', lambda *_: ctx)
    module.geometry_data.cache_clear()
    a = module.geometry_data(str(root), 'test', 0)
    b = module.geometry_data(str(root), 'test', 1)
    assert [f['end'] for f in a['frames']] == [4, 4, 4]
    assert [f['end'] for f in b['frames']] == [0, 0, 4]
    assert a['frames'][2]['camera'] is None
    assert b['frames'][0]['camera'] is None
    module.geometry_data.cache_clear()


def test_uningested_normal_handheld_job_is_not_replaced_by_a_dev_run(client):
    (client.job_dir / 'hh/frames.json').unlink()
    runs = client.get('/api/inspect/runs').json()
    assert len(runs) == 1 and runs[0]['job_id'] == 'example'
    data = client.get('/api/inspect/runs/' + runs[0]['id']).json()
    assert data['frames'] == []
    assert 'ingest' in data['note'].lower()


def test_real_scan_named_oracle_is_not_a_reference_control(client):
    (client.job_dir / 'job.json').write_text(json.dumps(dict(id='example', name='Oracle mug', input_type='handheld')))
    assert client.get('/api/inspect/runs').json()[0]['reference'] is False


def test_review_gate_is_labelled_as_needing_review(client):
    (client.job_dir / 'job.json').write_text(json.dumps(dict(id='example', name='Test', input_type='handheld', status='review', stage='review')))
    run = client.get('/api/inspect/runs').json()[0]['id']
    data = client.get('/api/inspect/runs/' + run).json()
    assert next(s for s in data['stages'] if s['name'] == 'review')['state'] == 'needs review'


def test_saved_development_running_state_is_not_reported_as_active(client):
    p = client.job_dir.parents[1] / 'experiments/final-gates-20261029/v4-dev-candidate-1/jobs/saved'
    (p / 'hh').mkdir(parents=True)
    (p / 'hh/frames.json').write_text('{"frames": []}')
    (p / 'job.json').write_text(json.dumps(dict(name='saved', status='running', stage='masks')))
    run = next(r for r in client.get('/api/inspect/runs').json() if r['name'] == 'saved')
    assert run['status'] == 'stopped (saved)'
    data = client.get('/api/inspect/runs/' + run['id']).json()
    assert next(s for s in data['stages'] if s['name'] == 'masks')['state'] == 'stopped (saved)'


def test_one_unsafe_catalog_entry_does_not_hide_good_scans(client, monkeypatch):
    from fastapi import HTTPException
    from scanforge_server import inspection
    p = client.job_dir.parent / 'unsafe'
    p.mkdir(); (p / 'job.json').write_text('{}')
    original = inspection.inside
    def guarded(root, path):
        if 'unsafe' in path.parts:
            raise HTTPException(404, 'outside')
        return original(root, path)
    monkeypatch.setattr(inspection, 'inside', guarded)
    response = client.get('/api/inspect/runs')
    assert response.status_code == 200 and len(response.json()) == 1


def test_inspector_only_process_never_constructs_or_resumes_a_worker(client, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv('SCANFORGE_INSPECTOR_ONLY', '1')
    module = importlib.reload(client.app_mod if hasattr(client, 'app_mod') else sys.modules['scanforge_server.app'])
    assert module.worker is None
    with TestClient(module.app, base_url='https://testserver') as viewer:
        viewer.headers['Authorization'] = 'Bearer ' + module.settings.token()
        assert viewer.get('/api/health').json()['mode'] == 'inspection'
        assert viewer.get('/api/inspect/runs').status_code == 200
        assert viewer.post('/api/jobs', json=dict(name='must not create')).status_code == 409


def test_inspector_scale_fit_uses_visible_front_surface_not_occluded_back_points(tmp_path, monkeypatch):
    from PIL import Image
    from scanforge_server import inspection
    from scanforge_server.handheld import scale
    from scanforge_server.handheld.poses.contract import PoseResult, Component, FramePose, backend_block
    root = tmp_path
    for folder in ('hh/labels', 'hh/seg', 'hh/depth'):
        (root / folder).mkdir(parents=True)
    K = np.array([[10., 0, 10], [0, 10., 10], [0, 0, 1.]])
    (root / 'hh/camera.json').write_text(json.dumps(dict(width=20, height=20, K=K.ravel().tolist())))
    (root / 'hh/seg/report.json').write_text(json.dumps(dict(frames=[dict(id=0, identity_status='tracking')])))
    Image.fromarray(np.ones((20, 20), np.uint8)).save(root / 'hh/labels/f_000000.png')
    np.savez(root / 'hh/depth/f_000000.npz', depth=np.full((20,20), 2.), valid=np.ones((20,20), bool), K=K)
    xy = np.array([(x, y) for x in range(5,11) for y in range(5,11)])
    front = np.column_stack([(xy - 10) / 10, np.ones(len(xy))])
    points = np.concatenate([front, front * 3])
    monkeypatch.setattr(scale, '_points', lambda *_: (points, None))
    result = PoseResult(backend_block('test', '1', {}), 'model', 'similarity', {},
                        components=[Component(0)], frames=[FramePose(0, 0, True, np.eye(4))], revision='a'*16)
    ctx = dict(root=root, poses=result, selection=dict(backend='test', revision='a'*16),
               rows={0:dict(identity_status='tracking')}, mask=root/'hh')
    factor, _ = inspection.diagnostic_scale(ctx, 0)
    assert factor == pytest.approx(2.)
