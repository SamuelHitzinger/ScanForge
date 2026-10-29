"""Worker integration. Fast runs use explicit oracle GPU/tool boundary fixtures.

Real-model runs: SCANFORGE_SLOW=1 pytest -q tests/test_hh_e2e.py -k blender.
SCANFORGE_HH_SCENE can reuse a packed Blender scene; otherwise render one in pytest's
temporary directory. No thresholds or review gates are bypassed.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time
import zipfile

import numpy as np
import pytest
from PIL import Image


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def archive(recording):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_STORED) as z:
        for p in sorted(recording.rglob('*')):
            if p.is_file():
                z.write(p, 'recording/' + p.relative_to(recording).as_posix())
    return stream.getvalue()


def upload(client, recording, *, interrupted=False):
    response = client.post('/api/jobs', json={'name': 'Handheld integration', 'input_type': 'handheld',
                                             'auto_confirm': True})
    assert response.status_code == 200, response.text
    jid = response.json()['id']
    data = archive(recording)
    body = {'name': 'recording.zip', 'size': len(data), 'fingerprint': hashlib.sha256(data).hexdigest()}
    url = f'/api/jobs/{jid}/files'
    fid = client.post(url, json=body).json()['file_id']
    chunk = max(1, min(len(data) // 2, 4 * 1024**2))
    for offset in range(0, len(data), chunk):
        part = data[offset:offset + chunk]
        response = client.put(f'{url}/{fid}?offset={offset}', content=part,
                              headers={'x-chunk-sha256': hashlib.sha256(part).hexdigest()})
        assert response.status_code == 200, response.text
        if interrupted and offset == 0:
            resumed = client.post(url, json=body).json()
            assert resumed['file_id'] == fid and resumed['received'] == len(part)
            duplicate = client.put(f'{url}/{fid}?offset=0', content=part,
                                  headers={'x-chunk-sha256': hashlib.sha256(part).hexdigest()})
            assert duplicate.json()['received'] == len(part)
            assert client.post(f'/api/jobs/{jid}/start').status_code == 409
    assert client.post(f'{url}/{fid}/complete').status_code == 200
    assert client.post(f'{url}/{fid}/complete').status_code == 200
    return jid


def wait(app, jid, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = app.store.get(jid)
        if job['status'] in ('done', 'failed', 'review', 'cancelled') and app.worker.current != jid:
            return job
        threading.Event().wait(.05)
    raise AssertionError(f'Worker timeout: {app.store.get(jid)}')


@pytest.fixture
def api(tmp_path, monkeypatch):
    # Resolve all modules at fixture time: other API tests reload the package.
    import importlib
    from fastapi.testclient import TestClient
    app = importlib.import_module('scanforge_server.app')
    from scanforge_server.jobs import JobStore, Worker
    monkeypatch.setattr(app, 'store', JobStore(tmp_path / 'jobs'))
    monkeypatch.setattr(app, 'worker', Worker(app.store))
    c = TestClient(app.app, base_url='https://testserver')
    assert c.post('/api/pair', json={'token': app.settings.token()}).status_code == 200
    return c, app


@pytest.fixture
def scene(tmp_path):
    from scanforge_server.handheld.synthetic import make_scene, SceneSpec
    return make_scene(tmp_path / 'scene', SceneSpec(fps=5, settle_s=.4, upright_s=.4, scan_s=1.6,
                      rgb_size=(160, 120), depth_size=(40, 30), noise='none', segment_seconds=.8))


def oracle_boundaries(monkeypatch, scene):
    """Only expensive boundary producers replaced; all CPU consumers remain real."""
    import trimesh
    from scanforge_server.handheld import stages, labels, adapter
    from scanforge_server.handheld.provenance import tracked, atomic_json
    from scanforge_server.handheld.poses import contract as pc
    actual = stages.resolve

    @tracked(inputs=['hh/frames.json', 'hh/review_clicks.json'])
    def masks(ctx):
        root = ctx.job_dir / 'hh/oracle_masks'
        rows = []
        for f in adapter.load_frame_table(ctx.job_dir)['frames']:
            if not f['use']['track']:
                continue
            fid = f['id']
            gt = np.array(Image.open(scene / f'gt/labels/f_{fid:06d}.png'))
            lab = labels.compose(gt == 1, np.isin(gt, [2, 4]), contact_band_px=1)
            for folder in ('labels', 'labels_track'):
                (root / folder).mkdir(parents=True, exist_ok=True)
                Image.fromarray(lab).save(root / folder / f'f_{fid:06d}.png')
            rows.append({'id': fid, 'identity_status': 'tracking', 'tracklet_id': 0})
        atomic_json(root / 'report.json', {'status': 'ok', 'frames': rows, 'fixture': 'oracle'})
        (root / 'events.jsonl').write_text('', encoding='utf-8')
        ctx.provenance.publish_masks(root)

    @tracked(inputs=['hh/frames.json', 'hh/masks/current.json'])
    def poses(ctx):
        ids = {f['id'] for f in adapter.load_frame_table(ctx.job_dir)['frames'] if f['use']['pose']}
        frames = [pc.FramePose(f['id'], 0, True, np.array(f['T_CO']).reshape(4, 4))
                  for f in read(scene / 'gt/poses.json')['frames'] if f['id'] in ids]
        cam = adapter.camera(ctx.job_dir)
        result = pc.PoseResult(pc.backend_block('oracle_fixture', '1', {}), 'model', 'similarity',
                              {k: cam[k] for k in ('width', 'height', 'K', 'model')},
                              [pc.Component(0, len(frames))], frames)
        pc.write_revision(result, ctx.job_dir / 'poses', input_fingerprint={}, model_revisions={}, code_version='fixture')
        pc.write_selected(ctx.job_dir / 'poses', result.backend['name'], result.revision, 0)

    @tracked(inputs=['poses/selected.json'], outputs=['dense/fused.ply'])
    def dense(ctx):
        (ctx.job_dir / 'dense').mkdir(exist_ok=True)
        mesh = trimesh.load(scene / 'gt/object.ply', force='mesh', process=False)
        trimesh.PointCloud(mesh.triangles_center).export(ctx.job_dir / 'dense/fused.ply')

    @tracked(inputs=['dense/fused.ply'], outputs=['mesh.json', 'mvs'])
    def mesh(ctx):
        (ctx.job_dir / 'mvs').mkdir(exist_ok=True)
        obj = trimesh.load(scene / 'gt/object.ply', force='mesh', process=False)
        obj.export(ctx.job_dir / 'mvs/measured.obj')
        ctx.write_json('mesh.json', {'engine': 'oracle_fixture', 'textured': 'mvs/measured.obj'})

    replacements = dict(masks=masks, poses=poses, dense=dense, mesh=mesh)
    monkeypatch.setattr(stages, 'resolve', lambda name: replacements.get(name) or actual(name))


def test_cpu_worker_route_upload_resume_exports_and_edits(api, scene, monkeypatch):
    client, app = api
    oracle_boundaries(monkeypatch, scene)
    jid = upload(client, scene / 'recording', interrupted=True)
    assert client.post(f'/api/jobs/{jid}/start').status_code == 200
    job = wait(app, jid)
    assert job['status'] == 'done', job
    root = app.store.dir(jid)
    report = read(root / 'output/report.json')
    assert client.get(f'/api/jobs/{jid}/output/report.json').json() == report
    glb = client.get(f'/api/jobs/{jid}/output/model_web.glb')
    assert glb.status_code == 200 and glb.content[:4] == b'glTF'
    assert report['capture_mode'] == 'handheld'
    assert report['scale']['scale_status'] == 'unscaled'
    assert report.get('dimensions') is None
    assert report['evidence']['counts'] and report['components']
    for name, _, _ in app.hh_stages.HANDHELD_STAGES:
        assert (root / f'stages/{name}.done').exists(), name
    # No inputs were changed: retrying the Worker must not recompute anything.
    stamps = {p.name: p.stat().st_mtime_ns for p in (root / 'stages').glob('*.done')}
    app.worker.enqueue(jid)
    assert wait(app, jid)['status'] == 'done'
    assert stamps == {p.name: p.stat().st_mtime_ns for p in (root / 'stages').glob('*.done')}
    h = client.get(f'/api/jobs/{jid}').json()['handheld']
    response = client.post(f'/api/jobs/{jid}/scale', json={'expected_revision': h['result_revision'],
                           'model_distance': 1, 'real_mm': 100})
    assert response.status_code == 200, response.text
    assert wait(app, jid)['status'] == 'done'
    scaled = read(root / 'output/report.json')
    assert scaled['scale']['scale_source'] == 'manual'
    assert scaled['scale']['validation_status'] == 'manual_single_length'
    assert scaled['dimensions'] and scaled['evidence']['counts'] == report['evidence']['counts']
    import trimesh
    exported = trimesh.load(root / 'output/model.ply', force='mesh', process=False)
    assert exported.extents.max() == pytest.approx(.1)
    assert (root / 'stages/poses.done').stat().st_mtime_ns == stamps['poses.done']
    # Inspect invalidation synchronously before another worker consumes the edits.
    monkeypatch.setattr(app.worker, 'enqueue', lambda *_: None)
    response = client.post(f'/api/jobs/{jid}/review', json={'action': 'points',
             'expected_revision': h['mask_revision'], 'points': {'0': [[.5, .5, 'object']]}})
    assert response.status_code == 200, response.text
    assert (root / 'stages/ingest.done').exists()
    assert not any((root / f'stages/{n}.done').exists() for n in ('masks', 'poses', 'identity', 'dense', 'export'))


@pytest.mark.parametrize('damage', ['missing', 'corrupt'])
def test_bad_bundle_rejected_before_worker(api, scene, damage):
    client, app = api
    payload = next((scene / 'recording').rglob('*.hevc'), None)
    if payload is None:
        payload = next((scene / 'recording').rglob('*.mov'))
    if damage == 'missing':
        payload.unlink()
    else:
        payload.write_bytes(b'not the committed video')
    jid = upload(client, scene / 'recording')
    assert client.post(f'/api/jobs/{jid}/start').status_code == 200
    job = app.store.get(jid)
    assert job['status'] == 'failed' and 'recording' in job['error'].lower()
    assert not (app.store.dir(jid) / 'stages/ingest.done').exists()


def test_job_progress_survives_transient_windows_reader(tmp_path, monkeypatch):
    from scanforge_server import jobs
    store = jobs.JobStore(tmp_path / 'jobs')
    job = store.create('progress', 'handheld')
    replace = jobs.os.replace
    calls = []

    def busy_once(source, target):
        calls.append(target)
        if len(calls) == 1:
            error = PermissionError('Windows reader has job.json open')
            error.winerror = 5
            raise error
        return replace(source, target)

    monkeypatch.setattr(jobs.os, 'replace', busy_once)
    store.update(job['id'], {'progress': .5})
    assert len(calls) == 2 and store.get(job['id'])['progress'] == .5


def test_failed_stage_keeps_runtime_and_diagnostics(api, scene, monkeypatch):
    from scanforge_server.handheld import stages
    from scanforge_server.pipeline.tools import ToolError
    client, app = api
    oracle_boundaries(monkeypatch, scene)
    resolve = stages.resolve

    def fail_dense(ctx):
        ctx.warnings.append('No stereo neighbours in the selected component')
        raise ToolError('No dense surface')

    monkeypatch.setattr(stages, 'resolve', lambda name: fail_dense if name == 'dense' else resolve(name))
    jid = upload(client, scene / 'recording')
    client.post(f'/api/jobs/{jid}/start')
    job = wait(app, jid)
    assert job['status'] == 'failed' and job['stage'] == 'dense'
    assert job['timings']['dense'] >= 0
    assert 'No stereo neighbours in the selected component' in job['warnings']
    assert not (app.store.dir(jid) / 'stages/dense.done').exists()


def test_interrupted_recording_committed_prefix_runs(api, scene, monkeypatch):
    from scanforge_server.handheld.provenance import atomic_json
    from scanforge_server.handheld.synthetic import make_scene, SceneSpec
    scene = make_scene(scene.parent / 'interrupted_scene', SceneSpec(fps=10, settle_s=.2,
                       upright_s=.2, scan_s=3.2, rgb_size=(96, 72), depth_size=(24, 18),
                       noise='none', segment_seconds=3))
    client, app = api
    oracle_boundaries(monkeypatch, scene)
    rec = scene / 'recording'
    manifest = read(rec / 'manifest.json')
    manifest.update(status='interrupted', stop_reason='interrupted')
    manifest['video_segments'] = manifest['video_segments'][:1]
    manifest['depth_chunks'] = manifest['depth_chunks'][:1]
    rows = (rec / 'frames.jsonl').read_bytes().splitlines(keepends=True)
    committed = [r for r in rows if json.loads(r).get('seg') == 0]
    prefix = b''.join(committed)
    manifest['metadata']['frames.jsonl'] = {'bytes': len(prefix), 'lines': len(committed),
                                          'sha256': hashlib.sha256(prefix).hexdigest()}
    manifest['checksums']['frames.jsonl'] = manifest['metadata']['frames.jsonl']
    atomic_json(rec / 'manifest.json', manifest)
    with (rec / 'frames.jsonl').open('ab') as f:
        f.write(b'{"id":999,')  # unfinished tail must not enter the adapter
    jid = upload(client, rec)
    client.post(f'/api/jobs/{jid}/start')
    job = wait(app, jid)
    assert job['status'] == 'done', job
    table = read(app.store.dir(jid) / 'hh/frames.json')
    assert {f['id'] for f in table['frames']} == {json.loads(r)['id'] for r in committed}
    assert any('partial' in w.lower() for w in job['warnings'])


@pytest.mark.skipif(os.environ.get('SCANFORGE_SLOW') != '1', reason='real SAM/COLMAP/OpenMVS route')
def test_blender_full_worker_route(api, tmp_path):
    if os.environ.get('SCANFORGE_HH_SCENE'):
        scene = Path(os.environ['SCANFORGE_HH_SCENE'])
    else:
        import shutil
        import subprocess
        from scanforge_server.handheld.synthetic import pack
        from scanforge_server.handheld.provenance import atomic_json
        blender = os.environ.get('SCANFORGE_BLENDER') or shutil.which('blender') or (
            'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe')
        if not Path(blender).is_file():
            pytest.skip('Blender required; set SCANFORGE_BLENDER or SCANFORGE_HH_SCENE')
        raw = tmp_path / 'blender_raw'
        generator = Path(__file__).resolve().parents[1] / 'benchmarks/make_handheld_scene.py'
        with (tmp_path / 'render.log').open('w', encoding='utf-8') as log:
            subprocess.run([blender, '-b', '--python-exit-code', '1', '--python', str(generator),
                            '--', str(raw), 'turntable_hand', '--frames', '225', '--size', '1280x960'],
                           check=True, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        # The generator samples its trajectory at 30 Hz. Replay those same frames
        # at 15 Hz, changing only timing, before the packer writes video/checksums.
        meta = read(raw / 'meta.json')
        factor = meta['fps'] / 15
        meta['fps'] = 15.
        t0 = meta['frames'][0]['t']
        for f in meta['frames']:
            f['t'] = t0 + factor * (f['t'] - t0)
        for phase in meta['phases']:
            for key in ('t0', 't1'):
                phase[key] = t0 + factor * (phase[key] - t0)
        atomic_json(raw / 'meta.json', meta)
        scene = pack(raw, tmp_path / 'blender', noise='iphone_lidar')
    meta = read(scene / 'gt/meta.json')
    assert 'Blender' in meta['generator']
    client, app = api
    jid = upload(client, scene / 'recording')
    # CPU OpenMVS is an explicit hardware fallback; it changes no acceptance thresholds.
    app.store.update(jid, {'hh_dense_engine': 'openmvs', 'hh_openmvs_cuda_device': -2})
    client.post(f'/api/jobs/{jid}/start')
    job = wait(app, jid, timeout=7200)
    print('FULL_ROUTE', json.dumps(job))
    assert job['status'] == 'done', job
    assert read(app.store.dir(jid) / 'output/report.json')['capture_mode'] == 'handheld'
