"""Handheld dense/mesh contracts, plus opt-in installed-binary experiments."""
import struct
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from scanforge_server.handheld.colmap_io import read_array, write_array, read_ply, write_ply, read_vis, write_vis
from scanforge_server.handheld.dense import select_views, zero_boundary, source_support
from scanforge_server.handheld.poses.contract import PoseResult, FramePose, Component, backend_block


def poses(n=8):
    frames = []
    for i, a in enumerate(np.arange(n) * 2 * np.pi / n):
        T = np.eye(4)
        T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
        T[2, 3] = 3
        frames.append(FramePose(i, 0, True, T))
    return PoseResult(backend_block('test', '1', {}), 'm', 'metric',
                      {'width': 8, 'height': 6, 'K': [4, 0, 3, 0, 4, 2, 0, 0, 1], 'model': 'PINHOLE'},
                      [Component(0, n)], frames)


@pytest.mark.parametrize('channels', [1, 3])
def test_array_layout_roundtrip(tmp_path, channels):
    a = np.arange(4 * 5 * channels, dtype=np.float32).reshape(4, 5, channels)
    p = tmp_path / 'map.bin'
    write_array(p, a.squeeze(axis=2) if channels == 1 else a)
    header = f'5&4&{channels}&'.encode()
    # Independent plane/row/column byte oracle, not just reader == writer.
    expected = header + b''.join(struct.pack('<f', a[y, x, c])
                                 for c in range(channels) for y in range(4) for x in range(5))
    assert p.read_bytes() == expected
    assert np.array_equal(read_array(p), a.squeeze(axis=2) if channels == 1 else a)
    p.write_bytes(expected[:-1])
    with pytest.raises(ValueError):
        read_array(p)


def test_boundary_zeroing():
    labels = np.ones((9, 9), np.uint8)
    labels[4, 4] = 2
    labels[0, 0] = 3
    d, n = np.ones((9, 9), np.float32), np.ones((9, 9, 3), np.float32)
    stats = zero_boundary(d, n, labels, 1)
    assert d[4, 3] == 0 and d[3, 4] == 0 and d[0, 1] == 0
    assert d[8, 8] == 1 and n[8, 8].sum() == 3
    assert not n[d == 0].any()
    assert stats['before'] == 81 and stats['after'] == np.count_nonzero(d)


@pytest.mark.parametrize('fps', [15., 29.97])
def test_recording_encoder_rate_control_uses_nominal_fps_with_precise_pts(tmp_path, monkeypatch, fps):
    """The concat clock must not become x265's million-fps rate-control clock.

    That silently starved the dense benchmark's video of bits. Keep the precise
    input timestamps and gaps while declaring the actual encoder cadence.
    """
    import subprocess
    from scanforge_server.handheld import synthetic
    commands = []
    def capture(cmd, **kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout='', stderr='')
    monkeypatch.setattr(synthetic.subprocess, 'run', capture)
    synthetic._encode_segment([tmp_path / 'a.png', tmp_path / 'b.png'], [1000., 1000.137], fps,
                              tmp_path / 'test.mov', (1280, 960), False, 'ffmpeg', tmp_path)
    cmd = commands[0]
    params = dict(item.split('=', 1) for item in cmd[cmd.index('-x265-params') + 1].split(':'))
    assert float(params.get('fps', 'nan')) == fps
    assert cmd[cmd.index('-fps_mode') + 1] == 'passthrough'
    listing = (tmp_path / 'test.ffconcat').read_text()
    assert 'option framerate 1000000' in listing
    assert 'duration 0.137000' in listing


def test_support_all_sources_and_vis_roundtrip(tmp_path):
    result = poses(1)
    f = result.frames[0]
    mask = np.ones((6, 8), bool)
    mask[2, 3] = False
    xyz = np.array([[0, 0, 0], [1, 0, 0], [100, 0, 0], [0, 0, -4], [1, 0, 0]])
    vis = [np.array(v, np.uint32) for v in [[0], [0, 1], [0], [0], []]]
    keep = source_support(xyz, vis, [(f.T_CO, result.K, mask), (f.T_CO, result.K, np.ones_like(mask))])
    assert keep.tolist() == [False, True, False, False, False]
    cloud = np.zeros(len(xyz), dtype=[(k, '<f4') for k in ('x', 'y', 'z', 'nx', 'ny', 'nz')] +
                     [(k, 'u1') for k in ('red', 'green', 'blue')])
    for i, k in enumerate(('x', 'y', 'z')):
        cloud[k] = xyz[:, i]
    write_ply(tmp_path / 'fused.ply', cloud[keep])
    write_vis(tmp_path / 'fused.ply.vis', [v for v, k in zip(vis, keep) if k])
    assert np.array_equal(read_ply(tmp_path / 'fused.ply'), cloud[keep])
    assert [v.tolist() for v in read_vis(tmp_path / 'fused.ply.vis')] == [[0, 1]]
    with pytest.raises(ValueError, match='view'):
        source_support(xyz[:1], [np.array([99])], [(f.T_CO, result.K, mask)])


def test_view_selection_baseline_component_and_budget():
    r = poses(16)
    ids = select_views(r, 0, 4)
    assert len(ids) == 4 and len(set(ids)) == 4
    assert {i % 4 for i in ids} == {0}
    assert select_views(r, 0, 40) == list(range(16))
    r.frames[0].valid = False
    r.frames[1].component = 1
    assert not set(select_views(r, 0, 4)) & {0, 1}
    assert select_views(r, 0, 0) == []


def test_mesh_prunes_bridges_and_failure_has_no_poisson_or_refinement(tmp_path, monkeypatch):
    from scanforge_server.handheld import mesh
    from scanforge_server.pipeline.stages import Context
    from scanforge_server.pipeline.tools import ToolError
    from PIL import Image
    dense = tmp_path / 'dense'
    (dense / 'sparse').mkdir(parents=True)
    (dense / 'images').mkdir()
    (dense / 'labels').mkdir()
    for name in ('fused.ply', 'fused.ply.vis'):
        (dense / name).write_bytes(b'fixture')
    Image.fromarray(np.ones((4, 5), np.uint8)).save(dense / 'labels/f_000000.png')
    ctx = Context(tmp_path, {}, threading.Event(), lambda *a: None, lambda *a: None)
    ctx.write_json('dense/report.json', {'frame_ids': [0]})
    monkeypatch.setattr(mesh, 'import_dense', lambda *a: None)
    calls = []
    def fail(stage, tool, *args, **kwargs):
        calls.append((tool, args))
        raise ToolError('test failure')
    monkeypatch.setattr(ctx, 'openmvs', fail)
    with pytest.raises(ToolError, match='Poisson fallback and RefineMesh are disabled'):
        mesh.st_mesh(ctx)
    assert [tool for tool, _ in calls] == ['ReconstructMesh']
    args = calls[0][1]
    # Long graph-cut triangles can bridge the grip even with hole filling off.
    assert '--remove-spurious' in args
    assert args[args.index('--remove-spurious') + 1] == '5'
    assert args[args.index('--close-holes') + 1] == '0'
    assert not (tmp_path / 'mesh.json').exists()
    assert (tmp_path / 'mvs/workspace/images/f_000000.mask.png').is_file()
    assert not (dense / 'images/f_000000.mask.png').exists()


def test_only_collapsed_uvs_become_untextured(tmp_path):
    from scanforge_server.handheld.mesh import remove_empty_texture_faces
    p = tmp_path / 'mesh.obj'
    p.write_text('mtllib mesh.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\n'
                 'vt .1 .2\nvt .1 .2\nvt .1 .2\nvt .8 .2\nvt .1 .8\n'
                 'usemtl measured_black\nf 1/1 2/2 3/3\nf 1/1 2/4 3/5\n')
    (tmp_path / 'mesh.mtl').write_text('newmtl measured_black\nmap_Kd black.jpg\n')
    assert remove_empty_texture_faces(p) == 1
    text = p.read_text()
    assert 'usemtl scanforge_untextured\nf 1 2 3' in text
    assert 'usemtl measured_black\nf 1/1 2/4 3/5' in text
    assert 'map_Kd' not in (tmp_path / 'mesh.mtl').read_text().split('newmtl scanforge_untextured')[1]


def test_unknown_missing_visibility_fails_closed(tmp_path):
    p = tmp_path / 'x.vis'
    p.write_bytes(struct.pack('<QII', 1, 2, 0))
    with pytest.raises(ValueError, match='truncated'):
        read_vis(p)
    p.write_bytes(struct.pack('<Q', 0) + b'extra')
    with pytest.raises(ValueError, match='trailing'):
        read_vis(p)
    with pytest.raises(ValueError, match='counts'):
        source_support(np.zeros((2, 3)), [], [])


def test_openmvs_export_uses_image_ids_not_incidental_order(tmp_path):
    from scanforge_server.handheld.dense import _normalize_openmvs_export
    from scanforge_server.handheld.poses.contract import to_colmap, Points
    r = poses(2)
    r.frames[0].id, r.frames[1].id = 10, 28
    exported, dense = tmp_path / 'export', tmp_path / 'dense'
    dense.mkdir()
    to_colmap(r, 0, exported / 'sparse', Points(np.zeros((1, 3)), [[(28, 3., 2.), (10, 3., 2.)]]))
    # Even a misleading .vis must not override explicit source image IDs.
    write_vis(exported / 'fused.ply.vis', [np.array([11, 29])])
    _normalize_openmvs_export(exported, dense, [28, 10])
    assert read_vis(dense / 'fused.ply.vis')[0].tolist() == [0, 1]
    assert len(read_ply(dense / 'fused.ply')) == 1


def test_openmvs_empty_dense_output_is_actionable(tmp_path, monkeypatch):
    from scanforge_server.handheld.dense import _openmvs_dense, config
    from scanforge_server.pipeline.stages import Context
    from scanforge_server.pipeline.tools import ToolError
    ctx = Context(tmp_path, {}, threading.Event(), lambda *a: None, lambda *a: None)
    monkeypatch.setattr(ctx, 'openmvs', lambda *a, **k: None)
    with pytest.raises(ToolError, match='Too few OpenMVS surface points'):
        _openmvs_dense(ctx, tmp_path / 'dense', [0], {0: np.ones((6, 8), np.uint8)}, config(ctx))


SLOW = os.environ.get('SCANFORGE_SLOW') == '1'


@pytest.fixture(scope='module')
def real_scene(tmp_path_factory):
    if not SLOW:
        pytest.skip('set SCANFORGE_SLOW=1 for installed COLMAP/OpenMVS')
    from PIL import Image
    import trimesh
    from scanforge_server.handheld.synthetic import make_scene, SceneSpec
    from scanforge_server.handheld.poses.contract import write_revision, write_selected
    from scanforge_server.handheld.provenance import publish_masks
    from scanforge_server.pipeline.stages import Context
    root = Path(os.environ.get('SCANFORGE_DENSE_TEST_ROOT', str(tmp_path_factory.mktemp('hh-dense-real'))))
    root.mkdir(parents=True, exist_ok=True)
    scene = root / 'scene'
    if not (scene / 'gt/meta.json').exists():
        make_scene(scene, SceneSpec(scenario='turntable_hand', rgb_size=(640, 480), depth_size=(160, 120),
                                   fps=12, settle_s=.25, upright_s=.25, scan_s=3, noise='none'))
    meta = json.loads((scene / 'gt/meta.json').read_text())
    raw_poses = json.loads((scene / 'gt/poses.json').read_text())['frames']
    job = root / 'job'
    (job / 'images').mkdir(parents=True, exist_ok=True)
    staging = job / 'mask_fixture'
    (staging / 'labels').mkdir(parents=True, exist_ok=True)
    frames = []
    for p in raw_poses:
        fid = p['id']
        Image.open(scene / 'raw/rgb' / f'f_{fid:06d}.png').save(job / 'images' / f'f_{fid:06d}.jpg', quality=100)
        gt = np.array(Image.open(scene / 'gt/labels' / f'f_{fid:06d}.png'))
        lm = np.zeros_like(gt)
        lm[gt == 1] = 1
        lm[(gt == 2) | (gt == 4)] = 2
        Image.fromarray(lm).save(staging / 'labels' / f'f_{fid:06d}.png')
        frames.append(FramePose(fid, 0, True, np.array(p['T_CO']).reshape(4, 4)))
    (staging / 'report.json').write_text(json.dumps({'fixture': 'oracle GT labels', 'frames': [
        {'id': f.id, 'identity_status': 'tracking'} for f in frames]}))
    publish_masks(job, staging, {'inputs': {}, 'config': {}, 'model_revisions': {}, 'code_version': 'GT fixture v1'})
    obj = trimesh.load(scene / 'gt/object.ply', process=False)
    xyz, _ = trimesh.sample.sample_surface(obj, 4000, seed=19)
    geometry = root / 'gt_sparse.ply'
    trimesh.PointCloud(xyz).export(geometry)
    intrinsics = {'width': 640, 'height': 480, 'K': meta['K'], 'model': 'PINHOLE'}
    result = PoseResult(backend_block('gt_fixture', '1', {}), 'm', 'metric', intrinsics,
                        [Component(0, len(frames), len(xyz), geometry={'file': 'points.ply', 'units': 'm'})], frames)
    write_revision(result, job / 'poses', input_fingerprint={'fixture': 'synthetic GT'},
                   model_revisions={}, code_version='GT fixture v1', artifacts={'points.ply': geometry})
    write_selected(job / 'poses', 'gt_fixture', result.revision, 0)
    ctx = Context(job, {'quality': 'high', 'hh_max_dense_frames': 24}, threading.Event(), lambda *a: None, lambda *a: None)
    ctx.write_json('hh/camera.json', dict(intrinsics, rectified=True))
    ctx.write_json('hh/frames.json', {'frames': [{'id': f.id, 'use': {'pose': True}} for f in frames]})
    return ctx, scene, root


def _distances(mesh, points):
    """Exact nearest triangle distance, bounded memory, no optional rtree dependency."""
    import trimesh
    return np.concatenate([trimesh.proximity.closest_point_naive(mesh, points[i:i+32])[1]
                           for i in range(0, len(points), 32)])


@pytest.mark.skipif(not SLOW, reason='SCANFORGE_SLOW=1')
def test_installed_fusion_mask_semantics(tmp_path):
    from PIL import Image
    from scanforge_server.handheld.poses.contract import to_colmap, Points, frame_name
    from scanforge_server.handheld.labels import save_mask
    from scanforge_server.pipeline.stages import Context
    root = Path(os.environ.get('SCANFORGE_DENSE_TEST_ROOT', str(tmp_path))) / 'fusion_probe'
    root.mkdir(parents=True, exist_ok=True)
    dense = root / 'dense'
    for folder in ('images', 'masks', 'stereo/depth_maps', 'stereo/normal_maps'):
        (dense / folder).mkdir(parents=True, exist_ok=True)
    r = poses(3)
    for f in r.frames:
        f.T_CO = np.eye(4)
        f.T_CO[2, 3] = 1
    to_colmap(r, 0, dense / 'sparse', Points(np.zeros((1, 3)), [[(f.id, 3., 2.) for f in r.frames]]))
    names = [frame_name(f.id) for f in r.frames]
    (dense / 'stereo/fusion.cfg').write_text('\n'.join(names) + '\n')
    for name in names:
        Image.new('RGB', (8, 6), (80, 120, 170)).save(dense / 'images' / name)
        write_array(dense / 'stereo/depth_maps' / (name + '.geometric.bin'), np.ones((6, 8)))
        normal = np.zeros((6, 8, 3), np.float32)
        normal[:, :, 2] = -1
        write_array(dense / 'stereo/normal_maps' / (name + '.geometric.bin'), normal)
    ctx = Context(root, {}, threading.Event(), lambda *a: None, lambda *a: None)
    counts = {}
    for name, allowed in [('white', True), ('black', False)]:
        for image in names:
            save_mask(dense / 'masks' / (image + '.png'), np.full((6, 8), allowed))
        ctx.colmap('probe', 'stereo_fusion', '--workspace_path', str(dense),
                   '--output_path', str(dense / f'{name}.ply'), '--StereoFusion.mask_path', str(dense / 'masks'),
                   '--StereoFusion.min_num_pixels', '1', '--StereoFusion.num_threads', '1')
        counts[name] = len(read_ply(dense / f'{name}.ply'))
    (root / 'semantics.json').write_text(json.dumps(counts, indent=2))
    print('\nFUSION_MASK_PROBE', counts)
    assert counts['white'] > 0 and counts['black'] == 0


@pytest.mark.skipif(not SLOW, reason='SCANFORGE_SLOW=1')
def test_installed_texture_mask_semantics(tmp_path):
    """Black must reject; white must allow; unseen faces must receive no RGB."""
    import trimesh
    from PIL import Image
    from scanforge_server.handheld import labels
    from scanforge_server.handheld.mesh import import_dense, texture
    from scanforge_server.handheld.poses.contract import to_colmap, Points
    from scanforge_server.pipeline.stages import Context
    root = Path(os.environ.get('SCANFORGE_DENSE_TEST_ROOT', str(tmp_path))) / 'texture_probe'
    root.mkdir(parents=True, exist_ok=True)
    dense, mvs = root / 'dense', root / 'mvs'
    (dense / 'images').mkdir(parents=True, exist_ok=True)
    mvs.mkdir(exist_ok=True)
    r = poses(3)
    r.intrinsics = {'width': 64, 'height': 64, 'K': [80, 0, 31.5, 0, 80, 31.5, 0, 0, 1], 'model': 'PINHOLE'}
    for f in r.frames:
        f.T_CO = np.eye(4)
        f.T_CO[2, 3] = 1
    xyz = np.array([[-.30, -.20, 0], [-.03, -.20, 0], [-.03, .20, 0], [-.30, .20, 0],
                    [.03, -.20, 0], [.30, -.20, 0], [.30, .20, 0], [.03, .20, 0]])
    cloud = np.zeros(len(xyz), dtype=[(k, '<f4') for k in ('x', 'y', 'z', 'nx', 'ny', 'nz')] +
                     [(k, 'u1') for k in ('red', 'green', 'blue')])
    for i, k in enumerate(('x', 'y', 'z')):
        cloud[k] = xyz[:, i]
    cloud['nz'] = -1
    cloud['red'], cloud['green'], cloud['blue'] = 70, 130, 200
    to_colmap(r, 0, dense / 'sparse', Points(xyz, [[(i, 30., 30.) for i in range(3)]] * len(xyz)))
    write_ply(dense / 'fused.ply', cloud)
    write_vis(dense / 'fused.ply.vis', [np.array([0, 1, 2])] * len(xyz))
    for f in r.frames:
        rgb = np.empty((64, 64, 3), np.uint8)
        rgb[:, :32], rgb[:, 32:] = (70, 130, 200), (240, 20, 20)
        Image.fromarray(rgb).save(dense / 'images' / f'f_{f.id:06d}.jpg', quality=100, subsampling=0)
    ctx = Context(root, {'hh_dense_threads': 2}, threading.Event(), lambda *a: None, lambda *a: None)
    import_dense(ctx, dense, mvs)
    surface = trimesh.Trimesh(xyz, [[0, 2, 1], [0, 3, 2], [4, 6, 5], [4, 7, 6]], process=False)
    surface.export(mvs / 'plane.ply')
    colors = {}
    for name, allowed in [('white', True), ('black', False), ('half', True)]:
        for f in r.frames:
            mask = np.full((64, 64), allowed)
            if name == 'half':
                mask[:, 32:] = False
            labels.save_mask(dense / 'images' / f'f_{f.id:06d}.mask.png', mask)
        texture(ctx, mvs, 'plane.ply', f'{name}.obj', strip_empty=False)
        out = trimesh.load(mvs / f'{name}.obj', force='mesh', process=False)
        image = np.asarray(out.visual.material.image)
        uv = np.asarray(out.visual.uv)[out.faces].mean(axis=1)
        x = np.clip(np.rint(uv[:, 0] * (image.shape[1] - 1)).astype(int), 0, image.shape[1] - 1)
        y = np.clip(np.rint((1 - uv[:, 1]) * (image.shape[0] - 1)).astype(int), 0, image.shape[0] - 1)
        colors[name] = image[y, x, :3].tolist()
    (root / 'semantics.json').write_text(json.dumps(colors, indent=2))
    print('\nTEXTURE_MASK_PROBE', colors, root)
    assert np.mean(colors['white']) > 40, 'white validity mask rejected valid RGB'
    assert np.max(colors['black']) == 0, 'zero validity mask leaked RGB into an unsupported face'
    assert np.mean(colors['half'][:2]) > 40
    assert np.max(colors['half'][2:]) == 0, 'occluder RGB leaked through partial mask'
    from scanforge_server.handheld.mesh import remove_empty_texture_faces
    assert remove_empty_texture_faces(mvs / 'white.obj') == 0
    assert remove_empty_texture_faces(mvs / 'black.obj') == 4
    assert remove_empty_texture_faces(mvs / 'half.obj') == 2
    assert all('/' not in line for line in (mvs / 'black.obj').read_text().splitlines() if line.startswith('f '))


@pytest.mark.skipif(not SLOW, reason='SCANFORGE_SLOW=1')
def test_real_colmap_openmvs(real_scene):
    import trimesh
    from scanforge_server.handheld.dense import st_dense
    from scanforge_server.handheld.mesh import st_mesh
    ctx, scene, root = real_scene
    started = time.monotonic()
    st_dense(ctx)
    dense_s = time.monotonic() - started
    # Independent real-file layout check before our writer can conceal a mistake:
    # untouched photometric output -> canonical plane/row/column indexing.
    p = next((ctx.job_dir / 'dense/stereo/depth_maps').glob('*.photometric.bin'))
    raw = p.read_bytes()
    header = raw.split(b'&', 3)
    w, h, c = map(int, header[:3])
    oracle = np.frombuffer(header[3], '<f4').reshape(c, h, w)[0]
    assert np.array_equal(read_array(p), oracle)
    roundtrip = root / 'real_depth_roundtrip.bin'
    write_array(roundtrip, read_array(p))
    assert roundtrip.read_bytes() == raw
    started = time.monotonic()
    st_mesh(ctx)
    mesh_s = time.monotonic() - started
    mesh = trimesh.load(ctx.job_dir / 'mvs/scene_mesh.ply', process=False)
    obj = trimesh.load(scene / 'gt/object.ply', process=False)
    # Both meshes are in known GT metres: no ICP/scale fitting allowed.
    sample, _ = trimesh.sample.sample_surface(mesh, 10000, seed=23)
    truth, _ = trimesh.sample.sample_surface(obj, 10000, seed=29)
    precision = float(np.mean(_distances(obj, sample) <= .001))
    recall = float(np.mean(_distances(mesh, truth) <= .001))
    # turntable_hand has constant T_OH: verify poses before using its object-frame proxy.
    hp = json.loads((scene / 'gt/hand_poses.json').read_text())['frames']
    assert hp
    grips = {g['grip']: np.array(g['T_OH']).reshape(4, 4)
             for g in json.loads((scene / 'gt/meta.json').read_text())['grips']}
    for fr in hp:
        for h in fr['hands']:
            assert np.allclose(np.array(h['T_OH']).reshape(4, 4), grips[h['grip']], atol=1e-10)
    hand = trimesh.load(scene / 'gt/hand.ply', process=False)
    near = _distances(hand, sample) <= .001
    fake_area = float(mesh.area * np.mean(near))
    fake_pct = float(100 * fake_area / obj.area)
    report = {'scene': 'turntable_hand', 'resolution': [640, 480], 'oracle_masks_and_poses': True,
              'known_meters_per_unit': 1, 'dense_points': len(read_ply(ctx.job_dir / 'dense/fused.ply')),
              'faces': len(mesh.faces), 'precision_at_1mm': precision, 'recall_at_1mm': recall,
              'f_score_at_1mm': 2 * precision * recall / max(precision + recall, 1e-15),
              'hand_proxy_distance_mm': 1, 'hand_proxy_fake_area_m2': fake_area,
              'hand_proxy_fake_surface_pct_of_object': fake_pct,
              'area_estimator': '10000 deterministic uniform area samples; nearest triangle distance',
              'dense_runtime_s': dense_s, 'mesh_runtime_s': mesh_s,
              'gate_f_score_pass': 2 * precision * recall / max(precision + recall, 1e-15) >= .9,
              'gate_hand_proxy_pass': bool(fake_pct <= .5)}
    (root / 'measurements.json').write_text(json.dumps(report, indent=2))
    print('\nREAL_TOOL_MEASUREMENTS', json.dumps(report), '\nARTIFACTS', root)
    assert len(mesh.faces) > 0


@pytest.mark.skipif(not SLOW, reason='SCANFORGE_SLOW=1')
def test_real_openmvs_alternative(real_scene):
    import shutil
    from scanforge_server.pipeline.stages import Context
    from scanforge_server.handheld.dense import st_dense
    ctx, scene, root = real_scene
    target = root / 'job_openmvs'
    target.mkdir(exist_ok=True)
    for name in ('images', 'poses', 'hh'):
        shutil.copytree(ctx.job_dir / name, target / name, dirs_exist_ok=True)
    other = Context(target, dict(ctx.job, hh_dense_engine='openmvs'), threading.Event(), lambda *a: None, lambda *a: None)
    started = time.monotonic()
    st_dense(other)
    report = other.read_json('dense/report.json')
    print('\nOPENMVS_ALTERNATIVE', report['points'], 'runtime_s', time.monotonic() - started)
    assert report['points']['after_source_support'] >= 2000
    # Polarity test on this installed binary: identical poses, sparse support
    # and original RGB, but zero masks, in a fresh workspace (no cached DMAPs).
    from PIL import Image
    from scanforge_server.handheld.labels import save_mask
    from scanforge_server.handheld.dense import _fresh
    probe = root / 'openmvs_mask_probe'
    probe.mkdir(exist_ok=True)
    blank_dense, blank_mvs = _fresh(probe, 'dense'), _fresh(probe, 'mvs')
    for name in ('sparse', 'images'):
        shutil.copytree(target / 'dense' / name, blank_dense / name)
    for p in (blank_dense / 'images').glob('*.jpg'):
        with Image.open(p) as im:
            shape = (im.height, im.width)
        save_mask(p.with_suffix('.mask.png'), np.zeros(shape, bool))
    blank = Context(probe, {}, threading.Event(), lambda *a: None, lambda *a: None)
    blank.openmvs('probe', 'InterfaceCOLMAP', '-i', str(blank_dense), '-o', 'scene.mvs',
                  '--image-folder', str(blank_dense / 'images'), '-w', str(blank_mvs))
    blank.openmvs('probe', 'DensifyPointCloud', '-i', 'scene.mvs', '-o', 'black.mvs',
                  '--ignore-mask-label', '0', '--resolution-level', '0', '--cuda-device', '-2',
                  '--max-threads', '8', '--archive-type', '-1', '-w', str(blank_mvs))
    log = next(blank_mvs.glob('DensifyPointCloud*.log')).read_text()
    assert 'Densifying point-cloud completed: 0 points' in log
    assert not (blank_mvs / 'black.ply').exists()
    (probe / 'semantics.json').write_text(json.dumps({'zero_mask_points': 0,
        'validity_mask_points': report['points']['after_masked_fusion'], 'ignore_mask_label': 0}))
