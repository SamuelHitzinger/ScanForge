"""Real-decoder and geometry regressions for the handheld input boundary."""
import json
import shutil
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from scanforge_server.config import Settings
from scanforge_server.handheld import adapter as a
from scanforge_server.handheld import ingest
from scanforge_server.handheld.bundle import Bundle
from scanforge_server.handheld.ingest import st_ingest
from scanforge_server.handheld.provenance import StageProvenance
from scanforge_server.handheld.synthetic import SceneSpec, make_scene
from scanforge_server.pipeline.stages import Context
from scanforge_server.pipeline.tools import ToolError


def test_lut_directions_and_round_trip():
    # Apple's LUT is a relative magnification, not a radial displacement.
    lut = a.RadialLUT([.1, .1, .1], [37., 22.], [100, 80])
    p = np.array([[47., 22.], [17., 12.], [38., 29.]])
    q = lut.distort(p)
    np.testing.assert_allclose(q[0], [48., 22.])
    np.testing.assert_allclose(lut.rectify(q), p, atol=1e-8)


@pytest.mark.parametrize('position,expected', [
    ('back', [[0, -1, 0], [-1, 0, 0], [0, 0, -1]]),
    ('front', [[0, -1, 0], [1, 0, 0], [0, 0, 1]])])
def test_gravity_basis(position, expected):
    got = [a.gravity_in_camera({'gravity': v.tolist()}, position) for v in np.eye(3)]
    np.testing.assert_array_equal(got, expected)


def test_depth_units_range_and_zbuffer_mm():
    K = np.array([[2., 0, 0], [0, 2., 0], [0, 0, 1.]])
    d = np.array([[2., 0, np.nan], [2., 2., -1.]])
    z = a.depth_to_z(d, K, 'disparity', '1/m')
    np.testing.assert_array_equal(z, [[.5, 0, 0], [.5, .5, 0]])
    with pytest.raises(ToolError, match='inverse-metre'):
        a.depth_to_z(d, K, 'disparity', 'pixels')
    r = a.depth_to_z(np.ones((2, 3)), K, 'range', 'm')
    assert r[0, 2] == pytest.approx(1 / np.sqrt(2))
    T = np.eye(4); T[0, 3] = 500
    T = a.extrinsics_metres(T, 'mm')
    out = a.register_depth(np.ones((2, 3)), K, K, T, (3, 2))
    np.testing.assert_array_equal(out['depth'], [[0, 1, 1], [0, 1, 1]])
    np.testing.assert_array_equal(out['source_xy'][0, 1], [0, 0])


def rows(n=120, fps=30):
    return [dict(id=i, t=i/fps, phase='upright' if 3 <= i < 7 else 'scan',
                 sharpness=float(i % 5), roi=[.2, .2, .8, .8], transitions=[]) for i in range(n)]


def test_track_whole_duration_mandatory_overflow_and_stop():
    fs = rows()
    fs[52]['transitions'] = ['roi_loss']
    selected, report = a.select_frames(fs, 2, Settings(hh_max_track_frames=20, hh_track_hard_cap=50,
                                                     hh_max_pose_frames=12, hh_max_track_gap_s=.2))
    track = [f for f in selected if f['use']['track']]
    assert {2, 3, 4, 5, 6, 51, 52, 53} <= {f['id'] for f in track}
    assert track[0]['id'] == 0 and track[-1]['id'] == 119
    assert max(np.diff([f['t'] for f in track])) <= .200001
    assert 20 < len(track) <= 50 and report['overflow'] and report['warnings']
    pose = [f for f in selected if f['use']['pose']]
    assert len(pose) <= 12 and all(f['use']['track'] for f in pose)
    with pytest.raises(ToolError, match='recording too long for the tracking budget'):
        a.select_frames(fs, 2, Settings(hh_max_track_frames=10, hh_track_hard_cap=12))


def test_depth_pairing_never_crosses_drop_or_gap():
    samples = [dict(t=t, chunk=0, chunk_frame=i, frame_id=i) for i, t in enumerate([0, .1, .3, 2.])]
    assert a.pair_depth(.2, samples, .1) is None
    assert a.pair_depth(1., samples, .1) is None
    assert a.pair_depth(.29, samples, .1)['dt_ms'] == pytest.approx(10)
    assert a.pair_depth(.31, samples, .1)['dt_ms'] == pytest.approx(-10)


@pytest.fixture(scope='module')
def scene(tmp_path_factory):
    root = tmp_path_factory.mktemp('hh_adapter_scene')
    make_scene(root, SceneSpec(rgb_size=(160, 120), depth_size=(40, 30), fps=10,
                              settle_s=.2, upright_s=.2, scan_s=.8, noise='none',
                              confidence=True, segment_seconds=.5, drop_depth_every=3))
    return root


def context(tmp_path, source):
    shutil.copytree(source / 'recording', tmp_path / 'bundle' / 'recording')
    return Context(tmp_path, {'input_type': 'handheld', 'recording': {'root': 'bundle/recording'}},
                   threading.Event(), lambda *args: None, lambda patch: None)


def test_real_decoder_matches_raw(tmp_path):
    # At 160px the generator's phone-like 4:2:0 bitrate loses >30dB colour
    # fidelity before decoding. 640px keeps the textured target resolvable.
    make_scene(tmp_path, SceneSpec(rgb_size=(640, 480), depth_size=(40, 30), fps=10,
                                  settle_s=.1, upright_s=.1, scan_s=.2, noise='none'))
    b = Bundle.load(tmp_path / 'recording')
    got = dict(a.decode_rgb(b))
    assert set(got) == {f['id'] for f in b.frames}
    for i, image in got.items():
        raw = cv2.imread(str(tmp_path / 'raw' / 'rgb' / f'f_{i:06d}.png'))
        assert cv2.PSNR(image, raw) > 30


def test_ingest_files_ids_depth_spaces_provenance(scene, tmp_path):
    ctx = context(tmp_path, scene)
    st_ingest(ctx)
    table = a.load_frame_table(tmp_path)
    cam = a.camera(tmp_path)
    meta = json.loads((tmp_path / 'image_meta.json').read_text())
    assert len(table['frames']) == 12
    assert cam['model'] == 'PINHOLE' and cam['rectified']
    for f in table['frames']:
        if f['use']['pose']:
            assert a.working_image_path(tmp_path, f['id']).is_file()
            assert meta[f"f_{f['id']:06d}.jpg"]['orientation'] == 1
            assert isinstance(meta[f"f_{f['id']:06d}.jpg"]['source'], str)
            assert isinstance(meta[f"f_{f['id']:06d}.jpg"]['camera'], str)
        if f['use']['track']:
            assert a.track_image_path(tmp_path, f['id']).is_file()
            d = a.load_depth(tmp_path, f['id'])
            assert (d is None) == (f['depth'] is None)
            if d:
                assert d['depth'].shape == (30, 40)
                assert np.array_equal(d['valid'], d['depth'] > 0)
                assert d['conf'].dtype == np.uint8
                assert float(d['t_unc_ms']) >= abs(float(d['dt_ms'])) + 1000/240
    assert StageProvenance(ctx, 'ingest', st_ingest).valid()
    sp = a.spaces(tmp_path)
    p = np.array([[0., 0.], [159., 119.], [31.7, 81.2]])
    q = sp.convert(p, 'native', 'tracking', 0)
    np.testing.assert_allclose(sp.convert(q, 'tracking', 'native', 0), p, atol=1e-6)
    np.testing.assert_allclose(sp.convert([[.5/160, .5/120]], 'native_norm', 'working', 0), [[0, 0]], atol=1e-8)
    assert sp.convert_point([-5, 1], 'native', 'working', 0) == 'unavailable'
    report = json.loads((tmp_path / 'hh/ingest.json').read_text())
    assert 'manifest.json' in report['recording_sha256'] and report['decoded_bytes'] > 0


def test_storage_limit_before_decode(scene, tmp_path, monkeypatch):
    ctx = context(tmp_path, scene)
    monkeypatch.setattr(ingest.settings, 'hh_max_decoded_bytes', 1)
    with pytest.raises(ToolError, match='decoded-storage limit'):
        st_ingest(ctx)
    assert not list(tmp_path.rglob('*.jpg'))


def rewrite_metadata(root, name, value):
    """Publish a changed synthetic input with authentic new checkpoint hashes."""
    from scanforge_server.handheld.provenance import sha256
    p = root / name
    if name.endswith('jsonl'):
        p.write_text(''.join(json.dumps(f)+'\n' for f in value), encoding='utf-8')
    else:
        p.write_text(json.dumps(value), encoding='utf-8')
    manifest = json.loads((root / 'manifest.json').read_text())
    entry = {'sha256': sha256(p)}
    if name.endswith('jsonl'):
        entry.update(bytes=p.stat().st_size, lines=len(value))
    manifest['metadata'][name] = entry
    manifest['checksums'][name] = entry
    (root / 'manifest.json').write_text(json.dumps(manifest))


def test_mirrored_native_norm_and_depth(tmp_path):
    scene = tmp_path / 'scene'
    make_scene(scene, SceneSpec(rgb_size=(640, 480), depth_size=(40, 30), fps=10,
                               settle_s=.1, upright_s=.1, scan_s=.2, noise='none', mirrored=True))
    job = tmp_path / 'job'
    ctx = context(job, scene)
    st_ingest(ctx)
    for f in a.load_frame_table(job)['frames']:
        if f['use']['pose']:
            rgb = cv2.imread(str(a.working_image_path(job, f['id'])))
            raw = cv2.imread(str(scene / 'raw/rgb' / f"f_{f['id']:06d}.png"))
            assert cv2.PSNR(rgb, raw) > 30
        if f['use']['track']:
            depth = a.load_depth(job, f['id'])
            clean = np.load(scene / 'raw/depth' / f"f_{f['id']:06d}.npy")
            np.testing.assert_allclose(depth['depth'], clean, atol=1e-7)
    spaces = a.spaces(job)
    np.testing.assert_allclose(spaces.convert([[10, 20]], 'native', 'working', 0), [[629, 20]], atol=1e-6)
    np.testing.assert_allclose(spaces.convert([[(10.5)/640, 20.5/480]], 'native_norm', 'working', 0), [[10, 20]], atol=1e-6)


def test_common_camera_resamples_per_frame_intrinsics(scene, tmp_path):
    ctx = context(tmp_path, scene)
    root = tmp_path / 'bundle/recording'
    fs = Bundle.load(root).frames
    # Frame zero differs from the post-lock camera by a principal-point shift.
    fs[0]['K'][2] += 8
    fs[0]['K'][5] -= 4
    rewrite_metadata(root, 'frames.jsonl', fs)
    st_ingest(ctx)
    cam = a.camera(tmp_path)
    np.testing.assert_allclose(np.asarray(cam['K'])[[2, 5]], [79.5, 59.5])
    np.testing.assert_allclose(np.asarray(cam['frames']['0']['warp']).reshape(3, 3),
                               [[1, 0, -8], [0, 1, 4], [0, 0, 1]], atol=1e-8)
    decoded = dict(a.decode_rgb(Bundle.load(root)))[0]
    got = cv2.imread(str(a.working_image_path(tmp_path, 0)))
    assert cv2.PSNR(got[4:110, :145], decoded[:106, 8:153]) > 30
    sp = a.spaces(tmp_path)
    points = [[11., 5.], [100.2, 91.7]]
    mapped = sp.convert(points, 'native', 'tracking', 0)
    np.testing.assert_allclose(sp.convert(mapped, 'tracking', 'native', 0), points, atol=1e-6)
    assert sp.convert_point([159, 119], 'working', 'native', 0) == 'unavailable'


def test_unregistered_mm_calibration_and_nearest_depth(scene, tmp_path):
    ctx = context(tmp_path, scene)
    root = tmp_path / 'bundle/recording'
    b = Bundle.load(root)
    cal = b.calibration
    cal['depth_intrinsics'] = a.scaled_K(cal['intrinsics'], (160, 120), (40, 30)).ravel().tolist()
    cal['depth_intrinsics_reference'] = [40, 30]
    T = np.eye(4); T[0, 3] = 20
    cal.update(depth_to_rgb=T.ravel().tolist(), depth_to_rgb_units='mm', depth_to_rgb_direction='depth_to_rgb')
    rewrite_metadata(root, 'calibration.json', cal)
    m = json.loads((root/'manifest.json').read_text())
    m['depth_format']['registered_to_rgb'] = False
    (root/'manifest.json').write_text(json.dumps(m))
    st_ingest(ctx)
    cam = a.camera(tmp_path)
    assert cam['source']['depth']['depth_to_rgb'][3] == pytest.approx(.02)
    got = a.load_depth(tmp_path, 0)
    src = Bundle.load(root).depth(Bundle.load(root).frames[0])
    assert set(np.unique(got['depth'])) <= {0, *np.unique(src[np.isfinite(src)])}
    ys, xs = np.where(got['valid'])
    source = got['source_xy'][ys, xs]
    assert np.mean(xs-source[:, 0]) > 0
    assert json.loads(str(got['provenance']))['registration'] == 'physical_extrinsics'


def test_nonzero_lut_chain_noncentral_corners_and_unavailable(scene):
    b = Bundle.load(scene / 'recording')
    cam, data = a.build_camera(b, Settings(hh_max_side=120, hh_track_side=80))
    data['lens'].update(values=[0, .01, .03, .05], center=[61.2, 43.7], reference=[160, 120])
    sp = a.CoordinateSpaces(data)
    p = np.array([[0, 0], [159, 119], [3.2, 101.1], [112.2, 41.3]])
    q = sp.convert(p, 'native', 'tracking', 0)
    np.testing.assert_allclose(sp.convert(q, 'tracking', 'native', 0), p, atol=1e-6)
    assert sp.convert_point([0, 0], 'rectified', 'native', 0) == 'unavailable'


def test_depth_zbuffer_retains_nearest_confidence():
    K = np.eye(3)
    out = a.register_depth(np.array([[1., 2.]]), K, np.diag([.1, 1, 1]), np.eye(4), (2, 1),
                           conf=np.array([[2, 1]], np.uint8))
    np.testing.assert_array_equal(out['depth'], [[1, 0]])
    np.testing.assert_array_equal(out['conf'], [[2, 0]])


def test_committed_prefix_and_nonfinal_segment(scene, tmp_path):
    ctx = context(tmp_path, scene)
    root = tmp_path / 'bundle/recording'
    m = json.loads((root/'manifest.json').read_text())
    m['status'] = 'interrupted'; m['stop_reason'] = 'interrupted'
    m['video_segments'][-1]['complete'] = False
    (root/'manifest.json').write_text(json.dumps(m))
    # Beyond checkpoint metadata is explicitly uncommitted, even if syntactically valid.
    with (root/'frames.jsonl').open('a') as f:
        f.write(json.dumps(dict(id=999, seg=99, seg_frame=0, t_rgb=9999))+'\n')
    st_ingest(ctx)
    assert len(a.load_frame_table(tmp_path)['frames']) == 12
    assert any('Non-finalised last segment' in w for w in ctx.warnings)


def test_timestamp_gap_is_reported_without_bridging_depth(tmp_path):
    scene = tmp_path/'scene'
    make_scene(scene, SceneSpec(rgb_size=(160, 120), depth_size=(40, 30), fps=10,
                               settle_s=.2, upright_s=.2, scan_s=.8, gap_s=.6, noise='none', drop_depth_every=3))
    ctx = context(tmp_path/'job', scene)
    st_ingest(ctx)
    table = a.load_frame_table(ctx.job_dir)
    assert any(f['depth'] is None for f in table['frames'])
    assert all(abs(f['depth']['dt_ms']) <= 50 for f in table['frames'] if f['depth'])
    report = json.loads((ctx.job_dir/'hh/ingest.json').read_text())
    assert report['budget']['source_gaps']
    assert any('source timestamp gap' in w for w in ctx.warnings)


def test_cli_zip_extraction_and_recording_immutability(scene, tmp_path):
    (tmp_path/'upload').mkdir()
    shutil.make_archive(str(tmp_path/'upload/capture'), 'zip', scene, 'recording')
    ctx = Context(tmp_path, {'input_type':'handheld'}, threading.Event(), lambda *a: None, lambda p: None)
    st_ingest(ctx)
    assert (tmp_path/'bundle/recording/manifest.json').is_file()
    assert (tmp_path/'stages/ingest.json').is_file()
    with (tmp_path/'bundle/recording/capabilities.json').open('a') as f:
        f.write(' ')
    with pytest.raises(ToolError, match='remain immutable'):
        st_ingest(ctx)


def test_depth_lut_uses_reference_scaled_to_grid_without_interpolation(scene, tmp_path):
    ctx = context(tmp_path, scene)
    root = tmp_path/'bundle/recording'
    cal = Bundle.load(root).calibration
    cal['distortion_lut'] = [.1] * 42
    cal['inverse_distortion_lut'] = [-1/11] * 42
    rewrite_metadata(root, 'calibration.json', cal)
    st_ingest(ctx)
    got = a.load_depth(tmp_path, 0)
    raw = Bundle.load(root).depth(Bundle.load(root).frames[0])
    y, x = np.indices((30, 40))
    sx = np.rint(19.5+1.1*(x-19.5)).astype(int)
    sy = np.rint(14.5+1.1*(y-14.5)).astype(int)
    valid = (sx >= 0) & (sx < 40) & (sy >= 0) & (sy < 30)
    expected = np.zeros_like(raw)
    expected[valid] = raw[sy[valid], sx[valid]]
    expected[~np.isfinite(expected)] = 0
    np.testing.assert_allclose(got['depth'], expected, atol=1e-7)


def test_registered_relation_rejects_dimension_mismatch(scene, tmp_path):
    ctx = context(tmp_path, scene)
    root = tmp_path/'bundle/recording'
    m = json.loads((root/'manifest.json').read_text())
    m['depth_format']['width'] = 39
    (root/'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ToolError, match='depth dimensions'):
        st_ingest(ctx)


def test_roi_loss_keeps_transition_neighbours(scene, tmp_path):
    ctx = context(tmp_path, scene)
    root = tmp_path/'bundle/recording'
    fs = Bundle.load(root).frames
    fs[7].pop('roi', None)
    rewrite_metadata(root, 'frames.jsonl', fs)
    st_ingest(ctx)
    rows = {f['id']: f for f in a.load_frame_table(tmp_path)['frames']}
    assert 'roi_loss' in rows[7]['transitions']
    assert all(rows[i]['use']['track'] for i in (6, 7, 8))


def test_arkit_unavailable_rectification_is_explicit(scene, tmp_path):
    ctx = context(tmp_path, scene)
    root = tmp_path/'bundle/recording'
    cal = Bundle.load(root).calibration
    cal.pop('distortion_lut'); cal.pop('inverse_distortion_lut')
    rewrite_metadata(root, 'calibration.json', cal)
    st_ingest(ctx)
    assert a.camera(tmp_path)['rectified'] is False
    assert a.camera(tmp_path)['rectification_state'] == 'unavailable'
    assert any('rectification unavailable' in w for w in ctx.warnings)


@pytest.mark.parametrize('kind,units', [('disparity', '1/m'), ('range', 'm')])
def test_ingest_converts_native_depth_conventions(scene, tmp_path, kind, units):
    import zlib
    from scanforge_server.handheld.provenance import sha256
    ctx = context(tmp_path, scene)
    root = tmp_path/'bundle/recording'
    bundle = Bundle.load(root)
    m = bundle.manifest
    K = np.array(bundle.calibration['intrinsics']).reshape(3, 3)
    fx, fy = K[0, 0]/4, K[1, 1]/4
    cx, cy = (K[0, 2]+.5)/4-.5, (K[1, 2]+.5)/4-.5
    y, x = np.indices((30, 40))
    factor = np.sqrt(1+((x-cx)/fx)**2+((y-cy)/fy)**2)
    for chunk in m['depth_chunks']:
        p = root/chunk['file']
        d = np.frombuffer(zlib.decompress(p.read_bytes(), -15), dtype='<f4').reshape(-1, 30, 40).copy()
        if kind == 'disparity':
            np.divide(1., d, out=d, where=d > 0)
        else:
            d *= factor
        codec = zlib.compressobj(wbits=-15)
        p.write_bytes(codec.compress(d.astype('<f4').tobytes())+codec.flush())
        chunk['sha256'] = m['checksums'][chunk['file']] = sha256(p)
    m['depth_format'].update(type=kind, units=units)
    (root/'manifest.json').write_text(json.dumps(m))
    st_ingest(ctx)
    got = a.load_depth(tmp_path, 0)['depth']
    clean = np.load(scene/'raw/depth/f_000000.npy')
    np.testing.assert_allclose(got, clean, atol=1e-7)


def test_source_camera_schema_with_only_per_frame_intrinsics(scene, tmp_path):
    ctx = context(tmp_path, scene)
    root = tmp_path/'bundle/recording'
    # ARKit exposes RGB intrinsics per frame and may have only a note in calibration.
    rewrite_metadata(root, 'calibration.json', {'source': 'ARKit'})
    st_ingest(ctx)
    rgb = a.camera(tmp_path)['source']['rgb']
    assert len(rgb['intrinsics']) == 9
    assert rgb['reference'] == [160, 120]


def test_mandatory_frames_count_towards_cadence_without_false_overflow():
    fs = rows(12, 10)
    for f in fs:
        f['phase'] = 'upright' if 2 <= f['id'] <= 9 else 'scan'
    chosen, budget = a.select_frames(fs, 0, Settings(hh_max_track_frames=10, hh_track_hard_cap=10))
    assert {f['id'] for f in chosen if f['use']['track']} == {0, 2, 3, 4, 5, 6, 7, 8, 9, 11}
    assert budget['observed_max_gap_s'] <= .200001


def test_stride_satisfies_count_and_gap_before_using_overflow():
    fs = rows(10, 10)
    for f in fs:
        f['phase'] = 'upright' if f['id'] in (1, 5, 6) else 'scan'
    chosen, budget = a.select_frames(fs, 0, Settings(hh_max_track_frames=6, hh_track_hard_cap=6,
                                                   hh_max_track_gap_s=.3))
    assert {f['id'] for f in chosen if f['use']['track']} == {0, 1, 3, 5, 6, 9}
    assert budget['overflow'] is False
