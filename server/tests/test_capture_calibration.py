"""Synthetic boundary checks for additive rear-camera recording metadata."""
import copy
import json
import shutil

import numpy as np
import pytest

from scanforge_server.config import Settings
from scanforge_server.handheld import adapter as a
from scanforge_server.handheld.bundle import Bundle
from scanforge_server.handheld.capture_calibration import CalibrationResolver
from scanforge_server.handheld.masks import native_to_tracking
from scanforge_server.handheld.ingest import st_ingest
from scanforge_server.handheld.synthetic import SceneSpec, make_scene
from scanforge_server.tools import ToolError
from test_hh_adapter import rewrite_metadata


@pytest.fixture(scope='module')
def capture_scene(tmp_path_factory):
    root = tmp_path_factory.mktemp('capture_calibration')
    make_scene(root, SceneSpec(rgb_size=(160, 120), depth_size=(40, 30), fps=10,
        settle_s=.2, upright_s=.2, scan_s=.8, noise='none'))
    return root / 'recording'


def inline_cal(bundle, shift=0., lut=None):
    cal = copy.deepcopy(bundle.calibration)
    cal.update(version=1, pixel_origin='top_left_pixel_centre', registered_to_rgb=True,
        depth_intrinsics=list(cal['intrinsics']), depth_intrinsics_reference=list(cal['intrinsics_reference']),
        depth_to_rgb_direction='depth_to_rgb', depth_to_rgb_units='m', depth_to_rgb=np.eye(4).ravel().tolist())
    cal['depth_intrinsics'][2] += shift
    if lut is not None:
        cal.update(rectified=False, distortion_lut=lut, distortion_center=[61.2, 43.7])
    return cal


def adapted(bundle, frame_id=0):
    cam, data = a.build_camera(bundle, Settings(hh_max_side=160, hh_track_side=80))
    row = next(f for f in bundle.frames if f['id'] == frame_id)
    pair = a.pair_depth(row['t_rgb'], bundle.depth_samples(), .1)
    return a.adapt_depth(bundle, row, pair, cam, a.CoordinateSpaces(data)), cam, data


def test_legacy_depth_uses_timestamp_rgb_not_callback_row(capture_scene):
    b = Bundle.load(capture_scene)
    first, second = b.frames[:2]
    first['t_depth'] = second['t_rgb']
    first['K'][2] += 20
    second['K'][2] -= 4
    got = CalibrationResolver(b).depth(first, (40, 30))
    expected = a.scaled_K(second['K'], second['K_ref'], (40, 30))
    np.testing.assert_allclose(got['K'], expected)
    assert got['association']['rgb_frame_id'] == second['id']
    assert got['depth_K_source'].startswith('timestamp_associated_rgb')
    assert b.depth_intrinsics(first, (30, 40)) == pytest.approx((expected[0, 0], expected[1, 1], expected[0, 2], expected[1, 2]))


def test_missing_timestamp_match_uses_labelled_first_calibration(capture_scene):
    b = Bundle.load(capture_scene)
    first = b.frames[0]
    first['t_depth'] = -10
    first['K'][2] += 20
    got = CalibrationResolver(b).depth(first, (40, 30))
    assert got['association']['rgb_frame_id'] is None
    assert got['depth_K_source'] == 'first_calibration_fallback'
    np.testing.assert_allclose(got['K'], a.scaled_K(b.calibration['intrinsics'], b.calibration['intrinsics_reference'], (40, 30)))


def test_per_depth_K_can_differ_from_rgb_without_double_extrinsic(capture_scene):
    b = Bundle.load(capture_scene)
    f = b.frames[0]
    f['depth_cal'] = inline_cal(b, shift=8)
    f['depth_cal']['extrinsics_3x4'] = [1, 0, 0, 200, 0, 1, 0, 0, 0, 0, 1, 0]
    got, cam, _ = adapted(b)
    provenance = json.loads(str(got['provenance']))
    assert provenance['depth_K_source'] == 'depth_sample.depth_cal'
    assert provenance['derivation_version'] == a.DERIVATION_VERSION
    assert provenance['K_depth'][2] == pytest.approx((f['depth_cal']['depth_intrinsics'][2] + .5) / 4 - .5)
    assert provenance['K_rgb'][2] != provenance['K_depth'][2]
    np.testing.assert_allclose(cam['source']['depth']['depth_to_rgb'], np.eye(4).ravel())
    # A shift of 8 RGB pixels is 2 depth pixels. Physical 200 mm translation is ignored.
    yy, xx = np.where(got['valid'])
    assert np.median(xx - got['source_xy'][yy, xx, 0]) == pytest.approx(-2)


def test_variable_LUT_reaches_RGB_depth_and_mask_coordinates(capture_scene):
    b = Bundle.load(capture_scene)
    for i, f in enumerate(b.frames):
        f['depth_cal'] = inline_cal(b, lut=[0, 0, 0] if i == 0 else [.1, .1, .1])
    got0, _, data = adapted(b, 0)
    got1, _, _ = adapted(b, 1)
    spaces = a.CoordinateSpaces(data)
    p = [[.4, .4]]
    q0 = native_to_tracking(p, 0, data, (80, 60))
    q1 = native_to_tracking(p, 1, data, (80, 60))
    assert np.max(np.abs(q0-q1)) > .1
    np.testing.assert_allclose(spaces.convert(q1, 'tracking', 'native_norm', 1), p, atol=1e-7)
    mx0, my0 = spaces.remap(0)
    mx1, my1 = spaces.remap(1)
    assert np.max(np.abs(mx0-mx1)) > 1
    assert np.max(np.abs(my0-my1)) > 1
    assert not np.array_equal(got0['source_xy'], got1['source_xy'])
    assert json.loads(str(got1['provenance']))['rectification'] == 'lut_rectified'


@pytest.mark.parametrize('field,value', [
    ('depth_intrinsics', [0]*9), ('depth_intrinsics_reference', [0, 120]),
    ('pixel_origin', 'corner'), ('registered_to_rgb', 'true'), ('version', True),
    ('depth_to_rgb_units', 'unknown'), ('depth_to_rgb_direction', 'rgb_to_depth'),
    ('depth_to_rgb', [float('nan')]*16)])
def test_invalid_inline_metadata_never_falls_back(capture_scene, field, value):
    b = Bundle.load(capture_scene)
    b.frames[0]['depth_cal'] = inline_cal(b)
    b.frames[0]['depth_cal'][field] = value
    with pytest.raises(ToolError, match='Unusable depth observation'):
        adapted(b)
    with pytest.raises(ToolError, match='Unusable depth observation'):
        b.depth_intrinsics(b.frames[0], (30, 40))


@pytest.mark.parametrize('lut,center', [([0, float('nan')], [60, 40]), ([0, -.9], [60, 40]), ([0, 0], [1])])
def test_invalid_inline_LUT_is_explicit(capture_scene, lut, center):
    b = Bundle.load(capture_scene)
    b.frames[0]['depth_cal'] = inline_cal(b, lut=lut)
    b.frames[0]['depth_cal']['distortion_center'] = center
    with pytest.raises(ToolError, match='Unusable (RGB|depth) observation'):
        adapted(b)


def test_pairing_ignores_callback_drop_labels_and_respects_gaps():
    samples = [dict(t=1., frame_id=10), dict(t=1.1, frame_id=11), dict(t=1.5, frame_id=15)]
    assert a.pair_depth(1., samples, .1)['frame_id'] == 10
    assert a.pair_depth(1.3, samples, .1) is None
    assert a.pair_depth(1.049, samples, .1)['frame_id'] == 10
    assert a.pair_depth(1.051, samples, .1)['frame_id'] == 11


@pytest.mark.parametrize('status,prefix_only', [('complete', False), ('interrupted', False), ('failed', True)])
def test_metadata_only_callback_round_trip_and_committed_prefix(capture_scene, tmp_path, status, prefix_only):
    root = tmp_path / 'recording'
    shutil.copytree(capture_scene, root)
    b = Bundle.load(root)
    original_rgb, original_depth = len([f for f in b.frames if 'seg' in f]), len(b.depth_samples())
    event = dict(id=b.frames[-1]['id']+1, callback_id=901, rgb_sync_state='nil_synchronized_data',
        depth_sync_state='flagged_drop', depth_drop_reason=2, depth_timestamp=1002., host_delivery_time=1002.1,
        rgb_dropped=True, depth_missing=True)
    rewrite_metadata(root, 'frames.jsonl', [*b.frames, event])
    manifest = json.loads((root / 'manifest.json').read_text())
    manifest.update(status=status, stop_reason='failed' if status == 'failed' else 'user')
    if prefix_only:
        manifest.update(committed_prefix_only=True, failure_reason_detail='payload backlog exceeded', disk_error='payload backlog exceeded')
    (root / 'manifest.json').write_text(json.dumps(manifest))
    if status != 'complete':
        # A complete-looking uncommitted row and a torn tail must both stay outside the hash prefix.
        with (root / 'frames.jsonl').open('ab') as f:
            f.write(b'{"id": 902, "callback_id": 902}\n{"id":')
    recovered = Bundle.load(root)
    assert recovered.frames[-1] == event
    assert len(recovered.depth_samples()) == original_depth
    report = recovered.verify()
    assert report['rgb_frames'] == original_rgb
    assert report['depth_frames'] == original_depth
    assert report['capture_observability']['metadata_only_callbacks'] == 1
    assert report['capture_observability']['depth_sync_state']['flagged_drop'] == 1
    assert not report['checksums']['mismatched']
    if status == 'failed':
        assert report['status'] == 'failed'
        assert not report['errors']
        assert any('payload backlog' in e for e in report['warnings'])
        assert not recovered.validate_for_handheld(report)


def test_observability_keeps_missing_drop_encoder_and_clock_states_distinct(capture_scene):
    b = Bundle.load(capture_scene)
    b.frames[0].update(rgb_sample_pts=1000., synchronized_rgb_timestamp=1000.03334, host_delivery_time=1000.06,
        motion_sample_timestamp=1000.003, motion_association_error_s=.003, rgb_sync_state='delivered',
        depth_sync_state='nil_synchronized_data', rgb_storage_state='encoder_rejected')
    b.frames[1].update(depth_sync_state='flagged_drop', depth_drop_reason=1, depth_timestamp=1000.1)
    r = b.verify()['capture_observability']
    assert r['rgb_sample_minus_sync_s']['median'] == pytest.approx(-.03334)
    assert r['host_delivery_minus_sample_pts_s']['median'] == pytest.approx(.06)
    assert r['motion_association_error_s']['max_abs'] == pytest.approx(.003)
    assert r['encoder_rejected'] == 1
    assert r['depth_sync_state']['nil_synchronized_data'] == 1
    assert r['depth_sync_state']['flagged_drop'] == 1


def test_old_derivation_cannot_overwrite_existing_ingest(capture_scene, tmp_path):
    from test_hh_adapter import context
    ctx = context(tmp_path, capture_scene.parent)
    st_ingest(ctx)
    path = tmp_path / 'hh/ingest.json'
    old = json.loads(path.read_text())
    old.pop('derivation_version')
    path.write_text(json.dumps(old))
    sentinel = (tmp_path / 'hh/camera.json').read_bytes()
    with pytest.raises(ToolError, match='new experiment/job destination'):
        st_ingest(ctx)
    assert (tmp_path / 'hh/camera.json').read_bytes() == sentinel




def test_corner_origin_K_scales_raw_before_half_pixel_translation():
    from scanforge_server.handheld.capture_calibration import scaled_K
    raw = np.array([[400., 0, 161.], [0, 420., 119.], [0, 0, 1.]])
    target = scaled_K(raw, [320, 240], [80, 60], 'top_left_pixel_corner')
    np.testing.assert_allclose(target, [[100, 0, 39.75], [0, 105, 29.25], [0, 0, 1]])
    legacy = scaled_K(raw, [320, 240], [80, 60])
    np.testing.assert_allclose(legacy[:2, 2]-target[:2, 2], [.125, .125])
    np.testing.assert_array_equal(raw, [[400, 0, 161], [0, 420, 119], [0, 0, 1]])


def test_common_ray_separate_corner_K_nonunit_references_and_nonzero_lenses(capture_scene):
    from scanforge_server.handheld import capture_calibration as c
    b = Bundle.load(capture_scene)
    f = b.frames[0]
    f['K'] = [480., 0, 320., 0, 490., 240., 0, 0, 1.]
    f['K_ref'] = [640, 480]
    f['K_pixel_origin'] = 'top_left_pixel_corner'
    f['K_pixel_origin_provenance'] = 'synthetic_explicit_corner_origin'
    cal = inline_cal(b, lut=[0., .02, .05])
    cal.update(version=2, source='AVCameraCalibrationData', pixel_origin='top_left_pixel_corner',
        depth_intrinsics=[240., 0, 165., 0, 245., 119., 0, 0, 1.], depth_intrinsics_reference=[320, 240],
        intrinsics_reference=[320, 240], distortion_center=[145., 105.])
    cal['extrinsics_3x4'] = [1, 0, 0, 200, 0, 1, 0, 0, 0, 0, 1, 0]
    f['depth_cal'] = cal
    cam, data = a.build_camera(b, Settings(hh_max_side=120, hh_track_side=80))
    # Exercise a different RGB lens, keeping each raw lens domain/center distinct.
    rgb_lens = c.lens_spec(dict(pixel_origin='top_left_pixel_corner', rectified=False,
        distortion_lut=[0., -.01, -.03], distortion_center=[301., 211.], intrinsics_reference=[640, 480]), [160, 120])
    data['frames']['0']['lens'] = dict(rgb_lens, source='synthetic_independent_RGB_lens')
    spaces = a.CoordinateSpaces(data)
    resolver = c.CalibrationResolver(b)
    resolved = resolver.depth(f, (40, 30))
    depth_lut = c.lut_from_spec(c.lens_spec(cal, (40, 30)))
    assert depth_lut.radius == pytest.approx(np.linalg.norm([175., 135.]))
    np.testing.assert_array_equal(depth_lut.center, [145, 105])  # raw center never shifted
    xyz = np.array([[.02, -.03, .6], [-.04, .02, .8]])
    p_depth = xyz @ resolved['K'].T
    p_depth = p_depth[:, :2]/p_depth[:, 2:]
    raw_depth = depth_lut.map_grid(p_depth, (40, 30))
    recovered = c.depth_rays(raw_depth, (40, 30), resolved)*xyz[:, 2:]
    np.testing.assert_allclose(recovered, xyz, atol=1e-11)
    K_rgb = np.asarray(cam['frames']['0']['K']).reshape(3, 3)
    p_rgb = xyz @ K_rgb.T
    p_rgb = p_rgb[:, :2]/p_rgb[:, 2:]
    raw_rgb = c.lut_from_spec(rgb_lens).map_grid(p_rgb, (160, 120))
    common_rgb = spaces.convert(raw_rgb, 'native', 'working', 0)
    projected_depth = recovered @ np.asarray(cam['K']).reshape(3, 3).T
    projected_depth = projected_depth[:, :2]/projected_depth[:, 2:]
    np.testing.assert_allclose(common_rgb, projected_depth, atol=1e-9)
    np.testing.assert_allclose(recovered[:, 2], xyz[:, 2], atol=1e-12)
    np.testing.assert_array_equal(cam['source']['depth']['depth_to_rgb'], np.eye(4).ravel())
    H = np.asarray(cam['frames']['0']['grid_relation']['H_depth_rectified_to_RGB_rectified']).reshape(3, 3)
    depth_at_rgb_size = (p_depth+.5)*np.array([4, 4])-.5
    pinhole = np.c_[depth_at_rgb_size, np.ones(2)] @ H.T
    np.testing.assert_allclose(pinhole[:, :2]/pinhole[:, 2:], p_rgb, atol=1e-9)
    assert cam['source']['depth']['verified'] is False


def test_recovered_failure_prefix_remains_ingestable(capture_scene, tmp_path):
    from test_hh_adapter import context
    ctx = context(tmp_path, capture_scene.parent)
    root = tmp_path / 'bundle/recording'
    manifest = json.loads((root / 'manifest.json').read_text())
    manifest.update(status='failed', stop_reason='failed', committed_prefix_only=True,
        failure_reason_detail='payload backlog exceeded', disk_error='payload backlog exceeded')
    (root / 'manifest.json').write_text(json.dumps(manifest))
    with (root / 'frames.jsonl').open('ab') as f:
        f.write(b'{"id":9999,"callback_id":9999}\n')
    st_ingest(ctx)
    report = json.loads((tmp_path / 'hh/ingest.json').read_text())
    assert report['verification']['status'] == 'failed'
    assert not report['verification']['errors']
    assert any('payload backlog' in warning for warning in report['warnings'])
    assert len(a.load_frame_table(tmp_path)['frames']) == len(Bundle.load(capture_scene).frames)


def test_failure_prefix_flag_never_bypasses_corrupt_committed_metadata(capture_scene, tmp_path):
    root = tmp_path / 'recording'
    shutil.copytree(capture_scene, root)
    manifest = json.loads((root / 'manifest.json').read_text())
    manifest.update(status='failed', stop_reason='failed', committed_prefix_only=True,
        failure_reason_detail='payload backlog exceeded')
    (root / 'manifest.json').write_text(json.dumps(manifest))
    p = root / 'frames.jsonl'
    p.write_bytes(p.read_bytes().replace(b'1000.0', b'1009.0', 1))
    report = Bundle.load(root).verify()
    assert any('Checksum mismatch' in error for error in report['errors'])


def test_plain_failed_status_remains_unusable(capture_scene):
    b = Bundle.load(capture_scene)
    b.manifest.update(status='failed', stop_reason='failed', failure_reason_detail='failure without prefix recovery')
    assert not b.recoverable_failure
    assert any('Recording failed' in error for error in b.verify()['errors'])


def test_reduced_cadence_only_borrows_lens_map_in_same_focus_group(capture_scene):
    b = Bundle.load(capture_scene)
    frame = b.frames[0]
    frame.update(focus_group=1, depth_cal=inline_cal(b, shift=4))
    resolver = CalibrationResolver(b)
    resolver.interval = 1 / 30
    row = dict(frame, t_rgb=frame["t_depth"] + 1/30, target_depth_fps=15)
    assert resolver.depth_for_rgb(row) is None
    cal, source = resolver.rgb_calibration(row)
    assert source == "nearby_same_focus_lens_only"
    assert cal["depth_intrinsics"] == frame["depth_cal"]["depth_intrinsics"]
    assert resolver.rgb_calibration(dict(row, focus_group=2))[1] == "first_calibration_fallback"
