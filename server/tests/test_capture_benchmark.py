import hashlib
import json
import shutil

import cv2
import numpy as np
import pytest

from scanforge_server.handheld import capture_benchmark as bench
from scanforge_server.handheld import adapter as a
from scanforge_server.handheld.bundle import Bundle
from scanforge_server.handheld.synthetic import SceneSpec, make_scene
from scanforge_server.pipeline.tools import ToolError
from test_hh_adapter import rewrite_metadata


@pytest.fixture(scope='module')
def benchmark_scene(tmp_path_factory):
    root = tmp_path_factory.mktemp('capture_benchmark')
    make_scene(root, SceneSpec(rgb_size=(160, 120), depth_size=(40, 30), fps=10,
        settle_s=.2, upright_s=.2, scan_s=.8, noise='none'))
    return root / 'recording'


def test_benchmark_original_RGB_actual_calibration_and_immutable_source(benchmark_scene, tmp_path):
    root = tmp_path / 'job/bundle/recording'
    shutil.copytree(benchmark_scene, root)
    rows = Bundle.load(root).frames
    # Depth timestamp belongs to a different RGB row; native rays must use that RGB K.
    rows[0]['t_depth'] = rows[1]['t_rgb']
    rows[0]['K'][2] += 16
    rows[1]['K'][2] -= 4
    rewrite_metadata(root, 'frames.jsonl', rows)
    before = bench._hashes(root)
    output = tmp_path / 'diagnostic'
    report = bench.benchmark_capture(root.parents[1], output, max_pairs=2, downsample_side=80, feature_budget=64)
    assert bench._hashes(root) == before == report['source_sha256']
    assert not (root.parents[1] / 'hh').exists()  # no ingest or tracking
    assert report['source_unchanged'] is True
    assert report['registration']
    first = report['observations']['0']
    assert first['arms']['native']['image_size'] == [160, 120]
    assert first['arms']['downsampled']['image_size'] == [80, 60]
    assert first['native_ray'] is None  # shifted sample is outside frame zero's pairing tolerance
    ray = report['observations']['1']['native_ray']
    assert ray['association']['rgb_frame_id'] == 1
    assert ray['K_depth'][2] == pytest.approx((rows[1]['K'][2] + .5)/4-.5)
    assert ray['depth_K_source'].startswith('timestamp_associated_rgb')
    originals = dict(a.decode_rgb(Bundle.load(root)))
    image = cv2.imread(str(output / first['native_file']))
    np.testing.assert_array_equal(image, originals[0])
    assert first['decoded_native_pixels_sha256'] == hashlib.sha256(image.tobytes()).hexdigest()
    assert json.loads((output / 'report.json').read_text())['benchmark_version'] == bench.BENCHMARK_VERSION
    assert report['verification']['cadence']['version'] == 'capture-cadence-v2'
    assert report['quality_by_phase']
    assert report['quality_post_verified_lock_scan'] == []  # no verified lock in this historical synthetic recording
    assert report['live_distance']['samples'] == 0  # absence is not a measured zero distance
    assert (output / 'spaces.json').is_file()


def test_refuses_existing_or_source_nested_output(benchmark_scene, tmp_path):
    output = tmp_path / 'exists'
    output.mkdir()
    sentinel = output / 'keep.txt'
    sentinel.write_text('keep')
    with pytest.raises(FileExistsError):
        bench.benchmark_capture(benchmark_scene, output)
    assert sentinel.read_text() == 'keep'
    with pytest.raises(ToolError, match='outside the source'):
        bench.benchmark_capture(benchmark_scene, benchmark_scene / 'do-not-create')
    assert not (benchmark_scene / 'do-not-create').exists()


def test_native_feature_consumer_has_no_1920_cap():
    size = [2048, 1536]
    data = dict(native=size, working=size, tracking=[640, 480], mirrored=False,
        lens=dict(values=None), frames={'0': dict(warp=np.eye(3).ravel().tolist())})
    spaces = a.CoordinateSpaces(data)
    image = np.random.default_rng(3).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    native = bench._features(image, {'id': 0}, spaces, None, 64)
    small = bench._features(image, {'id': 0}, spaces, 640, 64)
    assert native['image_size'] == size
    assert small['image_size'] == [640, 480]
    assert native['feature_count'] > 0
    assert small['feature_count'] > 0


def test_native_ray_uses_inline_K_and_never_applies_physical_extrinsic(benchmark_scene):
    b = Bundle.load(benchmark_scene)
    f = b.frames[0]
    c = dict(b.calibration, version=1, pixel_origin='top_left_pixel_centre', registered_to_rgb=True,
        depth_intrinsics=list(f['K']), depth_intrinsics_reference=f['K_ref'],
        depth_to_rgb=np.eye(4).ravel().tolist(), depth_to_rgb_units='m', depth_to_rgb_direction='depth_to_rgb')
    c['depth_intrinsics'][2] += 8
    c['extrinsics_3x4'] = [1, 0, 0, 200, 0, 1, 0, 0, 0, 0, 1, 0]
    f['depth_cal'] = c
    cam, data = a.build_camera(b)
    resolver = bench.calibration.CalibrationResolver(b)
    result = bench.native_ray_diagnostic(b, f, resolver.depth_for_rgb(f), cam, a.CoordinateSpaces(data), resolver)
    assert result['depth_K_source'] == 'depth_sample.depth_cal'
    assert result['K_depth'][2] == pytest.approx((c['depth_intrinsics'][2] + .5)/4-.5)
    assert result['lateral_approximation_mm']['median'] < 1e-3


def test_pair_gap_is_segment_boundary_without_registration(benchmark_scene, tmp_path):
    root = tmp_path / 'recording'
    shutil.copytree(benchmark_scene, root)
    rows = Bundle.load(root).frames
    for i, row in enumerate(rows):
        row['t_rgb'] = 1000. + i*.3
        row['t_depth'] = row['t_rgb'] + .001
    rewrite_metadata(root, 'frames.jsonl', rows)
    report = bench.benchmark_capture(root, tmp_path / 'out', max_pairs=2, downsample_side=80, feature_budget=64)
    assert not report['registration']
    assert len(report['segment_boundaries']) == 2
    assert not report['observations']


def test_benchmark_rejects_bad_inline_calibration_before_output(benchmark_scene, tmp_path):
    root = tmp_path / 'recording'
    shutil.copytree(benchmark_scene, root)
    rows = Bundle.load(root).frames
    rows[0]['depth_cal'] = {'version': 99}
    rewrite_metadata(root, 'frames.jsonl', rows)
    with pytest.raises(ToolError, match='Unusable depth observation'):
        bench.benchmark_capture(root, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_partial_benchmark_failure_has_explicit_report(benchmark_scene, tmp_path, monkeypatch):
    def fail_decode(*args, **kwargs):
        raise ToolError('synthetic decoder failure')
        yield  # generator-shaped boundary
    monkeypatch.setattr(bench.a, 'decode_rgb', fail_decode)
    with pytest.raises(ToolError, match='synthetic decoder failure'):
        bench.benchmark_capture(benchmark_scene, tmp_path / 'partial')
    report = json.loads((tmp_path / 'partial/report.json').read_text())
    assert report['status'] == 'failed_incomplete'
    assert report['source_integrity_verification'].startswith('not_completed')


def test_identical_resolution_arms_are_explicitly_labelled(benchmark_scene, tmp_path):
    report = bench.benchmark_capture(benchmark_scene, tmp_path / 'out', max_pairs=1, downsample_side=640, feature_budget=64)
    assert report['parameters']['resolution_comparison_state'].startswith('identical_image_grids')
    assert any('identical image grids' in warning for warning in report['warnings'])
