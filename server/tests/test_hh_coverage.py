import numpy as np
import pytest

from scanforge_server.handheld.coarse_model import Sample
from scanforge_server.handheld.coverage import build_coverage, classify_holes


def top_view(label=1):
    # Camera above +Y, looking down at the cube's top y=.05.
    T = np.eye(4)
    T[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    T[:3, 3] = [0, 0, .3]
    K = np.array([[100., 0, 31.5], [0, 100., 31.5], [0, 0, 1]])
    z = np.full((64, 64), .25)
    labels = np.zeros((64, 64), np.uint8)
    labels[12:52, 12:52] = label
    return Sample(0, 0., labels, z, np.ones_like(z, bool), K, T)


def test_one_hemisphere_leaves_unknown_bottom_and_suggests_it():
    report, grid = build_coverage([top_view()], [[-.05]*3, [.05]*3], voxel_size=.01)
    assert report['unknown_shell_fraction'] > .3
    assert 'show the bottom' in [s['prompt'] for s in report['suggestions']]
    assert np.all(grid['state'][:, 0, :] == 0)
    assert np.any(grid['state'] == 2)


@pytest.mark.parametrize('label', [2, 3])
def test_occluder_and_uncertain_never_carve(label):
    report, grid = build_coverage([top_view(label)], [[-.05]*3, [.05]*3], voxel_size=.01)
    assert np.all(grid['state'] == 0)
    assert report['unknown_shell_fraction'] == 1.


def test_invalid_depth_never_carves():
    sample = top_view()
    sample.valid[:] = False
    _, grid = build_coverage([sample], [[-.05]*3, [.05]*3], voxel_size=.01)
    assert np.all(grid['state'] == 0)


def test_holes_distinguish_occluder_evidence_from_never_shown():
    s = top_view(2)
    s.depth[:] = .20  # hand in front of expected top surface
    result = classify_holes(np.array([[0, .05, 0], [1, -.05, 0]]), [s])
    assert result[0]['classification'] == 'covered_by_fingers_or_occluder'
    assert result[1]['classification'] == 'never_shown'


def test_direction_bins_match_phone_equal_area_bands():
    from scanforge_server.handheld.coverage import direction_bin, direction_guidance
    assert direction_bin([0, -1, 0]) // 8 == 0
    assert direction_bin([0, 1, 0]) // 8 == 3
    assert direction_bin([0, 0, -1]) == 20
    counts = [3] * 32
    counts[:8] = [0] * 8
    assert direction_guidance(counts)[0]['prompt'] == 'show the bottom'


def test_coverage_cli_function_writes_voxel_report(tmp_path):
    from test_hh_consistency import textured_job
    from scanforge_server.handheld.coverage import run_coverage
    job = textured_job(tmp_path)
    report = run_coverage(job, export_voxels=True)
    assert set(report['used_frames']) == set(range(0, 30, 5))
    assert (job / 'hh/coverage/report.json').exists()
    with np.load(job / 'hh/coverage/voxels.npz', allow_pickle=False) as data:
        assert data['state'].shape == tuple(report['shape'])


@pytest.mark.parametrize('mismatch', [None, 'component', 'pose_revision', 'object_frame'])
def test_internal_depth_scale_requires_matching_estimate_gauge(tmp_path, mismatch):
    from test_hh_consistency import measured_job
    from scanforge_server.handheld import record
    from scanforge_server.handheld.coverage import estimate_scale
    from scanforge_server.handheld.poses.contract import resolve_selected, write_revision, write_selected
    from scanforge_server.handheld.provenance import atomic_json, sha256

    job = measured_job(tmp_path)
    poses = resolve_selected(job / 'poses')
    poses.units, poses.scale_status = 'model', 'similarity'
    poses.components[0].units = 'model'
    poses.components[0].scale = dict(status='similarity', provisional_meters_per_unit=None, uncertainty=None)
    write_revision(poses, job / 'poses', input_fingerprint={'fixture': 'uncalibrated'},
                   model_revisions={}, code_version='test')
    write_selected(job / 'poses', 'colmap_masked', poses.revision, 0)
    report = record.read_json(job / 'output/report.json')
    report.update(pose_revision=poses.revision, meters_per_unit=None, scaled=False,
                  scale=dict(component=0, pose_revision=poses.revision, object_frame='object/0',
                             scale_status='unscaled', uncalibrated_estimate=dict(
                                 meters_per_unit=.0013, uncertainty=.000006)))
    if mismatch:
        report['scale'][mismatch] = 1 if mismatch == 'component' else 'another-gauge'
    atomic_json(job / 'output/report.json', report)
    revision = record.snapshot_estimate(job)['revision']
    before = sha256(job / 'output/report.json')
    if mismatch:
        with pytest.raises(ValueError, match='scale.*gauge'):
            estimate_scale(job, revision)
    else:
        assert estimate_scale(job, revision) == dict(meters_per_unit=.0013, uncertainty=.000006)
    assert sha256(job / 'output/report.json') == before  # Internal use never certifies the export.
