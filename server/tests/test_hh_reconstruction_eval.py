"""Deterministic, CPU-only evaluator invariants; no saved capture is required."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scanforge_server.handheld.poses import reconstruction_eval as ev


K = np.array([[40., 0, 32], [0, 40., 32], [0, 0, 1]])
SHAPE = (65, 65)
IDENTITY = np.eye(4)


def square(half=.25, z=1.):
    return np.array([[-half, -half, z], [half, -half, z],
                     [half, half, z], [-half, half, z]]), np.array([[0, 1, 2], [0, 2, 3]])


def render(vertices=None, faces=None, T=IDENTITY, **kw):
    if vertices is None:
        vertices, faces = square()
    return ev.rasterize_mesh(vertices, faces, K, T, SHAPE, **kw)


def score(z, **kw):
    reference = np.zeros(SHAPE, bool)
    reference[22:43, 22:43] = True
    return ev.score_view(z, reference, np.ones(SHAPE), near_m=.1, far_m=2., **kw)


def test_exact_shape_fills_triangle_interiors_not_only_vertices():
    z = render()
    assert np.isfinite(z).sum() == 21 * 21
    assert z[32, 32] == pytest.approx(1)
    metrics, _ = score(z)
    assert metrics['silhouette_iou'] == metrics['silhouette_coverage'] == 1
    assert metrics['silhouette_overshoot_fraction'] == 0
    assert metrics['depth_mae_mm'] == pytest.approx(0, abs=1e-10)
    assert metrics['depth_inlier_coverage'] == 1


def test_bloated_shape_has_coverage_but_pays_for_overshoot():
    metrics, _ = score(render(*square(.4)))
    assert metrics['silhouette_coverage'] == 1
    assert metrics['silhouette_overshoot_fraction'] > .5
    assert metrics['silhouette_iou'] < .5


def test_hole_and_empty_model_cannot_win_on_shrinkage():
    vertices, faces = square()
    metrics, _ = score(render(vertices, faces[:1]))
    assert metrics['silhouette_overshoot_fraction'] == 0
    assert 0 < metrics['silhouette_coverage'] < .6
    assert metrics['depth_inlier_coverage'] < .6
    empty, _ = score(render(vertices, faces[:0]))
    assert empty['silhouette_iou'] == empty['silhouette_coverage'] == 0
    assert empty['depth_inlier_coverage'] == empty['depth_coverage'] == 0
    assert empty['depth_mae_mm'] is None
    assert ev.mesh_diagnostics(np.empty((0, 3)), np.empty((0, 3), int))['largest_component_area_fraction'] == 0


def test_true_aperture_hole_is_missing_reference_surface():
    outer, _ = square()
    inner, _ = square(.1)
    vertices = np.concatenate([outer, inner])
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([[i, j, j + 4], [i, j + 4, i + 4]])
    z = render(vertices, faces)
    assert not np.isfinite(z[32, 32])
    assert np.isfinite(z[23, 32])
    metrics, _ = score(z)
    assert metrics['silhouette_overshoot_fraction'] == 0
    assert 0 < metrics['silhouette_coverage'] < 1
    assert 0 < metrics['depth_inlier_coverage'] < 1
    topology = ev.mesh_diagnostics(vertices, faces)
    assert topology['edge_connected_components'] == 1
    assert topology['boundary_edges'] == 8


@pytest.mark.parametrize('key', ['occluder', 'unavailable', 'unknown'])
def test_exclusions_never_become_background_or_depth_evidence(key):
    z = render(*square(.4))
    reference = np.isfinite(render())
    exclusion = np.isfinite(z) & ~reference
    exclusion[22:30, 22:43] = True  # also exclude part of reference
    metrics, regions = score(z, **{key: exclusion})
    assert metrics['silhouette_iou'] == metrics['silhouette_coverage'] == 1
    assert metrics['overshoot_pixels'] == 0
    assert not (regions['trustworthy'] & exclusion).any()
    # Behind an occluder, even a missing model surface is unobserved, not a hole.
    z[exclusion] = np.inf
    same, _ = score(z, **{key: exclusion})
    assert same['silhouette_iou'] == 1


def test_depth_fit_is_interior_only_and_missing_pixels_still_count():
    z = render()
    z[22:24, 22:43] = .4  # erroneous silhouette edge is outside eroded interior
    metrics, _ = score(z)
    assert metrics['depth_mae_mm'] == pytest.approx(0, abs=1e-10)
    z[28:37, 28:37] = np.inf
    metrics, _ = score(z)
    assert metrics['depth_mae_mm'] == pytest.approx(0, abs=1e-10)
    assert metrics['depth_inlier_coverage'] < .8
    z[30:35, 30:35] = 1.03
    metrics, _ = score(z)
    assert metrics['depth_mae_mm'] > 0
    assert metrics['depth_inlier_pixels'] < metrics['depth_overlap_pixels']


def test_depth_discontinuity_and_invalid_neighbour_are_untrustworthy():
    z = render()
    obj = np.isfinite(z)
    obs = np.ones(SHAPE)
    obs[32, 32] = 0
    obs[28, 28] = 1.2
    _, regions = ev.score_view(z, obj, obs, far_m=2.)
    assert not regions['trustworthy'][31:34, 31:34].any()
    assert not regions['trustworthy'][27:30, 27:30].any()


def test_zbuffer_selects_nearest_triangle_and_uses_reciprocal_depth():
    a, f = square()
    b = a * 2
    vertices = np.concatenate([b, a])
    faces = np.concatenate([f, f + 4])
    z = render(vertices, faces, max_chunk_pixels=7)
    assert np.array_equal(z, render())
    # Vertices project to (22,22), (42,22), (22,42); pixel (27,27) has .5,.25,.25 screen barycentrics.
    triangle = np.array([[-.25, -.25, 1.], [.5, -.5, 2.], [-1., 1., 4.]])
    z = render(triangle, np.array([[0, 1, 2]]))
    assert z[27, 27] == pytest.approx(1 / (.5 / 1 + .25 / 2 + .25 / 4))


def test_gauge_fixed_but_consistent_rigid_coordinate_change_is_invariant():
    v, f = square()
    theta = .4
    G = np.array([[np.cos(theta), -np.sin(theta), 0, .1],
                  [np.sin(theta), np.cos(theta), 0, -.07], [0, 0, 1, .03], [0, 0, 0, 1]])
    moved = v @ G[:3, :3].T + G[:3, 3]
    z = render(moved, f, np.linalg.inv(G))
    assert np.allclose(z, render())
    wrong, _ = score(render(moved, f))
    assert wrong['silhouette_iou'] < .8  # no silent gauge alignment


def test_near_plane_clipping_and_behind_camera():
    v, f = square(z=-1)
    assert not np.isfinite(render(v, f)).any()
    triangle = np.array([[-.1, -.1, -.1], [.1, -.1, .2], [0, .1, .2]])
    z = render(triangle, [[0, 1, 2]], near=.05, max_chunk_pixels=19)
    assert np.isfinite(z).any()
    assert z[np.isfinite(z)].min() >= .05 - 1e-10


def test_temporal_split_indices_are_not_compressed_after_pose_filtering():
    ids = list(range(100, 180))
    valid = [x for x in ids if x % 3]
    split = ev.temporal_split(ids, valid, block_size=16, max_eval=5)
    expected = [x for i, x in enumerate(ids) if i // 16 % 2 and x in valid]
    assert split['heldout_frame_ids'] == expected
    assert len(split['eval_frame_ids']) == 5
    assert split['eval_frame_ids'][0] == expected[0]
    assert split['eval_frame_ids'][-1] == expected[-1]
    assert set(split['train_frame_ids']).isdisjoint(expected)
    assert sorted(split['train_frame_ids'] + expected) == valid
    assert split == ev.temporal_split(ids, valid, block_size=16, max_eval=5)
    with pytest.raises(ValueError):
        ev.temporal_split([2, 1])


def test_topology_welds_texture_seams_and_reports_fragmentation():
    vertices, faces = square()
    seam_vertices = vertices[faces].reshape(-1, 3)
    seam_faces = np.arange(6).reshape(-1, 3)
    d = ev.mesh_diagnostics(seam_vertices, seam_faces)
    assert d['vertices_welded'] == 4
    assert d['edge_connected_components'] == 1
    assert d['boundary_edges'] == 4
    assert d['surface_area_m2'] == pytest.approx(.25)
    v = np.concatenate([vertices, vertices + [2, 0, 0]])
    f = np.concatenate([faces, faces + 4])
    d = ev.mesh_diagnostics(v, f)
    assert d['edge_connected_components'] == 2
    assert d['largest_component_area_fraction'] == .5


def make_capture(tmp_path):
    route = tmp_path / 'route'
    (route / 'output').mkdir(parents=True)
    sequence = route / 'input/0'
    sequence.mkdir(parents=True)
    ids = list(range(4))
    manifest = {'intrinsics': {'K': K.flatten().tolist()}, 'components': [{'id': 0, 'frame_ids': ids}]}
    result = {'units': 'm', 'components': [{'id': 0, 'frames': [
        {'id': fid, 'valid': True, 'T_CO': IDENTITY.flatten().tolist()} for fid in ids]}]}
    (route / 'input/manifest.json').write_text(json.dumps(manifest))
    (route / 'output/result.json').write_text(json.dumps(result))
    reference = np.isfinite(render())
    for kind in ['rgb', 'depth', 'masks', 'occluders', 'unavailable']:
        (sequence / kind).mkdir(parents=True)
        for fid in ids:
            image = np.zeros(SHAPE, np.uint8)
            if kind == 'depth':
                image = np.full(SHAPE, 1000, np.uint16)
            elif kind == 'masks':
                image[reference] = 255
            elif kind == 'rgb':
                image = np.full((*SHAPE, 3), 120, np.uint8)
            assert cv2.imwrite(str(sequence / kind / f'f_{fid:06d}.png'), image)
    import trimesh
    vertices, faces = square()
    mesh = tmp_path / 'mesh.ply'
    trimesh.Trimesh(vertices, faces, process=False).export(mesh)
    return route, mesh


def test_offline_report_split_contact_sheet_and_provenance(tmp_path):
    route, mesh = make_capture(tmp_path)
    out = tmp_path / 'report'
    report = ev.run_evaluation(route, {'exact': mesh}, out, block_size=1)
    assert report['meshes']['exact']['views_evaluated'] == 2
    assert report['meshes']['exact']['summary']['silhouette_iou'] == 1
    assert cv2.imread(str(out / 'overlays.png')).shape[0] > SHAPE[0]
    assert 'No ground truth' in report['limitations'][0]
    persisted = json.loads((out / 'report.json').read_text())
    assert persisted['split']['eval_frame_ids'] == [1, 3]
    reused = ev.run_evaluation(route, {'exact': mesh}, tmp_path / 'again', split_file=out / 'split.json')
    assert reused['split'] == report['split']
    manifest = route / 'input/manifest.json'
    manifest.write_text(manifest.read_text() + '\n')
    with pytest.raises(ValueError, match='provenance'):
        ev.run_evaluation(route, {'exact': mesh}, tmp_path / 'bad', split_file=out / 'split.json')
    with pytest.raises(ValueError, match='outside source'):
        ev.run_evaluation(route, {'exact': mesh}, route / 'overwrite', block_size=1)


def test_missing_exclusions_fail_closed(tmp_path):
    route, _ = make_capture(tmp_path)
    (route / 'input/0/unavailable/f_000001.png').unlink()
    with pytest.raises(ValueError, match='missing unavailable'):
        ev.load_view(ev.load_capture(route), 1)


def test_surface_in_front_of_measured_hand_is_an_error_not_an_exclusion():
    shape = (12, 12)
    obj = np.zeros(shape, bool)
    obj[2:6, 2:6] = True
    hand = np.zeros(shape, bool)
    hand[7:10, 7:10] = True
    z = np.full(shape, np.inf)
    z[obj] = .3
    z[hand] = .2
    depth = np.full(shape, .3)
    m, _ = ev.score_view(z, obj, depth, occluder=hand, erode_px=1)
    assert m['occluder_violation_pixels'] == 9
    assert m['overshoot_pixels'] == 9
    assert m['silhouette_iou'] == pytest.approx(16 / 25)
    z[hand] = .4  # surface behind the hand is genuinely hidden
    m, _ = ev.score_view(z, obj, depth, occluder=hand, erode_px=1)
    assert m['occluder_violation_pixels'] == 0 and m['silhouette_iou'] == 1
    z[hand], depth[hand] = .2, 0  # absent depth says nothing
    m, _ = ev.score_view(z, obj, depth, occluder=hand, erode_px=1)
    assert m['occluder_violation_pixels'] == 0
