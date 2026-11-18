import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.coverage.research.rgbd_pose_graph import PoseLink, optimize_pose_graph
from scripts.coverage.research.rgbd_patch_alignment import align_plane_patches, plane_homographies
from scripts.coverage.research.rgbd_window import WindowConfig, optimize_window
from scripts.coverage.research.uncertain_surface_map import SurfaceMapTolerance, UncertainSurfaceMap


def test_joint_metric_fit_improves_perturbed_cameras_and_landmarks_with_outliers():
    rng = np.random.default_rng(12)
    K = np.array([[430, 0, 319.5], [0, 430, 239.5], [0, 0, 1]])
    points = rng.uniform([-.055, -.045, .22], [.06, .05, .32], (100, 3))
    poses = np.repeat(np.eye(4)[None], 5, axis=0)
    angles = np.deg2rad([0, -5, -10, -15, -20])
    poses[:, :3, :3] = Rotation.from_rotvec(np.c_[angles * 0, angles, angles * 0]).as_matrix()
    poses[:, :3, 3] = np.c_[np.arange(5) * .012, np.arange(5) * .002, np.arange(5) * .003]
    camera_indices, point_indices = np.indices((len(poses), len(points))).reshape(2, -1)
    camera = np.einsum("nij,nj->ni", poses[camera_indices, :3, :3], points[point_indices])
    camera += poses[camera_indices, :3, 3]
    projected = camera @ K.T
    uv = projected[:, :2] / projected[:, 2:]
    depth = camera[:, 2] + rng.normal(0, .0015, len(camera))
    depth[::7] = np.nan
    depth[21::29] += .04
    uv += rng.normal(0, .14, uv.shape)
    uv[12::73] += 18
    guess = poses.copy()
    guess[1:, :3, :3] = Rotation.from_rotvec(rng.normal(0, .025, (4, 3))).as_matrix() @ poses[1:, :3, :3]
    guess[1:, :3, 3] += rng.normal(0, .008, (4, 3))
    guess_points = points + rng.normal(0, .009, points.shape)
    fit = optimize_window(guess, guess_points, camera_indices, point_indices, uv, depth, K,
                          config=WindowConfig(max_iterations=18))
    np.testing.assert_array_equal(fit.poses[0], guess[0])
    assert fit.stats["cost_final"] < fit.stats["cost_initial"] / 5
    assert fit.stats["pixel_median"] < .5
    assert np.median(np.linalg.norm(fit.landmarks - points, axis=1)) < .002
    assert np.max(np.linalg.norm(fit.poses[:, :3, 3] - poses[:, :3, 3], axis=1)) < .003
    rotations = Rotation.from_matrix(fit.poses[:, :3, :3] @ poses[:, :3, :3].transpose(0, 2, 1))
    assert np.max(np.rad2deg(rotations.magnitude())) < .6


def test_rgb_only_without_metric_anchor_is_rejected():
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    points = np.array([[0, 0, .2]])
    with pytest.raises(ValueError, match="metric constraints"):
        optimize_window(poses, points, [0, 1], [0, 0], [[0, 0], [0, 0]], [np.nan, np.nan], np.eye(3))


def test_joint_fit_rejects_camera_disconnected_from_fixed_gauge():
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    points = np.array([[0, 0, .2], [0, 0, .3]])
    with pytest.raises(ValueError, match="disconnected"):
        optimize_window(poses, points, [0, 1], [0, 1], [[0, 0], [0, 0]], [.2, .3], np.eye(3))


def test_depth_sigma_is_measurement_specific():
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    points = np.array([[0, 0, .2]])
    fit = optimize_window(poses, points, [0, 1], [0, 0], [[0, 0], [0, 0]], [.25, .20], np.eye(3),
                          fixed_cameras=(0, 1), depth_sigma_m=[.002, .5])
    assert fit.landmarks[0, 2] == pytest.approx(.25, abs=.001)


def test_rgb_only_scale_prior_does_not_pin_target_rotation():
    rng = np.random.default_rng(23)
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, :3, :3] = Rotation.from_euler("y", [[0.], [-.04], [-.1], [-.17]]).as_matrix()
    poses[:, :3, 3] = [[0., 0., 0.], [.012, 0, 0], [.027, .002, .004], [.053, .007, .01]]
    xyz = rng.uniform([-.06, -.04, .23], [.04, .07, .35], (35, 3))
    cams, ids = np.indices((len(poses), len(xyz))).reshape(2, -1)
    pixels = np.einsum("nij,nj->ni", poses[cams, :3, :3], xyz[ids]) + poses[cams, :3, 3]
    K = np.array([[425, 0, 320], [0, 425, 240], [0, 0, 1]])
    pixels = pixels @ K.T
    pixels = pixels[:, :2] / pixels[:, 2:]
    guess = poses.copy()
    guess[:, :3, 3] *= .75
    guess[-1, :3, :3] = Rotation.from_rotvec([-.01, .035, .01]).as_matrix() @ guess[-1, :3, :3]
    separation = float(np.linalg.norm(poses[-1, :3, 3]))
    fit = optimize_window(guess, xyz * .75, cams, ids, pixels, np.full(len(cams), np.nan), K,
                          baseline_prior=(0, 3, separation), config=WindowConfig(max_iterations=24))
    assert np.linalg.norm(fit.poses[-1, :3, 3]) == pytest.approx(separation, abs=.0001)
    np.testing.assert_allclose(fit.poses[-1, :3, :3], poses[-1, :3, :3], atol=.002)


def test_metric_pose_graph_spreads_revisit_correction_back_in_time():
    steps = 12
    ref = np.repeat(np.eye(4)[None], steps, axis=0)
    angle = np.linspace(0, 2 * np.pi, steps)
    ref[:, :3, :3] = Rotation.from_euler("y", angle[:, None]).as_matrix()
    centres = np.c_[.18 * np.sin(angle), np.zeros(steps), .18 * (np.cos(angle) - 1)]
    ref[:, :3, 3] = -np.einsum("nij,nj->ni", ref[:, :3, :3], centres)
    guess = ref.copy()
    guess[:, :3, :3] = Rotation.from_euler("y", np.linspace(0, .35, steps)[:, None]).as_matrix() @ guess[:, :3, :3]
    drifted = centres + np.linspace(0, .055, steps)[:, None] * [[1, .4, -.1]]
    guess[:, :3, 3] = -np.einsum("nij,nj->ni", guess[:, :3, :3], drifted)
    links = [PoseLink(i, i + 1, guess[i + 1] @ np.linalg.inv(guess[i]), .041, .013)
             for i in range(steps - 1)]
    links.append(PoseLink(0, steps - 1, ref[-1] @ np.linalg.inv(ref[0]), .012, .004))
    corrected, stats = optimize_pose_graph(guess, links)
    np.testing.assert_array_equal(corrected[0], guess[0])
    assert stats["accepted"]
    assert np.linalg.norm(np.linalg.inv(corrected[-1])[:3, 3] - centres[-1]) < .005
    assert not np.allclose(corrected[steps // 2], guess[steps // 2])


def test_plane_warp_matches_metric_reprojection_and_can_correct_brightness_and_shift():
    K = np.array([[160., 0, 64.], [0, 155., 56.], [0, 0, 1.]])
    uv = np.array([[54., 50.], [70., 65.], [82., 43.]])
    points = .27 * (np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T)
    normals = np.tile([0, 0, 1.], (len(uv), 1))
    relative = np.eye(4)
    relative[:3, :3] = Rotation.from_rotvec([.02, -.04, .14]).as_matrix()
    relative[:3, 3] = [.012, -.008, .004]
    H = plane_homographies(K, K, relative, points, normals)
    reprojection = (points @ relative[:3, :3].T + relative[:3, 3]) @ K.T
    expected_px = reprojection[:, :2] / reprojection[:, 2:]
    homogeneous = np.einsum("nij,nj->ni", H, np.c_[uv, np.ones(len(uv))])
    np.testing.assert_allclose(homogeneous[:, :2] / homogeneous[:, 2:], expected_px)
    rng = np.random.default_rng(19)
    original = cv2.GaussianBlur(rng.normal(110, 27, (112, 128)).astype(np.float32), (3, 3), .6)
    warped = cv2.warpPerspective(original, H[0], (128, 112)) * 1.15 + 6.
    predicted = relative.copy()
    predicted[:3, 3] += [.0025, -.001, 0]
    ids, refined = align_plane_patches(original, warped, uv, K, K, predicted, points, normals)
    assert len(ids) == len(uv)
    np.testing.assert_allclose(refined, expected_px, atol=.35)


def test_uncertain_surface_map_separates_parallel_layers_and_pauses_ambiguous_query():
    map_ = UncertainSurfaceMap()
    points = np.array([[.005, .005, .003], [.005, .005, .009]])
    normals = np.array([[0., 0., 1.], [0., 0., 1.]])
    map_.add(points, normals, np.array([.005, .005, .30]))
    assert map_.count == 2
    assert map_.at(points, normals).tolist() == [1, 1]
    assert map_.at(points.mean(axis=0, keepdims=True), normals[:1]).tolist() == [0]
    map_.add(points[:1] + .2, normals[:1], np.array([0., 0., 1.]), tracking=False)
    assert map_.count == 2
    assert map_.confidence_pauses == 1


def test_view_separation_debits_each_observation_uncertainty():
    map_ = UncertainSurfaceMap()
    point, normal = np.zeros((1, 3)), np.array([[0., 0., 1.]])
    for angle in (0, 35, 43):
        a = np.deg2rad(angle)
        map_.add(point, normal, .30 * np.array([np.sin(a), 0., np.cos(a)]), view_uncertainty_deg=8)
        assert map_.at(point, normal)[0] == (2 if angle == 43 else 1)


def test_green_can_require_support_on_multiple_frames_for_each_direction():
    map_ = UncertainSurfaceMap(SurfaceMapTolerance(minimum_support_per_green_direction=2))
    point, normal = np.zeros((1, 3)), np.array([[0., 0., 1.]])
    for exposure in range(2):
        for angles in (-54, 0, 54):
            a = np.deg2rad(angles)
            map_.add(np.repeat(point, 10, axis=0), np.repeat(normal, 10, axis=0),
                     .25 * np.array([np.sin(a), 0., np.cos(a)]), view_uncertainty_deg=8)
        assert map_.at(point, normal)[0] == (2 if exposure == 0 else 3)


def test_reservoir_keeps_same_camera_candidates_under_stricter_directional_margin():
    config = SurfaceMapTolerance(direction_reservoir_slots=4)
    moderate, strict = UncertainSurfaceMap(config), UncertainSurfaceMap(config)
    point, normal = np.zeros((1, 3)), np.array([[0., 0., 1.]])
    for theta, phi in [(0, 0), (25, 10), (46, 10), (55, 90), (38, 215), (47, 260), (50, 310), (16, 220)]:
        a, b = np.deg2rad([theta, phi])
        eye = .25 * np.array([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)])
        moderate.add(point, normal, eye, view_uncertainty_deg=6)
        strict.add(point, normal, eye, view_uncertainty_deg=11)
        np.testing.assert_array_equal(moderate.centres[0], strict.centres[0])
        assert moderate.at(point, normal)[0] >= strict.at(point, normal)[0]
