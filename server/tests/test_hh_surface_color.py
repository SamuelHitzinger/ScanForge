from pathlib import Path

import cv2
import numpy as np
import pytest
import trimesh

pytest.importorskip("open3d")
from scanforge_server.handheld.poses.surface_color import colour_surface


def scene(tmp_path, colour=(0, 0, 0), occluded=False, depth=True):
    for folder in ("rgb", "depth", "masks", "occluders", "unavailable"):
        (tmp_path / folder).mkdir(exist_ok=True)
    rgb = np.full((64, 64, 3), colour, np.uint8)
    for folder, im in {
        "rgb": rgb[..., ::-1], "depth": np.full((64, 64), 300 if depth else 0, np.uint16),
        "masks": np.full((64, 64), 255, np.uint8),
        "occluders": np.full((64, 64), 255 if occluded else 0, np.uint8),
        "unavailable": np.zeros((64, 64), np.uint8),
    }.items():
        cv2.imwrite(str(tmp_path / folder / "f_000000.png"), im)
    v = [[-.03, -.03, .3], [.03, -.03, .3], [.03, .03, .3], [-.03, .03, .3], [0, 0, .3]]
    mesh = trimesh.Trimesh(v, [[0, 4, 1], [1, 4, 2], [2, 4, 3], [3, 4, 0]], process=False)
    mesh.visual.vertex_colors = np.tile([200, 100, 50, 255], (5, 1))
    return mesh, {0: np.eye(4)}, np.array([[100., 0, 32], [0, 100, 32], [0, 0, 1]])


def test_black_is_observed_colour_and_geometry_is_unchanged(tmp_path):
    mesh, poses, K = scene(tmp_path)
    result, report = colour_surface(mesh, tmp_path, poses, K)
    assert report["observed_vertices"] >= 1
    np.testing.assert_array_equal(result.visual.vertex_colors[4, :3], [0, 0, 0])
    np.testing.assert_array_equal(mesh.visual.vertex_colors[4, :3], [200, 100, 50])
    np.testing.assert_array_equal(result.vertices, mesh.vertices)
    np.testing.assert_array_equal(result.faces, mesh.faces)


@pytest.mark.parametrize("kind", ["occluder", "no_depth", "unavailable", "wrong_depth"])
def test_unknown_and_occluders_preserve_previous_colour(tmp_path, kind):
    mesh, poses, K = scene(tmp_path, colour=(250, 0, 0), occluded=kind == "occluder", depth=kind != "no_depth")
    if kind in ("unavailable", "wrong_depth"):
        folder, value = ("unavailable", 255) if kind == "unavailable" else ("depth", 400)
        cv2.imwrite(str(tmp_path / folder / "f_000000.png"), np.full((64, 64), value, np.uint16))
    result, report = colour_surface(mesh, tmp_path, poses, K)
    assert report["observed_vertices"] == 0
    np.testing.assert_array_equal(result.visual.vertex_colors, mesh.visual.vertex_colors)


def test_self_occluded_surface_does_not_receive_front_colour(tmp_path):
    mesh, poses, K = scene(tmp_path, colour=(255, 0, 0))
    rear = mesh.copy()
    rear.apply_translation([0, 0, .003])  # inside depth tolerance, but behind front mesh
    combined = trimesh.util.concatenate([mesh, rear])
    result, report = colour_surface(combined, tmp_path, poses, K)
    np.testing.assert_array_equal(result.visual.vertex_colors[4, :3], [255, 0, 0])
    np.testing.assert_array_equal(result.visual.vertex_colors[9, :3], [200, 100, 50])


def test_colour_is_rigid_gauge_invariant(tmp_path):
    mesh, poses, K = scene(tmp_path, colour=(20, 40, 80))
    expected, _ = colour_surface(mesh, tmp_path, poses, K)
    G = trimesh.transformations.rotation_matrix(.7, [1, 2, 3])
    G[:3, 3] = [.2, -.1, .4]
    shifted = mesh.copy()
    shifted.apply_transform(G)
    actual, _ = colour_surface(shifted, tmp_path, {0: np.linalg.inv(G)}, K)
    np.testing.assert_array_equal(expected.visual.vertex_colors[4], actual.visual.vertex_colors[4])


def test_high_resolution_colour_requires_matching_rectified_intrinsics(tmp_path):
    mesh, poses, K = scene(tmp_path, colour=(20, 180, 40))
    high = tmp_path / "high"
    high.mkdir()
    cv2.imwrite(str(high / "f_000000.jpg"), np.full((128, 128, 3), [40, 180, 20], np.uint8))
    decoded = cv2.imread(str(high / "f_000000.jpg"))
    cv2.imwrite(str(tmp_path / "rgb/f_000000.png"), cv2.resize(decoded, (64, 64), interpolation=cv2.INTER_AREA))
    Kh = np.array([[2, 0, .5], [0, 2, .5], [0, 0, 1]]) @ K
    result, report = colour_surface(mesh, tmp_path, poses, K, rgb_directory=high, rgb_intrinsics=Kh)
    np.testing.assert_allclose(result.visual.vertex_colors[4, :3], [20, 180, 40], atol=3)
    assert 'f_000000.jpg' in report['high_resolution_rgb_sha256']
    with pytest.raises(ValueError, match="rectified camera"):
        colour_surface(mesh, tmp_path, poses, K, rgb_directory=high, rgb_intrinsics=K)
    cv2.imwrite(str(high / "f_000000.jpg"), np.full((128, 128, 3), [240, 0, 0], np.uint8))
    with pytest.raises(ValueError, match="content does not match"):
        colour_surface(mesh, tmp_path, poses, K, rgb_directory=high, rgb_intrinsics=Kh)
