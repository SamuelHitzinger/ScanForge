"""COLMAP input geometry and reciprocal tracks, without running COLMAP."""

import cv2
import numpy as np
import pytest

from scanforge_server.handheld.recon import mvs as M
from scanforge_server.handheld.recon.sfm import SfmResult
from scanforge_server.pipeline.colmap_model import read_model


class OddSizedObservations:
    revision = "geometry-test"

    def __init__(self):
        yy, xx = np.indices((37, 53))
        self.rgb = np.stack((xx + 10, yy + 20, (xx + yy) % 100 + 50), axis=-1).astype(np.uint8)
        self.K = np.array([[81.0, 0, 25.1], [0, 77.0, 17.4], [0, 0, 1]])
        self.label = np.zeros((37, 53), np.uint8)
        self.label[3:34, 5:46] = 1
        self.label[(self.label == 1) & ((xx + 2 * yy) % 5 == 0)] = 2

    def image(self, fid):
        return self.rgb.copy(), self.K.copy()

    def labels(self, fid, size):
        assert size == (53, 37)
        return self.label.copy()


def resize_transform(source, target):
    # Map pixel centres by moving their origins to the image corner, scaling,
    # then moving the origin back to the first pixel centre.
    to_corner = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
    scale = np.diag([target[0] / source[0], target[1] / source[1], 1])
    return np.linalg.inv(to_corner) @ scale @ to_corner


def projected(K, T, points):
    camera = points @ T[:3, :3].T + T[:3, 3]
    pixels = camera @ K.T
    return pixels[:, :2] / pixels[:, 2:]


def geometric_sfm(obs, size):
    poses = {2: np.eye(4), 7: np.eye(4)}
    poses[7][:3, 3] = [0.002, -0.001, 0.01]
    image_xy = np.array([[12.2, 9.7], [26.4, 18.2], [39.1, 28.3]])
    depths = np.array([0.3, 0.4, 0.5])
    rays = np.linalg.solve(obs.K, np.column_stack((image_xy, np.ones(3))).T).T
    points = rays * depths[:, None]
    Ksfm = resize_transform((53, 37), size) @ obs.K
    observations = {fid: (projected(Ksfm, T, points), np.arange(3)) for fid, T in poses.items()}
    return SfmResult(size, Ksfm, poses, points, np.zeros(3), observations)


@pytest.mark.parametrize("sfm_size", [(31, 23), (53, 37)])
@pytest.mark.parametrize("max_side", [28, 100])
def test_crop_cameras_and_sparse_tracks_agree_with_projection(tmp_path, sfm_size, max_side):
    obs = OddSizedObservations()
    sfm = geometric_sfm(obs, sfm_size)
    config = M.MvsConfig(margin=0, keep_erode=0, max_side=max_side)
    views = M.prepare(obs, sfm, sfm.poses, 1, tmp_path, config)
    model = read_model(tmp_path / "sparse")
    crop_translation = np.array([[1, 0, -5], [0, 1, -3], [0, 0, 1]])
    for fid, name, Kcrop, mask in views:
        image = model.image_by_name(name)
        camera = model.cameras[image.camera_id]
        expected_K = resize_transform((41, 31), (camera.width, camera.height)) @ crop_translation @ obs.K
        np.testing.assert_allclose(Kcrop, expected_K, atol=1e-12)
        expected_xy = projected(expected_K, sfm.poses[fid], sfm.points)
        # The exported model uses corner coordinates; the returned K uses centres.
        np.testing.assert_allclose(image.xys, expected_xy + 0.5, atol=1e-12)
        actual_projection, _ = model.project(image, sfm.points)
        np.testing.assert_allclose(actual_projection, image.xys, atol=1e-12)
        np.testing.assert_array_equal(image.point3D_ids, [1, 2, 3])
        if max_side == 100:
            assert mask.shape == (31, 41)
            np.testing.assert_array_equal(mask, obs.label[3:34, 5:46] == 1)
    assert len(model.points) == 3


def test_resized_categorical_mask_matches_pixel_centre_rays(tmp_path):
    obs = OddSizedObservations()
    sfm = geometric_sfm(obs, (31, 23))
    config = M.MvsConfig(margin=0, keep_erode=0, max_side=28)
    views = M.prepare(obs, sfm, sfm.poses, 1, tmp_path, config)
    source = obs.label[3:34, 5:46] == 1
    for _, name, _, mask in views:
        assert mask.shape == (21, 28)
        # Back-project destination pixel centres into the original categorical
        # image and select the source pixel whose footprint contains each ray.
        source_x = np.floor((np.arange(28) + 0.5) * 41 / 28).astype(int)
        source_y = np.floor((np.arange(21) + 0.5) * 31 / 21).astype(int)
        expected = source[source_y[:, None], source_x[None, :]]
        np.testing.assert_array_equal(mask, expected)
        saved = cv2.imread(str(tmp_path / "images" / name))
        assert saved.shape[:2] == mask.shape


def test_selected_and_cropped_tracks_have_reciprocal_indices(tmp_path):
    obs = OddSizedObservations()
    poses = {2: np.eye(4), 7: np.eye(4), 11: np.eye(4)}
    # Point 0 loses frame 11 when selecting views; point 2 loses frame 7 at the
    # crop boundary. Both remain as untriangulated image measurements. Point 1
    # keeps two observations, after different earlier observations were removed.
    observations = {
        2: (np.array([[1, 1], [12, 10], [19, 13], [23, 16]]), np.array([3, 0, 1, 2])),
        7: (np.array([[1, 1], [2, 2], [20, 14]]), np.array([0, 2, 1])),
        11: (np.array([[12, 10], [23, 16]]), np.array([0, 2])),
    }
    sfm = SfmResult((53, 37), obs.K, poses, np.ones((4, 3)), np.zeros(4), observations)
    config = M.MvsConfig(margin=0, keep_erode=0, max_side=100)
    M.prepare(obs, sfm, {fid: poses[fid] for fid in (2, 7)}, 1, tmp_path, config)
    model = read_model(tmp_path / "sparse")
    assert set(model.points) == {2}
    first, second = model.images[1], model.images[2]
    np.testing.assert_array_equal(first.point3D_ids, [-1, 2, -1])
    np.testing.assert_array_equal(second.point3D_ids, [2])
    np.testing.assert_allclose(first.xys, [[7.5, 7.5], [14.5, 10.5], [18.5, 13.5]])
    np.testing.assert_array_equal(model.points[2].image_ids, [1, 2])
    np.testing.assert_array_equal(model.points[2].point2D_idxs, [1, 0])
    forward = set()
    for image_id, image in model.images.items():
        for idx, point_id in enumerate(image.point3D_ids):
            if point_id > 0:
                assert point_id in model.points
                forward.add((int(point_id), image_id, idx))
    backward = {(point_id, int(image_id), int(idx)) for point_id, point in model.points.items()
                for image_id, idx in zip(point.image_ids, point.point2D_idxs)}
    assert forward == backward


def test_prepare_fingerprint_is_stable_and_changes_with_stereo_inputs(tmp_path, monkeypatch):
    obs = OddSizedObservations()
    sfm = geometric_sfm(obs, (31, 23))
    config = M.MvsConfig(margin=0, keep_erode=0, max_side=28)
    monkeypatch.setattr(M, "tool_identity", lambda: ("fixed-colmap", 123, 456))

    def fingerprint():
        M.prepare(obs, sfm, sfm.poses, 1, tmp_path, config)
        commands = M._commands(tmp_path, config, (0.1, 0.6))
        return M._fingerprint(tmp_path, 1, config, obs.revision, commands)

    original = fingerprint()
    assert fingerprint() == original
    # A subpixel observation change must invalidate the text model even when
    # the image pixels, masks, selected frames and poses are unchanged.
    sfm.observations[2][0][0, 1] += 0.125
    changed = fingerprint()
    assert changed != original
    assert fingerprint() == changed
    # Cropped image content is also part of COLMAP's actual inputs.
    obs.rgb[10:20, 15:25] = 240
    assert fingerprint() != changed
