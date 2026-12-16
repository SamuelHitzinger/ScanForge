"""COLMAP input geometry and reciprocal tracks, without running COLMAP."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from scanforge_server.handheld.recon import mvs as M
from scanforge_server.handheld.recon.sfm import SfmResult
from scanforge_server.pipeline.colmap_model import read_model


@pytest.mark.parametrize("geometric_iterations", [None, 3])
def test_accelerated_depth_options_follow_passes_and_cache(tmp_path, geometric_iterations):
    default = M.MvsConfig(geometric_iterations=geometric_iterations)
    enabled = M.MvsConfig(geometric_iterations=geometric_iterations, use_pixel_centers=True, geom_depth_refine=True)
    base = M._commands(tmp_path, default, (0.1, 0.5))
    commands = M._commands(tmp_path, enabled, (0.1, 0.5))
    assert commands[0] == base[0]
    for name in ("use_pixel_centers", "geom_depth_refine"):
        assert name not in M._settings(default)
        assert name not in str(base)
        assert M._settings(enabled)[name]
    for _, _, args in commands[1:]:
        for cmd in args if isinstance(args[0], list) else [args]:
            assert cmd[cmd.index("--PatchMatchStereo.use_pixel_centers") + 1] == "1"
            geometric = cmd[cmd.index("--PatchMatchStereo.geom_consistency") + 1] == "1"
            assert ("--PatchMatchStereo.geom_depth_refine" in cmd) == geometric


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
        # The exported model uses corner coordinates; the returned K uses centres. The text model is written
        # to 7 significant digits (mvs._num), so it agrees to 1e-4 px, not exactly.
        np.testing.assert_allclose(image.xys, expected_xy + 0.5, atol=1e-4)
        actual_projection, _ = model.project(image, sfm.points)
        np.testing.assert_allclose(actual_projection, image.xys, atol=1e-4)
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
    # Solving the same poses again differs by floating-point noise; that must not cost a stereo rerun.
    clean_poses, clean_points = {k: v.copy() for k, v in sfm.poses.items()}, sfm.points.copy()
    from scipy.spatial.transform import Rotation
    tiny = Rotation.from_rotvec([5e-12, -4e-12, 3e-12]).as_matrix()
    for T in sfm.poses.values():
        T[:3, :3] = tiny @ T[:3, :3]
        T[:3, 3] *= 1 + 5e-12
    sfm.points[:] = sfm.points * (1 + 5e-12)
    sfm.observations[2][0][:] = sfm.observations[2][0] * (1 + 5e-12)
    assert fingerprint() == original
    # A value on a rounding boundary flips its 7th digit under that noise; the file already written is kept.
    assert M._num(0.1234567499999) != M._num(0.1234567499999 * (1 + 5e-12))
    assert M._same_numbers("1 0.1234567 x\n", "1 0.1234568 x\n")
    assert not M._same_numbers("1 0.1234567 x\n", "1 0.1234667 x\n") and not M._same_numbers("1 a\n", "1 b\n")
    sfm.poses.update(clean_poses)
    sfm.points[:] = clean_points
    # A subpixel observation change must invalidate the text model even when
    # the image pixels, masks, selected frames and poses are unchanged.
    sfm.observations[2][0][0, 1] += 0.125
    changed = fingerprint()
    assert changed != original
    assert fingerprint() == changed
    # Cropped image content is also part of COLMAP's actual inputs.
    obs.rgb[10:20, 15:25] = 240
    assert fingerprint() != changed


@pytest.mark.parametrize("split", [False, True], ids=["one-run", "two-runs"])
def test_interrupted_stereo_continues_where_it_stopped(tmp_path, monkeypatch, split):
    """A crash, cancel or restart part way through patch_match_stereo keeps the finished views: the next run
    with the same inputs skips the undistorter, removes a map the interruption cut short and lets COLMAP
    (which skips views whose maps exist) do only the rest. COLMAP finishes every photometric map before any
    geometric one, and a geometric map reads its partners' photometric maps: if a photometric map must be made
    again, every geometric map is made again too. Other inputs start from scratch. Both with the passes in one
    COLMAP run (before 2026-12-03) and in two (the photometric run, then the geometric one, which skips the
    photometric maps it finds)."""
    config = M.MvsConfig() if split else M.MvsConfig(window_step=1, geometric_iterations=None)
    pms = ["patch_match_stereo"] * (2 if split else 1)
    names = [f"f_{fid:06d}.png" for fid in range(5)]
    poses = {fid: np.eye(4) for fid in range(5)}
    for fid, T in poses.items():
        T[:3, 3] = [0.01 * fid, 0, 0.3]
    points = np.random.default_rng(0).normal(0, 0.02, (50, 3))
    sfm = SfmResult((40, 30), np.eye(3), poses, points, np.zeros(3), {})
    obs = OddSizedObservations()
    content = {"pixels": b"crop"}

    def prepare(obs, sfm, poses, segment, work, config):
        for folder in ("images", "sparse"):
            (work / folder).mkdir(parents=True, exist_ok=True)
        for name in names:
            (work / "images" / name).write_bytes(content["pixels"])
        (work / "sparse" / "images.txt").write_text("model")
        return [(fid, name, np.eye(3), np.ones((3, 4), bool)) for fid, name in enumerate(names)]

    stereo = tmp_path / "dense" / "stereo"
    path = lambda folder, name, kind: stereo / folder / f"{name}.{kind}.bin"

    def write_map(p):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"4&3&1&" + np.full((3, 4), 0.3, np.float32).tobytes(order="F"))

    calls, crash = [], {"at": None}

    def run(command, log, **kwargs):
        calls.append(command[1])
        if command[1] == "image_undistorter":
            (stereo / "depth_maps").mkdir(parents=True, exist_ok=True)
            (stereo / "patch-match.cfg").write_text("default")
            return
        geometric_run = command[command.index("--PatchMatchStereo.geom_consistency") + 1] == "1"
        for kind in ("photometric", "geometric")[:2 if geometric_run else 1]:  # all photometric maps first, as COLMAP
            for name in names:
                depth, normal = path("depth_maps", name, kind), path("normal_maps", name, kind)
                if depth.is_file() and normal.is_file():
                    continue
                if crash["at"] == (kind, name):
                    write_map(depth)
                    depth.write_bytes(depth.read_bytes()[:20])   # cut short, and no normal map yet
                    raise M.ToolError("colmap.exe failed (exit 3221226505)")
                write_map(depth)
                write_map(normal)
                calls.append(f"{kind[0]}:{name}")

    monkeypatch.setattr(M, "prepare", prepare)
    monkeypatch.setattr(M, "run", run)
    monkeypatch.setattr(M, "tool_identity", lambda: ("fixed-colmap", 1, 2))
    monkeypatch.setattr(M, "colmap_executable", lambda: "colmap.exe")
    geometric = [f"g:{n}" for n in names]

    # Interrupted in the geometric pass: the finished geometric maps are kept.
    crash["at"] = ("geometric", names[2])
    with pytest.raises(M.ToolError):
        M.run_mvs(obs, sfm, poses, 1, tmp_path, config=config)
    assert (tmp_path / "inputs.pending").is_file() and not (tmp_path / "inputs.sha256").exists()
    assert calls == ["image_undistorter", *pms[:1], *[f"p:{n}" for n in names], *pms[1:], *geometric[:2]]
    calls.clear(); crash["at"] = None
    views = M.run_mvs(obs, sfm, poses, 1, tmp_path, config=config)
    assert calls == [*pms, *geometric[2:]]                 # the cut-short view is redone
    assert len(views) == 5 and all(np.allclose(v.depth, 0.3) for v in views)
    assert (tmp_path / "inputs.sha256").is_file() and not (tmp_path / "inputs.pending").exists()
    calls.clear()
    assert len(M.run_mvs(obs, sfm, poses, 1, tmp_path, config=config)) == 5 and calls == []  # complete: reused

    # A photometric map damaged after geometric maps were built on it (a run stopped and a file cut short):
    # every geometric map is made again.
    fingerprint = (tmp_path / "inputs.sha256").read_text()
    (tmp_path / "inputs.sha256").unlink()
    (tmp_path / "inputs.pending").write_text(fingerprint)
    path("depth_maps", names[4], "photometric").write_bytes(b"4&3&1&")
    calls.clear()
    M.run_mvs(obs, sfm, poses, 1, tmp_path, config=config)
    assert calls == [*pms[:1], f"p:{names[4]}", *pms[1:], *geometric]

    calls.clear()
    content["pixels"] = b"other crop"                       # other inputs: everything again
    M.run_mvs(obs, sfm, poses, 1, tmp_path, config=config)
    assert calls == ["image_undistorter", *pms[:1], *[f"p:{n}" for n in names], *pms[1:], *geometric]


def test_stereo_of_a_first_set_of_views_can_stop_the_rest(tmp_path, monkeypatch):
    """The geometric pass runs first on a spread of views (``probe_views``), after the photometric pass over all of
    them; asked with those maps, the caller can stop. Stopped: only those views come back, the rest is not computed,
    and a rerun with the same inputs reuses the decision. Not stopped: the pass goes on over the other views."""
    config = M.MvsConfig(probe_views=3)
    names = [f"f_{fid:06d}.png" for fid in range(8)]
    poses = {}
    for fid in range(8):
        angle = 2 * np.pi * fid / 8
        T = np.eye(4)
        T[:3, 3] = [0.3 * np.cos(angle), 0.3 * np.sin(angle), 0.3]
        poses[fid] = T
    sfm = SfmResult((40, 30), np.eye(3), poses, np.random.default_rng(0).normal(0, 0.02, (50, 3)), np.zeros(3), {})
    obs = OddSizedObservations()

    def prepare(obs, sfm, poses, segment, work, config):
        for folder in ("images", "sparse"):
            (work / folder).mkdir(parents=True, exist_ok=True)
        for name in names:
            (work / "images" / name).write_bytes(b"crop")
        (work / "sparse" / "images.txt").write_text("model")
        return [(fid, name, np.eye(3), np.ones((3, 4), bool)) for fid, name in enumerate(names)]

    stereo = tmp_path / "dense" / "stereo"
    calls = []

    def run(command, log, **kwargs):
        if command[1] == "image_undistorter":
            (stereo / "depth_maps").mkdir(parents=True, exist_ok=True)
            calls.append("undistort")
            return
        geometric = command[command.index("--PatchMatchStereo.geom_consistency") + 1] == "1"
        listed = names
        if "--config_path" in command:
            listed = Path(command[command.index("--config_path") + 1]).read_text().splitlines()[::2]
        kind = "geometric" if geometric else "photometric"
        for name in listed:
            depth, normal = (stereo / folder / f"{name}.{kind}.bin" for folder in ("depth_maps", "normal_maps"))
            if depth.is_file():
                continue
            for p in (depth, normal):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"4&3&1&" + np.full((3, 4), 0.3, np.float32).tobytes(order="F"))
            calls.append(f"{kind[0]}:{name}")

    monkeypatch.setattr(M, "prepare", prepare)
    monkeypatch.setattr(M, "run", run)
    monkeypatch.setattr(M, "tool_identity", lambda: ("fixed-colmap", 1, 2))
    monkeypatch.setattr(M, "colmap_executable", lambda: "colmap.exe")
    asked = []

    def refuse(views):
        asked.append(sorted(v.id for v in views))
        return True

    views = M.run_mvs(obs, sfm, poses, 1, tmp_path, config=config, stop_early=refuse)
    probe = asked[0]
    assert len(probe) == 3 and sorted(v.id for v in views) == probe
    assert probe == M.select_views(poses, 3, np.median(sfm.points, axis=0))
    assert calls == ["undistort", *[f"p:{n}" for n in names], *[f"g:{names[i]}" for i in probe]]
    assert (tmp_path / "inputs.probe").is_file() and not (tmp_path / "inputs.sha256").exists()
    calls.clear()
    assert sorted(v.id for v in M.run_mvs(obs, sfm, poses, 1, tmp_path, config=config, stop_early=refuse)) == probe
    assert calls == []                                               # the same inputs and verdict: nothing computed

    # A larger first set after a stop: its other views are computed and it is asked again, not the old set.
    calls.clear(); asked.clear()
    bigger = M.MvsConfig(probe_views=5)
    views = M.run_mvs(obs, sfm, poses, 1, tmp_path, config=bigger, stop_early=refuse)
    assert len(asked[0]) == 5 and set(probe) <= set(asked[0]) and len(views) == 5
    assert sorted(calls) == sorted(f"g:{names[i]}" for i in asked[0] if i not in probe)
    probe = asked[0]
    calls.clear()
    views = M.run_mvs(obs, sfm, poses, 1, tmp_path, config=config, stop_early=lambda views: False)
    assert len(views) == 8 and calls == [f"g:{n}" for i, n in enumerate(names) if i not in probe]
    assert (tmp_path / "inputs.sha256").is_file() and not (tmp_path / "inputs.probe").exists()
    calls.clear()
    assert len(M.run_mvs(obs, sfm, poses, 1, tmp_path, config=config, stop_early=refuse)) == 8 and calls == []

    # Without a caller that may stop, or with the probe off, the passes run as before and give the same identity.
    (tmp_path / "inputs.sha256").unlink()
    import shutil
    shutil.rmtree(tmp_path / "dense")
    calls.clear()
    M.run_mvs(obs, sfm, poses, 1, tmp_path, config=M.MvsConfig(probe_views=0), stop_early=refuse)
    assert calls == ["undistort", *[f"p:{n}" for n in names], *[f"g:{n}" for n in names]]
    assert M._settings(M.MvsConfig(probe_views=0)) == M._settings(M.MvsConfig())
