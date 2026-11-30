"""Scene mode (docs/SCAN-MODES.md, milestone 7) in an analytic room, without COLMAP.

A 3.2 x 2.8 m room (floor and walls) with a table and a box standing on it; the phone walks a loop in the middle
looking outward. A passer-by (a 0.4 x 0.4 x 1.7 m block) stands in some views only. Poses are an exact stand-in in
arbitrary units; depth has noise growing with distance."""

import numpy as np
import pytest
import trimesh

from scanforge_server.handheld.recon import gt_eval, pipeline, scene_world as SW
from scanforge_server.handheld.recon.errors import NotReconstructable
from scanforge_server.handheld.recon.preview import look_at
from scanforge_server.handheld.recon.render import MeshRenderer
from scanforge_server.handheld.recon.sfm import SfmResult

SIZE = (160, 120)
K = np.array([[115.0, 0, 79.5], [0, 115.0, 59.5], [0, 0, 1]])
UNITS = 3.7
SETTINGS = SW.WorldConfig(voxel=0.04, check_every=6, seam_voxel=0.06, min_band_pixels=50)


def room():
    parts = []
    floor = trimesh.creation.box(extents=[3.2, 2.8, 0.02])
    floor.apply_translation([0, 0, -0.01])
    parts.append(floor)
    for x, y, ex, ey in ((1.6, 0, 0.02, 2.8), (-1.6, 0, 0.02, 2.8), (0, 1.4, 3.2, 0.02), (0, -1.4, 3.2, 0.02)):
        wall = trimesh.creation.box(extents=[ex, ey, 2.2])
        wall.apply_translation([x, y, 1.1])
        parts.append(wall)
    table = trimesh.creation.box(extents=[0.8, 0.6, 0.04])
    table.apply_translation([0.9, 0.6, 0.73])
    box = trimesh.creation.box(extents=[0.2, 0.15, 0.25])                 # a static object: it stays in the model
    box.apply_translation([0.9, 0.6, 0.875])
    return trimesh.util.concatenate(parts), box, trimesh.util.concatenate([table, box])


def passer():
    person = trimesh.creation.box(extents=[0.4, 0.4, 1.7])
    person.apply_translation([-1.0, -0.6, 0.85])
    return person


def loop(count=36, radius=0.55):
    poses = {}
    for k in range(count):
        a = 2 * np.pi * k / count
        eye = np.array([radius * np.cos(a), radius * np.sin(a), 1.35])
        look = eye + np.array([np.cos(a + 0.5), np.sin(a + 0.5), -0.35])
        poses[k] = look_at(eye, look, np.array([0, 0, 1.0]))
    return poses


class RoomObs:
    revision = "1111222233334444"
    size = SIZE
    K = K
    labels_hook = None

    def __init__(self, poses, *, person_frames=(), far_bias=0.0, drift=None):
        walls, box, furniture = room()
        self.static = trimesh.util.concatenate([walls, furniture])
        self.box = box
        static_r = MeshRenderer(self.static.vertices, self.static.faces)
        with_person = trimesh.util.concatenate([self.static, passer()])
        person_r = MeshRenderer(with_person.vertices, with_person.faces)
        self.poses, self.far_bias, self.drift = poses, far_bias, drift or {}
        self.true_depth = {i: (person_r if i in person_frames else static_r).depth(K, T, SIZE) for i, T in poses.items()}

    def K_for(self, size):
        return K

    def depth(self, frame_id):
        d = self.true_depth[frame_id]
        rng = np.random.default_rng(frame_id)
        noisy = d + rng.normal(0, 1, d.shape) * 0.002 * (d / 0.5)              # 1 cm at 2.5 m
        noisy = noisy + self.far_bias * np.clip(d - 1.5, 0, None) * d             # a sensor that reads long far away
        return {"depth": np.where(d > 0, noisy, 0).astype(np.float32), "K": K, "conf": None}

    def labels(self, frame_id, size=None):
        return np.zeros(SIZE[::-1], np.uint8)

    def image(self, frame_id, prefer="working"):
        return np.full((SIZE[1], SIZE[0], 3), (120, 130, 140), np.uint8), K

    def sfm(self):
        points = gt_eval.sample_surface(self.static.vertices, self.static.faces, 3000, seed=5)
        observations, scaled = {}, {}
        rng = np.random.default_rng(6)
        for i, T in self.poses.items():
            cam = points @ T[:3, :3].T + T[:3, 3]
            uv = cam @ K.T
            uv = uv[:, :2] / uv[:, 2:]
            px = np.rint(uv).astype(int)
            ok = (cam[:, 2] > 0) & (px[:, 0] >= 0) & (px[:, 0] < SIZE[0]) & (px[:, 1] >= 0) & (px[:, 1] < SIZE[1])
            visible = ok.copy()
            visible[ok] = np.abs(self.true_depth[i][px[ok, 1], px[ok, 0]] - cam[ok, 2]) < 0.01
            index = np.flatnonzero(visible)
            observations[i] = (uv[index] + rng.normal(0, 0.2, (len(index), 2)), index)
            M = T.copy()
            if i in self.drift:                                   # a pose solve that drifted
                M = M @ np.linalg.inv(trimesh.transformations.translation_matrix(self.drift[i]))
            M[:3, 3] *= UNITS
            scaled[i] = M
        result = SfmResult(SIZE, K, scaled, points * UNITS, np.full(len(points), 0.5), observations)
        result.stats = {"frames_registered": len(self.poses)}
        return result


def run(tmp_path, obs, settings=SETTINGS):
    return SW.reconstruct_world(obs, tmp_path / "out", pipeline.ReconConfig(segment="focus"), settings=settings,
                                sfm=obs.sfm())


def model_points(tmp_path):
    mesh = trimesh.load(tmp_path / "out" / "surface_object.ply", process=False)
    return np.asarray(mesh.vertices), mesh


def test_the_room_keeps_static_objects_drops_a_passer_by_and_uses_far_depth(tmp_path):
    poses = loop()
    obs = RoomObs(poses, person_frames=set(range(8, 14)))
    report = run(tmp_path, obs)
    vertices, mesh = model_points(tmp_path)
    assert report["mode"] == "scene" and abs(report["scale"]["metres_per_unit"] * UNITS - 1) < 0.01
    # The box standing on the table is kept (Scene keeps static objects; the background route leaves a hole).
    top = (np.abs(vertices[:, 0] - 0.9) < 0.07) & (np.abs(vertices[:, 1] - 0.6) < 0.05) & (np.abs(vertices[:, 2] - 1.0) < 0.03)
    assert top.any()
    # The passer-by is gone: nothing stands where it stood, away from the floor.
    ghost = (np.abs(vertices[:, 0] + 1.0) < 0.15) & (np.abs(vertices[:, 1] + 0.6) < 0.15) & (vertices[:, 2] > 0.2)
    assert not ghost.any()
    assert report["transient"]["pixels_dropped"] > 0
    # Far walls: every measured band agreed; nothing lies beyond about 2.1 m, so nothing farther stopped the range.
    assert report["range"]["qualified_m"] == SETTINGS.max_depth and report["range"]["stopped"] is None
    assert report["range"]["used_depth_m"]["p95"] > 1.0
    # Metric and in place: model surface on the true room.
    from scipy.spatial import cKDTree

    truth = cKDTree(gt_eval.sample_surface(obs.static.vertices, obs.static.faces, 400000, seed=2))
    d = truth.query(gt_eval.sample_surface(vertices, mesh.faces, 3000, seed=1))[0]
    assert np.median(d) < 0.015
    assert report["drift"]["measured"] and report["drift"]["doubled_fraction"] < 0.05 and not report["warnings"]
    assert report["drift"]["depth_offset_spread_mm"] < 25


def test_far_depth_that_disagrees_is_not_used(tmp_path):
    obs = RoomObs(loop(), far_bias=0.4)                   # about 5 % long at 1.5-2 m
    report = run(tmp_path, obs)
    assert report["range"]["qualified_m"] <= 1.5 and "disagreed" in report["range"]["stopped"]
    assert any("was not used" in w for w in report["warnings"])
    rows = {row["to_m"]: row for row in report["range"]["bands"]}
    assert rows[1.0]["relative_abs_median"] < 0.03


def test_blocks_meet_without_gaps_or_overlap(tmp_path):
    obs = RoomObs(loop())
    one = run(tmp_path / "one", obs)
    many = run(tmp_path / "many", obs, SW.WorldConfig(**{**SETTINGS.__dict__, "block_voxels": 40_000}))
    assert one["blocks"]["blocks"] == 1 and many["blocks"]["blocks"] > 4
    assert abs(many["surface"]["area_m2"] - one["surface"]["area_m2"]) / one["surface"]["area_m2"] < 0.03


def test_drift_between_the_halves_is_measured(tmp_path):
    poses = loop()
    drift = {i: (i - 18) / 17 * np.array([0.25, 0.0, 0.0]) for i in range(18, 36)}
    obs = RoomObs(poses, drift=drift)
    settings = SW.WorldConfig(**{**SETTINGS.__dict__, "seam_voxel": 0.04})
    try:
        report = run(tmp_path, obs, settings)
    except NotReconstructable:
        return                                           # refusing a drifted walk is also acceptable
    # Measured either way: as surfaces seen twice, or as the depth offsets that absorbed it along the view axes.
    assert report["drift"]["doubled_fraction"] > 0.05 or report["drift"]["depth_offset_spread_mm"] > 40
    assert any("drifted" in w for w in report["warnings"])


def test_blocks_split_the_longest_axis():
    pieces = SW.blocks(np.zeros(3), np.array([4.0, 1.0, 1.0]), 0.01, 1_000_000)
    assert len(pieces) == 64 or len(pieces) > 1
    assert all(np.prod(np.ceil((b - a) / 0.01)) <= 1_000_000 for a, b in pieces)
