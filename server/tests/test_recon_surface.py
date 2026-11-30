"""Surface mode (docs/SCAN-MODES.md, milestone 3) on an analytic board, without COLMAP.

A tilted board carries relief of known height: inside the selected rectangle a 10 mm block and a 4 mm block, outside
it a 60 mm box that must not leak in. Cameras sweep over the board at table-top range. The pose solve is an exact
stand-in in arbitrary units; depth has 2 mm noise. Every expected value is known from the construction.
"""

import numpy as np
import pytest
import trimesh

from scanforge_server.handheld import static_world
from scanforge_server.handheld.recon import gt_eval, pipeline, scene as SC, surface as SU
from scanforge_server.handheld.recon.errors import NotReconstructable
from scanforge_server.handheld.recon.preview import look_at
from scanforge_server.handheld.recon.render import MeshRenderer
from scanforge_server.handheld.recon.sfm import SfmResult

SIZE = (256, 192)
K = np.array([[220.0, 0, 127.5], [0, 220.0, 95.5], [0, 0, 1]])
UNITS_PER_METRE = 5.1
NOISE = 0.002
REGION = np.array([[-0.15, -0.10], [0.15, -0.10], [0.15, 0.10], [-0.15, 0.10]])    # on the board, metres
BLOCKS = [((-0.07, 0.0), (0.08, 0.06), 0.010), ((0.07, 0.02), (0.06, 0.05), 0.004)]  # centre, size, height
OUTSIDE = ((0.0, 0.2), (0.06, 0.06), 0.06)
SETTINGS = SU.SurfaceConfig(min_voxel=0.0025, check_every=6)


def tilt():
    T = trimesh.transformations.rotation_matrix(np.radians(20), [0.8, 0.5, 0.2])
    T[:3, 3] = [0.03, -0.01, 0.02]
    return T


def make_board():
    board = trimesh.creation.box(extents=[0.7, 0.6, 0.02])
    board.apply_translation([0, 0, -0.01])                    # top face at z = 0
    parts = [board]
    for (cx, cy), (sx, sy), h in BLOCKS + [OUTSIDE]:
        block = trimesh.creation.box(extents=[sx, sy, h])
        block.apply_translation([cx, cy, h / 2])
        parts.append(block)
    mesh = trimesh.util.concatenate(parts)
    mesh.apply_transform(tilt())
    return mesh


def sweep(count=30, height=0.33):
    """Cameras moving along the board and back, about 33 cm above it, looking at points spread over the region."""
    T, poses = tilt(), {}
    for k in range(count):
        s = k / (count - 1)
        eye = np.array([-0.18 + 0.36 * s, -0.12 + 0.05 * np.sin(4 * s), height + 0.03 * np.cos(3 * s)])
        target = np.array([-0.06 + 0.12 * s, 0.0, 0.0])
        poses[k] = look_at(T[:3, :3] @ eye + T[:3, 3], T[:3, :3] @ target + T[:3, 3], T[:3, :3] @ [0, 1.0, 0])
    return poses


class BoardObs:
    revision = "fedcba9876543210"
    size = SIZE
    K = K
    labels_hook = None

    def __init__(self, poses, mesh=None):
        self.mesh = mesh or make_board()
        renderer = MeshRenderer(self.mesh.vertices, self.mesh.faces)
        self.poses = poses
        self.true_depth = {i: renderer.depth(K, T, SIZE) for i, T in poses.items()}

    def K_for(self, size):
        assert tuple(size) == SIZE
        return K

    def depth(self, frame_id):
        d = self.true_depth[frame_id]
        noisy = d + np.random.default_rng(frame_id).normal(0, NOISE, d.shape)
        return {"depth": np.where(d > 0, noisy, 0).astype(np.float32), "K": K, "conf": None}

    def labels(self, frame_id, size=None):
        return np.zeros(SIZE[::-1], np.uint8)                  # static world everywhere

    def image(self, frame_id, prefer="working"):
        return np.full((SIZE[1], SIZE[0], 3), (90, 120, 160), np.uint8), K

    def sfm(self):
        points = gt_eval.sample_surface(self.mesh.vertices, self.mesh.faces, 2000, seed=3)
        observations, scaled = {}, {}
        rng = np.random.default_rng(4)
        for i, T in self.poses.items():
            cam = points @ T[:3, :3].T + T[:3, 3]
            uv = cam @ K.T
            uv = uv[:, :2] / uv[:, 2:]
            px = np.rint(uv).astype(int)
            ok = (cam[:, 2] > 0) & (px[:, 0] >= 0) & (px[:, 0] < SIZE[0]) & (px[:, 1] >= 0) & (px[:, 1] < SIZE[1])
            visible = ok.copy()
            visible[ok] = np.abs(self.true_depth[i][px[ok, 1], px[ok, 0]] - cam[ok, 2]) < 0.003
            index = np.flatnonzero(visible)
            observations[i] = (uv[index] + rng.normal(0, 0.2, (len(index), 2)), index)
            M = self.poses[i].copy()
            M[:3, 3] *= UNITS_PER_METRE
            scaled[i] = M
        result = SfmResult(SIZE, K, scaled, points * UNITS_PER_METRE, np.full(len(points), 0.5), observations)
        result.stats = {"frames_used": len(self.poses), "frames_registered": len(self.poses)}
        return result


def region_on(frame_id, poses, corners=REGION):
    """The rectangle as the phone would draw it: the board corners' projections in the drawing frame, densified."""
    T = tilt()
    world = np.c_[corners, np.zeros(len(corners)), np.ones(len(corners))] @ T.T
    cam = world[:, :3] @ poses[frame_id][:3, :3].T + poses[frame_id][:3, 3]
    uv = cam @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    norm = (uv + 0.5) / np.array(SIZE)
    dense = static_world.densify(norm.tolist()) * np.array(SIZE) - 0.5
    return {"frame_id": frame_id, "polygon_px": dense.tolist(), "working_size": list(SIZE), "clipped": 0}


def board_frame(points):
    T = np.linalg.inv(tilt())
    return points @ T[:3, :3].T + T[:3, 3]


@pytest.fixture
def board(monkeypatch):
    poses = sweep()
    obs = BoardObs(poses)
    monkeypatch.setattr(SU.F, "run_sfm", lambda *args, **kwargs: obs.sfm())
    monkeypatch.setattr(SU.F, "select_frames", lambda *args, **kwargs: sorted(obs.poses))
    return obs, poses


def test_the_region_comes_back_open_cut_to_its_outline_with_its_relief(tmp_path, board):
    obs, poses = board
    out = tmp_path / "out"
    region = region_on(15, poses)
    report = SU.reconstruct_surface(obs, out, pipeline.ReconConfig(segment="focus"), region, settings=SETTINGS,
                                    plane_hint={"normal": [0.0, 0.0, -1.0], "offset_m": 0.33})
    assert report["mode"] == "surface" and report["schema"] == pipeline.SCHEMA
    assert abs(report["scale"]["metres_per_unit"] * UNITS_PER_METRE - 1) < 0.005
    for name, record in report["files"].items():
        assert len((out / name).read_bytes()) == record["bytes"], name
    mesh = trimesh.load(out / "surface_object.ply", process=False)
    local = board_frame(np.asarray(mesh.vertices))
    voxel = report["surface"]["voxel_m"]

    # Leakage: nothing outside the rectangle (the 60 mm box beside it is not there), to a fraction of a voxel.
    assert (np.abs(local[:, 0]) <= 0.15 + 0.5 * voxel).all() and (np.abs(local[:, 1]) <= 0.10 + 0.5 * voxel).all()
    assert local[:, 2].max() < 0.015
    # Open, one skin, and it covers the region.
    assert not mesh.is_watertight and report["surface"]["open"]
    assert report["surface"]["region_cover"] > 0.9
    assert abs(report["region"]["area_m2"] - 0.06) < 0.003
    # No false wall at the edge: the patch's border runs along the outline, and steep faces are only the step sides.
    border = np.unique(trimesh.grouping.group_rows(np.sort(mesh.edges, axis=1), require_count=1))
    edges = np.sort(mesh.edges, axis=1)[border]
    ends = local[np.unique(edges)]
    to_edge = np.minimum(0.15 - np.abs(ends[:, 0]), 0.10 - np.abs(ends[:, 1]))
    assert np.percentile(to_edge, 90) < 2 * voxel
    assert report["surface"]["steep_area_fraction"] < 0.05
    # The relief is measured, not flattened: block tops at 10 mm and 4 mm, the board at 0.
    def height_at(cx, cy, sx, sy):
        inside = (np.abs(local[:, 0] - cx) < sx / 2 - 0.008) & (np.abs(local[:, 1] - cy) < sy / 2 - 0.008)
        return float(np.median(local[inside, 2]))
    (c1, s1, h1), (c2, s2, h2) = BLOCKS
    board_only = (np.abs(local[:, 0]) < 0.14) & (local[:, 1] < -0.05)
    floor = float(np.median(local[board_only, 2]))
    assert abs(floor) < 0.0015
    assert abs(height_at(*c1, *s1) - floor - h1) < 0.0015
    assert abs(height_at(*c2, *s2) - floor - h2) < 0.0015
    # The plane: anchored on the drawing frame, refined on the fused patch, compared with the phone's.
    region_report = report["region"]
    assert region_report["anchor"]["inlier_fraction"] > 0.5 and region_report["refined"]["tilt_from_anchor_deg"] < 2
    assert region_report["phone_plane"]["phone_normal_angle_deg"] >= 0
    assert report["consistency"]["views"] >= 3 and report["consistency"]["sensor_minus_model_mm"]["abs_median"] < 2.5


def test_a_region_that_is_not_flat_is_refused(tmp_path, monkeypatch):
    """A 60 mm high spherical cap under the whole rectangle: no plane holds half of its depth (Surface is for flat
    regions)."""
    board = trimesh.creation.box(extents=[0.7, 0.6, 0.02])
    board.apply_translation([0, 0, -0.01])
    cap = trimesh.creation.icosphere(subdivisions=5, radius=0.25)
    cap.apply_translation([0, 0, -0.19])
    mesh = trimesh.util.concatenate([board, cap])
    mesh.apply_transform(tilt())
    poses = sweep()
    obs = BoardObs(poses, mesh)
    monkeypatch.setattr(SU.F, "run_sfm", lambda *args, **kwargs: obs.sfm())
    monkeypatch.setattr(SU.F, "select_frames", lambda *args, **kwargs: sorted(obs.poses))
    with pytest.raises(NotReconstructable, match="not flat"):
        SU.reconstruct_surface(obs, tmp_path / "out", pipeline.ReconConfig(segment="focus"), region_on(15, poses),
                               settings=SETTINGS)


def test_something_standing_on_the_region_is_cut_at_the_band_and_reported(tmp_path, monkeypatch):
    """A 60 mm box on a quarter of the region: the board is the plane, the box is cut at the relief band, a warning
    says so (no closing cap, nothing made up)."""
    board = make_board()
    tall = trimesh.creation.box(extents=[0.08, 0.06, 0.06])
    tall.apply_translation([0.08, -0.05, 0.03])
    tall.apply_transform(tilt())
    poses = sweep()
    obs = BoardObs(poses, trimesh.util.concatenate([board, tall]))
    monkeypatch.setattr(SU.F, "run_sfm", lambda *args, **kwargs: obs.sfm())
    monkeypatch.setattr(SU.F, "select_frames", lambda *args, **kwargs: sorted(obs.poses))
    report = SU.reconstruct_surface(obs, tmp_path / "out", pipeline.ReconConfig(segment="focus"), region_on(15, poses),
                                    settings=SETTINGS)
    assert report["surface"]["beyond_relief_band_fraction"] > 0.01 and "cut there" in report["warnings"][0]
    local = board_frame(np.asarray(trimesh.load(tmp_path / "out" / "surface_object.ply", process=False).vertices))
    assert local[:, 2].max() <= report["region"]["relief_band_m"] + 1e-6


def test_a_still_phone_is_refused(tmp_path, monkeypatch):
    poses = {i: sweep()[15] for i in range(12)}
    obs = BoardObs(poses)
    monkeypatch.setattr(SU.F, "run_sfm", lambda *args, **kwargs: obs.sfm())
    monkeypatch.setattr(SU.F, "select_frames", lambda *args, **kwargs: sorted(obs.poses))
    with pytest.raises(NotReconstructable, match="hardly moved"):
        SU.reconstruct_surface(obs, tmp_path / "out", pipeline.ReconConfig(segment="focus"), region_on(5, poses),
                               settings=SETTINGS)


def test_geometry_helpers():
    T = SU.plane_frame(np.array([0, 0, 2.0]), np.array([1.0, 2, 3]))
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3)) and np.allclose(T[:3, 2], [0, 0, 1])
    outline = SU.convex_outline(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], float), 1e-4)
    assert len(outline) == 4
    inside = SU.inside_outline(np.array([[0.5, 0.5], [1.5, 0.5]]), outline)
    assert inside.tolist() == [True, False]
    # cutting a flat grid to a square leaves an open square sheet of the right area
    grid = trimesh.creation.box(extents=[2, 2, 0.0])
    plane = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(
        np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float), np.array([[0, 1, 2], [0, 2, 3]]), 0.1))
    v, f = SU.cut_to_outline(plane.vertices, plane.faces, np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]),
                             (-0.1, 0.1))
    assert abs(trimesh.Trimesh(v, f).area - 1.0) < 1e-6
    assert grid is not None
    # rays from a camera looking down meet the plane z = 0
    T_CW = look_at(np.array([0, 0, 1.0]), np.zeros(3), np.array([0, 1.0, 0]))
    p = SU.rays_onto_plane(np.array([[127.5, 95.5]]), K, T_CW, np.array([0, 0, 1.0]), 0.0)
    assert np.allclose(p, [[0, 0, 0]], atol=1e-9)
