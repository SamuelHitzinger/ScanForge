"""A standing object posed from the static scene, on an analytic table scene without COLMAP.

A dome with a bump stands on a tilted table top. Either the phone walks round it (stationary
capture) or the phone holds still while the object turns (in-hand capture). The phone's
attitude is derived from the true camera poses with CoreMotion's conventions, the pose solve
is replaced by exact stand-ins, so every expected value is known.
"""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from scanforge_server.handheld.recon import attitude as A, gt_eval, sfm as F
from scanforge_server.handheld.recon.preview import look_at
from scanforge_server.handheld.recon.render import MeshRenderer

SIZE = (160, 120)
K = np.array([[420.0, 0, 79.5], [0, 420.0, 59.5], [0, 0, 1]])
UNITS_PER_METRE = 7.3
RADIUS, BODY = 0.03, 0.03                       # the dome: a cylinder of this radius and height under a half sphere
MIDDLE = np.array([0.0, 0.0, 0.03])             # where the cameras look, table frame
REAL = Path.home() / "ScanForgeServer/data/experiments/recon-20261110"


def module(name):
    """The module as imported now. Other test files reload the package during a full run, and a
    stand-in must replace what the code under test will find, not what this file imported."""
    return importlib.import_module(f"scanforge_server.handheld.recon.{name}")


def tilt():
    """Table frame (top is z = 0, up is +z) -> scene frame: nothing is axis-aligned."""
    T = trimesh.transformations.rotation_matrix(np.radians(25), [1.0, 0.3, 0.1])
    T[:3, 3] = [0.05, -0.02, 0.03]
    return T


UP = tilt()[:3, :3] @ np.array([0.0, 0.0, 1.0])            # against gravity, scene frame


def make_object(bump=True):
    """Table frame: a dome standing on z = 0 with a bump on one side (no symmetry to hide behind).
    Without the bump it is a solid of revolution about the table's normal."""
    body = trimesh.creation.cylinder(radius=RADIUS, height=BODY, sections=48)
    body.apply_translation([0, 0, BODY / 2])
    cap = trimesh.creation.icosphere(subdivisions=3, radius=RADIUS)
    cap.apply_translation([0, 0, BODY])
    if not bump:
        return trimesh.util.concatenate([body, cap])
    side = trimesh.creation.icosphere(subdivisions=2, radius=0.012)
    side.apply_translation([0.028, 0.0, 0.03])
    return trimesh.util.concatenate([body, cap, side])       # overlapping shells: fine for ray casting


def make_table():
    return trimesh.Trimesh([[-0.45, -0.45, 0], [0.45, -0.45, 0], [0.45, 0.45, 0], [-0.45, 0.45, 0]],
                           [[0, 1, 2], [0, 2, 3]], process=False)


def to_scene(points):
    T = tilt()
    return np.asarray(points, float) @ T[:3, :3].T + T[:3, 3]


def camera(azimuth, elevation, distance=0.3):
    """Scene -> camera of a phone looking at the object's middle from the given direction."""
    a, e = np.radians(azimuth), np.radians(elevation)
    eye = MIDDLE + distance * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    return look_at(to_scene(eye), to_scene(MIDDLE), UP)


def walk(per_ring=12, elevations=(20.0, 40.0, 62.0)):
    """The phone walks round the object three times, each time higher: the upper hemisphere."""
    return [camera(360.0 * k / per_ring + 11.0 * n, e) for n, e in enumerate(elevations) for k in range(per_ring)]


def hold(count=36, seed=3):
    """The phone is held in front of the object and shakes by a degree or two."""
    rng = np.random.default_rng(seed)
    return [camera(30.0 + rng.normal(0, 1.5), 35.0 + rng.normal(0, 1.5)) for _ in range(count)]


def turn(count=36):
    """Object poses in the table frame of an object turned (and tumbled) about its middle."""
    poses = []
    for k in range(count):
        R = (Rotation.from_euler("z", 360.0 * k / 12, degrees=True)
             * Rotation.from_euler("x", (-50.0, 0.0, 50.0)[k * 3 // count], degrees=True)).as_matrix()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, MIDDLE - R @ MIDDLE
        poses.append(T)
    return poses


def spin(count=36):
    """Object poses of an object that turns about the table's normal through its own axis while it
    is filmed (a turntable left running, a toy that rotates)."""
    poses = []
    for k in range(count):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("z", 47.0 * k, degrees=True).as_matrix()
        poses.append(T)
    return poses


def slide(count=36):
    """Object poses of an object pushed across the table by a few centimetres while it is filmed."""
    poses = []
    for k in range(count):
        T = np.eye(4)
        T[:3, 3] = [0.03 * np.sin(1.7 * k), 0.03 * np.cos(2.3 * k), 0.0]
        poses.append(T)
    return poses


CAMERA_FROM_DEVICE = {                                       # written out here, independently of attitude.py
    "back": np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),    # looks along -z of the device
    "front": np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),     # looks out of the screen
}


def attitude_of(T_CS, heading=0.7, position="back"):
    """CoreMotion attitude (x, y, z, w) and gravity (device frame) of a phone whose camera has the
    pose ``T_CS`` in a scene where ``UP`` is against gravity. Built from the documented
    conventions independently of attitude.py: device x right, y up, z out of the screen; the
    back camera looks along -z with image x = -device y and image y = -device x, the front
    camera along +z with image x = +device y."""
    reference_from_scene = (tilt()[:3, :3] @ Rotation.from_euler("z", heading).as_matrix()).T    # UP -> +z
    reference_from_device = reference_from_scene @ T_CS[:3, :3].T @ CAMERA_FROM_DEVICE[position]
    return (Rotation.from_matrix(reference_from_device).as_quat().tolist(),
            (reference_from_device.T @ [0.0, 0.0, -1.0]).tolist())


class Capture:
    """Enough of the dataset interface for the object path: an analytic recording with attitude."""
    revision = "0123456789abcdef"
    size = SIZE
    K = K
    labels_hook = None

    def __init__(self, cameras, object_poses=None, with_attitude=True, position="back", shape=None):
        self.cameras = dict(enumerate(cameras))                       # scene -> camera
        self.table, self.object = make_table(), shape or make_object()
        self.object_poses = dict(enumerate(object_poses or [np.eye(4)] * len(cameras)))   # object -> table frame
        self.true_depth, self.label = {}, {}
        for i, T in self.cameras.items():
            moved = self.object.copy()
            moved.apply_transform(tilt() @ self.object_poses[i])
            table = self.table.copy()
            table.apply_transform(tilt())
            both = trimesh.util.concatenate([table, moved])
            z, face = MeshRenderer(both.vertices, both.faces).depth(K, T, SIZE, with_ids=True)
            self.true_depth[i] = z
            self.label[i] = ((z > 0) & (face >= len(table.faces))).astype(np.uint8)
        rows = []
        for i, T in self.cameras.items():
            q, g = attitude_of(T, position=position if position in CAMERA_FROM_DEVICE else "back")
            has = with_attitude if isinstance(with_attitude, bool) else i in with_attitude
            rows.append({"id": i, "capture_metadata": {"attitude": q, "gravity": g} if has else {}})
        self.manifest = {"frames": rows, "camera": {"camera_position": position}}
        self.calls = []                                               # what the stand-in pose solver was asked
        self.pairs = []                                               # ... and which pairs it was to match

    def usable(self, segment=1):
        return [SimpleNamespace(id=i, rgb_working="working.jpg") for i in self.cameras]

    def K_for(self, size):
        assert tuple(size) == SIZE
        return K

    def depth(self, frame_id):
        d = self.true_depth[frame_id]
        noisy = d + np.random.default_rng(frame_id).normal(0, 0.002, d.shape)
        return {"depth": np.where(d > 0, noisy, 0).astype(np.float32), "K": K, "conf": None}

    def labels(self, frame_id, size=None):
        assert size is None or tuple(size) == SIZE
        return self.label[frame_id]

    def image(self, frame_id, prefer="working"):
        image = np.full((SIZE[1], SIZE[0], 3), (70, 150, 60), np.uint8)       # BGR: a green cloth
        image[self.label[frame_id] > 0] = (40, 90, 200)                       # an orange object
        return image, K

    # ------------------------------------------------------------------ stand-in pose solves
    def object_in_scene(self, frame_id):
        return tilt() @ self.object_poses[frame_id] @ np.linalg.inv(tilt())   # scene -> scene, moves the object

    def _solve(self, points, poses):
        """An exact solve in arbitrary units: ``points`` (frame of ``poses``) seen where each view sees them."""
        rng = np.random.default_rng(1)
        observations, scaled = {}, {}
        for i, T in poses.items():
            cam = points @ T[:3, :3].T + T[:3, 3]
            uv = cam @ K.T
            uv = uv[:, :2] / uv[:, 2:]
            px = np.rint(uv).astype(int)
            ok = (cam[:, 2] > 0) & (px[:, 0] >= 1) & (px[:, 0] < SIZE[0] - 1) & (px[:, 1] >= 1) & (px[:, 1] < SIZE[1] - 1)
            visible = ok.copy()
            visible[ok] = np.abs(self.true_depth[i][px[ok, 1], px[ok, 0]] - cam[ok, 2]) < 0.002
            index = np.flatnonzero(visible)
            observations[i] = (uv[index] + rng.normal(0, 0.2, (len(index), 2)), index)
            M = T.copy()
            M[:3, 3] *= UNITS_PER_METRE
            scaled[i] = M
        result = F.SfmResult(SIZE, K, scaled, points * UNITS_PER_METRE, np.full(len(points), 0.5), observations)
        result.stats = {"frames_used": len(poses), "frames_registered": len(poses), "points": int(len(points))}
        return result

    def scene_solve(self):
        """Table and object in the scene frame, as if both stood still (the object where frame 0 has it)."""
        on_object = to_scene(gt_eval.sample_surface(self.object.vertices, self.object.faces, 600, seed=2))
        on_object = on_object @ self.object_in_scene(0)[:3, :3].T + self.object_in_scene(0)[:3, 3]
        on_table = to_scene(gt_eval.sample_surface(self.table.vertices, self.table.faces, 6000, seed=4))
        return self._solve(np.concatenate([on_table, on_object]), self.cameras)

    def object_solve(self):
        """The object's own frame (the scene frame it would have if it had never moved)."""
        on_object = to_scene(gt_eval.sample_surface(self.object.vertices, self.object.faces, 600, seed=2))
        return self._solve(on_object, {i: T @ self.object_in_scene(i) for i, T in self.cameras.items()})

    def run_sfm(self, obs, segment, work, **kwargs):
        self.calls.append((segment, Path(work).name, sorted(kwargs)))
        self.pairs.append(getattr(kwargs.get("config"), "pairs", None))
        return self.scene_solve() if segment == (0, 1) else self.object_solve()


def patch_solver(monkeypatch, capture, solver=None):
    monkeypatch.setattr(module("sfm"), "run_sfm", solver or capture.run_sfm)


def config(**changes):
    # The scene-first route is what most tests here are about; object-first has its own tests.
    changes.setdefault("standing_object_first", False)
    return module("pipeline").ReconConfig(grid=110, coarse_grid=140, hull_width=SIZE[0], **changes)


# --------------------------------------------------------------------------- motion by time window

def test_motion_windows_tell_lying_still_from_turned_in_the_hand():
    """Rotation of the solved object in the room, by time: still while the phone walks, turning in the
    hand, and quiet when nothing turns. Rates are per second, so the frame spacing does not matter."""
    def axis(deg, about="z"):
        return Rotation.from_euler(about, deg, degrees=True).as_matrix()

    def recording(step_s):
        rotations, poses, times = {}, {}, {}
        for i, t in enumerate(np.arange(0.0, 30.0, step_s)):
            phone = axis(10.0 * min(t, 10.0))                                   # walks 10 deg/s for 10 s, then rests
            turned = axis(30.0 * min(max(t - 10.0, 0.0), 10.0), "x")            # the hand turns the object 30 deg/s, 10..20 s
            T = np.eye(4)
            T[:3, :3] = phone.T @ turned                                        # object -> camera
            rotations[i], poses[i], times[i] = phone, T, 100.0 + t
        return poses, rotations, times

    for step_s in (0.2, 0.5):
        motion = A.motion_windows(*recording(step_s), window_s=5.0)
        assert [w["state"] for w in motion["windows"]] == ["still", "still", "turning", "turning", "quiet", "quiet"]
        assert motion["windows"][0]["phone_deg_s"] == pytest.approx(10.0, abs=0.2)
        assert motion["windows"][2]["segment_deg_s"] == pytest.approx(30.0, abs=0.5)
        assert motion["seconds"]["still"] == pytest.approx(10.0, abs=1.0)
        assert motion["seconds"]["turning"] == pytest.approx(10.0, abs=1.0)
    # Frames without an attitude or a time are left out, a gap in the recording is not bridged, and
    # with nothing to compare there is no record.
    poses, rotations, times = recording(0.2)
    gap = {i: t for i, t in times.items() if not 105.0 <= t < 107.0}
    states = [w["state"] for w in A.motion_windows(poses, rotations, gap, window_s=5.0)["windows"]]
    assert states == ["still", "still", "turning", "turning", "quiet", "quiet"]
    assert A.motion_windows(poses, {}, times) is None and A.motion_windows(poses, rotations, {}) is None


# --------------------------------------------------------------------------- frames of the scan phase

def test_pose_frames_are_the_scan_phase_only():
    """Aiming, focus lock and countdown precede the scan in every recording; they are not views of it."""
    def frames(phases):
        rows = [SimpleNamespace(id=i, rgb_working="w.jpg", phase=p) for i, p in enumerate(phases)]
        return SimpleNamespace(usable=lambda segment=1: rows)

    recording = [None] * 30 + ["settle"] * 10 + ["upright"] * 8 + ["scan"] * 100
    assert F.select_frames(frames(recording), 1, F.SfmConfig()) == list(range(48, 148))
    thinned = F.select_frames(frames(recording), 1, F.SfmConfig(max_frames=10))
    assert len(thinned) == 10 and thinned[0] == 48 and thinned[-1] == 147
    # With several labels the same rule holds; without phases, or with too short a scan, every frame is kept.
    assert F.select_frames(frames(recording), (0, 1), F.SfmConfig()) == list(range(48, 148))
    # A small full-size budget: the tapped frame (before the scan) and 19 scan frames have working images.
    # The scan phase is chosen first, so the tap's frame does not come back through the size preference.
    rows = [SimpleNamespace(id=i, rgb_working="w.jpg" if i == 5 or (i >= 48 and i % 5 == 0 and i < 143) else None,
                            phase=p) for i, p in enumerate(recording)]
    picked = F.select_frames(SimpleNamespace(usable=lambda segment=1: rows), 1, F.SfmConfig())
    assert 5 not in picked and picked == list(range(48, 148))
    assert F.select_frames(frames([None] * 40), 1, F.SfmConfig()) == list(range(40))
    assert F.select_frames(frames(["settle"] * 30 + ["scan"] * 19), 1, F.SfmConfig()) == list(range(49))


# --------------------------------------------------------------------------- masks of several labels

def test_mask_of_several_labels_keeps_every_outline_out():
    labels = np.zeros((60, 100), np.uint8)
    labels[20:40, 30:60] = 1                                # the object in front of the scene
    labels[:, 85:] = 2                                      # a hand at the edge
    labels[50:, :20] = 3
    single = F.segment_mask(labels, 1, erode=0.02)          # radius 2 px
    assert single[22:38, 32:58].all() and not single[20:22].any() and single.sum() == 16 * 26
    both = F.segment_mask(labels, (0, 1), erode=0.02)
    assert both.dtype == np.uint8 and set(np.unique(both)) == {0, 1}
    assert np.array_equal(both, F.segment_mask(labels, 0, erode=0.02) | single)
    assert both[25:35, 40:50].all() and both[5, 5]                       # object interior and scene
    assert not both[18:22, 30:60].any() and not both[20:40, 28:32].any()   # the outline between them
    assert not both[:, 83:].any() and not both[48:, :20].any()           # hand and uncertain with a margin
    assert np.array_equal(F.segment_mask(labels, 1, erode=0.0), (labels == 1).astype(np.uint8))
    assert F.segment_labels("focus") == (1,) and F.segment_labels(0) == (0,)
    assert F.segment_labels(("focus", "background")) == (0, 1) == F.segment_labels([1, 0, 1])


def test_one_label_keeps_its_identity_in_the_pose_problem(tmp_path, monkeypatch):
    """The cache fingerprint is built from the ``segment`` value handed to ``prepare`` and
    ``_fingerprint``: an int for one label as before the change, a tuple only for several."""
    seen = []

    class Stop(Exception):
        pass

    def prepare(obs, frame_ids, segment, work, config):
        seen.append(segment)
        raise Stop()

    sfm = module("sfm")
    monkeypatch.setattr(sfm, "prepare", prepare)
    for segment in ("focus", 1, ("background", "focus"), 0):
        with pytest.raises(Stop):
            sfm.run_sfm(None, segment, tmp_path, frame_ids=[0, 1, 2])
    assert seen == [1, 1, (0, 1), 0] and [type(s) for s in seen] == [int, int, tuple, int]


def test_a_mapper_that_builds_no_model_is_a_refusal_not_a_crash(tmp_path, monkeypatch):
    """COLMAP 4's mapper exits with an error when it builds no model at all; that is "too few views
    connect", with the diagnosis written, and any other failure of a COLMAP step is still an error."""
    sfm = module("sfm")
    errors = module("errors")
    from scanforge_server.tools import ToolError

    obs = SimpleNamespace(K_for=lambda size: K, revision="r")
    def prepare(obs, ids, segment, work, config):
        for folder in ("images", "masks"):
            (Path(work) / folder).mkdir(parents=True, exist_ok=True)
        return list(ids), SIZE

    monkeypatch.setattr(sfm, "prepare", prepare)
    fake_colmap = tmp_path / "colmap.exe"
    fake_colmap.write_bytes(b"not a program")                # the cache fingerprint reads the executable
    monkeypatch.setattr(sfm, "colmap_executable", lambda: fake_colmap)
    monkeypatch.setattr(sfm, "database_summary", lambda *a, **k: None)
    failing = {"step": "mapper"}

    def run(command, log, **kwargs):
        if command[1] == failing["step"]:
            raise ToolError("colmap.exe failed (exit 1): E20261114 16:44:27 sfm.cc:310] Failed to create any sparse model; "
                            "see colmap.log" if failing["step"] == "mapper" else "colmap.exe failed (exit 1): out of memory")

    monkeypatch.setattr(sfm, "run", run)
    with pytest.raises(errors.NotReconstructable, match="too few views of the chosen segment connect \\(0 of 12\\)"):
        sfm.run_sfm(obs, 1, tmp_path / "a", frame_ids=range(12), reuse=False)
    assert (tmp_path / "a" / "diagnosis.json").is_file()
    failing["step"] = "exhaustive_matcher"
    with pytest.raises(ToolError, match="out of memory"):
        sfm.run_sfm(obs, 1, tmp_path / "b", frame_ids=range(12), reuse=False)


def test_gyro_pairs_are_the_views_that_look_the_same_way_and_the_views_beside_them_in_time():
    """Each view is paired with the views whose viewing direction is nearest, also across a loop of the
    walk, and with its neighbours in time; a view without attitude means every pair."""
    capture = Capture(walk())                                    # 3 rings of 12 views, 30 deg apart round, ~20 deg up
    ids = sorted(capture.cameras)
    pairs = F.gyro_pairs(capture, ids, max_angle_deg=1.0, nearest=2, neighbours=1)
    assert pairs == sorted(set(pairs)) and all(a < b for a, b in pairs)
    assert all((i, i + 1) in pairs for i in ids[:-1])                    # neighbours in time, across the rings too
    assert {(0, 12), (0, 23)} <= set(pairs)                               # the ring above, 11 and 19 deg round: 12 and 23 views later
    assert len(pairs) < len(ids) * (len(ids) - 1) // 2 // 5
    everything = F.gyro_pairs(capture, ids, max_angle_deg=1.0, nearest=len(ids), neighbours=0)
    assert len(everything) == len(ids) * (len(ids) - 1) // 2
    assert F.gyro_pairs(capture, ids[:12], max_angle_deg=1.0, nearest=30, neighbours=10) == [(a, b) for a in range(12) for b in range(a + 1, 12)]
    # By angle: exactly the pairs whose viewing directions lie under the limit (here the ring above, 11 deg round,
    # but not the next view of the same ring, 30 deg round) ...
    z = {i: R[:, 2] for i, R in A.camera_rotations(capture, ids).items()}
    angle = {(a, b): np.degrees(np.arccos(np.clip(z[a] @ z[b], -1, 1))) for a in ids for b in ids if a < b}
    wide = F.gyro_pairs(capture, ids, max_angle_deg=25.0, nearest=0, neighbours=0)
    assert set(wide) == {p for p, deg in angle.items() if deg < 25.0}
    assert (0, 12) in wide and (0, 1) not in wide
    # ... and every pair under 180 deg is every pair.
    assert len(F.gyro_pairs(capture, ids, max_angle_deg=180.0, nearest=0, neighbours=0)) == len(everything)
    # A dropped attitude sample: that view is matched with every other, the rest as before.
    dropped = F.gyro_pairs(Capture(walk(), with_attitude=set(ids) - {5}), ids, max_angle_deg=1.0, nearest=2, neighbours=1)
    assert {(a, b) for a, b in dropped if 5 not in (a, b)} >= {(a, b) for a, b in pairs if 5 not in (a, b)}
    assert sorted(b if a == 5 else a for a, b in dropped if 5 in (a, b)) == [i for i in ids if i != 5]
    assert F.gyro_pairs(Capture(walk(), with_attitude={7}), ids, max_angle_deg=1.0, nearest=2, neighbours=1) is None


def test_gyro_pairs_are_matched_from_a_list_and_all_pairs_when_they_do_not_connect(tmp_path, monkeypatch):
    """COLMAP matches the listed pairs (its matches_importer); a model that registers too few views is
    followed by all pairs and the mapper once more, and without attitude all pairs are matched at once.
    The other pair choices are named as before, so their cached solves stay valid."""
    sfm = module("sfm")
    errors = module("errors")
    from scanforge_server.tools import ToolError

    assert sfm.config_identity(sfm.SfmConfig()) == sfm.config_identity(sfm.SfmConfig(gyro_nearest=5))
    assert "gyro_nearest" not in sfm.config_identity(sfm.SfmConfig())
    assert "gyro_max_angle_deg" not in sfm.config_identity(sfm.SfmConfig())
    assert sfm.config_identity(sfm.SfmConfig(pairs="gyro")) != sfm.config_identity(sfm.SfmConfig(pairs="gyro", gyro_nearest=5))
    [command] = sfm._matcher(str(tmp_path / "db"), sfm.SfmConfig(pairs="gyro"))
    assert command[:3] == ["matches_importer", "--database_path", str(tmp_path / "db")]
    assert command[command.index("--match_list_path") + 1] == str(tmp_path / sfm.PAIRS_FILE)
    assert command[command.index("--match_type") + 1] == "pairs"
    assert sfm._matcher("db", sfm.SfmConfig(pairs="gyro"), exhaustive=True)[0][0] == "exhaustive_matcher"

    capture = Capture(walk())
    obs = SimpleNamespace(K_for=lambda size: K, revision="r", manifest=capture.manifest)

    def prepare(obs, ids, segment, work, config):
        for folder in ("images", "masks"):
            (Path(work) / folder).mkdir(parents=True, exist_ok=True)
        for i in ids:
            (Path(work) / "images" / f"f_{i:06d}.jpg").write_bytes(b"jpg")
        return list(ids), SIZE

    monkeypatch.setattr(sfm, "prepare", prepare)
    fake_colmap = tmp_path / "colmap.exe"
    fake_colmap.write_bytes(b"not a program")
    monkeypatch.setattr(sfm, "colmap_executable", lambda: fake_colmap)
    monkeypatch.setattr(sfm, "database_summary", lambda *a, **k: None)
    steps = []

    def run(command, log, **kwargs):
        steps.append(command[1])
        if command[1] == "mapper":
            raise ToolError("colmap.exe failed (exit 1): Failed to create any sparse model")

    monkeypatch.setattr(sfm, "run", run)
    gyro = sfm.SfmConfig(pairs="gyro")
    ids = sorted(capture.cameras)
    with pytest.raises(errors.NotReconstructable):
        sfm.run_sfm(obs, (0, 1), tmp_path / "a", config=gyro, frame_ids=ids, reuse=False)
    assert steps == ["feature_extractor", "matches_importer", "mapper", "exhaustive_matcher", "mapper"]
    listed = (tmp_path / "a" / sfm.PAIRS_FILE).read_text(encoding="utf-8").splitlines()
    assert listed[0] == "f_000000.jpg f_000001.jpg"
    assert [tuple(int(n[2:8]) for n in line.split()) for line in listed] == sfm.gyro_pairs(
        capture, ids, gyro.gyro_max_angle_deg, gyro.gyro_nearest, gyro.gyro_neighbours)
    steps.clear()
    obs.manifest = Capture(walk(), with_attitude={3}).manifest
    with pytest.raises(errors.NotReconstructable):
        sfm.run_sfm(obs, (0, 1), tmp_path / "a", config=gyro, frame_ids=ids, reuse=False)
    assert steps == ["feature_extractor", "exhaustive_matcher", "mapper"]
    assert not (tmp_path / "a" / sfm.PAIRS_FILE).exists()               # no stale list beside a solve of all pairs

    # A mapper that builds a model: what was matched is recorded, an unchanged problem is reused, and a
    # changed attitude (another pair list) is solved again. Too small a first model: all pairs, mapped again.
    registered = {"count": len(ids)}

    def run_ok(command, log, **kwargs):
        steps.append(command[1])
        if command[1] == "mapper":
            (Path(command[command.index("--output_path") + 1]) / "0").mkdir(parents=True)

    def read(text_dir, K_, size):
        n = registered["count"]
        return sfm.SfmResult(tuple(size), K, {i: np.eye(4) for i in ids[:n]}, np.zeros((5, 3)), np.ones(5),
                             {i: (np.zeros((5, 2)), np.arange(5)) for i in ids[:n]})

    monkeypatch.setattr(sfm, "run", run_ok)
    monkeypatch.setattr(sfm, "_read", read)
    obs.manifest = capture.manifest
    steps.clear()
    solved = sfm.run_sfm(obs, (0, 1), tmp_path / "c", config=gyro, frame_ids=ids, reuse=True)
    assert steps == ["feature_extractor", "matches_importer", "mapper", "model_converter"]
    assert solved.stats["pairs"] == "gyro" and solved.stats["pairs_requested"] == "gyro"
    assert solved.stats["pairs_listed"] == len(listed)
    steps.clear()
    sfm.run_sfm(obs, (0, 1), tmp_path / "c", config=gyro, frame_ids=ids, reuse=True)
    assert steps == []                                                   # reused
    obs.manifest = Capture(walk(), with_attitude=set(ids) - {4}).manifest
    sfm.run_sfm(obs, (0, 1), tmp_path / "c", config=gyro, frame_ids=ids, reuse=True)
    assert steps[:2] == ["feature_extractor", "matches_importer"]       # another list, another problem
    obs.manifest = capture.manifest
    registered["count"] = len(ids) // 2
    steps.clear()
    solved = sfm.run_sfm(obs, (0, 1), tmp_path / "d", config=gyro, frame_ids=ids, reuse=False)
    assert steps == ["feature_extractor", "matches_importer", "mapper", "model_converter",
                     "exhaustive_matcher", "mapper", "model_converter"]
    assert solved.stats["pairs"] == {"first": "gyro", "then": "exhaustive", "models_from_gyro_pairs": [
        {"model": "0", "frames": len(ids) // 2, "points": 5}]}


# --------------------------------------------------------------------------- the gyro

def test_attitude_conventions_on_a_phone_lying_flat():
    """Screen up on a table, the device axes are the reference axes: the attitude is the
    identity, gravity reads (0, 0, -1), and the back camera looks straight down."""
    obs = SimpleNamespace(manifest={"frames": [
        {"id": 4, "capture_metadata": {"attitude": [0.0, 0.0, 0.0, 1.0], "gravity": [0.0, 0.0, -1.0]}},
        {"id": 5, "capture_metadata": {"attitude": [0.0, 0.0, 0.0, 0.0]}},       # no reading
        {"id": 6, "capture_metadata": {}}, {"id": 7}]})
    rotations = A.camera_rotations(obs)
    assert sorted(rotations) == [4]
    assert np.allclose(rotations[4] @ [0, 0, 1.0], [0, 0, -1.0])            # camera forward is down
    assert np.allclose(rotations[4] @ [1.0, 0, 0], [0, -1.0, 0])            # image right is -y of the device
    assert A.camera_rotations(SimpleNamespace()) == {} and A.camera_rotations(obs, [5, 6]) == {}
    q = Rotation.from_euler("xyz", [20, -35, 110], degrees=True)
    assert np.allclose(A.quaternion_matrix(q.as_quat()), q.as_matrix())
    assert np.allclose(A.angle_deg(q.as_matrix()), np.degrees(q.magnitude()))


def test_gyro_agrees_with_true_poses_of_a_static_scene_in_any_gauge():
    capture = Capture(walk())
    rotations = A.camera_rotations(capture)
    for i, row in enumerate(capture.manifest["frames"]):                # the recorded gravity is M^T (0, 0, -1)
        M = Rotation.from_quat(row["capture_metadata"]["attitude"]).as_matrix()
        assert np.allclose(M.T @ [0, 0, -1.0], row["capture_metadata"]["gravity"])
    exact = A.agreement(capture.cameras, rotations)
    assert exact["frames"] == 36 and exact["step_deg"]["p90"] < 1e-4 and exact["tilt_deg"]["p90"] < 1e-4
    assert 25 < exact["phone_step_deg"] < 35                           # 30 deg of walk between neighbours
    assert np.allclose(A.up_direction(capture.cameras, rotations), UP, atol=1e-6)
    # The scene frame is the solver's choice: another gauge changes nothing but the up vector's coordinates.
    gauge = np.eye(4)
    gauge[:3, :3] = Rotation.from_euler("xyz", [40, -70, 15], degrees=True).as_matrix()
    moved = {i: T @ np.linalg.inv(gauge) for i, T in capture.cameras.items()}
    other = A.agreement(moved, rotations)
    assert other["step_deg"]["p90"] < 1e-4 and other["tilt_deg"]["p90"] < 1e-4
    assert np.allclose(A.up_direction(moved, rotations), gauge[:3, :3] @ UP, atol=1e-6)
    assert A.agreement({i: capture.cameras[i] for i in range(5)}, rotations) is None


@pytest.mark.parametrize("error_deg", [0.5, 3.0])
def test_gyro_measures_a_known_pose_error(error_deg):
    capture = Capture(walk())
    rotations = A.camera_rotations(capture)
    rng = np.random.default_rng(0)
    wrong = {}
    for i, T in capture.cameras.items():                    # every camera turned by ``error_deg`` about a random axis
        axis = rng.normal(size=3)
        E = np.eye(4)
        E[:3, :3] = Rotation.from_rotvec(np.radians(error_deg) * axis / np.linalg.norm(axis)).as_matrix()
        wrong[i] = E @ T
    result = A.agreement(wrong, rotations)
    # Two independent errors of e between neighbours: between 0 and 2 e, about 1.3 e in the middle.
    assert 0.9 * error_deg < result["step_deg"]["median"] < 1.7 * error_deg
    assert 0.3 * error_deg < result["tilt_deg"]["median"] < 1.2 * error_deg


def test_gyro_says_nothing_about_an_object_turned_in_the_hand():
    """The phone holds still, the object turns: its true poses 'disagree' with the gyro by the
    object's own rotation. That is why the check is only made on a solve of the static scene."""
    capture = Capture(hold(), turn())
    rotations = A.camera_rotations(capture)
    object_poses = {i: T @ capture.object_in_scene(i) for i, T in capture.cameras.items()}
    assert A.agreement(object_poses, rotations)["step_deg"]["median"] > 20
    assert A.agreement(capture.cameras, rotations)["step_deg"]["p90"] < 1e-4


def test_phone_turn_separates_walking_round_from_holding_still():
    walking, holding = Capture(walk()), Capture(hold())
    walked = A.phone_turn(A.camera_rotations(walking))
    held = A.phone_turn(A.camera_rotations(holding))
    assert walked["turn_deg"] > 100 and held["turn_deg"] < 6 and held["frames"] == 36
    assert A.phone_turn(A.camera_rotations(walking), frame_ids=[0, 1, 2]) is None      # too few to say
    assert A.phone_turn({}) is None


def test_front_camera_is_read_through_its_own_axes():
    """The front camera looks the other way and its image is turned against the back camera's. Read
    through its own axes the attitude agrees with the true poses; through the back camera's it is
    off by tens of degrees, which is what a solve with wrong axes would show (and be rejected for)."""
    capture = Capture(walk(), position="front")
    rotations = A.camera_rotations(capture)
    exact = A.agreement(capture.cameras, rotations)
    assert exact["step_deg"]["p90"] < 1e-4 and exact["tilt_deg"]["p90"] < 1e-4
    assert np.allclose(A.up_direction(capture.cameras, rotations), UP, atol=1e-6)
    as_back = {i: R @ A.camera_axes(capture) @ A.DEVICE_TO_CAMERA.T for i, R in rotations.items()}
    wrong = A.agreement(capture.cameras, as_back)
    assert wrong["step_deg"]["median"] > 10 and wrong["tilt_deg"]["median"] > 10
    # How far the phone turned does not depend on the axes: the capture style is told apart either way.
    assert A.phone_turn(as_back)["turn_deg"] == pytest.approx(A.phone_turn(rotations)["turn_deg"], abs=1e-6)


def test_camera_without_known_axes_gives_no_rotations(tmp_path, monkeypatch):
    capture = Capture(walk(), position="external")
    assert A.camera_axes(capture) is None and A.camera_rotations(capture) == {}
    patch_solver(monkeypatch, capture)
    _, record = module("stationary").solve_poses(capture, 1, tmp_path / "sfm", config(), reuse=True)
    assert [c[:2] for c in capture.calls] == [(1, "anchors")]
    assert record["used"] == "object" and "axes are not known" in record["reason"]
    # A dataset that does not name its camera is the phone's back camera.
    unnamed = SimpleNamespace(manifest={"frames": capture.manifest["frames"]})
    assert np.allclose(A.camera_axes(unnamed), A.DEVICE_TO_CAMERA) and len(A.camera_rotations(unnamed)) == 36


def test_gyro_vouches_only_for_poses_that_carry_an_attitude(tmp_path, monkeypatch):
    """A third of the frames with an attitude cannot approve the other two thirds."""
    capture = Capture(walk(), with_attitude=set(range(12)))
    rotations = A.camera_rotations(capture)
    assert sorted(rotations) == list(range(12))
    wrong = dict(capture.cameras)
    for i in range(12, 36):                                 # every pose without an attitude is 40 deg off
        E = np.eye(4)
        E[:3, :3] = Rotation.from_euler("y", 40.0, degrees=True).as_matrix()
        wrong[i] = E @ wrong[i]
    result = A.agreement(wrong, rotations)
    assert result["step_deg"]["p90"] < 1e-4                 # the checked part is right, and that is all it says
    assert result["frames"] == 12 and result["poses"] == 36 and result["pairs"] == 11
    assert result["coverage"] == pytest.approx(1 / 3)
    # Poses that follow each other are compared; a pose without attitude is not bridged.
    every_other = {i: R for i, R in A.camera_rotations(Capture(walk())).items() if i % 2 == 0}
    assert A.agreement(capture.cameras, every_other) is None

    # The decision: too few working frames with an attitude are no attitude ...
    patch_solver(monkeypatch, capture)
    stationary = module("stationary")
    _, record = stationary.solve_poses(capture, 1, tmp_path / "sfm", config(), reuse=True)
    assert [c[:2] for c in capture.calls] == [(1, "anchors")] and record["phone_turn"] is None
    assert "only 12 of the 36 working frames carry a phone attitude" in record["reason"]
    # ... and a scene solve of which too few poses can be checked is not used.
    part, scene = stationary.scene_poses(capture, 1, sorted(capture.cameras), rotations, tmp_path / "scene", config())
    assert part is None and "only 12 of the scene's 36 poses carry a phone attitude" in scene["rejected"]
    most = {i: R for i, R in A.camera_rotations(Capture(walk())).items() if i < 30}      # 30 of 36: enough
    part, scene = stationary.scene_poses(capture, 1, sorted(capture.cameras), most, tmp_path / "scene", config())
    assert part is not None and scene["gyro"]["coverage"] == pytest.approx(30 / 36)


@pytest.mark.skipif(not (REAL / "work/scene_cap8/sfm/sfm.npz").is_file(), reason="the real stationary recording is not here")
def test_conventions_hold_on_the_real_stationary_recording():
    """cap8: the recorded gravity fixes which rotation the quaternion is, and a background pose
    solve of the recording fixes the device -> camera axes (measured 0.30 deg; any other of the
    24 axis maps is above 2 deg)."""
    job = REAL / "jobs/20261110-192619-9ed4c1"
    revision = json.loads((job / "prepared/current.json").read_text())["revision"]
    obs = SimpleNamespace(manifest=json.loads((job / "prepared" / revision / "manifest.json").read_text()))
    rows = [r["capture_metadata"] for r in obs.manifest["frames"]]
    M = np.stack([A.quaternion_matrix(r["attitude"]) for r in rows])
    gravity = np.array([r["gravity"] for r in rows])
    predicted = np.einsum("nji,j->ni", M, [0.0, 0.0, -1.0])            # M^T (0, 0, -1)
    angle = np.degrees(np.arccos(np.clip((predicted * gravity).sum(1) / np.linalg.norm(gravity, axis=1), -1, 1)))
    assert angle.max() < 0.01
    solved = F.SfmResult.load(REAL / "work/scene_cap8/sfm/sfm.npz")
    rotations = A.camera_rotations(obs)
    assert A.agreement(solved.poses, rotations)["step_deg"]["median"] < 0.5
    swapped = {i: R @ A.DEVICE_TO_CAMERA @ np.diag([1.0, -1.0, -1.0]) for i, R in rotations.items()}   # image x = +device x
    assert A.agreement(solved.poses, swapped)["step_deg"]["median"] > 2.0
    assert A.phone_turn(rotations, sorted(solved.poses))["turn_deg"] > 100


# --------------------------------------------------------------------------- which pose solve

def test_in_hand_capture_stays_on_the_object_path(tmp_path, monkeypatch):
    capture = Capture(hold(), turn())
    patch_solver(monkeypatch, capture)
    solved, record = module("stationary").solve_poses(capture, 1, tmp_path / "sfm", config(), cancel=None,
                                                      reuse=True, progress=None)
    # One solve, of the object's own pixels, asked for exactly as before this decision existed.
    assert capture.calls == [(1, "anchors", ["cancel", "config", "progress", "reuse"])]
    assert record["used"] == "object" and record["scene"] is None and record["phone_turn"]["turn_deg"] < 6
    assert "turned in front of it" in record["reason"] and len(solved.points) == 600


def test_dataset_without_attitude_stays_on_the_object_path(tmp_path, monkeypatch):
    capture = Capture(walk(), with_attitude=False)
    patch_solver(monkeypatch, capture)
    capture.usable = None                                    # the frames are not even looked at
    _, record = module("stationary").solve_poses(capture, 1, tmp_path / "sfm", config(), reuse=True)
    assert capture.calls == [(1, "anchors", ["cancel", "config", "progress", "reuse"])]
    assert record["used"] == "object" and record["phone_turn"] is None and "no phone attitude" in record["reason"]


def test_stationary_capture_is_posed_from_the_scene(tmp_path, monkeypatch):
    capture = Capture(walk())
    patch_solver(monkeypatch, capture)
    solved, record = module("stationary").solve_poses(capture, 1, tmp_path / "sfm", config(), reuse=True)
    # One solve, of background and object together, for the frames the object path would use, in its own folder.
    assert capture.calls == [((0, 1), "scene", ["cancel", "config", "frame_ids", "progress", "reuse"])]
    assert capture.pairs == ["gyro"]                                     # the phone's attitude chooses the pairs
    assert record["used"] == "scene" and record["phone_turn"]["turn_deg"] > 100
    assert record["scene"]["gyro"]["step_deg"]["median"] < 0.01 and "rejected" not in record["scene"]
    assert record["scene"]["motion"]["baseline_ratio"] > 1.0             # the camera travelled further than it stood away
    # What is handed on has the scene's poses and only the object's points.
    full = capture.scene_solve()
    assert all(np.allclose(solved.poses[i], full.poses[i]) for i in full.poses)
    assert solved.stats["segment_points"] == len(solved.points) and 300 < len(solved.points) < 600     # the base is never seen
    from_axis = np.linalg.norm(np.cross(solved.points / UNITS_PER_METRE - tilt()[:3, 3], UP), axis=1)
    assert from_axis.max() < RADIUS + 0.012                              # nothing of the table top around it
    for i, (xy, index) in solved.observations.items():
        px = np.rint(xy).astype(int)
        assert (capture.label[i][px[:, 1], px[:, 0]] == 1).all() and index.max() < len(solved.points)


@pytest.mark.parametrize("fault", ["gyro", "no solve", "no object points"])
def test_scene_that_cannot_pose_the_object_falls_back_to_its_own_pixels(tmp_path, monkeypatch, fault):
    capture = Capture(walk())

    def solver(obs, segment, work, **kwargs):
        result = capture.run_sfm(obs, segment, work, **kwargs)
        if segment != (0, 1):
            return result
        if fault == "no solve":                             # the error class the code under test catches now
            raise module("errors").NotReconstructable(
                "The camera poses could not be solved: too few views of the chosen segment connect (4 of 36)")
        if fault == "gyro":                                 # a solve that registered everything at wrong rotations
            rng = np.random.default_rng(5)
            for i, T in result.poses.items():
                E = np.eye(4)
                E[:3, :3] = Rotation.from_rotvec(np.radians(4.0) * rng.normal(size=3)).as_matrix()
                result.poses[i] = E @ T
        if fault == "no object points":                     # a smooth object: every tracked point is on the table
            keep = np.arange(6000)
            result.observations = {i: (xy[index < 6000], index[index < 6000]) for i, (xy, index) in result.observations.items()}
            result.points, result.point_error_px = result.points[keep], result.point_error_px[keep]
        return result

    patch_solver(monkeypatch, capture, solver)
    solved, record = module("stationary").solve_poses(capture, 1, tmp_path / "sfm", config(), reuse=True)
    assert [c[:2] for c in capture.calls] == [((0, 1), "scene"), (1, "anchors")]
    assert capture.pairs == ["gyro", "anchors"]                          # the object turns against the phone: anchor pairs
    assert record["used"] == "object" and len(solved.points) == 600
    expected = {"gyro": "disagree with the phone's gyro", "no solve": "could not be solved",
                "no object points": "too few surface points on the object"}[fault]
    assert expected in record["scene"]["rejected"] and expected in record["reason"]
    assert "posed from its own pixels" in record["reason"]


def test_solve_of_scene_and_object_that_follows_the_object_is_not_reused(tmp_path, monkeypatch):
    """The phone walks and the object is turned in the hand as well. The solve of both labels then follows
    the object and the gyro rejects it. It is not handed on as the object's solve (that reuse was removed on
    2026-11-16: on the one ground-truth recording that reached it, the handed-on poses were 43 deg off): the
    object is solved again from its own pixels."""
    capture = Capture(walk(), turn())

    def solver(obs, segment, work, **kwargs):
        capture.calls.append((segment, Path(work).name))
        return capture.object_solve()                       # the object's frame, whichever labels were asked for

    patch_solver(monkeypatch, capture, solver)
    solved, record = module("stationary").solve_poses(capture, 1, tmp_path / "sfm", config(), reuse=True)
    assert record["used"] == "object" and "disagree with the phone's gyro" in record["scene"]["rejected"]
    assert capture.calls == [((0, 1), "scene"), (1, "anchors")] and "posed from its own pixels" in record["reason"]


def test_standing_object_is_posed_from_its_own_pixels_first_when_the_gyro_agrees(tmp_path, monkeypatch):
    """A walk round a standing object: the in-hand solve (object pixels, anchor pairs) first, checked by the gyro;
    the scene is not solved at all (2026-12-15: its poses fit the room, not the object)."""
    capture = Capture(walk())
    patch_solver(monkeypatch, capture)
    solved, record = module("stationary").solve_poses(capture, 1, tmp_path / "sfm",
                                                      config(standing_object_first=True), reuse=True)
    assert [c[:2] for c in capture.calls] == [(1, "anchors")] and capture.pairs == ["anchors"]
    assert record["used"] == "object" and record["standing"] is True and record["scene"] is None
    assert record["object_first"]["gyro"]["step_deg"]["median"] < 0.01 and "rejected" not in record["object_first"]
    assert "posed from its own pixels" in record["reason"] and "standing still" in record["reason"]
    assert len(solved.points) == 600


def test_standing_object_whose_own_poses_disagree_with_the_gyro_gets_the_scene_solve(tmp_path, monkeypatch):
    capture = Capture(walk())

    def solver(obs, segment, work, **kwargs):
        result = capture.run_sfm(obs, segment, work, **kwargs)
        if segment == 1:                                    # a flake: registered everything at wrong rotations
            rng = np.random.default_rng(5)
            for i, T in result.poses.items():
                E = np.eye(4)
                E[:3, :3] = Rotation.from_rotvec(np.radians(4.0) * rng.normal(size=3)).as_matrix()
                result.poses[i] = E @ T
        return result

    patch_solver(monkeypatch, capture, solver)
    _, record = module("stationary").solve_poses(capture, 1, tmp_path / "sfm", config(standing_object_first=True),
                                                 reuse=True)
    assert [c[:2] for c in capture.calls] == [(1, "anchors"), ((0, 1), "scene")]
    assert record["used"] == "scene" and "disagree with the phone's gyro" in record["object_first"]["rejected"]


def test_standing_object_posed_from_its_own_pixels_and_refused_later_is_built_from_the_scene(tmp_path, monkeypatch):
    pipeline, errors = module("pipeline"), module("errors")
    attempts = []

    def attempt(obs, out, config, *, state=None, forced=None, object_first=None, **kw):
        attempts.append((config.standing_object_first, forced, object_first))
        if config.standing_object_first:
            state["pose_source"] = {"used": "object", "standing": True, "phone_turn": {"turn_deg": 150.0},
                                    "scene": None, "object_first": {"gyro": {}}, "reason": "walked"}
            raise errors.NotReconstructable("Only 9 of 36 views agree on the object's outline")
        return {"pose_source": {"used": "scene", "object_first": object_first}}

    monkeypatch.setattr(pipeline, "_reconstruct", attempt)
    report = pipeline.reconstruct(None, tmp_path, config(standing_object_first=True))
    assert [a[0] for a in attempts] == [True, False] and attempts[1][1] is None
    assert report["pose_source"]["used"] == "scene"
    assert "9 of 36" in report["pose_source"]["object_first"]["refused"]


def test_tracks_tell_an_object_that_stood_still_from_one_that_moved(tmp_path, monkeypatch):
    """The gyro vouches for the camera only. Points on a standing object are followed as long as the
    room's; points on an object that was turned fit the room's solve only between neighbouring views."""
    stationary = module("stationary")

    def solve_with_tracks(capture, object_views):
        """The capture's true scene poses with hand-made tracks: 100 room points seen in every view,
        200 object points each seen in ``object_views`` consecutive views (pixels on the right label)."""
        solved = capture.scene_solve()
        ids = sorted(solved.poses)
        observations = {}
        for k, fid in enumerate(ids):
            label = capture.label[fid]
            inside, outside = np.argwhere(label > 0)[:, ::-1], np.argwhere(label == 0)[:, ::-1]
            mine = np.array([p for p in range(200) if (k - p) % len(ids) < object_views], int)
            xy = np.concatenate([outside[np.linspace(0, len(outside) - 1, 100).astype(int)],
                                 inside[np.linspace(0, len(inside) - 1, len(mine)).astype(int)]]).astype(float)
            observations[fid] = (xy, np.concatenate([np.arange(100), 100 + mine]))
        solved.observations = observations
        solved.points, solved.point_error_px = solved.points[:300], solved.point_error_px[:300]
        return solved

    still = Capture(walk())
    spans = stationary.track_spans(solve_with_tracks(still, 30), still, 1)
    assert spans["object_points"] == 200 and spans["room_points"] == 100 and spans["room_span_views"] == 36
    assert spans["object_span_views"] >= 30 and spans["ratio"] > 0.5      # tracks that wrap round count as longer
    moved = Capture(walk())
    spans = stationary.track_spans(solve_with_tracks(moved, 4), moved, 1)
    assert spans["object_span_views"] == 4 and spans["ratio"] < 0.5
    # In the decision: the scene's poses agree with the gyro, and are still not taken.
    patch_solver(monkeypatch, moved, lambda obs, segment, work, **kw: (
        moved.calls.append((segment, Path(work).name)) or (solve_with_tracks(moved, 4) if segment == (0, 1) else moved.object_solve())))
    _, record = stationary.solve_poses(moved, 1, tmp_path / "sfm", config(), reuse=True)
    assert record["used"] == "object" and "did not stand still" in record["scene"]["rejected"]
    assert [c[0] for c in moved.calls] == [(0, 1), 1] and record["scene"]["tracks"]["ratio"] < 0.5
    # The same solve with long object tracks is taken as the standing object it then is.
    patch_solver(monkeypatch, still, lambda obs, segment, work, **kw: solve_with_tracks(still, 30))
    _, record = stationary.solve_poses(still, 1, tmp_path / "still", config(), reuse=True)
    assert record["used"] == "scene" and record["scene"]["tracks"]["ratio"] > 0.5
    # Too few points of either kind: nothing to compare, and the track test says nothing.
    few = solve_with_tracks(still, 30)
    few.observations = {fid: (xy[index >= 100], index[index >= 100]) for fid, (xy, index) in few.observations.items()}
    assert stationary.track_spans(few, still, 1) is None


def test_scene_poses_refused_at_a_later_step_get_the_objects_own_solve(tmp_path, monkeypatch):
    """Not only the outline consensus can refuse scene poses: the depth sensor and stereo can, steps
    later. Whatever refuses them, the object is then solved from its own pixels, once."""
    pipeline, errors = module("pipeline"), module("errors")
    attempts = []

    def attempt(obs, out, config, *, progress=None, cancel=None, reuse_sfm=True, state=None, forced=None, seen=None, pairs_retry=None):
        attempts.append(forced)
        if forced is None:
            state["pose_source"] = {"used": "scene", "phone_turn": {"turn_deg": 34.0}, "scene": {"gyro": {}}, "reason": "walked"}
            raise errors.NotReconstructable("The object could not be posed reliably: the depth sensor is a median 84 mm away")
        if forced.get("fail"):
            raise errors.NotReconstructable("Only 9 of 36 views agree on the object's outline")
        return {"pose_source": forced}

    monkeypatch.setattr(pipeline, "_reconstruct", attempt)
    report = pipeline.reconstruct(None, tmp_path, config())
    assert len(attempts) == 2 and attempts[0] is None and report["pose_source"]["used"] == "object"
    assert "84 mm" in report["pose_source"]["scene"]["rejected"] and "own pixels" in report["pose_source"]["reason"]

    # The second refusal is final and says what was tried; an object-posed capture is never retried.
    def twice(obs, out, config, *, state=None, forced=None, **kw):
        attempts.append(forced)
        if forced is None:
            state["pose_source"] = {"used": "scene", "phone_turn": {"turn_deg": 34.0}, "scene": {"gyro": {}}, "reason": "walked"}
        raise errors.NotReconstructable("Only 9 of 36 views agree on the object's outline")

    attempts.clear()
    monkeypatch.setattr(pipeline, "_reconstruct", twice)
    with pytest.raises(errors.NotReconstructable) as caught:
        pipeline.reconstruct(None, tmp_path, config())
    assert len(attempts) == 2 and "Pose source: the phone turned 34 deg" in str(caught.value)

    def held(obs, out, config, *, state=None, forced=None, **kw):
        attempts.append(forced)
        state["pose_source"] = {"used": "object", "phone_turn": {"turn_deg": 5.0}, "scene": None, "reason": "in hand"}
        raise errors.NotReconstructable("too few views connect (3 of 40)")

    attempts.clear()
    monkeypatch.setattr(pipeline, "_reconstruct", held)
    with pytest.raises(errors.NotReconstructable):
        pipeline.reconstruct(None, tmp_path, config())
    assert len(attempts) == 1


def test_refusal_after_a_walk_says_which_pose_source_was_tried(tmp_path, monkeypatch):
    """A refused capture writes no report; what was decided about the pose source goes into the refusal."""
    capture = Capture(walk())
    refusal = module("errors").NotReconstructable

    def solver(obs, segment, work, **kwargs):
        capture.calls.append((segment, Path(work).name))
        raise refusal("The camera poses could not be solved: too few views of the chosen segment connect (4 of 36)")

    patch_solver(monkeypatch, capture, solver)
    with pytest.raises(refusal) as caught:
        module("stationary").solve_poses(capture, 1, tmp_path / "sfm", config(), reuse=True)
    assert capture.calls == [((0, 1), "scene"), (1, "anchors")]
    text = str(caught.value)
    assert text.startswith("The camera poses could not be solved") and "Pose source: the phone turned" in text
    assert "the scene could not be solved" in text
    # In the hand nothing was decided, and the refusal is the solver's own.
    held = Capture(hold(), turn())
    patch_solver(monkeypatch, held, solver)
    with pytest.raises(refusal) as caught:
        module("stationary").solve_poses(held, 1, tmp_path / "held", config(), reuse=True)
    assert "Pose source" not in str(caught.value)


# --------------------------------------------------------------------------- the whole object path

def stereo_stand_in(capture, deeper=0.0):
    mvs = module("mvs")

    def run_mvs(obs, sfm_m, trusted, segment, work, **kwargs):
        # The stand-in solve used the true poses, so the true depth on the object is valid stereo depth;
        # ``deeper`` (metres) makes every view read the surface that much too far, as all views agree to.
        return [mvs.StereoView(i, K, trusted[i], np.where(capture.label[i] > 0, capture.true_depth[i] + deeper,
                                                          0).astype(np.float32),
                               capture.label[i] > 0) for i in trusted]

    return run_mvs


@pytest.mark.parametrize("held", [False, True], ids=["standing", "in hand"])
def test_one_stereo_rule_for_standing_and_hand_turned_objects(tmp_path, monkeypatch, held):
    """The pose route decides where the poses come from, not how stereo is used (2026-11-17). Depth that agrees
    with the solve's own points carves the outline shape where it keeps the outlines, standing or in the hand;
    depth that reads the surface 2 mm too deep in every view is not used on either route, and that is no
    objection to the poses: the model is the outline shape, and the report says why."""
    pipeline = module("pipeline")
    capture = Capture(hold(), turn()) if held else Capture(walk())
    route = "object" if held else "scene"
    patch_solver(monkeypatch, capture)
    monkeypatch.setattr(module("mvs"), "run_mvs", stereo_stand_in(capture))
    report = pipeline.reconstruct(capture, tmp_path / "good", config(stereo_keep_outline=True))
    stereo = report["stereo"]
    assert report["pose_source"]["used"] == route
    assert stereo["used"] and stereo["depth_trusted"] and not stereo["contradicted"]
    assert stereo["point_agreement"]["abs_median_mm"] < 0.3 and stereo["point_agreement"]["points"] > 200
    assert not stereo["contradicted"] and stereo["alarm_outline_iou"]["behind_m"] == config(stereo_keep_outline=True).stereo_behind
    # (36 views are all guard views here, so the restore has no independent view to work from; never the route.)
    assert stereo["kept_outline"] == {"skipped": "every trusted view is one of the guard's views"}
    assert stereo["behind_m"] == config(stereo_keep_outline=True).stereo_truncation
    assert report["surface"]["support_vertex_fraction"]["stereo"] > 0.5
    assert (tmp_path / "good" / "stereo_agreement.json").is_file()

    monkeypatch.setattr(module("mvs"), "run_mvs", stereo_stand_in(capture, deeper=0.002))
    report = pipeline.reconstruct(capture, tmp_path / "deep", config(stereo_keep_outline=True))
    stereo = report["stereo"]
    assert report["pose_source"]["used"] == route
    assert stereo["point_agreement"]["abs_median_mm"] == pytest.approx(2.0, abs=0.3)
    assert not stereo["used"] and not stereo["depth_trusted"] and "mm off" in stereo["refused"]
    assert "kept_outline" not in stereo and "contradicted" in stereo
    assert report["surface"]["support_vertex_fraction"]["stereo"] == 0
    assert any(w.startswith("Stereo depth was not used") for w in report["warnings"])
    assert not any("contradicted the outlines" in w for w in report["warnings"])

    # Without a limit the same depth is used (the outline restore and the guard are then all that judge it).
    report = pipeline.reconstruct(capture, tmp_path / "nolimit", config(stereo_keep_outline=True, stereo_max_point_gap_mm=None))
    assert report["stereo"]["depth_trusted"] and "refused" not in report["stereo"]


@pytest.mark.parametrize("held", [False, True], ids=["standing", "in hand"])
def test_default_merge_without_restore_still_records_the_pose_alarm(tmp_path, monkeypatch, held):
    """Since 2026-12-15 stereo is merged without the outline restore (and a standing object is posed from its own
    pixels first). The plain carve is then the pose alarm's verdict, and the report still carries it."""
    pipeline = module("pipeline")
    capture = Capture(hold(), turn()) if held else Capture(walk())
    patch_solver(monkeypatch, capture)
    monkeypatch.setattr(module("mvs"), "run_mvs", stereo_stand_in(capture))
    report = pipeline.reconstruct(capture, tmp_path / "plain", config(standing_object_first=True,
                                                                     stereo_keep_outline=False))
    stereo = report["stereo"]
    assert report["pose_source"]["used"] == "object" and bool(report["pose_source"].get("standing")) is not held
    assert stereo["used"] and stereo["contradicted"] is False and "kept_outline" not in stereo
    assert stereo["behind_m"] == stereo["alarm_outline_iou"]["behind_m"] == config().stereo_behind
    assert report["surface"]["support_vertex_fraction"]["stereo"] > 0.5


def test_uncertain_standing_scale_retries_scene_without_rescaling(tmp_path, monkeypatch):
    pipeline = module("pipeline")
    capture = Capture(walk())
    patch_solver(monkeypatch, capture)
    monkeypatch.setattr(module("mvs"), "run_mvs", stereo_stand_in(capture))
    measure = pipeline.S.metric_scale

    def uncertain_first(obs, sfm):
        metric = measure(obs, sfm)
        if len(capture.calls) == 1:
            metric["relative_block_se"] = 0.008
        return metric

    monkeypatch.setattr(pipeline.S, "metric_scale", uncertain_first)
    report = pipeline.reconstruct(capture, tmp_path / "retry", config(standing_object_first=True))
    source = report["pose_source"]
    assert source["used"] == "scene"
    assert source["object_first"]["scale_relative_block_se"] == 0.008
    assert "Unstable object scale" in source["object_first"]["refused"]
    assert abs(report["scale"]["metres_per_unit"] * UNITS_PER_METRE - 1) < 0.005


def test_standing_object_comes_back_as_a_model_without_its_underside(tmp_path, monkeypatch):
    pipeline, evaluate = module("pipeline"), module("evaluate")
    capture = Capture(walk())
    patch_solver(monkeypatch, capture)
    monkeypatch.setattr(module("mvs"), "run_mvs", stereo_stand_in(capture))
    out = tmp_path / "out"
    report = pipeline.reconstruct(capture, out, config())

    source = report["pose_source"]
    assert source["used"] == "scene" and "taken as an object standing still" in source["reason"]
    assert source["scene"]["gyro"]["step_deg"]["median"] < 0.01 and source["scene"]["gyro"]["coverage"] == 1.0
    assert [c[:2] for c in capture.calls] == [((0, 1), "scene")]            # no second pose solve
    assert report["consensus"]["trusted"] == 36 and report["consensus"]["trusted_iou"]["median"] > 0.9
    assert abs(report["scale"]["metres_per_unit"] * UNITS_PER_METRE - 1) < 0.005
    assert "static scene's frame" in report["frames"]["object"] and "gravity" in report["frames"]["display"]
    # Views from the upper hemisphere only: about half of the directions, and that is said, not hidden.
    assert 0.45 < report["coverage"]["sphere_fraction"] < 0.8
    surface = report["surface"]
    assert 0.2 < surface["unobserved_area_fraction"] < 0.6 and surface["unobserved_removed"] and not surface["watertight"]
    assert surface["support_vertex_fraction"]["unobserved"] == 0 and surface["support_vertex_fraction"]["stereo"] > 0.8
    assert report["stereo"]["used"]
    assert any("underside" in w and "never seen" in w for w in report["warnings"])
    assert not any("all the way round" in w for w in report["warnings"])    # no advice for an in-hand capture
    assert not any("only its outlines" in w for w in report["warnings"])    # stereo confirmed the surface

    vertices, faces, poses, trusted, _, _ = evaluate.load_result(out)
    truth = to_scene(capture.object.vertices)
    scores = gt_eval.compare(vertices, faces, truth, capture.object.faces, samples=20000)
    assert scores["accuracy"]["median_mm"] < 0.5 and scores["accuracy"]["p90_mm"] < 2.0
    # The model is in the room's frame and open below. The outline shape reaches under the table (no view
    # from above can carve there); that part is seen by nobody and is gone: the model ends at the table top.
    height = (vertices - tilt()[:3, 3]) @ UP
    assert height.max() == pytest.approx(BODY + RADIUS, abs=0.0015) and -0.001 < height.min() < 0.002
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    middle = mesh.triangles_center
    under = (np.linalg.norm(np.cross(middle - tilt()[:3, 3], UP), axis=1) < 0.6 * RADIUS) & ((middle - tilt()[:3, 3]) @ UP < 0.01)
    assert not under.any()
    # Display: up is the table's normal (gravity), to a fraction of a degree, so the object stands as it stood.
    with np.load(out / "registration.npz") as saved:
        T_display = saved["T_display"]
    assert np.allclose(T_display[:3, :3] @ UP, [0, 0, 1.0], atol=1e-6)
    extent = report["surface"]["extent_mm"]
    assert extent[2] == pytest.approx(1000 * (BODY + RADIUS), abs=4.5) and 58 < extent[0] < 76 and 58 < extent[1] < 76
    for name, record in report["files"].items():
        assert len((out / name).read_bytes()) == record["bytes"], name


def test_object_moved_while_the_phone_walked_is_posed_from_its_own_pixels(tmp_path, monkeypatch):
    """The phone turned, the scene's poses agree with the gyro, and the object's outlines do not
    fit them because the object was moved too. Only then is the second pose solve made."""
    pipeline, evaluate = module("pipeline"), module("evaluate")
    capture = Capture(walk(), slide())
    patch_solver(monkeypatch, capture)
    monkeypatch.setattr(module("mvs"), "run_mvs", stereo_stand_in(capture))
    report = pipeline.reconstruct(capture, tmp_path / "out", config())
    assert [c[:2] for c in capture.calls] == [((0, 1), "scene"), (1, "anchors")]
    source = report["pose_source"]
    assert source["used"] == "object" and "views agree on the object's outline" in source["scene"]["rejected"]
    assert "probably moved in the room" in source["reason"] and source["scene"]["gyro"]["step_deg"]["median"] < 0.01
    assert "segment's own frame" in report["frames"]["object"] and "guess" in report["frames"]["display"]
    assert report["consensus"]["trusted"] == 36
    vertices, faces, *_ = evaluate.load_result(tmp_path / "out")
    scores = gt_eval.compare(vertices, faces, to_scene(capture.object.vertices), capture.object.faces, samples=20000)
    assert scores["accuracy"]["median_mm"] < 0.5


def test_object_points_scattered_under_scene_poses_send_the_object_to_its_own_pixels(tmp_path, monkeypatch):
    """Scene poses that the gyro confirms, and some of the object's surface points metres away from the rest:
    it was carried about, and its tracks were triangulated wherever they met. The box of such points must
    not be carved (it stopped a run); the views say how large the object is, and the object is posed from
    its own pixels."""
    pipeline, verify = module("pipeline"), module("verify")
    capture = Capture(walk(), slide())

    def solver(obs, segment, work, **kwargs):
        capture.calls.append((segment, Path(work).name, sorted(kwargs)))
        if segment != (0, 1):
            return capture.object_solve()
        solved = capture.scene_solve()                       # the object's 600 points come last
        solved.points[-60:] += np.random.default_rng(5).normal(0, 1.5 * UNITS_PER_METRE, (60, 3))
        return solved

    patch_solver(monkeypatch, capture, solver)
    monkeypatch.setattr(module("mvs"), "run_mvs", stereo_stand_in(capture))
    carved = []
    consensus = verify.consensus
    monkeypatch.setattr(verify, "consensus", lambda views, lo, hi, **k: carved.append(float((hi - lo).max())) or consensus(views, lo, hi, **k))
    report = pipeline.reconstruct(capture, tmp_path / "out", config())
    source = report["pose_source"]
    assert [c[:2] for c in capture.calls] == [((0, 1), "scene"), (1, "anchors")]
    assert source["used"] == "object" and "spread over" in source["scene"]["rejected"] and "did not stand still" in source["scene"]["rejected"]
    assert source["object_spread"]["points_box_m"] > 4 * source["object_spread"]["shown_size_m"] > 0.2
    assert len(carved) == 1 and carved[0] < 0.5              # only the object's own box was ever carved
    assert report["consensus"]["trusted"] == 36


def test_symmetric_object_that_turns_while_the_phone_walks_passes_both_checks(tmp_path, monkeypatch):
    """A known limit, pinned down: what gyro and outlines cannot see. A solid of revolution turns
    about its axis while the phone walks round it: the room's poses agree with the gyro and the
    outlines agree with them, so the scene's poses are used although the object did not stand
    still. The shape is still right (it is the same from every side); what is lost is anything
    painted on it. With stereo finding nothing consistent on such a surface, the report says that
    only outlines carry the model."""
    pipeline, evaluate = module("pipeline"), module("evaluate")
    capture = Capture(walk(), spin(), shape=make_object(bump=False))
    patch_solver(monkeypatch, capture)
    monkeypatch.setattr(module("mvs"), "run_mvs", lambda *a, **k: [])       # moving detail: no consistent depth
    report = pipeline.reconstruct(capture, tmp_path / "out", config())
    assert [c[:2] for c in capture.calls] == [((0, 1), "scene")]
    source = report["pose_source"]
    assert source["used"] == "scene" and "checked by its outlines only" in source["reason"]
    assert not report["stereo"]["used"]
    assert any("only its outlines say that it kept still" in w for w in report["warnings"])
    vertices, faces, *_ = evaluate.load_result(tmp_path / "out")
    scores = gt_eval.compare(vertices, faces, to_scene(capture.object.vertices), capture.object.faces, samples=20000)
    assert scores["accuracy"]["median_mm"] < 1.0

    # The same turn of an object with a bump on its side: the bump is somewhere else in every view, the
    # outlines agree on the body alone (less well, and still well enough), and the model is the body
    # without the bump. The stand-in solve hands over points on the turning surface that a real solve
    # would hardly find; too few of them would send the object to its own solve. Not tested on a recording.
    bumped = Capture(walk(), spin())
    patch_solver(monkeypatch, bumped)
    monkeypatch.setattr(module("mvs"), "run_mvs", lambda *a, **k: [])
    report = pipeline.reconstruct(bumped, tmp_path / "bumped", config())
    assert [c[:2] for c in bumped.calls] == [((0, 1), "scene")] and report["pose_source"]["used"] == "scene"
    assert 0.85 < report["consensus"]["trusted_iou"]["median"] < 0.96
    assert any("only its outlines say that it kept still" in w for w in report["warnings"])
    vertices, faces, *_ = evaluate.load_result(tmp_path / "bumped")
    scores = gt_eval.compare(vertices, faces, to_scene(capture.object.vertices), capture.object.faces, samples=20000)
    assert scores["accuracy"]["median_mm"] < 1.0                           # the dome ...
    tip = to_scene([[0.028 + 0.012, 0.0, 0.03]])[0]                        # ... and nothing where the bump began
    assert np.linalg.norm(vertices - tip, axis=1).min() > 0.006


def test_in_hand_capture_runs_as_before_and_says_why(tmp_path, monkeypatch):
    pipeline = module("pipeline")
    capture = Capture(hold(), turn())
    patch_solver(monkeypatch, capture)
    monkeypatch.setattr(module("mvs"), "run_mvs", stereo_stand_in(capture))
    report = pipeline.reconstruct(capture, tmp_path / "out", config())
    assert capture.calls == [(1, "anchors", ["cancel", "config", "progress", "reuse"])]
    assert report["pose_source"]["used"] == "object" and report["pose_source"]["scene"] is None
    assert "segment's own frame" in report["frames"]["object"] and "guess" in report["frames"]["display"]
    assert not any("underside" in w for w in report["warnings"])
    assert report["consensus"]["trusted"] == 36 and set(report["timings_s"]) >= {"sfm", "scale", "verify", "hull"}


def with_times(capture, spacing=0.2):
    capture.frames = [SimpleNamespace(id=i, t=10.0 + spacing * i) for i in capture.cameras]
    return capture


# --------------------------------------------------------------------------- a second pass for dropped views

@pytest.mark.parametrize("repair", ["right", "still wrong", "nothing to continue from", "wins some, loses others"])
def test_views_attached_wrongly_get_a_second_pass_and_the_consensus_decides(tmp_path, monkeypatch, repair):
    """A run of views that the solve attached wrongly is dropped by the outline consensus. Registered
    again against the trusted views' model they come back, if the consensus then trusts more views;
    a second pass that brings nothing leaves the first solve as it was."""
    capture = with_times(Capture(hold(), turn()))
    pipeline = module("pipeline")
    wrong = sorted(capture.cameras)[20:32]

    def first(obs, segment, work, **kwargs):
        solved = capture.object_solve()
        twist = np.eye(4)
        twist[:3, :3] = Rotation.from_euler("y", 125, degrees=True).as_matrix()
        for fid in wrong:                                    # one block, off by one rigid turn about the object
            solved.poses[fid] = solved.poses[fid] @ twist
        return solved

    asked = []

    def again(work, solved, keep, **kwargs):
        asked.append(sorted(keep))
        if repair == "nothing to continue from":
            return None
        result = capture.object_solve() if repair != "still wrong" else first(None, 1, work)
        if repair == "wins some, loses others":              # the run comes back, three trusted views go wrong
            twist = np.eye(4)
            twist[:3, :3] = Rotation.from_euler("y", 125, degrees=True).as_matrix()
            for fid in sorted(capture.cameras)[:3]:
                result.poses[fid] = result.poses[fid] @ twist
        result.stats = {**result.stats, "second_pass": {"kept": len(keep), "removed": len(wrong), "registered_again": len(wrong)}}
        return result

    patch_solver(monkeypatch, capture, first)
    monkeypatch.setattr(module("sfm"), "continue_solve", again)
    monkeypatch.setattr(module("mvs"), "run_mvs", stereo_stand_in(capture))
    report = pipeline.reconstruct(capture, tmp_path / "out", config())
    record = report["pose_source"]["second_pass"]
    assert len(asked) == 1 and not set(asked[0]) & set(wrong) and record["trusted_before"] == len(capture.cameras) - len(wrong)
    if repair == "right":
        assert record["adopted"] and record["trusted_after"] == len(capture.cameras) == report["consensus"]["trusted"]
        assert record["trusted_lost"] == 0
    elif repair == "wins some, loses others":
        # More views agree than before, but views that were trusted no longer are: not taken.
        assert record["trusted_after"] > record["trusted_before"] and record["trusted_lost"] == 3
        assert not record["adopted"] and report["consensus"]["trusted"] == len(capture.cameras) - len(wrong)
    else:
        assert not record["adopted"] and report["consensus"]["trusted"] == len(capture.cameras) - len(wrong)
    # Switched off, or with too few views dropped, nothing is asked.
    asked.clear()
    assert "second_pass" not in pipeline.reconstruct(capture, tmp_path / "off", config(second_pass=False))["pose_source"]
    pipeline.reconstruct(capture, tmp_path / "few", config(second_pass_min_views=20))
    assert not asked


def test_anchor_pairs_are_anchors_with_each_other_and_every_view_with_its_neighbours_and_nearest_anchors():
    """The "anchors" rule before its expansion: anchors evenly spaced in time with all pairs among them, every view
    with the next, every other view with the two anchors before and after it. No more views than anchors: None (all
    pairs). Its settings enter a solve's identity only when it is the pair choice, so earlier solves stay valid."""
    sfm = module("sfm")
    ids = list(range(0, 300, 3))                                      # 100 views, frame ids as the dataset numbers them
    pairs, anchors, linked = sfm.anchor_pairs(ids, 10, 2)
    assert len(anchors) == 10 and anchors[0] == ids[0] and anchors[-1] == ids[-1]
    assert anchors == [ids[p] for p in np.round(np.linspace(0, 99, 10)).astype(int)]
    listed = set(pairs)
    assert len(listed) == len(pairs) and all(a < b for a, b in pairs)
    assert all((a, b) in listed for x, a in enumerate(anchors) for b in anchors[x + 1:])
    assert all((ids[t], ids[t + 1]) in listed for t in range(99))
    assert set(linked) == set(ids) - set(anchors)
    view = ids[50]                                                    # between anchors 44 and 55 (positions)
    before = [a for a in anchors if a < view][-2:]
    after = [a for a in anchors if a > view][:2]
    assert linked[view] == before + after and all((min(view, a), max(view, a)) in listed for a in linked[view])
    assert linked[ids[1]] == anchors[:3]                              # one anchor before the second view, two after
    assert len(pairs) == 45 + 99 + sum(len(v) for v in linked.values()) - sum(
        1 for v, near in linked.items() for a in near if abs(ids.index(v) - ids.index(a)) == 1)
    assert sfm.anchor_pairs(ids[:10], 10, 2) is None
    assert "anchor_count" not in sfm.config_identity(sfm.SfmConfig())
    assert sfm.config_identity(sfm.SfmConfig()) == sfm.config_identity(sfm.SfmConfig(anchor_count=20))
    assert sfm.config_identity(sfm.SfmConfig(pairs="anchors")) != sfm.config_identity(
        sfm.SfmConfig(pairs="anchors", anchor_count=20))


def _database(path, frames, inliers):
    """A COLMAP database with images ``frames`` (image id = position + 1) and verified inlier counts per frame pair."""
    import sqlite3

    con = sqlite3.connect(path)
    con.execute("create table images (image_id integer primary key, name text)")
    con.execute("create table two_view_geometries (pair_id integer primary key, rows integer)")
    image = {f: n + 1 for n, f in enumerate(frames)}
    con.executemany("insert into images values (?, ?)", [(i, f"f_{f:06d}.jpg") for f, i in image.items()])
    con.executemany("insert into two_view_geometries values (?, ?)",
                    [(module("sfm")._pair_id(image[a], image[b]), n) for (a, b), n in inliers.items()])
    con.commit()
    con.close()
    return path


def test_anchor_expansion_follows_the_matches_of_the_best_linked_anchor(tmp_path):
    """Each view goes to the anchors that share the most verified matches with its best-matched linked anchor,
    leaving out pairs already listed."""
    sfm = module("sfm")
    anchors = [0, 10, 20, 30, 40]
    db = _database(tmp_path / "database.db", [0, 5, 10, 20, 30, 40],
                   {(0, 5): 10, (5, 10): 50, (10, 30): 80, (0, 10): 20, (10, 20): 5, (10, 40): 0})
    more = sfm.anchor_expansion(db, anchors, {5: [0, 10]}, 2, [(0, 5), (5, 10)])
    assert more == [(5, 30)]                                          # 10's best partners: 30, then 0 (already listed)
    assert sfm.anchor_expansion(db, anchors, {5: [0, 10]}, 3, []) == [(0, 5), (5, 20), (5, 30)]


def test_anchor_pairs_are_matched_in_two_lists_and_all_pairs_when_they_do_not_connect(tmp_path, monkeypatch):
    """COLMAP matches the first list, the expansion reads those matches and writes the second, COLMAP matches that;
    the views are solved, matched again by direction and solved once more. A first solve that registers too few
    views is followed by all pairs and the mapper once more instead. Unchanged: reused."""
    sfm = module("sfm")
    capture = Capture(walk())
    obs = SimpleNamespace(K_for=lambda size: K, revision="r", manifest=capture.manifest)
    ids = sorted(capture.cameras)

    def prepare(obs, ids, segment, work, config):
        for folder in ("images", "masks"):
            (Path(work) / folder).mkdir(parents=True, exist_ok=True)
        for i in ids:
            (Path(work) / "images" / f"f_{i:06d}.jpg").write_bytes(b"jpg")
        return list(ids), SIZE

    fake_colmap = tmp_path / "colmap.exe"
    fake_colmap.write_bytes(b"not a program")
    monkeypatch.setattr(sfm, "prepare", prepare)
    monkeypatch.setattr(sfm, "colmap_executable", lambda: fake_colmap)
    monkeypatch.setattr(sfm, "database_summary", lambda *a, **k: None)
    steps, registered, expansions = [], {"count": len(ids)}, []

    def run(command, log, **kwargs):
        steps.append(command[1])
        if command[1] == "matches_importer":
            listed = Path(command[command.index("--match_list_path") + 1])
            steps[-1] += ":" + listed.name
        if command[1] == "mapper":
            (Path(command[command.index("--output_path") + 1]) / "0").mkdir(parents=True)

    def expansion(database, anchors, linked, expand, listed):
        expansions.append((anchors, expand, len(listed)))
        return [(ids[1], anchors[-1])]

    def read(text_dir, K_, size):
        n = registered["count"]
        return sfm.SfmResult(tuple(size), K, {i: np.eye(4) for i in ids[:n]}, np.zeros((5, 3)), np.ones(5),
                             {i: (np.zeros((5, 2)), np.arange(5)) for i in ids[:n]})

    monkeypatch.setattr(sfm, "run", run)
    monkeypatch.setattr(sfm, "_read", read)
    monkeypatch.setattr(sfm, "anchor_expansion", expansion)
    anchored = sfm.SfmConfig(pairs="anchors", anchor_count=10, anchor_min_views=10, direction_count=40)
    solved = sfm.run_sfm(obs, 1, tmp_path / "a", config=anchored, frame_ids=ids, reuse=True)
    assert steps == ["feature_extractor", "matches_importer:pairs.txt", "matches_importer:pairs_more.txt", "mapper",
                     "model_converter", "matches_importer:pairs_direction.txt", "mapper", "model_converter"]
    first, anchors, _ = sfm.anchor_pairs(ids, 10, 2)
    assert expansions == [(anchors, 3, len(first))]
    assert (tmp_path / "a" / sfm.MORE_PAIRS_FILE).read_text() == f"f_{ids[1]:06d}.jpg f_{anchors[-1]:06d}.jpg\n"
    by_direction = sfm.direction_pairs({i: np.eye(4) for i in ids}, 40, 4, 4, [*first, (ids[1], anchors[-1])])
    assert by_direction and len((tmp_path / "a" / sfm.DIRECTION_PAIRS_FILE).read_text().splitlines()) == len(by_direction)
    assert solved.stats["pairs"] == "anchors" and solved.stats["anchors"] == anchors
    assert solved.stats["pairs_listed"] == len(first) + 1 + len(by_direction)
    assert solved.stats["pairs_by_direction"] == len(by_direction)
    steps.clear()
    sfm.run_sfm(obs, 1, tmp_path / "a", config=anchored, frame_ids=ids, reuse=True)
    assert steps == []                                                # the same problem: reused
    registered["count"] = len(ids) // 2
    steps.clear()
    solved = sfm.run_sfm(obs, 1, tmp_path / "b", config=anchored, frame_ids=ids, reuse=True)
    assert steps == ["feature_extractor", "matches_importer:pairs.txt", "matches_importer:pairs_more.txt", "mapper",
                     "model_converter", "exhaustive_matcher", "mapper", "model_converter"]
    assert solved.stats["pairs"]["first"] == "anchors" and solved.stats["pairs"]["then"] == "exhaustive"
    registered["count"] = len(ids)
    steps.clear()
    sfm.run_sfm(obs, 1, tmp_path / "c", config=sfm.SfmConfig(pairs="anchors", anchor_count=len(ids),
                                                              anchor_min_views=10), frame_ids=ids)
    assert steps == ["feature_extractor", "exhaustive_matcher", "mapper", "model_converter"]   # few views: all pairs
    steps.clear()
    solved = sfm.run_sfm(obs, 1, tmp_path / "d", config=sfm.SfmConfig(pairs="anchors", anchor_count=10), frame_ids=ids)
    assert steps == ["feature_extractor", "exhaustive_matcher", "mapper", "model_converter"]   # under 150 views too
    assert solved.stats["pairs"] == "exhaustive" and solved.stats["pairs_requested"] == "anchors"
    steps.clear()
    solved = sfm.run_sfm(obs, 1, tmp_path / "e", config=sfm.SfmConfig(pairs="anchors", anchor_count=10,
                                                                      anchor_min_views=10), frame_ids=ids)
    assert steps == ["feature_extractor", "matches_importer:pairs.txt", "matches_importer:pairs_more.txt", "mapper",
                     "model_converter"]                                # the direction step is off by default
    assert "pairs_by_direction" not in solved.stats


def test_direction_pairs_spread_anchors_over_the_directions_and_link_each_view_to_its_nearest():
    """Farthest-point anchors over the viewing directions, all pairs among them; each view with its nearest anchors
    and nearest views; listed pairs left out; views looking from one direction give no pair of a view with itself."""
    sfm = module("sfm")

    def looking(deg):                                   # optical axis (R^T z) at deg around the y axis
        a = np.radians(deg)
        R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
        T = np.eye(4)
        T[:3, :3] = R
        return T

    poses = {0: looking(0), 1: looking(10), 2: looking(20), 3: looking(170), 4: looking(180), 5: looking(90)}
    pairs = sfm.direction_pairs(poses, 2, 1, 1, [])
    # anchors 0 (first) and 4 (farthest from it); 1, 2 nearest 0; 3 nearest 4; 5 equally far: the first, 0;
    # nearest views: 0-1, 1-0, 2-1, 3-4, 4-3, 5-2 (70 deg against 80 to 3)
    assert pairs == [(0, 1), (0, 2), (0, 4), (0, 5), (1, 2), (2, 5), (3, 4)]
    assert sfm.direction_pairs(poses, 2, 1, 1, [(1, 0), (4, 3)]) == [(0, 2), (0, 4), (0, 5), (1, 2), (2, 5)]
    same = sfm.direction_pairs({i: np.eye(4) for i in range(4)}, 40, 4, 4, [])
    assert same and all(a < b for a, b in same)
    assert sfm.direction_pairs(poses, 0, 1, 1, []) == []


def test_second_pass_after_anchor_pairs_matches_the_removed_views_with_every_anchor(tmp_path, monkeypatch):
    """Views taken out of a solve from anchor pairs had a few anchors only: before they are registered again, each
    is matched with every anchor it has not been matched with."""
    sfm = module("sfm")
    work = tmp_path / "sfm"
    frames = [0, 5, 10, 15, 20]
    for i in frames:
        (work / "images").mkdir(parents=True, exist_ok=True)
        (work / "images" / f"f_{i:06d}.jpg").write_bytes(b"jpg")
    (work / "sparse" / "0").mkdir(parents=True)
    (work / "sparse" / "0" / "images.bin").write_bytes(b"model")
    _database(work / "database.db", frames, {(0, 5): 30, (5, 10): 30})
    stats = {"pairs": "anchors", "anchors": [0, 10, 20], "models": [{"model": "0", "frames": 5, "points": 5}]}
    first = sfm.SfmResult(SIZE, K, {i: np.eye(4) for i in frames}, np.zeros((5, 3)), np.ones(5), {}, stats)
    calls = []

    def run(command, log, **kwargs):
        calls.append(command[1])
        if command[1] == "matches_importer":
            calls.append(Path(command[command.index("--match_list_path") + 1]).read_text())

    monkeypatch.setattr(sfm, "run", run)
    (tmp_path / "colmap.exe").write_bytes(b"not a program")
    monkeypatch.setattr(sfm, "colmap_executable", lambda: tmp_path / "colmap.exe")
    monkeypatch.setattr(sfm, "_read", lambda text, K_, size: sfm.SfmResult(
        SIZE, K, {i: np.eye(4) for i in frames}, np.zeros((5, 3)), np.ones(5), {i: (np.zeros((5, 2)), np.arange(5)) for i in frames}))
    again = sfm.continue_solve(work, first, [0, 10, 15, 20], config=sfm.SfmConfig())
    assert again is not None and calls[0] == "matches_importer"
    assert calls[1].splitlines() == ["f_000005.jpg f_000020.jpg"]     # 5 had 0 and 10 already
    assert calls[2:] == ["image_deleter", "mapper", "model_converter"]
    calls.clear()
    first.stats = {**stats, "pairs": "exhaustive"}
    (work / "again").rename(tmp_path / "old")
    sfm.continue_solve(work, first, [0, 10, 15, 20], config=sfm.SfmConfig())
    assert calls == ["image_deleter", "mapper", "model_converter"]   # all pairs were matched: nothing to add


def test_a_capture_refused_after_anchor_pairs_is_built_again_from_all_pairs(tmp_path, monkeypatch):
    """A refusal after the object's own solve came from a reduced pair set: one more build from all pairs, which
    says why. A refusal after all pairs, or after the scene's solve alone, stands."""
    pipeline = module("pipeline")
    errors = module("errors")
    attempts = []

    def attempt(obs, out, config, *, progress=None, cancel=None, reuse_sfm=True, state=None, forced=None, seen=None,
                pairs_retry=None):
        attempts.append((config.object_pairs, pairs_retry))
        state["pose_source"] = {"used": "object"}
        if config.object_pairs == "anchors":
            seen["reduced_pairs"] = True
            obs.labels_hook = "cleaned with the refused solve"
            raise errors.NotReconstructable("Only 9 of 36 views agree on the object's outline")
        assert obs.labels_hook == "as they came"
        return {"pose_source": {**state["pose_source"], "all_pairs_retry": pairs_retry}}

    monkeypatch.setattr(pipeline, "_reconstruct", attempt)
    report = pipeline.reconstruct(SimpleNamespace(labels_hook="as they came"), tmp_path, config())
    assert [a[0] for a in attempts] == ["anchors", "exhaustive"]
    assert report["pose_source"]["all_pairs_retry"]["pairs"] == "anchors"
    assert "9 of 36" in report["pose_source"]["all_pairs_retry"]["refused"]
    attempts.clear()
    pipeline.reconstruct(SimpleNamespace(labels_hook="as they came"), tmp_path, config(object_pairs="exhaustive"))
    assert attempts == [("exhaustive", None)]                         # asked for all pairs: built once

    def refuse_plain(obs, out, config, *, state=None, seen=None, **kwargs):
        attempts.append(config.object_pairs)
        state["pose_source"] = {"used": "object"}
        raise errors.NotReconstructable("no")                       # nothing reduced was used

    attempts.clear()
    monkeypatch.setattr(pipeline, "_reconstruct", refuse_plain)
    with pytest.raises(errors.NotReconstructable):
        pipeline.reconstruct(None, tmp_path, config())
    assert attempts == ["anchors"]
