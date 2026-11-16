"""The background as a reference track, and an object solve against a reference, on analytic
recordings without COLMAP.

Part one reuses the table scene of test_recon_stationary (a dome on a tilted table, the phone's
attitude derived from the true poses) with a stand-in pose solver. Part two needs poses only: a
camera, an object and a reference move as functions of time, both solves are written down in
their own gauge and unit with pose noise, and every expected value is known.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scanforge_server.handheld.recon import attitude as A, gt_eval
from scanforge_server.handheld.recon.preview import look_at
from scanforge_server.handheld.recon.reference import ReferenceTrack
from test_recon_stationary import UNITS_PER_METRE, Capture, hold, module, to_scene, walk


def room():
    return module("room")


# =========================================================================== part one: the background track

class Timed(Capture):
    """The analytic capture with frame times, as the dataset has them."""

    def __init__(self, cameras, *args, step_s=0.5, **kwargs):
        super().__init__(cameras, *args, **kwargs)
        self.by_id = {i: SimpleNamespace(id=i, t=100.0 + step_s * i) for i in self.cameras}

    def background_solve(self, frame_ids):
        """The table alone in the scene frame, seen by the given frames (arbitrary units)."""
        on_table = to_scene(gt_eval.sample_surface(self.table.vertices, self.table.faces, 6000, seed=4))
        return self._solve(on_table, {i: self.cameras[i] for i in frame_ids})

    def run_sfm(self, obs, segment, work, **kwargs):
        self.calls.append((segment, kwargs["config"].max_features, list(kwargs["frame_ids"])))
        return self.background_solve(kwargs["frame_ids"]) if segment == 0 else self.object_solve()


def test_frames_are_spread_in_time_not_by_count():
    R = room()
    # Densely sampled for 10 s, then every second for 40 s: evenly by count would sit in the first 10 s.
    times = {i: 0.1 * i for i in range(100)} | {100 + i: 10.0 + i for i in range(40)}
    picked = R.spread_in_time(list(times), times, 11)
    assert [round(times[i]) for i in picked] == [0, 5, 10, 15, 20, 24, 29, 34, 39, 44, 49]
    assert R.spread_in_time([5, 3, 9], {}, 10) == [5, 3, 9]                      # fewer than asked for: all of them
    shuffled = [7, 2, 9, 0, 4, 1, 8, 3, 6, 5]
    assert R.spread_in_time(shuffled, {i: float(i) for i in shuffled}, 4) == [0, 3, 6, 9]   # by time, whatever the order
    assert R.spread_in_time(list(range(10)), {0: 1.0}, 4) == [0, 3, 6, 9]        # no time for every frame: by position


def test_background_of_a_walked_scene_becomes_a_metric_reference(tmp_path, monkeypatch):
    R = room()
    capture = Timed(walk())
    monkeypatch.setattr(module("sfm"), "run_sfm", capture.run_sfm)
    rotations = A.camera_rotations(capture)
    track, record = R.background_track(capture, sorted(capture.cameras), rotations, tmp_path / "room",
                                       R.RoomConfig(frames=18))
    # One sparse solve of the background label, with fewer features than the object's, of frames spread in time.
    assert capture.calls == [(0, 4096, [0, 2, 4, 6, 8, 10, 12, 14, 16, 19, 21, 23, 25, 27, 29, 31, 33, 35])]
    assert "rejected" not in record and record["frames"] == {"offered": 36, "chosen": 18, "registered": 18,
                                                              "spacing_s": pytest.approx(1.0)}
    assert record["gyro"]["step_deg"]["median"] < 0.01 and record["motion"]["baseline_ratio"] > 1.0
    assert abs(record["scale"]["metres_per_unit"] * UNITS_PER_METRE - 1) < 0.005
    assert record["motion"]["travel_m"] == pytest.approx(record["motion"]["travel"] / UNITS_PER_METRE, rel=0.01)
    assert isinstance(track, module("reference").ReferenceTrack) and track.source == "background" and track.metric
    assert sorted(track.poses) == capture.calls[0][2]
    for i, T in track.poses.items():                          # the true cameras, in metres
        assert np.allclose(T[:3, :3], capture.cameras[i][:3, :3], atol=1e-9)
        assert np.allclose(T[:3, 3], capture.cameras[i][:3, 3], atol=0.002)
    assert all(q["points"] > 50 and 0.2 < q["rms_px"] < 0.4 for q in track.quality.values())    # 0.2 px noise per axis
    assert track.stats["config"]["frames"] == 18 and track.stats["gyro"] == record["gyro"]
    json.dumps(record), json.dumps(track.stats)

    # The object stood still: its own solve and the background agree on one rigid relation, in every window.
    times = {i: f.t for i, f in capture.by_id.items()}
    full, _ = R.background_track(capture, sorted(capture.cameras), rotations, tmp_path / "room", R.RoomConfig(frames=36))
    relation = R.relate(capture.object_solve().poses, full, times)
    assert [w["state"] for w in relation["summary"]["windows"]] == ["static"] * 6
    assert relation["summary"]["scale"]["metres_per_unit"] * UNITS_PER_METRE == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("fault", ["still phone", "gyro", "few frames", "no solve", "no depth", "no attitude"])
def test_background_that_cannot_serve_as_a_reference_is_refused_with_the_reason(tmp_path, monkeypatch, fault):
    R = room()
    capture = Timed(hold() if fault == "still phone" else walk())

    def solver(obs, segment, work, **kwargs):
        result = capture.run_sfm(obs, segment, work, **kwargs)
        if fault == "no solve":
            raise module("errors").NotReconstructable("The camera poses could not be solved: too few views connect (2 of 18)")
        if fault == "gyro":                                   # everything registered, at wrong rotations
            rng = np.random.default_rng(5)
            for i, T in result.poses.items():
                E = np.eye(4)
                E[:3, :3] = Rotation.from_rotvec(np.radians(4.0) * rng.normal(size=3)).as_matrix()
                result.poses[i] = E @ T
        if fault == "few frames":                             # the mapper's largest model is a third of the frames
            keep = sorted(result.poses)[:12]
            result.poses = {i: result.poses[i] for i in keep}
            result.observations = {i: result.observations[i] for i in keep}
        return result

    monkeypatch.setattr(module("sfm"), "run_sfm", solver)
    if fault == "no depth":
        monkeypatch.setattr(capture, "depth", lambda frame_id: None)
    rotations = {} if fault == "no attitude" else A.camera_rotations(capture)
    track, record = R.background_track(capture, sorted(capture.cameras), rotations, tmp_path / "room", R.RoomConfig(frames=36))
    expected = {"still phone": "the camera travelled only", "gyro": "disagree with the phone's gyro",
                "few frames": "poses only 12 of its 36 frames", "no solve": "could not be solved",
                "no depth": "has no unit", "no attitude": "too few registered frames carry a phone attitude"}[fault]
    assert track is None and expected in record["rejected"]
    assert record["frames"]["chosen"] == 36 and ("registration" in record) == (fault != "no solve")
    json.dumps(record)


# =========================================================================== part two: recordings as functions of time

UNITS = 7.3                                                   # units of the object solve per metre
DISTANCE = 0.3                                                # camera to object, metres


def rigid(euler_deg=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 0.0)):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    T[:3, 3] = translation
    return T


GAUGE = rigid((40, -70, 15), (0.02, -0.01, 0.03))             # object frame -> the object solve's frame (before its unit)
ROOM = rigid((25, 10, -30), (0.4, -0.2, 0.1))                 # reference frame -> world
CENTRE = UNITS * GAUGE[:3, 3]                                 # the object's middle in the object solve's frame


def orbit(azimuth_deg, elevation_deg=35.0, target=(0.0, 0.0, 0.0)):
    """World -> camera of a phone looking at ``target`` from the given direction, 0.3 m away."""
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    eye = np.asarray(target) + DISTANCE * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    return look_at(eye, target)


def walking(t, start=0.0):
    """Round the object at 20 deg/s (measured on the real capture: 22)."""
    return orbit(start + 20.0 * t)


def holding(t, azimuth=200.0):
    """Held in front of the object, swaying by a degree: the camera moves a few millimetres."""
    return orbit(azimuth + 1.0 * np.sin(1.3 * t), 35.0 + 0.8 * np.sin(0.9 * t))


def panning(t, azimuth=120.0):
    """Turning about its own centre by +-12 deg, the object staying in the image."""
    return rigid((0.0, 12.0 * np.sin(0.8 * t), 0.0)) @ orbit(azimuth)


def in_hand(t, rate=30.0):
    """Object -> world of an object turned and tumbled about its middle while the hand drifts."""
    T = np.eye(4)
    T[:3, :3] = (Rotation.from_euler("z", rate * t, degrees=True)
                 * Rotation.from_euler("x", 40.0 * np.sin(0.5 * t), degrees=True)).as_matrix()
    T[:3, 3] = [0.01 * np.sin(0.7 * t), 0.0, 0.02 * (1 - np.cos(0.4 * t))]
    return T


def jitter(T, rng, deg, mm):
    """A camera pose with its orientation off by ``deg`` and its centre by ``mm`` (root mean square)."""
    E = Rotation.from_rotvec(rng.normal(0, np.radians(deg) / np.sqrt(3), 3)).as_matrix()
    centre = -T[:3, :3].T @ T[:3, 3] + rng.normal(0, mm / 1000 / np.sqrt(3), 3)
    out = np.eye(4)
    out[:3, :3] = E @ T[:3, :3]
    out[:3, 3] = -out[:3, :3] @ centre
    return out


def record(times, camera, body, *, reference=lambda t: ROOM, noise=(0.3, 1.0), seed=0, reference_units=1.0):
    """Both solves of a recording. ``camera(t)``: world -> camera; ``body(t)``: object -> world;
    ``reference(t)``: reference -> world. The object solve has its own gauge and unit; the pose
    noise (deg, mm at the camera's 0.3 m) is drawn for each solve on its own."""
    rng = np.random.default_rng(seed)
    object_poses, reference_poses, stamps = {}, {}, {}
    for n, t in enumerate(times):
        fid = 500 + 3 * n
        T_CO, T_CR = camera(t) @ body(t) @ np.linalg.inv(GAUGE), camera(t) @ reference(t)
        if noise:
            T_CO, T_CR = jitter(T_CO, rng, *noise), jitter(T_CR, rng, *noise)
        T_CO[:3, 3] *= UNITS
        T_CR[:3, 3] *= reference_units
        object_poses[fid], reference_poses[fid], stamps[fid] = T_CO, T_CR, 1000.0 + t
    track = ReferenceTrack("board", reference_poses, metric=reference_units == 1.0)
    return SimpleNamespace(object_poses=object_poses, reference=track, times=stamps, ids=list(object_poses))


def truth(body_pose, reference_pose=ROOM):
    """T_RO of an object with the given pose: object solve coordinates in metres -> reference."""
    return np.linalg.inv(reference_pose) @ body_pose @ np.linalg.inv(GAUGE)


def pose_error(T, expected):
    """(deg, mm at the object's middle) between two object -> reference transforms."""
    middle = np.append(CENTRE / UNITS, 1.0)
    return (float(A.angle_deg(T[:3, :3].T @ expected[:3, :3])), 1000 * float(np.linalg.norm((T - expected) @ middle)))


def grid(seconds, step=0.2):
    return np.arange(0.0, seconds, step)


def states(relation):
    return [w["state"] for w in relation["summary"]["windows"]]


def intervals(relation, state):
    return [row for row in relation["summary"]["intervals"] if row["state"] == state]


def lying_then_turned(t):
    """The real capture's pattern: the object lies still while the phone walks round it for 10 s,
    then it is picked up and turned in front of a phone that hardly moves."""
    return (walking(t), np.eye(4)) if t < 10.0 else (holding(t - 10.0), in_hand(t - 10.0))


# --------------------------------------------------------------------------- (1) lying still, then turned in the hand

def test_object_lying_still_then_turned_in_the_hand():
    R = room()
    rec = record(grid(30.0), lambda t: lying_then_turned(t)[0], lambda t: lying_then_turned(t)[1])
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
    summary = relation["summary"]
    assert states(relation) == ["static"] * 3 + ["moving"] * 7
    still, moved = intervals(relation, "static"), intervals(relation, "moving")
    assert len(still) == 1 and len(moved) == 1 and summary["placements"] == 1 and still[0]["placement"] == 1
    # The interval ends where the frames stop fitting, less the buffer: not at the window's edge at 9 s.
    assert still[0]["t0"] == 0.0 and 9.2 <= still[0]["t1"] <= 9.6 and moved[0]["t0"] == pytest.approx(10.2, abs=0.21)
    assert summary["seconds"]["static"] == pytest.approx(9.4, abs=0.3) and summary["seconds"]["moving"] > 19.0
    assert summary["seconds"]["unresolved"] == pytest.approx(0.8, abs=0.4)
    # Scale and relation of the lying object.
    assert abs(still[0]["scale"] * UNITS - 1) < 0.005 and still[0]["scale_from"] == "camera centres"
    assert still[0]["scale_relative_se"] < 0.003 and summary["scale"]["metres_per_unit"] == still[0]["scale"]
    turned, shifted = pose_error(relation["arrays"]["T_RO"][still[0]["index"]], truth(np.eye(4)))
    assert turned < 0.15 and shifted < 0.5
    assert still[0]["rotation_deg"]["median"] < 0.6 and still[0]["centre_mm"]["median"] < 2.0
    # Frame by frame: static before the pick-up, moving after it, nothing forced in between.
    by_state = {s: [f["t"] - 1000.0 for f in relation["frames"].values() if f["state"] == s] for s in ("static", "moving", "unresolved")}
    assert max(by_state["static"]) < 9.7 and min(by_state["moving"]) > 9.9 and all(9.4 < t < 10.3 for t in by_state["unresolved"])
    json.dumps(summary), json.dumps(relation["frames"]), json.dumps(relation["times"])
    # The same without being told where the object is: the views look at it.
    looked = R.relate(rec.object_poses, rec.reference, rec.times)
    assert looked["summary"]["object_centre"] == "the point the views look at"
    assert np.linalg.norm(looked["arrays"]["object_centre"] - CENTRE) / UNITS < 0.015    # the hand drifts in the image
    assert states(looked) == states(relation) and intervals(looked, "static")[0]["frame_ids"] == still[0]["frame_ids"]


# --------------------------------------------------------------------------- (2) shifted without being turned

def test_object_that_shifts_without_turning_is_moving():
    """Its orientation in the reference frame never changes: a test of rotations alone calls it still."""
    R = room()
    lifted = lambda t: rigid(translation=(0.0, 0.0, 0.01 * t))        # 10 mm/s, across the camera's path
    rec = record(grid(15.0), lambda t: orbit(20.0 * t, target=lifted(t)[:3, 3]), lifted)
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
    assert states(relation) == ["moving"] * 5 and not intervals(relation, "static")
    for window in relation["summary"]["windows"]:
        assert window["rotation_deg"]["median"] < 0.6 and window["centre_fraction"]["median"] > 0.015
        assert "shifted" in window["why"]
    assert relation["summary"]["seconds"]["static"] == 0 and relation["summary"]["scale"] is None
    # A camera that stands while the object shifts is the same thing seen from the object: the cameras move in
    # the object's frame and not in the reference's, which no similarity explains.
    rec = record(grid(15.0), lambda t: orbit(40.0), lambda t: rigid(translation=(0.012 * t, 0.0, 0.0)))
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
    assert states(relation) == ["moving"] * 5


# --------------------------------------------------------------------------- (3) a camera that only turns

def test_camera_that_only_turns_resolves_nothing_without_the_depth_scale():
    R = room()
    rec = record(grid(18.0), panning, lambda t: np.eye(4))
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
    assert states(relation) == ["unresolved"] * 6 and not relation["summary"]["intervals"]
    assert all("too little camera travel" in w["why"] and w["baseline_ratio"] < 0.03 for w in relation["summary"]["windows"])
    assert relation["summary"]["seconds"] == {"static": 0.0, "moving": 0.0, "unresolved": pytest.approx(17.8)}
    # Nor do such views say where the object is: they all pass through the camera.
    assert R.view_centre(rec.object_poses) is None
    nowhere = R.relate(rec.object_poses, rec.reference, rec.times)
    assert "do not converge" in nowhere["summary"]["unresolved"] and not nowhere["summary"]["windows"]
    assert {f["state"] for f in nowhere["frames"].values()} == {"unresolved"}

    # With the object solve's metric scale the object's pose in the reference frame is known per frame.
    scaled = R.relate(rec.object_poses, rec.reference, rec.times, object_metres_per_unit=1 / UNITS, object_centre=CENTRE)
    assert states(scaled) == ["static"] * 6 and scaled["summary"]["placements"] == 1
    assert all(w["basis"] == "depth sensor scale" and w["direct"]["translation_spread_mm"]["median"] < 2.0
               and w["direct"]["rotation_spread_deg"]["median"] < 0.6 for w in scaled["summary"]["windows"])
    still = intervals(scaled, "static")
    assert len(still) == 1 and still[0]["scale_from"] == "depth sensor" and still[0]["scale_relative_se"] is None
    assert scaled["summary"]["seconds"]["static"] == pytest.approx(17.8) and scaled["summary"]["scale"] is None
    turned, shifted = pose_error(scaled["arrays"]["T_RO"][still[0]["index"]], truth(np.eye(4)))
    assert turned < 0.15 and shifted < 0.5
    # A scale that is 3 % off (the depth sensor's calibration) decides the same: the camera did not move, so
    # the scale has nothing to act on.
    off = R.relate(rec.object_poses, rec.reference, rec.times, object_metres_per_unit=1.03 / UNITS, object_centre=CENTRE)
    assert states(off) == ["static"] * 6

    # The object is pushed 20 mm while the camera only turns: seen with the scale, not without.
    pushed = lambda t: rigid(translation=(0.0, 0.005 * np.clip(t - 6.0, 0.0, 4.0), 0.0))
    rec = record(grid(18.0), panning, pushed)
    blind = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
    assert states(blind) == ["unresolved"] * 6
    seen = R.relate(rec.object_poses, rec.reference, rec.times, object_metres_per_unit=1 / UNITS, object_centre=CENTRE)
    assert states(seen) == ["static"] * 2 + ["moving"] + ["static"] * 3
    assert "by the depth sensor's scale" in seen["summary"]["windows"][2]["why"]
    assert [row["placement"] for row in intervals(seen, "static")] == [1, 2]


def test_walk_fixes_the_scale_for_the_frames_in_which_the_camera_then_only_turns():
    """A window without camera travel says nothing on its own. Next to an interval whose similarity
    the walk has fixed, its frames are measured against that similarity like any others."""
    R = room()
    camera = lambda t: walking(t) if t < 6.0 else panning(t - 6.0)
    rec = record(grid(18.0), camera, lambda t: np.eye(4))
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
    assert states(relation) == ["static"] * 2 + ["unresolved"] * 4
    still = intervals(relation, "static")
    assert len(still) == 1 and still[0]["frames"] == 90 and still[0]["scale_from"] == "camera centres"
    assert relation["summary"]["seconds"] == {"static": pytest.approx(17.8), "moving": 0.0, "unresolved": 0.0}

    # Pushed 20 mm from 9 s to 13 s: the interval ends before the push. What follows is not in that placement,
    # and has no walk of its own to say whether it rests somewhere else: unresolved, and never filled.
    pushed = lambda t: rigid(translation=(0.0, 0.005 * np.clip(t - 9.0, 0.0, 4.0), 0.0))
    rec = record(grid(18.0), camera, pushed)
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
    still = intervals(relation, "static")
    assert len(still) == 1 and 8.0 < still[0]["t1"] <= 9.0
    assert {f["state"] for f in relation["frames"].values() if f["t"] - 1000.0 > 9.0} == {"unresolved"}
    assert max(rec.times[i] for i in R.fill(relation, rec.reference, rec.ids)) - 1000.0 <= 9.0
    # Nudged by 1.5 deg at 6 s: every frame is inside the single-frame limit, the frames together are not.
    rec = record(grid(18.0), camera, lambda t: rigid((0.0, 0.0, 1.5 if t >= 6.0 else 0.0)))
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
    assert intervals(relation, "static")[0]["t1"] < 6.0 and relation["summary"]["seconds"]["static"] < 6.0


# --------------------------------------------------------------------------- (4) put down again in another pose

def test_two_placements_are_two_static_intervals():
    R = room()
    second = rigid((0.0, 70.0, 25.0), (0.04, -0.02, 0.0))

    def body(t):
        if t < 8.0:
            return np.eye(4)
        return in_hand(t - 8.0) if t < 10.0 else second

    rec = record(grid(18.0), walking, body)
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
    still = intervals(relation, "static")
    assert [row["placement"] for row in still] == [1, 2] and relation["summary"]["placements"] == 2
    assert still[0]["t1"] < 8.0 and still[1]["t0"] > 10.0 and len(intervals(relation, "moving")) == 1
    for row, pose in zip(still, (np.eye(4), second)):
        turned, shifted = pose_error(relation["arrays"]["T_RO"][row["index"]], truth(pose))
        assert turned < 0.2 and shifted < 0.7 and abs(row["scale"] * UNITS - 1) < 0.005
    assert relation["summary"]["scale"]["intervals"] == 2 and relation["summary"]["scale"]["relative_spread"] < 0.005

    # Put back where it lay: the same placement again, in two intervals.
    back = R.relate(*(lambda r: (r.object_poses, r.reference, r.times))(
        record(grid(18.0), walking, lambda t: in_hand(t - 8.0) if 8.0 <= t < 10.0 else np.eye(4))), object_centre=CENTRE)
    assert [row["placement"] for row in intervals(back, "static")] == [1, 1] and back["summary"]["placements"] == 1

    # A jump between two frames (8.8 s and 9.0 s): no frame moved, and still two placements with a buffer of
    # half a second on both sides.
    jumped = record(grid(18.0), walking, lambda t: np.eye(4) if t < 8.9 else second)
    relation = R.relate(jumped.object_poses, jumped.reference, jumped.times, object_centre=CENTRE)
    still = intervals(relation, "static")
    assert [row["placement"] for row in still] == [1, 2] and not intervals(relation, "moving")
    assert still[0]["t1"] == pytest.approx(8.4, abs=0.01) and still[1]["t0"] == pytest.approx(9.4, abs=0.01)


# --------------------------------------------------------------------------- (5) turntable, (6) carrier

def test_object_turning_on_a_static_reference_is_moving():
    R = room()
    turntable = lambda t: rigid((0.0, 0.0, 12.0 * t))
    for camera in (lambda t: orbit(40.0), walking):           # a tripod, and a phone that walks as well
        rec = record(grid(15.0), camera, turntable)
        relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
        assert states(relation) == ["moving"] * 5 and not intervals(relation, "static")
        assert all("turned" in w["why"] for w in relation["summary"]["windows"])
        assert relation["summary"]["seconds"] == {"static": 0.0, "moving": pytest.approx(14.8), "unresolved": 0.0}


def test_object_fixed_to_a_carrier_is_static_throughout():
    """Object and reference are one body that is turned in the hand in front of a still phone."""
    R = room()
    on_carrier = rigid((10.0, 0.0, 80.0), (0.0, 0.0, 0.04))   # object -> carrier
    carrier = lambda t: in_hand(t) @ rigid(translation=(0.0, 0.0, -0.04))
    rec = record(grid(20.0), holding, lambda t: carrier(t) @ on_carrier, reference=carrier, noise=None)
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
    still = intervals(relation, "static")
    assert states(relation) == ["static"] * 7 and len(still) == 1 and not intervals(relation, "moving")
    assert still[0]["frames"] == 100 and relation["summary"]["seconds"] == {"static": pytest.approx(19.8), "moving": 0.0, "unresolved": 0.0}
    assert still[0]["scale"] * UNITS == pytest.approx(1.0, abs=1e-9)
    assert np.allclose(relation["arrays"]["T_RO"][still[0]["index"]], on_carrier @ np.linalg.inv(GAUGE), atol=1e-9)
    assert not relation["summary"]["outliers"]["count"]
    # Each frame's own pose in the reference frame is that same transform (scaled by the similarity's scale).
    assert all(np.allclose(T, on_carrier @ np.linalg.inv(GAUGE), atol=1e-9) for T in relation["arrays"]["T_RO_frames"].values())


# --------------------------------------------------------------------------- (7) a short motion in a long rest

@pytest.mark.parametrize("ends", ["somewhere else", "where it lay"])
def test_one_second_of_motion_inside_twenty_seconds_of_rest_is_found(ends):
    R = room()

    def body(t):
        share = float(np.clip(t - 9.5, 0.0, 1.0))             # 9.5 s to 10.5 s
        if ends == "somewhere else":                          # nudged by 15 deg and 10 mm
            return rigid((0.0, 0.0, 15.0 * share), (0.01 * share, 0.0, 0.0))
        return rigid(translation=(0.0, 0.0, 0.02 * np.sin(np.pi * share)))     # lifted 20 mm and put back

    rec = record(grid(20.0), walking, body)
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
    still, moved = intervals(relation, "static"), intervals(relation, "moving")
    assert len(still) == 2 and len(moved) == 1
    assert [row["placement"] for row in still] == ([1, 2] if ends == "somewhere else" else [1, 1])
    assert still[0]["t1"] < 9.5 and still[1]["t0"] > 10.5 and 9.5 < moved[0]["t0"] and moved[0]["t1"] < 10.5
    moving = [f["t"] - 1000.0 for f in relation["frames"].values() if f["state"] == "moving"]
    assert len(moving) >= 3 and relation["summary"]["seconds"]["static"] == pytest.approx(18.0, abs=0.3)
    assert not [f for f in relation["frames"].values() if f["state"] == "static" and 9.45 < f["t"] - 1000.0 < 10.55]
    # Nothing between the two rests is filled.
    between = [i for i in rec.ids if 9.25 < rec.times[i] - 1000.0 < 10.75]
    assert not R.fill(relation, rec.reference, between)


# --------------------------------------------------------------------------- (8) fill

def test_fill_poses_unregistered_frames_of_a_static_interval_and_nothing_else():
    R = room()
    full = record(grid(30.0), lambda t: lying_then_turned(t)[0], lambda t: lying_then_turned(t)[1], noise=None)
    rec = record(grid(30.0), lambda t: lying_then_turned(t)[0], lambda t: lying_then_turned(t)[1])
    when = {i: rec.times[i] - 1000.0 for i in rec.ids}
    lost = [i for i in rec.ids if 3.0 <= when[i] < 5.0 or 20.0 <= when[i] < 22.0 or i in rec.ids[:2] or 9.1 < when[i] < 10.5]
    object_poses = {i: T for i, T in rec.object_poses.items() if i not in lost}
    relation = R.relate(object_poses, rec.reference, rec.times, object_metres_per_unit=1 / UNITS, object_centre=CENTRE)
    still = intervals(relation, "static")
    assert len(still) == 1 and 8.4 <= still[0]["t1"] <= 9.0

    filled = R.fill(relation, rec.reference, lost + [9999])
    # Only the 2 s the object solve lost inside the rest: not the frames before its first posed frame, not the
    # frames next to the pick-up, not the frames in the hand, not a frame the reference does not know.
    assert sorted(filled) == [i for i in rec.ids if 3.0 <= when[i] < 5.0]
    for i, T in filled.items():
        true = full.object_poses[i]                           # the pose the object solve would have had, in its units
        assert A.angle_deg(T[:3, :3].T @ true[:3, :3]) < 1.0
        centre = lambda M: -M[:3, :3].T @ M[:3, 3]
        assert np.linalg.norm(centre(T) - centre(true)) / UNITS < 0.003          # 3 mm
    # Frames the object solve had are answered as well when asked for (a static interval's outliers).
    assert sorted(R.fill(relation, rec.reference, still[0]["frame_ids"])) == still[0]["frame_ids"]
    # A frame without a reference pose, or without a time, is not filled.
    del rec.reference.poses[lost[5]]
    assert lost[5] not in R.fill(relation, rec.reference, lost)
    untimed = R.relate(object_poses, rec.reference, {i: t for i, t in rec.times.items() if i not in lost}, object_centre=CENTRE)
    assert not R.fill(untimed, rec.reference, lost)


# --------------------------------------------------------------------------- (9) outliers of a moving interval

def regrip(t):
    """Turned at 30 deg/s about one axis, then from 6 s on at 45 deg/s about another: abrupt and consistent."""
    first = Rotation.from_rotvec(np.radians(30.0 * min(t, 6.0)) * np.array([0.0, 0.0, 1.0]))
    then = Rotation.from_rotvec(np.radians(45.0 * max(t - 6.0, 0.0)) * np.array([0.6, 0.8, 0.0]))
    T = np.eye(4)
    T[:3, :3] = (then * first).as_matrix()
    return T


def test_wrong_pose_is_flagged_and_a_regrip_is_not():
    R = room()
    rec = record(grid(12.0), holding, regrip)
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_metres_per_unit=1 / UNITS, object_centre=CENTRE)
    moved = intervals(relation, "moving")
    assert len(moved) == 1 and moved[0]["frames"] == 60 and not intervals(relation, "static")
    assert relation["summary"]["outliers"] == {"judged": 58, "count": 0, "frames": []}      # the two ends are not judged
    assert moved[0]["smoothness"]["rotation_limit_deg"] == 5.0 and moved[0]["smoothness"]["rotation_deg"]["median"] < 1.0

    # One pose 10 deg off between good neighbours, and one whose object is 30 mm off in depth.
    turned, shifted = rec.ids[20], rec.ids[41]
    E = np.eye(4)
    E[:3, :3] = Rotation.from_rotvec(np.radians(10.0) * np.array([0.0, 0.6, 0.8])).as_matrix()
    rec.object_poses[turned] = rec.object_poses[turned] @ np.linalg.inv(E)       # the object turned about its origin
    rec.object_poses[shifted] = rec.object_poses[shifted].copy()
    rec.object_poses[shifted][2, 3] += 0.03 * UNITS
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_metres_per_unit=1 / UNITS, object_centre=CENTRE)
    found = {f["id"]: f for f in relation["summary"]["outliers"]["frames"]}
    assert sorted(found) == [turned, shifted] == intervals(relation, "moving")[0]["outliers"]
    assert found[turned]["rotation_deg"] == pytest.approx(10.0, abs=1.5)
    assert found[shifted]["position_mm"] == pytest.approx(30.0, abs=5.0) and found[shifted]["rotation_deg"] < 2.0
    assert len(relation["frames"]) == 60 and turned in relation["arrays"]["T_RO_frames"]      # nothing is dropped
    # Without any scale the rotation still shows; a position cannot be judged.
    bare = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
    assert [f["id"] for f in bare["summary"]["outliers"]["frames"]] == [turned] and not bare["arrays"]["T_RO_frames"]


# --------------------------------------------------------------------------- (10) noise

def test_pose_noise_never_reads_as_motion():
    R = room()
    for seed in range(20):
        rec = record(grid(30.0), walking, lambda t: np.eye(4), seed=seed)
        relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
        assert states(relation) == ["static"] * 10, seed
        still = intervals(relation, "static")
        assert len(still) == 1 and still[0]["frames"] == 150 and not still[0]["outliers"], seed
        assert abs(still[0]["scale"] * UNITS - 1) < 0.002 and still[0]["scale_relative_se"] < 0.002, seed
        # Sparse, as a background track of a hundred frames over a minute is: 0.6 s between frames.
        rec = record(grid(30.0, 0.6), walking, lambda t: np.eye(4), seed=seed)
        relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
        assert set(states(relation)) == {"static"} and len(intervals(relation, "static")) == 1, seed


# --------------------------------------------------------------------------- (11) a reference without a unit

def test_reference_in_arbitrary_units_is_related_without_metric_figures():
    R = room()
    camera = lambda t: walking(t) if t < 9.0 else panning(t - 9.0, azimuth=180.0)
    rec = record(grid(18.0), camera, lambda t: np.eye(4), reference_units=3.7)
    assert not rec.reference.metric
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_metres_per_unit=1 / UNITS, object_centre=CENTRE)
    summary = relation["summary"]
    assert summary["units"] == "units of the reference solve" and "not used" in summary["depth_sensor_scale"]
    # The similarity needs no unit; the depth sensor's scale cannot stand in for camera travel here.
    assert states(relation) == ["static"] * 3 + ["unresolved"] * 3
    still = intervals(relation, "static")[0]
    assert still["scale"] == pytest.approx(3.7 / UNITS, rel=0.005) and "centre_mm" not in still
    assert summary["scale"]["metres_per_unit"] is None and summary["scale"]["ratio_to_depth_sensor"] is None
    assert summary["scale"]["reference_units_per_unit"] == still["scale"]
    expected = truth(np.eye(4))
    expected[:3, 3] *= 3.7
    T = relation["arrays"]["T_RO"][still["index"]]
    assert A.angle_deg(T[:3, :3].T @ expected[:3, :3]) < 0.2 and np.linalg.norm(T[:3, 3] - expected[:3, 3]) / 3.7 < 0.002
    # Filled poses come back in the object solve's units whatever the reference's.
    missing = rec.ids[10]
    filled = R.fill(R.relate({i: T for i, T in rec.object_poses.items() if i != missing}, rec.reference, rec.times,
                             object_centre=CENTRE), rec.reference, [missing])
    assert np.linalg.norm(filled[missing][:3, 3] - rec.object_poses[missing][:3, 3]) / UNITS < 0.004
    # The metric twin reports millimetres and compares the scales.
    metric = record(grid(18.0), camera, lambda t: np.eye(4))
    summary = R.relate(metric.object_poses, metric.reference, metric.times, object_metres_per_unit=1.02 / UNITS,
                       object_centre=CENTRE)["summary"]
    assert summary["units"] == "m" and summary["scale"]["ratio_to_depth_sensor"] == pytest.approx(1 / 1.02, abs=0.004)


# --------------------------------------------------------------------------- (12) missing frames, order, gaps

def test_missing_frames_unsorted_ids_and_gaps_in_time():
    R = room()
    rec = record(grid(30.0), lambda t: lying_then_turned(t)[0], lambda t: lying_then_turned(t)[1])
    expected = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)

    # Frame ids that do not follow time, in dictionaries of any order: the times decide.
    rng = np.random.default_rng(3)
    renamed = dict(zip(rec.ids, rng.permutation(rec.ids).tolist()))
    order = rng.permutation(rec.ids).tolist()
    shuffled = R.relate({renamed[i]: rec.object_poses[i] for i in order},
                        ReferenceTrack("board", {renamed[i]: rec.reference.poses[i] for i in reversed(order)}, True),
                        {renamed[i]: rec.times[i] for i in order}, object_centre=CENTRE)
    assert shuffled["summary"]["windows"] == expected["summary"]["windows"]
    assert [[renamed[i] for i in row["frame_ids"]] for row in expected["summary"]["intervals"]] == \
        [row["frame_ids"] for row in shuffled["summary"]["intervals"]]

    # Frames that only one side has, and frames without a time, are left out and counted.
    object_poses = {i: T for n, (i, T) in enumerate(rec.object_poses.items()) if n % 7 != 3}
    reference = ReferenceTrack("board", {i: T for n, (i, T) in enumerate(rec.reference.poses.items()) if n % 5 != 1}, True)
    times = {i: (None if n == 12 else float("nan") if n == 13 else t) for n, (i, t) in enumerate(rec.times.items())}
    thinned = R.relate(object_poses, reference, times, object_centre=CENTRE)
    common = [i for n, i in enumerate(rec.ids) if n % 7 != 3 and n % 5 != 1]
    assert thinned["summary"]["frames"] == {"object": len(object_poses), "common": len(common) - 2, "without_time": 2}
    assert sorted(thinned["frames"]) == [i for i in common if i not in rec.ids[12:14]]
    assert states(thinned) == states(expected) and len(intervals(thinned, "static")) == 1

    # A gap of 6 s in a rest (nothing posed by either side): the same placement before and after, two
    # intervals, and nothing is filled across what nobody saw.
    times_s = np.concatenate([grid(9.0), 15.0 + grid(9.0)])
    rec = record(times_s, walking, lambda t: np.eye(4))
    relation = R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)
    still = intervals(relation, "static")
    assert [row["placement"] for row in still] == [1, 1] and [row["frames"] for row in still] == [45, 45]
    assert relation["summary"]["seconds"] == {"static": pytest.approx(17.6), "moving": 0.0, "unresolved": 0.0}
    extra = ReferenceTrack("board", {**rec.reference.poses, 7: rec.reference.poses[rec.ids[44]]}, True)
    assert not R.fill(R.relate(rec.object_poses, extra, {**rec.times, 7: 1012.0}, object_centre=CENTRE), extra, [7])

    # Too few common frames, and no common frames at all: unresolved, not an error.
    few = R.relate({i: rec.object_poses[i] for i in rec.ids[:3]}, rec.reference, rec.times, object_centre=CENTRE)
    assert "too few frames" in few["summary"]["unresolved"] and not few["summary"]["intervals"]
    none = R.relate(rec.object_poses, ReferenceTrack("board", {}, True), rec.times, object_centre=CENTRE)
    assert none["summary"]["frames"]["common"] == 0 and none["frames"] == {} and not R.fill(none, rec.reference, rec.ids)
    json.dumps(few["summary"]), json.dumps(none["summary"])


def test_wrong_poses_in_a_rest_are_outliers_and_a_motion_must_last():
    """Frames that do not fit a static interval: singly, or in a burst shorter than ``min_run_s``, they
    are wrong poses and stay in the interval as its outliers; lasting longer they are a motion. The
    rule is in seconds, so the same burst reads the same however densely the recording was sampled."""
    R = room()
    wrong = rigid((0.0, 8.0, 0.0))                            # the object solve has the object 8 deg off

    def spoiled(step, bad):
        rec = record(grid(12.0, step), walking, lambda t: np.eye(4))
        for i in bad:
            rec.object_poses[rec.ids[i]] = rec.object_poses[rec.ids[i]] @ wrong
        return rec, R.relate(rec.object_poses, rec.reference, rec.times, object_centre=CENTRE)

    # 30 frames a second, three wrong poses in a row (0.07 s): one interval, three outliers, all of them filled.
    rec, relation = spoiled(1 / 30, [150, 151, 152])
    still = intervals(relation, "static")
    assert len(still) == 1 and still[0]["frames"] == 360 and still[0]["outliers"] == [rec.ids[i] for i in (150, 151, 152)]
    assert not intervals(relation, "moving") and abs(still[0]["scale"] * UNITS - 1) < 0.002
    repaired = R.fill(relation, rec.reference, still[0]["outliers"])
    clean = record(grid(12.0, 1 / 30), walking, lambda t: np.eye(4), noise=None)
    assert all(A.angle_deg(repaired[i][:3, :3].T @ clean.object_poses[i][:3, :3]) < 1.0 for i in still[0]["outliers"])
    # The same poses wrong for 0.3 s: that lasts, and is cut out as a motion with its buffer.
    rec, relation = spoiled(1 / 30, list(range(150, 160)))
    assert [row["frames"] for row in intervals(relation, "moving")] == [10] and len(intervals(relation, "static")) == 2
    # Five frames a second: one wrong pose is an outlier, two in a row (0.2 s) are a motion.
    rec, relation = spoiled(0.2, [30])
    assert intervals(relation, "static")[0]["outliers"] == [rec.ids[30]] and not intervals(relation, "moving")
    rec, relation = spoiled(0.2, [30, 31])
    assert [row["frame_ids"] for row in intervals(relation, "moving")] == [[rec.ids[30], rec.ids[31]]]


# --------------------------------------------------------------------------- the pieces

def test_rotation_and_centre_fits_stay_with_the_majority():
    R = room()
    rng = np.random.default_rng(0)
    true = Rotation.from_euler("xyz", [20, -35, 110], degrees=True).as_matrix()
    stack = np.stack([true] * 9 + [Rotation.from_euler("x", a, degrees=True).as_matrix() @ true for a in (40, 60, 80)])
    assert A.angle_deg(R.chordal_median(stack).T @ true) < 0.01
    assert A.angle_deg(A.mean_rotation(stack).T @ true) > 5.0                    # the mean is pulled
    a = rng.normal(size=(12, 3))
    b = 0.37 * a + [1.0, -2.0, 0.5]
    b[:3] += rng.normal(0, 0.5, (3, 3))                       # a quarter of the centres are wrong
    s, t = R.fit_centres(a, b)
    assert s == pytest.approx(0.37, abs=1e-3) and np.allclose(t, [1.0, -2.0, 0.5], atol=2e-3)
    s, t = R.fit_centres(a, b, scale=0.37)
    assert s == 0.37 and np.allclose(t, [1.0, -2.0, 0.5], atol=2e-3)
