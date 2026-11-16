"""What stands in the room, taken out of the focus label of an object that was turned (stationary.RoomOnFocus).

An analytic recording: the phone orbits a table, an object turns on the spot against the room, and a second
thing beside it stands still and was taken into the focus label. The room's solve holds the table and the
standing thing; the object's solve holds the object.
"""

from types import SimpleNamespace

import cv2
import numpy as np

from scanforge_server.handheld.recon import sfm as F, stationary

SIZE = (640, 480)
K = np.array([[800.0, 0, 320], [0, 800.0, 240], [0, 0, 1]])
FRAMES = 30


def rot_y(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def camera_in_room(azimuth_deg, distance=0.4):
    """Room -> camera for a camera on a circle about the origin, looking at it."""
    R_RC = rot_y(azimuth_deg)                                 # camera axes in the room
    centre = R_RC @ np.array([0, 0, -distance])
    T = np.eye(4)
    T[:3, :3] = R_RC.T
    T[:3, 3] = -R_RC.T @ centre
    return T


def project(T, points):
    cam = points @ T[:3, :3].T + T[:3, 3]
    return cam[:, :2] / cam[:, 2:3] * 800.0 + K[:2, 2], cam[:, 2]


class Recording:
    """``turn_deg`` per frame of the object against the room (0: it stands like everything else)."""

    def __init__(self, turn_deg=3.0, seed=0):
        rng = np.random.default_rng(seed)
        ball = rng.normal(size=(60, 3))
        self.object_points = 0.03 * ball / np.linalg.norm(ball, axis=1, keepdims=True) * rng.uniform(0.5, 1, (60, 1))
        ball = rng.normal(size=(40, 3))
        self.other = np.array([0.09, 0, 0]) + 0.02 * ball / np.linalg.norm(ball, axis=1, keepdims=True)
        self.table = np.c_[rng.uniform(-0.25, 0.25, 120), np.full(120, 0.05), rng.uniform(0.1, 0.4, 120)]
        self.ids = list(range(100, 100 + FRAMES))
        self.frames = [SimpleNamespace(id=i, t=0.1 * k) for k, i in enumerate(self.ids)]
        self.T_CR = {i: camera_in_room(-2.0 * k) for k, i in enumerate(self.ids)}
        self.T_RO = {}
        for k, i in enumerate(self.ids):
            T = np.eye(4)
            T[:3, :3] = rot_y(turn_deg * k)
            self.T_RO[i] = T
        self.T_CO = {i: self.T_CR[i] @ self.T_RO[i] for i in self.ids}
        self.rotations = {i: self.T_CR[i][:3, :3].T for i in self.ids}       # the gyro: camera axes in the room
        self.labels_hook = None
        self._labels, self._depth, self.where = {}, {}, {}
        for i in self.ids:
            labels = np.zeros(SIZE[::-1], np.uint8)
            depth = np.full(SIZE[::-1], 0.9, np.float32)
            drawn = []
            for points, T, label in ((self.table, self.T_CR[i], 0), (self.other, self.T_CR[i], 1),
                                     (self.object_points, self.T_CO[i], 1)):
                xy, z = project(T, points)
                drawn += [(zz, x, y, label) for (x, y), zz in zip(xy, z)]
            for zz, x, y, label in sorted(drawn, reverse=True):          # far first, so that near things cover them
                cv2.circle(depth, (int(round(x)), int(round(y))), 7, float(zz), -1)
                cv2.circle(labels, (int(round(x)), int(round(y))), 7, int(label), -1)
            self._labels[i], self._depth[i] = labels, depth
            self.where[i] = (project(self.T_CR[i], self.other)[0], project(self.T_CO[i], self.object_points)[0])

    def labels(self, frame_id, size=None):
        best = self.labels_hook(frame_id) if self.labels_hook is not None else None
        return best if best is not None else self._labels[frame_id]

    def depth(self, frame_id):
        return {"depth": self._depth[frame_id], "K": K}

    def solve(self, points, poses, seed):
        rng = np.random.default_rng(seed)
        observations = {}
        for i, T in poses.items():
            xy, z = project(T, points)
            seen = (z > 0) & (xy[:, 0] > 8) & (xy[:, 0] < SIZE[0] - 8) & (xy[:, 1] > 8) & (xy[:, 1] < SIZE[1] - 8)
            observations[i] = (xy[seen] + rng.normal(scale=0.2, size=(int(seen.sum()), 2)), np.flatnonzero(seen))
        return F.SfmResult(SIZE, K, dict(poses), points, np.full(len(points), 0.3), observations, {})

    def room_solve(self):
        return self.solve(np.vstack([self.table, self.other]), self.T_CR, 1)

    def object_solve(self):
        return self.solve(self.object_points, self.T_CO, 2)

    def times(self):
        return {f.id: f.t for f in self.frames}


def label_at(labels, xy):
    u = np.clip(np.rint(xy[:, 0]).astype(int), 0, SIZE[0] - 1)
    v = np.clip(np.rint(xy[:, 1]).astype(int), 0, SIZE[1] - 1)
    return labels[v, u]


def test_what_stands_in_the_room_leaves_the_label_of_a_turned_object():
    rec = Recording()
    cleaner = stationary.RoomOnFocus(rec.room_solve(), rec.object_solve(), rec, 1, rec.rotations, rec.times())
    assert cleaner.stats["runs_room"] >= 30 and cleaner.stats["views_cleaned"] >= FRAMES - 5
    rec.labels_hook = cleaner
    gone, kept = [], []
    for i in rec.ids[5:]:
        other, own = rec.where[i]
        labels = rec.labels(i)
        was = rec._labels[i]
        gone.append((label_at(labels, other)[label_at(was, other) == 1] == 3).mean())
        kept.append((label_at(labels, own)[label_at(was, own) == 1] == 1).mean())
    assert np.median(gone) > 0.9, "the standing thing stays in the focus label"
    assert np.median(kept) > 0.97 and min(kept) > 0.9, "the object itself was taken out"


def test_an_object_that_stands_still_is_never_judged():
    rec = Recording(turn_deg=0.0)
    cleaner = stationary.RoomOnFocus(rec.room_solve(), rec.object_solve(), rec, 1, rec.rotations, rec.times())
    assert cleaner.stats["runs_judged"] == 0 and cleaner.stats["runs_without_turn"] > 0
    assert not cleaner.points
    rec.labels_hook = cleaner
    assert all((rec.labels(i) == rec._labels[i]).all() for i in rec.ids)


def test_the_object_is_solved_again_only_when_something_was_found(tmp_path, monkeypatch):
    rec = Recording()
    own = rec.object_solve()
    (tmp_path / "scene").mkdir()
    rec.room_solve().save(tmp_path / "scene" / "sfm.npz")
    calls = []
    monkeypatch.setattr(stationary, "object_poses", lambda *a, **k: calls.append(1) or own)
    monkeypatch.setattr(stationary.A, "camera_rotations", lambda obs: rec.rotations)
    on, off = SimpleNamespace(room_on_focus=True), SimpleNamespace(room_on_focus=False)

    record = {"scene": {"gyro_ok": True}}
    assert stationary.clean_focus(rec, 1, own, tmp_path, off, record) is own and not calls and "room_on_focus" not in record
    assert stationary.clean_focus(rec, 1, own, tmp_path, on, {"scene": {"rejected": "the gyro disagrees"}}) is own and not calls

    stationary.clean_focus(rec, 1, own, tmp_path, on, record)
    assert len(calls) == 1 and record["room_on_focus"]["views_cleaned"] > 0 and "solved_again" in record["room_on_focus"]
    assert isinstance(rec.labels_hook, stationary.RoomOnFocus)

    still = Recording(turn_deg=0.0)
    still.room_solve().save(tmp_path / "scene" / "sfm.npz")
    monkeypatch.setattr(stationary.A, "camera_rotations", lambda obs: still.rotations)
    record = {"scene": {"gyro_ok": True}}
    assert stationary.clean_focus(still, 1, still.object_solve(), tmp_path, on, record) is not None
    assert len(calls) == 1 and record["room_on_focus"]["views_cleaned"] == 0 and still.labels_hook is None


def test_cameras_that_see_a_point_from_one_side_give_no_opinion():
    """A camera that rolls about its axis turns by any angle without moving: nothing can be placed from it."""
    def roll(deg):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        T = np.eye(4)
        T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        T[0, 3] = 3e-5 * deg / 6
        return T

    point = np.array([[0.01, -0.02, 0.4]])
    rolled = np.stack([roll(d) for d in (-6.0, 0.0, 6.0)])
    xy = np.concatenate([project(T, point)[0] for T in rolled]) + [[0.3, -0.2], [-0.25, 0.3], [0.1, 0.2]]
    assert stationary._triangulate(K, rolled, xy) is None
    orbit = np.stack([camera_in_room(a) for a in (-6.0, 0.0, 6.0)])
    seen = np.concatenate([project(T, point - [0, 0, 0.4])[0] for T in orbit])
    placed = stationary._triangulate(K, orbit, seen + [[0.3, -0.2], [-0.25, 0.3], [0.1, 0.2]])
    assert placed is not None and np.linalg.norm(placed - (point[0] - [0, 0, 0.4])) < 0.002


def test_what_was_taken_out_stays_uncertain_for_the_outline_shape():
    from scanforge_server.handheld.recon import pipeline

    rec = Recording()
    rec.size, rec.K_for = SIZE, lambda size: K
    rec.labels_hook = cleaner = stationary.RoomOnFocus(rec.room_solve(), rec.object_solve(), rec, 1, rec.rotations, rec.times())
    views = pipeline.hull_views(rec, {i: rec.T_CO[i] for i in rec.ids[5:]}, SIZE[0], 1, 8.0)
    for view in views:
        gone = cleaner.removed_pixels(view.id, SIZE)
        assert gone is not None and gone.sum() > 500
        assert (view.labels[gone] == 3).all(), "the band rule read cleaned pixels as background or object"
