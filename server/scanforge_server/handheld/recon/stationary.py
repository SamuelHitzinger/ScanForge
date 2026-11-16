"""Which pose solve for the chosen object: its own pixels, or the whole static scene?

There are two ways of recording an object, and the dataset does not say which was used. Turned
in the hand, the object moves against the room and only its own pixels can pose it (the object
path as it always was). Standing on a table while the phone walks round it, object and room
are one rigid body. Posing such an object from its own pixels alone failed on the real
recording "cap8" (292 of 298 views registered, rotations 5 deg off the gyro between
consecutive frames, a 12 mm flake for an 80 mm duck); posing the room alone gives the right
rotations and weak camera positions (the cloth under the object has no features, everything
else is a metre away). Features of both in one solve give what each lacks: the room's
rotations and, from the object 20 cm in front of the lens, the camera positions (on cap8:
297 of 299 views, 0.2 deg off the gyro, camera travel 1.9 times the distance of the tracked
points against 0.26 for the room alone; all 297 views then agree on the object's outline at
0.99 and the model is 1.7 mm from the reference duck, where the in-hand model is 0.9 mm).

The order of the decision follows its cost; a pose solve is 12 to 25 minutes of GPU:

1. The gyro, free: how far did the phone turn (``attitude.phone_turn``)? Below
   ``walk_min_turn_deg`` the object was turned in the hand and nothing here runs: such a
   capture stays on exactly the path it had.
2. Otherwise the scene (background and object pixels together) is solved for the frames the
   object path would use, and the result must agree with the gyro (``attitude.agreement``),
   which is a valid witness exactly because this solve claims that everything stands still.
3. The outline consensus of the object path then judges those poses like any others. Scene
   poses that the object's outlines (or its depth, for the scale) reject are taken to mean that
   the object moved in the room after all; only then is the object solved on its own.

What the two checks do not prove: that the object stood still. The gyro vouches for the
camera's rotations, not its positions and not the object; the outlines notice an object that
moved only as far as its outline changed with the move. An object that turns about a vertical
axis while the phone walks round it passes both as far as it is symmetric about that axis: the
outlines agree on the part that looks the same from every side, and the model is that part
without what stood off the axis (analytic test: a dome with a 12 mm bump comes back as the
dome, all views agreeing at 0.93 instead of 0.99). Two things stand against it, neither
tested on a recording: a real pose solve finds few points on a surface that moves against the
room, and too few of them send the object to its own solve (``segment_part``); and stereo
finds no consistent depth there, which the pipeline reports as a model carried by outlines
only.

The result handed on is the scene's poses with the sparse points that lie on the object, in
the shape of an object-only solve, so that scale, bounds, consensus, hull and stereo run
unchanged. The frame of the model is then the room's.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import attitude as A, scale as S, sfm as F
from .dataset import Observations, capture_workflow
from .errors import NotReconstructable
from .scene import camera_motion


def segment_part(sfm: F.SfmResult, obs: Observations, segment: int, *, min_points: int = 20) -> F.SfmResult | None:
    """A scene solve reduced to what an object-only solve would hold: all poses, and of the sparse
    points those whose image observations lie on the segment (at least two, and at least half of
    all the point's observations: a point on the table next to the object is hidden behind it in
    some views, where its track ends, not continues on the object). Observations on other labels
    are dropped; the scale is measured at the remaining ones. None with fewer than ``min_points``."""
    width, height = sfm.size
    total, inside, on_segment = np.zeros(len(sfm.points), int), np.zeros(len(sfm.points), int), {}
    for fid, (xy, index) in sfm.observations.items():
        labels = obs.labels(fid, sfm.size)
        u = np.clip(np.rint(xy[:, 0]).astype(int), 0, width - 1)
        v = np.clip(np.rint(xy[:, 1]).astype(int), 0, height - 1)
        on_segment[fid] = labels[v, u] == segment
        np.add.at(total, index, 1)
        np.add.at(inside, index, on_segment[fid])
    keep = (inside >= 2) & (2 * inside >= total)
    if keep.sum() < min_points:
        return None
    remap = np.full(len(sfm.points), -1, int)
    remap[keep] = np.arange(int(keep.sum()))
    observations = {}
    for fid, (xy, index) in sfm.observations.items():
        mine = on_segment[fid] & keep[index]
        observations[fid] = (xy[mine], remap[index[mine]])
    stats = {**sfm.stats, "segment_points": int(keep.sum()),
             "observations_per_frame_on_segment": float(np.mean([len(v[1]) for v in observations.values()]))}
    return F.SfmResult(sfm.size, sfm.K, dict(sfm.poses), sfm.points[keep], sfm.point_error_px[keep], observations, stats)


def track_spans(sfm: F.SfmResult, obs: Observations, segment: int, *, min_points: int = 50) -> dict | None:
    """How long the solve followed its points on the object compared with its points on the room.

    A point of a body that stands still is seen again from view to view for as long as it faces
    the camera. A point on an object that moves in the room fits the room's solve only over the few
    neighbouring views between which it hardly moved; its track ends there and another begins.
    ``span`` is the number of solved views from a point's first to its last sighting, taken as the
    median over the points of each kind; ``ratio`` is object over room.

    Measured on solves of scene and object together that all agreed with the gyro: an object
    standing still 45 against 13 views (ratio 3.5, synthetic, exact truth) and 54 against 15 (3.6,
    the real duck on a cloth); an object turned in the hand while the phone moved round it 11
    against 57 (0.19, synthetic): the gyro said nothing against that solve, because it vouches for
    the camera, and the object's outlines did not either. None with fewer than ``min_points`` of
    either kind (then there is nothing to compare)."""
    order = {fid: k for k, fid in enumerate(sorted(sfm.poses))}
    width, height = sfm.size
    count = np.zeros(len(sfm.points), int)
    inside = np.zeros(len(sfm.points), int)
    first, last = np.full(len(sfm.points), len(order)), np.full(len(sfm.points), -1)
    for fid, (xy, index) in sfm.observations.items():
        labels = obs.labels(fid, sfm.size)
        u = np.clip(np.rint(xy[:, 0]).astype(int), 0, width - 1)
        v = np.clip(np.rint(xy[:, 1]).astype(int), 0, height - 1)
        np.add.at(count, index, 1)
        np.add.at(inside, index, labels[v, u] == segment)
        np.minimum.at(first, index, order[fid])
        np.maximum.at(last, index, order[fid])
    span = last - first + 1
    on_object, on_room = (inside >= 2) & (2 * inside >= count), (inside == 0) & (count >= 2)
    if on_object.sum() < min_points or on_room.sum() < min_points:
        return None
    mine, room = float(np.median(span[on_object])), float(np.median(span[on_room]))
    return {"object_points": int(on_object.sum()), "room_points": int(on_room.sum()), "object_span_views": mine,
            "room_span_views": room, "ratio": mine / max(room, 1.0), "views": len(order)}


class StaticOnFocus:
    """Label maps with the static scene taken out of the focus label of an object that moved.

    The room's solve knows what stands still: a point it follows through most of the recording
    did not move, whatever label it carries. When the object was turned in the hand, such a point
    on the focus label is not the object: the tracker took something that stands in the room for
    part of it (measured on a ground-truth recording: a second block of the same look on the
    table, taken into the focus label whenever the target passed it; label agreement 0.75; its
    features entered the object's pose solve, and the model came out 9 deg and 11 mm wrong, where
    true labels give 0.14 deg and 0.3 mm).

    In every view each focus pixel is given to the nearest tracked point on the focus label, and
    the pixels nearest to a static one become *uncertain*: no feature is taken there and no
    outline is carved from them. Only points followed over at least ``min_share`` of the solved
    views count as static (an object that lay still for a while before it was picked up is not
    followed that long), and only views with at least ``min_points`` of them are touched."""

    def __init__(self, solved: F.SfmResult, obs: Observations, segment: int, *, min_share: float = 0.5,
                 min_points: int = 10):
        self.segment, self.size, self.obs, self.previous = segment, tuple(solved.size), obs, obs.labels_hook
        order = {fid: k for k, fid in enumerate(sorted(solved.poses))}
        count = np.zeros(len(solved.points), int)
        inside = np.zeros(len(solved.points), int)
        first, last = np.full(len(solved.points), len(order)), np.full(len(solved.points), -1)
        on = {}
        width, height = self.size
        for fid, (xy, index) in solved.observations.items():
            labels = obs.labels(fid, self.size)
            u = np.clip(np.rint(xy[:, 0]).astype(int), 0, width - 1)
            v = np.clip(np.rint(xy[:, 1]).astype(int), 0, height - 1)
            on[fid] = labels[v, u] == segment
            np.add.at(count, index, 1)
            np.add.at(inside, index, on[fid])
            np.minimum.at(first, index, order[fid])
            np.maximum.at(last, index, order[fid])
        # Static is a property of the point, whatever label most of its sightings carry: the neighbour
        # that was taken for the object in a third of the views is background in the others.
        static = (count >= 2) & (last - first + 1 >= min_share * len(order))
        self.points = {}                                     # frame id -> (xy of static points, xy of the object's)
        for fid, (xy, index) in solved.observations.items():
            still = on[fid] & static[index]
            if still.sum() >= min_points:
                self.points[fid] = (xy[still], xy[on[fid] & ~static[index]])
        self.stats = {"static_points_seen_on_focus": int((static & (inside > 0)).sum()), "static_points": int(static.sum()),
                      "views_cleaned": len(self.points), "views": len(order), "min_share": min_share}
        self.cache = {}

    def __call__(self, frame_id: int):
        if frame_id not in self.points:
            return self.previous(frame_id) if self.previous is not None else None
        if frame_id not in self.cache:
            labels = self._plain(frame_id).copy()
            still, moving = self.points[frame_id]
            near_still, near_moving = (self._distance(p, labels.shape) for p in (still, moving))
            labels[(labels == self.segment) & (near_still < near_moving)] = 3        # uncertain: abstains everywhere
            self.cache[frame_id] = labels
        return self.cache[frame_id]

    def _plain(self, frame_id: int) -> np.ndarray:
        """The labels as they were before this hook (with any earlier hook), at the solve's size."""
        mine, self.obs.labels_hook = self.obs.labels_hook, self.previous
        try:
            return self.obs.labels(frame_id, self.size)
        finally:
            self.obs.labels_hook = mine

    @staticmethod
    def _distance(points: np.ndarray, shape) -> np.ndarray:
        if not len(points):
            return np.full(shape, np.inf, np.float32)
        free = np.ones(shape, np.uint8)
        u = np.clip(np.rint(points[:, 0]).astype(int), 0, shape[1] - 1)
        v = np.clip(np.rint(points[:, 1]).astype(int), 0, shape[0] - 1)
        free[v, u] = 0
        return cv2.distanceTransform(free, cv2.DIST_L2, 3)


def _triangulate(K, T, xy, rounds: int = 10, min_parallax_deg: float = 2.0):
    """The point that the sightings ``xy`` of the cameras ``T`` agree on best, or None when they cannot say:
    cameras that see it from (nearly) one direction (a camera that only rolls about its axis turns by any
    angle without moving), a point behind a camera, a fit that does not settle. None must be read as "no
    opinion": a point that could not be placed is not a point that the cameras contradict."""
    P = K @ T[:, :3, :]
    A = np.concatenate([xy[:, 0:1] * P[:, 2] - P[:, 0], xy[:, 1:2] * P[:, 2] - P[:, 1]])
    X = np.linalg.svd(A)[2][-1]
    if abs(X[3]) < 1e-12:
        return None
    X = X[:3] / X[3]
    fx, fy = K[0, 0], K[1, 1]

    def residual(X):
        cam = np.einsum("nij,j->ni", T[:, :3, :3], X) + T[:, :3, 3]
        z = cam[:, 2]
        if not np.isfinite(cam).all() or (z < 1e-9).any():
            return None, cam
        return np.stack([fx * cam[:, 0] / z + K[0, 2] - xy[:, 0], fy * cam[:, 1] / z + K[1, 2] - xy[:, 1]], axis=1).ravel(), cam

    r, cam = residual(X)
    if r is None:
        return None
    for _ in range(rounds):
        z = cam[:, 2]
        J = np.zeros((len(xy), 2, 3))
        J[:, 0, 0], J[:, 0, 2] = fx / z, -fx * cam[:, 0] / z ** 2
        J[:, 1, 1], J[:, 1, 2] = fy / z, -fy * cam[:, 1] / z ** 2
        J = np.einsum("nab,nbc->nac", J, T[:, :3, :3]).reshape(-1, 3)
        step = np.linalg.lstsq(J, r, rcond=None)[0]
        for _ in range(6):                                   # a step is taken only if it fits better
            r_new, cam_new = residual(X - step)
            if r_new is not None and r_new @ r_new < r @ r:
                break
            step = step / 2
        else:
            break
        gain = r @ r - r_new @ r_new
        X, r, cam = X - step, r_new, cam_new
        if gain < 1e-6:
            break
    centres = -np.einsum("nji,nj->ni", T[:, :3, :3], T[:, :3, 3])
    rays = X - centres
    rays /= np.linalg.norm(rays, axis=1, keepdims=True).clip(min=1e-12)
    parallax = np.degrees(np.arccos(np.clip(rays @ rays.T, -1.0, 1.0))).max()
    return X if parallax >= min_parallax_deg else None


def _error(K, T, X, xy):
    cam = np.einsum("nij,nj->ni", T[:, :3, :3], X) + T[:, :3, 3]
    uv = cam @ K.T
    return np.linalg.norm(uv[:, :2] / uv[:, 2:3] - xy, axis=1), cam[:, 2]


def _angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)))


class RoomOnFocus:
    """Label maps with what stands in the room taken out of the focus label of an object that was turned.

    Needs two pose solves: the room's (background and focus pixels in one solve, accepted by the gyro) and the
    object's own. A point the room's solve followed on the focus label is one of three things: a true point of
    something that stands in the room and was taken into the label (a look-alike beside the target, the table
    under it), a point of the turning object that the room's solve mistook for a standing one, or several object
    points joined into one track. Track lifetime does not tell them apart (``StaticOnFocus``: any share that
    catches a look-alike also erases an object that rested for part of the recording). This asks instead,
    stretch by stretch, whose cameras explain the sightings:

    1. Every room track ever sighted on the focus label is cut into runs of sightings at most ``gap_s`` apart
       (one run is one physical point).
    2. A run is judged only if the object demonstrably turned against the room while it lasted (the rotation
       ``attitude[i] @ R_CO[i]`` changes by ``min_turn_deg`` over at least ``min_frames`` frames). Runs of an
       object that lies still are never judged, so nothing of it can be removed.
    3. The run is the room's when its sightings, triangulated with the object's cameras, miss by more than
       ``ratio`` times the room solve's own error on them; the object's when the object's cameras fit better.
    4. A room sighting counts only where the depth sensor agrees with the room point's depth to
       ``depth_tolerance``: that drops the sightings where the object passes in front of the point.
    5. In views with at least ``min_points`` such sightings each focus pixel goes to the nearest decided
       sighting, in metres (back-projected with the depth sensor), and becomes *uncertain* if that one is the
       room's.

    Measured on the one ground-truth recording that has the failure (a second block of the same look on the
    table, taken into the focus label from the moment the two touch in the image; the model came out 9 deg and
    11 mm wrong): 91 % of the absorbed pixels and 88 % of its feature observations removed at 98 % precision,
    0.07 % of the target lost; nothing touched on a recording with true labels and on one where the object rests
    for 40 % of the frames. Recall falls late in that scan (0.97 -> 0.76 by sixths). The thresholds were chosen
    on those same recordings; an independent re-run confirmed the figures and found the controls untouched for
    every setting with ``ratio`` 2, also with a noisier depth sensor and every second or third frame.

    Limits: no room solve, no rule (the phone turned less than ``walk_min_turn_deg``, or the gyro refused the
    scene); an object moved without turning is never judged; the test leans on the object's own solve, so a
    look-alike with more surface detail than the target could own that solve; one at the target's distance loses
    the spread in metres."""
    def __init__(self, scene, own, obs, segment: int, rotations: dict, times: dict, *, gap_s: float = 0.5,
                 min_turn_deg: float = 5.0, ratio: float = 2.0, min_frames: int = 3, depth_tolerance: float | None = 0.08,
                 min_points: int = 10, spread: str = "space", floor_px: float = 0.5, seeds: str = "judged",
                 depth_spread_m: float = 0.05):
        self.segment, self.size, self.obs, self.previous = segment, tuple(scene.size), obs, obs.labels_hook
        self.K, self.spread, self.min_points = np.asarray(scene.K, float), spread, min_points
        ids = [i for i in sorted(scene.poses) if i in own.poses and i in rotations and times.get(i) is not None]
        pos = {fid: k for k, fid in enumerate(ids)}
        t = np.array([times[i] for i in ids], float)
        T_CR = np.stack([scene.poses[i] for i in ids])
        T_CO = np.stack([own.poses[i] for i in ids])
        turn = np.stack([rotations[i] @ own.poses[i][:3, :3] for i in ids])        # object -> gyro reference
        width, height = self.size
        frame, xy, point, on, depth = [], [], [], [], []
        for fid in ids:
            a, b = scene.observations[fid]
            labels = obs.labels(fid, self.size)
            u = np.clip(np.rint(a[:, 0]).astype(int), 0, width - 1)
            v = np.clip(np.rint(a[:, 1]).astype(int), 0, height - 1)
            sensor = obs.depth(fid)
            depth.append(S.sample_depth(sensor["depth"], sensor["K"], a, self.K, max_spread=depth_spread_m)
                         if sensor is not None else np.full(len(b), np.nan))
            frame.append(np.full(len(b), pos[fid]))
            xy.append(a)
            point.append(b)
            on.append(labels[v, u] == segment)
        frame, xy, point, on, depth = (np.concatenate(x) for x in (frame, xy, point, on, depth))
        e_room, z_room = _error(self.K, T_CR[frame], np.asarray(scene.points, float)[point], xy)
        n = len(scene.points)
        seen_on = np.bincount(point, weights=on, minlength=n) > 0
        count = np.bincount(point, minlength=n)
        # the room solve's unit, from what never carried the focus label
        ref = ~seen_on[point] & (count[point] >= 3) & np.isfinite(depth) & (z_room > 1e-9)
        self.metres_per_unit = float(np.median(depth[ref] / z_room[ref])) if ref.sum() >= 50 else None
        residual = depth / (z_room * self.metres_per_unit) - 1.0 if self.metres_per_unit else np.full(len(point), np.nan)
        order = np.argsort(point, kind="stable")
        start = np.searchsorted(point[order], np.arange(n + 1))
        room = np.zeros(len(point), bool)
        objects = np.zeros(len(point), bool)                 # sightings of runs that the object's cameras explain better
        stats = {"runs_judged": 0, "runs_room": 0, "runs_object": 0, "runs_too_short": 0, "runs_without_turn": 0,
                 "runs_not_placed": 0}
        for j in np.flatnonzero(seen_on):
            k = order[start[j]:start[j + 1]]
            k = k[np.argsort(frame[k], kind="stable")]
            for run in np.split(k, np.flatnonzero(np.diff(t[frame[k]]) > gap_s) + 1):
                frames = np.unique(frame[run])
                if len(frames) < min_frames:
                    stats["runs_too_short"] += 1
                    continue
                if _angle(turn[frames[0]].T @ turn[frames]).max() < min_turn_deg:
                    stats["runs_without_turn"] += 1
                    continue
                X = _triangulate(self.K, T_CO[frame[run]], xy[run])
                if X is None:
                    stats["runs_not_placed"] += 1
                    continue
                e_object = float(np.median(_error(self.K, T_CO[frame[run]], np.tile(X, (len(run), 1)), xy[run])[0]))
                stats["runs_judged"] += 1
                e_run = float(np.median(e_room[run]))
                if e_object > ratio * max(e_run, floor_px):
                    stats["runs_room"] += 1
                    room[run] = True
                elif e_object < e_run:
                    stats["runs_object"] += 1
                    objects[run] = True
        flagged = room & on
        if depth_tolerance is not None:
            flagged &= np.abs(residual) <= depth_tolerance
        self.flagged = {ids[k]: xy[(frame == k) & flagged] for k in range(len(ids))}
        self.points = {}
        for k, fid in enumerate(ids):
            still = xy[(frame == k) & flagged]
            if len(still) < min_points:
                continue
            if seeds == "judged":
                # the object's: sightings of runs its cameras explain better than the room's, and keypoints of its
                # own solve that the room's solve could not use at all; a sighting that neither test decided
                # (a run too short, no turn, both fit) speaks for nobody
                taken = {(round(float(x), 2), round(float(y), 2)) for x, y in xy[frame == k]}
                mine = xy[(frame == k) & on & objects]
            else:
                taken = {(round(float(x), 2), round(float(y), 2)) for x, y in still}
                mine = xy[(frame == k) & on & ~flagged]
            a, _ = own.observations[fid]
            a = np.asarray([p for p in a if (round(float(p[0]), 2), round(float(p[1]), 2)) not in taken]).reshape(-1, 2)
            self.points[fid] = (still, np.concatenate([mine, a]))
        self.stats = {**stats, "sightings_flagged": int(flagged.sum()), "views_cleaned": len(self.points), "views": len(ids),
                      "room_metres_per_unit": self.metres_per_unit}
        self.cache = {}

    # ---------------------------------------------------------------- the hook
    def __call__(self, frame_id: int):
        if frame_id not in self.points:
            return self.previous(frame_id) if self.previous is not None else None
        if frame_id not in self.cache:
            labels = self._plain(frame_id).copy()
            labels[self.removed(frame_id, labels)] = 3                                 # uncertain: abstains everywhere
            self.cache[frame_id] = labels
        return self.cache[frame_id]

    def plain(self, frame_id: int, size) -> np.ndarray:
        """The labels as they are without this hook (with any earlier one), at ``size``."""
        mine, self.obs.labels_hook = self.obs.labels_hook, self.previous
        try:
            return self.obs.labels(frame_id, tuple(size))
        finally:
            self.obs.labels_hook = mine

    def removed_pixels(self, frame_id: int, size):
        """Boolean map at ``size`` of the pixels this hook made uncertain, None for a view it left alone. For
        readers that reinterpret uncertain pixels (``pipeline.carving_labels`` turns the outline band back into
        an outline): what was taken out here must stay uncertain for them."""
        if frame_id not in self.points:
            return None
        gone = ((self(frame_id) == 3) & (self._plain(frame_id) != 3)).astype(np.uint8)
        if gone.shape[1::-1] != tuple(size):
            gone = cv2.resize(gone, tuple(size), interpolation=cv2.INTER_NEAREST)
        return gone > 0

    def removed(self, frame_id: int, labels: np.ndarray) -> np.ndarray:
        still, moving = self.points[frame_id]
        focus = labels == self.segment
        near_still, near_moving = (self._distance(p, labels.shape) for p in (still, moving))
        out = focus & (near_still < near_moving)
        sensor = self.obs.depth(frame_id) if self.spread == "space" else None
        if sensor is None:
            return out
        # nearest in space where the depth sensor has a value for the pixel and for sightings of both kinds
        ys, xs = np.nonzero(focus[::2, ::2])
        pix = np.stack([xs * 2, ys * 2], axis=1).astype(float)
        z = S.sample_depth(sensor["depth"], sensor["K"], pix, self.K, max_spread=1.0)
        zs, zm = (S.sample_depth(sensor["depth"], sensor["K"], p, self.K, max_spread=1.0) if len(p) else np.zeros(0) for p in (still, moving))
        if np.isfinite(zs).sum() < self.min_points or np.isfinite(zm).sum() < self.min_points:
            return out
        Kinv = np.linalg.inv(self.K)

        def lift(p, depth):
            ok = np.isfinite(depth)
            return (np.c_[p[ok], np.ones(int(ok.sum()))] @ Kinv.T) * depth[ok, None], ok
        P, ok = lift(pix, z)
        d_still = cKDTree(lift(still, zs)[0]).query(P)[0]
        d_moving = cKDTree(lift(moving, zm)[0]).query(P)[0]
        small = np.zeros((focus.shape[0] + 1) // 2 * ((focus.shape[1] + 1) // 2), bool).reshape((focus.shape[0] + 1) // 2, -1)
        known = np.zeros_like(small)
        px = pix[ok].astype(int) // 2
        small[px[:, 1], px[:, 0]] = d_still < d_moving
        known[px[:, 1], px[:, 0]] = True
        big = np.kron(small, np.ones((2, 2), bool))[:focus.shape[0], :focus.shape[1]]
        known = np.kron(known, np.ones((2, 2), bool))[:focus.shape[0], :focus.shape[1]]
        return focus & np.where(known, big, out)

    def _plain(self, frame_id: int) -> np.ndarray:
        mine, self.obs.labels_hook = self.obs.labels_hook, self.previous
        try:
            return self.obs.labels(frame_id, self.size)
        finally:
            self.obs.labels_hook = mine

    @staticmethod
    def _distance(points: np.ndarray, shape) -> np.ndarray:
        if not len(points):
            return np.full(shape, np.inf, np.float32)
        free = np.ones(shape, np.uint8)
        u = np.clip(np.rint(points[:, 0]).astype(int), 0, shape[1] - 1)
        v = np.clip(np.rint(points[:, 1]).astype(int), 0, shape[0] - 1)
        free[v, u] = 0
        return cv2.distanceTransform(free, cv2.DIST_L2, 3)


def scene_poses(obs: Observations, segment: int, frame_ids, rotations: dict, work, config, *, cancel=None,
                reuse: bool = True, progress=None):
    """(solve reduced to the object | None, record): the object's frames posed from everything
    that stands still. None, with the reason in ``record["rejected"]``, when the scene gives no
    solve, when the solve disagrees with the gyro, or when it holds no points on the object."""
    try:
        solved = F.run_sfm(obs, (0, segment), work, config=config.sfm, frame_ids=frame_ids, cancel=cancel,
                           reuse=reuse, progress=progress)
    except NotReconstructable as exc:
        return None, {"rejected": f"the scene could not be solved ({exc})"}
    gyro = A.agreement(solved.poses, rotations)
    record = {"registration": {k: v for k, v in solved.stats.items() if k != "config"}, "gyro": gyro,
              "motion": camera_motion(solved)}
    if gyro is None:
        record["rejected"] = "too few registered frames carry a phone attitude to check the scene's poses"
    elif gyro["coverage"] < config.gyro_min_coverage:
        record["rejected"] = (f"only {gyro['frames']} of the scene's {gyro['poses']} poses carry a phone attitude, too few "
                              "to check the solve against the gyro")
    elif gyro["step_deg"]["median"] > config.gyro_max_step_deg or gyro["tilt_deg"]["median"] > config.gyro_max_tilt_deg:
        record["rejected"] = (f"the scene's poses disagree with the phone's gyro (median {gyro['step_deg']['median']:.2f} deg "
                              f"between consecutive frames, {gyro['tilt_deg']['median']:.1f} deg in tilt over the recording)")
        # Not standing still, then. If the solve's points lie mostly on the object, its frame is the object's:
        # the room's points joined it only while the object lay still. It is the object's solve, already made.
        part = segment_part(solved, obs, segment) if config.scene_object_share > 0 else None
        share = 0.0 if part is None else len(part.points) / max(1, len(solved.points))
        record["object_point_share"] = share
        if part is not None and share >= config.scene_object_share:
            # Most points on the object says whose frame it is, not that every view was posed from the
            # object: a view may have registered on the room alone, and while the object was turned
            # that is the camera in the room, not at the object. Only views that hold enough of the
            # object's points, and mostly those, are handed on; with too few of them nothing is.
            follows = sorted(i for i, (_, index) in part.observations.items()
                             if len(index) >= 20 and 2 * len(index) >= len(solved.observations[i][1]))
            record["frames_following_object"] = len(follows)
            if len(follows) >= max(3, config.sfm.min_model_fraction * solved.stats.get("frames_used", len(solved.poses))):
                part.poses = {i: part.poses[i] for i in follows}
                part.observations = {i: part.observations[i] for i in follows}
                dropped = set(solved.poses) - set(follows)
                part.stats = {**part.stats, "frames_registered": len(follows),
                              "unregistered": sorted(set(part.stats.get("unregistered", [])) | dropped)}
                record["object_frame"] = True
                return part, record
    else:
        record["gyro_ok"] = True                             # the room's cameras are sound, whatever the object did
        part = segment_part(solved, obs, segment)
        spans = record["tracks"] = track_spans(solved, obs, segment)
        if part is None:
            record["rejected"] = "the scene's solve holds too few surface points on the object"
        elif spans is not None and spans["ratio"] < config.scene_min_track_ratio and capture_workflow(obs) != "static":
            # The gyro vouches for the camera, not for the object. This does: see ``track_spans``. Not asked
            # when the recording itself says that the object stands: the ratio also falls when the room is
            # far richer in detail than the object (a real duck standing on a printed board: 10 against
            # 39 views, 0.26), and the person's word then outweighs it. Outlines and sensor still judge.
            record["rejected"] = (f"the scene's solve follows the object's surface points over far fewer views (a median of "
                                  f"{spans['object_span_views']:.0f}) than the room's ({spans['room_span_views']:.0f}): the "
                                  "object did not stand still in the room")
            if config.clean_static_focus:
                # The room's solve is good (the gyro said so) and the object moved in it: whatever the room's
                # solve followed all along on the focus label stands in the room and is not the object.
                cleaner = StaticOnFocus(solved, obs, segment)
                record["static_on_focus"] = cleaner.stats
                if cleaner.points:
                    obs.labels_hook = cleaner
        else:
            return part, record
    return None, record


def solve_poses(obs: Observations, segment: int, work, config, *, cancel=None, reuse: bool = True, progress=None):
    """(pose solve, record of the decision) for the chosen object.

    ``work`` holds the object-only solve as before; the scene solve lives in ``work/scene``, so
    neither invalidates the other's cache. ``record["used"]`` is "scene" or "object"; with
    "scene" the caller must still let the outline consensus judge the poses and call
    ``object_poses`` when it refuses."""
    rotations = A.camera_rotations(obs)
    ids = F.select_frames(obs, segment, config.sfm) if rotations else []     # the frames the object path would use
    have = sum(i in rotations for i in ids)
    enough = have >= config.gyro_min_coverage * len(ids)                     # else the gyro cannot vouch for a solve
    turn = A.phone_turn(rotations, ids) if enough else None
    record = {"used": "object", "phone_turn": turn, "scene": None}
    if turn is None:
        if A.camera_axes(obs) is None:
            why = "the dataset was taken by a camera whose motion-sensor axes are not known, so the phone's attitude is not used"
        elif not rotations:
            why = "the dataset carries no phone attitude"
        else:
            why = f"only {have} of the {len(ids)} working frames carry a phone attitude, too few to say how the phone moved"
        record["reason"] = why + "; the capture is taken as an object turned in the hand"
    elif turn["turn_deg"] < config.walk_min_turn_deg:
        record["reason"] = (f"the phone turned {turn['turn_deg']:.0f} deg during the recording (below "
                            f"{config.walk_min_turn_deg:.0f}): the object was turned in front of it")
    else:
        part, record["scene"] = scene_poses(obs, segment, ids, rotations, work / "scene", config, cancel=cancel,
                                            reuse=reuse, progress=progress)
        if part is not None and record["scene"].get("object_frame"):
            record.update(reused_scene=True, reason=(
                f"the phone turned {turn['turn_deg']:.0f} deg during the recording, but {record['scene']['rejected']}: the "
                f"object did not stand still. {100 * record['scene']['object_point_share']:.0f} % of that solve's surface "
                "points lie on the object, so it is the object's own solve (the room's points joined it only while the "
                "object lay still) and is used as such"))
            return part, record
        if part is not None:
            gyro = record["scene"]["gyro"]
            record.update(used="scene", reason=(
                f"the phone turned {turn['turn_deg']:.0f} deg during the recording, and poses of the whole static scene "
                f"agree with its gyro to {gyro['step_deg']['median']:.2f} deg between consecutive frames: the capture "
                "is taken as an object standing still while the phone moved round it (the gyro vouches for the "
                "camera's rotations; that the object kept still is checked by its outlines only)"))
            return part, record
        record["reason"] = (f"the phone turned {turn['turn_deg']:.0f} deg during the recording, but "
                            f"{record['scene']['rejected']}; the object is posed from its own pixels")
    try:
        own = object_poses(obs, segment, work, config, cancel=cancel, reuse=reuse, progress=progress)
        return clean_focus(obs, segment, own, work, config, record, cancel=cancel, reuse=reuse, progress=progress), record
    except NotReconstructable as exc:
        raise refused(exc, record) from exc


def refused(exc: NotReconstructable, record: dict) -> NotReconstructable:
    """A refusal that also says which pose source was tried and why, when that was a decision (the
    phone walked): the report that would carry the record is never written for a refused capture."""
    if record.get("scene") is None:
        return exc
    return NotReconstructable(f"{exc} (Pose source: {record['reason']}.)")


def object_poses(obs: Observations, segment: int, work, config, *, cancel=None, reuse: bool = True, progress=None):
    """The object posed from its own pixels: the solve every in-hand capture uses."""
    return F.run_sfm(obs, segment, work, config=config.sfm, cancel=cancel, reuse=reuse, progress=progress)


def clean_focus(obs: Observations, segment: int, own: F.SfmResult, work, config, record: dict, *, cancel=None,
                reuse: bool = True, progress=None) -> F.SfmResult:
    """The object's own solve, made again without what stands in the room when the room's solve shows that
    the focus label holds some of it (``RoomOnFocus``). ``work`` is the object solve's folder; the room's solve
    is read from ``work/scene`` and must have been accepted by the gyro in this run (``record["scene"]``).
    What was found is recorded as ``record["room_on_focus"]``; the label hook stays on the dataset, so that
    outlines and stereo see the same labels as the solve."""
    scene = record.get("scene") or {}
    kept = Path(work) / "scene" / "sfm.npz"
    if not (getattr(config, "room_on_focus", False) and scene.get("gyro_ok") and kept.is_file()):
        return own
    times = {f.id: f.t for f in obs.frames if getattr(f, "t", None) is not None}
    rotations = A.camera_rotations(obs)
    try:
        room = F.SfmResult.load(kept)
        cleaner = RoomOnFocus(room, own, obs, segment, rotations, times)
    except Exception as exc:                                 # a check on the labels: it must not cost the solve
        record["room_on_focus"] = {"failed": f"{type(exc).__name__}: {exc}"}
        return own
    record["room_on_focus"] = found = dict(cleaner.stats)
    if not cleaner.points:
        return own
    obs.labels_hook = cleaner
    try:
        again = object_poses(obs, segment, work, config, cancel=cancel, reuse=reuse, progress=progress)
    except NotReconstructable as exc:
        # The cleaned labels gave no solve: back to the labels as they were, and to their solve (made again,
        # because the folder now holds the failed one and the second pass continues from the folder).
        obs.labels_hook = cleaner.previous
        found["refused"] = str(exc)
        return object_poses(obs, segment, work, config, cancel=cancel, reuse=reuse, progress=progress)
    found["solved_again"] = {"frames_registered": len(again.poses), "points": int(len(again.points)),
                             "before": {"frames_registered": len(own.poses), "points": int(len(own.points))}}
    # The first test leaned on a solve that held some of the room; the solve made without it is the better
    # witness. The test once more with it, on the labels as they were, for what outlines and stereo read (the
    # poses are not solved a third time: on ground truth the second solve is as good as one from true labels).
    obs.labels_hook = cleaner.previous
    try:
        refined = RoomOnFocus(room, again, obs, segment, rotations, times)
    except Exception as exc:
        refined, found["refined"] = None, {"failed": f"{type(exc).__name__}: {exc}"}
    if refined is not None and refined.points:
        obs.labels_hook, found["refined"] = refined, dict(refined.stats)
    else:
        obs.labels_hook = cleaner
    return again


def outlines_rejected(record: dict, reason) -> dict:
    """The record after the object's own views (outline consensus, or depth for the scale) refused
    the scene's poses."""
    scene = {**record["scene"], "rejected": f"the object's views do not fit the scene's poses ({reason})"}
    scene.pop("object_frame", None)
    turn = record["phone_turn"]["turn_deg"]
    return {**{k: v for k, v in record.items() if k != "reused_scene"}, "used": "object", "scene": scene,
            "reason": f"the phone turned {turn:.0f} deg during the recording, but {scene['rejected']}: the object "
                      "probably moved in the room, and it is posed from its own pixels"}
