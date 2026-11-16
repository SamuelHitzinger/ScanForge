"""The room as a reference, and what an object solve and a reference say together.

An object turned in the hand is posed from its own pixels, about 6 % of the image. What stands
still around it is posed from the rest, and that says where the camera was whatever the object
did. Two things live here:

``background_track``  a sparse pose solve of the background label as a ``ReferenceTrack``: fewer
                      frames and fewer features than the object's solve, accepted only when the
                      phone's gyro confirms its rotations, the camera travelled far enough to
                      place the scene, and the depth sensor gives it a unit.
``relate`` / ``fill`` where the object kept one rigid relation to a reference (it lay on the
                      table, stood on the board, was fixed to a carrier) and where it was moved;
                      for the first, the object's pose follows from the reference alone, also in
                      frames its own solve did not register.

A background is not always a reference. On the real in-hand capture (a toy on a plain bedsheet,
turned in the hand from 24 s on) the background label covers 83 % of the image and gives a
median of 6 features per view (48 while the toy lay and the phone walked, 3 to 8 in the hand,
where the lens is focused on the toy): 47 of 4950 view pairs connect, 9 of 100 views form a
model, and there is no track. That is what a plain surface gives; a printed board is the
reference for such a scene.

How ``relate`` decides. With the object rigid to the reference, the camera centres in the object
frame (units of the object solve) and in the reference frame are related by one similarity,
``c_R = s R c_O + t``, and ``R_CR^T R_CO`` is that same ``R`` in every frame. The rotation is
estimated first, as the chordal median of the per-frame ``R_CR^T R_CO``, and scale and
translation afterwards from the centres with that rotation fixed. A closed-form similarity of
the centres alone (Umeyama) is not used: over a few seconds the centres lie nearly on a line,
which leaves the rotation about that line open, while every frame states the rotation directly,
with or without camera travel. Both steps minimise a sum of distances, not of squares, so single
wrong poses of either solve do not move the fit.

What it cannot see, and says so instead of guessing:

- A camera that only turns about its own centre cannot show that an object did not shift: its
  centres are one point in both frames and any scale fits. A window of such frames is
  ``unresolved`` on its own. Two things resolve it: a static interval next to it, whose
  similarity (scale included) the camera's travel has already fixed and against which these
  frames are then measured like any others; or the object solve's metric scale, with which the
  object's pose in the reference frame is computed frame by frame and its spread decides. The
  second rests on the depth sensor's scale.
- An object that shifts along with the camera, at a constant share of its speed, changes the
  fitted scale and not the residual. The scale of each static interval is reported next to the
  depth sensor's for that reason.
- A slow drift passes every window on its own (see ``RelateConfig`` for the measured rates). The
  windows then do not join, and the drift shows as a new placement with every window.
- A motion seen in one common frame only, or shorter than ``min_run_s``, cannot be told from
  wrong poses; its frames are listed as outliers of their interval, not as a motion.
- Nothing here checks the reference itself: a board that was moved, or a background solve that
  is wrong, shows as an object that moved.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from . import attitude as A, scale as S, sfm as F
from .errors import NotReconstructable
from .reference import ReferenceTrack
from .scene import camera_motion

BACKGROUND = 0


# --------------------------------------------------------------------------- the background as a reference

@dataclass(frozen=True)
class RoomConfig:
    frames: int = 100                   # views of the sparse solve, evenly spaced in time
    # Features detected per image, of which the mask keeps the background's share. The object's solve asks for
    # 8192 and keeps about 335 on an object that fills 6 % of the image (measured, real duck); the background
    # fills most of the image and needs no such surplus. Half is a choice, not the result of a comparison. On
    # the bedsheet capture it did not limit the solve: unmasked views of that recording hold about 700
    # detections in all at a budget of 8192 (counted on 36 frames), far below either budget.
    max_features: int = 4096
    # run_sfm itself refuses a solve below 30 % of its frames. A reference must also span the recording: one
    # that leaves out more than half of a hundred frames spread over a minute poses a part of it only, and its
    # gyro check and scale then speak for that part. A choice; no recording has set it.
    min_registered: float = 0.5
    # The gyro limits of a scene solve (pipeline.ReconConfig, measured there on two stationary recordings). The
    # step is taken between consecutive registered frames, which lie further apart here, and it grows with that
    # distance: on the stationary recording "cap8" the same sound background solve shows a median 0.30 deg at
    # 0.23 s between frames, 0.49 at 0.50 s, 0.77 at 0.73 s and 1.76 at 1.47 s (the phone turned 3, 6, 9 and 20
    # deg between those frames; the fixed rotation between camera and motion sensor, 2.2 deg there, and the
    # drift in heading both enter in proportion). So the 1 deg limit holds for a hundred frames over up to about
    # 70 s; over a longer recording it refuses a sound solve, which is the safe side, and never passes a wrong
    # one more easily. The record carries the spacing.
    gyro_max_step_deg: float = 1.0
    gyro_max_tilt_deg: float = 8.0
    gyro_min_coverage: float = 0.8
    min_travel_ratio: float = 0.2       # camera travel / distance of the tracked points, as scene.SceneConfig


def spread_in_time(frame_ids, times: dict, count: int) -> list[int]:
    """At most ``count`` of the frames, evenly spaced in time: for each of ``count`` instants spread
    evenly between the first frame and the last, the frame nearest to it. Recordings are not sampled
    evenly (frames are dropped, the working frames are thinned by other rules), so every n-th frame
    is not every n-th second. Without a time for every frame the frames are spread by position."""
    ids = list(frame_ids)
    if len(ids) <= count:
        return ids
    stamps = [times.get(i) for i in ids]
    if any(t is None for t in stamps):
        pick = np.unique(np.linspace(0, len(ids) - 1, count).round().astype(int))
        return [ids[k] for k in pick]
    stamps = np.asarray(stamps, float)
    order = np.argsort(stamps, kind="stable")
    wanted = np.linspace(stamps[order[0]], stamps[order[-1]], count)
    pick = np.unique(np.abs(stamps[order][None, :] - wanted[:, None]).argmin(axis=1))
    return [ids[order[k]] for k in pick]


def view_quality(solved: F.SfmResult) -> dict[int, dict]:
    """Per posed frame: how many sparse points it sees and how well they reproject."""
    quality = {}
    for fid, T in solved.poses.items():
        xy, index = solved.observations[fid]
        cam = solved.points[index] @ T[:3, :3].T + T[:3, 3]
        uv = cam @ solved.K.T
        error = np.linalg.norm(uv[:, :2] / uv[:, 2:] - xy, axis=1)
        quality[fid] = {"points": int(len(index)),
                        "rms_px": float(np.sqrt(np.mean(error ** 2))) if len(index) else None}
    return quality


def background_track(obs, frame_ids, rotations: dict, work, config: RoomConfig | None = None, *, cancel=None,
                     progress=None, reuse: bool = True):
    """(the background as a metric reference track | None, record).

    ``frame_ids`` are the frames that may be used (the object solve's own frames, and any others
    whose pose is wanted: only frames of this solve get a reference pose); ``rotations`` the
    phone's attitude (``attitude.camera_rotations``). The solve is kept in ``work``.

    None, with the reason in ``record["rejected"]``, when the background gives no solve, poses too
    few of the chosen frames, disagrees with the gyro (the same witness as for a scene solve in
    ``stationary.scene_poses``: valid because the background is claimed to stand still), was seen
    from too little camera travel to be placed, or has no depth to give it a unit."""
    config = config or RoomConfig()
    frames = getattr(obs, "by_id", {})
    times = {i: getattr(frames.get(i), "t", None) for i in frame_ids}
    subset = spread_in_time(frame_ids, times, config.frames)
    record = {"frames": {"offered": len(times), "chosen": len(subset)}}
    try:
        solved = F.run_sfm(obs, BACKGROUND, work, config=F.SfmConfig(max_features=config.max_features),
                           frame_ids=subset, cancel=cancel, progress=progress, reuse=reuse)
    except NotReconstructable as exc:
        record["rejected"] = f"the background could not be solved ({exc})"
        return None, record
    posed = sorted(solved.poses, key=lambda i: (times.get(i) is None, times.get(i), i))
    stamps = [times[i] for i in posed if times.get(i) is not None]
    gyro, motion = A.agreement(solved.poses, rotations), camera_motion(solved)
    record["frames"].update(registered=len(posed),
                            spacing_s=float(np.median(np.diff(stamps))) if len(stamps) > 1 else None)
    record.update(registration={k: v for k, v in solved.stats.items() if k != "config"}, gyro=gyro, motion=motion)
    if len(posed) < config.min_registered * len(subset):
        record["rejected"] = (f"the background's solve poses only {len(posed)} of its {len(subset)} frames, too few "
                              "to stand for the recording")
    elif gyro is None:
        record["rejected"] = "too few registered frames carry a phone attitude to check the background's poses"
    elif gyro["coverage"] < config.gyro_min_coverage:
        record["rejected"] = (f"only {gyro['frames']} of the background's {gyro['poses']} poses carry a phone "
                              "attitude, too few to check the solve against the gyro")
    elif gyro["step_deg"]["median"] > config.gyro_max_step_deg or gyro["tilt_deg"]["median"] > config.gyro_max_tilt_deg:
        record["rejected"] = (f"the background's poses disagree with the phone's gyro (median "
                              f"{gyro['step_deg']['median']:.2f} deg between consecutive frames, "
                              f"{gyro['tilt_deg']['median']:.1f} deg in tilt over the recording)")
    elif motion["baseline_ratio"] < config.min_travel_ratio:
        record["rejected"] = (f"the camera travelled only {motion['baseline_ratio']:.0%} of its distance to the "
                              f"background it saw (at least {config.min_travel_ratio:.0%} is needed to place it)")
    else:
        try:
            metric = S.metric_scale(obs, solved)
        except NotReconstructable as exc:
            record["rejected"] = f"the background's solve has no unit ({exc})"
        else:
            unit = metric["metres_per_unit"]
            record["scale"] = {k: v for k, v in metric.items() if k != "per_frame"}
            record["motion"] = {**motion, "travel_m": motion["travel"] * unit,
                                "scene_distance_m": motion["scene_distance"] * unit}
            return ReferenceTrack("background", dict(S.apply_scale(solved, unit).poses), True, view_quality(solved),
                                  {**record, "config": asdict(config)}), record
    return None, record


# --------------------------------------------------------------------------- object solve against a reference

@dataclass(frozen=True)
class RelateConfig:
    # Windows are seconds, not frames: recordings differ in how densely they are sampled. Three seconds as in
    # attitude.motion_windows; a phone that walks round an object at the measured 22 deg/s covers a fifth of a
    # turn in that time.
    window_s: float = 3.0
    # One frame of a window may be wrong, and three more must still fix scale and translation (four unknowns
    # from nine equations) and leave a median to judge them by.
    min_frames: int = 4
    # Static means: the median frame of a window lies within these of one similarity. Both are three times the
    # pose noise the tests assume (0.3 deg; 1 mm at 0.3 m, a third of a per cent of the distance); with that
    # noise the windows of a resting object show 0.36 deg and 0.41 % in the median and at most 0.52 deg and
    # 0.60 % (200 analytic windows). One real measurement of that noise: the toy of the in-hand capture while it
    # lay on a bedsheet, against a pose solve of the sheet, shows 0.22 deg and 0.34 % (0.74 mm at 0.2 m) in the
    # 3 s in which the sheet's solve holds 250-650 points per frame. Where it holds 40-150 the sheet's poses
    # scatter by 0.8 deg against the gyro (the toy's by 0.1) and the limits are reached by the reference's own
    # noise. In the hand the toy turns by 17-48 deg/s.
    # What the limits let through, measured on analytic recordings with that noise at 0.3 m: an object that
    # shifts steadily is called moving from about 4 mm/s (12 mm within a window; 2 mm/s: no window, 3: one in
    # ten, 4: four in five, 5: nearly all). Slower, each window passes on its own, the windows do not join, and
    # the drift shows as a new placement with every window.
    max_rotation_deg: float = 1.0
    max_centre_fraction: float = 0.01   # of the camera's mean distance to the object
    # Camera travel within a window, as a share of its distance to the object, from which the position test
    # means something. A tenth: with the noise above the window's scale is then fixed to a few per cent, and an
    # object shift of a hundredth of the distance stands clear of it. A choice from that arithmetic.
    min_baseline: float = 0.1
    # Frames further apart than this are not taken to belong to one interval: nothing was seen in between.
    max_gap_s: float = 3.0
    # A single frame scatters more than a window's median. A frame further than this multiple of the limits
    # from its interval's similarity does not fit it (about seven times the assumed noise) ...
    frame_factor: float = 3.0
    # ... and such frames in a row are a motion when they are at least two and span this time, else wrong poses
    # (see the module's limits). Seconds, like the windows: at the working frames' 0.2 s it is two frames in a
    # row, and a recording sampled more densely, whose wrong poses come in short bursts, needs as many as fill
    # the same time. A choice.
    min_run_s: float = 0.15
    # Seconds of a static interval given up next to a motion: an object is touched before it visibly moves.
    # A choice; no recording has measured the lead of a hand over the first visible motion.
    buffer_s: float = 0.5
    # A frame of a moving interval is an outlier when no smooth continuation of its neighbours' motion comes
    # within this multiple of the interval's median such residual, and never within the floors. The floors keep
    # a quiet interval, whose median is pose noise alone, from flagging what a hand can do between two frames.
    # Rotation, measured on the real in-hand capture (a toy turned at a median 30 deg/s, 0.2 s between frames,
    # the gyro as the rotation reference, 253 frames judged): the residual is 1.0 deg in the median, 3.4 at the
    # 90th, 4.2 at the 95th and 8.7 at the 99th percentile; 5 deg flags 9 frames, among them two of the five
    # judged views that the outline consensus had rejected (8.5 and 6.3 deg; a third at 4.99, two at 0.4). No
    # ground truth says how many of the nine are wrong poses. Position: 3 % of the camera's distance (9 mm at
    # 0.3 m) is three times the static limit and about three times the noise of an object centre that sits the
    # whole distance from the camera (0.3 deg there is 1.6 mm per pose); not measured on a recording.
    outlier_factor: float = 5.0
    outlier_floor_deg: float = 5.0
    outlier_floor_fraction: float = 0.03


@dataclass
class _Common:
    """The frames both solves posed, in order of time."""
    ids: np.ndarray
    t: np.ndarray
    centre_o: np.ndarray                # camera centres in the object frame, units of the object solve
    centre_r: np.ndarray                # the same cameras in the reference frame, units of the reference
    R_ro: np.ndarray                    # per frame R_CR^T R_CO: object -> reference where both poses are right
    window: np.ndarray                  # number of the time window of each frame
    distance: float                     # mean distance of these cameras to the object, units of the object solve


@dataclass
class _Fit:
    R: np.ndarray
    scale: float                        # reference units per unit of the object solve
    t: np.ndarray
    free: bool                          # the scale was fitted to the camera centres (else: the depth sensor's)


def view_centre(poses: dict) -> np.ndarray | None:
    """The point the views look at, in the frame of the poses: the one nearest to all optical axes.
    None when the axes do not single out a point in front of the cameras: they are parallel to
    within about 8 deg, or they all pass through the camera itself (a camera that only turns)."""
    T = np.stack([np.asarray(p, float) for p in poses.values()])
    R = T[:, :3, :3]
    centres = -np.einsum("nji,nj->ni", R, T[:, :3, 3])
    axis = R[:, 2, :]
    across = np.eye(3) - axis[:, :, None] * axis[:, None, :]
    total = across.sum(axis=0)
    if np.linalg.eigvalsh(total)[0] < 0.02 * len(axis):
        return None
    point = np.linalg.solve(total, np.einsum("nij,nj->i", across, centres))
    depth = ((point - centres) * axis).sum(axis=1)
    miss = np.linalg.norm(point - centres - depth[:, None] * axis, axis=1)
    if (depth > 0).mean() < 0.9 or np.median(miss) > 0.25 * np.median(depth):
        return None
    return point


def chordal_median(rotations: np.ndarray, *, rounds: int = 20) -> np.ndarray:
    """The rotation with the smallest sum of chordal distances to a stack of rotations (Weiszfeld
    steps from the chordal mean). Unlike the mean it stays with the majority when some are wrong."""
    R = A.mean_rotation(rotations)
    for _ in range(rounds):
        weight = 1.0 / np.maximum(np.linalg.norm(rotations - R, axis=(1, 2)), 1e-6)
        R = A.mean_rotation(rotations * weight[:, None, None])
    return R


def fit_centres(a: np.ndarray, b: np.ndarray, *, scale: float | None = None, rounds: int = 20):
    """(s, t) of ``b = s a + t`` with the smallest sum of distances; ``s`` is kept when given."""
    weight = np.ones(len(a))
    for _ in range(rounds):
        mean_a, mean_b = weight @ a / weight.sum(), weight @ b / weight.sum()
        s = scale
        if s is None:
            da, db = a - mean_a, b - mean_b
            spread = float(weight @ (da * da).sum(axis=1))
            s = float(weight @ (da * db).sum(axis=1)) / spread if spread > 0 else 0.0
        t = mean_b - s * mean_a
        distance = np.linalg.norm(b - s * a - t, axis=1)
        weight = 1.0 / np.maximum(distance, 1e-12 + 0.01 * np.median(distance))
    return s, t


def _travel(centres: np.ndarray) -> float:
    """How far the camera went: four times the median distance from the middle along its main
    direction of motion, which is the length of a path walked evenly and ignores stray poses."""
    centred = centres - np.median(centres, axis=0)
    along = centred @ np.linalg.svd(centred, full_matrices=False)[2][0]
    return float(4 * np.median(np.abs(along - np.median(along))))


def _baseline(c: _Common, k: np.ndarray, config: RelateConfig) -> float:
    """Camera travel over distance to the object: the largest within one time window, so a stretch
    in which the camera stood does not hide the walk before it."""
    best = 0.0
    for number in np.unique(c.window[k]):
        inside = k[c.window[k] == number]
        if len(inside) >= config.min_frames:
            best = max(best, _travel(c.centre_o[inside]) / c.distance)
    return best


def _fit(c: _Common, k: np.ndarray, config: RelateConfig, sensor_scale: float | None) -> _Fit | None:
    """One similarity for the frames ``k``. Its scale comes from the camera centres when the
    camera travelled enough to fix it, else from the depth sensor; None without either."""
    free = _baseline(c, k, config) >= config.min_baseline
    if not free and sensor_scale is None:
        return None
    R = chordal_median(c.R_ro[k])
    s, t = fit_centres(c.centre_o[k] @ R.T, c.centre_r[k], scale=None if free else sensor_scale)
    return _Fit(R, s, t, free)


def _residuals(c: _Common, k: np.ndarray, fit: _Fit):
    """Per frame: rotation against the fit (deg), and the distance of the camera centre from where
    the fit puts it, in reference units and as a share of the camera's distance to the object. A fit
    whose scale collapsed explains nothing: its share is infinite."""
    rotation = A.angle_deg(fit.R.T @ c.R_ro[k])
    centre = np.linalg.norm(c.centre_r[k] - fit.scale * c.centre_o[k] @ fit.R.T - fit.t, axis=1)
    reach = fit.scale * c.distance
    return rotation, centre, centre / reach if reach > 0 else np.full(len(k), np.inf)


def _within(rotation, share, config: RelateConfig) -> bool:
    return bool(np.median(rotation) <= config.max_rotation_deg and np.median(share) <= config.max_centre_fraction)


def _off(rotation, share, config: RelateConfig) -> np.ndarray:
    """Frames that do not fit the similarity they were measured against."""
    return ((rotation > config.frame_factor * config.max_rotation_deg)
            | (share > config.frame_factor * config.max_centre_fraction))


def _one_body(c: _Common, parts: list, config: RelateConfig, sensor_scale) -> bool:
    """Do the frame sets fit one similarity, each of them within the limits?"""
    k = np.concatenate(parts)
    fit = _fit(c, k, config, sensor_scale)
    if fit is None:
        return False
    rotation, _, share = _residuals(c, k, fit)
    edges = np.cumsum([0] + [len(p) for p in parts])
    return all(_within(rotation[a:b], share[a:b], config) for a, b in zip(edges[:-1], edges[1:]))


def _stat(values, digits: int = 4) -> dict:
    return {"median": round(float(np.median(values)), digits), "p90": round(float(np.percentile(values, 90)), digits)}


def _object_in_reference(c: _Common, k: np.ndarray, point: np.ndarray, scale: float) -> np.ndarray:
    """Where a point fixed to the object lies in the reference frame according to each frame's own
    pair of poses: the translation of ``inv(T_CR) @ T_CO``, taken at ``point`` instead of at the
    object solve's origin (which is wherever the solver put it)."""
    return c.centre_r[k] + scale * np.einsum("nij,nj->ni", c.R_ro[k], point - c.centre_o[k])


def _window(c: _Common, k: np.ndarray, config: RelateConfig, sensor_scale, metric: bool):
    """(state, row for the summary) of one time window."""
    row = {"frames": int(len(k))}
    if len(k) < config.min_frames:
        return "unresolved", {**row, "why": "too few common frames"}
    R = chordal_median(c.R_ro[k])
    s, t = fit_centres(c.centre_o[k] @ R.T, c.centre_r[k])
    rotation, centre, share = _residuals(c, k, _Fit(R, s, t, True))
    baseline = _baseline(c, k, config)
    row.update(rotation_deg=_stat(rotation), baseline_ratio=round(baseline, 4))
    if np.median(rotation) > config.max_rotation_deg:
        return "moving", {**row, "why": "the object turned against the reference"}
    if baseline >= config.min_baseline:
        if s <= 0:
            return "moving", {**row, "why": "the camera moved against the object and not against the reference, "
                                            "which no similarity explains: the object shifted"}
        row.update(basis="similarity", scale=s, centre_fraction=_stat(share, 5))
        if metric:
            row["centre_mm"] = _stat(1000 * centre, 2)
        if np.median(share) > config.max_centre_fraction:
            return "moving", {**row, "why": "the object shifted against the reference"}
        return "static", row
    if sensor_scale is None:
        return "unresolved", {**row, "why": "too little camera travel to see a shift of the object"}
    # The camera hardly moved against the object. With the depth sensor's scale the object's pose in the
    # reference frame follows from each frame alone; taken at the point where the camera stood (fixed to the
    # object), the rotation noise has no lever and what remains is the object's shift.
    where = _object_in_reference(c, k, c.centre_o[k].mean(axis=0), sensor_scale)
    spread = np.linalg.norm(where - np.median(where, axis=0), axis=1)
    share = spread / (sensor_scale * c.distance)
    row.update(basis="depth sensor scale",
               direct={"rotation_spread_deg": _stat(rotation), "translation_spread_mm": _stat(1000 * spread, 2),
                       "translation_spread_fraction": _stat(share, 5)})
    if np.median(share) > config.max_centre_fraction:
        return "moving", {**row, "why": "the object shifted against the reference (by the depth sensor's scale)"}
    return "static", row


def _pieces(k: np.ndarray, t: np.ndarray, max_gap_s: float) -> list[np.ndarray]:
    """Runs of ``k`` (positions in time order) without a missing position or a gap in time."""
    if not len(k):
        return []
    cut = np.flatnonzero((np.diff(k) > 1) | (np.diff(t[k]) > max_gap_s)) + 1
    return np.split(k, cut)


def _lasts(t: np.ndarray, run, config: RelateConfig) -> bool:
    """Is a run of frames that do not fit long enough to be a motion?"""
    return len(run) >= 2 and abs(t[run[-1]] - t[run[0]]) >= config.min_run_s


def _runs(flags: np.ndarray, t: np.ndarray, config: RelateConfig) -> np.ndarray:
    """``flags`` (of frames in a row, with their times) reduced to the runs that last."""
    out = np.zeros(len(flags), bool)
    start = None
    for i, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            out[start:i] = _lasts(t, np.arange(start, i), config)
            start = None
    return out


def _grow(c: _Common, k: np.ndarray, fit: _Fit, step: int, owner: np.ndarray, config: RelateConfig):
    """(frames taken, frames that stopped it): an interval grown forwards (``step`` 1) or backwards
    over frames that no interval owns, as far as they fit its similarity.

    Frame by frame until a run that lasts (``min_run_s``) does not fit. What was passed is then taken window
    by window, outwards, while the median frame of each window's share lies within the limits of a
    static window: frames that each stay inside the wider single-frame limit and are together off
    by more than a window may be are not this interval. The similarity is already fixed, scale
    included, so this also judges frames of a window that had too little camera travel of its own."""
    passed, waiting, stopped = [], [], []
    j = (k[-1] if step > 0 else k[0]) + step
    while 0 <= j < len(owner) and owner[j] < 0 and abs(c.t[j] - c.t[j - step]) <= config.max_gap_s:
        rotation, _, share = _residuals(c, np.array([j]), fit)
        if _off(rotation, share, config)[0]:
            waiting.append(j)
            if _lasts(c.t, waiting, config):
                stopped = waiting
                break
        else:
            passed += waiting + [j]
            waiting = []
        j += step
    taken = []
    for number in dict.fromkeys(c.window[passed].tolist()):
        group = np.array([j for j in passed if c.window[j] == number])
        rotation, _, share = _residuals(c, group, fit)
        if not _within(rotation, share, config):
            return taken, []
        taken += group.tolist()
    return taken, stopped


def _scale_spread(c: _Common, k: np.ndarray, fit: _Fit) -> float:
    """Relative standard error of an interval's scale by resampling blocks of consecutive frames
    (neighbouring frames share pose errors, as in ``scale.metric_scale``)."""
    a, b = c.centre_o[k] @ fit.R.T, c.centre_r[k]
    block = max(1, min(len(k) // 5, 15))
    blocks = [np.arange(i, min(i + block, len(k))) for i in range(0, len(k), block)]
    rng = np.random.default_rng(0)
    scales = []
    for _ in range(200):
        pick = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        da, db = a[pick] - a[pick].mean(axis=0), b[pick] - b[pick].mean(axis=0)
        if (da * da).sum() > 0:
            scales.append((da * db).sum() / (da * da).sum())
    return float(np.std(scales) / fit.scale) if scales else float("nan")


def _smoothness(t: np.ndarray, R: np.ndarray, x: np.ndarray | None):
    """Per frame of a moving interval: how far its pose is from the nearest smooth continuation of
    its neighbours' motion (rotation in deg, position in the units of ``x``; NaN where not judged).

    Three continuations are tried and the best one counts: between the frame before and the frame
    after (interpolated by time, on the rotation group), onward from the two frames before, and
    back from the two frames after. A hand that changes its turn between two frames (a regrip)
    breaks the first and one of the others, never all three; a single wrong pose breaks all three,
    and its good neighbours keep the one that does not pass through it. Frames at the ends, and
    frames whose neighbours are more than three times the usual spacing apart, are not judged."""
    n = len(t)
    turn, shift = np.full((3, n), np.inf), np.full((3, n), np.inf)
    rotations = Rotation.from_matrix(R)
    middle = np.arange(1, n - 1)
    for row, (at, a, b) in enumerate(((middle, middle - 1, middle + 1), (middle[1:], middle[1:] - 2, middle[1:] - 1),
                                      (middle[:-1], middle[:-1] + 2, middle[:-1] + 1))):
        span = t[b] - t[a]
        ok = span != 0
        at, a, b = at[ok], a[ok], b[ok]
        if not len(at):
            continue
        share = ((t[at] - t[a]) / span[ok])[:, None]
        predicted = rotations[a] * Rotation.from_rotvec(share * (rotations[a].inv() * rotations[b]).as_rotvec())
        turn[row, at] = np.degrees((predicted.inv() * rotations[at]).magnitude())
        if x is not None:
            shift[row, at] = np.linalg.norm(x[at] - x[a] - share * (x[b] - x[a]), axis=1)
    judged = np.zeros(n, bool)
    if n >= 3:
        usual = float(np.median(np.diff(t)))
        judged[middle] = np.isfinite(turn[0, middle]) & (t[middle + 1] - t[middle - 1] <= 3 * usual)
    rotation = np.where(judged, turn.min(axis=0), np.nan)
    position = np.where(judged, shift.min(axis=0), np.nan) if x is not None else np.full(n, np.nan)
    return rotation, position


def relate(object_poses: dict, reference: ReferenceTrack, times: dict, *, object_metres_per_unit: float | None = None,
           object_centre=None, config: RelateConfig | None = None) -> dict:
    """What an object solve and a reference track say together (see the module text for the method
    and for what it cannot see).

    ``object_poses``: frame id -> T_CO in the object solve's units; ``reference.poses``: frame id ->
    T_CR; ``times``: frame id -> seconds, for every frame that may later be filled. Frames that both
    pose and that have a time are compared. ``object_metres_per_unit`` is the object solve's scale
    from the depth sensor; it is only used with a metric reference, to resolve stretches without
    camera travel and to compare scales. ``object_centre`` is a point of the object in the object
    solve's frame (the median of its sparse points); without it the point the views look at is
    taken (``view_centre``). It gives the camera's distance to the object, the yardstick of every
    position figure, and is where a moving object's position is taken.

    The result has four parts:

    ``summary``  JSON only, for the report: ``windows`` (by time, each ``static``, ``moving`` or
                 ``unresolved`` with its residuals: a first look, each window on its own; the
                 intervals are the result and may reach into windows that could not be judged on
                 their own), ``intervals`` (static and moving stretches in
                 order of time; a static one carries its ``placement`` number, ``scale`` in
                 reference units per object unit with ``scale_relative_se``, its frame ids, and the
                 single frames that do not fit it as ``outliers``), ``seconds`` per state,
                 ``placements``, ``scale`` (all static intervals, weighted by camera travel, against
                 the depth sensor's) and ``outliers`` (frames of moving intervals that no smooth
                 motion explains; nothing is dropped here).
    ``arrays``   numpy: ``T_RO`` {interval index: 4x4} for static intervals, object -> reference
                 with the object's coordinates already multiplied by the interval's scale;
                 ``T_RO_frames`` {frame id: 4x4}, the same from each frame's own two poses
                 (present when a scale is known); ``object_centre``.
    ``frames``   frame id -> {"t", "state", "interval"} for the compared frames.
    ``times``    the times given, for ``fill``.

    Times in the summary count from the first compared frame."""
    config = config or RelateConfig()
    both = [i for i in object_poses if i in reference.poses]
    stamps = {int(i): float(t) for i, t in times.items() if t is not None and np.isfinite(t)}
    ids = sorted((int(i) for i in both if i in stamps), key=lambda i: (stamps[i], i))
    sensor_scale = float(object_metres_per_unit) if object_metres_per_unit is not None and reference.metric else None
    centre, centre_from = (np.asarray(object_centre, float), "given") if object_centre is not None else (None, None)
    if centre is None and len(object_poses) >= config.min_frames:
        centre, centre_from = view_centre(object_poses), "the point the views look at"
    summary = {
        "reference": {"source": reference.source, "metric": bool(reference.metric), "frames": len(reference.poses)},
        "frames": {"object": len(object_poses), "common": len(ids), "without_time": len(both) - len(ids)},
        "units": "m" if reference.metric else "units of the reference solve",
        "object_centre": None if centre is None else centre_from,
        "depth_sensor_scale": "used" if sensor_scale is not None else
                              "not given" if object_metres_per_unit is None else
                              "not used: the reference is not metric, so the two cannot be compared",
        "windows": [], "intervals": [], "seconds": {"static": 0.0, "moving": 0.0, "unresolved": 0.0},
        "placements": 0, "scale": None, "outliers": {"judged": 0, "count": 0, "frames": []},
        "config": asdict(config),
        "note": "static: the object kept one rigid relation to the reference; rotation and camera position are both "
                "checked, the position only where the camera travelled or the depth sensor's scale stands in",
    }
    relation = {"summary": summary, "arrays": {"T_RO": {}, "T_RO_frames": {}, "object_centre": centre},
                "frames": {i: {"t": stamps[i], "state": "unresolved", "interval": None} for i in ids}, "times": stamps}
    if len(ids) < config.min_frames:
        summary["unresolved"] = "too few frames are posed by both the object solve and the reference"
        return relation
    if centre is None:
        summary["unresolved"] = ("the object's views do not converge on a point, so the camera's distance to the "
                                 "object is not known; give object_centre")
        return relation

    T_CO = np.stack([np.asarray(object_poses[i], float) for i in ids])
    T_CR = np.stack([np.asarray(reference.poses[i], float) for i in ids])
    t = np.array([stamps[i] for i in ids])
    centre_o = -np.einsum("nji,nj->ni", T_CO[:, :3, :3], T_CO[:, :3, 3])
    c = _Common(np.array(ids), t, centre_o, -np.einsum("nji,nj->ni", T_CR[:, :3, :3], T_CR[:, :3, 3]),
                np.einsum("nji,njk->nik", T_CR[:, :3, :3], T_CO[:, :3, :3]),
                np.floor((t - t[0]) / config.window_s).astype(int),
                float(np.linalg.norm(centre_o - centre, axis=1).mean()))
    n = len(ids)
    summary["camera_distance"] = {"object_units": c.distance}

    # 1. windows by time --------------------------------------------------------------------
    state = np.full(n, "unresolved", dtype=object)
    seeds, run = [], None
    for number in np.unique(c.window):
        k = np.flatnonzero(c.window == number)
        verdict, row = _window(c, k, config, sensor_scale, reference.metric)
        summary["windows"].append({"t0": round(float(number) * config.window_s, 2),
                                   "t1": round(float(number + 1) * config.window_s, 2), "state": verdict, **row})
        state[k] = verdict
        # Static windows that follow each other grow into one interval as long as one similarity fits them all.
        if verdict == "static" and run is not None and t[k[0]] - t[run[-1]] <= config.max_gap_s \
                and _one_body(c, [run, k], config, sensor_scale):
            run = np.concatenate([run, k])
            continue
        if run is not None:
            seeds.append(run)
        run = k if verdict == "static" else None
    if run is not None:
        seeds.append(run)

    # 2. intervals, frame by frame ----------------------------------------------------------
    # A window is judged by its median, so less than half a window of motion passes. Within each interval the
    # frames are therefore measured against its similarity one by one: runs that do not fit are cut out as
    # motion, and the interval grows over neighbouring frames that do fit (the still part of a window in which
    # the motion began, and windows that could not be judged on their own).
    owner = np.full(n, -1)
    intervals = []
    for seed in seeds:
        fit = _fit(c, seed, config, sensor_scale)
        if fit is None:
            state[seed] = "unresolved"
            continue
        rotation, _, share = _residuals(c, seed, fit)
        moved = _runs(_off(rotation, share, config), t[seed], config)
        state[seed[moved]] = "moving"
        for piece in _pieces(seed[~moved], t, config.max_gap_s):
            if len(piece) >= config.min_frames:
                owner[piece] = len(intervals)
                intervals.append(piece)
            else:
                state[piece] = "unresolved"
    for number, k in enumerate(intervals):
        fit = _fit(c, k, config, sensor_scale)
        if fit is None:
            continue
        for step in (1, -1):
            taken, stopped = _grow(c, k, fit, step, owner, config)
            state[stopped] = "moving"                         # what stopped the interval contradicts it
            owner[taken] = number
            state[taken] = "static"
            k = np.sort(np.concatenate([k, np.array(taken, int)]))
        intervals[number] = k

    # Intervals that now touch are one if one similarity fits both; else the object jumped between them.
    merged = []
    for k in intervals:
        if merged and k[0] == merged[-1][-1] + 1 and t[k[0]] - t[k[0] - 1] <= config.max_gap_s \
                and _one_body(c, [merged[-1], k], config, sensor_scale):
            merged[-1] = np.concatenate([merged[-1], k])
        else:
            merged.append(k)

    # A buffer next to every transition. An interval has grown until the frames stopped fitting it or another
    # interval began, so a frame that follows it without a gap in time is the first sign of a change.
    static = []
    for k in merged:
        keep = np.ones(len(k), bool)
        for end, step in ((k[0], -1), (k[-1], 1)):
            j = end + step
            if 0 <= j < n and abs(t[j] - t[end]) <= config.max_gap_s:
                keep &= np.abs(t[k] - t[j]) >= config.buffer_s
        state[k[~keep]] = "unresolved"
        k = k[keep]
        if len(k) >= config.min_frames and _fit(c, k, config, sensor_scale) is not None:
            static.append(k)
        else:
            state[k] = "unresolved"

    # 3. static intervals: similarity, scale, placement -------------------------------------
    rows, placements, weights = [], [], []
    for k in static:
        fit = _fit(c, k, config, sensor_scale)
        rotation, miss, share = _residuals(c, k, fit)
        fits = ~_off(rotation, share, config)
        place = next((p for p, pool in enumerate(placements) if _one_body(c, [pool, k], config, sensor_scale)), None)
        if place is None:
            place = len(placements)
            placements.append(k)
        else:
            placements[place] = np.concatenate([placements[place], k])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = fit.R, fit.t
        row = {"state": "static", "placement": place + 1, "frames": int(len(k)), "frame_ids": c.ids[k].tolist(),
               "scale": fit.scale, "scale_from": "camera centres" if fit.free else "depth sensor",
               "scale_relative_se": _scale_spread(c, k[fits], fit) if fit.free and fits.sum() >= config.min_frames else None,
               "baseline_ratio": round(_baseline(c, k, config), 4),
               "rotation_deg": _stat(rotation), "centre_fraction": _stat(share, 5),
               "outliers": c.ids[k[~fits]].tolist()}
        if reference.metric:
            row["centre_mm"] = _stat(1000 * miss, 2)
        if fit.free:
            a = c.centre_o[k[fits]] @ fit.R.T
            weights.append((float(((a - a.mean(axis=0)) ** 2).sum()) * fit.scale ** 2, fit.scale))
        rows.append((k, row, T))
    summary["placements"] = len(placements)
    if weights:
        weight, scales = np.array(weights).T
        scale = float(weight @ scales / weight.sum())
        summary["scale"] = {
            "reference_units_per_unit": scale, "metres_per_unit": scale if reference.metric else None,
            "intervals": len(scales), "weights": "squared camera travel of each interval",
            "relative_spread": float(np.sqrt(weight @ (scales - scale) ** 2 / weight.sum()) / scale) if len(scales) > 1 else None,
            "depth_sensor_metres_per_unit": sensor_scale,
            "ratio_to_depth_sensor": scale / sensor_scale if sensor_scale is not None else None}

    # 4. moving intervals: each frame's own pose in the reference frame, and what does not fit a motion --
    own_scale = sensor_scale if sensor_scale is not None else (summary["scale"] or {}).get("reference_units_per_unit")
    everything = np.arange(n)
    where = None
    if own_scale is not None:
        where = _object_in_reference(c, everything, centre, own_scale)
        origin = _object_in_reference(c, everything, np.zeros(3), own_scale)
        for i, fid in enumerate(ids):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = c.R_ro[i], origin[i]
            relation["arrays"]["T_RO_frames"][fid] = T
        summary["frame_poses"] = ("each frame's inv(T_CR) @ T_CO with the object's coordinates scaled by "
                                  + ("the depth sensor's scale" if sensor_scale is not None else
                                     "the scale of the static intervals"))
    reach = None if own_scale is None else own_scale * c.distance
    for k in _pieces(np.flatnonzero(state == "moving"), t, config.max_gap_s):
        row = {"state": "moving", "frames": int(len(k)), "frame_ids": c.ids[k].tolist()}
        rotation, position = _smoothness(t[k], c.R_ro[k], None if where is None else where[k])
        judged = np.isfinite(rotation)
        if judged.any():
            limit = max(config.outlier_factor * float(np.median(rotation[judged])), config.outlier_floor_deg)
            flagged = judged & (rotation > limit)
            row["smoothness"] = {"judged": int(judged.sum()), "rotation_deg": _stat(rotation[judged]),
                                 "rotation_limit_deg": round(limit, 3)}
            if where is not None:
                limit = max(config.outlier_factor * float(np.median(position[judged])),
                            config.outlier_floor_fraction * reach)
                flagged |= judged & (position > limit)
                row["smoothness"].update(position=_stat(position[judged], 6), position_limit=limit,
                                         position_units=summary["units"])
            for i in np.flatnonzero(flagged):
                found = {"id": int(c.ids[k[i]]), "t": round(float(t[k[i]] - t[0]), 3),
                         "rotation_deg": round(float(rotation[i]), 3)}
                if where is not None:
                    found["position"] = float(position[i])
                    if reference.metric:
                        found["position_mm"] = round(1000 * float(position[i]), 2)
                summary["outliers"]["frames"].append(found)
            summary["outliers"]["judged"] += int(judged.sum())
            row["outliers"] = c.ids[k[flagged]].tolist()
        rows.append((k, row, None))
    summary["outliers"]["count"] = len(summary["outliers"]["frames"])
    summary["outliers"]["frames"].sort(key=lambda found: found["t"])

    # 5. the record --------------------------------------------------------------------------
    for index, (k, row, T) in enumerate(sorted(rows, key=lambda item: item[0][0])):
        row = {"index": index, "t0": round(float(t[k[0]] - t[0]), 3), "t1": round(float(t[k[-1]] - t[0]), 3), **row}
        summary["intervals"].append(row)
        if T is not None:
            relation["arrays"]["T_RO"][index] = T
        for i in k:
            relation["frames"][ids[i]]["interval"] = index
    for i, fid in enumerate(ids):
        relation["frames"][fid]["state"] = str(state[i])
    for i in range(n - 1):                                    # time between two frames of one state is that state's
        if t[i + 1] - t[i] <= config.max_gap_s:
            summary["seconds"][state[i] if state[i] == state[i + 1] else "unresolved"] += float(t[i + 1] - t[i])
    summary["seconds"] = {key: round(value, 2) for key, value in summary["seconds"].items()}
    return relation


def fill(relation: dict, reference: ReferenceTrack, wanted_frame_ids) -> dict[int, np.ndarray]:
    """Frame id -> T_CO in the object solve's units for the wanted frames that the reference poses
    and that lie inside a static interval: ``T_CR @ T_RO``, brought back to the object solve's units
    by the interval's scale. Meant for frames the object solve did not register (and for a static
    interval's ``outliers``); it does not look at whether the object solve had the frame.

    Inside means between the first and the last frame that showed the interval to be static.
    Nothing is filled before, after or between intervals, in the buffer at a transition, or for a
    frame whose time ``relate`` was not given."""
    static = []
    for row in relation["summary"]["intervals"]:
        if row["state"] == "static":
            first, last = (relation["times"][i] for i in (row["frame_ids"][0], row["frame_ids"][-1]))
            static.append((first, last, relation["arrays"]["T_RO"][row["index"]], row["scale"]))
    filled = {}
    for fid in wanted_frame_ids:
        when, T_CR = relation["times"].get(fid), reference.poses.get(fid)
        if when is None or T_CR is None:
            continue
        for first, last, T_RO, scale in static:
            if first <= when <= last:
                T = np.asarray(T_CR, float) @ T_RO
                T[:3, 3] /= scale
                filled[fid] = T
                break
    return filled
