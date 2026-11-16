"""Object poses from a printed board in view.

A board (``fiducial.py``) poses the camera in every frame in which enough of it is seen: from
its known size, so in metres, and without any help from the object's surface or the depth
sensor. What that is worth for the OBJECT depends on how the two belong together, and the
recording itself has to say:

* The object keeps one rigid relation to the board (it stands on a board lying on the table, or
  it is fixed to a plate that is turned in the hand with it). ``room.relate`` finds such
  stretches from the object's own pose solve. There the object's pose is the board's times one
  constant transform: every frame the board poses is posed, also those the object solve could
  not register, the similarity between the two solves gives the scale in metres, and the
  object's own features are needed only to find that transform (``with_object``).
* The object has no usable surface detail at all, so that its own solve fails. Then nothing can
  show that it is rigid to the board; it is ASSUMED, the model is built in the board's frame from
  the outlines alone (``without_object``), and the outline consensus has the last word: an object
  that moved against the board does not give outlines that agree.
* The object is turned in the hand in front of a board that lies still: the board then poses
  the camera in the room, not the object. Nothing is taken from it; the relation is recorded.

A board pose is a measurement, not truth: a print that is 0.5 % off scale is 1.5 mm at 30 cm, a
bent sheet shows as reprojection error and loses frames. Simulated on sharp renders the pose is
good to 0.03 mm and 0.01 deg at 0.2-0.4 m; no real print has been measured yet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import fiducial, room, sfm as F
from .dataset import Observations
from .errors import NotReconstructable
from .reference import ReferenceTrack


@dataclass(frozen=True)
class BoardConfig:
    # On since 2026-11-12 at the user's request, to try a printed board on real scans. Measured so far on
    # renders only (a standing object: pose ADD 2.01 -> 0.01 mm, scale +0.76 % -> 0); a recording without a
    # board costs the probe below and is otherwise untouched.
    enabled: bool = True
    probe_frames: int = 16            # views looked at first; a recording without a board costs only these
    probe_min: int = 4                # ... of which this many must show the board for the full search to run
    min_static_share: float = 0.5     # share of the compared views in rigid stretches below which nothing is taken
    replace: bool = True              # in rigid stretches the board's pose replaces the object solve's own
    mask_width: int = 480             # label maps are reduced to this width when the search volume is found
    # A real print is not a render: on the first one tried (grey, striped squares from a draft print, ISO 1000)
    # the corners were found to about 1 px, ten times worse than simulated, and a limit of 1 px on the pose's
    # reprojection error (set on renders) kept no frame at all. Median 1.6, 90th percentile 2.2 px there.
    max_rms_px: float = 3.0
    min_corners: int = 8
    # ... and such poses are rougher than the pose solve's own. On that recording (a duck standing on the board)
    # the board's rotations scatter 0.8 deg against the gyro where the solve of scene and object, which reads
    # thousands of points off the same print, scatters 0.1 deg; the relation to the solve broke into six
    # 'placements', and the scale from the board differed from the depth sensor's by 4 % with 1 % between
    # stretches. A track is precise enough to take poses and scale from only when its poses fit like the
    # renders' did; a rougher one is recorded beside the solve and fills views the solve did not register.
    precise_rms_px: float = 0.5
    precise_corners: int = 20
    max_scale_spread: float = 0.005


def find(obs: Observations, frame_ids, rotations: dict, config: BoardConfig, *, cancel=None,
         progress=None) -> ReferenceTrack | None:
    """The board's track over the frames, or None when no board is in view. A few evenly spaced
    views are tried first, so that a recording without a board is not searched frame by frame."""
    ids = list(frame_ids)
    if len(ids) < config.probe_min:
        return None
    pick = np.unique(np.linspace(0, len(ids) - 1, min(config.probe_frames, len(ids))).round().astype(int))
    limits = dict(max_rms_px=config.max_rms_px, min_corners=config.min_corners)
    probe = fiducial.track(obs, [ids[i] for i in pick], rotations=rotations, min_frames=config.probe_min, cancel=cancel,
                           **limits)
    if probe is None:
        return None
    found = fiducial.track(obs, ids, rotations=rotations, progress=progress, cancel=cancel, **limits)
    if found is not None:
        still = (found.stats.get("static") or {}).get("static")          # the gyro's word, rotation only
        found.kind = "unknown" if still is None else "room_fixed" if still else "moving"
    return found


def with_object(obs: Observations, solved: F.SfmResult, board: ReferenceTrack, config: BoardConfig):
    """(pose solve, record): the object's own solve with the board's poses where the object kept a
    rigid relation to the board. The result stays in the object solve's frame and units, so that
    everything downstream is unchanged; ``record["metres_per_unit"]`` is the scale from the board,
    when the rigid stretches had enough camera travel to give one."""
    times = {f.id: f.t for f in obs.frames}
    relation = room.relate(solved.poses, board, times, object_centre=np.median(solved.points, axis=0))
    summary = relation["summary"]
    record = {"board": board.stats, "relation": summary, "used": False}
    # Over every view both solves have, also those whose window could not be judged: a short rigid
    # stretch among unjudged views is not "most of the recording".
    compared = (summary.get("frames") or {}).get("common") or sum(row["frames"] for row in summary["intervals"]) or 1
    rigid = sum(row["frames"] for row in summary["intervals"] if row["state"] == "static")
    record["static_share"] = rigid / compared
    if rigid == 0 or record["static_share"] < config.min_static_share:
        record["why"] = ("the object kept no rigid relation to the board for most of the recording: the board poses the "
                         "camera in the room, not the object")
        return solved, record
    rms, corners = (board.stats.get("rms_px") or {}).get("median"), (board.stats.get("corners") or {}).get("median")
    precise = (rms is None or rms <= config.precise_rms_px) and (corners is None or corners >= config.precise_corners)
    record["precise"] = precise
    filled = room.fill(relation, board, sorted(board.poses))
    poses, observations = dict(solved.poses), dict(solved.observations)
    replaced = added = 0
    for fid, T in filled.items():
        if fid in poses:
            if not (config.replace and precise):
                continue
            replaced += 1
        else:
            added += 1
            observations[fid] = (np.zeros((0, 2)), np.zeros(0, int))
        poses[fid] = T
    scale = summary["scale"] or {}
    spread = scale.get("relative_spread")
    record.update(replaced=replaced, added=added, scale_relative_spread=spread,
                  board_metres_per_unit=scale.get("metres_per_unit"))
    if precise and (spread is None or spread <= config.max_scale_spread):
        record["metres_per_unit"] = scale.get("metres_per_unit")
    record["used"] = bool(replaced or added or record.get("metres_per_unit"))
    if not record["used"]:
        record["why"] = (f"the board's poses are too rough on this recording to improve on the pose solve (corners found to "
                         f"{rms:.1f} px, {corners:.0f} per view); they are recorded beside it")
        return solved, record
    stats = {**solved.stats, "frames_registered": len(poses),
             "unregistered": sorted(set(solved.stats.get("unregistered", [])) - set(poses)),
             "board": {"replaced": replaced, "added": added}}
    return F.SfmResult(solved.size, solved.K, poses, solved.points, solved.point_error_px, observations, stats), record


def search_volume(obs: Observations, poses: dict, segment: int, width: int):
    """(centre, radius) of a ball that holds the object, from its outlines alone: the point nearest
    to the rays through the middle of the segment in every view, and the largest half-size the
    segment shows from there. For a solve that has no surface points to take bounds from."""
    w, h = obs.size
    size = (w, h) if w <= width else (width, int(round(width * h / w)))
    K = obs.K_for(size)
    Kinv = np.linalg.inv(K)
    A, b, rays = np.zeros((3, 3)), np.zeros(3), []
    for fid, T in sorted(poses.items()):
        ys, xs = np.nonzero(obs.labels(fid, size) == segment)
        if len(xs) < 20:
            continue
        R, t = np.asarray(T, float)[:3, :3], np.asarray(T, float)[:3, 3]
        centre = -R.T @ t
        middle = np.array([xs.mean(), ys.mean(), 1.0])
        d = R.T @ (Kinv @ middle)
        d /= np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ centre
        # The segment's half-size as an angle: its farthest pixel from the middle.
        reach = np.sqrt(((xs - middle[0]) ** 2 + (ys - middle[1]) ** 2).max())
        rays.append((centre, np.arctan2(reach, K[0, 0])))
    if len(rays) < 3 or np.linalg.cond(A) > 1e6:
        raise NotReconstructable("Too few views show the chosen segment from different directions to find where it is")
    point = np.linalg.solve(A, b)
    radius = float(np.percentile([np.linalg.norm(point - c) * np.tan(angle) for c, angle in rays], 90))
    return point, radius


def without_object(obs: Observations, segment: int, board: ReferenceTrack, config: BoardConfig, reason: str):
    """(pose solve, pose-source record) for an object whose own solve failed: the board's poses in
    the board's frame, in metres. That the object is rigid to the board is assumed here and judged
    by the outline consensus afterwards. The 'surface points' of this solve are a stand-in: a
    cloud on a sphere around the search volume, so that bounds and the model's middle have what
    they read; nothing downstream may take them for measurements (stereo is not run on them)."""
    usable = {f.id for f in obs.usable(segment)}
    poses = {fid: np.asarray(T, float) for fid, T in board.poses.items() if fid in usable}
    centre, radius = search_volume(obs, poses, segment, config.mask_width)
    # verify.object_bounds takes 1.5 times the 98th percentile radius about the median: a sphere of
    # 0.9 times the radius gives a cube of 1.35 times the object's largest seen half-size.
    rng = np.random.default_rng(0)
    directions = rng.normal(size=(400, 3))
    points = centre + 0.9 * radius * directions / np.linalg.norm(directions, axis=1, keepdims=True)
    observations = {fid: (np.zeros((0, 2)), np.zeros(0, int)) for fid in poses}
    stats = {"segment": segment, "frames_selected": len(board.poses), "frames_used": len(poses),
             "frames_registered": len(poses), "unregistered": [], "points": 0, "models": [],
             "mean_reprojection_px": None, "observations_per_frame": 0.0, "pairs": None,
             "search_volume": {"centre_m": centre.round(4).tolist(), "radius_m": radius}}
    solved = F.SfmResult(tuple(obs.size), np.asarray(obs.K, float), poses, points, np.zeros(len(points)), observations, stats)
    record = {"used": "board", "phone_turn": None, "scene": None,
              "board": {"board": board.stats, "used": True, "object_solve": reason, "metres_per_unit": 1.0},
              "reason": ("the object could not be posed from its own pixels, and a printed board is in view: the object is "
                         "taken to be rigid to the board (standing on it, or fixed to it) and is posed by the board alone; "
                         "its outlines are the only check of that, and the surface is bounded by outlines only")}
    return solved, record
