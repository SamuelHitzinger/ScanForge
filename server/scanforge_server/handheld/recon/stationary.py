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

import numpy as np

from . import attitude as A, sfm as F
from .dataset import Observations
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
    else:
        part = segment_part(solved, obs, segment)
        if part is not None:
            return part, record
        record["rejected"] = "the scene's solve holds too few surface points on the object"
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
        return object_poses(obs, segment, work, config, cancel=cancel, reuse=reuse, progress=progress), record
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


def outlines_rejected(record: dict, reason) -> dict:
    """The record after the object's own views (outline consensus, or depth for the scale) refused
    the scene's poses."""
    scene = {**record["scene"], "rejected": f"the object's views do not fit the scene's poses ({reason})"}
    turn = record["phone_turn"]["turn_deg"]
    return {**record, "used": "object", "scene": scene,
            "reason": f"the phone turned {turn:.0f} deg during the recording, but {scene['rejected']}: the object "
                      "probably moved in the room, and it is posed from its own pixels"}
