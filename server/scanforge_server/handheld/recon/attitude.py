"""The phone's own rotation from its motion sensors: a witness that no image influenced.

Every frame row of the dataset carries the CoreMotion attitude and gravity that were current
when the frame was taken (``capture_metadata.attitude`` / ``.gravity``). They say how the
phone turned in the room, to gyro precision and without drift in the two tilt angles. Three
uses, all cheap:

- how far the phone turned during the recording separates the two capture styles before any
  pose is solved (``phone_turn``): turned in the hand, the phone stays within a few degrees;
  walked round a standing object, it turns with the walk;
- a pose solve of something that stands still in the room must show the same camera rotations
  as the gyro (``agreement``): a check of the solve that shares nothing with the images;
- gravity gives the true up of a scene that stands still (``up_direction``).

None of this applies to an object turned in the hand: the gyro knows the phone's rotation,
not the object's.

Conventions, each verified numerically on the real stationary recording "cap8"
(tests/test_recon_stationary.py repeats the checks on that recording when it is present):

- ``attitude`` is a quaternion (x, y, z, w). Its rotation matrix M maps device coordinates to
  reference coordinates, ``v_reference = M v_device``. (CoreMotion labels it "reference to
  device": the rotation that turns the reference axes into the device axes.) Check: the
  recorded gravity, given in device coordinates, equals ``M^T (0, 0, -1)`` in all 2214 frames
  to 0.000 deg; the other reading of the quaternion misses it by a median 46 deg.
- The reference frame (``xArbitraryZVertical``) has z up along gravity; its heading is
  arbitrary and drifts slowly, so only rotations over a short time are compared in heading.
- Device axes are x right, y up, z out of the screen. The back camera image (OpenCV: x right,
  y down, z forward) is ``DEVICE_TO_CAMERA``: camera x = -device y, camera y = -device x,
  camera z = -device z. Of the 24 axis maps only this one brings the relative rotations of a
  background pose solve of cap8 and of the attitude together (0.30 deg median between
  consecutive frames; the next best map 2.4 deg).
- The axes depend on the camera (``bundle.R_CAM_FROM_DEVICE``, by the dataset's
  ``camera.camera_position``). Only the back camera's map is measured; the front camera's is
  derived and no front recording has checked it. A wrong map cannot pass for a right one: how
  far the phone turned does not depend on it, and a scene solve read through wrong axes
  disagrees with the gyro by tens of degrees and is not used. A dataset that names a camera
  without a known map gets no rotations at all.
- The stored image is the sensor's native, unmirrored landscape image whatever way the phone
  was held, so the interface orientation does not enter.
"""

from __future__ import annotations

import numpy as np

from ..bundle import R_CAM_FROM_DEVICE

DEVICE_TO_CAMERA = np.asarray(R_CAM_FROM_DEVICE["back"], float)      # v_camera = C v_device, back camera


def camera_axes(obs) -> np.ndarray | None:
    """Device -> camera axes (``v_camera = C v_device``) of the camera that took the dataset; the
    back camera's when the dataset does not say, None when it names a camera without a known map."""
    camera = (getattr(obs, "manifest", None) or {}).get("camera") or {}
    axes = R_CAM_FROM_DEVICE.get(camera.get("camera_position", "back"))
    return None if axes is None else np.asarray(axes, float)


def quaternion_matrix(q) -> np.ndarray:
    """Rotation matrix of a unit quaternion (x, y, z, w)."""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def angle_deg(R) -> np.ndarray:
    """Rotation angle of one rotation matrix or of a stack of them."""
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)))


def camera_rotations(obs, frame_ids=None) -> dict[int, np.ndarray]:
    """Frame id -> rotation camera -> reference (``v_reference = R v_camera``) from the dataset's
    attitude, for the frames that have one. Empty when the dataset carries no attitude or was
    taken by a camera whose axes are not known (``camera_axes``)."""
    axes = camera_axes(obs)
    if axes is None:
        return {}
    wanted = None if frame_ids is None else set(frame_ids)
    rotations = {}
    for row in (getattr(obs, "manifest", None) or {}).get("frames", []):
        q = (row.get("capture_metadata") or {}).get("attitude")
        if q is None or len(q) != 4 or (wanted is not None and int(row["id"]) not in wanted):
            continue
        if np.isfinite(q).all() and np.linalg.norm(q) > 1e-6:
            rotations[int(row["id"])] = quaternion_matrix(q) @ axes.T
    return rotations


def mean_rotation(rotations: np.ndarray) -> np.ndarray:
    """The rotation closest to a stack of rotations (chordal mean)."""
    u, _, vt = np.linalg.svd(np.asarray(rotations, float).sum(axis=0))
    return u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt


def phone_turn(rotations: dict, frame_ids=None, *, min_frames: int = 10) -> dict | None:
    """How far the phone turned away from its middle orientation during the recording: the angle
    that nine in ten frames stay within (``turn_deg``), and the median. None without enough
    frames that carry an attitude.

    Measured on the working frames of every recording at hand: object turned in the hand 5 deg
    (real duck), 5 and 8 deg (synthetic hands), 0 (tripod); phone walked round a standing
    object 155 and 161 deg. A few frames of picking the phone up or putting it down do not count
    (the real in-hand recording reaches 26 deg in single frames), hence not the maximum."""
    ids = [i for i in (sorted(rotations) if frame_ids is None else frame_ids) if i in rotations]
    if len(ids) < min_frames:
        return None
    stack = np.stack([rotations[i] for i in ids])
    away = angle_deg(mean_rotation(stack).T @ stack)
    return {"frames": len(ids), "turn_deg": float(np.percentile(away, 90)), "median_deg": float(np.median(away))}


def agreement(poses: dict, rotations: dict, *, min_pairs: int = 10) -> dict | None:
    """A pose solve against the gyro, valid only when the solved segment stands still in the room.

    With the segment fixed in the room, ``R_i = rotations[i] @ poses[i][:3, :3]`` (segment ->
    reference) is the same for every frame. Two figures say how well that holds:

    ``step_deg``  the angle between R of posed frames that follow each other and both carry an
                  attitude (median, 90th percentile): the solve's rotation from one frame to
                  the next against the gyro's. Short intervals, so heading drift does not
                  enter; a pose without attitude is skipped, never bridged.
    ``tilt_deg``  the angle between each frame's up direction in the segment frame and their
                  mean (median, 90th percentile). Gravity does not drift, so this compares all
                  frames of the recording with each other, in the two tilt angles.

    Measured on two stationary recordings: poses of scene and object together 0.20 and 0.26
    deg step / 2.3 and 1.5 deg tilt; of the background alone 0.30 / 2.2; of the object alone
    (wrong) 5.1 / 49. The tilt of sound poses is nearly the same in every frame of a recording:
    one fixed rotation between the camera's and the motion sensor's axes explains most of it
    (fitted per recording 2.2 and 1.2 deg, leaving 1.0 and 0.8 deg). It differs between the
    recordings, is not modelled here, and a tilt limit must leave room for it.

    What the figures cannot see: they compare rotations of the checked frames only. ``coverage``
    is the share of the poses that carry an attitude; poses without one are not vouched for, and
    the caller must ask for enough of them. A camera position is not checked at all, nor is a
    slow common error in heading (a solve that drifts 180 deg in heading over 300 frames shows
    0.6 deg per step and no tilt).

    None with fewer than ``min_pairs`` such pairs."""
    order = sorted(poses)
    ids = [i for i in order if i in rotations]
    pairs = [(a, b) for a, b in zip(order[:-1], order[1:]) if a in rotations and b in rotations]
    if len(pairs) < min_pairs:
        return None
    R = {i: rotations[i] @ np.asarray(poses[i], float)[:3, :3] for i in ids}
    step = angle_deg(np.stack([R[a].T @ R[b] for a, b in pairs]))
    phone = angle_deg(np.stack([rotations[a].T @ rotations[b] for a, b in pairs]))
    up = np.stack([R[i][2, :] for i in ids])                # reference z in segment coordinates, per frame
    mean = up.mean(axis=0)
    mean /= np.linalg.norm(mean)
    tilt = np.degrees(np.arccos(np.clip(up @ mean, -1.0, 1.0)))
    return {"frames": len(ids), "poses": len(order), "coverage": len(ids) / len(order), "pairs": len(pairs),
            "step_deg": {"median": float(np.median(step)), "p90": float(np.percentile(step, 90))},
            "tilt_deg": {"median": float(np.median(tilt)), "p90": float(np.percentile(tilt, 90))},
            "phone_step_deg": float(np.median(phone)),
            "note": "camera rotations of the pose solve against the phone's gyro attitude; independent of the images"}


def motion_windows(poses: dict, rotations: dict, times: dict, *, window_s: float = 3.0, turn_rate: float = 5.0,
                   phone_rate: float = 2.0, max_gap_s: float = 1.0) -> dict | None:
    """How the solved segment turned in the room over time, in windows of ``window_s`` seconds.

    ``R_i = rotations[i] @ poses[i][:3, :3]`` is the segment's orientation in the gyro's reference
    frame; between two posed frames it changes by the segment's own rotation in the room (or by an
    error of the solve; the two cannot be told apart from this alone). Rates are in degrees per
    second over the real time between the frames, so they do not depend on how densely the
    recording was sampled; pairs more than ``max_gap_s`` apart are not compared. Each window is

    ``turning``  the segment's orientation changes at ``turn_rate`` deg/s or more: it is turned in
                 the room (in a hand), or the solve is wrong there;
    ``still``    it keeps its orientation while the phone itself turns at ``phone_rate`` deg/s or
                 more: solve and gyro agree about a rotation that was really there;
    ``quiet``    neither turns: agreement that says nothing.

    Measured on a real capture (a toy lying on a bed for 24 s, then turned in the hand): 0.5-1.5
    deg/s while it lay there with the phone turning 3-22 deg/s, 27-40 deg/s in the hand. This is
    about rotation only: an object that is moved without being turned looks ``still``, and a
    position is never checked. A record of the capture, not a test that anything stood still.

    None when no two consecutive posed frames carry an attitude and a time."""
    ids = [i for i in sorted(poses) if i in rotations and times.get(i) is not None]
    pairs = [(a, b) for a, b in zip(ids[:-1], ids[1:]) if 0 < times[b] - times[a] <= max_gap_s]
    if not pairs:
        return None
    R = {i: rotations[i] @ np.asarray(poses[i], float)[:3, :3] for i in ids}
    dt = np.array([times[b] - times[a] for a, b in pairs])
    middle = np.array([(times[a] + times[b]) / 2 for a, b in pairs])
    segment = angle_deg(np.stack([R[a].T @ R[b] for a, b in pairs])) / dt
    phone = angle_deg(np.stack([rotations[a].T @ rotations[b] for a, b in pairs])) / dt
    start = float(min(times[i] for i in ids))
    windows, seconds = [], {"turning": 0.0, "still": 0.0, "quiet": 0.0}
    for k in range(int(np.ceil((middle.max() - start) / window_s + 1e-9)) or 1):
        inside = (middle >= start + k * window_s) & (middle < start + (k + 1) * window_s)
        if inside.sum() < 2:
            continue
        rate, own = float(np.median(segment[inside])), float(np.median(phone[inside]))
        state = "turning" if rate >= turn_rate else "still" if own >= phone_rate else "quiet"
        seconds[state] += float(dt[inside].sum())
        windows.append({"t0": round(k * window_s, 2), "t1": round((k + 1) * window_s, 2), "pairs": int(inside.sum()),
                        "segment_deg_s": round(rate, 2), "phone_deg_s": round(own, 2), "state": state})
    if not windows:
        return None
    return {"window_s": window_s, "seconds": {k: round(v, 1) for k, v in seconds.items()}, "windows": windows,
            "note": "rotation of the solved segment in the room against the phone's own rotation, by time; "
                    "rotation only, positions are not checked"}


def up_direction(poses: dict, rotations: dict) -> np.ndarray | None:
    """Unit vector against gravity in the frame of a segment that stands still in the room (the
    median of the per-frame directions, so single wrong poses do not turn it). None without data."""
    ups = [np.asarray(poses[i], float)[:3, :3].T @ rotations[i].T[:, 2] for i in sorted(poses) if i in rotations]
    if not ups:
        return None
    up = np.median(np.stack(ups), axis=0)
    return up / np.linalg.norm(up)
