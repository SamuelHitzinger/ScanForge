"""Forward-only persistent-landmark PnP replay in the calibrated prepared camera grid."""
from __future__ import annotations

import argparse
from collections import Counter, deque
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

from proto_obj6 import (LK, MAX_BRIDGE_S, image_frame, load_reference, replay_inputs,
                        rotation_deg, score_pose, score_reference_intervals)

MIN_TRACKS = 12
KEYFRAME_TRACKS = 80


def track(reference, current):
    a = reference["landmark_xy"]
    if len(a) < MIN_TRACKS:
        return None, "few_reference_landmarks"
    b, fwd, _ = cv2.calcOpticalFlowPyrLK(reference["image"], current["image"], a, None, **LK)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(current["image"], reference["image"], b, None, **LK)
    keep = (fwd.ravel() == 1) & (rev.ravel() == 1) & (np.linalg.norm(back - a, axis=1) < 1)
    ids = np.flatnonzero(keep)
    x, y = np.floor(b[ids].T + .5).astype(int)
    h, w = current["mask"].shape
    inside = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    ids = ids[inside][current["mask"][y[inside], x[inside]]]
    uv, points = b[ids], reference["landmark_xyz"][ids]
    if len(points) < MIN_TRACKS:
        return None, "few_masked_tracks"
    K = np.linalg.inv(current["inv_K"])
    ok, r, t, inliers = cv2.solvePnPRansac(points, uv, K, None, iterationsCount=120, reprojectionError=2.0,
                                           confidence=.998, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers) < MIN_TRACKS or len(inliers) / len(points) < .5:
        return None, "weak_pnp_consensus"
    i = inliers.ravel()
    support = points[i]
    spread = np.linalg.svd(support - support.mean(axis=0), compute_uv=False) / np.sqrt(len(support))
    if spread[1] < .004:
        return None, "narrow_landmark_support"
    r, t = cv2.solvePnPRefineLM(support, uv[i], K, None, r, t)
    R = cv2.Rodrigues(r)[0]
    moved = support @ R.T + t.ravel()
    vp = moved @ K.T
    residual = np.linalg.norm((vp[:, :2] / vp[:, 2:]) - uv[i], axis=1)
    valid = (moved[:, 2] > 0.10) & (residual <= 2)
    if valid.sum() < MIN_TRACKS or valid.sum() / len(points) < .5:
        return None, "poor_refined_support"
    prev_R, prev_t = reference["pose"][:3, :3], reference["pose"][:3, 3]
    before = support @ prev_R.T + prev_t
    if rotation_deg(R @ prev_R.T) > 30 or np.median(np.linalg.norm(moved - before, axis=1)) > .07:
        return None, "implausible_pose_step"
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = R, t.ravel()
    kept = i[valid]
    return (pose, uv[kept], points[kept], float(np.median(residual[valid]))), "accepted"


def replenish(frame, pose, xy, landmarks):
    """Lift new points once and leave existing object-frame positions fixed."""
    new_xy, new_xyz = frame["xy"], frame["xyz"]
    if len(xy) and len(new_xy):
        distant = cKDTree(xy).query(new_xy)[0] >= 4
        new_xy, new_xyz = new_xy[distant], new_xyz[distant]
    needed = max(0, 160 - len(xy))
    point_to_object = (new_xyz[:needed] - pose[:3, 3]) @ pose[:3, :3]
    return np.concatenate([xy, new_xy[:needed]]), np.concatenate([landmarks, point_to_object])


def run(job, revision, registration):
    tic = time.monotonic()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(4)
    obs, available, entries, scan_rows, limits = replay_inputs(job, revision)
    times = {f.id: f.t for f in available}
    poses, residuals, outcomes = {}, [], Counter()
    keyframes = deque(maxlen=3)
    previous = None
    audit = Counter()
    initialized = False
    for row in available:
        current = image_frame(obs, row.id, entries[row.id], audit)
        if not initialized:
            if len(current["xy"]) < MIN_TRACKS:
                outcomes["initialization_missing_support"] += 1
                continue
            initialized = True
            pose, xy, landmarks = np.eye(4), current["xy"][:160], current["xyz"][:160]
            keyframe = True
            outcomes["seed"] += 1
        else:
            links = [previous] + list(reversed(keyframes))
            out, reason = None, "bridge_time_exceeded"
            used = set()
            for link in links:
                if link["id"] in used or current["time"] - link["time"] > MAX_BRIDGE_S:
                    continue
                used.add(link["id"])
                out, reason = track(link, current)
                if out is not None:
                    outcomes["keyframe_bridges"] += link is not previous
                    break
            outcomes[reason] += 1
            if out is None:
                continue
            pose, xy, landmarks, err = out
            residuals.append(err)
            keyframe = len(xy) < KEYFRAME_TRACKS or current["time"] - keyframes[-1]["time"] >= .2
            if keyframe:
                xy, landmarks = replenish(current, pose, xy, landmarks)
        current.update(pose=pose, landmark_xy=xy, landmark_xyz=landmarks)
        if keyframe:
            keyframes.append(current)
        poses[row.id] = pose
        previous = current
    reference = load_reference(registration, scan_rows)
    pose_times = [limits[0], *(times[fid] for fid in poses), limits[1]]
    return dict(input_job=str(job), prepared_revision=revision, reference=str(registration),
                status="research_offline_mask_oracle", scan_duration_s=limits[1]-limits[0], scan_rgb_rows=len(scan_rows),
                eligible_rows=len(available), tracked=len(poses), longest_no_tracked_pose_s=max(np.diff(pose_times)).item(),
                trusted_sfm_scan_rows=len(reference), trusted_sfm_eligible_rows=len(set(reference) & set(times)),
                fit_outcomes=dict(outcomes), reprojection_median_px=float(np.median(residuals)) if residuals else None,
                cumulative=score_pose(reference, poses, times, limits),
                relative_over_sfm_intervals=score_reference_intervals(reference, poses, times),
                elapsed_s=round(time.monotonic()-tic, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("revision")
    parser.add_argument("registration", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.job, args.revision, args.registration), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
