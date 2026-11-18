"""Benchmark causal stationary RGB-D tracking on the exported calibrated sample stream."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from stationary_frontend import Frame, Frontend, centre, load_frames
from scanforge_server.handheld.coverage import rigid_pose


def percentile(values, q):
    return float(np.percentile(values, q)) if len(values) else None


def compare(estimates, stamps, scan, registration):
    # Called only after the causal tracking loop has stopped.
    with np.load(registration, allow_pickle=False) as f:
        reference = {int(i): p for i, raw, trusted in zip(f["frame_ids"], f["T_CO"], f["trusted"])
                     if trusted and (p := rigid_pose(raw)) is not None}
    ids = sorted(estimates.keys() & reference.keys(), key=stamps.__getitem__)
    times = np.array([stamps[i] for i in ids])
    out = dict(matched=len(ids), trusted_poses=len(reference),
               quartiles=np.histogram(times, bins=np.linspace(*scan, 5))[0].tolist())
    if len(ids) < 5:
        return out
    a = np.stack([np.linalg.inv(estimates[i]) for i in ids])
    b = np.stack([np.linalg.inv(reference[i]) for i in ids])
    ca, cb = a[:, :3, 3], b[:, :3, 3]
    ac, bc = ca - ca.mean(0), cb - cb.mean(0)
    u, _, vh = np.linalg.svd(bc.T @ ac)
    R = u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh
    aligned = ac @ R.T + cb.mean(0)
    error = np.linalg.norm(aligned - cb, axis=1)
    angle = Rotation.from_matrix((R @ a[:, :3, :3]) @ b[:, :3, :3].transpose(0, 2, 1)).magnitude()
    anchor = b[0] @ np.linalg.inv(a[0]) @ a
    out.update(span_s=float(times[-1]-times[0]), position_p90_m=percentile(error, 90),
        position_rms_m=float(np.sqrt(np.mean(error**2))), rotation_median_deg=percentile(np.rad2deg(angle), 50),
        rotation_p90_deg=percentile(np.rad2deg(angle), 90), first_pose_anchor_end_error_m=float(np.linalg.norm(anchor[-1, :3, 3] - cb[-1])),
        aligned_endpoint_displacement_error_m=float(np.linalg.norm((aligned[-1]-aligned[0]) - (cb[-1]-cb[0]))))

    offsets, angles = [], []
    for i in range(len(times)-1):
        close = np.linalg.norm(cb[i+1:] - cb[i], axis=1) <= .07
        orientation = Rotation.from_matrix(b[i+1:, :3, :3] @ b[i, :3, :3].T).magnitude()
        revisits = np.flatnonzero(close & (orientation <= np.deg2rad(12)) & (times[i+1:] - times[i] >= 4))
        for j in revisits + i + 1:
            offsets.append(np.linalg.norm((aligned[j]-aligned[i]) - (cb[j]-cb[i])))
            dr = a[j, :3, :3] @ a[i, :3, :3].T
            expected = b[j, :3, :3] @ b[i, :3, :3].T
            angles.append(np.rad2deg(Rotation.from_matrix(R @ dr @ R.T @ expected.T).magnitude()))
    out["pc_view_revisits"] = dict(pairs=len(offsets), displacement_median_m=percentile(offsets, 50),
        displacement_p90_m=percentile(offsets, 90), rotation_p90_deg=percentile(angles, 90))
    return out


def run(directory, registration, *, use_depth, loop, fixed_rotation, absolute_gyro, enhance_texture, gyro_seed_only, save_poses=None):
    started = time.monotonic()
    config = json.loads((directory / "frames.json").read_text(encoding="utf-8"))
    tracker = Frontend(use_depth=use_depth, loop=loop, fixed_rotation=fixed_rotation, absolute_gyro=absolute_gyro,
                       gyro_seed_only=gyro_seed_only)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 6)) if enhance_texture else None
    poses, stamps, modes = {}, {}, {}
    coverage_input_counts = Counter()
    missing_depth_stamps = []
    missing_pose_with_depth = []
    for frame in load_frames(directory):
        if clahe is not None:
            frame.gray = clahe.apply(frame.gray)
        stamps[frame.id] = frame.time
        pose = tracker.step(frame)
        usable_depth = frame.has_coverage_depth()
        coverage_input_counts[("coverage_depth" if usable_depth else "no_coverage_depth") + "_" + tracker.last_mode] += 1
        if not usable_depth:
            missing_depth_stamps.append(frame.time)
        if pose is not None:
            poses[frame.id] = pose
            modes[frame.id] = tracker.last_mode
        elif usable_depth:
            missing_pose_with_depth.append(frame.time)
    scan = config["scan"]
    pose_times = [scan[0], *(stamps[i] for i in poses), scan[1]]
    if save_poses is not None:
        np.savez_compressed(save_poses, frame_ids=list(poses), times=np.array(pose_times[1:-1]),
                            T_cam_map=np.stack(list(poses.values())) if poses else np.empty((0, 4, 4)), mode=list(modes.values()))
    stats = tracker.fit_diagnostics
    long_loops = [row for row in tracker.closures if row["seconds"] >= 4]
    return dict(status="offline_causal_research", sample_counts=config["counts"], use_depth=use_depth, loop=loop,
        fixed_rotation=fixed_rotation, absolute_gyro=absolute_gyro, enhance_texture=enhance_texture, gyro_seed_only=gyro_seed_only,
        frames_tracked=len(poses), longest_no_pose_s=max(np.diff(pose_times)).item(),
        coverage_inputs=dict(coverage_input_counts),
        sensor_no_usable_depth_samples=len(missing_depth_stamps), missing_pose_with_usable_depth_samples=len(missing_pose_with_depth),
        unusable_depth_last_interval_s=(missing_depth_stamps[-1]-scan[0]) if missing_depth_stamps else None,
        sensor_supported_longest_pose_gap_s=supported_pose_gap(stamps.values(), poses, stamps, missing_depth_stamps),
        tracking_outcomes=dict(tracker.counts), visual_inliers_median=percentile([x[0] for x in stats], 50),
        reprojection_median_px=percentile([x[1] for x in stats], 50), metric_depth_residual_p90_m=percentile([x[2] for x in stats if x[2] is not None], 90),
        known_view_links=len(tracker.closures), long_loop_links=len(long_loops), long_loop_depth_residual_p90_m=percentile([x["depth_m"] for x in long_loops], 90),
        long_loop_correction_p90_m=percentile([x["metric_shift_m"] for x in long_loops if x["metric_shift_m"] is not None], 90),
        comparison=compare(poses, stamps, scan, registration) if registration else None, elapsed_s=round(time.monotonic()-started, 2),
        closures=tracker.closures)


def supported_pose_gap(all_times, poses, stamps, missing_depth_stamps):
    """Maximum span without a pose inside a continuous run of usable sensor samples."""
    posed = {stamps[i] for i in poses}
    unavailable = set(missing_depth_stamps)
    first = previous = None
    longest = 0.0
    for stamp in all_times:
        if stamp in unavailable or (previous is not None and stamp-previous > .3):
            if first is not None:
                longest = max(longest, previous-first)
            first = None
        if stamp in unavailable or stamp in posed:
            if first is not None:
                longest = max(longest, stamp-first)
            first = None
        elif first is None:
            first = stamp
        previous = stamp
    if first is not None:
        longest = max(longest, previous-first)
    return longest


def synthetic():
    rng = np.random.default_rng(567)
    base = rng.integers(30, 220, (480, 640), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), .95)
    K = np.array([[480, 0, 319.5], [0, 480, 239.5], [0, 0, 1.]])
    depth = np.full(base.shape, .60, dtype=np.float32)
    tracked, blank = Frontend(loop=False, fixed_rotation=True, gyro_seed_only=True), Frontend(loop=False)
    errors = []
    bridged = 0
    for i in range(19):
        truth = np.array([.0035*i, .0015*i, 0])
        uv = -truth[:2] * K[[0, 1], [0, 1]] / .60
        image = cv2.warpAffine(base, np.c_[np.eye(2), uv], base.shape[::-1])
        observed_depth = np.full_like(depth, np.nan) if 5 <= i <= 14 else depth
        f = Frame(i, i/10, image, observed_depth, K, K, None, np.eye(3))
        estimate = tracked.step(f)
        if estimate is not None:
            errors.append(np.linalg.norm(centre(estimate)-truth))
            bridged += int(tracked.last_mode == "mapped_rgb" and not f.has_coverage_depth())
        assert blank.step(Frame(i, i/10, np.full_like(image, 127), depth, K, K, None, np.eye(3))) is None
    assert len(errors) == 19 and max(errors) < .003 and bridged == 10, (errors, bridged)
    return dict(test="textured_flat_plane", tracked=len(errors), max_translation_error_m=float(max(errors)),
                rgb_only_poses_without_coverage_depth=bridged, blank_plane_fails_closed=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="?", type=Path)
    p.add_argument("registration", nargs="?", type=Path)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--no-range-refinement", action="store_true")
    p.add_argument("--no-loop", action="store_true")
    p.add_argument("--fixed-gyro", action="store_true")
    p.add_argument("--relative-gyro", action="store_true")
    p.add_argument("--enhance-texture", action="store_true")
    p.add_argument("--gyro-seed-only", action="store_true")
    p.add_argument("--save-poses", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not args.synthetic and args.input is None:
        p.error("input export directory or --synthetic is required")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(21)
    result = synthetic() if args.synthetic else run(args.input, args.registration, use_depth=not args.no_range_refinement,
        loop=not args.no_loop, fixed_rotation=args.fixed_gyro, absolute_gyro=not args.relative_gyro,
        enhance_texture=args.enhance_texture, gyro_seed_only=args.gyro_seed_only, save_poses=args.save_poses)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "closures"}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
