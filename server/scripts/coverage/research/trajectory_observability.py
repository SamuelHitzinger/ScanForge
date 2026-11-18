"""Score-only rotation gain and known-pose LK/depth correspondence checks."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from proto_obj6 import image_frame, lift, load_reference, replay_inputs, rigid_pose
from rgbd_window import WindowConfig, optimize_window
from windowed_object_tracker import direct_patch_matches, plane_patch_matches, propagate, to_camera


def summary(x):
    return dict(median=float(np.median(x)), p10=float(np.quantile(x, .1)), p90=float(np.quantile(x, .9))) if len(x) else None


def rotation_gain(reference, estimated):
    ids = sorted(set(reference) & set(estimated))
    lo, hi = ids[:-1], ids[1:]
    gt = np.stack([reference[j] @ np.linalg.inv(reference[i]) for i, j in zip(lo, hi)])
    pred = np.stack([estimated[j] @ np.linalg.inv(estimated[i]) for i, j in zip(lo, hi)])
    measured = Rotation.from_matrix(gt[:, :3, :3]).as_rotvec()
    observed = Rotation.from_matrix(pred[:, :3, :3]).as_rotvec()
    a, b = np.linalg.norm(measured, axis=1), np.linalg.norm(observed, axis=1)
    degrees = np.rad2deg(a)
    agree = np.einsum("ij,ij->i", measured, observed)
    out = {}
    for minimum, maximum in ((1, 3), (3, 8), (8, 15), (15, 180)):
        good = (degrees >= minimum) & (degrees < maximum) & (b > 1e-9)
        gain = agree[good] / a[good] ** 2
        aligned = agree[good] / (a[good] * b[good])
        out[f"{minimum}-{maximum}deg"] = {
            "intervals": int(good.sum()), "signed_rotation_gain": summary(gain),
            "axis_disagreement_deg": summary(np.rad2deg(np.arccos(np.clip(aligned, -1, 1)))),
        }
    return out


def known_pose_correspondence_errors(job, revision, reference, analysis_size):
    """Evaluate already recorded tracks under known motion. No poses are estimated."""
    obs, available, entries, _, _ = replay_inputs(job, revision)
    old = None
    residuals, spans, incidences, boundaries = [], [], [], []
    cv2.setNumThreads(1)
    audit = Counter()
    for f in available:
        if f.id not in reference:
            continue
        current = image_frame(obs, f.id, entries[f.id], audit, analysis_size=analysis_size)
        if old is not None:
            selected, pixels = propagate(old["image"], old["xy"], current)
            X = old["xyz"][selected]
            Y = to_camera(reference[f.id] @ np.linalg.inv(reference[old["id"]]), X)
            q = Y @ np.linalg.inv(current["inv_K"]).T
            z_now = lift(pixels, current["depth"], current["K"], current["inv_K"])[:, 2]
            valid = np.isfinite(z_now) & (Y[:, 2] > .1)
            if valid.any():
                rgb_px = q[valid, :2] / q[valid, 2:] - pixels[valid]
                axial = Y[valid, 2] - z_now[valid]
                residuals.append(np.c_[np.linalg.norm(rgb_px, axis=1), axial * 1000])
                spans.append(f.t - old["time"])
                uv = old["xy"][selected[valid]]
                offsets = np.array([[-5., 0.], [5., 0.], [0., -5.], [0., 5.]])
                side = lift((uv[:, None] + offsets).reshape(-1, 2),
                            old["depth"], old["K"], old["inv_K"]).reshape(-1, 4, 3)
                n = np.cross(side[:, 1] - side[:, 0], side[:, 3] - side[:, 2])
                surface, ray = n, X[valid]
                scale = np.linalg.norm(surface, axis=1) * np.linalg.norm(ray, axis=1)
                cosine = np.abs(np.einsum("ij,ij->i", surface, ray)) / np.maximum(scale, 1e-12)
                incidences.extend(np.rad2deg(np.arccos(np.clip(cosine, 0, 1))))
                border = cv2.distanceTransform(old["mask"].astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                x, y = np.floor(uv.T + .5).astype(int)
                boundaries.extend(border[y, x] * (640. / analysis_size[0]))
        old = current
    values = np.concatenate(residuals)

    def stratify(measured, limits):
        a = np.asarray(measured)
        table = []
        for lo, hi in zip(limits, limits[1:]):
            subset = values[(a >= lo) & (a < hi)]
            table.append(dict(lower=lo, upper=hi, tracks=len(subset), signed_axial_mm=summary(subset[:, 1]),
                              absolute_axial_mm=summary(np.abs(subset[:, 1])), reprojection_px=summary(subset[:, 0])))
        return table

    return dict(tracks=len(values), measured_intervals=len(spans), interval_s=summary(spans),
                reprojection_error_px=summary(values[:, 0]), signed_axial_error_mm=summary(values[:, 1]),
                absolute_axial_error_mm=summary(np.abs(values[:, 1])),
                incidence_degrees=stratify(incidences, [0, 20, 40, 60, 80, 91]),
                source_mask_boundary_px_at_640=stratify(boundaries, [0, 4, 8, 16, 32, 1000]))


def probe_estimator_from_truth(job, revision, reference, analysis_size, max_windows=28):
    """Ablate inherited drift by starting independent windows at the true poses."""
    obs, available, entries, _, _ = replay_inputs(job, revision)
    audit = Counter()
    steps = max(8, len(available) // max_windows)
    rows = {"joint_rgbd": [], "fixed_initial_lidar_points": [], "joint_direct_keyframe_patches": [],
            "joint_plane_warped_patches": [], "rgb_only_known_scale": [], "plane_rgb_only_known_scale": []}
    track_age_errors = {key: [[] for _ in range(7)] for key in ("chained", "direct", "chained_on_plane_pairs", "plane")}
    for start in range(0, len(available) - 7, steps):
        sample = available[start:start + 8]
        if any(f.id not in reference for f in sample):
            continue
        frames = [image_frame(obs, f.id, entries[f.id], audit, analysis_size=analysis_size) for f in sample]
        gauge = np.linalg.inv(reference[sample[0].id])
        truth = np.stack([reference[f.id] @ gauge for f in sample])
        angle = Rotation.from_matrix(truth[-1, :3, :3]).as_rotvec()
        if np.rad2deg(np.linalg.norm(angle)) < 4:
            continue
        xyz, uv = frames[0]["xyz"][:125], frames[0]["xy"][:125]
        ids = np.arange(len(uv))
        out_camera, out_point, out_uv, out_depth = [], [], [], []
        direct_camera, direct_point, direct_uv, direct_depth = [], [], [], []
        plane_camera, plane_point, plane_uv, plane_depth = [], [], [], []
        seed = uv.copy()
        K = np.array([np.linalg.inv(f["inv_K"]) for f in frames])
        for camera, frame in enumerate(frames):
            if camera:
                use, uv = propagate(frames[camera - 1]["image"], uv, frame)
                ids = ids[use]
            if len(ids) < 12:
                break
            correct = to_camera(truth[camera], xyz)
            expected = correct @ K[camera].T
            expected = expected[:, :2] / expected[:, 2:]
            z = lift(uv, frame["depth"], frame["K"], frame["inv_K"])[:, 2]
            out_camera.extend(np.full(len(ids), camera, dtype=int))
            out_point.extend(ids)
            out_uv.extend(uv)
            out_depth.extend(z)
            if camera:
                matched, pixels, direct_z = direct_patch_matches(frames[0]["image"], seed, frame,
                                                                 expected, correct[:, 2])
                # Compare the same actual feature endpoints when both paths succeed.
                common, ia, ib = np.intersect1d(ids, matched, return_indices=True)
                track_age_errors["chained"][camera - 1].extend(np.linalg.norm(uv[ia] - expected[common], axis=1))
                track_age_errors["direct"][camera - 1].extend(np.linalg.norm(pixels[ib] - expected[common], axis=1))
                warped, view, plane_z = plane_patch_matches(frames[0], seed, frame, truth[camera])
                common, ia, ib = np.intersect1d(ids, warped, return_indices=True)
                track_age_errors["chained_on_plane_pairs"][camera - 1].extend(np.linalg.norm(uv[ia] - expected[common], axis=1))
                track_age_errors["plane"][camera - 1].extend(np.linalg.norm(view[ib] - expected[common], axis=1))
            else:
                matched, pixels, direct_z = ids, uv, z
                warped, view, plane_z = ids, uv, z
            direct_camera.extend(np.full(len(matched), camera, dtype=int))
            direct_point.extend(matched)
            direct_uv.extend(pixels)
            direct_depth.extend(direct_z)
            plane_camera.extend(np.full(len(warped), camera, dtype=int))
            plane_point.extend(warped)
            plane_uv.extend(view)
            plane_depth.extend(plane_z)
        if not out_camera or out_camera[-1] != len(frames) - 1:
            continue
        for name, fixed in (("joint_rgbd", ()), ("fixed_initial_lidar_points", np.arange(len(xyz))),
                            ("joint_direct_keyframe_patches", ()), ("joint_plane_warped_patches", ()),
                            ("rgb_only_known_scale", ()), ("plane_rgb_only_known_scale", ())):
            if name == "joint_direct_keyframe_patches":
                if len(set(direct_camera)) != len(frames):
                    continue
                measurements = direct_camera, direct_point, direct_uv, direct_depth
            elif name in ("joint_plane_warped_patches", "plane_rgb_only_known_scale"):
                if len(set(plane_camera)) != len(frames):
                    continue
                measurements = plane_camera, plane_point, plane_uv, plane_depth
            else:
                measurements = out_camera, out_point, out_uv, out_depth
            baseline = None
            initial_X = xyz
            if name.endswith("rgb_only_known_scale"):
                # Eliminate both measured depth constraints and initialization
                # bias from one-view LiDAR. Triangulate the matching endpoints
                # using known poses as an explicit score-only intervention.
                cams, ids_by_measure, px_by_measure, _ = measurements
                cams, ids_by_measure = np.asarray(cams), np.asarray(ids_by_measure)
                px_by_measure = np.asarray(px_by_measure)
                initial_X = np.empty_like(xyz)
                for i in range(len(xyz)):
                    use = np.flatnonzero(ids_by_measure == i)
                    k = use[-1]
                    if len(use) < 2:
                        ray = np.linalg.inv(K[0]) @ np.r_[px_by_measure[k], 1.]
                        initial_X[i] = .25 * ray
                        continue
                    first = use[0]
                    cameras = cams[[first, k]]
                    pa, pb = K[cameras] @ truth[cameras, :3]
                    x = cv2.triangulatePoints(pa, pb, px_by_measure[first:first + 1].T,
                                              px_by_measure[k:k + 1].T).ravel()
                    ray = np.linalg.inv(K[0]) @ np.r_[px_by_measure[first], 1.]
                    point = x[:3] / x[3] if abs(x[3]) > 1e-8 else .25 * ray
                    initial_X[i] = point if .10 < point[2] < .60 else .25 * ray
                measurements = cams, ids_by_measure, px_by_measure, np.full(len(cams), np.nan)
                centres = np.linalg.inv(truth)[:, :3, 3]
                span = np.linalg.norm(centres - centres[0], axis=1)
                other = int(np.argmax(span))
                if other == 0 or span[other] < .003:
                    continue
                baseline = (0, other, float(span[other]))
            fit = optimize_window(truth, initial_X, *measurements, K, fixed_landmarks=fixed,
                                  baseline_prior=baseline, config=WindowConfig(max_iterations=18))
            vector = Rotation.from_matrix(fit.poses[-1, :3, :3]).as_rotvec()
            angular_error = Rotation.from_matrix(fit.poses[-1, :3, :3] @ truth[-1, :3, :3].T).magnitude()
            rows[name].append([float(vector @ angle / (angle @ angle)), np.rad2deg(angular_error),
                               fit.stats["pixel_median"], fit.stats["depth_median_abs_mm"]
                               if fit.stats["depth_median_abs_mm"] is not None else np.nan])
    results = {}
    for name, samples in rows.items():
        values = np.asarray(samples).reshape(-1, 4)
        results[name] = dict(windows=len(values), end_rotation_gain=summary(values[:, 0]),
                             end_rotation_error_deg=summary(values[:, 1]), median_pixel_error=summary(values[:, 2]),
                             median_depth_error_mm=summary(values[np.isfinite(values[:, 3]), 3]))
    return {"scope": "score_only_independent_windows_initialized_at_known_truth; not causal tracker evidence",
            "results": results,
            "lk_pixel_error_by_age_frames": {key: [{"age_frames": i + 1, "tracks": len(e), "pixel_error": summary(e)}
                                                   for i, e in enumerate(errors)]
                                                for key, errors in track_age_errors.items()},
            "patch_initialization": "truth reprojection and truth relative pose only in this score-only input diagnostic"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--window-probe", action="store_true")
    parser.add_argument("--analysis-width", type=int, choices=(640, 960, 1280), default=640)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with np.load(args.checkpoint, allow_pickle=False) as data:
        poses = dict(zip(data["frame_ids"], data["online_T_CO"]))
    if args.reference.suffix.lower() == ".json":
        reference = {int(row["id"]): rigid_pose(row["T_CO"])
                     for row in json.loads(args.reference.read_text(encoding="utf-8"))["frames"]}
    else:
        reference = load_reference(args.reference, poses)
    shape = (args.analysis_width, args.analysis_width * 3 // 4)
    result = dict(checkpoint=str(args.checkpoint), reference=str(args.reference), analysis_rgb_size=shape,
                  online_rotation_gain=rotation_gain(reference, poses))
    if args.job:
        result["known_pose_correspondences"] = known_pose_correspondence_errors(args.job, args.revision, reference, shape)
    if args.window_probe:
        if not args.job or args.reference.suffix.lower() != ".json":
            parser.error("The window probe requires a synthetic job and true poses.json")
        result["window_probe"] = probe_estimator_from_truth(args.job, args.revision, reference, shape)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
