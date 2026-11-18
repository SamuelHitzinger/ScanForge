"""Replay coverage on a bundle or score it on a rendered ground-truth scene.

    python server/scripts/coverage/replay.py bundle RECORDING --out replay.json
    python server/scripts/coverage/replay.py bundle JOB --reconstruction RESULT --target focus
        --focus-range 0.21 0.31 --motion-warning-proxy --out oracle.json
    python server/scripts/coverage/replay.py synthetic RAW --reconstruction RESULT --out truth.json

RESULT is a reconstruction folder containing registration.npz, surface_object.ply and
optionally support.npz. In bundle mode it provides offline SfM poses. A job with published
labels is required for focus replay with SfM poses. In synthetic mode RAW is the rendered
make_fixture_scene.py raw folder (or its packed parent). An explicitly supplied mesh file
must already be in the true object frame, in metres.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scanforge_server.handheld import adapter
from scanforge_server.handheld.bundle import Bundle, BundleError
from scanforge_server.handheld.capture_calibration import CalibrationResolver, RadialLUT, lens_spec, lut_from_spec, rgb_K, scaled_K
from scanforge_server.handheld.coverage import (
    STATE_NAMES, CoverageConfig, CoverageMap, IndependentViews, depth_surface, rigid_pose, view_quality,
)
from scanforge_server.handheld.recon.dataset import Observations
from scanforge_server.tools import ToolError

POSE_TOLERANCE_S = 1e-6


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def mapping(value):
    return value if isinstance(value, dict) else {}


def live_samples(bundle):
    """Associate recorded coverage samples only with the exact RGB frame they describe."""
    coverage = mapping(bundle.manifest.get("coverage"))
    times = sorted((r["t_rgb"], r["id"]) for r in bundle.frames if "seg" in r and "t_rgb" in r)
    timestamps = np.array([t for t, _ in times])
    by_id, duplicates = {}, set()
    recorded = coverage.get("samples")
    if not isinstance(recorded, list):
        return {r["id"]: r for r in bundle.frames if isinstance(r.get("live_pose"), dict)}
    for sample in recorded:
        if not isinstance(sample, dict) or not finite(t := sample.get("rgb_time")):
            continue
        left = int(np.searchsorted(timestamps, t - POSE_TOLERANCE_S))
        right = int(np.searchsorted(timestamps, t + POSE_TOLERANCE_S, side="right"))
        if right - left == 1:
            fid = times[left][1]
            if fid in by_id:
                duplicates.add(fid)
            by_id[fid] = sample
    return {fid: sample for fid, sample in by_id.items() if fid not in duplicates}


def exact_live_pose(sample, rgb_time, coordinate_frame):
    pose = sample.get("live_pose")
    if not isinstance(pose, dict):
        return None
    if (pose.get("tracking") is not True or pose.get("coordinate_frame") != coordinate_frame
            or type(pose.get("component_id")) is not int or pose["component_id"] != 0 or not finite(pose.get("timestamp"))
            or abs(rgb_time - pose["timestamp"]) > POSE_TOLERANCE_S):
        return None
    return rigid_pose(pose.get("camera_to_map"))


def native_object_mask(raw, native_rgb_uv):
    """Evaluate recorded membership in full-frame, unmirrored native RGB coordinates."""
    if not isinstance(raw, dict) or raw.get("width") != 80 or raw.get("height") != 60:
        return None
    rle = raw.get("values_rle")
    if not isinstance(rle, list) or not 0 < len(rle) <= 2 * 80 * 60 or len(rle) % 2:
        return None
    pairs = list(zip(rle[::2], rle[1::2]))
    if (any(type(n) is not int or n < 1 or type(v) is not int or v not in (0, 1) for n, v in pairs)
            or sum(n for n, _ in pairs) != 80 * 60):
        return None
    x, y = np.moveaxis(native_rgb_uv, -1, 0)
    valid = (x >= 0) & (x < 1) & (y >= 0) & (y < 1)
    lengths, values = zip(*pairs)
    mask = np.repeat(np.asarray(values, bool), lengths).reshape(60, 80)
    result = np.zeros(x.shape, dtype=bool)
    result[valid] = mask[(y[valid] * 60).astype(int), (x[valid] * 80).astype(int)]
    return result


def trusted_registration(path):
    with np.load(path, allow_pickle=False) as archive:
        ids, matrices, trusted = (archive[k] for k in ("frame_ids", "T_CO", "trusted"))
        if not len(ids) == len(matrices) == len(trusted) or len(set(ids)) != len(ids):
            raise ValueError("Inconsistent reconstruction registration")
        result = {}
        for fid, value, ok in zip(ids, matrices, trusted):
            if ok and (pose := rigid_pose(value)) is not None:
                result[int(fid)] = pose
        return result


def focus_range(manifest, override):
    if override is not None:
        near, far = override
        if not (finite(near) and finite(far) and 0 <= near < far):
            raise ValueError("--focus-range requires 0 <= NEAR < FAR in metres")
        return (near, far), "explicit_offline_assumption"
    saved = focus_metadata(manifest).get("sharp_range_m")
    parsed = read_sharp_range(saved)
    return (parsed, "recorded_locked_focus") if parsed is not None else (None, "unknown")


def read_sharp_range(saved):
    if isinstance(saved, list) and len(saved) == 2:
        near, far = saved
        if finite(near) and near >= 0 and (far is None or finite(far) and far > near):
            return near, far if far is not None else np.finfo(float).max
    return None


def focus_metadata(manifest):
    return mapping(mapping(mapping(manifest.get("capture_settings")).get("auto_setup")).get("focus"))


def motion_blur(row, width, use_warning_proxy):
    if row.get("warning_moving_too_fast") is True:
        return math.inf, "recorded_motion_warning"
    blur = row.get("roi_predicted_blur_px")
    if finite(blur) and blur >= 0:
        return blur * (1920.0 / width), "recorded_roi_predicted_blur"
    if use_warning_proxy and row.get("warning_moving_too_fast") is False:
        return 0.0, "explicit_legacy_warning_proxy"
    return None, "unknown"


def paired_live_depth(row, sample, depth_samples, depth_times):
    """Use the logged input sample, or the RGB callback's own depth for older logs."""
    rgb_time = row["t_rgb"]
    if "depth_time" not in sample:
        if not finite(t := row.get("t_depth")) or "chunk" not in row:
            return None
        return {"t": t, "dt_ms": (t - rgb_time) * 1000, "chunk": row["chunk"],
                "chunk_frame": row["chunk_frame"], "frame_id": row["id"]}
    if not finite(t := sample["depth_time"]):
        return None
    left = int(np.searchsorted(depth_times, t - POSE_TOLERANCE_S))
    right = int(np.searchsorted(depth_times, t + POSE_TOLERANCE_S, side="right"))
    if right - left != 1:
        return None
    return {**depth_samples[left], "dt_ms": (depth_times[left] - rgb_time) * 1000}


def live_calibration_eligible(row, depth_row, shape):
    """Match SurfaceCoverageDepth's input contract; offline oracle mode stays separate.

    The generic ingest resolver supports older and broader metadata. A successful live
    replay must not quietly accept an input that the actual phone worker would reject.
    """
    h, w = shape
    cal = mapping(depth_row.get("depth_cal"))
    if (not 3 <= w <= 4096 or not 3 <= h <= 4096
            or cal.get("version") != 2 or cal.get("source") != "AVCameraCalibrationData"
            or cal.get("registered_to_rgb") is not True or cal.get("depth_to_rgb_kind") != "already_registered"
            or cal.get("depth_to_rgb_direction") != "depth_to_rgb" or cal.get("depth_to_rgb_units") != "m"
            or cal.get("pixel_origin") != "top_left_pixel_corner" or row.get("K_pixel_origin") != "top_left_pixel_corner"):
        return False
    try:
        ref = np.asarray(row.get("K_ref"), float)
        depth_ref = np.asarray(cal.get("depth_intrinsics_reference"), float)
        lens_ref = np.asarray(cal.get("intrinsics_reference"), float)
        centre = np.asarray(cal.get("distortion_center"), float)
        transform = np.asarray(cal.get("depth_to_rgb"), float)
        if (ref.shape != (2,) or not np.isfinite(ref).all() or not ((ref >= 3) & (ref <= 16384)).all()
                or not (ref == np.floor(ref)).all()
                or depth_ref.shape != (2,) or not np.isfinite(depth_ref).all() or not (depth_ref > 0).all()
                or lens_ref.shape != (2,) or not np.isfinite(lens_ref).all() or not (lens_ref > 0).all()
                or centre.shape != (2,) or not np.isfinite(centre).all()
                or transform.shape != (16,) or not np.isfinite(transform).all()
                or not np.all(np.abs(transform - np.eye(4).ravel()) < 1e-8)):
            return False
        if any(abs((a[0] / a[1]) / (b[0] / b[1]) - 1) >= .01
               for a, b in (((w, h), depth_ref), ((w, h), lens_ref), (ref, lens_ref))):
            return False
        scaled_K(row.get("K"), ref, ref, "top_left_pixel_corner")
        scaled_K(cal.get("depth_intrinsics"), depth_ref, (w, h), "top_left_pixel_corner")
        lut = np.array([0., 0.]) if cal.get("rectified") is True else np.asarray(cal.get("distortion_lut"), float)
        if lut.ndim != 1 or not 2 <= len(lut) <= 2048 or not np.isfinite(lut).all() or not (1 + lut > 0).all():
            return False
        RadialLUT(lut, centre, lens_ref, "top_left_pixel_corner")
    except (TypeError, ValueError, ToolError):
        return False
    return True


def live_geometry(bundle, row, pair, sample, resolver, target, rgb_size):
    """Recreate the phone's native depth sample grid without resampling the depth image."""
    if abs(pair["dt_ms"]) > 25:
        return None
    fmt = bundle.depth_format or {}
    if fmt.get("registered_to_rgb") is not True or fmt.get("type") != "z" or fmt.get("units") != "m":
        return None
    z = bundle.depth(pair)
    if z is None:
        return None
    if bundle.orientation["mirrored"]:
        z = np.fliplr(z)
    h, w = z.shape
    if not live_calibration_eligible(row, resolver.rows[pair["frame_id"]], (h, w)):
        return None
    depth_cal = resolver.depth(resolver.rows[pair["frame_id"]], (w, h))
    kd, cal = depth_cal["K"], depth_cal["calibration"]
    lens = lens_spec(cal, (w, h))
    if not depth_cal["inline"] or lens["state"] == "unavailable":
        return None
    lut = lut_from_spec(lens)
    y, x = np.indices(z.shape)
    pixels = np.c_[x.ravel(), y.ravel()]
    rect = lut.map_grid(pixels, (w, h), inverse=True) if lut is not None else pixels
    rays = np.c_[rect, np.ones(len(rect))] @ np.linalg.inv(kd).T
    native = rays @ rgb_K(row, resolver.first_calibration, rgb_size).T
    uv = native[:, :2]
    if lut is not None:
        uv = lut.map_grid(uv, rgb_size)
    uv = (uv + .5) / rgb_size
    mask = (np.abs(rays[:, :2]) < 4).all(axis=1) & ((uv >= 0) & (uv < 1)).all(axis=1)
    if target == "focus":
        membership = native_object_mask(sample.get("object_mask"), uv)
        if membership is None:
            return None
        mask &= membership
    return depth_surface(z, kd, mask=mask.reshape(z.shape), grid_size=(80, 60), ray_grid=rays.reshape(h, w, 3))


def stereo_density(coverage, reconstruction, fused_points=None):
    """Compare only points explicitly known to have stereo support."""
    if fused_points is not None:
        points = np.asarray(trimesh.load(fused_points, process=False).vertices)
        source = "supplied_stereo_fused_points"
    else:
        source = "stereo_supported_reconstruction_vertices"
        support = reconstruction / "support.npz"
        if not support.is_file():
            return {"status": "unavailable", "reason": "no stereo support labels"}
        mesh = trimesh.load(reconstruction / "surface_object.ply", force="mesh", process=False)
        with np.load(support, allow_pickle=False) as archive:
            labels = archive["vertex_class"]
        if labels.shape != (len(mesh.vertices),):
            raise ValueError("Stereo support labels do not match reconstruction vertices")
        points = np.asarray(mesh.vertices)[labels == 2]
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return {"status": "unavailable", "reason": "no stereo-supported points", "source": source}
    _, states, _ = coverage.surface()
    density = coverage.support_counts(points)
    by_state = {}
    for state, name in enumerate(STATE_NAMES):
        values = density[states == state]
        by_state[name] = {"voxels": len(values),
                          "points_per_voxel_mean": float(values.mean()) if len(values) else None,
                          "points_per_voxel_median": float(np.median(values)) if len(values) else None,
                          "voxel_share_with_stereo_support": float((values > 0).mean()) if len(values) else None}
    return {"status": "measured", "source": source, "points": len(points), "by_state": by_state,
            "association": "nearest_surface_layer_in_same_spatial_cell_without_normal_verification"}


def bundle_report(args):
    job = args.job or args.recording
    bundle = Bundle.load(args.recording if args.recording.is_dir() else args.recording.parent)
    oracle = args.reconstruction is not None
    metadata = mapping(bundle.manifest.get("coverage"))
    in_hand = bundle.manifest.get("workflow") == "in_hand" or metadata.get("mode") == "object"
    target = args.target or ("focus" if in_hand else "world")
    if in_hand and target != "focus":
        raise ValueError("In-hand replay needs a focus mask for each processed frame")
    if args.stereo_points and not oracle:
        raise ValueError("Stereo point density needs a reconstruction registration in the shared metric gauge")
    coverage_source = "offline_sfm_oracle" if oracle else "recorded_live_tracking"
    result = {"recording": str(bundle.root), "pose_source": coverage_source,
              "causal_pose_input": not oracle, "target": target, "device_validated": False}
    poses = trusted_registration(args.reconstruction / "registration.npz") if oracle else live_samples(bundle)
    if not poses:
        reason = "no trusted SfM poses" if oracle else metadata.get("disabled_reason") or "no recorded live pose samples"
        return {**result, "status": "unavailable", "reason": reason}
    observations = None
    if oracle and target == "focus":
        report = args.reconstruction / "report.json"
        revision = read_json(report).get("dataset_revision") if report.is_file() else None
        observations = Observations.open(job, revision)
    sharp, focus_source = focus_range(bundle.manifest, args.focus_range)
    focus = focus_metadata(bundle.manifest)
    focus_distance = focus.get("focus_distance_m")
    voxel = metadata.get("voxel_m")
    default_voxel = 0.04 if finite(focus_distance) and focus_distance > 0.6 else 0.01
    config = CoverageConfig(voxel_m=args.voxel_m if args.voxel_m is not None else (
        voxel if finite(voxel) and voxel > 0 else default_voxel))
    coverage = CoverageMap(config)
    stats, blur_sources, seen_depth = Counter(), Counter(), set()
    resolver = CalibrationResolver(bundle)
    depth_times = np.array([s["t"] for s in resolver.samples])
    fmt = bundle.rgb_format or {}
    rgb_size = (fmt.get("width"), fmt.get("height"))
    if None in rgb_size:
        raise ValueError("Recording needs calibrated RGB dimensions")
    width = rgb_size[0]
    if oracle:
        camera, spaces = adapter.build_camera(bundle)
        bundle._capture_calibration_resolver = resolver
        coordinate_spaces = adapter.CoordinateSpaces(spaces)
    scan = [(p["t0"], p["t1"]) for p in bundle.phases if p["name"] == "scan"]
    rows = [r for r in bundle.frames if "seg" in r and "t_rgb" in r
            and (not scan or any(a <= r["t_rgb"] < b for a, b in scan))]
    coordinate_frame = "object" if target == "focus" else "world"
    last_time = -math.inf
    for i, row in enumerate(rows):
        fid, t = row["id"], row["t_rgb"]
        if fid not in poses:
            stats["no_pose_sample"] += 1
            continue
        if i % args.frame_stride:
            continue
        if t <= last_time:
            stats["non_increasing_rgb_time"] += 1
            continue
        last_time = t
        sample = poses[fid]
        pose = np.linalg.inv(sample) if oracle else exact_live_pose(sample, t, coordinate_frame)
        if pose is None:
            stats["uncertain_or_unmatched_pose"] += 1
            continue
        stats["usable_pose"] += 1
        pair = resolver.depth_for_rgb(row) if oracle else paired_live_depth(row, sample, resolver.samples, depth_times)
        if pair is None:
            stats["no_timestamp_matched_depth"] += 1
            continue
        key = pair["chunk"], pair["chunk_frame"]
        if key in seen_depth:
            stats["depth_sample_already_used"] += 1
            continue
        if oracle:
            depth = adapter.adapt_depth(bundle, row, pair, camera, coordinate_spaces)
            if depth is None:
                stats["unavailable_depth"] += 1
                continue
            mask = None
            if observations is not None:
                frame = observations.by_id.get(fid)
                if frame is None or not frame.has_labels or not frame.confident:
                    stats["no_focus_mask"] += 1
                    continue
                if not np.allclose(observations.K_for(depth["depth"].shape[::-1]), depth["K"], atol=1e-4):
                    raise ValueError("Published focus masks and replay depth use different camera models")
                mask = observations.labels(fid, depth["depth"].shape[::-1]) == 1
            points, normals = depth_surface(depth["depth"], depth["K"], mask=mask, stride=args.depth_stride)
        else:
            geometry = live_geometry(bundle, row, pair, sample, resolver, target, np.array(rgb_size))
            if geometry is None:
                stats["unavailable_calibrated_depth_or_mask"] += 1
                continue
            points, normals = geometry
        seen_depth.add(key)
        blur, source = motion_blur(row, width, args.motion_warning_proxy)
        frame_sharp = sharp
        if not oracle:
            if sample.get("observation_eligible") is False:
                blur, source = None, "recorded_live_quality_gate_rejected"
            elif finite(value := sample.get("predicted_blur_px_1920")) and value >= 0:
                blur, source = value, "recorded_live_predicted_blur"
            if args.focus_range is None and "sharp_range_m" in sample:
                frame_sharp = read_sharp_range(sample["sharp_range_m"])
                if frame_sharp is not None:
                    focus_source = "recorded_per_sample_locked_focus"
        blur_sources[source] += 1
        coverage.update(points, normals, pose, tracking_valid=True,
                        sharp_range_m=frame_sharp, motion_blur_px_1920=blur)
    result.update(status="estimated" if coverage.frames_with_quality else "unavailable",
                  reason=None if coverage.frames_with_quality else "no usable surface observations passed pose, mask, motion and focus gates",
                  phase_scope="scan" if scan else "all_stored_rgb_no_scan_phase",
                  rgb_frames_considered=len(rows), frames=dict(stats), config=asdict(config),
                  focus_source=focus_source, motion_sources=dict(blur_sources), coverage=coverage.summary(),
                  depth_source="offline_timestamp_associated_depth" if oracle else "logged_or_same_callback_depth")
    if oracle:
        result["stereo_support"] = stereo_density(coverage, args.reconstruction, args.stereo_points)
    return result


def project(points, T_CO, K):
    cam = points @ T_CO[:3, :3].T + T_CO[:3, 3]
    uvz = cam @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvz[:, :2] / uvz[:, 2:3]
    return uv, cam[:, 2]


def visible_samples(points, T_CO, K, z_image, labels, rgb_K):
    """GT surface points with a first-hit depth and target label in this frame."""
    uv, z = project(points, T_CO, K)
    h, w = z_image.shape
    inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
    ids = np.flatnonzero(inside)
    x, y = np.floor(uv[ids].T + 0.5).astype(int)
    observed = z_image[y, x]
    # Subpixel differences between ground-truth surface samples and the nearest
    # depth pixel grow with depth and surface tilt. Check the categorical label too.
    tolerance = np.clip(2 * z[ids] / min(K[0, 0], K[1, 1]), 0.0015, 0.01)
    ids = ids[(observed > 0) & (np.abs(observed - z[ids]) <= tolerance)]
    uv_lab, _ = project(points[ids], T_CO, rgb_K)
    x, y = np.floor(uv_lab.T + 0.5).astype(int)
    h, w = labels.shape
    inside_lab = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return ids[inside_lab][labels[y[inside_lab], x[inside_lab]] == 1]


def completeness(states, distances):
    by_state = {}
    for state, name in enumerate(STATE_NAMES):
        select = states == state
        d = distances[select] if distances is not None else None
        by_state[name] = {"samples": int(select.sum()), "true_surface_share": float(select.mean()),
                          "within_1mm": float((d <= 0.001).mean()) if d is not None and len(d) else None,
                          "within_2mm": float((d <= 0.002).mean()) if d is not None and len(d) else None}
    comparisons = {}
    for key in ("within_1mm", "within_2mm"):
        red, yellow, green = (by_state[name][key] for name in STATE_NAMES[1:])
        comparisons[key] = {"monotonic": red <= yellow <= green if None not in (red, yellow, green) else None,
                            "green_minus_red": green - red if red is not None and green is not None else None}
    return by_state, comparisons


def synthetic_report(args):
    raw = args.raw / "raw" if (args.raw / "raw" / "meta.json").is_file() else args.raw
    meta = read_json(raw / "meta.json")
    poses = {row["id"]: rigid_pose(row["T_CO"]) for row in read_json(raw / "poses.json")["frames"]}
    mesh = trimesh.load(raw / "object.ply", force="mesh", process=False)
    points, faces = trimesh.sample.sample_surface(mesh, args.samples, seed=0)
    normals = mesh.face_normals[faces]
    config = CoverageConfig(min_angle_deg=args.min_angle_deg, max_incidence_deg=args.max_incidence_deg)
    history = IndependentViews(len(points), config)
    rgb_K = np.asarray(meta["K"], dtype=float).reshape(3, 3)
    K = scaled_K(rgb_K, meta["rgb_size"], meta["depth_size"])
    shutter = args.shutter_s
    if shutter is None:
        shutter = (meta.get("render") or {}).get("motion_blur_shutter_s")
    if shutter is not None and (not finite(shutter) or shutter < 0):
        raise ValueError("Shutter must be a finite nonnegative duration")
    scan = [(p["t0"], p["t1"]) for p in meta.get("phases", []) if p["name"] == "scan"]
    rows = meta["frames"]
    observed_frames, frames_with_quality = 0, 0
    for i, row in enumerate(rows):
        fid = row["id"]
        if (i % args.frame_stride or (scan and not any(a <= row["t"] < b for a, b in scan))
                or (T := poses.get(fid)) is None):
            continue
        lab = cv2.imread(str(raw / "labels" / f"f_{fid:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if lab is None:
            raise ValueError(f"Missing rendered labels for frame {fid}")
        z = np.load(raw / "depth" / f"f_{fid:06d}.npy", allow_pickle=False)
        ids = visible_samples(points, T, K, z, lab, rgb_K)
        observed_frames += 1
        blur = None
        if shutter == 0:
            blur = 0.0
        elif shutter is not None and i and (prev := poses.get(rows[i - 1]["id"])) is not None:
            dt = row["t"] - rows[i - 1]["t"]
            if dt > 0:
                current_uv, _ = project(points[ids], T, rgb_K)
                previous_uv, previous_z = project(points[ids], prev, rgb_K)
                blur = np.where(previous_z > 0, np.linalg.norm(current_uv - previous_uv, axis=1)
                                * (shutter / dt) * (1920.0 / meta["rgb_size"][0]), np.inf)
        R = T[:3, :3]
        eye = -R.T @ T[:3, 3]
        good = view_quality(points[ids], normals[ids], eye, R[2], config,
                            sharp_range_m=(0.0, config.max_depth_m), motion_blur_px_1920=blur)
        if good.any():
            ids = ids[good]
            history.add(ids, points[ids], eye)
            frames_with_quality += 1
    distances, alignment = None, None
    if recon := args.reconstruction:
        from scanforge_server.handheld.recon.gt_eval import apply, distance_to_mesh, pose_gauge

        if recon.is_dir():
            est = trusted_registration(recon / "registration.npz")
            truth = {i: pose for i, pose in poses.items() if pose is not None}
            T_true_est, free_scale, matched = pose_gauge(est, truth, model_points=points[::max(1, len(points) // 1000)])
            alignment = {"method": "rigid_camera_pose_alignment", "corresponding_views": len(matched),
                         "free_scale_diagnostic": free_scale}
            path = recon / "surface_object.ply"
        else:
            T_true_est, path = np.eye(4), recon
            alignment = {"method": "supplied_mesh_declared_in_true_object_frame"}
        reconstructed = trimesh.load(path, force="mesh", process=False)
        distances = distance_to_mesh(points, apply(T_true_est, reconstructed.vertices), reconstructed.faces)
    by_state, comparisons = completeness(history.state, distances)
    return {"raw": str(raw), "pose_source": "offline_synthetic_truth_oracle", "causal_pose_input": False,
            "geometry_source": "area_uniform_true_mesh_samples_with_rendered_depth_label_visibility",
            "observed_frames": observed_frames, "frames_with_quality": frames_with_quality,
            "status": "estimated" if frames_with_quality else "unavailable",
            "shutter_s": shutter, "focus_source": "synthetic_pinhole_no_defocus",
            "motion_source": "successive_true_projections_times_render_shutter" if shutter is not None else "unknown",
            "reconstruction_alignment": alignment, "config": asdict(config),
            "by_state": by_state, "completeness_comparison": comparisons}


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = parser.add_subparsers(dest="mode", required=True)
    bundle = modes.add_parser("bundle", help="recorded live poses or offline SfM oracle")
    bundle.add_argument("recording", type=Path)
    bundle.add_argument("--job", type=Path, help="job with published focus masks for offline SfM oracle")
    bundle.add_argument("--target", choices=("world", "focus"))
    bundle.add_argument("--stereo-points", type=Path, help="stereo-only cloud in the registration's metric frame")
    bundle.add_argument("--focus-range", nargs=2, type=float, metavar=("NEAR_M", "FAR_M"))
    bundle.add_argument("--motion-warning-proxy", action="store_true",
                        help="accept a recorded false motion warning as a weaker gate when blur measurement is missing")
    bundle.add_argument("--depth-stride", type=positive_int, default=4, help="pixel stride for offline SfM replay")
    bundle.add_argument("--voxel-m", type=float)
    synthetic = modes.add_parser("synthetic", help="known geometry and truth poses, offline oracle")
    synthetic.add_argument("raw", type=Path)
    synthetic.add_argument("--samples", type=positive_int, default=50_000)
    synthetic.add_argument("--shutter-s", type=float, help="render shutter override where metadata is unavailable")
    synthetic.add_argument("--min-angle-deg", type=float, default=25.0)
    synthetic.add_argument("--max-incidence-deg", type=float, default=70.0)
    for mode in (bundle, synthetic):
        mode.add_argument("--frame-stride", type=positive_int, default=1)
        mode.add_argument("--reconstruction", type=Path)
        mode.add_argument("--out", type=Path, help="write JSON to this path instead of stdout")
    args = parser.parse_args(argv)
    try:
        report = bundle_report(args) if args.mode == "bundle" else synthetic_report(args)
    except (BundleError, ToolError, OSError, ValueError) as error:
        parser.error(str(error))
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
