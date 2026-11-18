"""Offline surface-map utility checks for online and corrected pose checkpoints."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from proto_obj6 import image_frame, kabsch, lift, rigid_pose, rotation_deg
from scanforge_server.handheld.adapter import CoordinateSpaces
from scanforge_server.handheld.capture_calibration import scaled_K
from scanforge_server.handheld.coverage import CoverageConfig, CoverageMap, STATE_NAMES
from scripts.coverage.replay import visible_samples
from scripts.coverage.segmentation.export_tracker_inputs import UnmaskedTrackerInputs
from scripts.coverage.segmentation.mask_stream import CausalMaskStream
from uncertain_surface_map import SurfaceMapTolerance, UncertainSurfaceMap


def summary(values, multiplier=1.):
    samples = np.asarray(values).ravel() * multiplier
    samples = samples[np.isfinite(samples)]
    if not len(samples):
        return None
    return {"samples": len(samples), "median": float(np.median(samples)), "p90": float(np.quantile(samples, .9))}


def transform(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


def vector_angles(a, b):
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    ratio = np.divide(np.einsum("ij,ij->i", a, b), norm,
                      out=np.full(len(a), np.nan), where=norm > 1e-12)
    return np.rad2deg(np.arccos(np.clip(ratio, -1, 1)))


def read_checkpoint(path, key):
    with np.load(path, allow_pickle=False) as data:
        return {int(i): T for i, raw in zip(data["frame_ids"], data[key]) if (T := rigid_pose(raw)) is not None}


def sample_gauge(known, poses, sample):
    """Fixed rigid estimated-object <- true-object gauge across the clip."""
    targets = np.concatenate([transform(np.linalg.inv(poses[i]) @ T, sample) for i, T in known.items()])
    R, t = kabsch(np.tile(sample, (len(known), 1)), targets)
    gauge = np.eye(4)
    gauge[:3, :3], gauge[:3, 3] = R, t
    return gauge


def states_at(voxel_map, X):
    points, states, _ = voxel_map.surface()
    mapping = dict(zip(map(tuple, voxel_map.voxel_keys(points)), states))
    return np.array([mapping.get(tuple(key), 0) for key in voxel_map.voxel_keys(X)], int)


def synthetic(raw, truth, tracked, count, stride, voxel_m=.01, estimated_angle_deg=25.,
              tangential_association=False, normal_uncertainty_deg=10., view_uncertainty_deg=8., green_support=1,
              reservoir_slots=0):
    pose_rows = json.loads(truth.read_text(encoding="utf-8"))["frames"]
    known = {int(r["id"]): np.asarray(r["T_CO"], float).reshape(4, 4)
             for r in pose_rows if int(r["id"]) in tracked}
    if len(known) < 3:
        raise ValueError("Need three or more matching known poses for surface scoring")
    meta = json.loads((raw / "meta.json").read_text(encoding="utf-8"))
    K = np.asarray(meta["K"], float).reshape(3, 3)
    depth_K = scaled_K(K, meta["rgb_size"], meta["depth_size"])
    mesh = trimesh.load(raw / "object.ply", force="mesh", process=False)
    X, faces = trimesh.sample.sample_surface(mesh, count, seed=4)
    normal = mesh.face_normals[faces]
    gauge = sample_gauge(known, tracked, X[::max(1, len(X) // 1000)])
    first = next(iter(known))
    first_gauge = np.linalg.inv(tracked[first]) @ known[first]
    estimate_to_truth = np.linalg.inv(gauge)
    first_to_truth = np.linalg.inv(first_gauge)
    truth_surface = cKDTree(X)
    reference_map = CoverageMap(CoverageConfig(voxel_m=voxel_m))
    predicted_map = CoverageMap(CoverageConfig(voxel_m=voxel_m, min_angle_deg=estimated_angle_deg))
    if tangential_association:
        reference_map = UncertainSurfaceMap(SurfaceMapTolerance(direction_reservoir_slots=reservoir_slots))
        predicted_map = UncertainSurfaceMap(SurfaceMapTolerance(minimum_support_per_green_direction=green_support,
                                                               direction_reservoir_slots=reservoir_slots))
    surface_identity, surface_nearest, first_surface_identity = [], [], []
    normal_errors, view_errors, surface_add = [], [], []
    processed = 0
    for i in list(known)[::stride]:
        T = known[i]
        observed_z = np.load(raw / "depth" / f"f_{i:06d}.npy", allow_pickle=False)
        labels = cv2.imread(str(raw / "labels" / f"f_{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
        visible = visible_samples(X, T, depth_K, observed_z, labels, K)
        if not len(visible):
            continue
        sample, normals = X[visible], normal[visible]
        cam, n_camera = transform(T, sample), normals @ T[:3, :3].T
        oracle_pose = np.linalg.inv(T)
        estimated = estimate_to_truth @ np.linalg.inv(tracked[i])
        first_based = first_to_truth @ np.linalg.inv(tracked[i])
        associated = transform(estimated, cam)
        pos_error = np.linalg.norm(associated - sample, axis=1)
        surface_identity.append(pos_error)
        surface_add.append(float(np.mean(pos_error)))
        surface_nearest.append(truth_surface.query(associated)[0])
        first_surface_identity.append(np.linalg.norm(transform(first_based, cam) - sample, axis=1))
        normal_errors.append(vector_angles(n_camera @ estimated[:3, :3].T, normals))
        view_errors.append(vector_angles(estimated[:3, 3] - associated, oracle_pose[:3, 3] - sample))
        if tangential_association:
            reference_map.add(sample, normals, oracle_pose[:3, 3])
            predicted_map.add(associated, n_camera @ estimated[:3, :3].T, estimated[:3, 3],
                              normal_uncertainty_deg=normal_uncertainty_deg,
                              view_uncertainty_deg=view_uncertainty_deg)
        else:
            quality = dict(tracking_valid=True, sharp_range_m=(0., 3.), motion_blur_px_1920=0.)
            reference_map.update(cam, n_camera, oracle_pose, **quality)
            predicted_map.update(cam, n_camera, estimated, **quality)
        processed += 1
    actual, proposed = ((reference_map.at(X, normal), predicted_map.at(X, normal)) if tangential_association
                        else (states_at(reference_map, X), states_at(predicted_map, X)))
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (actual, proposed), 1)
    visible = actual > 0
    green = proposed == 3
    return {
        "reference": "synthetic true aligned frames and depth/label visibility",
        "scope": "pose-only ablation; identical surface returns, ideal blur and focus on both paths",
        "poses_matched": len(known), "visible_frames_scored": processed, "true_surface_samples": len(X),
        "gauge": "fixed rigid transform from the estimated object frame to true mesh coordinates, no scale fit",
        "voxel_m": voxel_m, "oracle_min_angle_deg": 25., "estimated_min_angle_deg": estimated_angle_deg,
        "association": "bounded_tangent_and_normal_layer" if tangential_association else "exact_voxel",
        "estimated_angle_uncertainty_deg": view_uncertainty_deg if tangential_association else 0.,
        "estimated_normal_uncertainty_deg": normal_uncertainty_deg if tangential_association else 0.,
        "minimum_support_per_green_direction": green_support,
        "direction_reservoir_slots": reservoir_slots,
        "ambiguous_observations": predicted_map.ambiguous_samples if tangential_association else None,
        "surface_anchors": predicted_map.count if tangential_association else None,
        "fixture_sample_identity_error_mm": summary(np.concatenate(surface_identity), 1000),
        "visible_frame_average_distance_ADD_mm": summary(surface_add, 1000),
        "nearest_true_surface_sample_mm": summary(np.concatenate(surface_nearest), 1000),
        "first_pose_anchored_sample_identity_error_mm": summary(np.concatenate(first_surface_identity), 1000),
        "normal_error_deg": summary(np.concatenate(normal_errors)), "view_direction_error_deg": summary(np.concatenate(view_errors)),
        "state_labels": STATE_NAMES, "state_rows_oracle_columns_estimated": cm.tolist(),
        "exact_state_share_on_oracle_seen_samples": float(np.mean(actual[visible] == proposed[visible])) if visible.any() else None,
        "estimated_unknown_share_on_oracle_seen_samples": float(np.mean(proposed[visible] == 0)) if visible.any() else None,
        "estimated_green_share_unsupported_by_oracle_green": float(np.mean(actual[green] < 3)) if green.any() else None,
        "estimated_green_recall_on_oracle_green": float(np.mean(proposed[actual == 3] == 3)) if (actual == 3).any() else None,
        "estimated_green_share_of_samples": float(green.mean()),
    }


def measured_normals(frame, uv, points):
    offsets = np.array([[-5., 0.], [5., 0.], [0., -5.], [0., 5.]])
    side = lift((uv[:, None] + offsets).reshape(-1, 2), frame["depth"], frame["K"], frame["inv_K"]).reshape(-1, 4, 3)
    normal = np.cross(side[:, 1] - side[:, 0], side[:, 3] - side[:, 2])
    flip = (normal * points).sum(axis=1) > 0
    normal[flip] *= -1
    return normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)


def real_revisits(inputs, masks, spaces_path, learned_matches, learned_report, poses, view_uncertainty_deg=8.):
    source = UnmaskedTrackerInputs(inputs)
    stream = CausalMaskStream(masks)
    spaces = CoordinateSpaces(json.loads(spaces_path.read_text(encoding="utf-8")))

    def mask_grid(fid, size):
        return stream.common_grid(fid, source.by_id[fid].t, spaces, size)

    report = json.loads(learned_report.read_text(encoding="utf-8"))
    pair_lookup = {(r["a"], r["b"]): r for r in report["pairs"]
                   if r["category"] == "revisit" and (r.get("lightglue") or {}).get("T_BA") is not None}
    with np.load(learned_matches, allow_pickle=False) as measurements:
        pair_indices = {tuple(pair): i for i, pair in enumerate(measurements["frame_pairs"])}
        offsets = np.asarray(measurements["offsets"])
        xyz_a, xyz_b = np.asarray(measurements["xy_a"]), np.asarray(measurements["xy_b"])
        shape = tuple(int(v) for v in measurements["image_size"])
    available = {}
    kept, strict, normal, angles, compatible, direction_supported = [], [], [], [], [], []
    details = []
    for (a, b), match in pair_lookup.items():
        if a not in poses or b not in poses or (a, b) not in pair_indices:
            continue
        for fid in (a, b):
            if fid not in available:
                available[fid] = image_frame(source, fid, source.info[fid], Counter(),
                                             mask_grid=mask_grid, analysis_size=shape)
        first, last = available[a], available[b]
        if first is None or last is None or first["depth"] is None or last["depth"] is None:
            continue
        signal = match["lightglue"]
        R = np.asarray(signal["T_BA"], dtype=float)
        i = pair_indices[(a, b)]
        window = slice(offsets[i], offsets[i + 1])
        xy_a, xy_b = xyz_a[window], xyz_b[window]
        A = lift(xy_a, first["depth"], first["K"], first["inv_K"])
        B = lift(xy_b, last["depth"], last["K"], last["inv_K"])
        fit = transform(R, A)
        good = np.isfinite(A).all(axis=1) & np.isfinite(B).all(axis=1) & (np.linalg.norm(B - fit, axis=1) <= .012)
        if good.sum() < 8:
            continue
        A, B = A[good], B[good]
        map_a, map_b = np.linalg.inv(poses[a]), np.linalg.inv(poses[b])
        delta = transform(map_a, A) - transform(map_b, B)
        distance = np.linalg.norm(delta, axis=1)
        kept.extend(distance)
        is_strict = signal["inliers"] >= 24 and signal["median_reprojection_px"] <= .75 and signal["median_axial_error_mm"] <= 5
        if is_strict:
            strict.extend(distance)
        ray_a, ray_b = -A @ map_a[:3, :3].T, -B @ map_b[:3, :3].T
        predicted_separation = vector_angles(ray_a, ray_b)
        learned_separation = vector_angles(-A, -B @ R[:3, :3])
        angles.extend(np.abs(predicted_separation - learned_separation))
        direction_supported.extend((learned_separation >= 25.)[predicted_separation >= 25. + 2 * view_uncertainty_deg])
        n1, n2 = measured_normals(first, xy_a[good], A), measured_normals(last, xy_b[good], B)
        valid_normals = np.isfinite(n1).all(axis=1) & np.isfinite(n2).all(axis=1)
        na, nb = n1[valid_normals] @ map_a[:3, :3].T, n2[valid_normals] @ map_b[:3, :3].T
        discrepancy = vector_angles(na, nb)
        normal.extend(discrepancy)
        signed = np.abs((delta[valid_normals] * na).sum(axis=1))
        tangent = np.sqrt(np.maximum(distance[valid_normals] ** 2 - signed ** 2, 0))
        compatible.extend((signed <= .004) & (tangent <= .013) & (discrepancy <= 25.))
        relative = poses[b] @ map_a
        details.append(dict(source=a, target=b, baseline_s=match["dt_s"], independently_lifted=len(distance),
                            strict_candidate=is_strict, surface_association_error_mm=summary(distance, 1000),
                            learned_relative_rotation_disagreement_deg=rotation_deg(relative[:3, :3] @ R[:3, :3].T)))
    return {"reference": "independent learned feature pairs, verified against masked sensor depth",
            "scope": "candidate revisit consistency; correspondence or depth errors can contribute",
            "verified_learned_revisit_candidates": len(pair_lookup), "evaluated_pairs": len(details),
            "strict_evaluated_pairs": sum(r["strict_candidate"] for r in details),
            "surface_association_mm": summary(kept, 1000),
            "strict_surface_association_mm": summary(strict, 1000), "normal_disagreement_deg": summary(normal),
            "view_separation_error_deg": summary(angles),
            "nonambiguous_tangent_normal_gate_share_of_valid_normals": float(np.mean(compatible)) if len(compatible) else None,
            "tangent_normal_gate_valid_normals": len(compatible),
            "estimated_independent_view_pairs": len(direction_supported),
            "estimated_independent_separation_deg": 25. + 2 * view_uncertainty_deg,
            "estimated_independent_view_support_precision": float(np.mean(direction_supported)) if len(direction_supported) else None,
            "per_revisit": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--pose-key", choices=("online_T_CO", "refined_T_CO", "graph_final_T_CO"), default="online_T_CO")
    parser.add_argument("--raw-synthetic", type=Path)
    parser.add_argument("--true-poses", type=Path)
    parser.add_argument("--real-inputs", type=Path)
    parser.add_argument("--causal-masks", type=Path)
    parser.add_argument("--spaces", type=Path)
    parser.add_argument("--learned-matches", type=Path)
    parser.add_argument("--learned-report", type=Path)
    parser.add_argument("--samples", type=int, default=8000)
    parser.add_argument("--frame-stride", type=int, default=3)
    parser.add_argument("--voxel-size", type=float, default=.01)
    parser.add_argument("--estimated-angle", type=float, default=25.)
    parser.add_argument("--tangential-association", action="store_true")
    parser.add_argument("--normal-uncertainty", type=float, default=10.)
    parser.add_argument("--view-uncertainty", type=float, default=8.)
    parser.add_argument("--green-support", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--direction-reservoir", type=int, choices=(0, 4, 6, 8, 12), default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    poses = read_checkpoint(args.checkpoint, args.pose_key)
    cv2.setNumThreads(1)
    if args.raw_synthetic is not None and args.true_poses is not None:
        result = synthetic(args.raw_synthetic, args.true_poses, poses, args.samples, args.frame_stride,
                           args.voxel_size, args.estimated_angle, args.tangential_association,
                           args.normal_uncertainty, args.view_uncertainty, args.green_support, args.direction_reservoir)
    elif all((args.real_inputs, args.causal_masks, args.spaces, args.learned_matches, args.learned_report)):
        result = real_revisits(args.real_inputs, args.causal_masks, args.spaces, args.learned_matches,
                              args.learned_report, poses, args.view_uncertainty)
    else:
        parser.error("Supply either synthetic truth or real RGB-D, masks, calibration and independent matches")
    report = {"checkpoint": str(args.checkpoint), "pose_key": args.pose_key, **result}
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
