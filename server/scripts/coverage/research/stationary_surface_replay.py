"""Measure stationary live-pose surface coverage and independently matched depth revisits."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import live_geometry, motion_blur, trusted_registration
from stationary_frontend import flow, load_frames
from stationary_replay import percentile
from scanforge_server.handheld.bundle import Bundle
from scanforge_server.handheld.capture_calibration import CalibrationResolver
from scanforge_server.handheld.coverage import CoverageMap, rigid_pose


def photo_pairs(frames, poses, max_pairs=24):
    ids = list(poses)
    matrices = np.stack([poses[i] for i in ids])
    positions, rotations = matrices[:, :3, 3], matrices[:, :3, :3]
    times = np.array([frames[i]["time"] for i in ids])
    candidates = []
    for i in range(len(ids)-1):
        separation = times[i+1:] - times[i]
        position = np.linalg.norm(positions[i+1:]-positions[i], axis=1)
        choice = np.flatnonzero((separation >= 4) & (position <= .075))
        if not len(choice):
            continue
        angle = Rotation.from_matrix(rotations[i+1+choice] @ rotations[i].T).magnitude()
        good = choice[angle <= np.deg2rad(12)]
        for j in good:
            candidates.append((float(position[j]), i, j+i+1))
    # Limit oversampling almost-identical pairs from a short pause.
    picked, used_time_bins = [], set()
    for _, i, j in sorted(candidates):
        windows = (int(times[i]*2), int(times[j]*2))
        if windows in used_time_bins:
            continue
        used_time_bins.add(windows)
        picked.append((ids[i], ids[j]))
        if len(picked) >= max_pairs:
            break
    return picked


def lifted_normal(frame, uv):
    d = 2.0
    left, right, up, down = (frame.lift(uv + np.array(offset)) for offset in ((-d, 0), (d, 0), (0, -d), (0, d)))
    centre = frame.lift(uv)
    patch_z = np.stack([centre[:, 2], left[:, 2], right[:, 2], up[:, 2], down[:, 2]])
    stable = np.ptp(patch_z, axis=0) <= np.maximum(.009, .02*centre[:, 2])
    dy, dx = down-up, right-left
    normals = np.cross(dy, dx)
    with np.errstate(divide="ignore", invalid="ignore"):
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    normals[~stable] = np.nan
    return normals


def match_revisits(directory, metadata, poses):
    pairs = photo_pairs(metadata, poses)
    wanted = {i for pair in pairs for i in pair}
    frames = {f.id: f for f in load_frames(directory) if f.id in wanted}
    orb = cv2.ORB_create(nfeatures=1000, edgeThreshold=16)
    features = {}
    for i, frame in frames.items():
        points, descriptors = orb.detectAndCompute(frame.gray, None)
        uv = np.array([p.pt for p in points]).reshape(-1, 2)
        features[i] = uv, descriptors
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    stats = {"whole_scene": [], "near_surface": []}
    refine_before, refine_after = [], []
    accepted_refinements = 0
    accepted_pairs = 0
    for a, b in pairs:
        uv_a, da = features[a]
        uv_b, db = features[b]
        if da is None or db is None:
            continue
        forward = matcher.knnMatch(da, db, k=2)
        reverse = {m.queryIdx: m.trainIdx for m in matcher.match(db, da)}
        matches = [(m.queryIdx, m.trainIdx) for pair in forward if len(pair) == 2 for m, n in [pair]
                   if m.distance < 57 and m.distance < .72*n.distance and reverse.get(m.trainIdx) == m.queryIdx]
        if len(matches) < 18:
            continue
        i, j = np.asarray(matches).T
        a_xy, b_xy = uv_a[i], uv_b[j]
        # Reject repeated patches using the two images alone. No pose or depth
        # agreement is used to trim the spatial scatter measured below.
        _, inliers = cv2.findFundamentalMat(a_xy, b_xy, cv2.FM_RANSAC, 1.8, .995)
        if inliers is None or inliers.sum() < 18:
            continue
        keep = inliers.ravel() > 0
        a_xy, b_xy = a_xy[keep], b_xy[keep]
        fa, fb = frames[a], frames[b]
        ids, shifted = flow(fa.gray, fb.gray, a_xy, b_xy)
        agrees = np.linalg.norm(shifted-b_xy[ids], axis=1) <= 3
        a_xy, b_xy = a_xy[ids[agrees]], shifted[agrees]
        if len(a_xy) < 18:
            continue
        a_xyz, b_xyz = fa.lift(a_xy), fb.lift(b_xy)
        n = lifted_normal(fa, a_xy)
        end_normal = lifted_normal(fb, b_xy)
        z_a, z_b = a_xyz[:, 2], b_xyz[:, 2]
        both = (z_a <= 3) & (z_b <= 3) & np.isfinite(n).all(axis=1) & np.isfinite(end_normal).all(axis=1)
        if both.sum() < 12:
            continue
        accepted_pairs += 1
        R, t = poses[a][:3, :3], poses[a][:3, 3]
        Q, o = poses[b][:3, :3], poses[b][:3, 3]
        delta = b_xyz[both] @ Q.T + o - (a_xyz[both] @ R.T + t)
        normals = n[both] @ R.T
        radial = np.linalg.norm(delta, axis=1)
        normal = abs(np.einsum("ij,ij->i", delta, normals))
        scatter = np.c_[radial, normal]
        stats["whole_scene"].extend(scatter.tolist())
        near = (z_a[both] <= .60) & (z_b[both] <= .60)
        stats["near_surface"].extend(scatter[near].tolist())
        if near.sum() >= 12:
            # Diagnose how much coherent local geometry can correct while keeping
            # visual rotation fixed. Evaluate on unseen matches from the same pair.
            local, normals = delta[near], normals[near]
            held = np.arange(len(local)) % 2 == 1
            change = translation_refinement(local[~held])
            if change is not None:
                accepted_refinements += 1
            else:
                change = np.zeros(3)
            refine_before.extend(abs(np.einsum("ij,ij->i", local[held], normals[held])).tolist())
            refine_after.extend(abs(np.einsum("ij,ij->i", local[held]-change, normals[held])).tolist())

    def summarize(values):
        d = np.asarray(values).reshape(-1, 2)
        tangent = np.sqrt(np.maximum(0, d[:, 0]**2-d[:, 1]**2))
        return dict(points=len(d), spatial_p50_m=percentile(d[:, 0], 50), spatial_p90_m=percentile(d[:, 0], 90),
                    tangent_offset_p90_m=percentile(tangent, 90),
                    normal_offset_p90_m=percentile(d[:, 1], 90),
                    share_diverged_across_10mm_layer=float(np.mean(d[:, 1] > .01)) if len(d) else None)

    return dict(candidate_pairs=len(pairs), image_verified_pairs=accepted_pairs, near_depth_cutoff_m=.60,
                association="mutual_ratio_brief_epipolar_and_bidirectional_lk_stable_depth_patches",
                visual_prior_translation_stress=dict(accepted_pairs=accepted_refinements, heldout_samples=len(refine_before),
                    heldout_normal_p90_before_m=percentile(refine_before, 90), heldout_normal_p90_after_m=percentile(refine_after, 90)),
                **{name: summarize(values) for name, values in stats.items()})


def translation_refinement(offsets):
    """Small pair-local RGB-verified adjustment, with a centre prior at the visual pose."""
    shift = np.zeros(3)
    for _ in range(5):
        weights = np.minimum(1, .012/np.maximum(1e-9, np.linalg.norm(offsets-shift, axis=1)))
        shift = (offsets*weights[:, None]).sum(axis=0)/(weights.sum()+3)
    before = np.median(np.linalg.norm(offsets, axis=1))
    after = np.median(np.linalg.norm(offsets-shift, axis=1))
    return shift if np.linalg.norm(shift) <= .02 and after <= .8*before else None


def aligned_support(coverage, poses, reconstruction):
    if reconstruction is None:
        return {"status": "unavailable", "reason": "no reconstruction supplied"}
    import trimesh

    labels_path = reconstruction/"support.npz"
    if not labels_path.is_file():
        return {"status": "unavailable", "reason": "no stereo support labels"}
    with np.load(labels_path, allow_pickle=False) as archive:
        labels = archive["vertex_class"]
    selected = labels == 2
    if not selected.any():
        return {"status": "unavailable", "reason": "no stereo-supported vertices"}
    reference = trusted_registration(reconstruction/"registration.npz")
    ids = list(poses.keys() & reference.keys())
    if len(ids) < 5:
        return {"status": "unavailable", "reason": "not enough shared trusted poses for fixed-scale alignment"}
    a = np.stack([np.linalg.inv(reference[i])[:3, 3] for i in ids])
    b = np.stack([poses[i][:3, 3] for i in ids])
    ac, bc = a-a.mean(0), b-b.mean(0)
    u, _, vh = np.linalg.svd(bc.T @ ac)
    R = u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh
    mesh = trimesh.load(reconstruction/"surface_object.ply", force="mesh", process=False)
    if len(mesh.vertices) != len(labels):
        raise ValueError("Stereo support labels must cover the saved mesh")
    stereo_map = (np.asarray(mesh.vertices)[selected]-a.mean(0)) @ R.T + b.mean(0)
    _, states, _ = coverage.surface()
    observed = coverage.support_counts(stereo_map)
    return dict(status="diagnostic_aligned_stereo_supported_vertices", trusted_alignment_matches=len(ids), points=len(stereo_map),
        association="nearest_surface_layer_in_same_spatial_cell_without_normal_verification",
        states={name: dict(voxels=int((states == i).sum()), with_stereo=int(np.count_nonzero(observed[states == i])))
                for i, name in enumerate(("unknown", "red", "yellow", "green"))})


def run(bundle_path, directory, telemetry, reconstruction, sharp):
    bundle = Bundle.load(bundle_path)
    resolver = CalibrationResolver(bundle)
    meta = json.loads((directory/"frames.json").read_text(encoding="utf-8"))
    metadata = {r["id"]: r for r in meta["frames"]}
    pairs = {r["frame_id"]: r for r in resolver.samples}
    rows = [json.loads(line) for line in telemetry.read_text(encoding="utf-8").splitlines() if line.strip()]
    poses, motion_sources = {}, Counter()
    size = (bundle.rgb_format["width"], bundle.rgb_format["height"])
    coverage = CoverageMap()
    counts = Counter()
    for row in rows:
        fid = row["id"]
        m = metadata[fid]
        source, paired = resolver.rows[fid], pairs[m["depth_id"]]
        if abs(row["time"] - m["time"]) > 1e-6 or abs(paired["t"] - m["depth_time"]) > 1e-6:
            raise ValueError(f"Timestamp mismatch for {fid}")
        inverse = rigid_pose(row.get("T_cam_map"))
        if inverse is None:
            counts["pose_withheld"] += 1
            continue
        pose = np.linalg.inv(inverse)
        poses[fid] = pose
        if not row.get("geometry_available"):
            counts["pose_without_geometry"] += 1
            continue
        pair = dict(paired, dt_ms=(paired["t"]-m["time"])*1000)
        geometry = live_geometry(bundle, source, pair, row, resolver, "world", size)
        if geometry is None or not len(geometry[0]):
            counts["calibrated_geometry_unavailable"] += 1
            continue
        blur, why = motion_blur(source, size[0], False)
        motion_sources[why] += 1
        counts["geometry_integrated"] += 1
        coverage.update(*geometry, pose, tracking_valid=True, sharp_range_m=sharp, motion_blur_px_1920=blur)
    return dict(status="offline_coverage_diagnostic", pose_source="portable_swift_causal", counts=dict(counts),
                grading_focus_range_m=sharp, focus_range_source="explicit_offline_assumption" if sharp else "unknown",
                motion_sources=dict(motion_sources), coverage=coverage.summary(),
                texture_verified_revisits=match_revisits(directory, metadata, poses),
                stereo=aligned_support(coverage, poses, reconstruction))


def revisits_only(directory, telemetry):
    meta = json.loads((directory/"frames.json").read_text(encoding="utf-8"))
    metadata = {r["id"]: r for r in meta["frames"]}
    poses = {}
    for line in telemetry.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        fid = row["id"]
        if abs(row["time"]-metadata[fid]["time"]) > 1e-6:
            raise ValueError(f"Timestamp mismatch for {fid}")
        if (inverse := rigid_pose(row.get("T_cam_map"))) is not None:
            poses[fid] = np.linalg.inv(inverse)
    return match_revisits(directory, metadata, poses)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("export", type=Path)
    p.add_argument("telemetry", type=Path)
    p.add_argument("--reconstruction", type=Path)
    p.add_argument("--focus-range", type=float, nargs=2, metavar=("NEAR", "FAR"))
    p.add_argument("--revisits-only", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.focus_range and not 0 <= args.focus_range[0] < args.focus_range[1]:
        p.error("focus range requires 0 <= near < far in metres")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(21)
    result = (revisits_only(args.export, args.telemetry) if args.revisits_only else
              run(args.bundle, args.export, args.telemetry, args.reconstruction, args.focus_range))
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    print(report, end="")
