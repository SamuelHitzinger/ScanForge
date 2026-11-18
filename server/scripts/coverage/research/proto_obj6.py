"""CPU-only in-hand feasibility replay on prepared common-camera pixels.

The pose estimator uses current and earlier prepared frames. Prepared masks
and calibration are offline products that can depend on future measurements.
The SfM reference is opened only after the replay is over.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import proto
from proto_obj import kabsch
from scanforge_server.handheld.bundle import Bundle
from scanforge_server.handheld.coverage import depth_surface, rigid_pose
from scanforge_server.handheld.recon.dataset import Observations


TRACK_SIZE = (640, 480)
MAX_BRIDGE_S = 0.4
INLIER_M = 0.006
LK = dict(winSize=(21, 21), maxLevel=3)


def rotation_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def lift(pixels, depth, K_depth, inverse_rgb):
    """Lift feature rays with bilinear inverse depth from four object-only pixels."""
    if depth is None:
        return np.full((len(pixels), 3), np.nan)
    rays = np.c_[pixels, np.ones(len(pixels))] @ inverse_rgb.T
    px = (rays @ K_depth.T)[:, :2]
    x, y = np.floor(px).astype(int).T
    h, w = depth.shape
    ids = np.flatnonzero((x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1))
    x, y = x[ids], y[ids]
    z = np.stack([depth[y, x], depth[y, x + 1], depth[y + 1, x], depth[y + 1, x + 1]], axis=1)
    ok = (z > 0.10).all(axis=1) & (z < 0.60).all(axis=1) & (np.ptp(z, axis=1) <= 0.012)
    dx, dy = (px[ids[ok]] - np.c_[x[ok], y[ok]]).T
    weights = np.stack([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy], axis=1)
    axial = 1 / np.sum(weights / z[ok], axis=1)
    result = np.full((len(pixels), 3), np.nan)
    result[ids[ok]] = rays[ids[ok]] * axial[:, None]
    return result


def image_frame(obs, fid, info, mask_stats, *, mask_grid=None, analysis_size=TRACK_SIZE):
    bgr, input_K = obs.image(fid, prefer="tracking")
    original_size = bgr.shape[1::-1]
    if any(requested > stored for requested, stored in zip(analysis_size, original_size)):
        raise ValueError(f"Analysis size {analysis_size} exceeds the delivered RGB artifact {original_size} on {fid}")
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), analysis_size, interpolation=cv2.INTER_AREA)
    labels = (obs.labels(fid, analysis_size) == 1) if mask_grid is None else mask_grid(fid, analysis_size)
    if labels is None:
        return None
    inverse_K = np.linalg.inv(obs.K_for(analysis_size))
    if not np.allclose(input_K, obs.K_for(original_size), atol=1e-8):
        raise ValueError(f"RGB intrinsic mismatch on {fid}")
    path = obs.by_id[fid].depth
    if path is None:
        mask_stats["rgb_only_frames"] += 1
        return dict(id=fid, time=obs.by_id[fid].t, image=gray, mask=labels, depth=None, K=None, inv_K=inverse_K,
                    xy=np.empty((0, 2), np.float32), xyz=np.empty((0, 3)))
    with np.load(path, allow_pickle=False) as archive:
        raw_z, K_depth, source = archive["depth"], archive["K"], archive["source_xy"]
        provenance = json.loads(str(archive["provenance"]))
        dt = float(archive["dt_ms"])
    if abs(dt) > 16.7 or info["depth_association"]["frame_id"] != provenance["frame_id"]:
        raise ValueError(f"Unmatched prepared depth on {fid}")
    if not np.allclose(K_depth, obs.K_for(raw_z.shape[::-1]), atol=1e-8):
        raise ValueError(f"Depth intrinsic mismatch on {fid}")
    mask_stats["depth_" + provenance["depth_K_source"]] += 1
    mask_stats["depth_exact_reported_timestamp"] += abs(dt) <= 1e-6
    native_mask = (obs.labels(fid, raw_z.shape[::-1]) == 1) if mask_grid is None else mask_grid(fid, raw_z.shape[::-1])
    if native_mask is None:
        return None
    mask_depth = native_mask & (raw_z > 0)
    z = np.where(mask_depth, raw_z, np.nan)
    # Quantify why old prototypes could not index prepared pixel_xy_depth into raw z.
    y, x = np.nonzero(mask_depth)
    h, w = z.shape
    uv = source[y, x]
    available = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    native_members = np.zeros_like(mask_depth)
    native_members[uv[available, 1], uv[available, 0]] = True
    mask_stats["prepared_object_points"] += len(uv)
    mask_stats["native_pixels_different"] += int((uv[available] != np.c_[x, y][available]).any(axis=1).sum())
    mask_stats["mask_intersection_px"] += int((native_members & mask_depth).sum())
    mask_stats["mask_union_px"] += int((native_members | mask_depth).sum())
    corners = cv2.goodFeaturesToTrack(gray, 350, 0.002, 4,
                                     mask=cv2.erode(labels.astype(np.uint8), np.ones((5, 5), np.uint8)))
    xy = corners.reshape(-1, 2) if corners is not None else np.empty((0, 2), np.float32)
    xyz = lift(xy, z, K_depth, inverse_K)
    keep = np.isfinite(xyz).all(axis=1)
    return dict(id=fid, time=obs.by_id[fid].t, image=gray, mask=labels, depth=z, K=K_depth, inv_K=inverse_K,
                xy=xy[keep], xyz=xyz[keep])


def fit_step(previous, current, rng):
    """Current-camera <- previous-camera from fresh two-frame metric tracks."""
    a = previous["xy"]
    if len(a) < 8:
        return None, dict(reason="few_previous_lifted_corners", correspondences=0)
    b, fwd, _ = cv2.calcOpticalFlowPyrLK(previous["image"], current["image"], a, None, **LK)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(current["image"], previous["image"], b, None, **LK)
    use = (fwd.ravel() == 1) & (rev.ravel() == 1) & (np.linalg.norm(back - a, axis=1) < 1)
    B = lift(b[use], current["depth"], current["K"], current["inv_K"])
    keep = np.isfinite(B).all(axis=1)
    A, B = previous["xyz"][use][keep], B[keep]
    diagnostics = dict(correspondences=len(A))
    if len(A) < 8:
        return None, dict(diagnostics, reason="few_double_lifted_tracks")
    best = np.zeros(len(A), bool)
    for _ in range(96):
        ids = rng.choice(len(A), 3, replace=False)
        triangle = A[ids]
        cross = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        if cross @ cross < 1e-10:
            continue
        R, t = kabsch(triangle, B[ids])
        inliers = np.linalg.norm(A @ R.T + t - B, axis=1) <= INLIER_M
        if inliers.sum() > best.sum():
            best = inliers
    diagnostics["inliers"] = int(best.sum())
    if best.sum() < 8 or best.mean() < .45:
        return None, dict(diagnostics, reason="weak_rigid_consensus")
    support = A[best]
    spread = np.linalg.svd(support - support.mean(axis=0), compute_uv=False) / np.sqrt(len(support))
    if spread[1] < .004:
        return None, dict(diagnostics, reason="narrow_3d_support")
    R, t = kabsch(support, B[best])
    error = np.linalg.norm(A @ R.T + t - B, axis=1)
    diagnostics["inlier_error_mm"] = 1000 * float(np.median(error[best]))
    if rotation_deg(R) > 30 or np.median(np.linalg.norm(support @ R.T + t - support, axis=1)) > .07:
        return None, dict(diagnostics, reason="implausible_interframe_motion")
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M, dict(diagnostics, reason="accepted")


def model_pose(surface, predicted, model):
    points, normals = surface
    if len(points) < 60 or model.tree is None:
        return predicted, False
    inverse = np.linalg.inv(predicted)
    R, t, fit = proto.icp(model, points, normals, inverse[:3, :3], inverse[:3, 3], True, iters=5, max_d=.012)
    if (fit.get("ok") and fit["inl"] >= .6 and fit["cond"] >= 1e-5 and fit["rms"] <= .005
            and rotation_deg(R @ inverse[:3, :3].T) <= 3 and np.linalg.norm(t - inverse[:3, 3]) <= .008):
        corrected = np.eye(4)
        corrected[:3, :3], corrected[:3, 3] = R, t
        return np.linalg.inv(corrected), True
    return predicted, False


def score_pose(reference, estimates, frame_times, scan_limits):
    common = sorted(set(estimates) & set(reference))
    times = [frame_times[i] for i in common]
    started, ended = scan_limits
    out = dict(matched=len(common), first_match_s=times[0]-started if common else None,
               last_match_s=times[-1]-started if common else None)
    if len(common) < 5:
        return out
    A = np.stack([np.linalg.inv(estimates[i]) for i in common])
    B = np.stack([np.linalg.inv(reference[i]) for i in common])
    pred, gt = A[:, :3, 3], B[:, :3, 3]
    R, t = kabsch(pred, gt)
    e = np.linalg.norm(pred @ R.T + t - gt, axis=1)
    rot = [rotation_deg((R @ a[:3, :3]).T @ b[:3, :3]) for a, b in zip(A, B)]
    # Anchor SE(3) at the first match. Endpoint drift remains visible instead
    # of being spread across the clip by a full-trajectory best fit.
    T0 = B[0] @ np.linalg.inv(A[0])
    T = T0 @ A
    d = np.linalg.norm(T[:, :3, 3] - gt, axis=1)
    a = [rotation_deg(p[:3, :3].T @ q[:3, :3]) for p, q in zip(T, B)]
    out.update(ate_rms_cm=float(np.sqrt(np.mean(e ** 2))*100), ate_p90_cm=float(np.percentile(e, 90)*100),
               rot_median_deg=float(np.median(rot)), rot_p90_deg=float(np.percentile(rot, 90)),
               first_pose_anchor_drift_cm=float(d[-1]*100), first_pose_anchor_drift_deg=a[-1],
               scan_quartile_matches=np.histogram(times, bins=np.linspace(started, ended, 5))[0].tolist())
    return out


def score_steps(reference, steps):
    es, rs = [], []
    for (p, q), pose in steps.items():
        if p in reference and q in reference:
            ref = reference[q] @ np.linalg.inv(reference[p])
            es.append(float(np.linalg.norm(ref[:3, 3] - pose[:3, 3])*100))
            rs.append(rotation_deg(ref[:3, :3].T @ pose[:3, :3]))
    return dict(matched=len(es), translation_median_cm=float(np.median(es)) if es else None,
                translation_p90_cm=float(np.percentile(es, 90)) if es else None,
                rotation_median_deg=float(np.median(rs)) if rs else None,
                rotation_p90_deg=float(np.percentile(rs, 90)) if rs else None)


def score_reference_intervals(reference, estimates, frame_times):
    common = sorted(set(reference) & set(estimates))
    pairs = list(zip(common, common[1:]))
    steps = {(a, b): estimates[b] @ np.linalg.inv(estimates[a]) for a, b in pairs}
    result = score_steps(reference, steps)
    result["median_interval_s"] = float(np.median([frame_times[b]-frame_times[a] for a, b in pairs])) if pairs else None
    return result


def replay_inputs(job, revision):
    bundle = Bundle.load(job / "bundle")
    obs = Observations.open(job, revision)
    scan = next(p for p in bundle.phases if p["name"] == "scan")
    limits = scan["t0"], scan["t1"]
    scan_rows = {r["id"]: r for r in bundle.frames if limits[0] <= r.get("t_rgb", -1) < limits[1]}
    entries = {r["id"]: r for r in obs.manifest["frames"]}
    # Same eligible source rows as v4/v5 before their every-other-row stride.
    available = [f for f in obs.frames if f.id in scan_rows and "chunk" in scan_rows[f.id]
                 and (job / "prepared" / revision / f"f_{f.id:06d}.npz").is_file()
                 and f.depth is not None and f.has_labels and f.has_rgb and f.t is not None]
    available.sort(key=lambda f: f.t)
    return obs, available, entries, scan_rows, limits


def load_reference(registration, scan_rows):
    with np.load(registration, allow_pickle=False) as reg:
        return {int(fid): T for fid, raw, ok in zip(reg["frame_ids"], reg["T_CO"], reg["trusted"])
                if ok and int(fid) in scan_rows and (T := rigid_pose(raw)) is not None}


def run(job, revision, registration):
    tic = time.monotonic()
    cv2.setNumThreads(1)
    obs, available, entries, scan_rows, limits = replay_inputs(job, revision)
    frame_times = {f.id: f.t for f in available}
    quality, coordinates, attempts, local = Counter(), Counter(), [], {}
    rng = np.random.default_rng(4)
    model = proto.Model(.004)
    poses, model_poses = {}, {}
    prev, trusted = None, None
    corrections = 0
    for f in available:
        current = image_frame(obs, f.id, entries[f.id], coordinates)
        adjacent, diagnostics = fit_step(prev, current, rng) if prev is not None else (None, {"reason": "seed"})
        quality[diagnostics["reason"]] += 1
        if adjacent is not None:
            local[(prev["id"], f.id)] = adjacent
        attempts.append(diagnostics)
        if trusted is None:
            pure = assisted = np.eye(4)
        elif current["time"] - trusted["time"] > MAX_BRIDGE_S:
            prev = current
            continue
        else:
            delta = adjacent if prev is trusted else fit_step(trusted, current, rng)[0]
            if delta is None:
                prev = current
                continue
            pure, assisted = delta @ poses[trusted["id"]], delta @ model_poses[trusted["id"]]
        surface = depth_surface(current["depth"], current["K"], stride=2)
        assisted, changed = model_pose(surface, assisted, model)
        corrections += int(changed)
        poses[f.id], model_poses[f.id] = pure, assisted
        pc, nc = surface
        if len(pc):
            inv = np.linalg.inv(assisted)
            model.integrate(pc @ inv[:3, :3].T + inv[:3, 3], nc @ inv[:3, :3].T)
        trusted = prev = current
    reference = load_reference(registration, scan_rows)
    times = [limits[0], *(frame_times[fid] for fid in poses), limits[1]]
    possible_steps = sum(a.id in reference and b.id in reference for a, b in zip(available, available[1:]))
    return dict(input_job=str(job), prepared_revision=revision, reference=str(registration),
                status="research_offline_mask_oracle", scan_duration_s=limits[1]-limits[0], scan_rgb_rows=len(scan_rows),
                eligible_rows=len(available), tracked=len(poses), longest_no_tracked_pose_s=max(np.diff(times)).item(),
                eligible_frame_interval_median_s=float(np.median(np.diff(list(frame_times.values())))),
                trusted_sfm_scan_rows=len(reference), trusted_sfm_eligible_rows=len(set(reference) & set(frame_times)),
                eligible_adjacent_pairs_with_two_sfm_poses=possible_steps,
                oracle_coordinate_audit=dict(coordinates, prepared_vs_native_mask_iou=coordinates["mask_intersection_px"]/coordinates["mask_union_px"]),
                local_outcomes=dict(quality), double_lifted_correspondences_median=float(np.median([r["correspondences"] for r in attempts if "correspondences" in r])),
                local_pair_errors=score_steps(reference, local),
                cumulative=score_pose(reference, poses, frame_times, limits),
                cumulative_with_model=score_pose(reference, model_poses, frame_times, limits),
                relative_over_sfm_intervals=score_reference_intervals(reference, poses, frame_times),
                relative_over_sfm_intervals_with_model=score_reference_intervals(reference, model_poses, frame_times),
                accepted_model_corrections=corrections, elapsed_s=round(time.monotonic()-tic, 1))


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
