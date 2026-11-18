"""Compare causal ALIKED/LightGlue pairs and LK with independent metric checks."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from proto_obj6 import TRACK_SIZE, image_frame, lift, load_reference, replay_inputs, rigid_pose
from rgbd_window import WindowConfig, optimize_window
from windowed_object_tracker import detect_pose, propagate, to_camera
from scanforge_server.handheld.adapter import CoordinateSpaces
from scanforge_server.handheld.provenance import atomic_json, sha256
from scripts.coverage.segmentation.export_tracker_inputs import UnmaskedTrackerInputs
from scripts.coverage.segmentation.mask_stream import CausalMaskStream


PAIR_BASE = 2147483647
MAX_AGE_S = 60.0
MAX_BANK = 120
RECENT_OFFSETS = (1, 2, 4)
REVISIT_COUNT = 6


def frames(args):
    if args.raw_inputs:
        obs = UnmaskedTrackerInputs(args.raw_inputs)
        source = [f for f in obs.by_id.values() if f.depth is not None]
        info = obs.info
        masks = CausalMaskStream(args.causal_masks)
        if any(obs.manifest[k] != masks.manifest[k] for k in ("bundle_manifest_sha256", "frame_log_sha256")):
            raise ValueError("Raw inputs and masks use different recordings")
        spaces = CoordinateSpaces(json.loads((args.job / "hh/spaces.json").read_text(encoding="utf-8")))

        def mask_grid(fid, size):
            return masks.common_grid(fid, obs.by_id[fid].t, spaces, size)
    else:
        obs, source, info, _, _ = replay_inputs(args.job, args.revision)
        mask_grid = None
    audit = Counter()
    for entry in source[::args.stride][:args.limit]:
        data = image_frame(obs, entry.id, info[entry.id], audit, mask_grid=mask_grid)
        if data is not None:
            yield data


def pair_schedule(rows):
    """Deterministic bounded past-only search, independent of pose/reference data."""
    bank = deque(maxlen=MAX_BANK)
    schedule = []
    for current in rows:
        while bank and current["time"] - bank[0]["time"] > MAX_AGE_S:
            bank.popleft()
        recent = {bank[-offset]["id"] for offset in RECENT_OFFSETS if len(bank) >= offset}
        schedule.extend((old, current["id"], "recent") for old in sorted(recent))
        older = [r["id"] for r in bank if current["time"] - r["time"] >= 2.0 and r["id"] not in recent]
        if older:
            candidate_indices = np.linspace(0, len(older) - 1, min(REVISIT_COUNT, len(older)), dtype=int)
            schedule.extend((older[i], current["id"], "revisit") for i in candidate_indices)
        bank.append(current)
    return schedule


def run_colmap(colmap, command, log):
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run([str(colmap), *map(str, command)], stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(log.read_text(encoding="utf-8", errors="replace")[-6000:])


def learned_matches(args, rows, schedule):
    stage = args.output
    images, masks, db = stage / "images", stage / "masks", stage / "features.db"
    images.mkdir()
    masks.mkdir()
    for row in rows:
        name = f"{row['id']:06d}.png"
        interior = cv2.erode(row["mask"].astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
        if not cv2.imwrite(str(images / name), row["image"]) or not cv2.imwrite(str(masks / f"{name}.png"), interior):
            raise OSError(f"Could not write ALIKED input {name}")
    run_colmap(args.colmap, ["feature_extractor", "--database_path", db, "--image_path", images,
        "--ImageReader.mask_path", masks, "--ImageReader.single_camera", "1",
        "--FeatureExtraction.type", "ALIKED_N16ROT", "--FeatureExtraction.use_gpu", "0",
        "--FeatureExtraction.num_threads", "2", "--FeatureExtraction.max_image_size", max(TRACK_SIZE),
        "--AlikedExtraction.max_num_features", args.max_features, "--AlikedExtraction.min_score", ".10",
        "--AlikedExtraction.n16rot_model_path", args.aliked_model], stage / "feature_extractor.log")
    print(f"Extracted fresh ALIKED for {len(rows)} images", flush=True)

    path = stage / "prior_pairs.txt"
    path.write_text("".join(f"{a:06d}.png {b:06d}.png\n" for a, b, _ in schedule), encoding="utf-8")
    run_colmap(args.colmap, ["matches_importer", "--database_path", db, "--match_list_path", path,
        "--match_type", "pairs", "--FeatureMatching.type", "ALIKED_LIGHTGLUE",
        "--FeatureMatching.use_gpu", int(args.cuda_match), "--FeatureMatching.num_threads", "2",
        "--FeatureMatching.skip_geometric_verification", "1", "--AlikedMatching.lightglue_model_path", args.lightglue_model],
        stage / "lightglue_match.log")
    print(f"Processed {len(schedule)} past-only LightGlue pairs", flush=True)

    keypoints, db_to_frame, pairs = {}, {}, {}
    with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        for image_id, name, n, n_cols, data in connection.execute(
                "SELECT i.image_id,i.name,k.rows,k.cols,k.data FROM images i JOIN keypoints k ON i.image_id=k.image_id"):
            frame_id = int(Path(name).stem)
            db_to_frame[image_id] = frame_id
            xy = (np.frombuffer(data, np.float32).reshape(n, n_cols)[:, :2]
                  if n else np.empty((0, 2), np.float32))
            keypoints[frame_id] = xy - .5  # COLMAP pixel corner -> OpenCV pixel centre.
        for pair_id, n, n_cols, data in connection.execute("SELECT pair_id,rows,cols,data FROM matches"):
            image_a, image_b = divmod(pair_id, PAIR_BASE)
            if not n:
                continue
            a, b = db_to_frame[image_a], db_to_frame[image_b]
            indices = np.frombuffer(data, np.uint32).reshape(n, n_cols)
            if a > b:
                a, b = b, a
                indices = indices[:, ::-1]
            pairs[a, b] = (keypoints[a][indices[:, 0]], keypoints[b][indices[:, 1]])
    if not set(pairs) <= {(a, b) for a, b, _ in schedule}:
        raise ValueError("COLMAP wrote a match outside the prior-only pair schedule")
    return keypoints, pairs


def metric_pair(a, b, uv_a, uv_b, seed):
    """Use the same anisotropic RGB-D fit to verify the learned and LK matches."""
    out = dict(matches=len(uv_a), double_lifted=0, inliers=0, T_BA=None)
    if len(uv_a) < 12:
        return out
    X = lift(uv_a, a["depth"], a["K"], a["inv_K"])
    Y = lift(uv_b, b["depth"], b["K"], b["inv_K"])
    valid = np.isfinite(X + Y).all(axis=1)
    X, Y, uv_a, uv_b = X[valid], Y[valid], uv_a[valid], uv_b[valid]
    out["double_lifted"] = len(X)
    if len(X) < 12:
        return out
    Ka, Kb = np.linalg.inv(a["inv_K"]), np.linalg.inv(b["inv_K"])
    cv2.setRNGSeed(int(seed))
    estimate = detect_pose(Kb, X, uv_b, pixel_limit=4, minimum=12, consensus=.35)
    if estimate is None:
        return out
    init, pnp = estimate
    out["pnp_inliers"] = len(pnp)
    # Include a loose axial gate before joint refinement, then check both views
    # against their own independent axial measurement and optimized projection.
    pnp = pnp[np.abs(to_camera(init, X[pnp])[:, 2] - Y[pnp, 2]) <= .025]
    if len(pnp) < 12:
        return out
    m = len(pnp)
    groups = np.repeat([0, 1], m)
    points = np.tile(np.arange(m), 2)
    pixels = np.concatenate((uv_a[pnp], uv_b[pnp]))
    axial = np.r_[X[pnp, 2], Y[pnp, 2]]
    try:
        fit = optimize_window(np.array([np.eye(4), init]), X[pnp], groups, points, pixels,
                              axial, np.array([Ka, Kb]), config=WindowConfig(max_iterations=10))
    except (ValueError, np.linalg.LinAlgError):
        return out
    estimated = np.concatenate((fit.landmarks, to_camera(fit.poses[1], fit.landmarks)))
    qq = np.einsum("nij,nj->ni", np.array([Ka, Kb])[groups], estimated)
    reprojection = np.linalg.norm(qq[:, :2] / qq[:, 2:] - pixels, axis=1)
    depth_error = np.abs(estimated[:, 2] - axial)
    good = (reprojection <= 3) & (depth_error <= .014) & (estimated[:, 2] > .10)
    good = good[:m] & good[m:]
    if good.sum() < 12 or good.sum() / len(X) < .35:
        return out
    supports = fit.landmarks[good]
    spread = np.linalg.svd(supports - supports.mean(axis=0), compute_uv=False) / np.sqrt(len(supports))
    if spread[1] < .005:
        return out
    valid = np.tile(good, 2)
    out.update(inliers=int(good.sum()), T_BA=fit.poses[1].tolist(),
               median_reprojection_px=float(np.median(reprojection[valid])),
               median_axial_error_mm=float(1000 * np.median(depth_error[valid])))
    return out


def summarize(values):
    if not values:
        return None
    p10, median, p90 = np.percentile(values, [10, 50, 90])
    return dict(n=len(values), p10=float(p10), median=float(median), p90=float(p90))


def evaluate(rows, schedule, keypoints, lightglue):
    lookup = {r["id"]: r for r in rows}
    empty = np.empty((0, 2), np.float32)
    measurements = []
    cache_pairs, offsets, all_a, all_b = [], [0], [], []
    for a, b, category in schedule:
        source, target = lookup[a], lookup[b]
        uv_a, uv_b = lightglue.get((a, b), (empty, empty))
        cache_pairs.append((a, b))
        all_a.append(uv_a)
        all_b.append(uv_b)
        offsets.append(offsets[-1] + len(uv_a))
        anchor = keypoints.get(a, empty)
        idx, lk = propagate(source["image"], anchor, target)
        result = dict(a=a, b=b, category=category, dt_s=target["time"]-source["time"],
                      lightglue=metric_pair(source, target, uv_a, uv_b, b),
                      lk=metric_pair(source, target, anchor[idx], lk, b))
        measurements.append(result)
    return (measurements, dict(frame_pairs=np.asarray(cache_pairs, int), offsets=np.asarray(offsets, int),
                               xy_a=np.concatenate(all_a), xy_b=np.concatenate(all_b)))


def score(args, measurements, frame_ids):
    if args.reference.suffix.lower() == ".json":
        value = json.loads(args.reference.read_text(encoding="utf-8"))
        reference = {r["id"]: T for r in value["frames"] if (T := rigid_pose(r["T_CO"])) is not None}
    else:
        reference = load_reference(args.reference, frame_ids)
    for item in measurements:
        a, b = item["a"], item["b"]
        if a not in reference or b not in reference:
            continue
        true = reference[b] @ np.linalg.inv(reference[a])
        true_r = Rotation.from_matrix(true[:3, :3]).as_rotvec()
        angle = np.linalg.norm(true_r)
        item["true_rotation_deg"] = float(np.rad2deg(angle))
        for method in ("lightglue", "lk"):
            fit = item[method]
            if fit["T_BA"] is None:
                continue
            estimate = np.asarray(fit["T_BA"])
            estimated_r = Rotation.from_matrix(estimate[:3, :3]).as_rotvec()
            error = Rotation.from_matrix(estimate[:3, :3] @ true[:3, :3].T).magnitude()
            fit.update(rotation_error_deg=float(np.rad2deg(error)),
                       signed_rotation_gain=float(estimated_r @ true_r / angle**2) if angle >= np.deg2rad(1) else None,
                       translation_error_cm=float(100 * np.linalg.norm(estimate[:3, 3] - true[:3, 3])))

    summary = {}
    for group in ("recent", "revisit"):
        records = [r for r in measurements if r["category"] == group]
        summary[group] = dict(pairs=len(records), reference_pairs=sum("true_rotation_deg" in r for r in records))
        for method in ("lightglue", "lk"):
            fits = [r[method] for r in records]
            both = [r[method] for r in records if "rotation_error_deg" in r["lightglue"] and "rotation_error_deg" in r["lk"]]
            summary[group][method] = dict(verified=sum(r["T_BA"] is not None for r in fits),
                matches=summarize([r["matches"] for r in fits]), inliers=summarize([r["inliers"] for r in fits]),
                rotation_error_deg=summarize([r["rotation_error_deg"] for r in fits if "rotation_error_deg" in r]),
                common_pair_rotation_error_deg=summarize([r["rotation_error_deg"] for r in both]),
                common_small_step_gain=summarize([r[method]["signed_rotation_gain"] for r in records
                    if 1 <= r.get("true_rotation_deg", 0) < 8 and "rotation_error_deg" in r["lightglue"]
                    and "rotation_error_deg" in r["lk"]]))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("revision")
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--colmap", type=Path, required=True)
    parser.add_argument("--aliked-model", type=Path, required=True)
    parser.add_argument("--lightglue-model", type=Path, required=True)
    parser.add_argument("--raw-inputs", type=Path)
    parser.add_argument("--causal-masks", type=Path)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-features", type=int, default=900)
    parser.add_argument("--cuda-match", action="store_true")
    args = parser.parse_args()
    if (args.raw_inputs is None) != (args.causal_masks is None) or args.stride < 1 or (
            args.limit is not None and args.limit < 2) or args.max_features < 32:
        parser.error("Pass both raw-input and causal-mask paths, positive stride, and at least two frames")
    cv2.setNumThreads(1)
    start = time.perf_counter()
    rows = list(frames(args))
    if len(rows) < 2:
        raise ValueError("At least two usable RGB-D frames are needed")
    schedule = pair_schedule(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    keypoints, matches = learned_matches(args, rows, schedule)
    measurements, cache = evaluate(rows, schedule, keypoints, matches)
    np.savez_compressed(args.output / "matches.npz", image_size=TRACK_SIZE, **cache)
    summary = score(args, measurements, {row["id"] for row in rows})
    manifest = dict(images=len(rows), stride=args.stride, max_features=args.max_features,
                    learned_matcher="COLMAP ALIKED_N16ROT and ALIKED_LIGHTGLUE", cuda_match=args.cuda_match,
                    aliked_sha256=sha256(args.aliked_model), lightglue_sha256=sha256(args.lightglue_model),
                    mask_source="causal EdgeTAM" if args.raw_inputs else "prepared fixture labels",
                    coordinate_space="640x480 common rectified RGB integer pixel centres",
                    matcher_scope="prior-only scheduled pairs, reference post-score only",
                    summary=summary, elapsed_s=round(time.perf_counter() - start, 3))
    atomic_json(args.output / "report.json", dict(**manifest, pairs=measurements))
    atomic_json(args.output / "matches.done", {"pairs": len(schedule)})
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
