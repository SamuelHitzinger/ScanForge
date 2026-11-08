"""Classify heldout mesh holes by nearby training depth; never restore rejected data.

Distances are in the fixed refined pose gauge and are diagnostic, not ground truth.
Historical-only rejection points must pass every other fusion preparation rule.
Other-filtered points remain labelled unsafe; hand/unavailable pixels never supply
support in any category. Proximity does not establish view-consistent surface support.
"""
from __future__ import annotations
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "4"
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
from scanforge_server.handheld.poses import rgbd_fusion as fusion
from scanforge_server.handheld.poses import reconstruction_eval as evaluation


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reconstruction", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new diagnostic directory")
    started = time.perf_counter()
    baseline = json.loads((args.reconstruction / "candidate/report.json").read_text())
    source, split = baseline["source"], baseline["split"]
    route, revision = Path(source["route_dir"]), Path(source["revision_dir"])
    protected = [route.resolve(), revision.resolve(),
                 *[a for a in route.resolve().parents if a.parent.name == "jobs"]]
    output = args.output.resolve()
    if any(output == x or output.is_relative_to(x) for x in protected):
        raise ValueError("output must be outside the immutable source job")
    inputs = fusion.load_saved_inputs(route, revision_dir=revision)
    if inputs.provenance != source:
        raise ValueError("source differs from reconstruction")
    params = fusion.FusionParams(**baseline["params"])
    mesh_path = args.reconstruction / "candidate/model.ply"
    if sha(mesh_path) != baseline["outputs_sha256"]["model.ply"]:
        raise ValueError("reconstruction mesh hash differs from saved report")
    categories = {k: [] for k in ("accepted", "historical_only_rejected", "other_filtered")}
    for fid in split["train_frame_ids"]:
        _, depth, obj, hand, unavailable, rejected = inputs.read_frame(fid)
        accepted, _ = fusion.prepare_depth(depth, obj, hand, unavailable, rejected, params)
        before_history, _ = fusion.prepare_depth(depth, obj, hand, unavailable,
                                               np.zeros(depth.shape, bool), params)
        historical = (before_history > 0) & rejected
        eligible_raw = (obj & ~hand & ~unavailable & np.isfinite(depth)
                        & (depth >= params.near_m) & (depth <= params.far_m))
        filtered = eligible_raw & ~(accepted > 0) & ~historical
        for name, mask in (("accepted", accepted > 0),
                           ("historical_only_rejected", historical), ("other_filtered", filtered)):
            categories[name].append(fusion._depth_points(np.where(mask, depth, 0), inputs.K, inputs.poses[fid]))
    if inputs.image_sha256 != baseline["source_images_sha256"]:
        raise ValueError("training image hashes differ from reconstruction")
    clouds = {name: np.concatenate(parts) for name, parts in categories.items()}
    trees = {name: cKDTree(points) for name, points in clouds.items() if len(points)}
    vertices, faces = evaluation._load_mesh(mesh_path)
    capture = evaluation.load_capture(route)
    rows, distances = [], {region: {k: [] for k in categories} for region in ("missing", "depth_outlier")}
    for fid in split["eval_frame_ids"]:
        view = evaluation.load_view(capture, fid)
        z = evaluation.rasterize_mesh(vertices, faces, view["K"], view["T_CO"], view["object_mask"].shape)
        metrics, masks = evaluation.score_view(z, view["object_mask"], view["observed_depth"],
                                               occluder=view["occluder"], unavailable=view["unavailable"])
        row = {"frame_id": fid, "regions": {}}
        for region, mask in (("missing", masks["trustworthy"] & ~masks["predicted"]),
                             ("depth_outlier", masks["depth_overlap"] & ~masks["depth_inlier"])):
            points = fusion._depth_points(np.where(mask, view["observed_depth"], 0), inputs.K, inputs.poses[fid])
            d = {k: trees[k].query(points, workers=4)[0] if k in trees else np.full(len(points), np.inf)
                 for k in categories}
            for k in categories:
                distances[region][k].append(d[k])
            row["regions"][region] = {"pixels": int(mask.sum()),
                "historically_rejected_heldout_pixels": int((mask & inputs.rejected[fid]).sum())}
        rows.append(row)
    summary = {}
    for region, values in distances.items():
        d = {k: np.concatenate(parts) for k, parts in values.items()}
        count = len(d["accepted"])
        assigned, counts = np.zeros(count, bool), {}
        for k in categories:
            near = d[k] <= .005
            counts[k] = {"within_5mm_any": int(near.sum()),
                         "priority_category_pixels": int((near & ~assigned).sum())}
            assigned |= near
        counts["no_eligible_training_depth_within_5mm"] = int((~assigned).sum())
        summary[region] = {"pixels": count, "categories": counts,
            "accepted_and_historical_rejected_within_5mm": int(((d["accepted"] <= .005) & (d["historical_only_rejected"] <= .005)).sum()),
            "accepted_distance_mm_p10_p50_p90": (np.percentile(d["accepted"], [10, 50, 90]) * 1000).tolist() if count else []}
    report = {"source": source, "split": split, "params": baseline["params"],
              "mesh_sha256": sha(mesh_path),
              "training_image_hashes": inputs.image_sha256,
              "training_point_counts": {k: len(v) for k, v in clouds.items()},
              "category_priority": list(categories), "threshold_m": .005,
              "summary": summary, "per_frame": rows, "seconds": time.perf_counter() - started,
              "script_sha256": sha(__file__),
              "implementation_sha256": {Path(m.__file__).name: sha(m.__file__) for m in (fusion, evaluation)},
              "limitations": ["Fixed refined gauge; noisy poses/depth; not physical ground truth.",
                              "Proximity ignores ray visibility, angle, TSDF weight and connected support.",
                              "Other filtered depth remains unsafe; hand/unavailable samples excluded.",
                              "No eligible nearby sample is not proof a surface was never observed.",
                              "Saved historical rejections remain unchanged and are never restored."]}
    args.output.mkdir(parents=True)
    (args.output / "script.py").write_bytes(Path(__file__).read_bytes())
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"summary": summary, "seconds": report["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
