"""CPU train-only controls: visual hull, depth-refined hull, optional TSDF completion.

Install into the existing server venv: python -m pip install scikit-image==0.25.2
Requires the optional open3d==0.20.0 dependency as well. No production imports or
job writes. Outputs must be a new folder; every case uses the exact supplied split.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

from scanforge_server.handheld.poses import rgbd_fusion
from scanforge_server.handheld.poses import silhouette_fusion as hull
from scanforge_server.handheld.poses import reconstruction_eval as evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("route", "revision", "split", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--cases", default="hull,depth")
    parser.add_argument("--voxel-mm", type=float, default=1.5)
    parser.add_argument("--observed-mesh", type=Path, help="hashed train-only TSDF model.ply with report.json sidecar; required for combined")
    args = parser.parse_args()
    base = hull.HullParams(voxel_m=args.voxel_mm/1000)
    cases = {"hull": replace(base, use_depth=False), "depth": base, "combined": replace(base, use_depth=False)}
    selected = args.cases.split(",")
    if len(selected) != len(set(selected)) or not set(selected).issubset(cases):
        parser.error("cases must be a unique subset of hull,depth,combined")
    if "combined" in selected and args.observed_mesh is None:
        parser.error("--observed-mesh is required for combined")
    if args.output.exists():
        raise FileExistsError("choose a new output directory")
    split = json.loads(args.split.read_text(encoding="utf-8"))
    # Validate source protection and split before creating ANY output folder.
    inputs = rgbd_fusion.load_saved_inputs(args.route, revision_dir=args.revision)
    hull._validate_split(inputs, split)
    source_dirs = [inputs.route_dir, args.revision.resolve(), *[a for a in inputs.route_dir.parents if a.parent.name == "jobs"]]
    if any(args.output.resolve() == s or args.output.resolve().is_relative_to(s) for s in source_dirs):
        raise ValueError("output must be outside immutable source job")
    started, results = time.perf_counter(), {}
    for label in selected:
        out = args.output/label
        report = hull.reconstruct(args.route, out, revision_dir=args.revision, split=split, params=cases[label],
                                  observed_mesh_path=args.observed_mesh if label == "combined" else None)
        measured = evaluation.run_evaluation(args.route, {label: out/"model.ply"}, out/"evaluation",
                                             split_file=args.split, revision=args.revision)
        # Same independent evaluator on training views, kept separate from holdout.
        capture = evaluation.load_capture(args.route, 0)
        train, _ = evaluation.evaluate_mesh(capture, out/"model.ply", split["train_frame_ids"])
        (out/"train_evaluation.json").write_text(json.dumps(train, indent=2, allow_nan=False), encoding="utf-8")
        results[label] = {"mesh": str((out/"model.ply").resolve()), "heldout": measured["meshes"][label]["summary"],
                          "train": train["summary"], "mesh_evidence": report["mesh"], "volume": report["volume"],
                          "observed_combination": report["observed_combination"],
                          "reconstruction_s": report["timing_s"]["total"], "params": report["params"]}
        print(json.dumps({"case": label, **results[label]}), flush=True)
        (args.output/"sweep.json").write_text(json.dumps({"cases": results, "elapsed_s": time.perf_counter()-started,
                                                         "interpretation": "Reference consistency only; inferred regions explicitly labeled; no ground truth or alignment."},
                                                        indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
