"""Bounded saved-pose TSDF truncation control; immutable baseline and exact split.

Run with the server directory on PYTHONPATH. Every output must be a new directory.
No pose fitting, colour reprojection, source writes, or production export changes.
"""
from __future__ import annotations

import os

# Set before importing NumPy, OpenCV or Open3D.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "4"

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

from scanforge_server.handheld.poses import reconstruction_eval as evaluation
from scanforge_server.handheld.poses import rgbd_fusion as fusion


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True,
                        help="Existing fusion run containing candidate/ and evaluation/")
    parser.add_argument("--baseline-candidate", default="candidate",
                        help="Candidate subdirectory, or . for a standalone fusion run")
    parser.add_argument("--baseline-label", default="candidate")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--truncation-mm", type=float, nargs="+", default=[3., 8., 12.])
    parser.add_argument("--min-weight", type=float, help="Optional extraction threshold control")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new sweep output directory")
    if len(set(args.truncation_mm)) != len(args.truncation_mm):
        parser.error("truncation distances must be unique")
    candidate_dir = args.baseline / args.baseline_candidate
    baseline = json.loads((candidate_dir / "report.json").read_text())
    baseline_eval = json.loads((args.baseline / "evaluation/report.json").read_text())
    split_file = args.baseline / "evaluation/split.json"
    split = json.loads(split_file.read_text())
    if baseline["split"] != split or baseline_eval["split"] != split:
        raise ValueError("baseline reconstruction and evaluator must share the exact split")
    if (baseline["implementation_sha256"] != sha(fusion.__file__)
            or baseline_eval["evaluator_sha256"] != sha(evaluation.__file__)):
        raise ValueError("baseline code differs; rerun a baseline before comparing")
    mesh_file = candidate_dir / "model.ply"
    if (sha(mesh_file) != baseline["outputs_sha256"]["model.ply"]
            or sha(mesh_file) != baseline_eval["meshes"][args.baseline_label]["sha256"]):
        raise ValueError("baseline mesh provenance mismatch")
    source = baseline["source"]
    route, revision = Path(source["route_dir"]), Path(source["revision_dir"])
    protected = [route.resolve(), revision.resolve(),
                 *[a for a in route.resolve().parents if a.parent.name == "jobs"]]
    output = args.output.resolve()
    if any(output == p or output.is_relative_to(p) for p in protected):
        raise ValueError("output must be outside the immutable source job/route/revision")
    inputs = fusion.load_saved_inputs(route, revision_dir=revision)
    if inputs.provenance != source:
        raise ValueError("baseline source provenance differs from current saved input")
    base_params = fusion.FusionParams(**baseline["params"])
    if base_params.voxel_m != .001:
        raise ValueError("require a 1mm baseline")
    extra = {} if args.min_weight is None else {"min_weight": args.min_weight}
    suffix = "" if args.min_weight is None else f"_minweight{args.min_weight:g}"
    cases = [(f"trunc{mm:g}mm{suffix}", replace(base_params, truncation_m=mm / 1000, **extra))
             for mm in args.truncation_mm]
    args.output.mkdir(parents=True)
    (args.output / "script.py").write_bytes(Path(__file__).read_bytes())
    started = time.perf_counter()
    result = {"baseline": {"directory": str(args.baseline.resolve()),
                           "mesh_sha256": sha(mesh_file), "params": asdict(base_params),
                           "metrics": baseline_eval["meshes"][args.baseline_label]["summary"],
                           "timing_s": baseline["timing_s"]},
              "source": source, "split_sha256": sha(split_file),
              "script_sha256": sha(__file__), "thread_limit": 4, "cases": {}}
    if args.min_weight is not None:
        result["predeclared_weight_control_tolerances"] = {
            "max_depth_mae_increase_mm": .1, "max_excess_fraction_increase": .003,
            "require_non_decreasing": ["silhouette_iou", "silhouette_coverage", "depth_inlier_coverage"]}
    for label, params in cases:
        out = args.output / label
        reconstruction = fusion.reconstruct(route, out, revision_dir=revision,
                                            params=params, split=split)
        if (reconstruction["source"] != source
                or reconstruction["source_images_sha256"] != baseline["source_images_sha256"]):
            raise ValueError("experiment source or image hashes differ from the baseline")
        measured = evaluation.run_evaluation(route, {label: out / "model.ply"},
                                             out / "evaluation", split_file=split_file,
                                             revision=revision, max_side=baseline_eval["params"]["max_side"])
        if reconstruction["split"] != split or measured["split"] != split:
            raise ValueError("experiment split changed")
        if any(measured[key] != baseline_eval[key] for key in ("params", "gauge", "reference")):
            raise ValueError("experiment evaluation settings differ from the baseline")
        row = {"metrics": measured["meshes"][label]["summary"],
               "reconstruction_timing_s": reconstruction["timing_s"],
               "evaluation_s": measured["total_elapsed_s"], "params": asdict(params),
               "mesh_sha256": reconstruction["outputs_sha256"]["model.ply"]}
        result["cases"][label] = row
        result["elapsed_s"] = time.perf_counter() - started
        (args.output / "sweep.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"case": label, **row}), flush=True)


if __name__ == "__main__":
    main()
