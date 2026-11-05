"""CPU saved-pose TSDF controls and conservative background-evidence sweep.

From repo root, with server on PYTHONPATH::

    python server/scripts/fast_tier/fusion_sweep.py --route ROUTE --revision REV \
        --split EVALUATION/split.json --output NEW_DIRECTORY

Every candidate fuses train frames only, then evaluates the identical heldout IDs.
No overwrite, retracking, GPU, completion, alignment fitting, or source-job writes.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

from scanforge_server.handheld.poses import reconstruction_eval as evaluation
from scanforge_server.handheld.poses import rgbd_fusion as fusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", default="nofree,fixed_control,free4_w01,free8_w01,free8_w025,free8_w1")
    args = parser.parse_args()
    base = fusion.FusionParams()
    cases = {"nofree": base,
             "fixed_control": replace(base, integrate_free_space=True, free_space_weight=0.),
             "free4_w01": replace(base, integrate_free_space=True, free_space_boundary_px=4, free_space_weight=.1),
             "free8_w01": replace(base, integrate_free_space=True, free_space_boundary_px=8, free_space_weight=.1),
             "free8_w025": replace(base, integrate_free_space=True, free_space_boundary_px=8, free_space_weight=.25),
             "free8_w1": replace(base, integrate_free_space=True, free_space_boundary_px=8, free_space_weight=1.)}
    selected = args.cases.split(",")
    if len(selected) != len(set(selected)) or any(name not in cases for name in selected):
        parser.error("cases must be a unique subset of " + ",".join(cases))
    if args.output.exists():
        raise FileExistsError("Choose a new sweep output directory")
    split = json.loads(args.split.read_text(encoding="utf-8"))
    started, rows = time.perf_counter(), {}
    for label in selected:
        out = args.output / label
        reconstruction = fusion.reconstruct(args.route, out, revision_dir=args.revision,
                                             params=cases[label], split=split)
        measured = evaluation.run_evaluation(args.route, {label: out / "model.ply"}, out / "evaluation",
                                             split_file=args.split, revision=args.revision)
        rows[label] = {"mesh": str((out / "model.ply").resolve()), "metrics": measured["meshes"][label]["summary"],
                       "reconstruction_s": reconstruction["timing_s"]["total"],
                       "free_space": {k: v for k, v in reconstruction["free_space"].items() if k != "per_frame"},
                       "params": reconstruction["params"]}
        print(json.dumps({"case": label, **rows[label]}), flush=True)
        # Persist partial results as each independent experiment finishes.
        (args.output / "sweep.json").write_text(json.dumps({"cases": rows, "elapsed_s": time.perf_counter() - started},
                                                         indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
