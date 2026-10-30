"""Generate a real bundle, ingest it, install oracle masks, optionally run BundleSDF.

Usage from server: python scripts/bundlesdf/synthetic_smoke.py --root <fresh folder>
Add --run only to execute real GPU tracking/refinement and report pose metrics.
--route prepares a BundleSDF-route job instead (dense RGB-D ingest, oracle labels_track for
every tracking frame); verify_route.py runs such jobs end to end.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from scanforge_server.handheld import adapter, labels
from scanforge_server.handheld.ingest import st_ingest
from scanforge_server.handheld.provenance import atomic_json, publish_masks
from scanforge_server.handheld.synthetic import SceneSpec, make_scene
from scanforge_server.pipeline.stages import Context


def prepare_scene(root, spec=None, route=False):
    root = Path(root).resolve()
    if root.exists():
        raise ValueError("synthetic scene destination must be fresh")
    spec = spec or SceneSpec(fps=10, settle_s=.2, upright_s=.3, scan_s=3,
                            rgb_size=(640, 480), depth_size=(160, 120), noise="none")
    make_scene(root, spec)
    job = root / "job"
    shutil.copytree(root / "recording", job / "bundle/recording")
    job_fields = {"input_type": "handheld", "recording": {"root": "bundle/recording"}}
    if route:
        job_fields["hh_route"] = "bundlesdf"
    ctx = Context(job, job_fields,
                  threading.Event(), lambda *args: None, lambda patch: None)
    st_ingest(ctx)
    source = job / "hh/oracle_masks"
    (source / "labels").mkdir(parents=True)
    if route:
        (source / "labels_track").mkdir()
    spaces = adapter.spaces(job)
    report = {"frames": [], "source": "synthetic_oracle"}
    tracklet = 0
    was_visible = True
    for frame in adapter.load_frame_table(job)["frames"]:
        fid = frame["id"]
        truth = cv2.imread(str(root / f"gt/labels/f_{fid:06d}.png"), cv2.IMREAD_UNCHANGED)
        visible = bool(np.any(truth == 1))
        if visible and not was_visible:
            tracklet += 1
        was_visible = visible
        # Identity continuity includes frames not selected as pose keyframes.
        report["frames"].append({"id": fid, "identity_status": "tracking" if visible else "lost",
                                  "tracklet_id": tracklet})
        targets = [("working", "labels")] if frame["use"]["pose"] else []
        if route and frame["use"]["track"]:
            targets.append(("tracking", "labels_track"))
        for target, folder in targets:
            mx, my = spaces.remap(fid, target)
            grid = cv2.remap(truth, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
            lab = np.zeros(grid.shape, np.uint8)
            lab[grid == 1] = labels.OBJECT
            lab[np.isin(grid, [2, 4])] = labels.OCCLUDER
            lab[grid == 255] = labels.UNCERTAIN
            labels.save(source / f"{folder}/f_{fid:06d}.png", lab)
    atomic_json(source / "report.json", report)
    (source / "events.jsonl").write_text("")
    publish_masks(job, source, {"inputs": {}, "config": {"oracle": True},
                               "model_revisions": {"masks": "synthetic_oracle"}, "code_version": "bundlesdf-smoke-1"})
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--config", default="{}")
    parser.add_argument("--scenario", default="turntable_hand")
    parser.add_argument("--scan-seconds", type=float, default=3.)
    parser.add_argument("--fps", type=float, default=10.)
    parser.add_argument("--route", action="store_true", help="prepare a BundleSDF-route job (no --run)")
    args = parser.parse_args()
    job = prepare_scene(args.root, SceneSpec(scenario=args.scenario, fps=args.fps,
                        settle_s=.2, upright_s=.3, scan_s=args.scan_seconds,
                        rgb_size=(640, 480), depth_size=(160, 120), noise="none"), route=args.route)
    print(f"Prepared real decoded synthetic job: {job}")
    if args.run:
        from scanforge_server.handheld.poses.bundlesdf import run_bundlesdf
        from scanforge_server.handheld.poses.metrics import pose_errors
        result = run_bundlesdf(job, json.loads(args.config))
        gt = json.loads((args.root / "gt/poses.json").read_text())
        truth = {f["id"]: np.array(f["T_CO"]).reshape(4, 4) for f in gt["frames"]}
        meta = json.loads((args.root / "gt/meta.json").read_text())
        calibration = meta["calibration_frames"]
        evaluation = meta["eval_frames"]
        metrics = pose_errors(result, truth, calibration, evaluation, with_scale=False)
        atomic_json(job / "bundlesdf_pose_metrics.json", metrics)
        print(json.dumps(metrics, indent=2))
