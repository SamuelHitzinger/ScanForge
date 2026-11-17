"""Where does a synthetic recording's error come from: the poses, the masks, or what is built from them?

    python server/scripts/recon/run_oracle_ablation.py JOB_DIR GT_DIR OUT_DIR [--mvs-views N] [--set key=value ...]

Runs ``evaluate_job.py`` four times on the same frozen frames: estimated or true poses, times machine or
true masks. The true-pose runs reuse the image tracks of the estimated run (retriangulated at the true
poses) and its pose route (object turned in the hand, or standing), so only the named input changes.
Each run lands in ``OUT_DIR/<poses>-poses_<masks>-masks``; a run that already has ``evaluation.json`` is
kept unless ``--force``. ``OUT_DIR/ablation.json`` and ``ablation.md`` hold the comparison; a refusal is
a row of its own, not a crash.

Reading it: the gap between "estimated poses" and "true poses" (same masks) is the error the pose solve
adds; the gap between machine and true masks (same poses) is the segmentation's; what remains with both
true is the reconstruction's own (outline carving, stereo, meshing).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from scanforge_server.handheld.recon import pipeline, sfm as F  # noqa: E402
from scanforge_server.handheld.recon.dataset import Observations, segment_value  # noqa: E402

ARMS = [("estimated", "dataset"), ("estimated", "oracle"), ("oracle", "dataset"), ("oracle", "oracle")]
METRICS = [("pose ADD median (mm)", "truth.pose.add_mm.median"), ("pose rotation median (deg)", "truth.pose.rotation_deg.median"),
           ("scale error", "truth.scale_error"), ("views trusted", "report.consensus.trusted"),
           ("accuracy median (mm)", "truth.surface.accuracy.median_mm"), ("accuracy p90 (mm)", "truth.surface.accuracy.p90_mm"),
           ("completeness median (mm)", "truth.surface.completeness.median_mm"),
           ("F-score 1 mm", "truth.surface.fscore_1mm"), ("F-score 2 mm", "truth.surface.fscore_2mm"),
           ("best-fit accuracy median (mm)", "truth.surface_best_fit.accuracy.median_mm")]


def dig(document, path):
    for key in path.split("."):
        if not isinstance(document, dict) or key not in document:
            return None
        document = document[key]
    return document


def frozen_frames(job: Path, segment: str, settings: list[str]) -> list[int]:
    """The frames the estimated run would select, with the same --set changes to the SfM settings."""
    config = pipeline.ReconConfig()
    sfm = config.sfm
    for item in settings:
        key, value = item.split("=", 1)
        if key.startswith("sfm."):
            name = key[4:]
            current = getattr(sfm, name)
            parsed = (value.lower() in ("1", "true", "yes")) if isinstance(current, bool) else type(current)(value)
            sfm = dataclasses.replace(sfm, **{name: parsed})
    return [int(i) for i in F.select_frames(Observations.open(job), segment_value(segment), sfm)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("job", type=Path)
    p.add_argument("gt", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--segment", default="focus")
    p.add_argument("--mvs-views", type=int)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--force", action="store_true", help="run again even where evaluation.json exists")
    a = p.parse_args(argv)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    frames_path = out / "frame_ids.json"
    if not frames_path.is_file():
        frames_path.write_text(json.dumps(frozen_frames(a.job, a.segment, a.set)), encoding="utf-8")
    common = ["--gt", str(a.gt.resolve()), "--frame-ids", str(frames_path), "--segment", a.segment]
    if a.mvs_views:
        common += ["--mvs-views", str(a.mvs_views)]
    if a.set:
        common += ["--set", *a.set]

    rows = []
    for poses, masks in ARMS:
        name = f"{poses}-poses_{masks}-masks"
        destination = out / name
        cmd = [sys.executable, "-B", str(HERE / "evaluate_job.py"), str(a.job.resolve()), str(destination), *common]
        if masks == "oracle":
            cmd.append("--oracle-labels")
        if poses == "oracle":
            report = out / "estimated-poses_dataset-masks" / "report.json"
            used = (dig(json.loads(report.read_text(encoding="utf-8")), "pose_source.used") if report.is_file() else None)
            # A standing object was posed from the scene's solve (sfm/scene), an object turned in the hand from its own.
            solves = out / "estimated-poses_dataset-masks" / "sfm"
            template = solves / "scene" / "sfm.npz" if used == "scene" else solves / "sfm.npz"
            if not template.is_file():
                rows.append({"name": name, "status": "not run: the estimated run left no pose solve to take tracks from"})
                continue
            cmd += ["--oracle-poses", "--oracle-pose-units", "m", "--pose-template", str(template),
                    "--oracle-route", "scene" if used == "scene" else "object"]
        evaluation = destination / "evaluation.json"
        row = {"name": name, "poses": poses, "masks": masks, "command": cmd}
        if a.force or not evaluation.is_file():
            started = time.time()
            destination.mkdir(parents=True, exist_ok=True)
            with (out / f"{name}.log").open("w", encoding="utf-8") as log:
                env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
                row["exit_code"] = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE.parents[1]),
                                                   env=env)
            row["seconds"] = round(time.time() - started, 1)
            fresh = evaluation.is_file() and evaluation.stat().st_mtime >= started - 1
        else:
            fresh = True
        result = json.loads(evaluation.read_text(encoding="utf-8")) if fresh and evaluation.is_file() else None
        row["status"] = (result or {}).get("outcome", "model" if result else "crashed or no output")
        if result and result.get("refusal"):
            row["refusal"] = result["refusal"]
        row["metrics"] = {label: dig(result, path) for label, path in METRICS} if result else {}
        rows.append(row)
        (out / "ablation.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")

    lines = [f"# Oracle ablation: {a.job.name}", "", f"Truth: `{a.gt}`. Frames: {len(json.loads(frames_path.read_text()))} "
             "(frozen, `frame_ids.json`).", "", "| | " + " | ".join(r["name"] for r in rows) + " |",
             "|---|" + "---|" * len(rows), "| outcome | " + " | ".join(r["status"] for r in rows) + " |"]
    for label, _ in METRICS:
        cells = []
        for r in rows:
            v = (r.get("metrics") or {}).get(label)
            cells.append("" if v is None else (f"{v:+.2%}" if label == "scale error" else f"{v:.3f}" if isinstance(v, float) else str(v)))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    (out / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "ablation.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n".join(lines))
    return int(any(r["status"] == "crashed or no output" for r in rows))


if __name__ == "__main__":
    sys.exit(main())
