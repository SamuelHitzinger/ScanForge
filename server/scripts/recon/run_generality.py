"""Generality suite: what the reconstruction does on recordings it was not tuned on, judged absolutely.

    python server/scripts/recon/run_generality.py --root ROOT [--cases a,b] [--out-suffix TAG]
        [--check-only] [--report generality.md] [--set key=value ...]

``run_suite.py`` is a regression gate: each case must stay within bounds of its own earlier result.
This runner asks a different question of recordings with exact ground truth: is the outcome right?
Every case ends in exactly one class:

``good``               a model within the absolute limits below
``degraded``           a model outside them, but not wrong
``WRONG MODEL``        a model delivered although its poses, size or surface are far off: the worst
                       outcome, because nothing tells the user
``correct refusal``    no model, for a capture that is expected to give none
``INCORRECT REFUSAL``  no model, for a capture that should give one
``CRASH``              the run ended in an error that is not a refusal

and, independently, the segmentation is scored against the true labels: whether the focus is the
right object at all (median IoU of the focus label with the true target over the pose frames).

A case passes when its class is among those its ``expect`` allows: ``model`` (good), ``refusal``
(correct refusal), or ``open`` (anything but a wrong model or a crash: a capability the method
does not claim yet, recorded so that a change shows up). Refusing everything therefore fails
every ``model`` case; delivering everything fails as soon as one delivered model is wrong.

ROOT holds ``prepared.json`` ({scene: {"job": id, "gt": folder}}, written when the recordings were
prepared with ``cli run --no-model``), ``jobs/`` and receives ``work/``. Cases are in
``generality.json`` beside this script. The limits are absolute and were fixed before the first
run (see LIMITS); they are not rebaselined to make a case pass.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

REFUSAL = re.compile(r"^(?:[\w.]+\.)?NotReconstructable: (.*)$")
# Absolute limits for a synthetic recording of an object of about 10 cm at 20-30 cm. The saved
# ground-truth cases of the regression suite measure 0.4-1.4 mm pose error (ADD, median), 0.35-0.86 mm
# surface error and under 1 % scale error; "good" leaves room for a harder capture, "wrong" is what
# no user could accept as a measurement.
# Medians alone would pass a model that is right where it exists and misses half the object, or one
# with a local defect, so the tail of the surface error and the completeness (truth to model) count
# too. Completeness is judged leniently: a hand hides part of every hand-held object, and what no
# view saw is cut away, not invented (the textured box of the regression suite: 0.6 mm median).
LIMITS = {
    "good": {"add_median_mm": 2.0, "surface_median_mm": 1.0, "surface_p90_mm": 5.0, "completeness_median_mm": 2.0,
             "scale_error": 0.02},
    "wrong": {"add_median_mm": 6.0, "surface_median_mm": 3.0, "surface_p90_mm": 15.0, "completeness_median_mm": 8.0,
              "scale_error": 0.06},
}
ALLOWED = {"model": {"good"}, "refusal": {"correct refusal"},
           "open": {"good", "degraded", "correct refusal", "INCORRECT REFUSAL"}}
GT_TARGET = 1                                    # the target's value in the synthetic label maps


def classify(truth: dict | None, refusal: str | None, crashed: bool, expect: str) -> tuple[str, dict]:
    """(class, the numbers it rests on) of one finished run."""
    if crashed:
        return "CRASH", {}
    if truth is None:
        return ("correct refusal" if expect == "refusal" else "INCORRECT REFUSAL"), {"reason": refusal}
    surface = truth["surface"]
    numbers = {"add_median_mm": truth["pose"]["add_mm"]["median"],
               "surface_median_mm": surface["accuracy"]["median_mm"], "surface_p90_mm": surface["accuracy"]["p90_mm"],
               "completeness_median_mm": surface["completeness"]["median_mm"],
               "scale_error": abs(truth["scale_error"])}
    if any(numbers[k] > LIMITS["wrong"][k] for k in numbers):
        return "WRONG MODEL", numbers
    return ("good" if all(numbers[k] <= LIMITS["good"][k] for k in numbers) else "degraded"), numbers


def focus_score(job: Path, gt: Path, limit: int = 60) -> dict | None:
    """Is the focus label on the true target? IoU of the two over (up to ``limit``) pose frames."""
    from scanforge_server.handheld.recon import sfm as F
    from scanforge_server.handheld.recon.dataset import Observations

    obs = Observations.open(job)
    ids = F.select_frames(obs, 1, F.SfmConfig())
    ids = ids[:: max(1, len(ids) // limit)]
    ious = []
    for fid in ids:
        true = cv2.imread(str(gt / "labels" / f"f_{fid:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if true is None:
            continue
        mine = obs.labels(fid, true.shape[1::-1]) == 1
        target = true == GT_TARGET
        union = (mine | target).sum()
        if union:
            ious.append(float((mine & target).sum() / union))
    if not ious:
        return None
    return {"frames": len(ious), "iou_median": float(np.median(ious)), "iou_p10": float(np.percentile(ious, 10)),
            "right_object": bool(np.median(ious) >= 0.5)}


def run_case(case: dict, prepared: dict, root: Path, suffix: str, extra: list[str]) -> None:
    out = root / "work" / f"{case['name']}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    entry = prepared[case["scene"]]
    command = [sys.executable, str(HERE / "evaluate_job.py"), str(root / "jobs" / entry["job"]), str(out),
               "--gt", entry["gt"], *(["--set", *extra] if extra else [])]
    started = time.time()
    with open(out.with_suffix(".log"), "w", encoding="utf-8") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}).returncode
    out.with_suffix(".run.json").write_text(json.dumps(
        {"case": case["name"], "command": command, "exit_code": code, "seconds": round(time.time() - started, 1),
         "started": started}, indent=1), encoding="utf-8")


def check_case(case: dict, prepared: dict, root: Path, suffix: str) -> dict:
    out = root / "work" / f"{case['name']}{suffix}"
    result = {"name": case["name"], "scene": case["scene"], "expect": case["expect"], "exercises": case.get("exercises", "")}
    entry = prepared.get(case["scene"])
    record = json.loads(out.with_suffix(".run.json").read_text()) if out.with_suffix(".run.json").exists() else None
    if entry is None or record is None:
        return {**result, "class": "NOT RUN", "pass": False, "numbers": {}}
    lines = [l for l in out.with_suffix(".log").read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    match = REFUSAL.match(lines[-1]) if lines else None
    refusal = match.group(1) if match else None
    evaluation = out / "evaluation.json"
    fresh = evaluation.exists() and evaluation.stat().st_mtime >= record["started"] - 1
    truth = json.loads(evaluation.read_text())["truth"] if record["exit_code"] == 0 and fresh else None
    kind, numbers = classify(truth, refusal, record["exit_code"] != 0 and refusal is None, case["expect"])
    try:
        focus = focus_score(root / "jobs" / entry["job"], Path(entry["gt"]))
    except Exception as exc:                                    # a score, not the outcome: say why it is missing
        focus = {"error": f"{type(exc).__name__}: {exc}"}
    report = json.loads((out / "report.json").read_text()) if truth is not None and (out / "report.json").exists() else {}
    return {**result, "class": kind, "pass": kind in ALLOWED[case["expect"]], "numbers": numbers, "focus": focus,
            "seconds": record["seconds"], "pose_source": (report.get("pose_source") or {}).get("used"),
            "registered": (report.get("registration") or {}).get("frames_registered"),
            "trusted": (report.get("consensus") or {}).get("trusted"),
            "warnings": report.get("warnings", [])}


def table(results: list[dict]) -> str:
    lines = ["| Case | Exercises | Expect | Outcome | Pass | Pose ADD med (mm) | Surface med / p90 (mm) | Completeness med (mm) | Scale err | Focus IoU | Views | s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        n, f = r.get("numbers") or {}, r.get("focus") or {}
        fmt = lambda v, p="{:.2f}": "" if v is None else p.format(v)
        lines.append("| " + " | ".join([
            r["name"], r["exercises"], r["expect"], r["class"] + (f" ({n['reason'][:80]})" if n.get("reason") else ""),
            "yes" if r["pass"] else "NO", fmt(n.get("add_median_mm")),
            fmt(n.get("surface_median_mm")) + (" / " + fmt(n.get("surface_p90_mm")) if n.get("surface_p90_mm") is not None else ""),
            fmt(n.get("completeness_median_mm")), fmt(n.get("scale_error"), "{:.1%}"), fmt(f.get("iou_median")) + ("" if f.get("right_object", True) else " WRONG OBJECT"),
            "" if r.get("registered") is None else f"{r.get('trusted')}/{r['registered']} {r.get('pose_source') or ''}",
            fmt(r.get("seconds"), "{:.0f}")]) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--suite", type=Path, default=HERE / "generality.json")
    ap.add_argument("--cases")
    ap.add_argument("--out-suffix", default="")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    cases = json.loads(a.suite.read_text(encoding="utf-8"))["cases"]
    if a.cases:
        wanted = a.cases.split(",")
        cases = [c for c in cases if c["name"] in wanted]
    prepared = json.loads((a.root / "prepared.json").read_text(encoding="utf-8"))
    suffix = f"_{a.out_suffix}" if a.out_suffix else ""
    results = []
    for case in cases:
        if not a.check_only and case["scene"] in prepared and prepared[case["scene"]].get("status") == "done":
            print(f"running {case['name']} ...", flush=True)
            run_case(case, prepared, a.root, suffix, a.set)
        results.append(check_case(case, prepared, a.root, suffix))
        print(f"{results[-1]['name']:28s} {results[-1]['class']:18s} {'pass' if results[-1]['pass'] else 'FAIL'} "
              f"{results[-1].get('numbers')}", flush=True)
    (a.root / "work").mkdir(exist_ok=True)
    (a.root / "work" / f"generality-summary{suffix}.json").write_text(json.dumps(
        {"limits": LIMITS, "results": results}, indent=1), encoding="utf-8")
    text = table(results)
    print(text)
    if a.report:
        a.report.write_text(text + "\n", encoding="utf-8")
    wrong = [r["name"] for r in results if r["class"] in ("WRONG MODEL", "CRASH")]
    failed = [r["name"] for r in results if not r["pass"]]
    print(f"{len(results) - len(failed)} of {len(results)} cases pass; wrong models or crashes: {wrong or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
