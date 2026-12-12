"""Printed composite benchmark: frozen phone recordings, pipeline runs per code revision, scores against the CAD.

The five composite prints (docs/PRINT-BENCHMARK.md, "Composite set") are scanned with the phone. Each recording is
frozen once, then any revision of the pipeline is run on all of them and scored against the CAD the prints were made
from. docs/PRINT-BENCHMARK.md, "Composite benchmark loop (2026-12-01)", says how to use it.

    python server/benchmarks/composite_bench.py ingest JOB_ID --object 01_control --round 1 [--note TEXT]
        [--replace REASON]
    python server/benchmarks/composite_bench.py list
    python server/benchmarks/composite_bench.py run --tag TAG --tier production|full|recon [--base TAG]
        [--scans PATTERN] [--set key=value ...]
    python server/benchmarks/composite_bench.py rescore --tag TAG [--scans PATTERN]
    python server/benchmarks/composite_bench.py report --tags A[,B] [--scans PATTERN] [--out FILE.md]

``ingest`` copies a finished upload's recording (the job's ``bundle/<root>`` folder; the server deletes the ZIP after
unpacking) to ``recordings/<scan_id>__<pass id>/bundle`` (a path that never changes), hashes every file, saves a
mid-recording thumbnail and the ``check_capture.py`` report, and adds a row to ``index.json``. The object comes from
the operator (``--object``); the workflow, pass role, capture group and pass id come from the recording's own
manifest. Nothing is matched by shape: a failed or partial model must not decide which print a recording shows. A
pass can be frozen once; ``--replace`` supersedes the active row only after the new copy is verified.

Tiers of ``run`` (one GPU: they run one scan after the other):
- ``production``: score the model the server already made for each scan's original job (no pipeline run).
- ``full``: run every frozen recording through ``scanforge_server.cli run`` into ``runs/TAG/jobs`` (ingest,
  segmentation, reconstruction); needed for any change upstream of the observation dataset.
- ``recon``: run ``scripts/recon/evaluate_job.py`` on the job folders of a ``full`` run (``--base``) into fresh
  folders, so only the reconstruction stage is new. ``--set`` changes ReconConfig fields.

Every run folder holds ``run.json`` (git commit, dirty flag, hash of the diff, ``source.diff``, untracked files,
Python and package versions, scorer version, tier, base), one folder per scan with the run log, timings and
``score.json``, and ``results.json``; ``ledger.jsonl`` holds one headline line per tag and scan (rescoring replaces
it). A scan that fails, is refused or does not register stays in the table as such: the denominator is every active
scan. A tag is never reused: ``--resume`` finishes an interrupted run only if the code (commit, diff, untracked
files), tier, base, settings and recordings are unchanged, and redoes unfinished scans in emptied folders. Every
row carries the recording's digest; ``report`` never pairs rows made from different recordings.

Scores (``score_model``): ``compare_models.compare`` registers the scan to the CAD (rigid, so a scale error shows,
and with free scale). The headline numbers are rigid and leave out the grip region of the manifest (fingers cover it
in hand-held scans): accuracy (scan to CAD) and completeness (CAD to scan) median and p90 in mm, F-score at 1 and
2 mm, and the size error from the free-scale fit. ``score_print.py`` adds the per-feature measurements. The vase
(05) fits itself at every 30 degree turn: until the scorer resolves its key, its orientation-dependent features are
marked ``ambiguous_orientation``.

The default root is ``~/ScanForgeServer/data/print_bench/composite_v2`` (``SCANFORGE_PRINT_BENCH`` replaces it);
the CAD is ``~/ScanForgeServer/data/print_models/composite_v2`` (``SCANFORGE_PRINT_TRUTH``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SERVER = Path(__file__).resolve().parents[1]
REPO = SERVER.parent
RECON_SCRIPTS = SERVER / "scripts" / "recon"
sys.path.insert(0, str(SERVER))
sys.path.insert(0, str(RECON_SCRIPTS))

DATA = Path.home() / "ScanForgeServer" / "data"
ROOT = Path(os.environ.get("SCANFORGE_PRINT_BENCH") or DATA / "print_bench" / "composite_v2")
TRUTH = Path(os.environ.get("SCANFORGE_PRINT_TRUTH") or DATA / "print_models" / "composite_v2")
OBJECTS = ("01_control", "02_mechanical", "03_benchy", "04_thin_parts", "05_near_symmetric")
WORKFLOWS = {"static": "static", "stationary": "static", "in_hand": "in_hand"}
SCORER_VERSION = "composite-bench-score-v1"
INDEX_SCHEMA = "scanforge-print-bench-index-v1"
GRIP_MARGIN_MM = 1.0
SYMMETRIC = {"05_near_symmetric"}
SUSPECT_F2 = 0.3          # rigid F-score at 2 mm below this: registration (or the model) is not trusted

HEADLINE = ("status", "acc_med_mm", "acc_p90_mm", "comp_med_mm", "comp_p90_mm", "f1mm", "f2mm", "size_err_pct",
            "feat_scored", "feat_missing", "minutes")


# ---------------------------------------------------------------- files and hashes

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_digest(folder: Path) -> dict:
    """SHA-256 of every file under ``folder`` and one digest over (relative path, hash) pairs."""
    files = {p.relative_to(folder).as_posix(): sha256_file(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    h = hashlib.sha256()
    for rel, digest in files.items():
        h.update(f"{rel}\0{digest}\n".encode())
    size = sum((folder / rel).stat().st_size for rel in files)
    return {"tree_sha256": h.hexdigest(), "files": len(files), "bytes": size, "file_sha256": files}


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=_plain), encoding="utf-8")
    os.replace(tmp, path)


def _plain(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))


def truth_hashes(truth: Path = TRUTH) -> dict:
    names = ["manifest.json", "print_record.json", "inspection_sheet.csv"] + [f"reference/{o}.ply" for o in OBJECTS]
    return {n: sha256_file(truth / n) for n in names if (truth / n).exists()}


# ---------------------------------------------------------------- index

def load_index(root: Path = ROOT) -> dict:
    index = read_json(root / "index.json")
    if index is None:
        index = {"schema": INDEX_SCHEMA, "truth": str(TRUTH), "truth_sha256": truth_hashes(), "scans": []}
    return index


def active_scans(index: dict, pattern: str | None = None) -> list[dict]:
    rows = [s for s in index["scans"] if s.get("status", "active") == "active"]
    if pattern:
        pats = [p.strip() for p in pattern.split(",") if p.strip()]
        rows = [s for s in rows if any(fnmatch.fnmatch(s["scan_id"], p) or p in s["scan_id"] for p in pats)]
    return rows


def scan_id_for(obj: str, workflow: str, role: str, rnd: int) -> str:
    return f"r{rnd}_{obj}_{workflow}_{role}"


def resolve_object(name: str) -> str:
    for o in OBJECTS:
        if name in (o, o[3:], o[:2], str(int(o[:2]))):
            return o
    raise SystemExit(f"Unknown object {name!r}; use one of {', '.join(OBJECTS)}")


def production_job_dir(job_id: str) -> Path:
    from scanforge_server.config import settings  # noqa: PLC0415  (imports the server only when needed)

    return Path(settings.jobs_dir) / job_id


def job_model(job_dir: Path) -> Path | None:
    """The job's current model, through the server's own selector: None when the pointer names a model of a
    dataset that is no longer current, or nothing is selected."""
    from scanforge_server.handheld.recon.stage import model_from_current  # noqa: PLC0415

    block = model_from_current(job_dir)
    rel = (block or {}).get("files", {}).get("model.glb")
    return job_dir / rel if rel and (job_dir / rel).exists() else None


def job_outcome(job_dir: Path | None) -> tuple[str, str | None]:
    """(status, reason) of a finished job: model / refused (the model stage said no, with its reason) / failed."""
    job = read_json(job_dir / "job.json", {}) if job_dir else {}
    if job_dir and job_model(job_dir):
        return "model", None
    model = job.get("model") or {}
    if job.get("status") == "done" and model.get("status") == "unavailable":
        return "refused", model.get("reason")
    return "failed", job.get("error") or job.get("stage_text")


def thumbnail(bundle: Path, out: Path) -> bool:
    """One frame from the middle of the recording's video, for a person to confirm which print it shows."""
    import cv2  # noqa: PLC0415

    segments = sorted((bundle / "video").glob("seg_*"))
    if not segments:
        return False
    cap = cv2.VideoCapture(str(segments[len(segments) // 2]))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(count // 2, 0))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return False
    scale = 960 / max(frame.shape[:2])
    if scale < 1:
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    out.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 85]))


def cmd_ingest(a) -> int:
    from scanforge_server.handheld import passes  # noqa: PLC0415

    root = Path(a.root)
    index = load_index(root)
    obj = resolve_object(a.object)
    for job_id in a.jobs:
        job_dir = production_job_dir(job_id) if not Path(job_id).is_dir() else Path(job_id)
        job = read_json(job_dir / "job.json")
        if job is None:
            raise SystemExit(f"No job.json in {job_dir}")
        capture = passes.job_capture(job, job_dir) or {}
        rec_root = (job.get("recording") or {}).get("root")
        if not rec_root or not (job_dir / rec_root / "manifest.json").exists():
            raise SystemExit(f"{job_id}: the recording is not unpacked yet (status {job.get('status')}); ingest it later")
        workflow = WORKFLOWS.get(capture.get("workflow") or "", None)
        if workflow is None:
            raise SystemExit(f"{job_id}: unknown workflow {capture.get('workflow')!r} in the recording")
        role = capture.get("pass_role") or "first"
        if role == "retake":
            role = "first"
        sid = scan_id_for(obj, workflow, role, a.round)
        same = [s for s in index["scans"] if s["scan_id"] == sid and s.get("status", "active") == "active"]
        if any(s["job_id"] == job["id"] for s in same):
            print(f"{sid}: already ingested from {job['id']}")
            continue
        pass_id = capture.get("pass_id") or job["id"]
        elsewhere = [s for s in index["scans"] if s.get("status", "active") == "active"
                     and (s.get("pass_id") or s["job_id"]) == pass_id]
        if elsewhere:
            raise SystemExit(f"{job_id}: this pass is already frozen as {elsewhere[0]['scan_id']}; one recording "
                             "can count only once")
        if same and not a.replace:
            raise SystemExit(f"{sid} already exists (job {same[0]['job_id']}); pass --replace REASON to supersede it")
        # Every frozen recording keeps its own path for good; a replacement is staged and verified first, and the
        # index changes only after that.
        dest = root / "recordings" / f"{sid}__{pass_id[:8].lower()}"
        if dest.exists():
            raise SystemExit(f"{dest} exists but is not in the index; inspect it and remove it by hand")
        tmp = dest.with_name(dest.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(job_dir / rec_root, tmp / "bundle")
        digest = tree_digest(tmp / "bundle")
        source = tree_digest(job_dir / rec_root)
        if source["tree_sha256"] != digest["tree_sha256"]:
            shutil.rmtree(tmp, ignore_errors=True)
            raise SystemExit(f"{job_id}: the copy differs from the job's recording; nothing ingested")
        write_json(tmp / "files.json", digest)
        thumbnail(tmp / "bundle", tmp / "thumb.jpg")
        check = subprocess.run([sys.executable, str(SERVER / "scripts" / "check_capture.py"), str(tmp / "bundle"),
                                "--json"], capture_output=True, text=True)
        (tmp / "capture_check.json").write_text(check.stdout or check.stderr, encoding="utf-8")
        os.replace(tmp, dest)
        for s in same:
            s.update(status="superseded", superseded_reason=a.replace,
                     superseded_on=dt.datetime.now().isoformat(timespec="seconds"))
        manifest = read_json(dest / "bundle" / "manifest.json", {})
        row = {
            "scan_id": sid, "object": obj, "workflow": workflow, "pass_role": role, "round": a.round,
            "status": "active", "job_id": job["id"], "job_name": job.get("name"), "prompt": job.get("prompt") or "",
            "capture_group_id": capture.get("capture_group_id"), "pass_id": capture.get("pass_id"),
            "pass_index": capture.get("pass_index"), "replaces_pass_id": capture.get("replaces_pass_id"),
            "rgb_size": capture.get("rgb_size"), "recorded": manifest.get("started_at") or manifest.get("created"),
            "ingested": dt.datetime.now().isoformat(timespec="seconds"), "note": a.note or "",
            "recording_dir": str(dest.relative_to(root)), "tree_sha256": digest["tree_sha256"],
            "files": digest["files"], "bytes": digest["bytes"],
            "capture_check_exit": check.returncode,
        }
        if row["prompt"]:
            print(f"WARNING {sid}: Object name {row['prompt']!r} was set; it is a detection prompt, not a label")
        index["scans"].append(row)
        write_json(root / "index.json", index)
        print(f"{sid}: {job['id']} frozen ({digest['files']} files, {digest['bytes'] / 1e6:.0f} MB); "
              f"check {dest / 'thumb.jpg'}")
    return 0


def cmd_list(a) -> int:
    index = load_index(Path(a.root))
    for s in index["scans"]:
        print(f"{s['scan_id']:<40} {s.get('status', 'active'):<10} {s['job_id']:<24} {str(s.get('rgb_size')):<14}"
              f" group {str(s.get('capture_group_id'))[:8]} {s.get('note', '')}")
    return 0


# ---------------------------------------------------------------- scoring

def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, RECON_SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grip_boxes_m(obj: str, truth: Path = TRUTH) -> list[tuple[np.ndarray, np.ndarray]]:
    manifest = read_json(truth / "manifest.json")
    entry = next(o for o in manifest["objects"] if f"{o['id']:02d}_{o['name']}" == obj)
    boxes = []
    for f in entry["features"]:
        if f.get("type") == "region" and (f.get("role") == "grip" or f.get("exclude_from_scoring")):
            boxes.append(((np.array(f["lo_mm"]) - GRIP_MARGIN_MM) / 1000, (np.array(f["hi_mm"]) + GRIP_MARGIN_MM) / 1000))
    return boxes


def in_boxes(points: np.ndarray, boxes) -> np.ndarray:
    inside = np.zeros(len(points), bool)
    for lo, hi in boxes:
        inside |= np.all((points >= lo) & (points <= hi), axis=1)
    return inside


def surface_scores(model, reference, T, boxes, samples: int = 200000) -> dict:
    """Accuracy and completeness of the registered scan against the CAD, leaving out the grip boxes: CAD points in
    a box are dropped, and so are scan points whose nearest CAD point is in one (fingers, the hand)."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    from scanforge_server.handheld.recon import gt_eval  # noqa: PLC0415

    ref = gt_eval.sample_surface(reference.vertices, reference.faces, samples, 1)
    scan = gt_eval.apply(np.asarray(T), gt_eval.sample_surface(model.vertices, model.faces, samples, 2))
    keep_ref = ~in_boxes(ref, boxes)
    d_scan, nearest = cKDTree(ref).query(scan)
    acc = d_scan[keep_ref[nearest]]
    comp = cKDTree(scan).query(ref[keep_ref])[0]
    out = {"accuracy": gt_eval._stats(acc), "completeness": gt_eval._stats(comp),
           "grip_excluded_reference_share": float(1 - keep_ref.mean())}
    for t in (0.001, 0.002, 0.005):
        p, r = float((acc <= t).mean()), float((comp <= t).mean())
        out[f"fscore_{t * 1000:g}mm"] = 2 * p * r / (p + r) if p + r else 0.0
    return out


def score_model(model_path: Path, obj: str, out_dir: Path, truth: Path = TRUTH) -> dict:
    """Score one model against its CAD; writes compare.json, features.json and score.json into out_dir."""
    import trimesh  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    reference_path = truth / "reference" / f"{obj}.ply"
    model = trimesh.load(model_path, force="mesh", process=False)
    reference = trimesh.load(reference_path, force="mesh", process=False)
    compare = _load_script("compare_models").compare(model, reference)
    compare.update(model=str(model_path), reference=str(reference_path))
    write_json(out_dir / "compare.json", compare)
    boxes = grip_boxes_m(obj, truth)
    surfaces = {name: surface_scores(model, reference, compare[name]["T_reference_model"], boxes)
                for name in ("rigid", "similarity")}
    feat_out = out_dir / "features.json"
    feat_out.unlink(missing_ok=True)
    measured = truth / "measured" / f"{obj}.csv"
    proc = subprocess.run([sys.executable, str(RECON_SCRIPTS / "score_print.py"), str(model_path), "--manifest",
                           str(truth / "manifest.json"), "--object", obj, "--out", str(feat_out)]
                          + (["--measured", str(measured)] if measured.exists() else []),
                          capture_output=True, text=True)
    (out_dir / "features.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    features = read_json(feat_out) if proc.returncode == 0 else None
    rigid = surfaces["rigid"]
    status = "scored" if rigid["fscore_2mm"] >= SUSPECT_F2 else "registration_suspect"
    score = {
        "scorer": SCORER_VERSION, "object": obj, "model": str(model_path), "model_sha256": sha256_file(model_path),
        "inputs_sha256": {"reference": sha256_file(reference_path), "manifest": sha256_file(truth / "manifest.json"),
                          "measured": sha256_file(measured) if measured.exists() else None},
        "status": status, "features_status": "scored" if features else "failed", "surface_grip_excluded": surfaces,
        "surface_grip_included": {k: {kk: compare[k][kk] for kk in ("model_to_reference_mm", "reference_to_model_mm",
                                                                      "fscore_2mm")} for k in ("rigid", "similarity")},
        "size_error": compare["model_size_relative_to_reference"] - 1,
        "model_extent_mm": compare["model_extent_mm"], "reference_extent_mm": compare["reference_extent_mm"],
        "features": feature_summary(features, obj) if features else {"error": proc.stderr[-2000:]},
    }
    write_json(out_dir / "score.json", score)
    return score


def feature_summary(features: dict, obj: str) -> dict:
    counts: dict[str, int] = {}
    for f in features.get("features", []):
        counts[f.get("status", "?")] = counts.get(f.get("status", "?"), 0) + 1
    summaries = (features.get("summaries") or {}).get("as_measured") or {}
    errors = {k: {"n": v["n"], "mean": v["mean"], "p90_abs": v["p90"], "max_abs": v["max"]}
              for k, v in summaries.items() if isinstance(v, dict) and "n" in v}
    out = {"status_counts": counts, "errors": errors, "ladders": features.get("ladders"),
           "warnings": features.get("warnings", [])}
    if obj in SYMMETRIC:
        out["ambiguous_orientation"] = True
    return out


def headline(score: dict | None, run_row: dict) -> dict:
    row = {"status": run_row.get("status"), "minutes": run_row.get("minutes"), "pass_id": run_row.get("pass_id"),
           "tree_sha256": run_row.get("tree_sha256"), "reason": run_row.get("reason")}
    if run_row.get("status") == "model" and not score:
        row["status"] = "score_failed"
    if score and run_row.get("status") == "model":
        r = score["surface_grip_excluded"]["rigid"]
        row.update(status=score["status"] if score.get("features_status") == "scored" else score["status"] + "+features_failed",
                   acc_med_mm=r["accuracy"]["median_mm"], acc_p90_mm=r["accuracy"]["p90_mm"],
                   comp_med_mm=r["completeness"]["median_mm"], comp_p90_mm=r["completeness"]["p90_mm"],
                   f1mm=r["fscore_1mm"], f2mm=r["fscore_2mm"], size_err_pct=100 * score["size_error"],
                   model_sha256=score["model_sha256"])
        if score.get("features_status") == "scored":
            counts = score["features"].get("status_counts", {})
            row.update(feat_scored=counts.get("scored", 0),
                       feat_missing=sum(v for k, v in counts.items() if k not in ("scored", "not_supported")))
    return row


# ---------------------------------------------------------------- runs

def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout


def provenance(run_dir: Path) -> dict:
    diff = git("diff", "HEAD", "--binary")
    untracked = [p for p in git("ls-files", "--others", "--exclude-standard").splitlines() if p]
    (run_dir / "source.diff").write_text(diff, encoding="utf-8")
    snap = run_dir / "untracked"
    for rel in untracked:
        src = REPO / rel
        if src.is_file() and src.stat().st_size < 5_000_000:
            (snap / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, snap / rel)
    versions = {}
    for name in ("torch", "numpy", "open3d", "trimesh", "opencv-python"):
        try:
            from importlib.metadata import version  # noqa: PLC0415

            versions[name] = version(name)
        except Exception:  # noqa: BLE001
            versions[name] = None
    return {"commit": git("rev-parse", "HEAD").strip(), "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
            "dirty": bool(diff or untracked), "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
            "untracked": untracked, "python": platform.python_version(), "packages": versions,
            "scorer": SCORER_VERSION, "truth_sha256": truth_hashes()}


def busy_server_jobs() -> list[str]:
    try:
        jobs = production_job_dir("x").parent
    except Exception:  # noqa: BLE001
        return []
    busy = []
    for path in jobs.glob("*/job.json"):
        job = read_json(path, {})
        if job.get("status") in ("queued", "running"):
            busy.append(job.get("id", path.parent.name))
    return busy


def run_one(scan: dict, tier: str, run_dir: Path, base_dir: Path | None, sets: list[str], root: Path) -> dict:
    scan_dir = run_dir / scan["scan_id"]
    shutil.rmtree(scan_dir, ignore_errors=True)        # an unfinished attempt never seeds this one (caches, poses)
    scan_dir.mkdir(parents=True)
    started = time.time()
    row: dict = {"scan_id": scan["scan_id"], "pass_id": scan.get("pass_id"), "tree_sha256": scan["tree_sha256"],
                 "started": dt.datetime.now().isoformat(timespec="seconds")}
    model = None
    if tier == "production":
        job_dir = production_job_dir(scan["job_id"])
        status, reason = job_outcome(job_dir)
        model = job_model(job_dir)
        row.update(job_dir=str(job_dir), status=status, reason=reason)
    elif tier == "full":
        bundle = root / scan["recording_dir"] / "bundle"
        if tree_digest(bundle)["tree_sha256"] != scan["tree_sha256"]:
            raise SystemExit(f"{bundle} no longer matches its frozen digest; stop and inspect it")
        cmd = [sys.executable, "-m", "scanforge_server.cli", "run", str(bundle),
               "--handheld", "--jobs-dir", str(run_dir / "jobs"), "--name", scan["scan_id"]]
        log = scan_dir / "run.log"
        with open(log, "w", encoding="utf-8") as f:
            code = subprocess.run(cmd, cwd=SERVER, stdout=f, stderr=subprocess.STDOUT).returncode
        text = log.read_text(encoding="utf-8", errors="replace")
        found = re.findall(r"^job (\S+)", text, re.M)
        job_dir = run_dir / "jobs" / found[-1] if found else None
        status, reason = job_outcome(job_dir)
        model = job_model(job_dir) if job_dir else None
        row.update(cmd=cmd, exit_code=code, job_dir=str(job_dir) if job_dir else None, status=status, reason=reason,
                   log_tail=text[-1500:] if not model else None)
    elif tier == "recon":
        base = read_json(base_dir / scan["scan_id"] / "run_row.json") if base_dir else None
        if not base or not base.get("job_dir"):
            row.update(status="no_base", reason=f"no job folder for {scan['scan_id']} in {base_dir}")
        elif base.get("tree_sha256") != scan["tree_sha256"]:
            row.update(status="no_base", reason="the base run used a different recording for this scan id")
        else:
            out = scan_dir / "recon"
            cmd = [sys.executable, str(RECON_SCRIPTS / "evaluate_job.py"), base["job_dir"], str(out)]
            if sets:
                cmd += ["--set", *sets]                    # evaluate_job takes one --set with every assignment
            log = scan_dir / "run.log"
            with open(log, "w", encoding="utf-8") as f:
                code = subprocess.run(cmd, cwd=SERVER, stdout=f, stderr=subprocess.STDOUT).returncode
            text = log.read_text(encoding="utf-8", errors="replace")
            model = out / "model.glb" if code == 0 and (out / "model.glb").exists() else None
            refused = re.findall(r"NotReconstructable:?\s*(.*)", text)
            row.update(cmd=cmd, exit_code=code, base_job_dir=base["job_dir"],
                       status="model" if model else ("refused" if refused else "failed"),
                       reason=refused[-1].strip() if refused and not model else None,
                       log_tail=text[-1500:] if not model else None)
    row["minutes"] = round((time.time() - started) / 60, 2)
    row["model"] = str(model) if model else None
    return row


def score_run(run_dir: Path, scans: list[dict], *, rescore: bool = False) -> list[dict]:
    """Score every scan that has a finished run row. A scoring error is kept in score_error.json and never changes
    the run row, so a later rescore tries again."""
    results = []
    for scan in scans:
        scan_dir = run_dir / scan["scan_id"]
        row = read_json(scan_dir / "run_row.json")
        if row is None or not row.get("finished_ok"):
            continue
        score = None if rescore else read_json(scan_dir / "score.json")
        if row.get("status") == "model" and (score is None or score.get("scorer") != SCORER_VERSION):
            try:
                score = score_model(Path(row["model"]), scan["object"], scan_dir)
                (scan_dir / "score_error.json").unlink(missing_ok=True)
            except Exception as exc:  # noqa: BLE001  (a scoring failure is a row, not a crash of the run)
                (scan_dir / "score.json").unlink(missing_ok=True)
                score = None
                write_json(scan_dir / "score_error.json", {"error": repr(exc), "scorer": SCORER_VERSION})
        line = {"scan_id": scan["scan_id"], "object": scan["object"], "workflow": scan["workflow"],
                "pass_role": scan["pass_role"], "round": scan["round"], **headline(score, row)}
        results.append(line)
        print(format_row(line), flush=True)
    return results


RUN_IDENTITY = ("tier", "base", "sets", "commit", "diff_sha256", "untracked")


def cmd_run(a) -> int:
    root = Path(a.root)
    index = load_index(root)
    scans = active_scans(index, a.scans)
    if not scans:
        raise SystemExit("No active scans match")
    run_dir = root / "runs" / a.tag
    if run_dir.exists() and not a.resume:
        raise SystemExit(f"{run_dir} exists; choose a new tag, or --resume to finish it with the same code")
    base_dir = root / "runs" / a.base if a.base else None
    if a.tier == "recon" and not (base_dir and (base_dir / "results.json").exists()):
        raise SystemExit("--tier recon needs --base TAG of a finished run")
    if a.tier != "production":
        busy = busy_server_jobs()
        if busy and not a.allow_busy:
            raise SystemExit(f"The server is working on {', '.join(busy)}; wait (one GPU) or pass --allow-busy")
    here = {"tag": a.tag, "tier": a.tier, "base": a.base, "sets": a.set or [],
            "started": dt.datetime.now().isoformat(timespec="seconds"),
            "scans": {s["scan_id"]: s["tree_sha256"] for s in scans}}
    old = read_json(run_dir / "run.json")
    check = run_dir / ".provenance_check"
    check.mkdir(parents=True, exist_ok=True)
    now = {**here, **provenance(check)}
    if old:
        shutil.rmtree(check, ignore_errors=True)
        changed = [k for k in RUN_IDENTITY if old.get(k) != now.get(k)]
        changed += [s for s, d in here["scans"].items() if s in old["scans"] and old["scans"][s] != d]
        if changed:
            raise SystemExit(f"Cannot resume {a.tag}: changed since it started: {', '.join(changed)}")
        info = {**old, "scans": {**old["scans"], **here["scans"]}}
    else:
        for name in ("source.diff", "untracked"):
            if (check / name).exists():
                os.replace(check / name, run_dir / name)
        shutil.rmtree(check, ignore_errors=True)
        info = now
    write_json(run_dir / "run.json", info)
    for scan in scans:
        done = read_json(run_dir / scan["scan_id"] / "run_row.json")
        if done and done.get("finished_ok"):
            continue
        row = run_one(scan, a.tier, run_dir, base_dir, a.set or [], root)
        write_json(run_dir / scan["scan_id"] / "run_row.json", {**row, "finished_ok": True})
        print(f"{scan['scan_id']}: {row['status']} in {row['minutes']} min", flush=True)
    results = score_run(run_dir, scans)
    finish(run_dir, info, results, root)
    return 0


def cmd_rescore(a) -> int:
    root = Path(a.root)
    run_dir = root / "runs" / a.tag
    info = read_json(run_dir / "run.json")
    if info is None:
        raise SystemExit(f"No run {a.tag}")
    scans = [s for s in active_scans(load_index(root), a.scans) if s["scan_id"] in info["scans"]]
    results = score_run(run_dir, scans, rescore=True)
    finish(run_dir, {**info, "rescored": dt.datetime.now().isoformat(timespec="seconds"), "scorer": SCORER_VERSION},
           results, root)
    return 0


def finish(run_dir: Path, info: dict, results: list[dict], root: Path) -> None:
    """Merge these rows into the run's results (by scan id) and rewrite the ledger so it holds exactly one line per
    tag and scan: rescoring or resuming never duplicates or drops rows."""
    info = {**info, "finished": dt.datetime.now().isoformat(timespec="seconds")}
    write_json(run_dir / "run.json", info)
    merged = {r["scan_id"]: r for r in (read_json(run_dir / "results.json") or {}).get("results", [])}
    merged.update({r["scan_id"]: r for r in results})
    write_json(run_dir / "results.json", {"tag": info["tag"], "commit": info["commit"], "dirty": info["dirty"],
                                         "tier": info["tier"], "scorer": SCORER_VERSION,
                                         "results": [merged[k] for k in sorted(merged)]})
    ledger = root / "ledger.jsonl"
    keep = []
    if ledger.exists():
        for text in ledger.read_text(encoding="utf-8").splitlines():
            entry = json.loads(text) if text.strip() else None
            if entry and not (entry.get("tag") == info["tag"] and entry.get("scan_id") in merged):
                keep.append(text)
    keep += [json.dumps({"tag": info["tag"], "commit": info["commit"][:10], "dirty": info["dirty"],
                         "tier": info["tier"], "scorer": SCORER_VERSION, **merged[k]}, default=_plain)
             for k in sorted(merged)]
    tmp = ledger.with_suffix(".tmp")
    tmp.write_text("\n".join(keep) + "\n", encoding="utf-8")
    os.replace(tmp, ledger)
    print(f"results: {run_dir / 'results.json'}")


# ---------------------------------------------------------------- report

def fmt(value, digits=2) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def format_row(line: dict) -> str:
    return f"{line['scan_id']:<40} " + " ".join(f"{fmt(line.get(k)):>10}" for k in HEADLINE)


LOWER_BETTER = {"acc_med_mm", "acc_p90_mm", "comp_med_mm", "comp_p90_mm", "feat_missing", "minutes"}


def cmd_report(a) -> int:
    root = Path(a.root)
    tags = [t for t in a.tags.split(",") if t]
    runs = {t: {r["scan_id"]: r for r in (read_json(root / "runs" / t / "results.json") or {}).get("results", [])}
            for t in tags}
    ids = sorted({sid for rows in runs.values() for sid in rows})
    if a.scans:
        ids = [i for i in ids if any(fnmatch.fnmatch(i, p) or p in i for p in a.scans.split(","))]
    out = [f"# Composite benchmark: {' vs '.join(tags)}", ""]
    for t in tags:
        info = read_json(root / "runs" / t / "run.json") or {}
        out.append(f"- `{t}`: tier {info.get('tier')}, commit {str(info.get('commit'))[:10]}"
                   f"{' (dirty)' if info.get('dirty') else ''}, base {info.get('base')}, sets {info.get('sets')}")
    out += ["", "Rigid, grip excluded. acc = scan to CAD, comp = CAD to scan (mm); F at 1 / 2 mm; size from the "
            "free-scale fit.", ""]
    keys = ["status", "acc_med_mm", "acc_p90_mm", "comp_med_mm", "comp_p90_mm", "f1mm", "f2mm", "size_err_pct",
            "feat_scored", "feat_missing"]
    out.append("| scan | tag | " + " | ".join(keys) + " |")
    out.append("|---|---|" + "---|" * len(keys))
    for sid in ids:
        for t in tags:
            r = runs[t].get(sid)
            out.append(f"| {sid} | {t} | " + " | ".join(fmt(r.get(k)) if r else "not run" for k in keys) + " |")
        if len(tags) == 2 and all(sid in runs[t] for t in tags):
            a0, b0 = runs[tags[0]][sid], runs[tags[1]][sid]
            if a0.get("tree_sha256") != b0.get("tree_sha256"):
                out.append(f"| {sid} | Δ | not comparable: the two runs used different recordings |" + " |" * (len(keys) - 1))
                continue
            deltas = []
            for k in keys[1:]:
                if isinstance(a0.get(k), (int, float)) and isinstance(b0.get(k), (int, float)):
                    d = b0[k] - a0[k]
                    if k == "size_err_pct":                # closer to zero is better, either sign
                        better = abs(b0[k]) < abs(a0[k])
                    else:
                        better = (d < 0) if k in LOWER_BETTER else (d > 0)
                    deltas.append(f"{d:+.2f}{'' if abs(d) < 1e-9 else (' ✓' if better else ' ✗')}")
                else:
                    deltas.append("-")
            out.append(f"| {sid} | Δ | {a0.get('status')} → {b0.get('status')} | " + " | ".join(deltas) + " |")
    if len(tags) == 2:
        out += ["", "Repeat check: the same change measured on independent takes (rounds) of one object and workflow.",
                "", "| object / workflow / pass | rounds | Δ acc med | Δ comp med | Δ F@2mm |", "|---|---|---|---|---|"]
        groups: dict[str, list[str]] = {}
        for sid in ids:
            m = re.match(r"r(\d+)_(.+)$", sid)
            if m:
                groups.setdefault(m.group(2), []).append(sid)
        for key, sids in groups.items():
            ds = {k: [] for k in ("acc_med_mm", "comp_med_mm", "f2mm")}
            for sid in sids:
                a0, b0 = runs[tags[0]].get(sid, {}), runs[tags[1]].get(sid, {})
                if a0.get("tree_sha256") != b0.get("tree_sha256"):
                    continue
                for k in ds:
                    if isinstance(a0.get(k), (int, float)) and isinstance(b0.get(k), (int, float)):
                        ds[k].append(b0[k] - a0[k])
            out.append(f"| {key} | {len(sids)} | " + " | ".join(", ".join(f"{d:+.2f}" for d in v) or "-"
                                                               for v in ds.values()) + " |")
    text = "\n".join(out) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(ROOT))
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ingest")
    p.add_argument("jobs", nargs="+")
    p.add_argument("--object", required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--note")
    p.add_argument("--replace", metavar="REASON")
    sub.add_parser("list")
    p = sub.add_parser("run")
    p.add_argument("--tag", required=True)
    p.add_argument("--tier", choices=["production", "full", "recon"], required=True)
    p.add_argument("--base")
    p.add_argument("--scans")
    p.add_argument("--set", action="append")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-busy", action="store_true")
    p = sub.add_parser("rescore")
    p.add_argument("--tag", required=True)
    p.add_argument("--scans")
    p = sub.add_parser("report")
    p.add_argument("--tags", required=True)
    p.add_argument("--scans")
    p.add_argument("--out")
    a = ap.parse_args(argv)
    return {"ingest": cmd_ingest, "list": cmd_list, "run": cmd_run, "rescore": cmd_rescore,
            "report": cmd_report}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
