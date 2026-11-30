"""Handheld v2: ingest, segmentation and the 3D model; no legacy resumes."""

import argparse
import json
from pathlib import Path
import shutil
import threading
import time
from .jobs import RECONSTRUCTION, JobStore, Worker, model_enabled
from .handheld import stages
from .handheld import scan_request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("source", type=Path)
    r.add_argument("--name", default="")
    r.add_argument("--prompt", default="")
    r.add_argument("--jobs-dir", type=Path)
    r.add_argument("--handheld", action="store_true")
    r.add_argument("--no-model", action="store_true", help="end with the dataset; skip the 3D model")
    r = sub.add_parser("resume")
    r.add_argument("job_id")
    r.add_argument("--from-stage", choices=["ingest", "segmentation", "reconstruction"])
    r = sub.add_parser("reconstruct", help="rebuild only the 3D model of a finished scan")
    r.add_argument("job_id")
    r.add_argument("--segment", choices=["focus", "background", "occluder"])
    r.add_argument("--jobs-dir", type=Path)
    r = sub.add_parser("benchmark-capture")
    r.add_argument("source", type=Path)
    r.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("join", help="join the models of two passes of one object (a flip pass); SCAN-MODES.md M4")
    r.add_argument("first", type=Path, help="job folder of the first pass")
    r.add_argument("second", type=Path, help="job folder of the second pass")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--any-group", action="store_true", help="join jobs that are not passes of one capture group")
    a = p.parse_args()
    if a.command == "join":
        from .handheld.join_passes import join_passes_cli

        raise SystemExit(join_passes_cli(a.first, a.second, a.out, a.any_group))
    if a.command == "benchmark-capture":
        from .handheld.capture_benchmark import benchmark_capture

        report = benchmark_capture(a.source, a.out)
        print(json.dumps({"output": str(a.out), "seconds": report["seconds"]}))
        return
    store = JobStore(getattr(a, "jobs_dir", None))
    if a.command == "reconstruct":
        return reconstruct(p, store, a.job_id, a.segment)
    if a.command == "run":
        source = a.source.resolve()
        if source.is_dir():
            from .handheld.bundle import Bundle

            Bundle.load(source)
        elif source.suffix.lower() != ".zip" or not source.is_file():
            p.error("Use a handheld recording folder or ZIP")
        job = store.create(a.name or source.stem, "handheld", a.prompt)
        if a.no_model:
            job = store.update(job["id"], {"reconstruction": {**job["reconstruction"], "enabled": False}})
        root = store.dir(job["id"])
        if source.is_dir():
            shutil.copytree(source, root / "bundle")
        else:
            shutil.copyfile(source, root / "upload" / "recording.zip")
    else:
        job = store.get(a.job_id)
        if not stages.is_active(job):
            p.error("Legacy scans are read-only in v2")
        if a.from_stage == RECONSTRUCTION[0] and not model_enabled(job):
            p.error("This scan has no model stage; use `reconstruct JOB_ID` to add one")
        if a.from_stage:
            store.reset_from(job["id"], a.from_stage)
    if not scan_request.prepare_and_admit(store, job["id"], stages.prepare):
        p.error(store.get(job["id"])["error"])
    Worker(store).enqueue(job["id"])
    print("job", job["id"])
    while True:
        time.sleep(0.2)
        current = store.get(job["id"])
        if current["status"] not in ("queued", "running"):
            break
    print(current["status"], current.get("error") or current.get("stage_text"))
    if current["status"] == "failed":
        raise SystemExit(1)


def reconstruct(p, store, job_id, segment):
    """Run only the model stage of a finished job through the worker's own code path, so its
    provenance record, revision folder and pointer are the ones the server would write."""
    try:
        job = store.get(job_id)
    except KeyError:
        p.error(f"No such job {job_id}")
    if not stages.is_active(job):
        p.error("Legacy scans are read-only in v2")
    if job["status"] != "done":
        p.error("The scan's segmented data is not ready (status: " + job["status"] + ")")
    try:
        job = store.request_model(job_id, segment)
    except scan_request.RequestError as exc:
        p.error(exc.message)
    store.update(job_id, {"status": "queued", "error": None})
    print("job", job_id, "segment", job["reconstruction"]["segment"])
    worker = Worker(store, start=False)
    thread = threading.Thread(target=worker._process, args=(job_id, RECONSTRUCTION[0]), daemon=True)
    thread.start()
    shown = None
    try:
        while thread.is_alive():
            thread.join(0.5)
            current = store.get(job_id)
            line = f"{current.get('progress', 0) * 100:5.1f}% {current.get('stage_text') or ''}"
            if line != shown:
                print(line, flush=True)
                shown = line
    except KeyboardInterrupt:
        worker.cancel(job_id)
        thread.join()
    current = store.get(job_id)
    model = current.get("model") or {}
    print(current["status"], current.get("error") or model.get("reason") or current.get("stage_text"))
    if model.get("status") == "ready":
        print("model", store.dir(job_id) / model["report"])
    if current["status"] != "done" or model.get("status") != "ready":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
