"""Handheld v2 preparation; no mesh reconstruction or legacy resumes."""

import argparse
import json
from pathlib import Path
import shutil
import time
from .jobs import JobStore, Worker
from .handheld import stages


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("source", type=Path)
    r.add_argument("--name", default="")
    r.add_argument("--prompt", default="")
    r.add_argument("--jobs-dir", type=Path)
    r.add_argument("--handheld", action="store_true")
    r = sub.add_parser("resume")
    r.add_argument("job_id")
    r.add_argument("--from-stage", choices=["ingest", "segmentation", "review"])
    r = sub.add_parser("benchmark-capture")
    r.add_argument("source", type=Path)
    r.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.command == "benchmark-capture":
        from .handheld.capture_benchmark import benchmark_capture

        report = benchmark_capture(a.source, a.out)
        print(json.dumps({"output": str(a.out), "seconds": report["seconds"]}))
        return
    store = JobStore(getattr(a, "jobs_dir", None))
    if a.command == "run":
        source = a.source.resolve()
        if source.is_dir():
            from .handheld.bundle import Bundle

            Bundle.load(source)
        elif source.suffix.lower() != ".zip" or not source.is_file():
            p.error("Use a handheld recording folder or ZIP")
        job = store.create(a.name or source.stem, "handheld", a.prompt)
        root = store.dir(job["id"])
        if source.is_dir():
            shutil.copytree(source, root / "bundle")
        else:
            shutil.copyfile(source, root / "upload" / "recording.zip")
    else:
        job = store.get(a.job_id)
        if not stages.is_active(job):
            p.error("Legacy scans are read-only in v2")
        if a.from_stage:
            store.reset_from(job["id"], a.from_stage)
    if not stages.prepare(store, job["id"]):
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


if __name__ == "__main__":
    main()
