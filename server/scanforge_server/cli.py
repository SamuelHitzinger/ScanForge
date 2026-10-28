"""Command line: run a reconstruction without the web app (used for testing/benchmarks).

    python -m scanforge_server.cli run <photos_dir|video|zip> --prompt "blue mug" [--quality max]
    python -m scanforge_server.cli run <recording.zip|recording_dir> --handheld
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from .jobs import JobStore, Worker


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("source", type=Path)
    r.add_argument("--prompt", default="")
    r.add_argument("--name", default="")
    r.add_argument("--quality", default="high", choices=["high", "max"])
    r.add_argument("--jobs-dir", type=Path, default=None)
    r.add_argument("--handheld", action="store_true",
                   help="source is a handheld scanforge-rgbd recording (zip or folder)")
    rs = sub.add_parser("resume", help="re-run an existing job from a stage")
    rs.add_argument("job_id")
    rs.add_argument("--from-stage", default=None)
    rs.add_argument("--only", default=None, help="comma-separated stages to re-run, nothing else")
    rs.add_argument("--set", action="append", default=[], help="job field=value (e.g. no_crop=true)")
    args = ap.parse_args()

    if args.cmd == "resume":
        store = JobStore()
        changes = {}
        for kv in args.set:
            k, v = kv.split("=", 1)
            changes[k] = {"true": True, "false": False}.get(v.lower(), v)
        if changes:
            store.update(args.job_id, changes)
        if args.from_stage:
            store.reset_from(args.job_id, args.from_stage)
        for stage in filter(None, (args.only or "").split(",")):
            (store.dir(args.job_id) / "stages" / f"{stage.strip()}.done").unlink(missing_ok=True)
        follow(store, args.job_id)
        return

    store = JobStore(args.jobs_dir)
    src: Path = args.source
    if args.handheld:
        run_handheld(store, src, args)
        return
    if src.is_dir():
        kind = "photos"
        files = sorted(p for p in src.iterdir() if p.is_file())
    elif src.suffix.lower() == ".zip":
        kind, files = "native", [src]
    else:
        kind, files = "video", [src]
    job = store.create(args.name or src.stem, kind, args.prompt, args.quality, auto_confirm=True)
    up = store.dir(job["id"]) / "upload" / "cli"
    up.mkdir(parents=True)
    for f in files:
        shutil.copyfile(f, up / f.name)
    print("job", job["id"], "files", len(files))
    follow(store, job["id"])


def run_handheld(store: JobStore, src: Path, args) -> None:
    """A handheld recording: copied into a new job, checked like POST /start, then processed."""
    from .handheld import bundle as hb
    from .handheld import stages as hh_stages
    if src.is_dir():
        try:
            root = hb.find_root(src)  # copy only the recording, not whatever surrounds it
        except hb.BundleError as e:
            raise SystemExit(str(e))
    elif src.is_file() and src.suffix.lower() == ".zip":
        root = None
    else:
        raise SystemExit("--handheld needs a recording .zip or folder")
    job = store.create(args.name or src.stem, "handheld", args.prompt, args.quality, auto_confirm=True)
    d = store.dir(job["id"])
    if root is not None:
        shutil.copytree(root, d / "bundle" / root.name)
    else:
        (d / "upload" / "cli").mkdir(parents=True)
        shutil.copyfile(src, d / "upload" / "cli" / src.name)
    print("job", job["id"], "handheld recording", src.name)
    if not hh_stages.prepare(store, job["id"]):
        print("result: failed", store.get(job["id"])["error"])
        print("job dir:", d)
        raise SystemExit(1)
    follow(store, job["id"])


def follow(store: JobStore, job_id: str) -> None:
    worker = Worker(store)
    worker.enqueue(job_id)
    job = {"id": job_id}
    last = None
    while True:
        time.sleep(2)
        j = store.get(job["id"])
        line = f"{j['status']:9s} {j['progress'] * 100:5.1f}% {j.get('stage_text', '')}"
        if line != last:
            print(line, flush=True)
            last = line
        if j["status"] in ("done", "failed", "cancelled", "review"):
            break
    print("result:", j["status"], j.get("error") or "", j.get("warnings"))
    print("job dir:", store.dir(job["id"]))


if __name__ == "__main__":
    main()
