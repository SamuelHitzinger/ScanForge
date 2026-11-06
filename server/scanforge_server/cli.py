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
    saved = sub.add_parser("reconstruct-saved", help="fast CPU reconstruction/evaluation using a saved job's selected poses")
    saved.add_argument("job_dir", type=Path)
    saved.add_argument("--out", required=True, type=Path, help="new result directory outside the source job")
    saved.add_argument("--voxel-mm", type=float, default=1.)
    saved.add_argument("--truncation-mm", type=float, default=5.)
    saved.add_argument("--free-space", action="store_true", help="apply conservative measured-background constraints")
    saved.add_argument("--free-space-boundary-px", type=int, default=4)
    saved.add_argument("--free-space-weight", type=float, default=.1)
    saved.add_argument("--all-views", action="store_true", help="also build a separate final model with all valid views")
    saved.add_argument("--no-recolour", action="store_true", help="keep integrated RGB instead of visible-view reprojection")
    saved.add_argument("--max-eval", type=int, default=48)
    saved.add_argument("--threads", type=int, default=4, help="CPU thread limit; avoids oversubscribing small reconstruction kernels")
    bench = sub.add_parser("benchmark-capture", help="read-only CPU capture/input diagnostics from original recording RGB-D")
    bench.add_argument("source", type=Path, help="recording or job directory (no extraction or production re-ingest)")
    bench.add_argument("--out", required=True, type=Path, help="new output directory outside the source; refuses overwrite")
    bench.add_argument("--max-pairs", type=int, default=4)
    bench.add_argument("--downsample-side", type=int, default=640)
    bench.add_argument("--features", type=int, default=2000)
    args = ap.parse_args()

    if args.cmd == "benchmark-capture":
        import json
        from .handheld.capture_benchmark import benchmark_capture
        report = benchmark_capture(args.source, args.out, max_pairs=args.max_pairs,
            downsample_side=args.downsample_side, feature_budget=args.features)
        print(json.dumps(dict(output=str(args.out.resolve()), observations=len(report['observations']),
                              registration_pairs=len(report['registration']), seconds=report['seconds']), indent=2))
        return

    if args.cmd == "reconstruct-saved":
        import json
        if args.threads < 1:
            ap.error("--threads must be positive")
        # Load native libraries before threadpoolctl discovers their thread pools.
        import open3d  # noqa: F401
        from threadpoolctl import threadpool_limits
        from .handheld.reconstruct_saved import reconstruct_job
        from .handheld.poses.rgbd_fusion import FusionParams
        with threadpool_limits(limits=args.threads):
            result = reconstruct_job(args.job_dir, args.out,
                                     params=FusionParams(voxel_m=args.voxel_mm / 1000,
                                                         truncation_m=args.truncation_mm / 1000,
                                                         integrate_free_space=args.free_space,
                                                         free_space_boundary_px=args.free_space_boundary_px,
                                                         free_space_weight=args.free_space_weight),
                                     all_views=args.all_views, recolour=not args.no_recolour,
                                     max_eval=args.max_eval)
        print(json.dumps({"output": str(args.out.resolve()), "seconds": result["seconds"],
                          "comparison_to_previous": result["comparison_to_previous"],
                          "source_registration_status": (result["source_registration"] or {}).get("status"),
                          "candidate_metrics": result["candidate_metrics"]}, indent=2))
        return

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
