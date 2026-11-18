"""Pack calibrated sensor exports and replay the actual portable Swift stationary tracker."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[4]


def pack(source, output):
    import cv2
    import numpy as np

    meta = json.loads((source / "frames.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "sensor.bin").open("wb") as handle:
        for row in meta["frames"]:
            stem = source / f"{row['id']:06d}"
            image = cv2.imread(str(stem.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
            depth = np.asarray(np.load(stem.with_suffix(".npy"), allow_pickle=False), dtype="<f4")
            if image is None or image.shape[::-1] != tuple(meta["size"]):
                raise ValueError(f"Image dimensions differ on {stem}")
            row.update(raw_offset=handle.tell(), depth_size=list(depth.shape[::-1]))
            image.tofile(handle)
            depth.tofile(handle)
    (output / "frames.json").write_text(json.dumps(meta, allow_nan=False), encoding="utf-8")
    print(json.dumps(dict(packed=len(meta["frames"]), bytes=(output / "sensor.bin").stat().st_size)))


def run(source, output, compiler, limit, stride):
    lab = ROOT / "ScanForge/Lab"
    sources = [lab / f"{name}.swift" for name in ("CalibratedDistance", "SurfaceCoveragePolicy", "VisualFeatureTracking",
                                                "RGBDWindowOptimizer", "StationaryVisualTracker", "StationaryImageDepth")]
    sources.append(ROOT / "server/scripts/coverage/swift/StationaryReplay.swift")
    with tempfile.TemporaryDirectory(prefix="scanforge-stationary-") as directory:
        executable = Path(directory) / "stationary-replay"
        subprocess.run([compiler, "-O", "-o", str(executable), *map(str, sources)], check=True)
        with output.open("w", encoding="utf-8") as handle:
            subprocess.run([str(executable), str(source), str(limit), str(stride)], stdout=handle, check=True)


def evaluate(source, telemetry, registration):
    import numpy as np
    from stationary_replay import compare, percentile

    meta = json.loads((source / "frames.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in telemetry.read_text(encoding="utf-8").splitlines() if line]
    stamps = {r["id"]: r["time"] for r in rows}
    poses = {r["id"]: np.array(r["T_cam_map"]).reshape(4, 4) for r in rows if r.get("T_cam_map") is not None}
    if not rows:
        raise ValueError("The Swift replay has no samples")
    full_scan = meta["frames"][-1]["time"] - rows[-1]["time"] <= .35
    scan = meta["scan"] if full_scan else [meta["scan"][0], rows[-1]["time"]]
    stamps_ok = [scan[0], *(stamps[i] for i in poses), scan[1]]
    modes = Counter(("depth_available_" if r["geometry_available"] else "no_coverable_depth_") + r["mode"] for r in rows)
    elapsed = [r["host_tracking_ms"] for r in rows]
    loops = [r for r in rows if "revisited_time" in r and r["time"]-r["revisited_time"] >= 4]
    return dict(status="host_Swift_offline_not_iPhone", sample_counts=meta["counts"], replayed=len(rows), tracked=len(poses),
        longest_no_pose_s=float(max(np.diff(stamps_ok))), modes=dict(modes),
        host_tracking_median_ms=percentile(elapsed, 50), host_tracking_p90_ms=percentile(elapsed, 90),
        old_view_links=len(loops), old_view_depth_residual_p90_m=percentile([r["depth_residual_m"] for r in loops], 90),
        comparison=compare(poses, stamps, scan, registration))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    cmd = modes.add_parser("pack")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("output", type=Path)
    cmd = modes.add_parser("run")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("output", type=Path)
    cmd.add_argument("--swiftc", default="swiftc")
    cmd.add_argument("--limit", type=int, default=0)
    cmd.add_argument("--stride", type=int, default=1)
    cmd = modes.add_parser("evaluate")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("telemetry", type=Path)
    cmd.add_argument("registration", type=Path)
    cmd.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "pack":
        pack(args.source, args.output)
    elif args.mode == "run":
        if args.limit < 0 or args.stride < 1:
            parser.error("limit must be nonnegative and stride positive")
        run(args.source, args.output, args.swiftc, args.limit, args.stride)
    else:
        report = json.dumps(evaluate(args.source, args.telemetry, args.registration), indent=2, allow_nan=False) + "\n"
        if args.out:
            args.out.write_text(report, encoding="utf-8")
        print(report, end="")
