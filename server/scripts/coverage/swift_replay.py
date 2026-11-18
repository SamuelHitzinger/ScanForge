"""Replay the production Swift coverage geometry with exact recorded RGB/depth stamps.

The export step uses the server's Python environment. The run step needs Swift 5.9+
and only the Python standard library. See swift/README.md for the commands and limits.
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import json
import math
import platform
import subprocess
import sys
import tempfile


SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]


def export(bundle_path: Path, output: Path, every: int, fps: float) -> None:
    sys.path.insert(0, str(REPO / "server"))
    import numpy as np
    from scanforge_server.handheld.bundle import Bundle

    bundle = Bundle.load(bundle_path)
    phase = next((p for p in bundle.phases if p.get("name") == "scan"), None)
    if phase is None:
        raise ValueError("No scan phase in the recording")
    output.mkdir(parents=True, exist_ok=True)
    recent: deque[dict] = deque(maxlen=8)
    depth_callbacks = paired = inline_calibration = 0
    max_abs_delta = 0.0
    offset = 0
    rgb_keys = ("id", "K", "K_ref", "K_pixel_origin", "attitude", "motion_association_error_s", "roi")
    with ((output / "rows.jsonl").open("w", encoding="utf8", newline="\n") as rows,
          (output / "depth.bin").open("wb") as raw):
        for callback in bundle.frames:
            rgb_time, depth_time = callback.get("t_rgb"), callback.get("t_depth")
            callback_time = rgb_time if rgb_time is not None else depth_time
            if callback_time is None or not phase["t0"] <= callback_time <= phase["t1"]:
                continue
            if rgb_time is not None and callback.get("seg") is not None and (not recent or rgb_time > recent[-1]["t_rgb"]):
                recent.append(callback)
            while recent and callback_time - recent[0]["t_rgb"] > 0.2:
                recent.popleft()
            if depth_time is None or callback.get("chunk") is None:
                continue
            depth_callbacks += 1
            if (depth_callbacks - 1) % every or not recent:
                continue
            match = min(recent, key=lambda candidate: abs(candidate["t_rgb"] - depth_time))
            period = match.get("rgb_sample_duration_s")
            if not isinstance(period, (int, float)) or not math.isfinite(period) or period <= 0:
                period = 1 / fps
            delta = match["t_rgb"] - depth_time
            if abs(delta) > min(0.025, period / 2) + 1e-9:
                continue
            depth = bundle.depth(callback)
            if depth is None:
                continue
            array = np.asarray(depth, dtype="<f4")
            payload = array.tobytes(order="C")
            row = {k: match[k] for k in rgb_keys if k in match}
            row.update(t_rgb=match["t_rgb"], t_depth=depth_time, callback_rgb_time=rgb_time,
                       shape=array.shape, raw_offset=offset, raw_size=len(payload))
            if "depth_cal" in callback:
                row["depth_cal"] = callback["depth_cal"]
                inline_calibration += 1
            distance = callback.get("roi_depth") or {}
            distance_rgb_time = distance.get("roi_rgb_pts")
            if isinstance(distance_rgb_time, (int, float)) and abs(distance_rgb_time - match["t_rgb"]) <= 1e-6:
                row["roi_depth"] = distance
            rows.write(json.dumps(row, allow_nan=False) + "\n")
            raw.write(payload)
            offset += len(payload)
            paired += 1
            max_abs_delta = max(max_abs_delta, abs(delta))
    metadata = dict(scan_depth_callbacks=depth_callbacks, sample_every=every, paired_frames=paired,
                    inline_depth_calibration_frames=inline_calibration, max_rgb_depth_delta_s=max_abs_delta)
    (output / "export.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
    print(json.dumps(metadata))


def run(data: Path | None, compiler: str, output: Path | None) -> None:
    sources = [REPO / "ScanForge/Lab" / f"{name}.swift" for name in (
        "CalibratedDistance", "SurfaceCoveragePolicy", "SurfaceMeshFusion", "VisualFeatureTracking", "RGBDWindowOptimizer",
        "StationaryVisualTracker", "StationaryImageDepth", "MetricRigidAlignment", "MetricPoseGraph", "ObjectCoverageGraph",
        "ObjectPlaneTracking", "ObjectVisualTracker")]
    sources += [REPO / "ScanForge/Handheld/Live" / f"SurfaceCoverage{name}.swift" for name in ("Depth", "Geometry", "Tracker")]
    sources.append(REPO / "ScanForge/Handheld/Live/CaptureSurfaceMesh.swift")
    sources.append(SCRIPT_DIR / "swift/Replay.swift")
    linux = platform.system() == "Linux"
    if not linux and platform.system() != "Darwin":
        raise ValueError("Run the Swift harness on macOS or Linux/WSL")
    with tempfile.TemporaryDirectory(prefix="scanforge-coverage-") as directory:
        scratch = Path(directory)
        build_sources = []
        for source in sources:
            text = source.read_text(encoding="utf8")
            if linux:
                text = text.replace("import simd\n", "").replace("import CoreGraphics\n", "")
            clone = scratch / source.name
            clone.write_text(text, encoding="utf8")
            build_sources.append(clone)
        if linux:
            build_sources.append(SCRIPT_DIR / "swift/LinuxSimd.swift")
        exe = scratch / "replay"
        subprocess.run([compiler, "-O", *map(str, build_sources), "-o", str(exe)], check=True)
        args = [str(exe)] + ([str(data.resolve())] if data else [])
        if output:
            with output.open("w", encoding="utf8") as handle:
                subprocess.run(args, stdout=handle, check=True)
        else:
            subprocess.run(args, check=True)


def compare(telemetry: Path, registration: Path) -> None:
    """Compare exact matching trusted frame IDs with rotation and translation at scale one."""
    import numpy as np

    with np.load(registration) as source:
        reference = {int(i): np.linalg.inv(transform) for i, transform, trusted in
                     zip(source["frame_ids"], source["T_CO"], source["trusted"]) if trusted}
    with telemetry.open(encoding="utf8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    matches = [row for row in rows if row["id"] in reference and row["live_pose"]["tracking"]]
    metrics = {"matched_trusted_poses": len(matches), "reference_trusted_poses": len(reference)}
    if len(matches) >= 5:
        tracked = np.asarray([row["live_pose"]["camera_to_map"] for row in matches]).reshape(-1, 4, 4)
        truth = np.asarray([reference[row["id"]] for row in matches])
        a, b = tracked[:, :3, 3], truth[:, :3, 3]
        a_mean, b_mean = a.mean(axis=0), b.mean(axis=0)
        u, _, vt = np.linalg.svd((b - b_mean).T @ (a - a_mean))
        orthogonal = np.eye(3)
        orthogonal[2, 2] = np.linalg.det(u @ vt)
        rotation = u @ orthogonal @ vt
        aligned = (a - a_mean) @ rotation.T + b_mean
        distances = np.linalg.norm(aligned - b, axis=1)
        relative = (rotation @ tracked[:, :3, :3]) @ truth[:, :3, :3].transpose(0, 2, 1)
        angles = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        span = matches[-1]["rgb_time"] - matches[0]["rgb_time"]
        metrics.update(matched_span_s=span, aligned_position_rms_m=float(np.sqrt(np.mean(distances**2))),
                       aligned_position_p90_m=float(np.percentile(distances, 90)),
                       aligned_rotation_median_deg=float(np.median(angles)),
                       aligned_rotation_p90_deg=float(np.percentile(angles, 90)),
                       endpoint_displacement_error_m=float(np.linalg.norm((aligned[-1] - aligned[0]) - (b[-1] - b[0]))))
    print(json.dumps(metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    extraction = sub.add_parser("export", help="prepare a scan-phase recording")
    extraction.add_argument("bundle", type=Path)
    extraction.add_argument("output", type=Path)
    extraction.add_argument("--every", type=int, default=3)
    extraction.add_argument("--fps", type=float, default=30)
    playback = sub.add_parser("run", help="run the synthetic regression and optionally replay real depth")
    playback.add_argument("--data", type=Path)
    playback.add_argument("--swiftc", default="swiftc")
    playback.add_argument("--output", type=Path)
    comparison = sub.add_parser("compare", help="compare tracked poses with a trusted PC registration")
    comparison.add_argument("telemetry", type=Path)
    comparison.add_argument("registration", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        if args.every < 1 or not math.isfinite(args.fps) or args.fps <= 0:
            parser.error("--every and --fps must be positive")
        export(args.bundle, args.output, args.every, args.fps)
    elif args.command == "run":
        run(args.data, args.swiftc, args.output)
    else:
        compare(args.telemetry, args.registration)


if __name__ == "__main__":
    main()
