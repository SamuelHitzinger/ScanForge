"""Exercise the actual Swift image frontend on reduced calibrated recording images.

Export and compare use the server environment (OpenCV). Run uses the Python standard
library and Swift on Linux/WSL or macOS. Timing is host CPU evidence, not iPhone timing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def export(source: Path, destination: Path, limit: int):
    import cv2
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(source.glob("[0-9]*.png"))[:limit]:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Unreadable grayscale frame {path}")
        file = path.stem + ".gray"
        image.tofile(destination / file)
        rows.append(dict(id=int(path.stem), width=image.shape[1], height=image.shape[0], file=file))
    if not rows:
        raise ValueError("No numbered calibrated PNG frames")
    (destination / "images.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf8")
    print(json.dumps(dict(exported=len(rows), source=str(source), destination=str(destination))))


def run(source: Path, output: Path, compiler: str):
    with tempfile.TemporaryDirectory(prefix="scanforge-visual-") as directory:
        executable = Path(directory) / "visual-replay"
        subprocess.run([compiler, "-O", "-o", str(executable),
                        str(ROOT / "ScanForge/Lab/VisualFeatureTracking.swift"),
                        str(ROOT / "server/scripts/coverage/swift/VisualReplay.swift")], check=True)
        with output.open("w", encoding="utf8") as handle:
            subprocess.run([str(executable), str(source)], stdout=handle, check=True)


def compare(source: Path, telemetry: Path):
    import cv2
    import numpy as np
    entries = json.loads((source / "images.json").read_text(encoding="utf8"))
    images = {row["id"]: np.fromfile(source / row["file"], np.uint8).reshape(row["height"], row["width"])
              for row in entries}
    rows = [json.loads(line) for line in telemetry.read_text(encoding="utf8").splitlines() if line]
    distances, all_tracks, common = [], 0, 0
    cv2.setNumThreads(1)
    for row in rows:
        if not row.get("tracks"):
            continue
        a, b = images[row["previous_id"]], images[row["id"]]
        points = np.asarray([t["from"] for t in row["tracks"]], np.float32)
        swift = np.asarray([t["to"] for t in row["tracks"]], float)
        forward, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(11, 11), maxLevel=3)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, forward, None, winSize=(11, 11), maxLevel=3)
        good = (ok.ravel() == 1) & (valid.ravel() == 1) & (np.linalg.norm(back - points, axis=1) <= 1)
        distances.extend(np.linalg.norm(forward[good] - swift[good], axis=1).tolist())
        all_tracks += len(points)
        common += int(good.sum())
    latency = np.array([row["elapsed_ms"] for row in rows])
    return dict(status="implementation_agreement_not_ground_truth", frames=len(rows), swift_tracks=all_tracks,
                tracks_also_accepted_by_opencv=common,
                agreement_median_px=float(np.median(distances)) if distances else None,
                agreement_p90_px=float(np.percentile(distances, 90)) if distances else None,
                host_latency_median_ms=float(np.median(latency)), host_latency_p90_ms=float(np.percentile(latency, 90)),
                timing_scope="host_release_Swift_pyramid_detect_and_bidirectional_LK_not_iPhone")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    command = modes.add_parser("export")
    command.add_argument("source", type=Path)
    command.add_argument("destination", type=Path)
    command.add_argument("--limit", type=int, default=60)
    command = modes.add_parser("run")
    command.add_argument("source", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--swiftc", default="swiftc")
    command = modes.add_parser("compare")
    command.add_argument("source", type=Path)
    command.add_argument("telemetry", type=Path)
    command.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "export":
        if args.limit < 2:
            parser.error("--limit must be at least two frames")
        export(args.source, args.destination, args.limit)
    elif args.mode == "run":
        run(args.source, args.output, args.swiftc)
    else:
        result = json.dumps(compare(args.source, args.telemetry), indent=2) + "\n"
        if args.out:
            args.out.write_text(result, encoding="utf8")
        print(result, end="")
