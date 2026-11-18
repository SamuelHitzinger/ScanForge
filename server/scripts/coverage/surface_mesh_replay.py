"""Compile the production Swift mesh core and replay packed depth with saved causal poses."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def run(args) -> None:
    sources = [ROOT / "ScanForge/Lab" / f"{name}.swift" for name in (
        "SurfaceCoveragePolicy", "SurfaceMeshFusion", "RGBDWindowOptimizer",
        "VisualFeatureTracking", "ObjectPlaneTracking")]
    sources.append(ROOT / "server/scripts/coverage/swift/SurfaceMeshReplay.swift")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="scanforge-mesh-") as scratch:
        binary = Path(scratch) / "mesh-replay"
        subprocess.run([args.swiftc, "-O", *map(str, sources), "-o", str(binary)], check=True)
        command = [str(binary), str(args.data), str(args.poses), str(args.output),
                   str(args.duration), str(args.voxel), str(args.width)]
        if args.local_alignment_research:
            command.append("align")
        subprocess.run(command, check=True)
    payload = json.loads(args.output.read_text(encoding="utf-8"))
    payload["metadata"]["source_sha256"] = {
        str(source.relative_to(ROOT)): hashlib.sha256(source.read_bytes()).hexdigest() for source in sources}
    payload["metadata"]["pose_sha256"] = hashlib.sha256(args.poses.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="object_swift_replay.py packed input folder")
    parser.add_argument("poses", type=Path, help="actual causal Swift tracker telemetry JSONL")
    parser.add_argument("output", type=Path)
    parser.add_argument("--swiftc", default="swiftc")
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--voxel", type=float, default=.003)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--local-alignment-research", action="store_true",
                        help="offline comparison only; failed fixture gate, not enabled in the app")
    run(parser.parse_args())
