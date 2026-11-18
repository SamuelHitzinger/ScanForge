"""Compile and run the actual CaptureCoverage worker under Linux with Swift stubs."""
from __future__ import annotations

import argparse
from pathlib import Path
import platform
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def run(compiler: str, output: Path | None) -> None:
    if platform.system() != "Linux":
        raise ValueError("Run this harness on Linux or WSL")
    with tempfile.TemporaryDirectory(prefix="scanforge-capture-coverage-") as directory:
        scratch = Path(directory)
        shim = scratch / "CoreVideo.o"
        subprocess.run([compiler, "-module-name", "CoreVideo", "-parse-as-library", "-emit-object", "-emit-module",
                        "-emit-module-path", str(scratch / "CoreVideo.swiftmodule"), "-o", str(shim),
                        str(HERE / "CaptureCoverageCoreVideoStub.swift")], check=True)
        real_sources = [ROOT / "ScanForge/Lab" / f"{name}.swift" for name in (
            "CapturePolicy", "SurfaceCoveragePolicy", "SurfaceMeshFusion", "CoverageFrameJoin",
            "RGBDWindowOptimizer", "MetricPoseGraph", "ObjectCoverageGraph", "ObjectPlaneTracking", "VisualFeatureTracking")]
        real_sources.append(ROOT / "ScanForge/Handheld/Live/CaptureCoverage.swift")
        binary = scratch / "capture-coverage"
        subprocess.run([compiler, "-I", str(scratch), "-o", str(binary),
                        *map(str, real_sources), str(shim), str(HERE / "CaptureCoverageStubs.swift"),
                        str(HERE / "CaptureCoverageReplay.swift")], check=True)
        result = subprocess.run([str(binary)], check=True, stdout=subprocess.PIPE, text=True, timeout=30)
        if output is not None:
            output.write_text(result.stdout, encoding="utf-8")
        print(result.stdout, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swiftc", default="swiftc")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.swiftc, args.output)
