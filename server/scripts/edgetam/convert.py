"""Reproduce the source conversion on Linux/macOS, retaining the actual converter log.

The upstream converter exports THREE image-prompt models, NOT video memory.
For the phone's FOUR-model explicit video memory contract, run fetch_community.py.
Never install the upstream three into the runtime's four-model cache.

Run inside the isolated venv described in README.md:
  python convert.py --work ~/scanforge-edgetam
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen
import zipfile

SOURCE_REV = "7711e012a30a2402c4eaab637bdb00a521302c91"
WEIGHTS_REV = "14d7ecc48c656b94e5184519f698cd5386c5a2bf"
WEIGHTS_SHA = "ed2d4850b8792c239689b043c47046ec239b6e808a3d9b6ae676c803fd8780df"


def download(url, path):
    if path.exists():
        return
    with urlopen(url, timeout=120) as src, path.open("wb") as dst:
        while chunk := src.read(1024 * 1024):
            dst.write(chunk)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    source = work / "source" / ("EdgeTAM-" + SOURCE_REV)
    if not source.exists():
        archive = work / "source.zip"
        download(f"https://codeload.github.com/facebookresearch/EdgeTAM/zip/{SOURCE_REV}", archive)
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                if not (work / "source" / item.filename).resolve().is_relative_to(work / "source"):
                    raise ValueError("Unsafe source archive path")
            z.extractall(work / "source")
    checkpoint = work / "edgetam.pt"
    download(f"https://huggingface.co/facebook/EdgeTAM/resolve/{WEIGHTS_REV}/edgetam.pt", checkpoint)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != WEIGHTS_SHA:
        raise ValueError("Official checkpoint SHA256 mismatch")
    command = [sys.executable, "coreml/export_to_coreml.py", "--sam2_cfg", "sam2/configs/edgetam.yaml",
               "--sam2_checkpoint", str(checkpoint), "--output_dir", str(work / "converted")]
    env = dict(os.environ, OMP_NUM_THREADS="4", HF_HOME=str(work / "hf-cache"))
    with (work / "conversion.log").open("w") as log:
        result = subprocess.run(command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
    packages = [{"name": p.name, "bytes": sum(f.stat().st_size for f in p.rglob("*") if f.is_file())}
                for p in sorted((work / "converted").glob("*.mlpackage"))]
    report = {"source_revision": SOURCE_REV, "checkpoint_revision": WEIGHTS_REV, "checkpoint_sha256": WEIGHTS_SHA,
              "exit_code": result.returncode, "packages": packages,
              "runtime_validation": "NOT RUN: requires Apple Core ML runtime", "video_memory": "Not exported by upstream; see community four-model port"}
    (work / "conversion_result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
