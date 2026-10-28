"""Fetch the Apache-2.0 video port at an immutable revision; no HF SDK needed.

Usage: python fetch_community.py --output /path/to/data/models [--specs-only]
Weights stay outside the checkout. LICENSE/NOTICE accompany the packages.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

REPO = "AhmadYarAI/EdgeTAM-CoreML-Video"
REVISION = "6bfdd4765e42508c7707566fff52e65add8b8e3a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--specs-only", action="store_true")
    args = ap.parse_args()
    tree = json.load(urlopen(f"https://huggingface.co/api/models/{REPO}/tree/{REVISION}?recursive=true&limit=100"))
    results = []
    for entry in tree:
        name = entry["path"]
        if entry["type"] != "file" or not (name.startswith("models/") or name in ("LICENSE", "NOTICE", "README.md")):
            continue
        if args.specs_only and name.endswith("weight.bin"):
            continue
        relative = name.removeprefix("models/")
        dest = args.output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with urlopen(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", timeout=120) as src, dest.with_suffix(dest.suffix + ".part").open("wb") as out:
            while chunk := src.read(1024 * 1024):
                out.write(chunk)
                digest.update(chunk)
        partial = dest.with_suffix(dest.suffix + ".part")
        if partial.stat().st_size != entry["size"]:
            raise RuntimeError(f"Size mismatch: {name}")
        expected = entry.get("lfs", {}).get("oid")
        if expected and digest.hexdigest() != expected:
            raise RuntimeError(f"SHA256 mismatch: {name}")
        partial.replace(dest)
        results.append({"path": relative, "bytes": dest.stat().st_size, "sha256": digest.hexdigest()})
        print(relative, dest.stat().st_size, flush=True)
    # Preserve Apache attribution on the phone as well as in the server's model directory.
    for package in args.output.glob("EdgeTAMVideo*.mlpackage"):
        for name in ("LICENSE", "NOTICE"):
            shutil.copyfile(args.output / name, package / name)
    (args.output / "community_provenance.json").write_text(json.dumps({"repo": REPO, "revision": REVISION, "files": results}, indent=2))


if __name__ == "__main__":
    main()
