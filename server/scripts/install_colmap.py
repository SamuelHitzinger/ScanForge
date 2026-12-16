"""Install the verified Windows CUDA CLI beside stock COLMAP. Takes an unpacked release folder."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


# release-merged-461a92f2. Cover every distributed file, including CUDA libraries,
# ONNX models, plugins and notices, before running anything from the package.
PACKAGE_SHA256 = "e6dbb0e3094c05b98059c7446011dd2149e56dc8c7b9c903f9162f3862539e79"


def verify(root: Path) -> None:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        with path.open("rb") as src:
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + hashlib.file_digest(src, "sha256").digest())
    if digest.hexdigest() != PACKAGE_SHA256:
        raise SystemExit(f"Unexpected or incomplete COLMAP distribution at {root}. Expected release-merged-461a92f2.")
    exe = root / "bin/colmap.exe"
    for command in ("feature_extractor", "exhaustive_matcher", "mapper", "image_undistorter", "patch_match_stereo"):
        subprocess.run([exe, command, "-h"], check=True, stdout=subprocess.DEVNULL, timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="Folder containing bin/colmap.exe, plugins and licenses")
    args = parser.parse_args()
    tools = Path(os.environ.get("SCANFORGE_HOME") or Path.home() / "ScanForgeServer") / "tools"
    tools.mkdir(parents=True, exist_ok=True)
    target = tools / "colmap-461a92f2"
    if target.exists():
        verify(target)
    else:
        with tempfile.TemporaryDirectory(dir=tools) as stage:
            staged = shutil.copytree(args.package, Path(stage) / "package")
            verify(staged)
            staged.rename(target)
    print(f"Verified {target}. Restart ScanForge to use it. SCANFORGE_COLMAP overrides automatic selection.")


if __name__ == "__main__":
    main()
