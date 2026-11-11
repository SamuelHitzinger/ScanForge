"""Download and smoke-test the pinned AffineGS adapter prior, outside reconstruction jobs.

    python server/scripts/recon/prepare_affinegs.py [--image IMAGE] [--out disparity.npz]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scanforge_server.handheld.recon.affinegs import DepthAnythingPrior, MODEL, MODEL_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    prior = DepthAnythingPrior(local_files_only=False)
    if args.image:
        image = cv2.imread(str(args.image))
        if image is None:
            parser.error(f"Cannot read {args.image}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        y, x = np.indices((256, 256))
        image = np.stack([x, y, (x + y) // 2], -1).astype(np.uint8)
    disparity = prior(image)
    if disparity.shape != image.shape[:2] or not np.isfinite(disparity).all() or np.ptp(disparity) <= 0:
        raise RuntimeError("Depth Anything smoke test returned invalid or constant disparity")
    report = {"model": MODEL, "revision": MODEL_REVISION, "device": prior.device,
              "shape": list(disparity.shape), "range": [float(disparity.min()), float(disparity.max())],
              "torch": prior.torch.__version__}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, disparity=disparity)
        args.out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
