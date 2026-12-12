"""Write the attitude of each solved image (camera -> reference rotation through DEVICE_TO_CAMERA,
slerped to the frame's RGB time) for gyro_ba.py, which runs in the pycolmap environment.

    python export_gyro.py --job <job dir> --images <sfm>/images --out gyro.json [--offset-ms 0]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gyro_quality import attitude_track, gyro_at  # noqa: E402

from scanforge_server.handheld.recon.dataset import Observations  # noqa: E402

NAME = re.compile(r"f_(\d+)\.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--offset-ms", type=float, default=0.0)
    a = ap.parse_args(argv)
    track = attitude_track(Observations.open(a.job))
    rgb = track[2]
    names = {int(NAME.search(p.name).group(1)): p.name for p in a.images.iterdir() if NAME.search(p.name)}
    ids = sorted(i for i in names if i in rgb)
    rot = gyro_at(track, rgb, ids, a.offset_ms / 1000)
    out = {names[i]: {"id": i, "t": rgb[i], "R_cam_to_ref": rot[i].ravel().tolist()} for i in ids}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out), encoding="utf-8")
    print(f"{len(out)} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
