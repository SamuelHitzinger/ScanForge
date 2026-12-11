"""Copy an exhaustive COLMAP database keeping only the pairs the phone's gyro would have chosen.

    python pair_subset.py --job <job dir> --database <sfm>/database.db --out subset.db --per-view 15 --temporal 5

Each view keeps its ``per-view`` nearest views by the angle between the viewing directions from the
attitude (camera axes through DEVICE_TO_CAMERA) plus ``temporal`` neighbours on either side in time.
Also writes ``<out>.pairs.txt`` (image name pairs) for timing COLMAP's matcher on them. Pairs not chosen lose their matches and verified geometry, which is what matching only the chosen
pairs would give (LightGlue and verification run per pair). Prints the pair count, the share of all
pairs and the recall of the verified pairs; the matching time is that share of the exhaustive time.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np

SERVER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER))

from scanforge_server.handheld.recon import attitude as A  # noqa: E402
from scanforge_server.handheld.recon.dataset import Observations  # noqa: E402

NAME = re.compile(r"f_(\d+)\.")
BIG = 2147483647


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--database", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-view", type=int, default=15)
    ap.add_argument("--temporal", type=int, default=5)
    ap.add_argument("--min-inliers", type=int, default=15)
    a = ap.parse_args(argv)

    rot = A.camera_rotations(Observations.open(a.job))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.database, a.out)
    con = sqlite3.connect(a.out)
    images = {iid: int(NAME.search(n).group(1)) for iid, n in con.execute("select image_id, name from images")}
    order = sorted(images, key=lambda iid: images[iid])                 # image ids in time order
    dirs = np.stack([rot[images[iid]][:3, 2] for iid in order])
    angle = np.degrees(np.arccos(np.clip(dirs @ dirs.T, -1, 1)))
    np.fill_diagonal(angle, np.inf)
    keep = set()
    for r, iid in enumerate(order):
        for c in np.argsort(angle[r])[:a.per_view]:
            keep.add(tuple(sorted((iid, order[c]))))
        for d in range(1, a.temporal + 1):
            if r + d < len(order):
                keep.add(tuple(sorted((iid, order[r + d]))))
    keep_ids = {x * BIG + y for x, y in keep}
    names = {iid: n for iid, n in con.execute("select image_id, name from images")}
    lines = [f"{names[x]} {names[y]}" for x, y in sorted(keep)]
    a.out.with_suffix(".pairs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")   # for COLMAP's matches_importer
    total = len(order) * (len(order) - 1) // 2
    verified = {p: rows for p, rows, cfg in con.execute("select pair_id, rows, config from two_view_geometries")
                if cfg >= 2 and rows >= a.min_inliers}
    strong = {p for p, rows in verified.items() if rows >= 100}
    for table in ("two_view_geometries", "matches"):
        drop = [(p,) for (p,) in con.execute(f"select pair_id from {table}") if p not in keep_ids]
        con.executemany(f"delete from {table} where pair_id = ?", drop)
    con.commit()
    con.execute("vacuum")
    con.close()
    out = {"pairs": len(keep), "of": total, "share": len(keep) / total,
           "recall_verified": sum(p in keep_ids for p in verified) / max(len(verified), 1),
           "recall_100_inliers": sum(p in keep_ids for p in strong) / max(len(strong), 1),
           "per_view": a.per_view, "temporal": a.temporal}
    print(json.dumps(out))
    a.out.with_suffix(".json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
