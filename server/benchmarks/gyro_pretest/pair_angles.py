"""Which verified pairs a gyro pair selection keeps, by the angle between the two views' viewing directions.

    python pair_angles.py --job <job dir> --database <exhaustive database.db> [--nearest 30 --neighbours 10]

Reads the inlier count of every geometrically verified pair of an all-pairs database, the angle between the
two views' viewing directions from the phone's attitude, and whether ``sfm.gyro_pairs`` keeps the pair.
Prints, per angle band, the verified and strong (>= 100 inliers) pairs, the share kept and the inliers kept.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

SERVER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER))
from scanforge_server.handheld.recon import attitude as A, sfm as F  # noqa: E402
from scanforge_server.handheld.recon.dataset import Observations  # noqa: E402

NAME = re.compile(r"f_(\d+)")
BIG = 2147483647


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--database", type=Path, required=True)
    ap.add_argument("--nearest", type=int, default=30)
    ap.add_argument("--neighbours", type=int, default=10)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)

    obs = Observations.open(a.job)
    con = sqlite3.connect(f"file:{a.database}?mode=ro", uri=True)
    fid = {iid: int(NAME.search(n).group(1)) for iid, n in con.execute("select image_id, name from images")}
    ids = sorted(fid.values())
    rot = A.camera_rotations(obs, ids)
    kept = set(F.gyro_pairs(obs, ids, a.nearest, a.neighbours) or [])
    order = {f: i for i, f in enumerate(ids)}
    rows = []
    for pair_id, n, cfg in con.execute("select pair_id, rows, config from two_view_geometries"):
        if cfg < 2 or n < 15:
            continue
        i1, i2 = pair_id // BIG, pair_id % BIG
        f1, f2 = sorted((fid[i1], fid[i2]))
        angle = float(np.degrees(np.arccos(np.clip(rot[f1][:, 2] @ rot[f2][:, 2], -1, 1))))
        rows.append((angle, n, (f1, f2) in kept, abs(order[f1] - order[f2])))
    rows = np.array(rows, dtype=float)
    bands = [0, 5, 10, 15, 20, 30, 45, 60, 90, 180]
    out = []
    print(f"{len(ids)} views, {len(rows)} verified pairs, {len(kept)} gyro pairs ({a.nearest} nearest + {a.neighbours})")
    print(f"{'angle':>10} {'verified':>9} {'kept':>6} {'strong':>7} {'kept':>6} {'inliers kept':>13}")
    for lo, hi in zip(bands[:-1], bands[1:]):
        m = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
        if not m.any():
            continue
        s = m & (rows[:, 1] >= 100)
        r = {"band": [lo, hi], "verified": int(m.sum()), "kept": float(rows[m, 2].mean()),
             "strong": int(s.sum()), "strong_kept": float(rows[s, 2].mean()) if s.any() else None,
             "inliers_kept": float(rows[m & (rows[:, 2] > 0), 1].sum() / rows[m, 1].sum())}
        out.append(r)
        print(f"{lo:>4}-{hi:<4}  {r['verified']:>9} {r['kept']:>6.0%} {r['strong']:>7} "
              f"{(r['strong_kept'] or 0):>6.0%} {r['inliers_kept']:>13.0%}")
    print(f"all inliers kept: {rows[rows[:, 2] > 0, 1].sum() / rows[:, 1].sum():.0%}")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
