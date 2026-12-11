"""A pair selection from the phone's attitude, applied to an all-pairs database: the pairs it does not keep are
deleted (their matches and verification), so the mapper sees what matching only those pairs would have given.

    python select_pairs.py --job <job> --database <all-pairs database.db> --out <subset.db> --mode bands --per-band 6
    python select_pairs.py ... --mode below --max-angle 45

Modes (angles between the views' viewing directions, from the attitude; always plus ``--neighbours`` views on
either side in time):
  nearest  each view's ``--nearest`` nearest views (sfm.gyro_pairs, the 2026-12-10 opt-in)
  bands    each view's views in every band of ``--bands`` (deg), ``--per-band`` of them spread evenly over
           the band's angles: wide pairs are kept as well as narrow ones
  below    every pair under ``--max-angle``
Writes ``<out>.json`` with the share of pairs and the recall of verified and strong (>= 100 inliers) pairs.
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
from scanforge_server.handheld.recon import attitude as A, sfm as F  # noqa: E402
from scanforge_server.handheld.recon.dataset import Observations  # noqa: E402

NAME = re.compile(r"f_(\d+)")
BIG = 2147483647


def select(angle: np.ndarray, mode: str, a) -> set[tuple[int, int]]:
    """Index pairs (r < c) of an angle matrix."""
    n = len(angle)
    keep = set()
    for r in range(n):
        for c in range(r + 1, min(r + a.neighbours + 1, n)):
            keep.add((r, c))
    if mode == "below":
        rr, cc = np.nonzero(np.triu(angle < a.max_angle, 1))
        keep.update(zip(rr.tolist(), cc.tolist()))
        return keep
    bands = [float(x) for x in a.bands.split(",")]
    for r in range(n):
        for lo, hi in zip(bands[:-1], bands[1:]):
            cand = [c for c in np.argsort(angle[r], kind="stable") if c != r and lo <= angle[r, c] < hi]
            if not cand:
                continue
            take = cand if len(cand) <= a.per_band else [cand[int(i)] for i in
                                                        np.linspace(0, len(cand) - 1, a.per_band).round()]
            keep.update((min(r, int(c)), max(r, int(c))) for c in take)
    return keep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--database", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["nearest", "bands", "below"], required=True)
    ap.add_argument("--nearest", type=int, default=30)
    ap.add_argument("--neighbours", type=int, default=10)
    ap.add_argument("--bands", default="0,15,30,45,60")
    ap.add_argument("--per-band", type=int, default=6)
    ap.add_argument("--max-angle", type=float, default=45.0)
    ap.add_argument("--dry-run", action="store_true", help="print the shares, write nothing")
    a = ap.parse_args(argv)

    obs = Observations.open(a.job)
    con = sqlite3.connect(f"file:{a.database}?mode=ro", uri=True)
    images = {iid: int(NAME.search(n).group(1)) for iid, n in con.execute("select image_id, name from images")}
    order = sorted(images, key=lambda iid: images[iid])
    ids = [images[i] for i in order]
    if a.mode == "nearest":
        fids = set(F.gyro_pairs(obs, ids, a.nearest, a.neighbours))
        keep = {(ids.index(x), ids.index(y)) for x, y in fids}
    else:
        rot = A.camera_rotations(obs, ids)
        z = np.stack([rot[i][:, 2] for i in ids])
        angle = np.degrees(np.arccos(np.clip(z @ z.T, -1, 1)))
        np.fill_diagonal(angle, np.inf)
        keep = select(angle, a.mode, a)
    keep_ids = set()
    for r, c in keep:
        i1, i2 = sorted((order[r], order[c]))
        keep_ids.add(i1 * BIG + i2)
    verified = {p: n for p, n, cfg in con.execute("select pair_id, rows, config from two_view_geometries")
                if cfg >= 2 and n >= 15}
    strong = {p for p, n in verified.items() if n >= 100}
    total = len(ids) * (len(ids) - 1) // 2
    out = {"mode": a.mode, "pairs": len(keep), "of": total, "share": len(keep) / total,
           "recall_verified": sum(p in keep_ids for p in verified) / max(len(verified), 1),
           "recall_100_inliers": sum(p in keep_ids for p in strong) / max(len(strong), 1),
           "inliers_kept": sum(n for p, n in verified.items() if p in keep_ids) / max(sum(verified.values()), 1),
           "settings": {k: v for k, v in vars(a).items() if k in ("nearest", "neighbours", "bands", "per_band", "max_angle")}}
    con.close()
    print(json.dumps(out))
    if a.dry_run:
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.database, a.out)
    con = sqlite3.connect(a.out)
    for table in ("two_view_geometries", "matches"):
        drop = [(p,) for (p,) in con.execute(f"select pair_id from {table}") if p not in keep_ids]
        con.executemany(f"delete from {table} where pair_id = ?", drop)
    con.commit()
    con.execute("vacuum")
    con.close()
    a.out.with_suffix(".json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
