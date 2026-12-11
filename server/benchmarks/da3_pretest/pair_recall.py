"""Would approximate poses pick the right pairs to match? Recall of COLMAP's verified pairs among the
pairs chosen from DA3 poses, from the phone's gyro alone, and from COLMAP's own poses (upper bound).

    python pair_recall.py --da3 run.npz --sfm <result>/sfm/scene --job <job dir> [--per-view 15]

Each view keeps its ``per-view`` nearest views by the angle between the cameras' viewing directions;
a pair counts once. Truth is the exhaustive solve's database: pairs whose geometric verification kept at
least ``--min-inliers`` matches, scored among the frames DA3 posed only.
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

SERVER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER))

from scanforge_server.handheld.recon import attitude as A  # noqa: E402
from scanforge_server.handheld.recon.dataset import Observations  # noqa: E402
from scanforge_server.handheld.recon.sfm import SfmResult  # noqa: E402

NAME = re.compile(r"f_(\d+)\.")
BIG = 2147483647


def verified_pairs(database: Path, ids: set, min_inliers: int) -> dict:
    con = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    names = {iid: int(NAME.search(n).group(1)) for iid, n in con.execute("select image_id, name from images")}
    out = {}
    for pair_id, rows, config in con.execute("select pair_id, rows, config from two_view_geometries"):
        a, b = names.get(pair_id // BIG), names.get(pair_id % BIG)
        if a in ids and b in ids and config >= 2 and rows >= min_inliers:
            out[frozenset((a, b))] = rows
    con.close()
    return out


def chosen(axes: dict, per_view: int) -> set:
    ids = sorted(axes)
    D = np.stack([axes[i] for i in ids])
    angle = np.degrees(np.arccos(np.clip(D @ D.T, -1, 1)))
    np.fill_diagonal(angle, np.inf)
    pairs = set()
    for r, i in enumerate(ids):
        for c in np.argsort(angle[r])[:per_view]:
            pairs.add(frozenset((i, ids[c])))
    return pairs


def view_dirs_w2c(poses: dict) -> dict:
    return {i: np.asarray(T)[2, :3] / np.linalg.norm(np.asarray(T)[2, :3]) for i, T in poses.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--da3", type=Path, required=True)
    ap.add_argument("--sfm", type=Path, required=True)
    ap.add_argument("--job", type=Path, help="job folder, for the gyro (skipped without it)")
    ap.add_argument("--per-view", type=int, default=15)
    ap.add_argument("--min-inliers", type=int, default=15)
    a = ap.parse_args(argv)

    with np.load(a.da3, allow_pickle=False) as d:
        da3 = {int(i): T for i, T in zip(d["frame_ids"], d["w2c"])}
    ids = set(da3)
    colmap = {i: T for i, T in SfmResult.load(a.sfm / "sfm.npz").poses.items() if i in ids}
    sources = {"da3": view_dirs_w2c(da3), "colmap (upper bound)": view_dirs_w2c(colmap)}
    if a.job:
        rot = A.camera_rotations(Observations.open(a.job))       # frame id -> camera->reference rotation
        sources["gyro only"] = {i: np.asarray(R)[:3, 2] for i, R in rot.items() if i in ids}
    n = len(ids)
    print(f"{n} views, {n * (n - 1) // 2} possible pairs")
    for floor in (a.min_inliers, 100):
        truth = verified_pairs(a.sfm / "database.db", ids, floor)
        for name, axes in sources.items():
            pick = chosen(axes, a.per_view)
            hit = sum(p in pick for p in truth)
            print(f"  >= {floor:>3} inliers: {len(truth):>5} true pairs | {name:<20} picks {len(pick):>5} "
                  f"({100 * len(pick) / (n * (n - 1) / 2):4.1f} %) recall {100 * hit / max(len(truth), 1):5.1f} %"
                  f"  (over {len(axes)} views)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
