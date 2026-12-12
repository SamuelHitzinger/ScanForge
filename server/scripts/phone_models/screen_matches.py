"""Half-precision screen, one arm: rematch a pair set into a copy of a COLMAP database and re-verify it.

    python screen_matches.py --src CX.db --pairs sets2.json --set CX --onnx <...lightglue.onnx> \
        --arm fp32|fp16|colmap --out <arm>.db --colmap <colmap.exe> --report <arm>.json [--reference <fp32 report dir>]

``--src`` is copied to ``--out``; its matches and two-view geometries are cleared and the arm's raw matches written
(``lightglue.write_matches``: COLMAP's layout, empty pairs get the empty geometry COLMAP's matcher writes):
  fp32 / fp16: ``lightglue.match_pairs`` in single or half precision (CUDA), 15-match rule as COLMAP's matcher;
  colmap: COLMAP's own raw matches from ``--src``, unchanged (control: the same verification on COLMAP's matches);
  fp16cut: the phone design: ``lightglue_export`` network in half precision (CUDA), one pair at a time, unpadded,
  rotary cos/sin fed in single precision, then ``lightglue_export.postprocess`` in single precision.
Then COLMAP's ``geometric_verifier`` runs on the copy with the pipeline's seed (``sfm._exhaustive``).
The report compares the arm's raw matches with COLMAP's stored raw matches and the verified pairs with the stored
geometries. ``--src`` is opened read-only and immutable; only the copy is written."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path

import numpy as np

from export_testset import PAIR_BASE, read_database, ro
from lg_common import lightglue_module


def match_sets(found: dict, ref: dict, pairs) -> dict:
    """Agreement of raw matches (after the 15-match rule on both sides) of ``found`` against ``ref``."""
    inter = n_ref = n_found = union = 0
    pairs_agree = pairs_identical = 0
    for p in pairs:
        a = {tuple(r) for r in np.asarray(found[p]).tolist()}
        b = {tuple(r) for r in np.asarray(ref[p]).tolist()}
        inter += len(a & b)
        union += len(a | b)
        n_ref += len(b)
        n_found += len(a)
        pairs_agree += (len(a) > 0) == (len(b) > 0)
        pairs_identical += a == b
    return {"matches_arm": n_found, "matches_ref": n_ref, "shared": inter,
            "share_of_ref_reproduced": round(inter / max(1, n_ref), 5),
            "share_of_arm_in_ref": round(inter / max(1, n_found), 5),
            "jaccard": round(inter / max(1, union), 5),
            "pairs_agree_matched_or_not": round(pairs_agree / len(pairs), 5),
            "pairs_disagree_matched_or_not": len(pairs) - pairs_agree,
            "pairs_identical": round(pairs_identical / len(pairs), 5)}


def match_cut(lg, onnx, kpts, descs, sizes, pairs, half=True, min_matches=15):
    """The phone design on CUDA: export network per pair (B=1, no padding), assignment in float32 outside."""
    import torch

    import lightglue_export as X

    weights = lg.read_onnx_weights(onnx)
    wr = X.split_weights(weights)["wr"]
    net = X.build(weights, "input").cuda()
    net = net.half() if half else net
    out = {}
    with torch.inference_mode():
        for a, b in pairs:
            n0, n1 = len(kpts[a]), len(kpts[b])
            if n0 == 0 or n1 == 0:
                out[(a, b)] = np.zeros((0, 2), np.uint32)
                continue
            inp = X.prepare(kpts[a], kpts[b], descs[a], descs[b], sizes[a], sizes[b], n0, n1, wr)
            args = [torch.from_numpy(inp[n]).cuda() for n in X.INPUTS["input"]]
            args = [x.half() for x in args] if half else args
            res = [o[0].float().cpu().numpy() for o in net(*args)]
            m, _ = X.postprocess(*res, n0, n1)
            out[(a, b)] = m.astype(np.uint32) if len(m) >= min_matches else np.zeros((0, 2), np.uint32)
    return out


def geometries(path: Path, pairs) -> dict:
    con = ro(path)
    try:
        rows = {divmod(int(pid), PAIR_BASE): (n, cfg) for pid, n, cfg in
                con.execute("SELECT pair_id, rows, config FROM two_view_geometries")}
    finally:
        con.close()
    return {p: rows.get(p, (0, 0)) for p in pairs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--set", default="CX")
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--arm", choices=["fp32", "fp16", "colmap", "fp16cut"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--colmap", required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--seed", default="1")
    args = ap.parse_args()

    lg = lightglue_module()
    images, kpts, descs, colmap = read_database(args.src)
    ids = sorted(images)
    pairs = [divmod(int(p), PAIR_BASE) for p in sorted(json.loads(args.pairs.read_text())[args.set])]
    sizes = {i: images[i][1] for i in ids}
    t0 = time.time()
    if args.arm == "colmap":
        found = {p: colmap[p].astype(np.uint32) for p in pairs}
    elif args.arm == "fp16cut":
        found = match_cut(lg, args.onnx, kpts, descs, sizes, pairs, half=True)
    else:
        found = lg.match_pairs(ids, kpts, descs, sizes, pairs, model_path=args.onnx, half=args.arm == "fp16")
    match_seconds = time.time() - t0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.src, args.out)
    con = sqlite3.connect(args.out)
    con.execute("DELETE FROM matches")
    con.execute("DELETE FROM two_view_geometries")
    con.commit()
    con.close()
    lg.write_matches(args.out, found)
    log = args.out.with_suffix(".verify.log")
    t1 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call([args.colmap, "geometric_verifier", "--database_path", str(args.out),
                              "--default_random_seed", args.seed], stdout=f, stderr=subprocess.STDOUT)
    if rc:
        raise SystemExit(f"geometric_verifier failed ({rc}), see {log}")
    verify_seconds = time.time() - t1

    stored = geometries(args.src, pairs)
    fresh = geometries(args.out, pairs)
    ge15 = lambda g: {p for p, (n, _) in g.items() if n >= 15}
    s, f = ge15(stored), ge15(fresh)
    report = {
        "arm": args.arm, "pairs": len(pairs), "match_seconds": round(match_seconds, 1),
        "verify_seconds": round(verify_seconds, 1),
        "raw_vs_colmap": match_sets(found, colmap, pairs),
        "verified_pairs_ge15": len(f), "stored_verified_pairs_ge15": len(s),
        "verified_ge15_agree_with_stored": round(sum((p in s) == (p in f) for p in pairs) / len(pairs), 5),
        "verified_inliers_identical_count": round(sum(stored[p][0] == fresh[p][0] for p in pairs) / len(pairs), 5),
        "found": {f"{a}_{b}": m.tolist() for (a, b), m in found.items()},
    }
    args.report.write_text(json.dumps(report))
    print(json.dumps({k: v for k, v in report.items() if k != "found"}))


if __name__ == "__main__":
    main()
