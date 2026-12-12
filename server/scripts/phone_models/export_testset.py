"""Export a LightGlue test set for the phone from a COLMAP database (ALIKED features) and a pair list.

    python export_testset.py --db CX.db --pairs sets2.json --set CX --onnx <...-aliked-lightglue.onnx> \
        --case duck --out <dir>

Writes ``<dir>/testset.bin`` and ``<dir>/manifest.json`` (layout: README.md). Contents per case:
features per image as the matcher takes them, the pair list in a fixed order, the reference matches of the
repo's PyTorch LightGlue in single precision (``lightglue.match_pairs`` batching, with scores, before the
15-match rule) and COLMAP's own stored raw matches for the same pairs. The database is opened read-only and
immutable (no journal files are created next to it). Needs torch (CUDA if present)."""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from lg_common import FORMAT, Writer, keep_rule, lightglue_module, match_with_scores, sha256

PAIR_BASE = 2147483647


def ro(path: Path):
    return sqlite3.connect(f"file:{Path(path).resolve().as_posix()}?mode=ro&immutable=1", uri=True)


def read_database(path: Path):
    con = ro(path)
    try:
        cams = {cid: (w, h) for cid, w, h in con.execute("SELECT camera_id, width, height FROM cameras")}
        images = {iid: (name, cams[cid]) for iid, name, cid in con.execute("SELECT image_id, name, camera_id FROM images")}
        kpts, descs = {}, {}
        for iid, rows, cols, data in con.execute("SELECT image_id, rows, cols, data FROM keypoints"):
            kpts[iid] = np.frombuffer(data, "<f4").reshape(rows, cols)[:, :2].copy() if rows else np.zeros((0, 2), np.float32)
        for iid, kind, rows, cols, data in con.execute("SELECT image_id, type, rows, cols, data FROM descriptors"):
            if rows and (kind != 1 or cols != 512):
                raise ValueError(f"image {iid}: not ALIKED float descriptors")
            descs[iid] = np.frombuffer(data, "<f4").reshape(rows, 128).copy() if rows else np.zeros((0, 128), np.float32)
        colmap = {}
        for pid, rows, data in con.execute("SELECT pair_id, rows, data FROM matches"):
            a, b = divmod(int(pid), PAIR_BASE)
            colmap[(a, b)] = np.frombuffer(data, "<u4").reshape(rows, 2).astype(np.int32) if rows else np.zeros((0, 2), np.int32)
    finally:
        con.close()
    for iid in images:
        kpts.setdefault(iid, np.zeros((0, 2), np.float32))
        descs.setdefault(iid, np.zeros((0, 128), np.float32))
    return images, kpts, descs, colmap


def stats(values) -> dict:
    v = np.asarray(values)
    return {"min": int(v.min()), "p10": float(np.percentile(v, 10)), "median": float(np.median(v)),
            "p90": float(np.percentile(v, 90)), "max": int(v.max()), "mean": round(float(v.mean()), 1)}


def bucket(n: int, buckets=(256, 384, 512, 768, 1024, 1536, 2048)) -> int:
    return next((b for b in buckets if n <= b), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True, help="JSON {set name: [COLMAP pair ids]} (P0 sets2.json)")
    ap.add_argument("--set", default="CX")
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-score", type=float, default=0.1)
    args = ap.parse_args()

    import torch

    lg = lightglue_module()
    images, kpts, descs, colmap = read_database(args.db)
    ids = sorted(images)
    index = {iid: n for n, iid in enumerate(ids)}
    pair_ids = sorted(int(p) for p in json.loads(args.pairs.read_text())[args.set])
    pairs = [divmod(p, PAIR_BASE) for p in pair_ids]
    missing = [p for p in pairs if p not in colmap]
    if missing:
        raise SystemExit(f"{len(missing)} pairs have no stored COLMAP matches row, e.g. {missing[:3]}")
    sizes = {iid: images[iid][1] for iid in ids}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = lg.read_onnx_weights(args.onnx)
    net = lg._build(weights, device)
    t0 = time.time()
    ref = match_with_scores(net, kpts, descs, sizes, pairs, min_score=args.min_score)
    seconds = time.time() - t0
    # The copied loop must give exactly what lightglue.match_pairs gives (same code path, same batching).
    check = lg.match_pairs(ids, kpts, descs, sizes, pairs, weights=weights, min_score=args.min_score, device=device)
    differ = [p for p in pairs if not np.array_equal(keep_rule(ref[p][0]).astype(np.uint32), check[p])]
    if differ:
        raise SystemExit(f"reference loop differs from lightglue.match_pairs on {len(differ)} pairs, e.g. {differ[:3]}")

    args.out.mkdir(parents=True, exist_ok=True)
    w = Writer(args.out / "testset.bin")
    counts = np.array([len(kpts[i]) for i in ids], np.int32)
    w.add("image_ids", np.array(ids, np.int32))
    w.add("image_sizes", np.array([sizes[i] for i in ids], np.int32))
    w.add("keypoint_offsets", np.concatenate([[0], np.cumsum(counts)]).astype(np.int32))
    w.add("keypoints", np.concatenate([kpts[i] for i in ids]).astype(np.float32))
    w.add("descriptors", np.concatenate([descs[i] for i in ids]).astype(np.float32))
    w.add("pairs", np.array([[index[a], index[b]] for a, b in pairs], np.int32))
    w.add("pair_image_ids", np.array(pairs, np.int32))
    for name, rows in (("ref_fp32", [ref[p][0] for p in pairs]), ("colmap", [colmap[p] for p in pairs])):
        w.add(f"{name}_offsets", np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int32))
        w.add(f"{name}_matches", np.concatenate(rows).astype(np.int32).reshape(-1, 2))
    w.add("ref_fp32_scores", np.concatenate([ref[p][1] for p in pairs]).astype(np.float32))
    arrays = w.close()

    larger = [max(counts[index[a]], counts[index[b]]) for a, b in pairs]
    buckets = {}
    for n in larger:
        buckets[bucket(int(n))] = buckets.get(bucket(int(n)), 0) + 1
    ref_kept = [len(keep_rule(ref[p][0])) for p in pairs]
    summary = {
        "images": len(ids), "pairs": len(pairs), "keypoints_per_image": stats(counts),
        "larger_endpoint_per_pair": stats(larger), "pairs_by_bucket_of_larger_endpoint": dict(sorted(buckets.items())),
        "ref_fp32_pairs_with_15_or_more": int(sum(n >= 15 for n in ref_kept)),
        "colmap_pairs_with_matches": int(sum(len(colmap[p]) > 0 for p in pairs)),
        "ref_fp32_seconds": round(seconds, 2), "device": str(device),
    }
    manifest = {
        "format": FORMAT, "case": args.case, "file": "testset.bin", "byte_order": "little",
        "source_database": str(args.db), "pair_set": args.set,
        "model": {"onnx": args.onnx.name, "sha256": sha256(args.onnx)},
        "min_score": args.min_score, "min_matches": 15, "torch": torch.__version__,
        "images": [{"index": n, "image_id": int(i), "name": images[i][0], "width": int(sizes[i][0]),
                    "height": int(sizes[i][1]), "num_keypoints": int(counts[n])} for n, i in enumerate(ids)],
        "arrays": arrays, "summary": summary,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"case": args.case, **summary}))


if __name__ == "__main__":
    main()
