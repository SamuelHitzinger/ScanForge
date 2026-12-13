"""Pack LightGlue test-set pairs as saved inputs for the Probe step ``replay`` (Probe/Core/ReplayStep.swift).

    python replay_pack.py --data <dir with <case>/manifest.json + testset.bin> --wr <rotary_wr.json> \
        --out <pack folder> [--n 40] [--precision F16|F32] [--cases duck fixture_b syn_turn_a] [--sizes 256 512 1024]

Per case, N pairs drawn with numpy.random.default_rng(0) (as check_lightglue.py draws its sample), each ``prepare``d
and padded to the smallest of ``--sizes`` (default 256/512/1024) that holds its larger side, for model ``LightGlue<precision>_B1N<size>``.
Writes ``<out>/manifest.json`` + ``<out>/tensors.bin`` (format probe-tensors/1) and ``<out>.pairs.json`` next to the
folder (sample id -> case, pair index, n0, n1), which replay_score.py reads. Pairs with no keypoints on a side are
left out (the model is not called for them). numpy only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from check_lightglue import Case
from lightglue_export import INPUTS, prepare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--wr", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--precision", choices=["F16", "F32"], default="F16")
    ap.add_argument("--cases", nargs="+", default=["duck", "fixture_b", "syn_turn_a"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[256, 512, 1024],
                    help="keypoint counts a side of the fixed-size packages on the device")
    args = ap.parse_args()
    sizes = sorted(args.sizes)

    w = json.loads(args.wr.read_text())
    wr = np.array(w["row_major"], np.float32).reshape(w["shape"])
    args.out.mkdir(parents=True, exist_ok=True)
    samples, pairs, left_out = [], {}, []
    offset = 0
    with open(args.out / "tensors.bin", "wb") as f:
        for name in args.cases:
            c = Case(args.data / name)
            rng = np.random.default_rng(0)
            idx = np.arange(c.npairs) if c.npairs <= args.n else np.sort(rng.choice(c.npairs, args.n, replace=False))
            for p in (int(p) for p in idx):
                n0, n1 = c.counts(p)
                size = next((s for s in sizes if max(n0, n1) <= s), None)
                if min(n0, n1) == 0 or size is None:
                    left_out.append(f"{name}-{p}")
                    continue
                i, j = c.a["pairs"][p]
                (k0, d0, s0), (k1, d1, s1) = c.image(i), c.image(j)
                x = prepare(k0, k1, d0, d1, s0, s1, size, size, wr)
                inputs = {}
                for k in INPUTS["input"]:
                    a = np.ascontiguousarray(x[k], "<f4")
                    inputs[k] = {"shape": list(a.shape), "offset": offset}
                    f.write(a.tobytes())
                    offset += a.nbytes
                sid = f"{name}-{p}"
                samples.append({"id": sid, "model": f"LightGlue{args.precision}_B1N{size}", "inputs": inputs})
                pairs[sid] = {"case": name, "pair": p, "n0": n0, "n1": n1, "size": size}
    (args.out / "manifest.json").write_text(json.dumps({"format": "probe-tensors/1", "samples": samples}))
    args.out.with_name(args.out.name + ".pairs.json").write_text(json.dumps(
        {"precision": args.precision, "n_per_case": args.n, "sizes": sizes, "left_out": left_out, "pairs": pairs}, indent=1))
    print(f"{len(samples)} samples, {offset / 1e6:.1f} MB, left out {left_out}")


if __name__ == "__main__":
    main()
