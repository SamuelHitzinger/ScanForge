"""Convert COLMAP's ALIKED LightGlue to Core ML ML Program packages (interface: LIGHTGLUE_CONTRACT.md).

    python convert_lightglue.py --onnx <...-aliked-lightglue.onnx> --out <dir> [--packages all|fixed|enumerated]
        [--precisions fp32,fp16] [--fixed-n 256,512,1024]

Runs on Linux and macOS (coremltools has no Windows wheel). Pinned environment (requirements-coreml.txt):
Python 3.11 or 3.12, torch 2.7.0 (the newest coremltools 9.0 supports: ``coremltools/_deps/__init__.py``
``_TORCH_MAX_VERSION = "2.7.0"``), coremltools 9.0, numpy 1.26.4. On Linux the packages are written but cannot be
run (no Core ML runtime); ``check_lightglue.py`` runs them on macOS.

Packages written to ``--out`` (names are part of the contract), for P in F32, F16:
  LightGlue{P}_B1, _B4, _B16 .mlpackage   batch size fixed per package, (N0, N1) enumerated: every pair of
                                          buckets with B * max(N0, N1)^2 <= 16 * 1024^2 (49, 49, 25 shapes)
  LightGlue{P}_B1N256, _B1N512, _B1N1024 .mlpackage   fixed shapes, B=1, N0=N1=N (controls for what flexibility
                                          costs; a timing app can feed zeros of the declared shape)
One package per batch size because an enumerated batch dimension makes the converter (coremltools 9.0) insert
shape arithmetic and a tile in front of each of the 36 attentions (3,380 operations instead of 1,418): every input
gets its own symbolic batch size and the fused attention op broadcasts them at run time.
Also ``conversion.json`` (versions, ONNX hash, per package the shapes, size on disk and operation counts; entries
of packages converted earlier into the same folder are kept) and ``rotary_wr.json``. ``package_models.py`` then
writes the single-file archives and MANIFEST.json."""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np

import lightglue_export as X
from lg_common import lightglue_module, sha256

BUCKETS = (256, 384, 512, 768, 1024, 1536, 2048)
BATCHES = (1, 4, 16)
MAX_BATCH_N2 = 16 * 1024 * 1024        # B * max(N0, N1)^2: batch 16 up to N 1024, batch 4 up to 2048


def enumerated_shapes() -> list[tuple[int, int, int]]:
    """(B, N0, N1): every pair of buckets for each batch size within the memory bound, B=1 first."""
    return [(b, n0, n1) for b in BATCHES for n0 in BUCKETS for n1 in BUCKETS if b * max(n0, n1) ** 2 <= MAX_BATCH_N2]


SHAPES = enumerated_shapes()
DEFAULT = (1, 512, 512)
FIXED_N = (256, 512, 1024)


def default_for(shapes) -> tuple:
    b = shapes[0][0]
    return (b, 512, 512) if (b, 512, 512) in shapes else shapes[0]


def input_shapes(shape) -> dict[str, tuple]:
    b, n0, n1 = shape
    return {"desc0": (b, n0, 128), "desc1": (b, n1, 128), "cos0": (b, n0, 64), "sin0": (b, n0, 64),
            "cos1": (b, n1, 64), "sin1": (b, n1, 64), "mask0": (b, n0), "mask1": (b, n1)}


def example_inputs(shape, seed=0):
    import torch

    rng = np.random.default_rng(seed)
    out = []
    for name, s in input_shapes(shape).items():
        if name.startswith("mask"):
            a = np.zeros(s, np.float32)
            a[:, s[1] * 3 // 4:] = X.MASK_PAD
        else:
            a = rng.normal(0, 1, s).astype(np.float32)
        out.append(torch.from_numpy(a))
    return out


def op_counts(mlmodel) -> dict:
    spec = mlmodel.get_spec()
    fn = spec.mlProgram.functions["main"]
    block = fn.block_specializations[fn.opset]
    counts = Counter()

    def walk(ops):
        for op in ops:
            counts[op.type] += 1
            for b in op.blocks:
                walk(b.operations)

    walk(block.operations)
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def convert(net, shapes, precision: str, out: Path):
    import coremltools as ct
    import torch

    traced = torch.jit.trace(net, example_inputs(default_for(shapes)))
    if len(shapes) == 1:
        inputs = [ct.TensorType(name=n, shape=s, dtype=np.float32) for n, s in input_shapes(shapes[0]).items()]
    else:
        per_input = {n: [input_shapes(s)[n] for s in shapes] for n in X.INPUTS["input"]}
        default = input_shapes(default_for(shapes))
        inputs = [ct.TensorType(name=n, shape=ct.EnumeratedShapes(shapes=v, default=default[n]), dtype=np.float32)
                  for n, v in per_input.items()]
    t0 = time.time()
    mlmodel = ct.convert(
        traced, inputs=inputs, outputs=[ct.TensorType(name=n, dtype=np.float32) for n in X.OUTPUTS],
        convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
        compute_precision={"fp32": ct.precision.FLOAT32, "fp16": ct.precision.FLOAT16}[precision],
        compute_units=ct.ComputeUnit.ALL)
    seconds = time.time() - t0
    mlmodel.short_description = ("LightGlue (COLMAP ALIKED export), graph cut before the final assignment; "
                                 "interface: server/scripts/phone_models/LIGHTGLUE_CONTRACT.md")
    mlmodel.version = "1"
    mlmodel.save(str(out))
    ops = op_counts(mlmodel)
    return {"package": out.name, "precision": precision, "shapes": [list(s) for s in shapes],
            "bytes": dir_bytes(out), "convert_seconds": round(seconds, 1),
            "operations": sum(ops.values()), "operation_types": ops,
            "attention_fused": ops.get("scaled_dot_product_attention", 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--packages", choices=["all", "fixed", "enumerated"], default="all")
    ap.add_argument("--precisions", default="fp32,fp16")
    ap.add_argument("--fixed-n", default=",".join(str(n) for n in FIXED_N),
                    help="keypoint counts a side of the fixed-shape packages (default: %(default)s)")
    args = ap.parse_args()

    import coremltools as ct
    import torch

    lg = lightglue_module()
    weights = lg.read_onnx_weights(args.onnx)
    net = X.build(weights, "input")
    args.out.mkdir(parents=True, exist_ok=True)
    record = {"onnx": args.onnx.name, "onnx_sha256": sha256(args.onnx), "coremltools": ct.__version__,
              "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
              "machine": f"{platform.system()} {platform.machine()}", "minimum_deployment_target": "iOS18",
              "packages": []}
    jobs = []
    for p in args.precisions.split(","):
        suffix = p.upper().replace("FP", "F")
        if args.packages in ("all", "enumerated"):
            for b in BATCHES:
                jobs.append(([s for s in SHAPES if s[0] == b], p, args.out / f"LightGlue{suffix}_B{b}.mlpackage"))
        if args.packages in ("all", "fixed"):
            for n in (int(n) for n in args.fixed_n.split(",")):
                jobs.append(([(1, n, n)], p, args.out / f"LightGlue{suffix}_B1N{n}.mlpackage"))
    old = args.out / "conversion.json"
    kept = json.loads(old.read_text())["packages"] if old.is_file() else []
    for shapes, p, path in jobs:
        info = convert(net, shapes, p, path)
        print(json.dumps({k: v for k, v in info.items() if k not in ("shapes", "operation_types")}), flush=True)
        record["packages"].append(info)
    done = {i["package"] for i in record["packages"]}
    record["packages"] = [i for i in kept if i["package"] not in done and (args.out / i["package"]).is_dir()] \
        + record["packages"]
    (args.out / "conversion.json").write_text(json.dumps(record, indent=1))
    # The rotary projection the host needs (LIGHTGLUE_CONTRACT.md, "Rotary encoding"), from the same file.
    (args.out / "rotary_wr.json").write_text(json.dumps({"shape": [32, 2], "row_major": X.split_weights(weights)["wr"]
                                                         .astype(float).ravel().tolist()}))


if __name__ == "__main__":
    main()
