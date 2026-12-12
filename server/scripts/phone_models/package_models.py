"""Single-file archives and MANIFEST.json for the converted packages in a folder.

    python package_models.py <dir with *.mlpackage and conversion.json>

For each ``<name>.mlpackage`` folder writes ``<name>.mlpackage.zip`` next to it: the folder as the top-level entry,
ZIP_STORED, written to a seekable file so every local header carries sizes and CRC (no data descriptors) and no
Zip64 (packages are far below 4 GB). Then ``MANIFEST.json``: per package name, precision, batch, shapes (B, N0, N1),
input and output names with shapes, package bytes, zip name, zip bytes, zip SHA-256. Needs only the standard
library and numpy-free JSON; input/output names come from the package's own model description via coremltools if
it is installed, else from conversion.json and LIGHTGLUE_CONTRACT.md's fixed names."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

INPUTS = ["desc0", "desc1", "cos0", "sin0", "cos1", "sin1", "mask0", "mask1"]
OUTPUTS = ["mdesc0", "mdesc1", "logit0", "logit1"]


def zip_package(package: Path) -> Path:
    target = package.with_name(package.name + ".zip")
    files = sorted(p for p in package.rglob("*") if p.is_file())
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as z:
        for f in files:
            z.write(f, arcname=f"{package.name}/{f.relative_to(package).as_posix()}")
    with zipfile.ZipFile(target) as z:                       # a written archive must read back intact
        bad = z.testzip()
        if bad:
            raise SystemExit(f"{target}: corrupt entry {bad}")
        if any(i.flag_bits & 0x08 for i in z.infolist()):
            raise SystemExit(f"{target}: data descriptors present")
    return target


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def io_description(package: Path):
    """(inputs, outputs) as [{name, shape, enumerated}] from the model spec, or None without coremltools."""
    try:
        import coremltools as ct
    except ImportError:
        return None
    spec = ct.models.MLModel(str(package), skip_model_load=True).get_spec()
    def desc(features):
        out = []
        for f in features:
            t = f.type.multiArrayType
            out.append({"name": f.name, "dtype": "float32" if t.dataType == 65568 else str(t.dataType),
                        "default_shape": list(t.shape), "enumerated_shapes": len(t.enumeratedShapes.shapes)})
        return out
    return desc(spec.description.input), desc(spec.description.output)


def main():
    folder = Path(sys.argv[1])
    conversion = json.loads((folder / "conversion.json").read_text())
    entries = []
    for info in sorted(conversion["packages"], key=lambda i: i["package"]):
        package = folder / info["package"]
        if not package.is_dir():
            continue
        archive = zip_package(package)
        b = info["shapes"][0][0]
        io = io_description(package)
        entries.append({
            "name": package.name[:-len(".mlpackage")], "package": package.name, "precision": info["precision"],
            "batch": b, "shapes_B_N0_N1": info["shapes"], "fixed_shape": len(info["shapes"]) == 1,
            "inputs": io[0] if io else [{"name": n} for n in INPUTS],
            "outputs": io[1] if io else [{"name": n} for n in OUTPUTS],
            "package_bytes": info["bytes"], "operations": info["operations"],
            "attention_ops_fused": info["attention_fused"],
            "zip": archive.name, "zip_bytes": archive.stat().st_size, "zip_sha256": sha256(archive),
        })
        print(entries[-1]["zip"], entries[-1]["zip_bytes"], entries[-1]["zip_sha256"][:16], flush=True)
    manifest = {
        "contract": "server/scripts/phone_models/LIGHTGLUE_CONTRACT.md (version 1)",
        "zip_format": "ZIP_STORED, package folder as top-level entry, no data descriptors, no Zip64",
        "inputs_and_outputs_dtype": "float32 multi-arrays for every package (float16 packages cast inside)",
        "minimum_deployment_target": conversion["minimum_deployment_target"],
        "source": {k: conversion[k] for k in ("onnx", "onnx_sha256", "coremltools", "torch", "numpy", "python", "machine")},
        "checked_on_core_ml": False,
        "note": "Not run on any Core ML runtime yet: numerical agreement with PyTorch is unchecked.",
        "packages": entries,
    }
    (folder / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
