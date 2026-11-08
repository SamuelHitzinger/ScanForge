"""Render saved meshes with one supplied output transform and a shared CPU camera."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "4"

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from render_reconstruction import render


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-report", type=Path, required=True)
    p.add_argument("--mesh", action="append", required=True, metavar="LABEL=PATH")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, default=384)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new render directory")
    reference = json.loads(args.reference_report.read_text())
    protected = Path(reference["source_job"]).resolve()
    output = args.output.resolve()
    if output == protected or output.is_relative_to(protected):
        raise ValueError("output must be outside the immutable source job")
    transform = np.array(reference["deliverable"]["transform_model_to_output"])
    meshes = []
    for item in args.mesh:
        label, path = item.split("=", 1)
        mesh = trimesh.load(path, force="mesh", process=False)
        mesh.apply_transform(transform)
        meshes.append((label, Path(path), mesh))
    bounds = np.array([mesh.bounds for _, _, mesh in meshes])
    lo, hi = bounds[:, 0].min(0), bounds[:, 1].max(0)
    centre, radius = (lo + hi) / 2, float(np.max(hi - lo)) * .65
    args.output.mkdir(parents=True)
    (args.output / "script.py").write_bytes(Path(__file__).read_bytes())
    (args.output / "renderer.py").write_bytes(Path(__file__).with_name("render_reconstruction.py").read_bytes())
    sheet = Image.new("RGB", (args.size * 4, args.size * len(meshes)))
    for i, (label, path, mesh) in enumerate(meshes):
        row = render(mesh, args.size, label, centre=centre, radius=radius,
                     neutral_colour=[190, 195, 202])
        row.save(args.output / f"row_{i}.png")
        sheet.paste(row, (0, i * args.size))
    sheet.save(args.output / "comparison.png")
    report = {"reference_report": str(args.reference_report.resolve()),
              "reference_report_sha256": sha(args.reference_report),
              "transform": transform.tolist(), "camera_centre": centre.tolist(),
              "camera_radius_m": radius, "tile_size": args.size,
              "neutral_colour": [190, 195, 202],
              "meshes": [{"label": label, "path": str(path.resolve()), "sha256": sha(path)}
                         for label, path, _ in meshes],
              "script_sha256": sha(__file__),
              "renderer_sha256": sha(Path(__file__).with_name("render_reconstruction.py"))}
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output / "comparison.png")


if __name__ == "__main__":
    main()
