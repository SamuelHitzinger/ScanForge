"""Join the models of two passes of one object (docs/SCAN-MODES.md, milestone 4), from their finished jobs.

    python -m scanforge_server.cli join <first job dir> <second job dir> --out <folder>

Each job's current reconstruction (reconstruction/current.json) is read as published: its delivered surface
(surface_object.ply), support classes (support.npz) and closed outline shape (outline_shape.npz). The two must be
passes of one capture group (``capture_group_id``) unless ``--any-group`` is given. recon/join.py verifies the join
(overlap, residual, scale, free space against both outline shapes, ambiguity) and merges; a join that cannot be
verified writes only ``join_refused.json`` with the reason. Neither job is changed.

Not stage code: the joined model is a product of two published models, not of one job.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _current(job_dir: Path) -> Path:
    pointer = json.loads((Path(job_dir) / "reconstruction/current.json").read_text(encoding="utf-8"))
    return Path(job_dir) / "reconstruction" / pointer["revision"]


def load_pass(job_dir: Path) -> dict:
    import trimesh

    rev = _current(job_dir)
    mesh = trimesh.load(rev / "surface_object.ply", process=False)
    with np.load(rev / "support.npz") as support:
        vertex_class = support["vertex_class"]
    # Support class 4 (prior) is surface the generative prior placed. In the default prior mode "intersect" the prior
    # only removes what the pipeline's own field held and adds nothing, so those vertices lie on surface the views
    # bound: evidence for the join. Only "strict" fills never-seen surface; there they count as unobserved.
    try:
        report = json.loads((rev / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = {}
    prior_mode = ((report.get("config") or {}).get("prior_mode")) or "intersect"
    vertex_class = np.asarray(vertex_class).copy()
    vertex_class[vertex_class == 4] = 0 if prior_mode == "strict" else 1
    data = {"vertices": np.asarray(mesh.vertices, float), "faces": np.asarray(mesh.faces, np.int64),
            "vertex_class": vertex_class, "revision": rev.name, "colors": None, "prior_mode": prior_mode}
    # model.ply holds the same vertices in the same order (display frame) with their colours
    if (rev / "model.ply").is_file():
        coloured = trimesh.load(rev / "model.ply", process=False)
        colours = getattr(getattr(coloured, "visual", None), "vertex_colors", None)
        if colours is not None and len(colours) == len(data["vertices"]):
            data["colors"] = np.asarray(colours)[:, :3].astype(np.uint8)
    if (rev / "outline_shape.npz").is_file():
        with np.load(rev / "outline_shape.npz") as hull:
            data["hull"] = {"vertices": hull["vertices"].astype(float), "faces": hull["faces"].astype(np.int64)}
    job = json.loads((Path(job_dir) / "job.json").read_text(encoding="utf-8"))
    data["capture"] = job.get("capture") or {}
    return data


def join_jobs(first_dir: Path, second_dir: Path, out: Path, *, any_group: bool = False) -> dict:
    from .recon import export as X
    from .recon.errors import NotReconstructable
    from .recon.join import join

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    first, second = load_pass(first_dir), load_pass(second_dir)
    groups = {first["capture"].get("capture_group_id"), second["capture"].get("capture_group_id")}
    if not any_group and (len(groups) != 1 or None in groups):
        raise NotReconstructable("The two jobs are not passes of one capture group; joining unrelated recordings "
                                 "needs --any-group.")
    source = {"first": {"job": str(first_dir), "revision": first["revision"], "capture": first["capture"]},
              "second": {"job": str(second_dir), "revision": second["revision"], "capture": second["capture"]}}
    try:
        result = join(first, second)
    except NotReconstructable as exc:
        (out / "join_refused.json").write_text(json.dumps({"reason": str(exc), **source}, indent=1), encoding="utf-8")
        raise
    colors = None
    if first["colors"] is not None and second["colors"] is not None:
        colors = np.concatenate([first["colors"], second["colors"][result["second_vertices"]]])
    exported = X.write_model(out, result["vertices"], result["faces"], support=result["vertex_class"], colors=colors,
                             T_display=X.display_transform(result["vertices"]))
    import trimesh

    trimesh.Trimesh(result["vertices"], result["faces"], process=False).export(out / "surface_object.ply")
    np.savez_compressed(out / "join.npz", T_first_second=result["T_first_second"],
                        pass_of_vertex=result["pass_of_vertex"], vertex_class=result["vertex_class"])
    files = dict(exported["files"])
    for name in ("join.npz", "surface_object.ply"):
        data = (out / name).read_bytes()
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    report = {"schema": "scanforge-pass-join-v1", **source, "join": result["report"], "files": files,
              "frames": "surface_object.ply: the first pass's object frame (metres); join.npz T_first_second maps "
                        "the second pass into it; model.* in display coordinates",
              "colour": "each pass's own vertex colours" if colors is not None else "none (a pass had no colours)",
              "limits": ["The join is checked on shape and free space only; a shape that is symmetric is refused even "
                         "when its colours would tell the sides apart."]}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    return report


def join_passes_cli(first: Path, second: Path, out: Path, any_group: bool = False) -> int:
    import sys

    from .recon.errors import NotReconstructable

    try:
        report = join_jobs(first, second, out, any_group=any_group)
    except NotReconstructable as exc:
        print(f"join refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"out": str(out), "overlap": report["join"]["overlap"],
                      "residual_mm": report["join"]["residual_mm"], "scale_ratio": report["join"]["scale_ratio"]}))
    return 0
