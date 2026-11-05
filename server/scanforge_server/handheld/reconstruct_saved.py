"""Repeatable reconstruction from a pinned saved route, without rerunning tracking.

Keeps a train/holdout experiment separate from the optional all-view deliverable.
Original jobs, pose revisions and exported models are read-only inputs.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np


def saved_route(job_dir):
    """Locate the saved route matching the selected immutable revision, not newest mtime."""
    from .poses.contract import read_selected, revision_path
    root = Path(job_dir).resolve()
    selection = read_selected(root / "poses")
    if selection["backend"] != "bundlesdf" or selection["component"] != 0 or not selection.get("revision"):
        raise ValueError("Saved reconstruction requires a selected immutable BundleSDF component 0")
    revision = revision_path(root / "poses", selection["backend"], selection["revision"]).parent
    native = (revision / "native_result.json").read_bytes()
    expected = json.loads(native)
    for route in sorted((root / "hh/bundlesdf_work").glob("route-*")):
        result = route / "output/result.json"
        if result.is_file() and json.loads(result.read_bytes()) == expected:
            return route, revision, selection
    raise ValueError("No saved tracking inputs match the selected pose revision; refusing to mix gauges")


def _write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _deliver(mesh, destination, job_dir, selection):
    """Viewer GLB/PLY in metres and STL in mm, using the source's pinned orientation."""
    from .export import _transform
    destination.mkdir()
    orient_path = Path(job_dir) / "orient.json"
    orient = json.loads(orient_path.read_bytes()) if orient_path.is_file() else {}
    if orient.get("pose_revision") != selection["revision"]:
        orient = {}
    elif (Path(job_dir) / "job.json").is_file():
        from .orient import resolve_orientation
        job = json.loads((Path(job_dir) / "job.json").read_bytes())
        if job.get("orient_override"):
            orient = resolve_orientation(Path(job_dir), job)
    up = orient.get("up") or [0, 1, 0]
    transformed = mesh.copy()
    T, _ = _transform(transformed, up, 1.)
    transformed.export(destination / "model.glb")
    transformed.export(destination / "model.ply")
    stl = transformed.copy()
    stl.apply_transform(np.array([[1000, 0, 0, 0], [0, 0, -1000, 0], [0, 1000, 0, 0], [0, 0, 0, 1]]))
    stl.export(destination / "model.stl")
    return {"transform_model_to_output": T.tolist(), "glb_ply_units": "m", "stl_units": "mm",
            "dimensions_mm": (transformed.extents * 1000).tolist(),
            "scale": "uncalibrated phone depth; size accuracy not validated",
            "orientation": orient or {"source": "provisional", "up": up},
            "file_sha256": {p.name: _sha(p) for p in destination.iterdir()}}


def reconstruct_job(job_dir, output_dir, *, params=None, all_views=False, recolour=True, max_eval=48):
    """Build/evaluate train-only candidate; optionally export a separate all-view result.

    The candidate evaluation never describes the all-view result as held out.
    Publication is one rename into a NEW directory; earlier results are retained.
    """
    import trimesh
    from .poses import rgbd_fusion as fusion
    from .poses import reconstruction_eval as evaluation
    from .poses import surface_color

    start = time.perf_counter()
    job_dir, output_dir = Path(job_dir).resolve(), Path(output_dir).resolve()
    route, revision, selection = saved_route(job_dir)
    if output_dir == job_dir or output_dir.is_relative_to(job_dir):
        raise ValueError("Output must be outside the source job")
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    params = params or fusion.FusionParams()
    inputs = fusion.load_saved_inputs(route, revision_dir=revision)
    manifest = json.loads((route / "input/manifest.json").read_bytes())
    poses_path = revision / "poses.json"
    published = json.loads(poses_path.read_bytes()) if poses_path.is_file() else {}
    source_registration = next((c.get("diagnostics", {}).get("registration")
                                for c in published.get("components", []) if c.get("id") == 0), None)
    colour_args = {}
    if (job_dir / "hh/track").is_dir() and manifest.get("track_intrinsics", {}).get("K"):
        colour_args = {"rgb_directory": job_dir / "hh/track",
                       "rgb_intrinsics": manifest["track_intrinsics"]["K"]}
    split = evaluation.temporal_split(inputs.frame_ids, inputs.poses, max_eval=max_eval)
    split.update(manifest_sha256=inputs.provenance["manifest_sha256"],
                 result_sha256=inputs.provenance["native_result_sha256"], component=0)
    if not split["train_frame_ids"] or not split["eval_frame_ids"]:
        raise ValueError("Not enough valid saved views for a reconstruction holdout")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".saved-reconstruction-", dir=output_dir.parent))
    try:
        fusion_report = fusion.reconstruct(route, staging / "candidate", revision_dir=revision,
                                          params=params, split=split)
        candidate_path = staging / "candidate/model.ply"
        candidate = trimesh.load(candidate_path, force="mesh", process=False)
        colour_report = None
        if recolour:
            candidate, colour_report = surface_color.colour_surface(
                candidate, inputs.sequence, {i: inputs.poses[i] for i in split["train_frame_ids"]}, inputs.K, **colour_args)
            candidate.export(staging / "candidate/colour.glb")
            _write(staging / "candidate/colour.json", colour_report)
        # Production raw/carved baselines used every frame: explicitly reported by evaluator.
        meshes = {"candidate": candidate_path}
        for name, filename in (("raw", "textured_mesh.obj"), ("previous", "textured_mesh_supported.obj")):
            path = revision / "geometry" / filename
            if path.is_file():
                meshes[name] = path
        measured = evaluation.run_evaluation(route, meshes, staging / "evaluation", revision=revision,
                                             max_eval=max_eval, split_file=staging / "candidate/split.json")
        candidate_metrics = measured["meshes"]["candidate"]["summary"]
        previous_metrics = measured["meshes"].get("previous", {}).get("summary")
        comparison = {"status": "no_previous_baseline"}
        if previous_metrics:
            keys = ("silhouette_iou", "silhouette_coverage", "depth_inlier_coverage")
            deltas = {k: candidate_metrics[k] - previous_metrics[k]
                      for k in keys if candidate_metrics.get(k) is not None and previous_metrics.get(k) is not None}
            comparison = {"status": "improves_all_three" if len(deltas) == 3 and all(v >= 0 for v in deltas.values())
                          else "tradeoff_or_regression", "delta": deltas,
                          "note": "Reference consistency on the reconstruction split; not ground-truth accuracy."}
        final_report = None
        deliver_mesh = candidate
        if all_views:
            full_split = {**split, "train_frame_ids": sorted(inputs.poses),
                          "heldout_frame_ids": [], "eval_frame_ids": [], "rule": "all valid refined views; no holdout"}
            final_report = fusion.reconstruct(route, staging / "all_views", revision_dir=revision,
                                             params=params, split=full_split)
            deliver_mesh = trimesh.load(staging / "all_views/model.ply", force="mesh", process=False)
            if recolour:
                deliver_mesh, full_colour = surface_color.colour_surface(
                    deliver_mesh, inputs.sequence, inputs.poses, inputs.K, **colour_args)
                _write(staging / "all_views/colour.json", full_colour)
                deliver_mesh.export(staging / "all_views/colour.glb")
        deliver = _deliver(deliver_mesh, staging / "deliverable", job_dir, selection)
        report = {"format": "scanforge-saved-reconstruction-v1", "source_job": str(job_dir),
                  "source_route": str(route), "pose_selection": selection,
                  "source_registration": source_registration,
                  "parameters": asdict(params), "all_views_deliverable": all_views,
                  "candidate_metrics": candidate_metrics, "comparison_to_previous": comparison,
                  "candidate_colour": colour_report, "deliverable": deliver,
                  "limitations": measured["limitations"],
                  "implementation_sha256": {Path(m.__file__).name: _sha(m.__file__)
                                             for m in (fusion, evaluation, surface_color)},
                  "orchestrator_sha256": _sha(__file__), "seconds": round(time.perf_counter() - start, 3)}
        if source_registration and source_registration.get("status") == "inconsistent":
            report["limitations"] = [*report["limitations"],
                                     "The source registration was inconsistent; saved-pose fusion does not repair tracking breaks."]
        # Reports should point to the published location, never a discarded staging name.
        for path in staging.rglob("*.json"):
            text = path.read_text(encoding="utf-8")
            text = text.replace(json.dumps(str(staging))[1:-1], json.dumps(str(output_dir))[1:-1])
            path.write_text(text, encoding="utf-8")
        _write(staging / "report.json", report)
        staging.rename(output_dir)
        return report
    finally:
        # Only the temporary directory we created; no user/source folder is removed.
        if staging.exists():
            shutil.rmtree(staging)
