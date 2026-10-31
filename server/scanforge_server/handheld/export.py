"""Measured handheld exports; open holes and face order are retained, never decimated.

model.ply is the canonical exported evidence mesh: evidence.json.mesh_sha256 hashes its
exact file bytes. All formats use the same triangle sequence; the evidence GLB splits
vertices per face. Additional file hashes identify each export independently. Files are
built in a staging directory and published as a group, with rollback on publish failure.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import shutil
import tempfile

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from ..pipeline.export import model_to_output_transform, dimensions_mm, _write_obj_zip
from .evidence import (COLOURS, LABEL_NAMES, _check_cancel, decode_labels, geometry_sha256,
                       load_measured, mesh_path)
from .poses.contract import resolve_selected, read_selected
from .provenance import atomic_json, sha256, tracked
from .scale import resolve_scale


def _scale(ctx):
    info = resolve_scale(ctx.job_dir, ctx.job)
    manual = ctx.job.get("manual_scale")
    if (manual is None and info.get("scale_source") == "manual"
            and info.get("scale_status") == "metric"
            and info.get("validation_status") == "manual_single_length"):
        manual = info.copy()
    if manual is not None:
        # Use the same effective scale as evidence. Automatic calibration, fit,
        # uncertainty and residuals do not describe this manual measurement.
        info = resolve_scale(ctx.job_dir, {**ctx.job, "manual_scale": manual})
        value = info["meters_per_unit"]
    else:
        info.setdefault("scale_source", "none")
        info.setdefault("scale_status", "unscaled")
        info.setdefault("validation_status", "none")
        applied = info["scale_status"] == "metric" and info["validation_status"] == "calibrated"
        value = float(info.get("meters_per_unit") or 0) if applied else None
        if applied and (not np.isfinite(value) or value <= 0):
            raise ValueError("Applied scale must be finite and positive")
        if not applied:
            info["scale_status"] = "unscaled"
            info.pop("meters_per_unit", None)
        info.setdefault("note", "Metric scale inherits calibration." if applied else "Unscaled: sizes are unknown.")
    info.setdefault("uncalibrated_estimate", None)
    info.setdefault("consistency", {})
    return info, value


def _orientation(ctx):
    orient = dict(ctx.read_json("orient.json", {}) or {})
    up = orient.get("up")
    override = ctx.job.get("orient_override")
    if override:
        if override.get("up_model") is not None:
            up = override["up_model"]
        elif override.get("frame") == "output":
            previous = ctx.read_json("output/report.json", {})
            if "transform_model_to_output" not in previous:
                raise ValueError("Output-frame orientation requires the previous export transform")
            up = np.linalg.solve(np.asarray(previous["transform_model_to_output"])[:3, :3], override["up"])
        else:
            up = override["up"]
        orient.update(source="manual", status="ok")
    elif up is None:
        # A component with no upright frames must still reach the viewer, where the
        # user chooses its up direction. Do not invent successful upright evidence.
        up = [0, 1, 0]
        orient.update(source="none", status="needs_manual", provisional=True,
                      note="Provisional model Y-up for display; please set the up direction in the viewer.")
    up = np.asarray(up, dtype=float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) <= 0:
        raise ValueError("Orientation up must be a finite nonzero three-vector")
    up /= np.linalg.norm(up)
    orient["up"] = up.tolist()
    return orient, up


def _transform(mesh, up, meters_per_unit):
    T = model_to_output_transform(np.asarray(mesh.vertices), up, meters_per_unit)
    mesh.apply_transform(T)
    # Handheld has no table: exact bounding-box centre, exact lowest vertex, not percentiles.
    lo, hi = mesh.bounds
    delta = -np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    mesh.apply_translation(delta)
    T[:3, 3] += delta
    units = meters_per_unit if meters_per_unit is not None else 1 / float(np.max(mesh.extents))
    if meters_per_unit is None:
        mesh.apply_scale(units)
        T[:3, :] *= units
    return T, units


def _object_frame(root):
    """The tracked frame where the target is largest, rotated upright like the review images;
    None without a published mask revision. (The first recorded frame can be a covered lens.)"""
    from .masks import read_json, reconstruction_usable, rotate_cw
    from .provenance import mask_directory
    masks = mask_directory(root)
    report = read_json(masks / "report.json") if masks else None
    rows = [r for r in (report or {}).get("frames", []) if reconstruction_usable(r)]
    if not rows:
        return None
    best = max(rows, key=lambda r: r.get("label_counts", {}).get("object", 0))
    path = root / f"hh/track/f_{int(best['id']):06d}.jpg"
    if not path.exists():
        return None
    table = {f["id"]: f for f in (read_json(root / "hh/frames.json") or {}).get("frames", [])}
    camera = (read_json(root / "hh/mask_request.json") or {}).get("camera_position", "back")
    with Image.open(path) as source:
        im = source.convert("RGB")
    turn = rotate_cw(table.get(best["id"], {}), camera) if best["id"] in table else 0
    return im.rotate(-turn, expand=True) if turn else im


def _thumbnail(root, target, mesh):
    im = _object_frame(root)
    if im is not None:
        im.thumbnail((512, 512))
        im.save(target, "JPEG", quality=88)
        return
    for folder in ("hh/seg/thumbs", "hh/review", "images"):
        for path in sorted((root / folder).glob("*")):
            if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                with Image.open(path) as source:
                    im = source.convert("RGB")
                    im.thumbnail((512, 512))
                    im.save(target, "JPEG", quality=88)
                return
    # Deterministic CPU preview when a producer has not supplied image thumbnails.
    v = np.asarray(mesh.vertices)
    screen = np.column_stack([v[:, 0] - .5 * v[:, 2], -v[:, 1] + .3 * v[:, 2]])
    span = float(np.max(np.ptp(screen, axis=0))) or 1
    screen = (screen - (screen.min(axis=0) + screen.max(axis=0)) / 2) * 440 / span + 256
    im = Image.new("RGB", (512, 512), (28, 32, 40))
    draw = ImageDraw.Draw(im)
    order = np.argsort(mesh.triangles_center[:, 2])[::max(1, len(mesh.faces) // 50000)]
    for i in order:
        draw.polygon([tuple(p) for p in screen[mesh.faces[i]]], fill=(120, 168, 190), outline=(75, 108, 125))
    im.save(target, "JPEG", quality=88)


def _publish(staging: Path, output: Path):
    """Same-volume rename, preserve the prior complete export on any publish error."""
    backup = staging.with_name(staging.name + "-previous")
    if output.exists():
        output.rename(backup)
    try:
        staging.rename(output)
    except BaseException:
        if backup.exists():
            backup.rename(output)
        raise
    if backup.exists():
        shutil.rmtree(backup)


@tracked(inputs=["mesh.json", "mvs", "scale.json", "orient.json", "evidence/evidence.json", "poses",
                 "hh/geomcheck/report.json", "hh/seg/thumbs", "hh/review", "images"],
         outputs=["output"],
         config=lambda ctx: {"manual_scale": ctx.job.get("manual_scale"), "orient_override": ctx.job.get("orient_override")})
def st_export(ctx):
    root = Path(ctx.job_dir)
    info = ctx.read_json("mesh.json")
    source = mesh_path(root, info)
    side = ctx.read_json("evidence/evidence.json")
    if not isinstance(side, dict) or side.get("mesh_sha256") != sha256(source):
        raise ValueError("Evidence mesh hash mismatch; rerun evidence before export")
    mesh = load_measured(source)
    if side.get("geometry_sha256") != geometry_sha256(mesh):
        raise ValueError("Evidence geometry hash mismatch; rerun evidence before export")
    labels = decode_labels(side["labels"], len(mesh.faces))
    support = np.asarray(side["support_views"])
    if support.shape != (len(mesh.faces),) or support.dtype.kind not in "iu" or np.any(support < 0):
        raise ValueError("Evidence support counts do not match the measured mesh")
    scale, meters = _scale(ctx)
    orient, up = _orientation(ctx)
    poses = resolve_selected(root / "poses")
    selection = read_selected(root / "poses")
    if side.get("component") != selection["component"] or side.get("pose_revision") != poses.revision:
        raise ValueError("Evidence selected component/revision changed; rerun evidence")
    T, units = _transform(mesh, up, meters)
    ctx.progress(.1, "Writing measured model exports")
    _check_cancel(ctx.cancel)
    staging = Path(tempfile.mkdtemp(prefix=".handheld-export-", dir=root))
    try:
        mesh.export(staging / "model.glb")
        shutil.copyfile(staging / "model.glb", staging / "model_web.glb")
        coloured = trimesh.Trimesh(vertices=mesh.vertices[mesh.faces].reshape(-1, 3),
                                   faces=np.arange(3 * len(mesh.faces)).reshape(-1, 3), process=False)
        coloured.visual.vertex_colors = np.repeat(COLOURS[labels], 3, axis=0)
        coloured.export(staging / "model_evidence.glb")
        _write_obj_zip(mesh, staging / "model_obj.zip", "model")
        _check_cancel(ctx.cancel)
        plain = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=mesh.faces.copy(), process=False)
        plain.face_attributes["evidence"] = labels
        # The PLY contract is uchar; the JSON always keeps the exact, unclipped count.
        plain.face_attributes["support_views"] = np.minimum(support, 255).astype(np.uint8)
        plain.export(staging / "model.ply", include_attributes=True)
        zup = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=mesh.faces.copy(), process=False)
        M = np.eye(4)
        M[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        if meters is not None:
            M[:3, :3] *= 1000
        zup.apply_transform(M)
        zup.export(staging / "model.stl")
        _thumbnail(root, staging / "thumbnail.jpg", mesh)
        ctx.progress(.8, "Recording mesh hashes and dimensions")
        counts = {name: int(np.count_nonzero(labels == i)) for i, name in enumerate(LABEL_NAMES)}
        areas = {name: float(mesh.area_faces[labels == i].sum()) for i, name in enumerate(LABEL_NAMES)}
        area_units = "m2" if meters is not None else "normalized_units_squared"
        file_hashes = {p.name: sha256(p) for p in staging.iterdir() if p.is_file()}
        exported_side = {**side, "source_mesh_sha256": side["mesh_sha256"],
                         "source_geometry_sha256": side["geometry_sha256"],
                         "mesh_file": "model.ply", "mesh_sha256": file_hashes["model.ply"],
                         "geometry_sha256": geometry_sha256(load_measured(staging / "model.ply")),
                         "counts": counts, "areas": areas,
                         "area_units": area_units, "threshold_units": "model",
                         "output_units_per_model_unit": units, "transform_model_to_output": T.tolist(),
                         "file_hashes": file_hashes, "ply_support_views_saturated_at": 255}
        atomic_json(staging / "evidence.json", exported_side)
        evidence = {k: exported_side[k] for k in ("thresholds_version", "thresholds", "counts", "areas", "area_units",
                                                 "mesh_sha256", "mesh_file", "note")}
        evidence["sidecar"] = "evidence.json"
        evidence["threshold_units"] = "model"
        dims = dimensions_mm(mesh) if meters is not None else None
        files = sorted([p.name for p in staging.iterdir()] + ["report.json"])
        report = {"capture_mode": "handheld", "scaled": meters is not None, "scale": scale,
                  "meters_per_unit": meters, "output_units_per_model_unit": units,
                  "transform_model_to_output": T.tolist(), "dimensions": dims,
                  "faces": len(mesh.faces), "vertices": len(mesh.vertices), "mesh_engine": info.get("engine"),
                  "mesh_notes": info.get("notes", []), "mesh_kind": "measured_open_holes", "orientation": orient,
                  "evidence": evidence, "components": [asdict(c) for c in poses.components],
                  "selected_component": selection["component"], "pose_backend": poses.backend,
                  "pose_revision": poses.revision, "identity_check": ctx.read_json("hh/geomcheck/report.json", {}),
                  "files": files, "file_hashes": {**file_hashes, "evidence.json": sha256(staging / "evidence.json")},
                  "output_units": "m" if meters is not None else "normalized",
                  "stl_units": "mm" if meters is not None else "normalized",
                  "stl_note": "Geometry only, Z-up; see evidence.json and report.json for surface support.",
                  "real_size_ar": meters is not None}
        atomic_json(staging / "report.json", report)
        _check_cancel(ctx.cancel)
        _publish(staging, root / "output")
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    update = {"result": {k: report[k] for k in ("capture_mode", "dimensions", "scaled", "scale", "faces", "files", "evidence")},
              "scale": scale, "evidence": evidence}
    override = ctx.job.get("orient_override")
    if override and override.get("frame") == "output" and override.get("up_model") is None:
        # Resolve legacy/API-fallback directions once. Reusing an output-frame direction
        # with the new output transform on every retry would rotate the model repeatedly.
        update["orient_override"] = {**override, "up_model": up.tolist()}
        ctx.job["orient_override"] = update["orient_override"]
    ctx.update_job(update)
    ctx.progress(1, "Measured model exported")


# ---------------------------------------------------------------------------------------------
# BundleSDF route (docs/BUNDLESDF-ROUTE.md R6): the selected revision's textured neural-SDF mesh
# is the product. The evidence contract is classic-only; this branch never claims evidence.

ROUTE_SCALE_NOTE = "Metric from the phone's depth sensor via BundleSDF; size accuracy is not validated."


def _route_scale(ctx):
    manual = ctx.job.get("manual_scale")
    if manual is not None:
        value = float(manual["meters_per_unit"])
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Manual scale must be finite and positive")
        info = {**manual, "scale_source": "manual", "scale_status": "metric",
                "validation_status": "manual_single_length", "meters_per_unit": value}
        return info, value
    return {"scale_source": "metric_depth", "scale_status": "metric", "validation_status": "none",
            "export_scale_status": "depth_metric", "meters_per_unit": 1.0, "note": ROUTE_SCALE_NOTE,
            "uncalibrated_estimate": None, "consistency": {}}, 1.0


def _support_report(support):
    """The honest-surface clip of the route mesh (poses/surface_support.py) for the report."""
    if not support:
        return None
    keys = ("status", "removed_area_fraction", "removed_face_fraction", "faces", "faces_removed", "vertices",
            "vertices_supported", "frames", "pose_source", "observed_points", "params", "unclipped")
    out = {k: support.get(k) for k in keys}
    out["note"] = ("Surface no observed object depth supports was removed; the unclipped mesh is kept in the "
                   "pose revision." if support.get("status") == "applied" else
                   "Too little of the mesh is supported by observed object depth; the unclipped mesh was exported.")
    return out


@tracked(inputs=["orient.json", "poses", "hh/seg/thumbs", "hh/review", "images"], outputs=["output"],
         config=lambda ctx: {"route": "bundlesdf", "manual_scale": ctx.job.get("manual_scale"),
                             "orient_override": ctx.job.get("orient_override")})
def st_export_textured(ctx):
    """GLB (texture embedded), OBJ + MTL + PNG zip and STL, all from one transformed mesh."""
    from .poses.contract import revision_path
    root = Path(ctx.job_dir)
    selection = read_selected(root / "poses")
    poses = resolve_selected(root / "poses")
    component = poses.component(selection["component"])
    if component.geometry is None or component.diagnostics.get("route") != "bundlesdf":
        raise ValueError("The selected pose revision has no BundleSDF textured mesh; run the bundlesdf stage again")
    source = revision_path(root / "poses", poses.backend["name"], poses.revision).parent / component.geometry["file"]
    mesh = trimesh.load(source, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("The BundleSDF mesh is empty")
    if getattr(mesh.visual, "kind", None) != "texture":
        raise ValueError("The BundleSDF mesh has no texture")
    scale, meters = _route_scale(ctx)
    orient, up = _orientation(ctx)
    T, units = _transform(mesh, up, meters)
    ctx.progress(.1, "Writing the textured model")
    _check_cancel(ctx.cancel)
    staging = Path(tempfile.mkdtemp(prefix=".handheld-export-", dir=root))
    try:
        mesh.export(staging / "model.glb")
        shutil.copyfile(staging / "model.glb", staging / "model_web.glb")
        _write_obj_zip(mesh, staging / "model_obj.zip", "model")
        zup = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=mesh.faces.copy(), process=False)
        M = np.eye(4)
        M[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        M[:3, :3] *= 1000
        zup.apply_transform(M)
        zup.export(staging / "model.stl")
        _thumbnail(root, staging / "thumbnail.jpg", mesh)
        _check_cancel(ctx.cancel)
        file_hashes = {p.name: sha256(p) for p in staging.iterdir() if p.is_file()}
        files = sorted([p.name for p in staging.iterdir()] + ["report.json"])
        diagnostics = component.diagnostics
        report = {"capture_mode": "handheld", "route": "bundlesdf", "scaled": True, "scale": scale,
                  "meters_per_unit": meters, "output_units_per_model_unit": units,
                  "transform_model_to_output": T.tolist(), "dimensions": dimensions_mm(mesh),
                  "faces": len(mesh.faces), "vertices": len(mesh.vertices), "mesh_engine": "bundlesdf_neural_sdf",
                  "mesh_kind": "textured_neural_sdf", "orientation": orient,
                  "components": [asdict(c) for c in poses.components], "selected_component": selection["component"],
                  "pose_backend": poses.backend, "pose_revision": poses.revision,
                  "coverage": diagnostics.get("coverage"), "stream": diagnostics.get("stream"),
                  "texture": {"files": diagnostics.get("texture_files"), "source": component.geometry["file"]},
                  "surface_support": _support_report(diagnostics.get("surface_support")),
                  "files": files, "file_hashes": file_hashes, "output_units": "m", "stl_units": "mm",
                  "stl_note": "Geometry only, Z-up, millimetres; GLB/OBJ are metres, Y-up, textured.",
                  "usdz": None, "usdz_note": "The server has no USDZ writer; GLB and OBJ carry the texture.",
                  "evidence": None, "evidence_note": "Per-face evidence belongs to the classic route only.",
                  "real_size_ar": True}
        atomic_json(staging / "report.json", report)
        _publish(staging, root / "output")
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    update = {"result": {k: report[k] for k in ("capture_mode", "dimensions", "scaled", "scale", "faces", "files")},
              "scale": scale}
    override = ctx.job.get("orient_override")
    if override and override.get("frame") == "output" and override.get("up_model") is None:
        update["orient_override"] = {**override, "up_model": up.tolist()}
        ctx.job["orient_override"] = update["orient_override"]
    ctx.update_job(update)
    ctx.progress(1, "Textured model exported")
