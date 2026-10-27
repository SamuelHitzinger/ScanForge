"""Final model: orient (table = horizontal, object standing on y=0), apply metric scale, write
GLB (full + web-sized), OBJ zip, STL (mm, Z-up) and PLY, plus dimensions and a report."""
from __future__ import annotations

import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import trimesh

WEB_MAX_FACES = 400_000


def rotation_to_y_up(up: np.ndarray) -> np.ndarray:
    up = up / np.linalg.norm(up)
    target = np.array([0.0, 1.0, 0.0])
    v = np.cross(up, target)
    c = float(up @ target)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def model_to_output_transform(vertices: np.ndarray, up: np.ndarray, meters_per_unit: float | None) -> np.ndarray:
    """4x4 transform from COLMAP model coordinates to the output frame (metres if scaled,
    y up, object base at y=0, centred in x/z)."""
    R = rotation_to_y_up(np.asarray(up, dtype=float))
    s = meters_per_unit or 1.0
    v = (s * (R @ vertices.T)).T
    base = np.percentile(v[:, 1], 0.5)
    lo, hi = np.percentile(v, 1, axis=0), np.percentile(v, 99, axis=0)
    centre = (lo + hi) / 2
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = -np.array([centre[0], base, centre[2]])
    return T


def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise RuntimeError(f"{path.name} contains no mesh")
    return mesh


def dimensions_mm(mesh: trimesh.Trimesh) -> dict:
    lo, hi = mesh.bounds
    ext = (hi - lo) * 1000
    obb = mesh.bounding_box_oriented.primitive.extents * 1000
    return {"width_mm": float(ext[0]), "depth_mm": float(ext[2]), "height_mm": float(ext[1]),
            "oriented_box_mm": sorted([float(x) for x in obb], reverse=True)}


def export_job(ctx) -> None:
    job_dir: Path = ctx.job_dir
    out = job_dir / "output"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    mesh_info = ctx.read_json("mesh.json")
    scale_info = ctx.read_json("scale.json", {}) or {}
    manual = ctx.job.get("manual_scale")  # {"meters_per_unit": ...} set from the viewer
    meters_per_unit = (manual or {}).get("meters_per_unit") or scale_info.get("meters_per_unit")
    scaled = bool(meters_per_unit)
    up = np.array(ctx.read_json("orient.json")["up"])

    ctx.progress(0.05, "Loading the model")
    src = job_dir / mesh_info["textured"]
    mesh = load_mesh(src)
    T = model_to_output_transform(np.asarray(mesh.vertices), up, meters_per_unit)
    mesh.apply_transform(T)
    if not scaled:
        # Unknown units: normalise the largest extent to 1 so viewers behave; flagged everywhere.
        ext = float(np.max(mesh.extents))
        if ext > 0:
            mesh.apply_scale(1.0 / ext)

    name = "model"
    ctx.progress(0.25, "Writing GLB")
    mesh.export(out / f"{name}.glb")

    web = job_dir / "mvs" / "scene_textured_web.obj"
    if len(mesh.faces) > WEB_MAX_FACES and mesh_info.get("engine") == "openmvs":
        ctx.progress(0.35, "Making a lighter copy for the phone viewer")
        try:
            factor = WEB_MAX_FACES / len(mesh.faces)
            ctx.openmvs("export", "TextureMesh", "-i", "scene.mvs", "-m", mesh_info["surface"], "-o",
                        "scene_textured_web.obj", "--export-type", "obj", "--decimate", f"{factor:.4f}",
                        "--resolution-level", "1", "-w", str(job_dir / "mvs"))
            web_mesh = load_mesh(web)
            web_mesh.apply_transform(T)
            if not scaled:
                web_mesh.apply_scale(1.0 / ext)
            web_mesh.export(out / f"{name}_web.glb")
        except Exception as err:  # the full GLB is still there
            ctx.warnings.append(f"Couldn't make the light viewer copy ({err}); the viewer loads the full model.")
            shutil.copyfile(out / f"{name}.glb", out / f"{name}_web.glb")
    else:
        shutil.copyfile(out / f"{name}.glb", out / f"{name}_web.glb")

    ctx.progress(0.6, "Writing OBJ")
    _write_obj_zip(mesh, out / f"{name}_obj.zip", name)

    ctx.progress(0.75, "Writing STL and PLY")
    zup = mesh.copy()
    # y-up metres -> Z-up millimetres for CAD/slicers: (x, y, z) -> (x, -z, y)
    M = np.eye(4)
    M[:3, :3] = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    zup.apply_transform(M)
    if scaled:
        zup.apply_scale(1000.0)
    zup.visual = trimesh.visual.ColorVisuals(zup)
    zup.export(out / f"{name}.stl")
    plain = mesh.copy()
    plain.visual = trimesh.visual.ColorVisuals(plain)
    plain.export(out / f"{name}.ply")

    # diagnostics (unmasked + masked dense clouds) for transparency
    dense = job_dir / "dense"
    if (dense / "fused.ply").exists():
        shutil.copyfile(dense / "fused.ply", out / "object_points.ply")

    thumbs = sorted((job_dir / "seg" / "review").glob("kf_*.jpg"))
    if thumbs:
        shutil.copyfile(thumbs[0], out / "thumbnail.jpg")

    dims = dimensions_mm(mesh) if scaled else None
    report = {
        "scaled": scaled,
        "scale": {**({k: scale_info.get(k) for k in ("method", "rel_uncertainty", "markers", "rms_mm")} if scale_info else {}),
                  **({"method": "manual"} if manual else {})},
        "meters_per_unit": meters_per_unit,
        "dimensions": dims,
        "faces": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "mesh_engine": mesh_info.get("engine"),
        "mesh_note": mesh_info.get("note"),
        "sfm": ctx.read_json("colmap/stats.json"),
        "masks": (ctx.read_json("seg/masks_report.json", {}) or {}).get("counts"),
        "transform_model_to_output": T.tolist(),
        "files": sorted(p.name for p in out.iterdir()),
    }
    ctx.write_json("output/report.json", report)
    ctx.update_job({"result": {"dimensions": dims, "scaled": scaled, "faces": report["faces"],
                               "files": report["files"]}})
    ctx.progress(1.0, "Done")


def _write_obj_zip(mesh: trimesh.Trimesh, path: Path, name: str) -> None:
    from trimesh.exchange.obj import export_obj

    result = export_obj(mesh, include_texture=True, return_texture=True, mtl_name=f"{name}.mtl")
    obj_text, textures = result if isinstance(result, tuple) else (result, {})
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.obj", obj_text)
        for fname, data in textures.items():
            z.writestr(fname, data)
