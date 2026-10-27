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

from .tools import Cancelled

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


def model_to_output_transform(vertices: np.ndarray, up: np.ndarray, meters_per_unit: float | None,
                              table_offset: float | None = None) -> np.ndarray:
    """4x4 transform from COLMAP model coordinates to the output frame (metres if scaled,
    y up, the table at y=0, object centred in x/z).

    y=0 is the TABLE PLANE when it is known and the object stands on it (a ball touches the table
    at a point no camera sees, so the mesh's lowest point is above the table); otherwise the
    object's lowest part."""
    R = rotation_to_y_up(np.asarray(up, dtype=float))
    s = meters_per_unit or 1.0
    v = (s * (R @ vertices.T)).T
    low = np.percentile(v[:, 1], 0.5)
    base = low
    if table_offset is not None:
        table = s * table_offset          # R maps `up` to +y, so y = s * (up . x)
        height = np.percentile(v[:, 1], 99.5) - table
        # use the table only if the object rests on it: nothing well below it, and the
        # object's lowest part within 15 % of its height above it
        if height > 0 and low >= table - 0.02 * height and low - table <= 0.15 * height:
            base = table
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


def _footprint(points_xz: np.ndarray) -> tuple[float, float]:
    """Caliper measurement of the footprint: width = the narrowest caliper opening (minimum
    width, found with an edge of the convex hull flush against the jaw), length = the extent
    along that jaw. A box gives its sides, a mug gives handle-tip-to-rim x diameter. (The
    minimum-AREA rectangle turns diagonal for a mug; the largest extent is a box's diagonal.)"""
    from scipy.spatial import ConvexHull

    pts = points_xz.astype(float)
    try:
        hull = pts[ConvexHull(pts).vertices]
    except Exception:  # degenerate (collinear) footprint
        hull = pts
    if len(hull) < 2:
        return 0.0, 0.0
    edges = np.roll(hull, -1, axis=0) - hull
    norms = np.linalg.norm(edges, axis=1)
    edges = edges[norms > 1e-12] / norms[norms > 1e-12, None]
    widths, lengths = [], []
    for u in edges:
        perp = np.array([-u[1], u[0]])
        widths.append(np.ptp(hull @ perp))
        lengths.append(np.ptp(hull @ u))
    widths, lengths = np.array(widths), np.array(lengths)
    # The minimum width is often a plateau (a round body sets the width for a range of jaw angles,
    # e.g. a mug with a handle); within it, measure the length the way a person would: the longest.
    near = widths <= widths.min() * 1.01 + 1e-9
    k = int(np.flatnonzero(near)[np.argmax(lengths[near])])
    width, length = widths[k], lengths[k]
    return float(max(length, width)), float(min(length, width))


def _main_parts(mesh: trimesh.Trimesh) -> np.ndarray:
    """Vertices of the connected parts that carry at least 1 % of the surface area. Stray specks
    are disconnected and tiny; real extremities (a handle tip, a spout) are connected, so they
    are always kept (distance-based trimming would cut exactly those)."""
    # Geometry-only copy with coincident positions merged: textured meshes duplicate vertices along
    # UV seams, which would otherwise split the surface into thousands of "parts".
    geo = trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces), process=False)
    geo.merge_vertices(merge_tex=True, merge_norm=True)
    labels = trimesh.graph.connected_component_labels(geo.face_adjacency, node_count=len(geo.faces))
    area = np.bincount(labels, weights=geo.area_faces)
    keep_labels = np.flatnonzero(area >= 0.01 * area.sum())
    if len(keep_labels) == 0:
        keep_labels = np.array([int(np.argmax(area))])
    faces = geo.faces[np.isin(labels, keep_labels)]
    return geo.vertices[np.unique(faces)]


def dimensions_mm(mesh: trimesh.Trimesh) -> dict:
    """Size of the object standing on the table (output frame: metres, y up, base at y=0).

    Primary numbers cover ALL significant geometry (a flange, thin base or handle tip is never
    hidden): the smallest footprint rectangle and the height of the main connected parts.
    `above_base` repeats the footprint without the lowest 2 % of the height, where a thin rim of
    table left by mask dilation can sit; the UI shows it only when the two differ noticeably."""
    v = _main_parts(mesh)
    height = float(v[:, 1].max())
    length, width = _footprint(v[:, [0, 2]])
    out = {"length_mm": float(length * 1000), "width_mm": float(width * 1000), "height_mm": height * 1000}
    body = v[v[:, 1] > 0.02 * height][:, [0, 2]]
    if len(body) >= 10:
        bl, bw = _footprint(body)
        out["above_base"] = {"length_mm": float(bl * 1000), "width_mm": float(bw * 1000),
                             "cutoff_mm": 0.02 * height * 1000}
    return out


def export_job(ctx) -> None:
    job_dir: Path = ctx.job_dir
    out = job_dir / "output"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    mesh_info = ctx.read_json("mesh.json")
    scale_info = ctx.read_json("scale.json", {}) or {}
    manual = ctx.job.get("manual_scale")  # {"meters_per_unit": ...} set from the viewer
    meters_per_unit = (manual or {}).get("meters_per_unit") or scale_info.get("meters_per_unit")
    if not manual and meters_per_unit and scale_info.get("method") == "aruco":
        # The user measured the printed 100 mm line after the scan: correct for printer scaling.
        used = float(scale_info.get("sheet_factor") or 1.0)
        wanted = float(ctx.job.get("sheet_factor") or used)
        meters_per_unit *= wanted / used
    scaled = bool(meters_per_unit)
    up = np.array(ctx.read_json("orient.json")["up"])

    ctx.progress(0.05, "Loading the model")
    src = job_dir / mesh_info["textured"]
    mesh = load_mesh(src)
    orient = ctx.read_json("orient.json")
    T = model_to_output_transform(np.asarray(mesh.vertices), up, meters_per_unit, orient.get("table_offset"))
    mesh.apply_transform(T)
    ext = 1.0
    if not scaled:
        # Unknown units: normalise the largest extent to 1 so viewers behave; flagged everywhere.
        ext = float(np.max(mesh.extents)) or 1.0
        mesh.apply_scale(1.0 / ext)
    # output units per COLMAP model unit (metres if scaled); used by the manual scale tool
    out_per_model = (meters_per_unit or 1.0) / (1.0 if scaled else ext)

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
        except Cancelled:
            raise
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
        "output_units_per_model_unit": out_per_model,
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
