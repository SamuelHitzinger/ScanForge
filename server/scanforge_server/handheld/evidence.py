"""Versioned face support in the selected component's unchanged model frame.

ev-1 samples each triangle at its centroid (not a coverage guarantee for its whole
area). A view supports that sample only on a surface-valid pixel, facing the camera,
and when Open3D's first ray intersection is that triangle. Residual is the centroid's
nearest fused-point distance. Low residual means <= 3 times the median nearest-other
point spacing of the finite, unique fused cloud; at most 100,000 evenly indexed points
are queried against the full cloud to estimate spacing. No usable spacing means no
observed claim. These model-unit thresholds never depend on export/manual scale.

Sidecar face order is the loaded textured mesh's order, also used by export. Labels are
base64 uint8 (0 observed, 1 weak, 2 inferred); support_views stores exact integer counts.
This is evidence of support, not a metrology or surface-accuracy claim.
"""
from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from ..pipeline.tools import Cancelled
from . import labels as label_maps
from .poses.contract import read_selected, resolve_selected, parse_frame_name
from .provenance import atomic_json, mask_directory, sha256, tracked

THRESHOLDS_VERSION = "ev-1"
LABEL_NAMES = ("observed", "weak", "inferred")
COLOURS = np.array([[60, 207, 122, 255], [255, 181, 71, 255], [255, 93, 93, 255]], dtype=np.uint8)


def mesh_path(root: Path, info: dict) -> Path:
    path = (root / info["textured"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Measured mesh must stay inside the job directory")
    return path


def load_measured(path: Path) -> trimesh.Trimesh:
    # Identical load path for evidence and export; do not merge, repair or reorder faces.
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError("Measured mesh contains no triangles")
    if not np.isfinite(mesh.vertices).all() or not np.max(mesh.extents) > 0:
        raise ValueError("Measured mesh has invalid vertices or extent")
    return mesh


def geometry_sha256(mesh: trimesh.Trimesh) -> str:
    """Additional guard against changed loader face ordering/material grouping."""
    digest = hashlib.sha256()
    for a, dtype in [(mesh.vertices, "<f8"), (mesh.faces, "<i8")]:
        digest.update(np.asarray(a.shape, dtype="<i8").tobytes())
        digest.update(np.asarray(a, dtype=dtype).tobytes())
    return digest.hexdigest()


def encode_labels(values) -> dict:
    a = np.asarray(values, dtype=np.uint8)
    return {"encoding": "base64", "dtype": "uint8", "count": len(a),
            "codes": dict(enumerate(LABEL_NAMES)), "data": base64.b64encode(a.tobytes()).decode("ascii")}


def decode_labels(block: dict, face_count: int) -> np.ndarray:
    if block.get("encoding") != "base64" or block.get("dtype") != "uint8":
        raise ValueError("Unsupported evidence label encoding")
    a = np.frombuffer(base64.b64decode(block["data"], validate=True), dtype=np.uint8)
    if len(a) != face_count or block.get("count") != face_count or np.any(a > 2):
        raise ValueError("Evidence labels do not match the measured mesh faces")
    return a


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled("Cancelled")


def evaluate_faces(mesh, views, dense_points, *, filled_faces=(), cancel=None, progress=None):
    """Evaluate iterator of {id, T_CO, K, validity}; K uses pixel-centre origin (0,0).

    Visibility rays use a recentered, unit-extent copy to keep float32 ray tests stable.
    Labels, residuals and area accounting remain in the original model frame.
    """
    import open3d as o3d

    _check_cancel(cancel)
    centres = np.asarray(mesh.triangles_center)
    normals = np.asarray(mesh.face_normals)
    n = len(mesh.faces)
    extent = float(np.max(mesh.extents))
    origin = mesh.bounds.mean(axis=0)
    vertices = ((mesh.vertices - origin) / extent).astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices),
                        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)))
    points = np.asarray(dense_points, dtype=np.float64).reshape(-1, 3)
    points = np.unique(points[np.isfinite(points).all(axis=1)], axis=0)
    residual = np.full(n, np.inf)
    spacing = None
    if len(points) >= 2:
        tree = cKDTree(points)
        sample = points[np.linspace(0, len(points) - 1, min(len(points), 100_000), dtype=int)]
        distances = tree.query(sample, k=2)[0][:, 1]
        usable = distances[np.isfinite(distances) & (distances > 0)]
        spacing = float(np.median(usable)) if len(usable) else None
        residual = tree.query(centres)[0]
    limit = None if spacing is None else 3 * spacing
    support = np.zeros(n, dtype=np.uint32)
    near = np.zeros(n, dtype=np.uint32)
    seen = set()
    for v in views:
        _check_cancel(cancel)
        if v["id"] in seen:
            continue  # a repeated camera record is not an additional valid view
        seen.add(v["id"])
        T, K = np.asarray(v["T_CO"]).reshape(4, 4), np.asarray(v["K"]).reshape(3, 3)
        valid = np.asarray(v["validity"], dtype=bool)
        h, w = valid.shape
        C = -T[:3, :3].T @ T[:3, 3]
        for start in range(0, n, 65536):
            _check_cancel(cancel)
            ids = np.arange(start, min(start + 65536, n))
            P = centres[ids]
            Pc = P @ T[:3, :3].T + T[:3, 3]
            ray = P - C
            distance = np.linalg.norm(ray, axis=1)
            unit = ray / np.maximum(distance[:, None], np.finfo(float).tiny)
            cosine = -np.einsum("ij,ij->i", normals[ids], unit)
            usable = (Pc[:, 2] > 0) & (distance > 0) & (cosine > 0)
            uv = np.full((len(ids), 2), -1.)
            projected = Pc[usable] @ K.T
            uv[usable] = projected[:, :2] / projected[:, 2, None]
            inside = usable & (uv[:, 0] >= -.5) & (uv[:, 0] < w - .5) & (uv[:, 1] >= -.5) & (uv[:, 1] < h - .5)
            local = np.flatnonzero(inside)
            xy = np.floor(uv[local] + .5).astype(int)
            local = local[valid[xy[:, 1], xy[:, 0]]]
            if not len(local):
                continue
            rays = np.column_stack([np.broadcast_to((C - origin) / extent, (len(local), 3)), unit[local]])
            hit = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
            hit_ids, hit_t = hit["primitive_ids"].numpy(), hit["t_hit"].numpy()
            visible = (hit_ids == ids[local]) & (np.abs(hit_t - distance[local] / extent) <= 1e-5)
            chosen = local[visible]
            support[ids[chosen]] += 1
            near[ids[chosen]] += (cosine[chosen] >= .5 - 1e-12).astype(np.uint32)
        if progress:
            progress(len(seen))
    values = np.full(n, 2, dtype=np.uint8)
    values[support > 0] = 1
    if limit is not None:
        values[(support >= 3) & (near >= 2) & (residual <= limit)] = 0
    filled = np.asarray(filled_faces)
    if filled.size:
        if filled.dtype == bool:
            if filled.shape != (n,):
                raise ValueError("Filled face mask does not match measured mesh")
        else:
            if filled.dtype.kind not in "iu" or np.any(filled < 0) or np.any(filled >= n):
                raise ValueError("Invalid filled face indices")
            filled = filled.astype(int)
        values[filled] = 2
    return {
        "thresholds_version": THRESHOLDS_VERSION,
        "thresholds": {"observed_min_views": 3, "observed_min_near_normal_views": 2,
                       "near_normal_max_degrees": 60, "sample": "face_centroid",
                       "residual": "centroid_to_nearest_fused_point",
                       "spacing_rule": "median nearest distinct point distance; <=100000 deterministic queries against full cloud",
                       "median_dense_spacing_model_units": spacing, "residual_spacing_multiplier": 3,
                       "residual_max_model_units": limit, "visibility_tolerance_model_units": 1e-5 * extent,
                       "visibility": "first-hit face id and ray distance; front-facing; surface-valid pixel"},
        "counts": {name: int(np.count_nonzero(values == i)) for i, name in enumerate(LABEL_NAMES)},
        "areas": {name: float(mesh.area_faces[values == i].sum()) for i, name in enumerate(LABEL_NAMES)},
        "area_units": "model_units_squared", "labels": encode_labels(values),
        "support_views": support.tolist(), "near_normal_views": near.tolist(),
        "evaluated_view_ids": sorted(seen),
        "note": "Support is evidence, not a metrology claim. Centroid samples do not establish support across an entire triangle.",
    }


@tracked(inputs=["mesh.json", "mvs", "dense/fused.ply", "dense/images", "poses", "hh/labels", "hh/masks"],
         outputs=["evidence/evidence.json"], config={"thresholds_version": THRESHOLDS_VERSION})
def st_evidence(ctx):
    root = Path(ctx.job_dir)
    info = ctx.read_json("mesh.json")
    source = mesh_path(root, info)
    mesh = load_measured(source)
    selected = read_selected(root / "poses")
    poses = resolve_selected(root / "poses")
    frames = poses.component_frames(selected["component"])
    dense_images = root / "dense/images"
    if dense_images.is_dir():
        dense_ids = {parse_frame_name(p.name) for p in dense_images.iterdir() if p.is_file()}
        frames = [f for f in frames if f.id in dense_ids]
    mask_root = mask_directory(root)
    labels_dir = mask_root / "labels" if mask_root else root / "hh/labels"
    missing = []

    def views():
        for f in frames:
            path = labels_dir / f"f_{f.id:06d}.png"
            if not path.exists():
                missing.append(f.id)
                continue
            validity = label_maps.surface_validity(label_maps.load(path))
            if validity.shape != (poses.intrinsics["height"], poses.intrinsics["width"]):
                raise ValueError(f"Frame {f.id}: label resolution differs from pose intrinsics")
            yield {"id": f.id, "T_CO": f.T_CO, "K": poses.K, "validity": validity}

    cloud_path = root / "dense/fused.ply"
    points = trimesh.load(cloud_path, process=False).vertices if cloud_path.exists() else np.empty((0, 3))
    ctx.progress(.05, "Checking surface support")
    result = evaluate_faces(mesh, views(), points, filled_faces=info.get("filled_faces", ()), cancel=ctx.cancel,
                            progress=lambda i: ctx.progress(.05 + .9 * i / max(len(frames), 1), "Checking surface support"))
    result.update(mesh_sha256=sha256(source), mesh_file=source.relative_to(root.resolve()).as_posix(),
                  geometry_sha256=geometry_sha256(mesh), component=selected["component"],
                  pose_revision=poses.revision, missing_label_frames=missing)
    atomic_json(root / "evidence/evidence.json", result)
    ctx.update_job({"evidence": {k: result[k] for k in ("thresholds_version", "counts", "areas", "mesh_sha256")}})
    ctx.progress(1, "Surface evidence recorded")
