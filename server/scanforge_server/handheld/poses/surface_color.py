"""Colour measured surfaces from visible RGB observations, without changing geometry.

Unlike filling black atlas texels, this distinguishes actual black paint from missing
observations. A camera must see the mesh surface, label it OBJECT, and agree in depth.
Hands, missing depth and uncertain pixels supply no colour. Existing colour is kept
where no camera qualifies; a report records that unsupported fraction explicitly.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import time

import cv2
import numpy as np


DEFAULTS = {
    "max_views": 0, "blend_views": 3, "boundary_px": 2,  # zero means every supplied view
    "depth_tolerance_mm": 6.0, "visibility_tolerance_mm": 1.0,
    "min_cosine": .15, "threads": 4,
}


def _params(params):
    p = {**DEFAULTS, **(params or {})}
    if set(p) != set(DEFAULTS):
        raise ValueError("Unknown surface colour parameter")
    if not isinstance(p["max_views"], int) or isinstance(p["max_views"], bool) or p["max_views"] < 0:
        raise ValueError("max_views must be a nonnegative integer (zero means all)")
    for k in ("blend_views", "threads"):
        if not isinstance(p[k], int) or isinstance(p[k], bool) or p[k] <= 0:
            raise ValueError(f"{k} must be a positive integer")
    for k in ("boundary_px", "depth_tolerance_mm", "visibility_tolerance_mm"):
        if not np.isfinite(p[k]) or p[k] < 0:
            raise ValueError(f"{k} must be finite and nonnegative")
    if not np.isfinite(p["min_cosine"]) or not 0 <= p["min_cosine"] < 1:
        raise ValueError("min_cosine must be in [0, 1)")
    return p


def colour_surface(mesh, sequence: Path, poses: dict, K, params=None, *, rgb_directory=None, rgb_intrinsics=None):
    """Return a vertex-coloured mesh copy and observation report; input stays unchanged.

    ``poses`` maps frame IDs to object-to-camera matrices in the mesh's metre gauge.
    Callers control the reconstruction split by supplying ONLY permitted view IDs.
    No pose fitting, smoothing, topology changes, or colour extrapolation is done.
    """
    import open3d as o3d
    import trimesh

    started = time.perf_counter()
    p = _params(params)
    sequence = Path(sequence)
    K = np.asarray(K, float).reshape(3, 3)
    if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("Invalid camera intrinsics")
    vertices = np.asarray(mesh.vertices, float)
    if len(vertices) == 0 or len(mesh.faces) == 0 or not np.isfinite(vertices).all():
        raise ValueError("Colour projection needs a finite, nonempty triangle mesh")
    ids = sorted(poses)
    if p["max_views"] and len(ids) > p["max_views"]:
        ids = [ids[i] for i in np.linspace(0, len(ids) - 1, p["max_views"]).astype(int)]
    n, slots = len(vertices), p["blend_views"]
    scores = np.zeros((n, slots), np.float32)
    colours = np.zeros((n, slots, 3), np.float32)
    counts = np.zeros(n, np.uint32)
    normals = np.asarray(mesh.vertex_normals)
    scene = o3d.t.geometry.RaycastingScene(nthreads=p["threads"])
    scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    rows = []
    rgb_hashes = {}
    if (rgb_directory is None) != (rgb_intrinsics is None):
        raise ValueError("High-resolution RGB requires both its directory and intrinsics")
    for fid in ids:
        T = np.asarray(poses[fid], float).reshape(4, 4)
        if (not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]) or
                not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-4) or
                not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-4)):
            raise ValueError(f"Frame {fid} has no rigid finite pose")
        name = f"f_{int(fid):06d}.png"
        rgb = cv2.imread(str(sequence / "rgb" / name), cv2.IMREAD_COLOR)
        planes = [cv2.imread(str(sequence / folder / name), cv2.IMREAD_UNCHANGED)
                  for folder in ("depth", "masks", "occluders", "unavailable")]
        if rgb is None or any(x is None for x in planes):
            raise ValueError(f"Frame {fid} lacks RGB/depth/labels for colour projection")
        depth, obj, occ, unavailable = [x if x.ndim == 2 else x[..., 0] for x in planes]
        if any(x.shape != rgb.shape[:2] for x in (depth, obj, occ, unavailable)):
            raise ValueError(f"Frame {fid} RGB/depth/label dimensions disagree")
        valid = (obj > 0) & (occ == 0) & (unavailable == 0) & (depth > 0)
        # Erode valid colour evidence, not a mask made by looking at RGB values.
        distance = cv2.distanceTransform(np.pad(valid.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        valid &= distance > p["boundary_px"]
        camera = -T[:3, :3].T @ T[:3, 3]
        ray = vertices - camera
        ranges = np.linalg.norm(ray, axis=1)
        cosine = np.sum(normals * -ray, axis=1) / np.maximum(ranges, 1e-12)
        xyz = vertices @ T[:3, :3].T + T[:3, 3]
        z = xyz[:, 2]
        uv = xyz @ K.T
        uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-12)
        h, w = valid.shape
        take = np.flatnonzero((z > 0) & (cosine >= p["min_cosine"]) &
                              (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) &
                              (uv[:, 1] >= 0) & (uv[:, 1] < h - 1))
        if not len(take):
            rows.append({"id": int(fid), "vertices": 0})
            continue
        # Require all four bilinear source pixels to be legitimate evidence.
        u, v = np.floor(uv[take]).astype(int).T
        ok = valid[v, u] & valid[v, u + 1] & valid[v + 1, u] & valid[v + 1, u + 1]
        for dv, du in ((0, 0), (0, 1), (1, 0), (1, 1)):
            ok &= np.abs(depth[v + dv, u + du] / 1000. - z[take]) <= p["depth_tolerance_mm"] / 1000
        take, u, v = take[ok], u[ok], v[ok]
        if len(take):
            rays = np.c_[np.broadcast_to(camera, (len(take), 3)), ray[take]].astype(np.float32)
            hit = scene.cast_rays(o3d.core.Tensor(rays), nthreads=p["threads"])["t_hit"].numpy()
            visible = np.isfinite(hit) & (np.abs(hit - 1) * ranges[take] <= p["visibility_tolerance_mm"] / 1000)
            take, u, v = take[visible], u[visible], v[visible]
        rows.append({"id": int(fid), "vertices": len(take)})
        if not len(take):
            continue
        fx, fy = (uv[take] - np.c_[u, v]).T
        if rgb_directory is not None:
            path = Path(rgb_directory) / f"f_{int(fid):06d}.jpg"
            data = path.read_bytes()
            rgb_hashes[path.name] = hashlib.sha256(data).hexdigest()
            source_rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if source_rgb is None:
                raise ValueError(f"Invalid high-resolution RGB: {path}")
            reduced = cv2.resize(source_rgb, (w, h), interpolation=cv2.INTER_AREA)
            error = np.abs(reduced.astype(np.int16) - rgb.astype(np.int16))
            if error.max() > 2 or error.mean() > .2:
                raise ValueError(f"High-resolution RGB content does not match saved route input: {path}")
            rows[-1]["rgb_reference_max_error"] = int(error.max())
            ih, iw = source_rgb.shape[:2]
            sx, sy = iw / w, ih / h
            S = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
            if not np.allclose(np.asarray(rgb_intrinsics).reshape(3, 3), S @ K, atol=1e-4, rtol=1e-6):
                raise ValueError("High-resolution RGB does not share the saved rectified camera")
            source_uv = (uv[take] + .5) * [sx, sy] - .5
            source_uv = np.clip(source_uv, [0, 0], [iw - 1.00001, ih - 1.00001])
            u, v = np.floor(source_uv).astype(int).T
            fx, fy = (source_uv - np.c_[u, v]).T
            rgb = source_rgb
        rgb = rgb[..., ::-1].astype(np.float32)
        colour = ((1 - fx)[:, None] * (1 - fy)[:, None] * rgb[v, u] +
                  fx[:, None] * (1 - fy)[:, None] * rgb[v, u + 1] +
                  (1 - fx)[:, None] * fy[:, None] * rgb[v + 1, u] +
                  fx[:, None] * fy[:, None] * rgb[v + 1, u + 1])
        # Prefer front-facing, larger source footprints; blend just the best few
        # rather than averaging away details across the whole capture.
        score = cosine[take] ** 2 / np.maximum(z[take] ** 2, 1e-12)
        counts[take] += 1
        worst = scores[take].argmin(axis=1)
        improve = score > scores[take, worst]
        idx, slot = take[improve], worst[improve]
        scores[idx, slot] = score[improve]
        colours[idx, slot] = colour[improve]
    out = mesh.copy()
    if mesh.visual.defined:
        visual = mesh.visual.to_color() if mesh.visual.kind == "texture" else mesh.visual
        fallback = np.asarray(visual.vertex_colors).copy()
    else:
        fallback = np.tile([150, 150, 150, 255], (n, 1)).astype(np.uint8)
    observed = scores.sum(axis=1) > 0
    blended = (colours * scores[..., None]).sum(axis=1) / np.maximum(scores.sum(axis=1)[:, None], 1e-12)
    fallback[observed, :3] = np.rint(np.clip(blended[observed], 0, 255)).astype(np.uint8)
    out.visual = trimesh.visual.ColorVisuals(mesh=out, vertex_colors=fallback)
    report = {"method": "visible_rgb_vertex_blend", "parameters": p, "frame_ids": ids,
              "vertices": n, "observed_vertices": int(observed.sum()),
              "unobserved_fraction": float((~observed).mean()),
              "median_observations": float(np.median(counts[observed])) if observed.any() else 0.,
              "per_frame": rows, "seconds": round(time.perf_counter() - started, 3),
              "rgb_source": str(Path(rgb_directory).resolve()) if rgb_directory else str(sequence / "rgb"),
              "high_resolution_rgb_sha256": rgb_hashes,
              "rgb_reference_check": "INTER_AREA reduction must match immutable route PNG (max 2, mean 0.2 channel levels)",
              "note": "Unobserved vertices keep prior colour; black is valid colour, never a missing-value marker."}
    return out, report
