"""Per-vertex colour of a reconstructed segment from its registered RGB views.

Geometry and poses are fixed here; this step only looks. A view lends a vertex its colour
when the vertex is the first surface along the camera ray, the pixel carries the segment's
label a little away from the label boundary (labels and mesh are both slightly wrong at the
silhouette), and the surface faces the camera. Hands, background, uncertain and unavailable
pixels therefore never colour the object.

Samples are combined robustly because a shiny object shows a highlight that moves with the
camera, and a few registered views are always slightly off: per vertex the brightest and
darkest samples are dropped (by count, so one heavily weighted view cannot keep its
highlight), and the rest are averaged with weights favouring frontal, close and sharp views.
Whether a vertex was observed is returned separately from its colour, so black paint stays
black and valid instead of being mistaken for a hole.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import open3d as o3d

from .dataset import segment_value


@dataclass(frozen=True)
class ColorConfig:
    margin_px: float = 2.0              # distance from the label boundary at 1920 px width; scales with the image
    min_cosine: float = 0.2             # surface normal vs direction to the camera
    visibility_tolerance: float = 0.001  # metres a vertex may lie behind the first surface on its ray
    trim: float = 0.25                  # share of samples dropped at each end of the brightness order
    sharpness_width: int = 960          # sharpness is compared at one width so image sizes do not matter
    neutral: tuple = (128, 128, 128)    # colour of unobserved vertices (they are also flagged invalid)


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals (faces wound counter-clockwise seen from outside)."""
    tri = vertices[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    out = np.stack([np.bincount(faces.ravel(), np.repeat(n[:, c], 3), len(vertices)) for c in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)


def sharpness(image: np.ndarray, inside: np.ndarray, width: int) -> float:
    """Variance of the Laplacian inside the segment, at a fixed image width (nan without pixels)."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if grey.shape[1] != width:
        size = (width, max(1, int(round(width * grey.shape[0] / grey.shape[1]))))
        grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
        inside = cv2.resize(inside.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    inside = cv2.erode(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # not the silhouette edge
    if not inside.any():
        return float("nan")
    return float(cv2.Laplacian(grey, cv2.CV_32F)[inside].var())


def _bilinear(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    u0 = np.clip(np.floor(u).astype(np.int64), 0, w - 2)
    v0 = np.clip(np.floor(v).astype(np.int64), 0, h - 2)
    a, b = (u - u0)[:, None], (v - v0)[:, None]
    img = image.astype(np.float32)
    return ((1 - a) * (1 - b) * img[v0, u0] + a * (1 - b) * img[v0, u0 + 1]
            + (1 - a) * b * img[v0 + 1, u0] + a * b * img[v0 + 1, u0 + 1])


def balance_views(vid, frame, colour, ratios, n_vert):
    """Estimate residual exposure from shared midtones, never from whole-frame brightness.

    ISO signals that gain changed but isn't a linear correction for processed RGB.
    Keep the anchor colour when too few vertices repeat or ratios are inconsistent.
    """
    if len(ratios) == 0 or np.ptp(ratios) < 0.04:
        return colour
    light = colour.astype(np.float32).mean(axis=1)
    mid = (light > 25) & (colour.max(axis=1) < 240)
    counts = np.bincount(vid[mid], minlength=n_vert)
    reference = np.bincount(vid[mid], light[mid], n_vert) / np.maximum(1, counts)
    eligible = np.flatnonzero(mid & (counts[vid] >= 3))
    ordered = eligible[np.argsort(frame[eligible])]
    starts = np.searchsorted(frame[ordered], np.arange(len(ratios)+1))
    gains = np.ones(len(ratios), np.float32)
    estimated = np.zeros(len(ratios), bool)
    for k in range(len(ratios)):
        subset = ordered[starts[k]:starts[k+1]]
        if len(subset) < 64:
            continue
        values = np.log(reference[vid[subset]] / light[subset])
        centre = np.median(values)
        if np.median(np.abs(values-centre)) < 0.13:
            gains[k] = np.clip(np.exp(centre), 0.8, 1.25)
            estimated[k] = True
    anchors = estimated & (abs(ratios-1) < 0.04)
    if np.any(anchors):
        gains[estimated] = np.clip(gains[estimated] / np.median(gains[anchors]), 0.8, 1.25)
    return np.rint(colour * gains[frame, None]).clip(0, 255).astype(np.uint8)


def reject_glare(vid, colour, weight, n_vert):
    """Attenuate isolated highlights. Keep a genuinely white surface white."""
    light = colour.astype(np.float32).mean(axis=1)
    counts = np.bincount(vid, minlength=n_vert)
    start = np.cumsum(counts) - counts
    # Caller supplies samples sorted by vertex then summed RGB.
    baseline = light[(start + (counts - 1)//2)[vid]]
    glare = (counts[vid] >= 2) & (light > baseline + 45) & (light > 190)
    clipped = (colour.min(axis=1) >= 248) & (baseline < 225)
    return weight * np.where(glare | clipped, 0.04, 1.0).astype(np.float32)


def vertex_colors(obs, vertices, faces, poses: dict, *, segment=1, frame_ids=None,
                  config: ColorConfig | None = None) -> dict:
    """Colour every vertex from the views in ``poses`` ({frame id: 4x4 T_CO, metres}).

    ``obs`` needs ``image(frame_id) -> (BGR, K)`` and ``labels(frame_id, size)``. Returns
    ``rgb`` uint8 [V, 3] (RGB order), ``valid`` bool [V], ``views`` int [V] (views that
    contributed) and ``stats``.
    """
    config = config or ColorConfig()
    started = time.perf_counter()
    segment = segment_value(segment)
    V = np.asarray(vertices, np.float64)
    F = np.asarray(faces, np.int64)
    normals = vertex_normals(V, F)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))

    ids = sorted(poses) if frame_ids is None else [i for i in frame_ids if i in poses]
    parts, sharp, per_view = [], np.full(len(ids), np.nan), []
    for k, fid in enumerate(ids):
        T = np.asarray(poses[fid], float).reshape(4, 4)
        image, K = obs.image(fid)
        h, w = image.shape[:2]
        inside = obs.labels(fid, (w, h)) == segment
        sharp[k] = sharpness(image, inside, config.sharpness_width)
        # Distance to the nearest non-segment pixel; the image border counts as a boundary.
        # At least 1.5 px so all four bilinear source pixels carry the label.
        dist = cv2.distanceTransform(np.pad(inside.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        margin = max(config.margin_px * w / 1920.0, 1.5)

        R, t = T[:3, :3], T[:3, 3]
        X = V @ R.T + t
        centre = -R.T @ t
        to_cam = centre - V
        rng = np.linalg.norm(to_cam, axis=1)
        cosine = np.einsum("ij,ij->i", normals, to_cam) / np.maximum(rng, 1e-12)
        take = np.flatnonzero((X[:, 2] > 1e-6) & (cosine > config.min_cosine))
        uvw = X[take] @ np.asarray(K, float).T
        u, v = uvw[:, 0] / uvw[:, 2], uvw[:, 1] / uvw[:, 2]
        ok = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
        take, u, v = take[ok], u[ok], v[ok]
        ok = dist[np.rint(v).astype(np.int64), np.rint(u).astype(np.int64)] > margin
        take, u, v = take[ok], u[ok], v[ok]
        if len(take):
            # First surface along the ray: a hit clearly before the vertex means it is hidden.
            # No hit at all happens only for rays through an edge exactly; nothing is in front.
            rays = np.concatenate([np.broadcast_to(centre, (len(take), 3)), V[take] - centre], 1)
            hit = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
            ok = ~np.isfinite(hit) | ((1.0 - hit) * rng[take] <= config.visibility_tolerance)
            take, u, v = take[ok], u[ok], v[ok]
        per_view.append(len(take))
        if not len(take):
            continue
        bgr = _bilinear(image, u, v)
        parts.append((take.astype(np.int32), np.full(len(take), k, np.int32),
                      np.rint(bgr[:, ::-1]).clip(0, 255).astype(np.uint8),
                      (cosine[take] / rng[take] ** 2).astype(np.float32)))

    n_vert = len(V)
    rgb = np.tile(np.asarray(config.neutral, np.uint8), (n_vert, 1))
    views = np.zeros(n_vert, np.int64)
    if parts:
        vid, frame, colour, weight = (np.concatenate(p) for p in zip(*parts))
        raw = {r["id"]: r.get("capture_metadata") or {} for r in getattr(obs, "manifest", {}).get("frames", [])}
        ratios = [raw.get(fid, {}).get("exposure_relative_to_lock", raw.get(fid, {}).get("iso_relative_to_lock")) for fid in ids]
        ratios = np.array([v if type(v) in (int, float) and 0.25 <= v <= 4 else 1.0 for v in ratios])
        colour = balance_views(vid, frame, colour, ratios, n_vert)
        used = np.array(per_view) > 0
        reference = np.nanmedian(sharp[used]) if np.isfinite(sharp[used]).any() else np.nan
        relative = np.clip(sharp / reference, 0.1, 1.0) if np.isfinite(reference) and reference > 0 \
            else np.ones(len(ids))
        weight = weight * np.nan_to_num(relative, nan=1.0)[frame]
        # Rank the samples of each vertex by brightness and drop k at each end.
        order = np.argsort(vid.astype(np.int64) * 1024 + colour.sum(1, dtype=np.int64), kind="stable")
        vid, colour, weight = vid[order], colour[order], weight[order]
        if config.trim > 0:
            weight = reject_glare(vid, colour, weight, n_vert)
        views = np.bincount(vid, minlength=n_vert)
        start = np.cumsum(views) - views
        n = views[vid]
        rank = np.arange(len(vid)) - start[vid]
        cut = np.minimum(np.floor(config.trim * n + 0.5).astype(np.int64), (n - 1) // 2)
        keep = (rank >= cut) & (rank < n - cut)
        wsum = np.bincount(vid[keep], weight[keep], n_vert)
        mean = np.stack([np.bincount(vid[keep], weight[keep] * colour[keep, c], n_vert) for c in range(3)], 1)
        seen = wsum > 0
        rgb[seen] = np.rint(mean[seen] / wsum[seen, None]).clip(0, 255).astype(np.uint8)
    else:
        relative = np.ones(len(ids))
    valid = views > 0
    rgb[~valid] = config.neutral
    observed = views[valid]
    stats = {
        "frames": len(ids),
        "frames_contributing": int(sum(c > 0 for c in per_view)),
        "samples": int(views.sum()),
        "vertices": n_vert,
        "unobserved_fraction": float(1 - valid.mean()) if n_vert else 0.0,
        "views_median": float(np.median(observed)) if len(observed) else 0.0,
        "views_p10": float(np.percentile(observed, 10)) if len(observed) else 0.0,
        "per_frame": {int(f): {"vertices": int(c), "sharpness": None if not np.isfinite(s) else round(float(s), 2),
                               "sharpness_weight": round(float(np.nan_to_num(r, nan=1.0)), 3)}
                      for f, c, s, r in zip(ids, per_view, sharp, relative)},
        "config": asdict(config),
        "seconds": round(time.perf_counter() - started, 2),
    }
    return {"rgb": rgb, "valid": valid, "views": views, "stats": stats}
