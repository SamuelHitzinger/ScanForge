"""Scene mode (docs/SCAN-MODES.md, milestone 7): everything static the phone walked past, from a room to a street.

No selection: the camera is posed from the static world (segment 0), and everything static is kept, objects on tables
included (the background-only route of scene.py, which leaves a hole where the tapped object stood, stays as it was).
People and the user's own body are OCCLUDER in the labels (static_world.py, scene_people.py); they and a margin round
them are left out of poses, depth, colour and free space. On top of scene.py's machinery:

1. **Transient pixels.** Something that moved and was not detected (a passer-by, a door) stands in front of the static
   surface in some views only. After a first fusion every view is compared with the surface fused from all of them;
   depth pixels nearer than it by more than ``transient_band`` (and the relative share) are dropped before the final
   fusion. A person who stood still the whole time is only caught by the detector.
2. **Qualified range.** Up to ``near_depth`` (1 m, scene.py's measured limit) depth is fused as before. Farther depth
   (to ``max_depth``) is fused only in distance bands whose held-out depth agrees with the first fusion to
   ``max_band_error`` of the distance (median). The report lists every band and whether it qualified.
3. **Spatial blocks.** A building or a street does not fit one dense volume at a centimetre: the scene's box is split
   into blocks of at most ``block_voxels``, each fused from the views that measured it, meshed, and cut half-open at
   its own faces, so neighbouring blocks meet without overlap.
4. **Drift.** The views of the first and second half of the walk are fused on their own; where the two surfaces
   overlap, their distance (``seam``) is what drift did to the loop: a wall seen twice from a drifted solve appears
   twice. It is measured and reported, not corrected here; the pose solve's global adjustment and loop detection
   (sequential matching for long walks) are what correct it.

Units are metres in the scene frame (the SfM gauge, scaled by the depth sensor).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from ...tools import Cancelled
from . import color as C, export as X, preview, scale as S, scene as SC, sfm as F, volume as V
from .dataset import Observations
from .errors import NotReconstructable
from .render import MeshRenderer

SEGMENT = 0


@dataclass(frozen=True)
class WorldConfig:
    min_baseline_ratio: float = 0.2
    near_depth: float = 1.0
    max_depth: float = 3.0
    bands: tuple = (1.0, 1.5, 2.0, 2.5, 3.0)       # upper edges of the distance bands beyond near_depth
    max_band_error: float = 0.03
    min_band_pixels: int = 200                     # triangulated points per band needed to judge it
    voxel: float = 0.01                            # Scene: about 1 cm detail (SCAN-MODES.md section 3)
    block_voxels: int = 24_000_000
    transient_band: float = 0.05
    transient_relative: float = 0.03
    seam_voxel: float = 0.03
    seam_reach: float = 0.15
    label_margin: float = 0.012
    check_every: int = 8
    max_check_error: float = 0.03
    max_offset_spread: float = 0.02                # p95 - p05 of the per-view depth offsets, share of the distance
    min_views: int = 3
    sequential_from: int = 120                     # views above which features are matched along the walk
    colour_views: int = 160

    def scene(self, *, max_depth: float | None = None, min_voxel: float | None = None) -> SC.SceneConfig:
        return SC.SceneConfig(depth_source="sensor", min_baseline_ratio=self.min_baseline_ratio,
                              max_depth=self.max_depth if max_depth is None else max_depth,
                              label_margin=self.label_margin, min_voxel=min_voxel or self.voxel,
                              truncation_voxels=4.0, min_truncation=0.02, min_views=self.min_views,
                              min_piece_area=0.0005, check_every=self.check_every,
                              max_check_error=self.max_check_error, colour_views=self.colour_views)


def view_points(view: V.DepthView) -> np.ndarray:
    return SC.back_project(view)


def transient_pixels(view: V.DepthView, renderer: MeshRenderer, config: WorldConfig) -> np.ndarray:
    """Trusted pixels of a view that lie in front of the fused static surface: something stood there in this view
    only. Pixels where the surface has no depth (nothing fused there) are never transient."""
    model = renderer.depth(view.K, view.T_CO, view.depth.shape[1::-1])
    ahead = model - view.depth
    band = np.maximum(config.transient_band, config.transient_relative * view.depth)
    return view.surface & (model > 0) & (ahead > band)


def with_surface(view: V.DepthView, surface: np.ndarray) -> V.DepthView:
    return V.DepthView(view.id, view.K, view.T_CO, view.depth, surface)


def band_errors(views: list[V.DepthView], vertices, faces, config: WorldConfig) -> list[dict]:
    """Held-out agreement of each distance band with the fused surface: median |sensor - model| / distance."""
    renderer = MeshRenderer(vertices, faces)
    edges = [0.0, config.near_depth] + [b for b in config.bands if b > config.near_depth]
    diffs = [[] for _ in edges[1:]]
    for view in views:
        model = renderer.depth(view.K, view.T_CO, view.depth.shape[1::-1])
        ok = view.surface & (model > 0)
        z = view.depth[ok].astype(float)
        rel = np.abs(z - model[ok]) / z
        for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            sel = (z > lo) & (z <= hi)
            diffs[k].append(rel[sel])
    rows = []
    for (lo, hi), parts in zip(zip(edges[:-1], edges[1:]), diffs):
        r = np.concatenate(parts) if parts else np.zeros(0)
        rows.append({"from_m": lo, "to_m": hi, "pixels": int(len(r)),
                     "relative_abs_median": float(np.median(r)) if len(r) else None,
                     "relative_abs_p90": float(np.percentile(r, 90)) if len(r) else None})
    return rows


def point_bands(obs, sfm_m, view_ids, config: WorldConfig, *, max_error_px: float = 2.0) -> list[dict]:
    """Sensor depth against the pose solve's own triangulated points, by the points' distance: median
    |sensor - point| / point depth per band. The points do not come from the sensor, so a depth error that grows with
    distance shows here even when every view repeats it (the fused surface would agree with itself)."""
    edges = [0.0, config.near_depth] + [b for b in config.bands if b > config.near_depth]
    parts = [[] for _ in edges[1:]]
    good = np.asarray(sfm_m.point_error_px) <= max_error_px
    K_rgb = np.asarray(sfm_m.K, float)
    for fid in view_ids:
        if fid not in sfm_m.observations or fid not in sfm_m.poses:
            continue
        sensor = obs.depth(fid)
        if sensor is None:
            continue
        uv, index = sfm_m.observations[fid]
        keep = good[index]
        uv, index = np.asarray(uv)[keep], np.asarray(index)[keep]
        if not len(index):
            continue
        T = np.asarray(sfm_m.poses[fid], float)
        z_point = (sfm_m.points[index] @ T[:3, :3].T + T[:3, 3])[:, 2]
        H = np.asarray(sensor["K"], float) @ np.linalg.inv(K_rgb)
        q = np.c_[uv, np.ones(len(uv))] @ H.T
        px = np.rint(q[:, :2] / q[:, 2:]).astype(int)
        depth = sensor["depth"]
        inside = (px[:, 0] >= 0) & (px[:, 0] < depth.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < depth.shape[0])
        z_sensor = np.zeros(len(px))
        z_sensor[inside] = depth[px[inside, 1], px[inside, 0]]
        ok = inside & (z_sensor > 0) & (z_point > 0)
        rel = (z_sensor[ok] - z_point[ok]) / z_point[ok]
        for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            sel = (z_point[ok] > lo) & (z_point[ok] <= hi)
            parts[k].append(rel[sel])
    rows = []
    for (lo, hi), chunk in zip(zip(edges[:-1], edges[1:]), parts):
        r = np.concatenate(chunk) if chunk else np.zeros(0)
        rows.append({"from_m": lo, "to_m": hi, "pixels": int(len(r)),
                     "relative_abs_median": float(np.median(np.abs(r))) if len(r) else None,
                     "relative_signed_median": float(np.median(r)) if len(r) else None,
                     "relative_abs_p90": float(np.percentile(np.abs(r), 90)) if len(r) else None})
    return rows


def qualified_depth(rows: list[dict], config: WorldConfig) -> tuple[float, str | None]:
    """(the farthest band edge up to which every measured band beyond near_depth agrees, why it stopped).

    A band with no held-out pixel at all measured nothing there and is passed over; a band with too few pixels to
    judge, or one that disagrees, stops the range (contiguous from near_depth)."""
    limit, why = config.near_depth, None
    for row in rows:
        if row["to_m"] <= config.near_depth:
            continue
        if row["pixels"] == 0:
            limit = row["to_m"]
            continue
        if row["pixels"] < config.min_band_pixels:
            why = f"too few held-out depth pixels between {row['from_m']:.1f} and {row['to_m']:.1f} m to check them"
            break
        if row["relative_abs_median"] > config.max_band_error:
            why = (f"depth between {row['from_m']:.1f} and {row['to_m']:.1f} m disagreed with the nearer surface by "
                   f"{row['relative_abs_median']:.1%} of the distance (median)")
            break
        limit = row["to_m"]
    return limit, why


def blocks(lo: np.ndarray, hi: np.ndarray, voxel: float, max_voxels: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split [lo, hi] into equal blocks of at most ``max_voxels`` voxels, halving the longest axis first."""
    counts = np.ones(3, int)
    size = (hi - lo) / voxel
    while np.prod(np.ceil(size / counts)) > max_voxels:
        counts[int(np.argmax(size / counts))] *= 2
    out = []
    for i in range(counts[0]):
        for j in range(counts[1]):
            for k in range(counts[2]):
                a = lo + (hi - lo) * np.array([i, j, k]) / counts
                b = lo + (hi - lo) * np.array([i + 1, j + 1, k + 1]) / counts
                out.append((a, b))
    return out


def fuse_blocks(views: list[V.DepthView], lo, hi, config: WorldConfig, *, tick=None):
    """(vertices, faces, record): the open surface of the views, block by block, each cut half-open at its faces."""
    voxel = config.voxel
    truncation = max(4 * voxel, 0.02)
    points = [view_points(v) for v in views]
    parts_v, parts_f, offset, record = [], [], 0, []
    pieces = blocks(lo, hi, voxel, config.block_voxels)
    for n, (a, b) in enumerate(pieces):
        if tick:
            tick(n / max(1, len(pieces)), f"Fusing block {n + 1} of {len(pieces)}")
        pad = 3 * voxel + truncation
        inside = [v for v, p in zip(views, points) if len(p) and np.any(np.all((p >= a - pad) & (p <= b + pad), axis=1))]
        if len(inside) < config.min_views:
            record.append({"block": n, "views": len(inside), "faces": 0})
            continue
        volume = V.integrate(inside, a - pad, b + pad, voxel=voxel, truncation=truncation,
                             near_band=max(1.5 * voxel, truncation / 2))
        try:
            vertices, faces = SC.open_surface(volume, min_views=config.min_views, min_piece_area=0.0)
        except NotReconstructable:
            record.append({"block": n, "views": len(inside), "faces": 0})
            continue
        centre = vertices[faces].mean(axis=1)
        last = [np.isclose(b[d], hi[d]) for d in range(3)]
        keep = np.all((centre >= a) & ((centre < b) | np.array(last)), axis=1)
        faces = faces[keep]
        used = np.unique(faces)
        remap = np.full(len(vertices), -1, np.int64)
        remap[used] = np.arange(len(used))
        parts_v.append(vertices[used])
        parts_f.append(remap[faces] + offset)
        offset += len(used)
        record.append({"block": n, "views": len(inside), "faces": int(len(faces))})
        del volume
    if not parts_f:
        raise NotReconstructable("No part of the scene was measured by enough views")
    return np.concatenate(parts_v), np.concatenate(parts_f), {"blocks": len(pieces), "per_block": record}


def seam(views: list[V.DepthView], config: WorldConfig, settings: SC.SceneConfig) -> dict:
    """Distance between the surfaces fused from the first and the second half of the walk, where they overlap."""
    from scipy.spatial import cKDTree

    ordered = sorted(views, key=lambda v: v.id)
    half = len(ordered) // 2
    if half < config.min_views:
        return {"measured": False, "reason": "too few views"}
    coarse = replace(settings, min_voxel=config.seam_voxel, max_voxels=8_000_000)
    surfaces = []
    for group in (ordered[:half], ordered[half:]):
        try:
            v, f = SC.open_surface(SC.fuse(group, coarse), min_views=2, min_piece_area=0.0)
        except NotReconstructable:
            return {"measured": False, "reason": "a half of the walk measured no surface"}
        surfaces.append((v, f))
    import trimesh

    mesh_a = trimesh.Trimesh(*surfaces[0], process=False)
    mesh_b = trimesh.Trimesh(*surfaces[1], process=False)
    a, fa = trimesh.sample.sample_surface(mesh_a, 30000, seed=1)
    b, fb = trimesh.sample.sample_surface(mesh_b, 60000, seed=2)
    na, nb = mesh_a.face_normals[fa], mesh_b.face_normals[fb]
    tree = cKDTree(b)
    d, j = tree.query(a)
    near = d <= config.seam_reach
    if near.sum() < 100:
        return {"measured": False, "reason": "the two halves of the walk do not overlap (no loop)"}
    # Doubled: the other half has a surface facing the same way, beside this point along its normal but farther than
    # two seam voxels, and none at this point. A partial overlap's edge is not doubled: nothing lies along its normal.
    on = d <= 2 * config.seam_voxel
    doubled = np.zeros(len(a), bool)
    for k in np.flatnonzero(near & ~on):
        candidates = tree.query_ball_point(a[k], config.seam_reach)
        offset = b[candidates] - a[k]
        along = offset @ na[k]
        across = np.linalg.norm(offset - along[:, None] * na[k], axis=1)
        parallel = (nb[candidates] @ na[k]) > 0.85
        doubled[k] = bool(np.any(parallel & (np.abs(along) > 2 * config.seam_voxel) & (across < config.seam_voxel)))
    return {"measured": True, "overlap_fraction": float(near.mean()),
            "distance_mm": {"median": float(np.median(d[near]) * 1000), "p90": float(np.percentile(d[near], 90) * 1000)},
            "doubled_fraction": float(doubled.sum() / near.sum()),
            "note": "first half of the walk against the second, fused alone at the seam voxel; the median includes the "
                    "voxel's own error (about half a voxel); doubled surfaces are drift"}


def reconstruct_world(obs: Observations, out: Path, config, *, progress=None, cancel=None, reuse_sfm: bool = True,
                      settings: WorldConfig | None = None, sfm=None) -> dict:
    from . import pipeline

    settings = settings or WorldConfig()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    timings, started = {}, time.monotonic()

    def tick(fraction, text):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if progress:
            progress(fraction, text)

    def timed(name):
        timings[name] = round(time.monotonic() - started - sum(timings.values()), 2)

    # 1. poses ------------------------------------------------------------------------------
    still = "A scene is placed from the phone's own movement through it: walk through or round it."
    if sfm is None:
        sfm_config = config.sfm
        frames = F.select_frames(obs, SEGMENT, sfm_config)
        if len(frames) > settings.sequential_from and sfm_config.pairs == "exhaustive":
            sfm_config = replace(sfm_config, pairs="sequential")
        try:
            sfm = F.run_sfm(obs, SEGMENT, out / "sfm", config=sfm_config, cancel=cancel, reuse=reuse_sfm,
                            progress=lambda f, t: tick(0.45 * f, t))
        except NotReconstructable as exc:
            raise NotReconstructable(f"{exc}. {still}") from exc
    motion = SC.camera_motion(sfm)
    if motion["baseline_ratio"] < settings.min_baseline_ratio:
        raise NotReconstructable(f"The camera hardly moved ({motion['baseline_ratio']:.0%} of its distance to the "
                                 f"scene). {still}")
    timed("sfm")
    tick(0.47, "Measuring the scale")
    metric = S.metric_scale(obs, sfm)
    sfm_m = S.apply_scale(sfm, metric["metres_per_unit"])
    poses = dict(sfm_m.poses)
    timed("scale")

    # 2. first fusion (to the candidate range), held-out bands ------------------------------
    wide = settings.scene()
    ids = sorted(poses)
    held = set(ids[settings.check_every // 2::settings.check_every]) if settings.check_every > 1 else set()
    tick(0.5, "Reading the depth images")
    views = SC.sensor_views(obs, {i: poses[i] for i in ids if i not in held}, wide)
    held_views = SC.sensor_views(obs, {i: poses[i] for i in sorted(held)}, wide)
    if len(views) < max(3, settings.min_views):
        raise NotReconstructable("Too few views show the scene with depth.")
    coarse = replace(wide, min_voxel=max(settings.voxel, 0.02), max_voxels=30_000_000)
    volume, views, held_views, correction = SC.correct_and_fuse(views, held_views, coarse,
                                                                tick=lambda n, t: tick(0.52 + 0.02 * n, t))
    first_v, first_f = SC.open_surface(volume, min_views=settings.min_views, min_piece_area=0.0)
    del volume
    timed("first_fusion")

    # 3. transient pixels and the qualified range -------------------------------------------
    tick(0.6, "Finding what moved")
    renderer = MeshRenderer(first_v, first_f)
    transient_total, trusted_total = 0, 0
    cleaned = []
    for view in views:
        moving = transient_pixels(view, renderer, settings)
        transient_total += int(moving.sum())
        trusted_total += int(view.surface.sum())
        cleaned.append(with_surface(view, view.surface & ~moving))
    rows = point_bands(obs, sfm_m, sorted(poses), settings)
    consistency_bands = band_errors(held_views, first_v, first_f, settings)
    reach, stopped = qualified_depth(rows, settings)
    cleaned = [with_surface(v, v.surface & (v.depth <= reach)) for v in cleaned]
    held_views = [with_surface(v, v.surface & (v.depth <= reach)) for v in held_views]
    timed("transient_range")

    # 4. final fusion in blocks -------------------------------------------------------------
    lo, hi, _ = SC.scene_box(cleaned, replace(wide, min_voxel=settings.voxel, max_voxels=10 ** 12))
    vertices, faces, block_record = fuse_blocks(cleaned, lo, hi, settings,
                                                tick=lambda f, t: tick(0.65 + 0.2 * f, t))
    vertices, faces = SC.drop_small_pieces(vertices, faces, 0.0005)
    import trimesh

    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.export(out / "surface_object.ply")
    check = SC.held_out_check(held_views, vertices, faces)
    if check["views"] and check["relative_abs_median"] > settings.max_check_error:
        raise NotReconstructable("The views do not agree on one static scene: depth images that were held back differ "
                                 f"from the model by {check['relative_abs_median']:.1%} of the distance (median).")
    timed("fusion")

    # 5. drift -----------------------------------------------------------------------------
    tick(0.87, "Measuring drift")
    drift = seam(cleaned, settings, wide)
    # The per-view depth offsets (scene.correct_and_fuse) also absorb pose drift along each view's axis: a walk whose
    # poses drift needs ever larger offsets to put its later views on the earlier surface. Their spread is reported.
    offsets = np.array([correction["per_view"][v.id] for v in cleaned if v.id in correction["per_view"]])
    distance = float(np.median(np.concatenate([v.depth[v.surface] for v in cleaned])))
    spread = float(np.percentile(offsets, 95) - np.percentile(offsets, 5)) if len(offsets) else 0.0
    drift["depth_offset_spread_mm"] = spread * 1000
    drift["depth_offset_spread_relative"] = spread / distance if distance > 0 else None
    timed("drift")

    # 6. colour and export -----------------------------------------------------------------
    tick(0.9, "Colouring the model")
    fused_ids = [v.id for v in cleaned]
    pick = np.unique(np.linspace(0, len(fused_ids) - 1, min(len(fused_ids), settings.colour_views)).round().astype(int))
    colour = C.vertex_colors(obs, vertices, faces, {fused_ids[i]: poses[fused_ids[i]] for i in pick}, segment=SEGMENT)
    timed("colour")
    tick(0.96, "Writing the model")
    n_up, d_up, on_plane = SC.main_plane(vertices, tolerance=max(2 * settings.voxel, 0.02))
    centres = SC.camera_centres({v.id: v.T_CO for v in cleaned})
    if (centres @ n_up - d_up).mean() < 0:
        n_up = -n_up
    vertex_class = np.full(len(vertices), SC.SUPPORT_CLASSES["depth"], np.uint8)
    T_display = X.display_transform(vertices, up=n_up)
    exported = X.write_model(out, vertices, faces, colors=colour["rgb"], color_valid=colour["valid"],
                             support=vertex_class, T_display=T_display)
    shown = vertices @ T_display[:3, :3].T + T_display[:3, 3]
    cv2.imwrite(str(out / "preview.jpg"), preview.contact_sheet(shown, faces, size=320))
    fused = set(fused_ids)
    np.savez_compressed(out / "registration.npz", frame_ids=np.array(ids), T_CO=np.stack([poses[i] for i in ids]),
                        trusted=np.array([i in fused for i in ids]), K=sfm_m.K, size=np.array(sfm_m.size),
                        T_display=T_display)
    np.savez_compressed(out / "support.npz", vertex_class=vertex_class, colour_valid=colour["valid"],
                        colour_views=colour["views"])
    files = dict(exported["files"])
    for name in ("preview.jpg", "surface_object.ply", "registration.npz", "support.npz"):
        data = (out / name).read_bytes()
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    timed("export")

    used_depth = np.concatenate([v.depth[v.surface] for v in cleaned]) if cleaned else np.zeros(1)
    notes = []
    if stopped:
        notes.append(f"Depth beyond {reach:.1f} m was not used: {stopped} (report range.bands).")
    if drift.get("depth_offset_spread_relative") and drift["depth_offset_spread_relative"] > settings.max_offset_spread:
        notes.append(f"The depth images needed offsets spread over {drift['depth_offset_spread_mm']:.0f} mm to agree "
                     "(report drift): the poses drifted along the walk, or the depth did. Dimensions across the scene "
                     "may be off by that much.")
    if drift.get("measured") and drift["doubled_fraction"] > 0.05:
        notes.append(f"{drift['doubled_fraction']:.0%} of the surface seen in both halves of the walk lies twice: the "
                     "poses drifted. Walk the loop again more slowly, or close it where you started.")
    report = {
        "schema": pipeline.SCHEMA, "dataset_revision": obs.revision, "segment": config.segment, "mode": "scene",
        "config": {**asdict(config), "world": asdict(settings)}, "units": "m",
        "frames": {"object": "the scene's own frame (SfM gauge of the static world, metres)",
                   "display": "scene frame moved by registration.npz T_display; up is the largest plane's normal on "
                              "the cameras' side (usually the floor), not gravity"},
        "registration": {k: v for k, v in getattr(sfm, "stats", {}).items() if k != "config"},
        "scale": {k: v for k, v in metric.items() if k != "per_frame"},
        "consensus": {"trusted": len(fused), "registered": len(ids), "held_out": len(held),
                      "method": "held-out depth agreement; see consistency"},
        "motion": {"travel_m": motion["travel"] * metric["metres_per_unit"],
                   "scene_distance_m": motion["scene_distance"] * metric["metres_per_unit"],
                   "baseline_ratio": motion["baseline_ratio"]},
        "range": {"near_m": settings.near_depth, "candidate_m": settings.max_depth, "qualified_m": reach,
                  "stopped": stopped,
                  "bands": rows, "method": "sensor depth at the pose solve's triangulated points (independent of the "
                                            "sensor); scale fitted on all of them",
                  "held_out_bands": consistency_bands, "used_depth_m": {"median": float(np.median(used_depth)),
                                                  "p95": float(np.percentile(used_depth, 95)),
                                                  "max": float(used_depth.max())}},
        "transient": {"pixels_dropped": transient_total, "share_of_trusted": transient_total / max(1, trusted_total),
                      "band_m": settings.transient_band, "relative": settings.transient_relative},
        "drift": drift,
        "blocks": block_record,
        "depth_correction": {k: v for k, v in correction.items() if k != "per_view"},
        "consistency": check,
        "surface": {"voxel_m": settings.voxel, "vertices": int(len(vertices)), "faces": int(len(faces)),
                    "extent_mm": (np.ptp(shown, axis=0) * 1000).round(1).tolist(), "area_m2": float(mesh.area),
                    "open": True, "watertight": False, "volume_cm3": None, "unobserved_area_fraction": 0.0,
                    "unobserved_removed": True,
                    "support_vertex_fraction": {name: float((vertex_class == value).mean())
                                                for name, value in SC.SUPPORT_CLASSES.items()}},
        "colour": {k: v for k, v in colour["stats"].items() if k != "per_frame"},
        "files": files,
        "export_checks": exported["checks"],
        "warnings": notes,
        "limits": [
            "Scale and all dimensions inherit the phone depth sensor's absolute calibration; no reference length was "
            "measured.",
            "Drift is measured (report drift), not corrected beyond the pose solve's own adjustment.",
            "People are removed where the detector found them; a person who stood still and was missed stays in.",
            "The surface is open: only what enough views measured is there.",
        ],
        "timings_s": timings,
    }
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    tick(1.0, "Model ready")
    return report
