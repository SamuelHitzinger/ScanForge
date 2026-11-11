"""The static scene (segment "background"): an open, metric surface of what the phone walked past.

A room is not an object with an outline, so nothing here uses silhouettes or a visual hull.
The frame of the reconstruction is the scene itself: camera poses come from structure from
motion on the background pixels, which only has a solution when the phone moves (a
stationary object on a table with the phone walking round it). An in-hand recording, where
the phone is nearly still, is refused: the baseline between its views is too small to place
the scene, whatever a solver returns.

Unlike on a small close object, the depth sensor is the shape source here by default. A
table top is large against its millimetre errors, it measures untextured surfaces (cloth,
walls) that stereo cannot, and its pixels carry no label problem once a margin around every
other label is left out. The posed depth images are fused into a truncated signed-distance
volume and the surface is extracted only where enough views measured it: the result is an
open sheet with holes where nothing was seen (under the object, behind things), never
closed over. Stereo depth of the RGB views can be fused instead (``depth_source="stereo"``);
docs/RECONSTRUCTION.md has the comparison.

What the sensor gets wrong, measured on a real table-top recording, shapes the rest. At
13-60 cm each depth image is off as a whole by several millimetres (up to 2 cm), so one
depth offset per view is estimated against the common surface, coarse to fine
(``align.py``); the poses stay as the photos gave them. Views that still do not lie on the
common surface stop contributing. Beyond about a metre sensor depth and triangulated
points disagreed by 7 % and more there, so farther measurements are not fused. One
registered view in ``check_every`` is kept out of the fusion and used afterwards to check
it: corrected the same way, its depth must agree with the model built from the others.

All coordinates are metres in the scene frame (the SfM gauge, scaled by the depth sensor).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from ...tools import Cancelled
from . import align as A, color as C, export as X, mvs as M, preview, scale as S, sfm as F, volume as V
from .dataset import Observations
from .errors import NotReconstructable
from .render import MeshRenderer

SEGMENT = 0
SUPPORT_CLASSES = {"unobserved": 0, "silhouette": 1, "stereo": 2, "depth": 3}   # values as in export.py


@dataclass(frozen=True)
class SceneConfig:
    depth_source: str = "sensor"        # "sensor" (phone depth) or "stereo" (PatchMatch on the RGB views)
    min_baseline_ratio: float = 0.2     # camera travel / scene distance below which the poses are not trusted
    max_depth: float = 1.0              # metres; measurements farther away are not fused (see above)
    label_margin: float = 0.012         # share of the image width kept clear around every other label
    max_relative_step: float = 0.03     # depth step to a neighbour, relative to depth, that marks an edge
    min_pixel_fraction: float = 0.05    # a view needs this share of its depth pixels trusted to be used
    min_voxel: float = 0.004
    max_voxels: int = 40_000_000        # memory bound of the dense volume; the voxel grows to respect it
    truncation_voxels: float = 4.0
    min_truncation: float = 0.015       # metres; several times the depth error at the far end of the range
    correct_depth: bool = True          # estimate one depth offset per sensor image against the common surface
    max_view_error: float = 0.03        # a view farther than this (median, relative to distance) from the surface is dropped
    min_views: int = 3                  # views that must have measured a surface before it is meshed
    min_piece_area: float = 0.002       # connected pieces below this share of the total area are dropped
    check_every: int = 8                # every n-th registered view is held out of the fusion and checked
    max_check_error: float = 0.03       # median |sensor - model| / distance in held-out views above which to refuse
    colour_views: int = 120             # views used for colour (evenly spread; more only costs time)


def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1), encoding="utf-8")


def camera_centres(poses: dict) -> np.ndarray:
    return np.array([-(T[:3, :3].T @ T[:3, 3]) for _, T in sorted(poses.items())])


def camera_motion(sfm: F.SfmResult, *, max_error_px: float = 2.0) -> dict:
    """How far the camera travelled against how far away the scene is. Both are lengths of the
    same solution, so their ratio needs no unit and can be judged before the scale is known.

    Travel is the 5-95 % spread of the camera centres along their main direction of motion
    (a few stray registrations do not count as motion); the scene distance is the median over
    views of the median depth of the sparse points each view sees."""
    centres = camera_centres(sfm.poses)
    centred = centres - np.median(centres, axis=0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0]
    along = centred @ axis
    travel = float(np.percentile(along, 95) - np.percentile(along, 5))
    good = sfm.point_error_px <= max_error_px
    depths = []
    for fid, T in sfm.poses.items():
        index = sfm.observations[fid][1]
        index = index[good[index]]
        if len(index) >= 5:
            depths.append(float(np.median((sfm.points[index] @ T[:3, :3].T + T[:3, 3])[:, 2])))
    distance = float(np.median(depths)) if depths else float("nan")
    ratio = travel / distance if distance > 0 else 0.0
    return {"travel": travel, "scene_distance": distance, "baseline_ratio": float(ratio)}


def clear_of_other_labels(labels: np.ndarray, margin: float) -> np.ndarray:
    """Pixels that carry the scene label at least ``margin`` (share of the width) away from every
    other label. Object, hand, uncertain and unavailable pixels all count as other; the image
    border does not (the scene continues beyond it)."""
    inside = (labels == SEGMENT).astype(np.uint8)
    if inside.all():
        return inside > 0
    return cv2.distanceTransform(inside, cv2.DIST_L2, 3) > margin * labels.shape[1]


def trusted_pixels(depth: np.ndarray, K_depth, clear: np.ndarray, K_labels, *, max_depth: float,
                   max_relative_step: float) -> np.ndarray:
    """Depth pixels trusted as scene surface: in range, clear of other labels and not on a depth
    step. A step is judged relative to the depth, since the footprint of a pixel grows with it:
    0.03 passes a plane seen up to about 80 degrees off its normal on the 320 px sensor grid and
    rejects the mixed pixels at the edge of anything standing in front of something else."""
    h, w = depth.shape
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    uv = np.stack([xs, ys, np.ones_like(xs)], -1).reshape(-1, 3) @ (np.asarray(K_labels, float)
                                                                   @ np.linalg.inv(np.asarray(K_depth, float))).T
    u, v = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
    lh, lw = clear.shape
    ok = (u >= 0) & (u < lw) & (v >= 0) & (v < lh)
    ok[ok] = clear[v[ok], u[ok]]
    ok = ok.reshape(h, w) & (depth > 0) & (depth <= max_depth)
    z = np.where(depth > 0, depth, np.nan)
    pad = np.pad(z, 1, mode="edge")
    step = np.abs(np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]]) - z)
    worst = np.max(np.where(np.isnan(step), -np.inf, step), axis=0)     # -inf: no valid neighbour at all
    return ok & np.isfinite(worst) & (worst <= max_relative_step * depth)


def _label_size(obs: Observations, width: int = 960):
    w, h = obs.size
    return (w, h) if w <= width else (width, int(round(width * h / w)))


def sensor_views(obs: Observations, poses: dict, settings: SceneConfig) -> list[V.DepthView]:
    """The phone's depth images of the given views, each with its trusted scene pixels."""
    size = _label_size(obs)
    K_labels = obs.K_for(size)
    views = []
    for fid, T in sorted(poses.items()):
        sensor = obs.depth(fid)
        if sensor is None:
            continue
        clear = clear_of_other_labels(obs.labels(fid, size), settings.label_margin)
        surface = trusted_pixels(sensor["depth"], sensor["K"], clear, K_labels, max_depth=settings.max_depth,
                                 max_relative_step=settings.max_relative_step)
        if surface.mean() >= settings.min_pixel_fraction:
            views.append(V.DepthView(fid, sensor["K"], T, sensor["depth"], surface))
    return views


def stereo_views(obs: Observations, sfm_m: F.SfmResult, poses: dict, work: Path, config: M.MvsConfig,
                 settings: SceneConfig, *, cancel=None, progress=None) -> list[V.DepthView]:
    """Photo-consistent depth of the RGB views (the segment is the whole frame, so ``mvs`` reduces
    every image to its working side instead of cropping). Same trust rules as for sensor depth."""
    size = _label_size(obs)
    K_labels = obs.K_for(size)
    views = []
    for view in M.run_mvs(obs, sfm_m, poses, SEGMENT, work, config=config, cancel=cancel, progress=progress):
        # The stereo image shows the same rays as the frame, so the frame's labels apply through the intrinsics.
        clear = clear_of_other_labels(obs.labels(view.id, size), settings.label_margin)
        surface = trusted_pixels(view.depth, view.K, clear, K_labels, max_depth=settings.max_depth,
                                 max_relative_step=settings.max_relative_step)
        if surface.any():                                    # stereo is sparse on plain surfaces; any depth counts
            views.append(V.DepthView(view.id, view.K, view.T_CO, view.depth, surface))
    return views


def back_project(view: V.DepthView, step: int = 1) -> np.ndarray:
    """Trusted pixels of a depth view as points in the scene frame."""
    ys, xs = np.nonzero(view.surface[::step, ::step])
    ys, xs = ys * step, xs * step
    z = view.depth[ys, xs].astype(float)
    K = np.asarray(view.K, float)
    cam = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], axis=1)
    T = np.asarray(view.T_CO, float)
    return (cam - T[:3, 3]) @ T[:3, :3]


def scene_box(views: list[V.DepthView], settings: SceneConfig):
    """(lo, hi, voxel): the box of everything that was measured and the finest voxel the memory
    bound allows for it. The outermost half per cent on each side is left out, so a few far
    stray measurements cannot blow the box (and with it the voxel) up."""
    step = max(1, int(np.sqrt(sum(int(v.surface.sum()) for v in views) / 2_000_000)))
    points = np.concatenate([back_project(v, step) for v in views])
    if len(points) < 1000:
        raise NotReconstructable("The depth images hold too little of the scene for a surface")
    lo, hi = np.percentile(points, 0.5, axis=0), np.percentile(points, 99.5, axis=0)
    voxel = max(settings.min_voxel, float(np.cbrt(np.prod(hi - lo) / settings.max_voxels)))
    pad = 3 * voxel
    return lo - pad, hi + pad, voxel


def open_surface(volume: V.Volume, *, min_views: int, min_piece_area: float):
    """(vertices, faces) of the measured surface in the volume, free side out.

    Unmeasured voxels read "free" in the volume, so a plain level set would also wrap a second
    skin behind every surface, where measured solid meets unmeasured space. Only cells whose
    corners were all voted on are meshed, and of those only faces at which ``min_views`` views
    measured a surface (not merely free space in front of it). Nothing is closed or filled."""
    from skimage import measure

    voted = volume.count >= min_views
    field = volume.tsdf
    if not (voted & (field < 0)).any() or not (voted & (field > 0)).any():
        raise NotReconstructable("The views do not measure a common surface of the scene")
    try:
        vertices, faces, _, _ = measure.marching_cubes(field, 0.0, mask=voted)
    except (ValueError, RuntimeError) as exc:                # skimage: no surface inside the mask
        raise NotReconstructable("The views do not measure a common surface of the scene") from exc
    vertices = volume.origin + vertices * volume.voxel
    faces = faces.astype(np.int64)
    measured = V.measured_vertices(volume, volume.origin, volume.voxel, vertices, min_views=min_views)
    faces = faces[measured[faces].all(axis=1)]
    return drop_small_pieces(vertices, faces, min_piece_area)


def drop_small_pieces(vertices: np.ndarray, faces: np.ndarray, min_area: float):
    """Remove connected pieces whose area is below ``min_area`` of the total, and unused vertices."""
    import trimesh

    if not len(faces):
        raise NotReconstructable("No part of the scene was measured by enough views")
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(faces))
    area = np.bincount(labels, mesh.area_faces)
    faces = faces[area[labels] >= min_area * area.sum()]
    used = np.unique(faces)
    remap = np.full(len(vertices), -1, np.int64)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[faces]


def main_plane(points: np.ndarray, *, tolerance: float, trials: int = 300, seed: int = 0):
    """(unit normal, offset, inlier mask) of the plane ``n . x = d`` holding most of the points
    within ``tolerance`` (RANSAC, then a least-squares fit to its inliers)."""
    rng = np.random.default_rng(seed)
    sample = points[rng.choice(len(points), min(len(points), 20000), replace=False)]
    best, best_count = None, -1
    for _ in range(trials):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-12:
            continue
        n /= length
        count = int((np.abs((sample - a) @ n) <= tolerance).sum())
        if count > best_count:
            best, best_count = (n, float(a @ n)), count
    if best is None:
        raise ValueError("The points span no plane")
    n, d = best
    inliers = np.abs(points @ n - d) <= tolerance
    centre = points[inliers].mean(axis=0)
    n = np.linalg.svd(points[inliers][:: max(1, int(inliers.sum()) // 50000)] - centre, full_matrices=False)[2][2]
    d = float(centre @ n)
    return n, d, np.abs(points @ n - d) <= tolerance


def fuse(views: list[V.DepthView], settings: SceneConfig, *, coarse: float = 1.0) -> V.Volume:
    """The views' signed-distance volume. ``coarse`` widens voxel and truncation alike: a view that
    is centimetres off still falls inside the band, which is what the first correction rounds need."""
    lo, hi, voxel = scene_box(views, settings)
    voxel *= coarse
    truncation = max(settings.truncation_voxels * voxel, settings.min_truncation * coarse)
    return V.integrate(views, lo, hi, voxel=voxel, truncation=truncation, near_band=max(1.5 * voxel, truncation / 2))


def correct_and_fuse(views: list[V.DepthView], held: list[V.DepthView], settings: SceneConfig, *,
                     correct: bool = True, tick=None):
    """(volume, trusted views, held-out views, summary).

    Fuse, find for every view the depth offset that puts it on the fused surface, and repeat
    with a narrower band (the first band is wide enough for a view that is centimetres off).
    The offsets are kept at median zero: the surface stays where the views as a whole put it.
    Views that end up farther than ``max_view_error`` from the surface, or do not touch it, are
    left out of the final fusion. ``held`` views are corrected against the same volumes without
    ever contributing to them. With ``correct`` off only the held-out views are fitted (stereo
    depth agrees with its poses by construction)."""
    offsets = {v.id: 0.0 for v in views + held}
    residual, current, rounds = {}, views, []
    for n, coarse in enumerate((4.0, 2.0, 1.0) if correct else (1.0,)):
        if tick:
            tick(n, "Aligning the depth images" if correct else "Fusing the depth images")
        field = A.DistanceField(fuse(current, settings, coarse=coarse), settings.min_views)
        residual = {}
        for view in (views if correct else []) + held:
            fit = A.depth_offset(view, field, start=offsets[view.id])
            if fit is not None:
                offsets[view.id], residual[view.id] = fit
        fitted = [offsets[v.id] for v in views if v.id in residual]
        if correct and fitted:
            centre = float(np.median(fitted))
            offsets = {i: o - centre for i, o in offsets.items()}
            current = [A.with_offset(v, offsets[v.id]) for v in views]
        rounds.append({"band_mm": field.volume.truncation * 1000, "views_on_surface": len(fitted),
                       "distance_mm": float(np.median([residual[v.id] for v in views if v.id in residual]) * 1000)
                       if fitted else None})
        del field

    def relative(view):
        return residual[view.id] / float(np.median(view.depth[view.surface])) if view.id in residual else np.inf

    error = np.array([relative(v) for v in views]) if correct else np.zeros(len(views))
    trusted = [v for v, e in zip(current, error) if e <= settings.max_view_error]
    if len(trusted) < max(3, settings.min_views, len(views) // 2):
        raise NotReconstructable(
            f"The depth images do not agree on one static scene: only {len(trusted)} of {len(views)} views lie on a "
            "common surface. The scene must stay still while the phone moves around it.")
    used = np.array([offsets[v.id] for v in trusted])
    summary = {"corrected": correct, "views": len(views), "trusted": len(trusted), "rounds": rounds,
               "offset_mm": {"abs_median": float(np.median(np.abs(used)) * 1000),
                             "p05": float(np.percentile(used, 5) * 1000), "p95": float(np.percentile(used, 95) * 1000)},
               "view_error": {"median": float(np.median(error[np.isfinite(error)])) if np.isfinite(error).any() else None,
                              "p90": float(np.percentile(error[np.isfinite(error)], 90)) if np.isfinite(error).any() else None,
                              "no_overlap": int((~np.isfinite(error)).sum())},
               "dropped": sorted(int(v.id) for v, e in zip(views, error) if e > settings.max_view_error)}
    held = [A.with_offset(v, offsets[v.id]) for v in held if v.id in residual]
    summary["per_view"] = {int(v.id): float(offsets[v.id]) for v in trusted + held}
    return fuse(trusted, settings), trusted, held, summary


def held_out_check(views: list[V.DepthView], vertices, faces) -> dict:
    """Depth images that were not fused against the model seen from their poses.

    The pixels are the trusted scene pixels of each view. ``relative`` divides each difference
    by its distance, which is what makes near and far parts of a scene comparable."""
    renderer = MeshRenderer(vertices, faces)
    difference, distance, covered, rows = [], [], [], []
    for view in views:
        ok = view.surface
        if ok.sum() < 50:
            continue
        model = renderer.depth(view.K, view.T_CO, view.depth.shape[1::-1])
        both = ok & (model > 0)
        covered.append(float(both.sum() / ok.sum()))
        if both.sum() >= 50:
            r = (view.depth[both] - model[both]).astype(float)
            difference.append(r)
            distance.append(view.depth[both].astype(float))
            rows.append({"id": int(view.id), "abs_median_mm": float(np.median(np.abs(r)) * 1000),
                         "signed_median_mm": float(np.median(r) * 1000), "covered": covered[-1]})
    if not difference:
        return {"views": 0}
    r, z = np.concatenate(difference), np.concatenate(distance)
    return {"views": len(rows), "pixels": int(len(r)),
            "sensor_minus_model_mm": {"median": float(np.median(r) * 1000),
                                      "abs_median": float(np.median(np.abs(r)) * 1000),
                                      "abs_p90": float(np.percentile(np.abs(r), 90) * 1000)},
            "relative_abs_median": float(np.median(np.abs(r) / z)),
            "relative_abs_p90": float(np.percentile(np.abs(r) / z, 90)),
            "distance_m": {"median": float(np.median(z)), "p05": float(np.percentile(z, 5)),
                           "p95": float(np.percentile(z, 95))},
            "covered_median": float(np.median(covered)),
            "per_view": rows,
            "note": "agreement of this capture's own depth with the model built from other views, after one depth "
                    "offset per held-out view; not accuracy"}


def reconstruct_scene(obs: Observations, out: Path, config, *, progress=None, cancel=None, reuse_sfm: bool = True,
                      settings: SceneConfig | None = None) -> dict:
    """Reconstruct the static scene; returns the report (also written to ``out/report.json``).

    ``config`` is the stage's ``pipeline.ReconConfig`` (pose and stereo settings are shared with
    the object path); ``settings`` are the scene's own."""
    from . import pipeline                      # SCHEMA and ReconConfig live there; it imports this module lazily

    config = config or pipeline.ReconConfig(segment="background")
    settings = settings or SceneConfig()
    if settings.depth_source not in ("sensor", "stereo"):
        raise ValueError(f"Unknown depth source {settings.depth_source!r}")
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

    # 1. poses of the camera in the scene ---------------------------------------------------
    still = ("The static scene can only be reconstructed when the phone moves around it (for example an object "
             "standing on a table while the phone walks round it). In a recording where the object is turned in "
             "the hand the phone hardly moves; choose the focus object there.")
    try:
        sfm = F.run_sfm(obs, SEGMENT, out / "sfm", config=config.sfm, cancel=cancel, reuse=reuse_sfm,
                        progress=lambda f, t: tick(0.55 * f, t))
    except NotReconstructable as exc:
        raise NotReconstructable(f"{exc}. {still}") from exc
    motion = camera_motion(sfm)
    if motion["baseline_ratio"] < settings.min_baseline_ratio:
        raise NotReconstructable(
            f"The camera hardly moved: it travelled {motion['baseline_ratio']:.0%} of its distance to what it saw of the scene "
            f"(at least {settings.min_baseline_ratio:.0%} is needed to place the scene). {still}")
    timed("sfm")

    # 2. metric scale -----------------------------------------------------------------------
    tick(0.56, "Measuring the scale")
    metric = S.metric_scale(obs, sfm)
    sfm_m = S.apply_scale(sfm, metric["metres_per_unit"])
    poses = dict(sfm_m.poses)
    motion = {"travel_m": motion["travel"] * metric["metres_per_unit"],
              "scene_distance_m": motion["scene_distance"] * metric["metres_per_unit"],
              "baseline_ratio": motion["baseline_ratio"]}
    timed("scale")

    # 3. posed depth ------------------------------------------------------------------------
    ids = sorted(poses)
    held = set(ids[settings.check_every // 2::settings.check_every]) if settings.check_every > 1 else set()
    fused_poses = {i: poses[i] for i in ids if i not in held}
    notes = []
    if settings.depth_source == "stereo":
        views = stereo_views(obs, sfm_m, fused_poses, out / "mvs", config.mvs, settings, cancel=cancel,
                             progress=lambda f, t: tick(0.58 + 0.2 * f, t))
    else:
        tick(0.58, "Reading the depth images")
        views = sensor_views(obs, fused_poses, settings)
    if len(views) < max(3, settings.min_views):
        raise NotReconstructable(
            "Too few views show enough of the scene: the background must fill a good part of the image, "
            "with depth, in several views from different places")
    timed("depth")

    # 4. fusion -----------------------------------------------------------------------------
    held_views = sensor_views(obs, {i: poses[i] for i in sorted(held)}, settings)
    volume, views, held_views, correction = correct_and_fuse(
        views, held_views, settings, correct=settings.depth_source == "sensor" and settings.correct_depth,
        tick=lambda n, t: tick(0.8 + 0.015 * n, t))
    voxel, truncation = volume.voxel, volume.truncation
    if correction["dropped"]:
        notes.append(f"{len(correction['dropped'])} of {correction['views']} depth images did not lie on the common "
                     "surface and were left out.")
    timed("fusion")

    # 5. open surface -----------------------------------------------------------------------
    tick(0.86, "Building the surface")
    vertices, faces = open_surface(volume, min_views=settings.min_views, min_piece_area=settings.min_piece_area)
    del volume
    import trimesh

    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.export(out / "surface_object.ply")                     # scene frame, for evaluation and tools
    check = held_out_check(held_views, vertices, faces)
    if held and check["views"] < max(1, len(held) // 4):
        raise NotReconstructable(
            f"The scene could not be checked: only {check['views']} of {len(held)} depth images that were held "
            "back lie on the surface built from the others. The scene must stay still while the phone moves around it.")
    if check["views"] and check["relative_abs_median"] > settings.max_check_error:
        raise NotReconstructable(
            "The views do not agree on one static scene: depth images that were held back differ from the surface "
            f"built from the others by {check['relative_abs_median']:.1%} of the distance (median). "
            "The scene must stay still while the phone moves around it.")
    plane_n, plane_d, on_plane = main_plane(vertices, tolerance=max(2 * voxel, 0.01))
    residual = np.abs(vertices[on_plane] @ plane_n - plane_d)
    centres = camera_centres({v.id: v.T_CO for v in views})
    if (centres @ plane_n - plane_d).mean() < 0:                # up: the side of the main plane the camera was on
        plane_n = -plane_n
    timed("mesh")

    # 6. colour -----------------------------------------------------------------------------
    tick(0.9, "Colouring the model")
    fused_ids = [v.id for v in views]
    pick = np.unique(np.linspace(0, len(fused_ids) - 1, min(len(fused_ids), settings.colour_views)).round().astype(int))
    colour = C.vertex_colors(obs, vertices, faces, {fused_ids[i]: poses[fused_ids[i]] for i in pick}, segment=SEGMENT)
    timed("colour")

    # 7. export -----------------------------------------------------------------------------
    tick(0.96, "Writing the model")
    source_class = SUPPORT_CLASSES["stereo" if settings.depth_source == "stereo" else "depth"]
    vertex_class = np.full(len(vertices), source_class, np.uint8)      # every kept vertex was measured
    T_display = X.display_transform(vertices, up=plane_n)
    exported = X.write_model(out, vertices, faces, colors=colour["rgb"], color_valid=colour["valid"],
                             support=vertex_class, T_display=T_display)
    shown = (vertices @ T_display[:3, :3].T) + T_display[:3, 3]
    cv2.imwrite(str(out / "preview.jpg"), preview.contact_sheet(shown, faces, size=320))
    fused = set(fused_ids)
    np.savez_compressed(out / "registration.npz", frame_ids=np.array(ids), T_CO=np.stack([poses[i] for i in ids]),
                        trusted=np.array([i in fused for i in ids]), K=sfm_m.K, size=np.array(sfm_m.size),
                        T_display=T_display,
                        depth_offset_m=np.array([correction["per_view"].get(i, np.nan) for i in ids]))
    np.savez_compressed(out / "support.npz", vertex_class=vertex_class, colour_valid=colour["valid"],
                        colour_views=colour["views"])
    files = dict(exported["files"])
    for name in ("preview.jpg", "surface_object.ply", "registration.npz", "support.npz"):
        data = (out / name).read_bytes()
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    timed("export")

    if motion["baseline_ratio"] < 2 * settings.min_baseline_ratio:
        notes.append(f"The camera travelled only {motion['baseline_ratio']:.0%} of its distance to the scene; "
                     "poses from so little motion are less exact. Walk further round the scene.")
    report = {
        "schema": pipeline.SCHEMA, "dataset_revision": obs.revision, "segment": config.segment,
        "config": {**asdict(config), "scene": asdict(settings)}, "units": "m",
        "frames": {"object": "the scene's own frame (SfM gauge of the background, metres); poses in registration.npz "
                             "map it to each camera",
                   "display": "scene frame moved by registration.npz T_display (rigid); PLY/STL Z-up, GLB Y-up; up is "
                              "the normal of the largest plane (table or floor) on the camera's side, not gravity"},
        "registration": {k: v for k, v in sfm.stats.items() if k != "config"},
        "scale": {k: v for k, v in metric.items() if k != "per_frame"},
        # "trusted" are the views fused into the surface (the name the object path uses for its voting views).
        "consensus": {"trusted": len(fused), "registered": len(ids), "held_out": len(held),
                      "method": "held-out depth agreement; see consistency"},
        "motion": motion,
        "depth_correction": {k: v for k, v in correction.items() if k != "per_view"},
        "consistency": check,
        "stereo": {"used": settings.depth_source == "stereo", "views": len(views) if settings.depth_source == "stereo" else 0},
        "surface": {"voxel_m": voxel, "truncation_m": truncation, "depth_source": settings.depth_source,
                    "vertices": int(len(vertices)), "faces": int(len(faces)),
                    "extent_mm": (np.ptp(shown, axis=0) * 1000).round(1).tolist(),
                    "area_m2": float(mesh.area), "open": True, "watertight": False, "volume_cm3": None,
                    "unobserved_area_fraction": 0.0, "unobserved_removed": True,
                    "support_vertex_fraction": {name: float((vertex_class == value).mean())
                                                for name, value in SUPPORT_CLASSES.items()},
                    "main_plane": {"vertex_fraction": float(on_plane.mean()),
                                   "residual_mm": {"median": float(np.median(residual) * 1000),
                                                   "p90": float(np.percentile(residual, 90) * 1000)},
                                   "note": "distance of the vertices near the largest plane from it; a cloth or "
                                           "floor is not exactly flat, so this bounds noise, it does not measure it"}},
        "colour": {k: v for k, v in colour["stats"].items() if k != "per_frame"},
        "files": files,
        "export_checks": exported["checks"],
        "warnings": notes,
        "limits": [
            "Scale and all dimensions inherit the phone depth sensor's absolute calibration; no physical reference was measured.",
            "The surface is open: only what enough views measured is there. Holes (under and behind things, glossy or "
            "very dark surfaces, anything beyond the depth range) are left open, not filled.",
            "The focus object, hands and a margin around them are left out; where the object stood there is a hole.",
            "The shape comes from the phone's depth sensor: detail below about a centimetre is smoothed away and thin "
            "things may be missing." if settings.depth_source == "sensor" else
            "The shape comes from stereo on the photos: plain, untextured surfaces are missing.",
            "Agreement figures compare the model with this capture's own depth images; they are consistency, not accuracy.",
        ],
        "timings_s": timings,
    }
    _json(out / "report.json", report)
    tick(1.0, "Model ready")
    return report
