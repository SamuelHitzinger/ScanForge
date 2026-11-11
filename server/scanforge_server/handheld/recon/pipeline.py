"""Chosen-segment reconstruction: observation dataset -> registered views -> metric model.

Steps, each leaving its artefacts in the output folder:

1. ``sfm``      camera poses relative to the chosen segment (segment-only SfM, RGB); for an object that
                stood still while the phone walked round it, poses of the whole static scene (stationary.py)
2. ``scale``    metres per SfM unit from the depth sensor (the only use of sensor depth)
3. ``verify``   silhouette consensus: which registered views agree; coarse visual hull
4. ``hull``     fine visual hull of the trusted views: the outline evidence, an outer bound
5. ``stereo``   photo-consistent depth from the RGB views carves the hull where it is measured
6. ``mesh``     surface extraction, support of every vertex, removal of never-seen surface
7. ``colour``   robust per-vertex colour from the views that see each vertex
8. ``export``   GLB (metres, Y-up), PLY (metres), STL (millimetres), previews, report

Why this split of the sensors: RGB at 1920 px resolves about 0.15 mm on an object 20 cm
away, the depth sensor is 320 px wide and several millimetres off per pixel there. So RGB
decides shape (poses, outlines, stereo) and the depth sensor decides the unit.
docs/RECONSTRUCTION.md has the measurements behind each choice.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ...tools import Cancelled
from . import color as C, export as X, hull as H, mvs as M, preview, scale as S, sfm as F
from . import affinegs, attitude, silhouette, stationary, support, verify, volume as V
from .dataset import Observations, segment_value
from .errors import NotReconstructable

SCHEMA = "scanforge-reconstruction-v1"
SUPPORT_CLASSES = {"unobserved": 0, "silhouette": 1, "stereo": 2, "learned": 4}


@dataclass(frozen=True)
class ReconConfig:
    segment: str = "focus"
    sfm: F.SfmConfig = field(default_factory=F.SfmConfig)
    mvs: M.MvsConfig = field(default_factory=M.MvsConfig)
    affinegs: affinegs.AffineGSConfig = field(default_factory=affinegs.AffineGSConfig)
    # pose source (stationary.py): the phone's gyro decides and checks. Measured: the phone turns 0-8 deg while an
    # object is turned in the hand and 155-161 deg on a walk round one; sound scene poses differ from the gyro by
    # 0.2-0.3 deg between frames and 1.5-2.3 deg in tilt (1-2 deg of that a fixed camera-to-sensor rotation), wrong
    # ones by 5 and 49.
    walk_min_turn_deg: float = 30.0     # phone rotation from which the capture may be a walk round a standing object
    gyro_max_step_deg: float = 1.0      # scene poses against the gyro, consecutive frames (median), above which they are not used
    gyro_max_tilt_deg: float = 8.0      # ... and in tilt over the whole recording (median)
    gyro_min_coverage: float = 0.8      # share of the working frames, and of the scene's poses, that must carry an attitude
    # view consensus (coarse)
    coarse_grid: int = 200              # voxels across the search cube while checking views
    hull_width: int = 960               # label maps are reduced to this width for carving
    hull_tolerance: float = 0.1         # share of views allowed to contradict a voxel, first round
    hull_final_tolerance: float = 0.04  # ... among the trusted views
    min_view_iou: float = 0.8
    refine_outlines: bool = False       # resection of each view on its outline (silhouette.py)
    low_coverage: float = 0.35          # share of viewing directions below which the views cannot vouch for each other
    sensor_alarm_mm: float = 8.0        # median |sensor depth - model| per view that sound models stay below
    sensor_refuse_mm: float = 20.0      # ... and a distance that no sensor noise explains
    sensor_reference_m: float = 0.2     # object distance at which those two were measured; they scale beyond it
    # surface
    grid: int = 320                     # voxels across the object's own box
    min_voxel: float = 0.00025
    max_voxel: float = 0.002
    use_stereo: bool = True
    stereo_truncation: float = 0.003
    stereo_behind: float = 0.001        # how far behind a measured surface a view still claims solid (thin parts)
    stereo_min_views: int = 3           # views that must agree before stereo moves or certifies the surface
    stereo_sampling: str = "inverse_depth"  # edge-aware subpixel depth; "nearest" for controlled comparisons
    stereo_max_outline_loss: float = 0.05   # bound on median loss and p90 of paired per-view losses
    smooth_voxels: float = 0.8          # blur of the field before meshing (removes voxel stairs, not detail)
    min_support_views: int = 2          # a face needs this many views that see it as the segment
    max_unobserved_fraction: float = 0.02   # above this the never-seen surface is cut away instead of delivered


def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1), encoding="utf-8")


def hull_views(obs: Observations, poses: dict, width: int) -> list[H.HullView]:
    w, h = obs.size
    size = (w, h) if w <= width else (width, int(round(width * h / w)))
    K = obs.K_for(size)
    return [H.HullView(i, K, T, obs.labels(i, size)) for i, T in sorted(poses.items())]


def guess_up(vertices: np.ndarray) -> np.ndarray:
    """A display orientation only: the longest principal axis, pointing away from the broader end
    (things usually stand on their broad side). A hand-held object has no measured up."""
    centred = vertices - vertices.mean(axis=0)
    _, _, axes = np.linalg.svd(centred[:: max(1, len(centred) // 20000)], full_matrices=False)
    axis = axes[0]
    along = centred @ axis
    across = np.linalg.norm(centred - along[:, None] * axis, axis=1)
    low, high = along < np.percentile(along, 25), along > np.percentile(along, 75)
    return axis if across[low].mean() >= across[high].mean() else -axis


def reconstruct(obs: Observations, out: Path, config: ReconConfig | None = None, *, progress=None,
                cancel=None, reuse_sfm: bool = True) -> dict:
    """Run every step; returns the report (also written to ``out/report.json``)."""
    config = config or ReconConfig()
    segment = segment_value(config.segment)
    if segment == 0:        # the static scene is open, not an object with an outline: its own method
        from . import scene

        return scene.reconstruct_scene(obs, out, config, progress=progress, cancel=cancel, reuse_sfm=reuse_sfm)
    if segment == 2:
        raise NotReconstructable("The occluder (usually a hand) changes its shape while it moves, so its views do not "
                                 "show one rigid shape and no model can be built from them. Choose the focus object, "
                                 "or the background for a scene the phone walked around.")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    timings, started = {}, time.monotonic()

    def tick(fraction, text):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if progress:
            progress(fraction, text)

    def timed(name):
        timings[name] = round(timings.get(name, 0.0) + time.monotonic() - started - sum(timings.values()), 2)

    # 1. poses ---------------------------------------------------------------------------
    # Turned in the hand, the object is posed from its own pixels. Standing still while the phone
    # walks round it, it is one rigid body with the room and is posed from both; the phone's gyro
    # says which to try and checks the scene's poses (stationary.py).
    solve = dict(cancel=cancel, reuse=reuse_sfm, progress=lambda f, t: tick(0.5 * f, t))
    sfm, pose_source = stationary.solve_poses(obs, segment, out / "sfm", config, **solve)
    timed("sfm")

    def check_views(sfm, own_pixels: bool):
        """Scale (step 2) and outline consensus (step 3) of one pose solve."""
        tick(0.5, "Measuring the scale")
        metric = S.metric_scale(obs, sfm)
        sfm_m = S.apply_scale(sfm, metric["metres_per_unit"])
        timed("scale")
        tick(0.52, "Checking the views against each other")
        lo, hi = verify.object_bounds(sfm_m.points)
        coarse = float(np.clip((hi - lo).max() / config.coarse_grid, config.min_voxel, config.max_voxel))
        views = hull_views(obs, sfm_m.poses, config.hull_width)
        kwargs = dict(voxel=coarse, segment=segment, tolerance=config.hull_tolerance,
                      final_tolerance=config.hull_final_tolerance, min_iou=config.min_view_iou)
        try:
            agreed = verify.consensus(views, lo, hi, **kwargs)
        except NotReconstructable as exc:
            if not own_pixels:
                raise
            # Measured on a ground-truth fixture: views of a smooth, shiny or symmetric object can all
            # register and still be wrong, because its only image features slide along rings and outlines.
            raise NotReconstructable(
                f"{exc}. This happens when the object shows too little stable surface detail (smooth, shiny or "
                "symmetric shapes). A few removable, irregular marks on all sides (stickers, tape with pen "
                "strokes) and a full turn of the object make it scannable.") from exc
        return metric, sfm_m, lo, hi, coarse, views, kwargs, agreed

    try:
        checked = check_views(sfm, pose_source["used"] == "object")
    except NotReconstructable as exc:
        if pose_source["used"] != "scene":
            raise
        # The scene's poses agree with the gyro, and the object's outlines (or its depth) do not fit
        # them: the object moved in the room after all. Its own pixels are the only pose source left.
        pose_source = stationary.outlines_rejected(pose_source, exc)
        try:
            sfm = stationary.object_poses(obs, segment, out / "sfm", config, **solve)
            timed("sfm")
            checked = check_views(sfm, True)
        except NotReconstructable as second:
            raise stationary.refused(second, pose_source) from second
    metric, sfm_m, lo, hi, coarse, views, kwargs, agreed = checked
    poses = dict(sfm_m.poses)
    standing = pose_source["used"] == "scene"               # the model's frame is the room's
    outline = None
    if config.refine_outlines:
        tick(0.58, "Aligning the views to the outline")
        good = sfm_m.point_error_px <= 2.0
        features = {i: (sfm_m.points[idx[good[idx]]], xy[good[idx]]) for i, (xy, idx) in sfm_m.observations.items()}
        shape_v, shape_f = agreed.hull.mesh(agreed.tolerance)
        refined = silhouette.refine_poses(views, shape_v, shape_f, segment=segment, features=features,
                                          feature_K=sfm_m.K)
        poses = refined["poses"]
        views = hull_views(obs, poses, config.hull_width)
        before = agreed.summary()
        agreed = verify.consensus(views, lo, hi, **kwargs)
        moved = np.array(list(refined["rotation_deg"].values()) or [0.0])
        outline = {"views_moved": int(len(refined["rotation_deg"])), "rotation_deg_median": float(np.median(moved)),
                   "rotation_deg_p90": float(np.percentile(moved, 90)),
                   "trusted_before": before["trusted"], "trusted_iou_before": before["trusted_iou"]}
    trusted = {i: poses[i] for i in agreed.trusted}
    trusted_views = [v for v in views if v.id in trusted]
    # Directions are measured about the object's middle, not the SfM origin.
    middle = np.median(sfm_m.points, axis=0)
    shift = np.eye(4)
    shift[:3, 3] = middle
    coverage = verify.view_coverage({i: T @ shift for i, T in trusted.items()})
    timed("verify")

    # 4. fine hull -----------------------------------------------------------------------
    tick(0.62, "Carving the outline shape")
    occupied = agreed.hull.occupied(agreed.tolerance)
    cells = np.argwhere(occupied)
    pad = 4 * coarse
    lo = agreed.hull.origin + cells.min(axis=0) * coarse - pad
    hi = agreed.hull.origin + cells.max(axis=0) * coarse + pad
    voxel = float(np.clip((hi - lo).max() / config.grid, config.min_voxel, config.max_voxel))
    fine = H.carve(trusted_views, lo, hi, voxel=voxel, segment=segment)
    occupied = fine.occupied(agreed.tolerance)
    timed("hull")

    # 5. stereo --------------------------------------------------------------------------
    truncation = config.stereo_truncation if config.use_stereo else 6 * voxel
    field_ = hull_sdf = V.hull_field(occupied, voxel, truncation)
    fused, stereo, notes = None, {"used": False}, []
    stereo_views = []
    if config.use_stereo:
        # Stereo refines the outline shape; without it the model is still valid, only less exact.
        try:
            stereo_views = M.run_mvs(obs, sfm_m, trusted, segment, out / "mvs", config=config.mvs, cancel=cancel,
                                     progress=lambda f, t: tick(0.64 + 0.2 * f, t))
        except NotReconstructable as exc:
            stereo_views = []
            notes.append(f"No stereo depth ({exc}); the surface is bounded by outlines only.")
        stereo_views = [v for v in stereo_views if (v.depth > 0).any()]
        if stereo_views:
            dviews = [V.DepthView(v.id, v.K, v.T_CO, v.depth, v.depth > 0) for v in stereo_views]
            fused = V.integrate(dviews, lo, hi, voxel=voxel, truncation=truncation, behind=config.stereo_behind,
                                sampling=config.stereo_sampling)
            field_, _ = V.carve_with(fused, hull_sdf, min_views=config.stereo_min_views)
            fill = [float((v.depth > 0).sum() / max(1, v.mask.sum())) for v in stereo_views]
            stereo = {"used": True, "views": len(stereo_views), "fill_median": float(np.median(fill)),
                      "fill_p10": float(np.percentile(fill, 10)), "truncation_m": truncation,
                      "sampling": config.stereo_sampling}
        else:
            stereo = {"used": False, "views": 0}
            if not notes:
                notes.append("Stereo found no consistent depth; the surface is bounded by outlines only.")
    if fused is not None:
        # Stereo may only refine the outline shape. Depth maps of views whose poses are a little off
        # each other vote free space where the object is; on a stationary capture that carved an
        # 80 mm object down to a 12 mm flake although the views agreed on its outline.
        hull_v, hull_f = V.extract_mesh(hull_sdf, lo, voxel, smooth=config.smooth_voxels)
        before_scores = verify.outline_scores(hull_v, hull_f, trusted_views, segment)
        before = float(np.nanmedian([s["iou"] for s in before_scores.values()]))
        try:
            carved_v, carved_f = V.extract_mesh(field_, lo, voxel, smooth=config.smooth_voxels)
            after_scores = verify.outline_scores(carved_v, carved_f, trusted_views, segment)
            after = float(np.nanmedian([s["iou"] for s in after_scores.values()]))
            losses = np.array([s["iou"] - after_scores[i]["iou"] for i, s in before_scores.items()])
            p90_loss = float(np.percentile(losses, 90)) if len(losses) and np.isfinite(losses).all() else 1.0
        except NotReconstructable:
            after, p90_loss = 0.0, 1.0
        # A median alone hides damage confined to one side: most views may improve
        # while stereo erases a feature visible from a smaller group of viewpoints.
        stereo["outline_iou"] = {"hull": before, "with_stereo": after, "paired_loss_p90": p90_loss,
                                 "views": len(before_scores)}
        if not (after >= before - config.stereo_max_outline_loss
                and p90_loss <= config.stereo_max_outline_loss):
            field_, fused = hull_sdf, None
            stereo["used"] = False
            notes.append(f"Stereo depth contradicted the outlines (agreement {before:.2f} -> {after:.2f}, "
                         f"per-view loss p90 {p90_loss:.2f}) and was not "
                         "used; the camera poses are probably less exact than the outline check alone shows. The "
                         "surface is bounded by outlines only.")
    timed("stereo")

    # Keep the AffineGS proposal separate from measured stereo until its guards pass.
    field_, learned_volume, learned_changed, learned = affinegs.refine(
        obs, stereo_views, trusted_views, field_, fused, lo, hi, voxel, config.affinegs,
        segment=segment, smooth=config.smooth_voxels, cancel=cancel,
        stereo_min_views=config.stereo_min_views,
        progress=lambda f, t: tick(0.84 + 0.015 * f, t))
    if config.affinegs.enabled:
        if learned["used"]:
            notes.append("AffineGS spatial rectification added learned surface support; it is a prediction, "
                         "not a stereo measurement or a guarantee of physical accuracy.")
        else:
            notes.append(f"AffineGS was not used ({learned.get('reason', 'no validated prior')}); "
                         "the accepted stereo/outline surface was retained.")
    timed("affinegs")

    # 6. mesh and support ----------------------------------------------------------------
    tick(0.86, "Building the surface")
    closed_v, closed_f = V.extract_mesh(field_, lo, voxel, smooth=config.smooth_voxels)
    counts = support.face_support(closed_v, closed_f, trusted_views, segment)
    seen = support.supported_faces(closed_v, closed_f, counts["seen"], min_views=config.min_support_views)
    import trimesh

    closed = trimesh.Trimesh(closed_v, closed_f, process=False)
    unobserved = float(closed.area_faces[~seen].sum() / closed.area)
    trimmed = unobserved > config.max_unobserved_fraction
    if trimmed:
        vertices, faces, _ = support.trim(closed_v, closed_f, seen)
        face_seen = np.ones(len(faces), bool)
    else:
        vertices, faces, face_seen = closed_v, closed_f, seen
    vertex_class = np.zeros(len(vertices), np.uint8)
    vertex_class[np.unique(faces[face_seen])] = SUPPORT_CLASSES["silhouette"]
    if learned_volume is not None:
        predicted = affinegs.learned_vertices(learned_volume, learned_changed, vertices, smooth=config.smooth_voxels)
        vertex_class[predicted & (vertex_class > 0)] = SUPPORT_CLASSES["learned"]
    if fused is not None:
        # "stereo": several views measured a surface at this vertex, not merely free space in front of it.
        measured = V.measured_vertices(fused, lo, voxel, vertices, min_views=config.stereo_min_views)
        vertex_class[measured & (vertex_class > 0)] = SUPPORT_CLASSES["stereo"]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.export(out / "surface_object.ply")                     # object frame, for evaluation and tools
    timed("mesh")

    # A model from wrong poses can pass the outline consensus when all views look from one side.
    # The depth sensor, useless for shape, still notices: such a model misses it by more than its noise.
    sensor = verify.sensor_agreement(obs, vertices, faces, trusted, segment)
    off = sensor["median_abs_mm"]
    # The sensor's error grows with distance; the limits were measured at about 0.2 m (sound models
    # 5-6 mm, wrong ones 11 and 52 mm) and are therefore a share of the distance, with that floor.
    far = max(1.0, (sensor["distance_m"] or 0.0) / config.sensor_reference_m)
    alarm_mm, refuse_mm = config.sensor_alarm_mm * far, config.sensor_refuse_mm * far
    sensor.update(alarm_mm=alarm_mm, refuse_mm=refuse_mm)
    alarm = off is not None and off > alarm_mm
    one_sided = coverage["sphere_fraction"] < config.low_coverage
    contradicted = "outline_iou" in stereo and not stereo["used"]
    if off is None:
        notes.append("The depth sensor could not be compared with the model (too few usable depth pixels on the "
                     "object); the poses are checked by the outlines only.")
    # One objection is a warning. Two independent ones, or a sensor distance no noise explains, mean
    # the poses are wrong: measured cases are a feature-poor partial turn (11 mm, one-sided) and an
    # object-only solve of a stationary capture (52 mm, stereo contradicting the outlines).
    if alarm and (one_sided or contradicted or off > refuse_mm):
        reasons = [f"the depth sensor is a median {off:.0f} mm away from the reconstructed shape"]
        if contradicted:
            reasons.append("stereo depth contradicts the outlines")
        if one_sided:
            reasons.append(f"the views show the object from only {coverage['sphere_fraction']:.0%} of the directions "
                           "around it and cannot vouch for each other")
        advice = ("Walk all the way round the object at more than one height and keep it still; a patterned "
                  "surface under it gives the camera poses more to hold on to." if standing else
                  "Turn the object all the way round in the hand; if its surface is smooth, shiny or symmetric, add "
                  "a few removable irregular marks.")
        raise stationary.refused(NotReconstructable("The object could not be posed reliably: " + "; ".join(reasons)
                                                    + ". " + advice), pose_source)
    if alarm:
        notes.append(f"The depth sensor disagrees with the model by a median {sensor['median_abs_mm']:.0f} mm per view, "
                     "more than its noise usually explains; poses or shape may be wrong.")
    if standing:
        # Nobody looks at the side an object stands on. That is the capture style, not a fault of it.
        if not stereo["used"]:
            # The gyro checks the camera, the outlines the object. An object that turned about an axis of
            # symmetry while the phone walked passes both, and stereo finding nothing is its only trace.
            notes.append("The object is posed from the room it stood in, and stereo depth did not confirm its surface: "
                         "only its outlines say that it kept still while the phone moved. If it was turned during the "
                         "recording, parts that stand off its axis are missing and the colour is smeared.")
        notes.append(f"The object was posed as standing still while the phone moved round it: its underside and where it touched "
                     f"the surface below were never seen ({unobserved:.0%} of the outline shape's area) and are "
                     + ("left open in the model." if trimmed else "marked unobserved in the model.")
                     + " For the underside, record the object again lying on another side, or turned in the hand.")
    elif coverage["sphere_fraction"] < 0.6:
        notes.append(f"The views cover {coverage['sphere_fraction']:.0%} of the directions around the object (widest "
                     f"unseen cone {coverage['largest_gap_deg']:.0f} deg): sides nobody looked at are missing, and views "
                     "from one side check each other less well. Turn the object all the way round, including top and bottom.")

    # 7. colour --------------------------------------------------------------------------
    tick(0.9, "Colouring the model")
    colour = C.vertex_colors(obs, vertices, faces, trusted, segment=segment)
    timed("colour")

    # 8. export --------------------------------------------------------------------------
    tick(0.96, "Writing the model")
    # A standing object has a measured up: against gravity, which the phone's motion sensor knows in
    # every frame and the scene's poses carry into the model's frame.
    measured_up = attitude.up_direction(trusted, attitude.camera_rotations(obs, trusted)) if standing else None
    T_display = X.display_transform(vertices, up=guess_up(vertices) if measured_up is None else measured_up)
    exported = X.write_model(out, vertices, faces, colors=colour["rgb"], color_valid=colour["valid"],
                             support=vertex_class, T_display=T_display)
    shown = (vertices @ T_display[:3, :3].T) + T_display[:3, 3]
    cv2.imwrite(str(out / "preview.jpg"), preview.contact_sheet(shown, faces, size=320))
    ids = sorted(poses)
    np.savez_compressed(out / "registration.npz", frame_ids=np.array(ids), T_CO=np.stack([poses[i] for i in ids]),
                        trusted=np.array([i in trusted for i in ids]), K=sfm_m.K, size=np.array(sfm_m.size),
                        T_display=T_display)
    np.savez_compressed(out / "support.npz", vertex_class=vertex_class, colour_valid=colour["valid"],
                        colour_views=colour["views"])
    # Every deliverable with its size and hash, one flat table: the stage serves exactly these.
    files = dict(exported["files"])
    for name in ("preview.jpg", "surface_object.ply", "registration.npz", "support.npz"):
        data = (out / name).read_bytes()
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    timed("export")

    extent = np.ptp(shown, axis=0) * 1000
    report = {
        "schema": SCHEMA, "dataset_revision": obs.revision, "segment": config.segment,
        "config": asdict(config), "units": "m",
        "frames": {"object": ("the static scene's frame, in which the object is taken to have stood still (SfM gauge of scene and object "
                              "together, metres); poses in registration.npz map it to each camera" if standing else
                              "the segment's own frame (SfM gauge, metres); poses in registration.npz map it to each camera"),
                   "display": "object frame moved by registration.npz T_display (rigid); PLY/STL Z-up, GLB Y-up; "
                              + ("up is against gravity as the phone's motion sensor measured it" if measured_up is not None
                                 else "the up direction is a guess for display, not a measurement")},
        "pose_source": pose_source,
        "registration": {k: v for k, v in sfm.stats.items() if k != "config"},
        "scale": {k: v for k, v in metric.items() if k != "per_frame"},
        "consensus": agreed.summary(),
        "coverage": coverage,
        "outline_refinement": outline,
        "stereo": stereo,
        "affinegs": learned,
        "surface": {"voxel_m": voxel, "vertices": int(len(vertices)), "faces": int(len(faces)),
                    "extent_mm": extent.round(2).tolist(),
                    "unobserved_area_fraction": unobserved, "unobserved_removed": bool(trimmed),
                    "support_vertex_fraction": {name: float((vertex_class == value).mean())
                                                for name, value in SUPPORT_CLASSES.items()},
                    "watertight": bool(mesh.is_watertight),
                    "volume_cm3": float(mesh.volume * 1e6) if mesh.is_watertight else None},
        "colour": {k: v for k, v in colour["stats"].items() if k != "per_frame"},
        "files": files,
        "export_checks": exported["checks"],
        "sensor_check": sensor,
        "warnings": notes,
        "limits": [
            "Scale and all dimensions inherit the phone depth sensor's absolute calibration; no physical reference was measured.",
            "Silhouette-supported surface is an outer bound: flat and concave areas without stereo support can bulge by millimetres.",
            "Agreement figures compare the model with this capture's own masks; they are consistency, not accuracy.",
            "Learned support uses an adaptation of AffineGS spatial rectification, not its Gaussian optimizer; "
            "multi-view agreement and stereo validation cannot establish accuracy on an unmeasured concavity.",
        ],
        "timings_s": timings,
    }
    _json(out / "report.json", report)
    tick(1.0, "Model ready")
    return report
