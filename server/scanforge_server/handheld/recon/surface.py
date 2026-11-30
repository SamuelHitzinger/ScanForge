"""Surface mode (docs/SCAN-MODES.md, milestone 3): an open patch of a flat region the user dragged a rectangle over.

The rectangle is drawn on one recorded frame. The camera is posed from the static world (structure from motion on
every pixel, segment 0, as the static-scene path does), so the rectangle is anchored where the world is:

1. **Anchor plane.** The drawing frame's own depth inside the rectangle gives a plane (RANSAC, then least squares).
   The phone's plane fit, when the request carries one, is only compared with it. The plane is a revisable anchor:
   after fusion it is fitted again to the fused surface inside the region and the region is placed again on it.
2. **Region.** The rectangle's outline (dense, through the lens remap) is cast as rays from the drawing camera onto
   the plane. A screen rectangle is in general a quadrilateral on a tilted plane.
3. **Fusion in the plane's frame.** Every pose is re-expressed in a frame whose z is the plane normal (towards the
   cameras), so the dense volume is a box around the region: the region's footprint plus a margin, and a height band
   (``relief``) above and below. Only depth pixels that fall in that box are fused. Depth is corrected and checked
   as for a scene (scene.correct_and_fuse, held-out views).
4. **Open patch.** The measured surface is meshed without closing anything, then cut exactly along the region's
   outline (vertical cut planes, no cap): an open sheet with no false wall at its edge.
   The relief is kept: nothing is projected onto the plane (user: Surface is for flat regions, but steps and texture
   on them are what is measured).

Coordinates are metres in the scene frame (the SfM gauge scaled by the depth sensor); ``registration.npz`` holds the
poses and the plane frame.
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
from . import color as C, export as X, preview, scale as S, scene as SC, sfm as F, volume as V
from .dataset import Observations
from .errors import NotReconstructable

SEGMENT = 0


@dataclass(frozen=True)
class SurfaceConfig:
    depth_source: str = "sensor"        # stereo comes later (relief finer than the sensor resolves)
    min_baseline_ratio: float = 0.1     # camera travel / distance; a sweep over a table is shorter than a walk-round
    max_depth: float = 1.0              # metres (scene.py: sensor and photos disagree by > 7 % beyond about 1 m)
    min_relief: float = 0.02            # metres kept above and below the plane, at least
    relief_fraction: float = 0.15       # ... or this share of the region's diagonal
    margin_fraction: float = 0.1        # fused beyond the region's edge (share of the diagonal), cut away afterwards
    min_voxel: float = 0.001
    max_voxels: int = 30_000_000
    truncation_voxels: float = 4.0
    min_truncation: float = 0.004
    plane_tolerance: float = 0.004      # metres, RANSAC inlier band of the anchor plane (at least; grows with depth)
    min_anchor_points: int = 50         # depth pixels of the drawing frame inside the rectangle
    min_anchor_inliers: float = 0.5     # share of them on one plane: below, the region is not flat (Surface is for flat)
    min_views: int = 3
    max_view_error: float = 0.03
    check_every: int = 8
    max_check_error: float = 0.03
    min_region_cover: float = 0.25      # share of the region's area the patch must cover
    colour_views: int = 120

    def scene(self) -> SC.SceneConfig:
        return SC.SceneConfig(depth_source=self.depth_source, min_baseline_ratio=self.min_baseline_ratio,
                              max_depth=self.max_depth, min_voxel=self.min_voxel, max_voxels=self.max_voxels,
                              truncation_voxels=self.truncation_voxels, min_truncation=self.min_truncation,
                              max_view_error=self.max_view_error, min_views=self.min_views, min_piece_area=0.0,
                              check_every=self.check_every, max_check_error=self.max_check_error,
                              colour_views=self.colour_views, label_margin=0.0)


# --------------------------------------------------------------------------- region in the dataset

def static_request(obs) -> dict | None:
    """The ``static_world`` block of the dataset's mask report (static_world.py), or None for other scans."""
    manifest = getattr(obs, "manifest", None)
    revision = manifest.get("mask_revision") if isinstance(manifest, dict) else None
    if not isinstance(revision, str) or getattr(obs, "job_dir", None) is None:
        return None
    path = Path(obs.job_dir) / "hh/masks" / revision / "report.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    block = report.get("static_world") if isinstance(report, dict) else None
    return block if isinstance(block, dict) else None


# --------------------------------------------------------------------------- geometry

def plane_frame(normal: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """T_WP: plane frame -> scene frame. z is the normal, x and y span the plane, origin on it."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    helper = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(helper, n)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(n, x), n], axis=1)
    T[:3, 3] = origin
    return T


def rays_onto_plane(pixels: np.ndarray, K: np.ndarray, T_CW: np.ndarray, normal: np.ndarray, offset: float):
    """Scene points where the camera rays through ``pixels`` (pixel centres) meet the plane n.x = d; NaN where a ray
    runs parallel to the plane or meets it behind the camera."""
    K = np.asarray(K, float)
    T = np.asarray(T_CW, float)
    R, t = T[:3, :3], T[:3, 3]
    centre = -R.T @ t
    d_cam = np.stack([(pixels[:, 0] - K[0, 2]) / K[0, 0], (pixels[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(pixels))], 1)
    d = d_cam @ R                                     # = (R.T @ d_cam.T).T: directions in the scene frame
    denom = d @ normal
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (offset - centre @ normal) / denom
    points = centre + s[:, None] * d
    points[~(np.isfinite(s) & (s > 0))] = np.nan
    return points


def anchor_plane(depth: np.ndarray, K_depth: np.ndarray, polygon_depth_px: np.ndarray, *, tolerance: float,
                 min_points: int) -> dict:
    """Plane (camera frame of the depth image) of the depth pixels inside the polygon: normal towards the camera."""
    h, w = depth.shape
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(polygon_depth_px * 16).astype(np.int32)], 1, shift=4)
    ys, xs = np.nonzero((mask > 0) & (depth > 0))
    if len(xs) < min_points:
        raise NotReconstructable(
            f"The depth image of the frame the rectangle was drawn on has only {len(xs)} measurements inside it; "
            "draw the rectangle over a surface the depth sensor measures (closer, not glossy or black).")
    z = depth[ys, xs].astype(float)
    K = np.asarray(K_depth, float)
    points = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], axis=1)
    band = max(tolerance, 0.01 * float(np.median(z)))
    n, d, inliers = SC.main_plane(points, tolerance=band)
    if d > 0:                                          # the camera (origin) on the positive side: n.0 - d > 0
        n, d = -n, -d
    return {"normal": n, "offset": float(d), "inlier_fraction": float(inliers.mean()), "points": int(len(z)),
            "rms_m": float(np.sqrt(np.mean((points[inliers] @ n - d) ** 2))), "band_m": band,
            "median_depth_m": float(np.median(z)), "distances": points @ n - d}


def to_frame(T_CW: np.ndarray, T_WP: np.ndarray) -> np.ndarray:
    return np.asarray(T_CW, float) @ T_WP


def in_box(view: V.DepthView, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Trusted depth pixels of a view (posed in the box's frame) whose points fall inside [lo, hi]."""
    ys, xs = np.nonzero(view.surface)
    z = view.depth[ys, xs].astype(float)
    K = np.asarray(view.K, float)
    cam = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], axis=1)
    T = np.asarray(view.T_CO, float)
    p = (cam - T[:3, 3]) @ T[:3, :3]
    ok = np.all((p >= lo) & (p <= hi), axis=1)
    out = np.zeros_like(view.surface)
    out[ys[ok], xs[ok]] = True
    return out


def convex_outline(points_2d: np.ndarray, tolerance: float) -> np.ndarray:
    """Counter-clockwise convex outline of the region in the plane, simplified to ``tolerance`` (metres)."""
    micro = (np.asarray(points_2d, float) * 1e6).astype(np.float32).reshape(-1, 1, 2)       # micrometres
    hull = cv2.convexHull(micro)
    simple = cv2.approxPolyDP(hull, tolerance * 1e6, True).reshape(-1, 2).astype(float) / 1e6
    hull = hull.reshape(-1, 2).astype(float) / 1e6
    simple = simple if len(simple) >= 3 else hull
    area = 0.5 * np.sum(simple[:, 0] * np.roll(simple[:, 1], -1) - np.roll(simple[:, 0], -1) * simple[:, 1])
    return simple if area > 0 else simple[::-1]


def clip_half_space(vertices: np.ndarray, faces: np.ndarray, normal: np.ndarray, origin: np.ndarray):
    """The part of a triangle mesh on the side ``normal . (x - origin) >= 0``: triangles across the plane are split
    exactly, new vertices are shared between the two triangles of an edge, and the cut is left open (no cap)."""
    V = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64)
    if not len(F):
        return V, F
    s = (V - origin) @ normal
    inside = s[F] >= 0
    count = inside.sum(axis=1)
    keep = F[count == 3]
    new_vertices, cache = [], {}

    def cut(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            t = s[a] / (s[a] - s[b])
            cache[key] = len(V) + len(new_vertices)
            new_vertices.append(V[a] + t * (V[b] - V[a]))
        return cache[key]

    out = [keep]
    extra = []
    for face, mask in zip(F[(count == 1) | (count == 2)], inside[(count == 1) | (count == 2)]):
        # rotate so the odd vertex comes first, keeping the winding
        odd = int(np.flatnonzero(mask if mask.sum() == 1 else ~mask)[0])
        a, b, c = (int(face[(odd + k) % 3]) for k in range(3))
        ab, ac = cut(a, b), cut(a, c)
        if mask.sum() == 1:                                 # only a inside: one smaller triangle
            extra.append([a, ab, ac])
        else:                                               # a outside: a quadrilateral b, c, ac, ab
            extra.append([ab, b, c])
            extra.append([ab, c, ac])
    if extra:
        out.append(np.asarray(extra, np.int64))
    faces_out = np.concatenate(out)
    vertices_out = np.concatenate([V, np.asarray(new_vertices).reshape(-1, 3)]) if new_vertices else V
    used = np.unique(faces_out)
    remap = np.full(len(vertices_out), -1, np.int64)
    remap[used] = np.arange(len(used))
    return vertices_out[used], remap[faces_out]


def cut_to_outline(vertices: np.ndarray, faces: np.ndarray, outline: np.ndarray, z_range: tuple[float, float]):
    """The mesh (plane frame) cut exactly along the vertical planes through the outline's edges and the height band;
    open cuts (no cap). Returns (vertices, faces), possibly empty."""
    planes = []
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
        edge = b - a
        inward = np.array([-edge[1], edge[0]])       # left of a counter-clockwise edge is inside
        planes.append((np.array([inward[0], inward[1], 0.0]) / np.linalg.norm(inward), np.array([a[0], a[1], 0.0])))
    planes.append((np.array([0, 0, 1.0]), np.array([0, 0, z_range[0]])))
    planes.append((np.array([0, 0, -1.0]), np.array([0, 0, z_range[1]])))
    for normal, origin in planes:
        if not len(faces):
            break
        vertices, faces = clip_half_space(vertices, faces, normal, origin)
    return np.asarray(vertices, float), np.asarray(faces, np.int64)


def inside_outline(points_2d: np.ndarray, outline: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon test of many points."""
    x, y = np.asarray(points_2d, float).T
    inside = np.zeros(len(x), bool)
    for (x0, y0), (x1, y1) in zip(outline, np.roll(outline, -1, axis=0)):
        crosses = (y0 > y) != (y1 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (x < at)
    return inside


def false_wall_area(vertices: np.ndarray, faces: np.ndarray, *, max_cos: float = 0.3) -> float:
    """Share of the patch's area in faces standing steeply on the plane (|n.z| < max_cos): steps and walls. On a
    flat region with low relief it is the step sides only; a skin wrapped round the patch's edge would add to it."""
    if not len(faces):
        return 0.0
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    nz = np.abs(cross[:, 2]) / np.maximum(2 * area, 1e-18)
    return float(area[nz < max_cos].sum() / max(area.sum(), 1e-18))


# --------------------------------------------------------------------------- the path

def reconstruct_surface(obs: Observations, out: Path, config, region: dict, *, progress=None, cancel=None,
                        reuse_sfm: bool = True, settings: SurfaceConfig | None = None, plane_hint: dict | None = None,
                        sfm=None) -> dict:
    """Reconstruct the region; returns the report (also ``out/report.json``).

    ``region`` is a ``static_world.region_in_working`` record (drawing frame, outline in working pixels);
    ``plane_hint`` the phone's plane fit of the request, compared only. ``sfm`` is a solved pose set to use instead
    of solving (tests)."""
    from . import pipeline

    settings = settings or SurfaceConfig()
    scene_settings = settings.scene()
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
    still = ("A surface is placed from the static world round it, which needs the phone to move: sweep it along "
             "or round the region instead of holding it still.")
    fid = int(region["frame_id"])
    if sfm is None:
        # The rectangle is drawn before the sweep starts; the pose solve takes the scan phase, so the drawing frame
        # is added to it (it is the only frame the region is known in).
        ids = list(F.select_frames(obs, SEGMENT, config.sfm))
        drawn = obs.by_id.get(fid) if hasattr(obs, "by_id") else None
        if fid not in ids and drawn is not None and drawn.has_rgb:
            ids = sorted(ids + [fid])
        try:
            sfm = F.run_sfm(obs, SEGMENT, out / "sfm", config=config.sfm, frame_ids=ids, cancel=cancel,
                            reuse=reuse_sfm, progress=lambda f, t: tick(0.5 * f, t))
        except NotReconstructable as exc:
            raise NotReconstructable(f"{exc}. {still}") from exc
    motion = SC.camera_motion(sfm)
    if motion["baseline_ratio"] < settings.min_baseline_ratio:
        raise NotReconstructable(f"The camera hardly moved: it travelled {motion['baseline_ratio']:.0%} of its distance "
                                 f"to the surface (at least {settings.min_baseline_ratio:.0%} is needed). {still}")
    timed("sfm")
    tick(0.52, "Measuring the scale")
    metric = S.metric_scale(obs, sfm)
    sfm_m = S.apply_scale(sfm, metric["metres_per_unit"])
    poses = dict(sfm_m.poses)
    timed("scale")

    # 2. anchor -----------------------------------------------------------------------------
    tick(0.55, "Placing the selected region")
    if fid not in poses:
        raise NotReconstructable("The frame the rectangle was drawn on could not be placed among the others, so the "
                                 "region cannot be located. Start the sweep with the region well in view.")
    sensor = obs.depth(fid)
    if sensor is None:
        raise NotReconstructable("The frame the rectangle was drawn on has no depth image to place the region with.")
    polygon_px = np.asarray(region["polygon_px"], float)
    size = tuple(int(v) for v in region["working_size"])
    K_work = obs.K_for(size)
    H = np.asarray(sensor["K"], float) @ np.linalg.inv(K_work)
    polygon_depth = (np.c_[polygon_px, np.ones(len(polygon_px))] @ H.T)[:, :2]
    anchor = anchor_plane(sensor["depth"], sensor["K"], polygon_depth, tolerance=settings.plane_tolerance,
                          min_points=settings.min_anchor_points)
    if anchor["inlier_fraction"] < settings.min_anchor_inliers:
        raise NotReconstructable(
            f"The selected region is not flat: only {anchor['inlier_fraction']:.0%} of its depth lies on one plane. "
            "Surface mode is for flat regions; use an object mode or Scene for the rest.")
    T = np.asarray(poses[fid], float)
    R, t = T[:3, :3], T[:3, 3]
    n_world = R.T @ anchor["normal"]                     # camera -> scene: n_w = R^T n_c, d_w = d_c - n_c . t
    d_world = anchor["offset"] - float(anchor["normal"] @ t)
    hint = None
    if plane_hint:
        angle = float(np.degrees(np.arccos(np.clip(abs(np.dot(plane_hint["normal"], anchor["normal"])), -1, 1))))
        hint = {"phone_normal_angle_deg": angle,
                "phone_offset_m": plane_hint.get("offset_m"), "pc_offset_m": abs(anchor["offset"]),
                "note": "the phone's plane fit is compared, not used"}

    def place(normal, offset):
        corners = rays_onto_plane(polygon_px, K_work, poses[fid], normal, offset)
        corners = corners[np.isfinite(corners).all(axis=1)]
        if len(corners) < 3:
            raise NotReconstructable("The rectangle's outline does not meet the surface's plane in front of the camera.")
        centre = corners.mean(axis=0)
        T_WP = plane_frame(normal, centre - (centre @ normal - offset) * normal)
        local = (corners - T_WP[:3, 3]) @ T_WP[:3, :3]
        return T_WP, local[:, :2]

    T_WP, outline_pts = place(n_world, d_world)
    timed("anchor")

    # 3. fusion in the plane frame ----------------------------------------------------------
    def fuse_round(T_WP, outline_pts, tick_at):
        diagonal = float(np.linalg.norm(np.ptp(outline_pts, axis=0)))
        relief = max(settings.min_relief, settings.relief_fraction * diagonal)
        margin = settings.margin_fraction * diagonal
        lo = np.r_[outline_pts.min(axis=0) - margin, -relief]
        hi = np.r_[outline_pts.max(axis=0) + margin, relief]
        framed = {i: to_frame(T_i, T_WP) for i, T_i in poses.items()}
        ids = sorted(framed)
        held = set(ids[settings.check_every // 2::settings.check_every]) if settings.check_every > 1 else set()

        def boxed(selected):
            views = []
            for view in SC.sensor_views(obs, {i: framed[i] for i in selected}, scene_settings):
                surface = view.surface & in_box(view, lo, hi)
                if surface.mean() >= 0.01 and surface.sum() >= 50:
                    views.append(V.DepthView(view.id, view.K, view.T_CO, view.depth, surface))
            return views

        views = boxed([i for i in ids if i not in held])
        held_views = boxed(sorted(held))
        if len(views) < max(3, settings.min_views):
            raise NotReconstructable(
                f"Only {len(views)} views measured the selected region with depth (at most {settings.max_depth:.1f} m "
                "away); move closer and keep the region in view while sweeping.")
        volume, trusted, held_views, correction = SC.correct_and_fuse(
            views, held_views, scene_settings, correct=True, tick=lambda n, text: tick(tick_at + 0.02 * n, text))
        return volume, trusted, held_views, correction, (lo, hi, relief, margin, diagonal), held

    volume, trusted, held_views, correction, box, held = fuse_round(T_WP, outline_pts, 0.6)
    timed("fusion")

    tick(0.72, "Building the surface")
    vertices, faces = SC.open_surface(volume, min_views=settings.min_views, min_piece_area=0.0)
    voxel, truncation = volume.voxel, volume.truncation
    del volume

    # 4. refine the plane on the fused surface and place the region again -------------------
    inside = inside_outline(vertices[:, :2], outline_pts)
    near = inside & (np.abs(vertices[:, 2]) <= box[2])
    refined = None
    if near.sum() >= 100:
        n_p, d_p, on = SC.main_plane(vertices[near], tolerance=max(2 * voxel, settings.plane_tolerance))
        if n_p[2] < 0:
            n_p, d_p = -n_p, -d_p
        n_new = T_WP[:3, :3] @ n_p
        p_on = T_WP[:3, :3] @ (n_p * d_p) + T_WP[:3, 3]
        d_new = float(n_new @ p_on)
        tilt = float(np.degrees(np.arccos(np.clip(n_p[2], -1, 1))))
        refined = {"tilt_from_anchor_deg": tilt, "shift_mm": float(d_p * 1000), "inlier_fraction": float(on.mean())}
        T_new, outline_new = place(n_new, d_new)
        # vertices of the same fusion, re-expressed in the refined plane's frame
        world = vertices @ T_WP[:3, :3].T + T_WP[:3, 3]
        vertices = (world - T_new[:3, 3]) @ T_new[:3, :3]
        T_WP, outline_pts = T_new, outline_new
    outline = convex_outline(outline_pts, tolerance=0.5 * voxel)
    relief = box[2]
    # Only depth inside the band is fused, so what stands higher is counted in the drawing frame's own depth.
    beyond = float(np.mean(np.abs(anchor["distances"]) > relief))
    notes = []
    if beyond > 0.01:
        notes.append(f"{beyond:.0%} of the surface measured inside the region lies more than {relief * 1000:.0f} mm off "
                     "its plane and was cut there: something stands on the region. Surface mode is for flat regions; "
                     "scan such things with an object mode.")
    vertices, faces = cut_to_outline(vertices, faces, outline, (-relief, relief))
    if not len(faces):
        raise NotReconstructable("No measured surface lies inside the selected region.")
    vertices, faces = SC.drop_small_pieces(vertices, faces, 0.002)
    region_area = float(cv2.contourArea(outline.astype(np.float32)))
    import trimesh

    patch = trimesh.Trimesh(vertices, faces, process=False)
    tri = vertices[faces][:, :, :2]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    flat_area = float(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2)
    cover = flat_area / max(region_area, 1e-12)
    if cover < settings.min_region_cover:
        raise NotReconstructable(
            f"Only {cover:.0%} of the selected region was measured by enough views; sweep over all of it, closer.")
    timed("mesh")

    # 5. checks and numbers -----------------------------------------------------------------
    world_vertices = vertices @ T_WP[:3, :3].T + T_WP[:3, 3]
    check = SC.held_out_check(held_views, vertices, faces)
    if held and check["views"] and check["relative_abs_median"] > settings.max_check_error:
        raise NotReconstructable(
            "The views do not agree on one static surface: depth images that were held back differ from the patch "
            f"built from the others by {check['relative_abs_median']:.1%} of the distance (median).")
    heights = vertices[:, 2]
    n_p, d_p, on_plane = SC.main_plane(vertices, tolerance=max(2 * voxel, settings.plane_tolerance))
    flat_residual = np.abs(vertices[on_plane] @ n_p - d_p)
    walls = false_wall_area(vertices, faces)
    timed("checks")

    # 6. colour and export ------------------------------------------------------------------
    tick(0.86, "Colouring the model")
    fused_ids = [v.id for v in trusted]
    pick = np.unique(np.linspace(0, len(fused_ids) - 1, min(len(fused_ids), settings.colour_views)).round().astype(int))
    colour = C.vertex_colors(obs, world_vertices, faces, {fused_ids[i]: poses[fused_ids[i]] for i in pick},
                             segment=SEGMENT)
    timed("colour")
    tick(0.95, "Writing the model")
    vertex_class = np.full(len(vertices), SC.SUPPORT_CLASSES["depth"], np.uint8)
    T_display = X.display_transform(world_vertices, up=T_WP[:3, 2])
    exported = X.write_model(out, world_vertices, faces, colors=colour["rgb"], color_valid=colour["valid"],
                             support=vertex_class, T_display=T_display)
    trimesh.Trimesh(world_vertices, faces, process=False).export(out / "surface_object.ply")
    shown = world_vertices @ T_display[:3, :3].T + T_display[:3, 3]
    cv2.imwrite(str(out / "preview.jpg"), preview.contact_sheet(shown, faces, size=320))
    ids = sorted(poses)
    fused = set(fused_ids)
    np.savez_compressed(out / "registration.npz", frame_ids=np.array(ids), T_CO=np.stack([poses[i] for i in ids]),
                        trusted=np.array([i in fused for i in ids]), K=sfm_m.K, size=np.array(sfm_m.size),
                        T_display=T_display, T_scene_plane=T_WP, region_outline_plane=outline,
                        depth_offset_m=np.array([correction["per_view"].get(i, np.nan) for i in ids]))
    np.savez_compressed(out / "support.npz", vertex_class=vertex_class, colour_valid=colour["valid"],
                        colour_views=colour["views"])
    files = dict(exported["files"])
    for name in ("preview.jpg", "surface_object.ply", "registration.npz", "support.npz"):
        data = (out / name).read_bytes()
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    timed("export")

    lo, hi, relief, margin, diagonal = box
    report = {
        "schema": pipeline.SCHEMA, "dataset_revision": obs.revision, "segment": config.segment, "mode": "surface",
        "config": {**asdict(config), "surface": asdict(settings)}, "units": "m",
        "frames": {"object": "the scene's own frame (SfM gauge of the static world, metres); registration.npz holds "
                             "the poses and T_scene_plane (the region's plane frame: z is the plane normal)",
                   "display": "scene frame moved by registration.npz T_display; up is the region's plane normal"},
        "registration": {k: v for k, v in sfm.stats.items() if k != "config"} if hasattr(sfm, "stats") else {},
        "scale": {k: v for k, v in metric.items() if k != "per_frame"},
        "consensus": {"trusted": len(fused), "registered": len(ids), "held_out": len(held),
                      "method": "held-out depth agreement; see consistency"},
        "motion": motion,
        "region": {"frame_id": fid, "outline_points": int(len(polygon_px)), "clipped_points": region.get("clipped", 0),
                   "area_m2": region_area, "diagonal_m": diagonal, "relief_band_m": relief, "margin_m": margin,
                   "anchor": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in anchor.items()
                              if k != "distances"},
                   "refined": refined, "phone_plane": hint},
        "depth_correction": {k: v for k, v in correction.items() if k != "per_view"},
        "consistency": check,
        "stereo": {"used": False, "views": 0},
        "surface": {"voxel_m": voxel, "truncation_m": truncation, "depth_source": settings.depth_source,
                    "vertices": int(len(vertices)), "faces": int(len(faces)),
                    "extent_mm": (np.ptp(shown, axis=0) * 1000).round(1).tolist(),
                    "area_m2": float(patch.area), "region_cover": cover, "open": True, "watertight": False,
                    "volume_cm3": None, "unobserved_area_fraction": 0.0, "unobserved_removed": True,
                    "support_vertex_fraction": {name: float((vertex_class == value).mean())
                                                for name, value in SC.SUPPORT_CLASSES.items()},
                    "height_above_plane_mm": {"p01": float(np.percentile(heights, 1) * 1000),
                                              "median": float(np.median(heights) * 1000),
                                              "p99": float(np.percentile(heights, 99) * 1000)},
                    "flatness_mm": {"vertex_fraction": float(on_plane.mean()),
                                    "median": float(np.median(flat_residual) * 1000),
                                    "p90": float(np.percentile(flat_residual, 90) * 1000)},
                    "steep_area_fraction": walls, "beyond_relief_band_fraction": beyond},
        "colour": {k: v for k, v in colour["stats"].items() if k != "per_frame"},
        "files": files,
        "export_checks": exported["checks"],
        "warnings": notes,
        "limits": [
            "Scale and all dimensions inherit the phone depth sensor's absolute calibration; no physical reference "
            "was measured.",
            "The patch is open: only what enough views measured is there, cut along the selected region's outline.",
            "The shape comes from the phone's depth sensor: relief below a few millimetres is smoothed away.",
            "Agreement figures compare the model with this capture's own depth images; they are consistency, not "
            "accuracy.",
        ],
        "timings_s": timings,
    }
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    tick(1.0, "Model ready")
    return report
