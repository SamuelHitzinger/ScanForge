"""Multi-view stereo depth for the chosen segment from the registered RGB views.

Silhouettes bound a shape from outside but cannot see into concavities, and the phone's
depth sensor is too coarse on a small close object. Photo-consistency between registered
RGB views can: COLMAP's PatchMatch stereo estimates a depth for every pixel of a view by
comparing it with neighbouring views, and keeps only depths that several views agree on
(geometric consistency). At RGB resolution a pixel on a 20 cm distant object is about
0.15 mm wide, so these depth maps can be an order of magnitude finer than the sensor's.

Each view is cropped to the object (stereo cost scales with pixels) and everything that
is not the segment is blacked out, so background and hands give no photometric support.
A crop keeps the pinhole model exact: only the principal point moves. Poses and sparse
points are written in metres, so the depth maps come out in metres.

Weak spots: glossy and textureless surfaces give few or no consistent depths (the result
is simply absent there), and moving highlights can produce consistent-looking wrong
patches; the caller should trust stereo only inside the visual hull.
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from ...tools import Cancelled, ToolError, run
from .dataset import Observations
from .errors import NotReconstructable
from .sfm import SfmResult, colmap_executable, command_identity, tool_env, tool_identity


@dataclass(frozen=True)
class MvsConfig:
    max_views: int = 120
    margin: float = 0.12              # crop margin around the mask box, as a share of its larger side
    max_side: int = 1100              # crops larger than this are reduced
    keep_erode: float = 0.001         # segment mask erosion before blacking out, share of image width
    sources: int = 12                 # neighbouring views per reference view
    window_radius: int = 5
    # Every n-th pixel of the window enters the photo-consistency score. 2 since 2026-12-03: on the build16 duck
    # (80 views) PatchMatch took 376 s instead of 819 s with 1.03x the filtered depth pixels, median 0.06 mm from the
    # step-1 depths (97 % within 0.5 mm).
    window_step: int = 2
    num_samples: int = 15             # COLMAP's Monte Carlo samples of the source views per pixel
    iterations: int = 5
    min_consistent: int = 3           # views that must agree on a depth
    max_reproj_px: float = 1.0        # geometric consistency between views, pixels
    range_margin: float = 1.6         # depth search range around the object, in object radii
    # PatchMatch runs a photometric pass over every view, then a geometric one that starts from it. None: the geometric
    # pass gets ``iterations`` too, both in one COLMAP run (every depth map before 2026-12-03). A number: the passes
    # run as two COLMAP runs (bit-identical to one run at equal settings), the geometric one with this many
    # iterations. 3: with window_step 2, ~300 s instead of 376 s on build16, 0.98x the step-1/5-iteration depth
    # pixels, same agreement (median 0.06 mm, 97.5 % within 0.5 mm). Its photometric start is already converged.
    geometric_iterations: int | None = 3
    # Reference views split over this many COLMAP processes per pass (each pass waits for all of them). Two gave no
    # gain on the RTX 5080 (833 s vs 819 s: the sweep kernel already fills the GPU's time slices).
    processes: int = 1
    # Views whose geometric pass runs first, so that the caller can stop when their depth is refused (``stop_early``).
    # The photometric pass covers every view first, so these maps are the very maps a full run makes; a run that goes
    # on skips them. Measured 2026-12-11 on saved depth maps (IPHONE-PIPELINE-PLAN.md 7.1): 24 spread views gave the
    # full set's decision at the depth check on all six cases replayed, with 329-2,048 points against the 200 it
    # needs. On a refused capture (the standing ducks) the geometric pass of the other views is spared. 0: off.
    # Off on the PC (2026-12-11 suite): on cap8 it saved 2.7 min, but the pose alarm judged from 24 views no longer
    # fired (paired outline loss p90 0.060 -> 0.014 against 0.05): fewer views carve less, so the alarm, one of the
    # objections that refuse a capture, loses its strength. Kept for the phone pipeline (main-iphone), where the time
    # counts more.
    probe_views: int = 0
    # Each view is compared with COLMAP's choice among all views (shared surface points and angle). Partners
    # in time existed for dense stereo and went with it on 2026-11-16 (docs/RECONSTRUCTION.md).
    # "directions": each view's ``sources`` nearest viewing directions among the stereo views (seen from the object
    # centre), skipping those under ``partner_min_deg`` (too little parallax). 2026-12-15 (quality-20261215): on the
    # composite print 01 COLMAP's choice left 13 / 17 of 35 crack-floor points with three usable partners; the
    # nearest directions gave 35 / 33 (CAD ray casts from the solved cameras). Default since 2026-12-15 (with
    # ReconConfig.stereo_keep_outline off): print 01 standing F@1
    # 0.672 -> 0.679 alone, 0.730 with the outline restore off; in hand 0.604 -> 0.620 / 0.636. "auto": COLMAP's choice.
    partners: str = "directions"
    partner_min_deg: float = 3.0
    # Merged COLMAP extensions. Leave both omitted for stock-compatible depth.
    # The model written by prepare() has COLMAP's half-pixel principal point.
    # ScanForge fuses maps itself, using the original integer-centre Kc.
    use_pixel_centers: bool = False
    geom_depth_refine: bool = False


@dataclass
class StereoView:
    id: int
    K: np.ndarray                     # intrinsics of the crop
    T_CO: np.ndarray
    depth: np.ndarray                 # [h, w] metres, 0 = no consistent depth
    mask: np.ndarray                  # [h, w] bool: pixel carries the segment label


def point_agreement(views: list[StereoView], sfm: SfmResult, *, max_point_error_px: float = 1.5,
                    min_view_points: int = 8) -> dict:
    """How far stereo depth lies from the pose solve's own surface points, at the pixels where they are seen.

    A sparse point is triangulated from feature tracks over many views and does not depend on the dense
    matching; where a stereo view has a depth at the pixel of a point that it observes, the two should agree.
    Per point: stereo depth minus the point's depth along the camera axis (positive: stereo reads deeper). The
    figures do not depend on the outlines or on the pose route. ``sfm`` must be metric and in the views' frame.

    ``max_point_error_px`` bounds the point's mean reprojection error in the solve (pixels of the solve's images),
    not the observation's error in the stereo crop. Every observation counts once: a point seen by many stereo views
    weighs more (``observations``; ``points`` counts distinct points). Returns pooled figures over the observations
    in mm (``abs_median_mm`` is what the stereo rule gates on), the same divided by the view's pixel footprint at
    the point (``abs_median_px``: lateral pixel sizes at that distance), the median over points of each point's own
    median (``point_abs_median_mm``, for comparison: long tracks weigh less there) and per view (views with at least
    ``min_view_points`` such observations). Points sit where features were found and stereo matched, the easier
    surface; the figure cannot see error between them, so it reads low where that error is large."""
    gaps, footprint, per_view, owners = [], [], {}, []
    seen = 0
    for view in views:
        if view.id not in sfm.observations:
            continue
        _, index = sfm.observations[view.id]
        index = np.unique(index[sfm.point_error_px[index] <= max_point_error_px])
        if not len(index):
            continue
        T, K = np.asarray(view.T_CO, float), np.asarray(view.K, float)
        cam = sfm.points[index] @ T[:3, :3].T + T[:3, 3]
        z = cam[:, 2]
        front = z > 1e-6
        u = np.full(len(z), -1, np.int64)
        v = np.full(len(z), -1, np.int64)
        u[front] = np.rint(cam[front, 0] / z[front] * K[0, 0] + K[0, 2]).astype(np.int64)
        v[front] = np.rint(cam[front, 1] / z[front] * K[1, 1] + K[1, 2]).astype(np.int64)
        h, w = view.depth.shape
        ok = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        ok[ok] = view.mask[v[ok], u[ok]]
        seen += int(ok.sum())
        d = view.depth[v[ok], u[ok]]
        has = d > 0
        if not has.any():
            continue
        gap = (d[has] - z[ok][has]) * 1000
        gaps.append(gap)
        owners.append(index[ok][has])
        footprint.append(z[ok][has] / K[0, 0] * 1000)
        if len(gap) >= min_view_points:
            per_view[int(view.id)] = {"observations": int(len(gap)), "abs_median_mm": float(np.median(np.abs(gap))),
                                      "signed_median_mm": float(np.median(gap)),
                                      "distance_m": float(np.median(z[ok][has]))}
    if not gaps:
        return {"observations": 0, "points": 0, "points_seen": seen, "abs_median_mm": None, "views": 0, "per_view": {}}
    gap, px, owner = np.concatenate(gaps), np.concatenate(footprint), np.concatenate(owners)
    absolute = np.abs(gap)
    order = np.argsort(owner, kind="stable")
    ids, starts = np.unique(owner[order], return_index=True)
    per_point = [float(np.median(chunk)) for chunk in np.split(absolute[order], starts[1:])]
    view_abs = np.array([r["abs_median_mm"] for r in per_view.values()])
    return {"observations": int(len(gap)), "points": int(len(ids)), "points_seen": seen,
            "with_depth": float(len(gap) / max(1, seen)), "point_abs_median_mm": float(np.median(per_point)),
            "abs_median_mm": float(np.median(absolute)), "abs_p90_mm": float(np.percentile(absolute, 90)),
            "signed_median_mm": float(np.median(gap)),
            "mad_mm": float(1.4826 * np.median(np.abs(gap - np.median(gap)))),
            "abs_median_px": float(np.median(absolute / px)), "footprint_mm": float(np.median(px)),
            "views": len(per_view),
            "view_abs_median_mm": {"p10": float(np.percentile(view_abs, 10)), "median": float(np.median(view_abs)),
                                   "p90": float(np.percentile(view_abs, 90))} if len(view_abs) else None,
            "per_view": per_view}


def read_colmap_array(path: Path) -> np.ndarray:
    """COLMAP dense array (.bin): 'width&height&channels&' header, float32, column-major."""
    with open(path, "rb") as f:
        header = b""
        while header.count(b"&") < 3:
            byte = f.read(1)
            if not byte or len(header) > 64:
                raise ToolError(f"{Path(path).name} is not a complete COLMAP array (header)")
            header += byte
        w, h, c = (int(v) for v in header.split(b"&")[:3])
        raw = f.read()
    if w <= 0 or h <= 0 or c <= 0 or len(raw) != 4 * w * h * c:
        raise ToolError(f"{Path(path).name} is not a complete COLMAP array ({len(raw)} of {4 * w * h * c} bytes)")
    data = np.frombuffer(raw, np.float32)
    return np.transpose(data.reshape((w, h, c), order="F"), (1, 0, 2)).squeeze()


def _qvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> COLMAP quaternion (w, x, y, z)."""
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(np.asarray(R, float)).as_quat()
    q = np.array([w, x, y, z])
    return q if w >= 0 else -q


def _crop_box(mask: np.ndarray, margin: float):
    ys, xs = np.nonzero(mask)
    if len(xs) < 100:
        return None
    pad = int(round(margin * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)))
    h, w = mask.shape
    return max(0, xs.min() - pad), max(0, ys.min() - pad), min(w, xs.max() + 1 + pad), min(h, ys.max() + 1 + pad)


def select_views(poses: dict, count: int, centre=None) -> list[int]:
    """A spread of viewpoints: farthest-point sampling on the direction from the segment's
    centre to each camera (so a camera that only translates still counts as new views)."""
    ids = sorted(poses)
    if len(ids) <= count:
        return ids
    centre = np.zeros(3) if centre is None else np.asarray(centre, float)
    directions = np.array([-(poses[i][:3, :3].T @ poses[i][:3, 3]) - centre for i in ids])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True).clip(min=1e-12)
    chosen = [0]
    distance = 1 - directions @ directions[0]
    distance[0] = -np.inf
    while len(chosen) < count:
        nxt = int(np.argmax(distance))
        chosen.append(nxt)
        distance = np.minimum(distance, 1 - directions @ directions[nxt])
        distance[chosen] = -np.inf                           # never the same view twice
    return sorted(ids[i] for i in chosen)


def _num(value) -> str:
    """A number for the text model, to 7 significant digits (well under 0.001 px, ~10 nm at scan distance).
    Solving the same poses again differs by floating-point noise of up to 5e-12 relative (measured 2026-11-16
    on the real duck); written in full, that changed the fingerprint and recomputed all stereo (10-30 min).
    A value on a rounding boundary can still flip its last digit; ``_write_model_file`` catches that."""
    return format(float(value), ".7g")


MODEL_FILES = ("cameras.txt", "images.txt", "points3D.txt")


def _same_numbers(old: str, new: str, rel: float = 1e-6, abs_: float = 1e-9) -> bool:
    """The same text model up to numeric noise: equal words, numbers within ``rel`` (1e-6 admits a flipped 7th
    digit and nothing that matters to stereo: 0.001 px at 1100 px) or ``abs_`` (a quaternion part that is 0 in
    one solve is ~1e-12 in the next; 1e-9 is a nanometre or a billionth of a pixel)."""
    a, b = old.split(), new.split()
    if len(a) != len(b) or old.count("\n") != new.count("\n"):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        try:
            fx, fy = float(x), float(y)
        except ValueError:
            return False
        if not abs(fx - fy) <= rel * max(abs(fx), abs(fy)) + abs_:
            return False
    return True


def _write_model_file(path: Path, text: str) -> None:
    """Write a model file, but keep the one already there when it says the same up to numeric noise, so that the
    stereo fingerprint (a hash of these files) does not miss on it."""
    if path.is_file() and _same_numbers(path.read_text(), text):
        return
    path.write_text(text)


def prepare(obs: Observations, sfm: SfmResult, poses: dict, segment: int, work: Path, config: MvsConfig):
    """Write crops and a COLMAP text model (metres) with one pinhole camera per crop.
    Returns [(frame id, name, K_crop, mask_crop)]."""
    images, sparse = work / "images", work / "sparse"
    shutil.rmtree(images, ignore_errors=True)
    images.mkdir(parents=True)
    sparse.mkdir(parents=True, exist_ok=True)              # its files are compared before they are replaced
    for stale in sparse.iterdir():
        if stale.name not in MODEL_FILES:
            shutil.rmtree(stale) if stale.is_dir() else stale.unlink()
    index_of = {fid: n + 1 for n, fid in enumerate(sorted(poses))}
    views, camera_lines, image_records = [], [], []
    tracks: dict[int, list] = {}
    for fid in sorted(poses):
        image, K = obs.image(fid)
        labels = obs.labels(fid, image.shape[1::-1])
        inside = labels == segment
        box = _crop_box(inside, config.margin)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        # Slightly inside the mask: a rim of background would be a strong, view-dependent false edge.
        radius = int(round(config.keep_erode * image.shape[1]))
        keep = cv2.erode(inside.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8)) > 0 if radius else inside
        crop = np.where(keep[y0:y1, x0:x1, None], image[y0:y1, x0:x1], 0).astype(np.uint8)
        mask = keep[y0:y1, x0:x1]
        scale = min(1.0, config.max_side / max(crop.shape[:2]))
        if scale < 1:
            size = (int(round(crop.shape[1] * scale)), int(round(crop.shape[0] * scale)))
            crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST_EXACT) > 0
        sx, sy = crop.shape[1] / (x1 - x0), crop.shape[0] / (y1 - y0)
        Kc = np.array([[K[0, 0] * sx, 0, (K[0, 2] - x0 + 0.5) * sx - 0.5],
                       [0, K[1, 1] * sy, (K[1, 2] - y0 + 0.5) * sy - 0.5], [0, 0, 1]])
        name = f"f_{fid:06d}.png"
        cv2.imwrite(str(images / name), crop)
        n = index_of[fid]
        # COLMAP pixel coordinates have their origin at the corner of the first pixel.
        camera_lines.append(f"{n} PINHOLE {crop.shape[1]} {crop.shape[0]} {_num(Kc[0, 0])} {_num(Kc[1, 1])} "
                            f"{_num(Kc[0, 2] + 0.5)} {_num(Kc[1, 2] + 0.5)}")
        T = poses[fid]
        q, t = _qvec(T[:3, :3]), T[:3, 3]
        points2d = []
        if fid in sfm.observations:
            xy, point = sfm.observations[fid]
            # SfM coordinates are pixel centres; undo each axis's actual resize,
            # crop, then emit COLMAP's pixel-corner coordinates.
            sfm_sx, sfm_sy = np.asarray(sfm.size, float) / image.shape[1::-1]
            for p, j in zip(xy, point):
                u = ((p[0] + 0.5) / sfm_sx - x0) * sx
                v = ((p[1] + 0.5) / sfm_sy - y0) * sy
                if 0 <= u < crop.shape[1] and 0 <= v < crop.shape[0]:
                    tracks.setdefault(int(j), []).append((n, len(points2d)))
                    points2d.append((u, v, int(j)))
        image_records.append((f"{n} {' '.join(_num(v) for v in (*q, *t))} {n} {name}", points2d))
        views.append((fid, name, Kc, mask))
    _write_model_file(sparse / "cameras.txt", "\n".join(camera_lines) + "\n")
    # View selection and cropping can leave a formerly triangulated point with a
    # singleton track. Keep its image measurement, but do not reference a 3D point
    # that is omitted below. Observation indices therefore remain stable.
    triangulated = {j for j, track in tracks.items() if len(track) >= 2}
    image_lines = []
    for header, points2d in image_records:
        image_lines.extend((header, " ".join(f"{_num(u)} {_num(v)} {j + 1 if j in triangulated else -1}"
                                             for u, v, j in points2d)))
    _write_model_file(sparse / "images.txt", "\n".join(image_lines) + "\n")
    point_lines = []
    for j, track in sorted(tracks.items()):
        if len(track) < 2:
            continue
        p = sfm.points[j]
        point_lines.append(f"{j + 1} {_num(p[0])} {_num(p[1])} {_num(p[2])} 128 128 128 {_num(sfm.point_error_px[j])} "
                           + " ".join(f"{a} {b}" for a, b in track))
    _write_model_file(sparse / "points3D.txt", "\n".join(point_lines) + "\n")
    return views


def _single_run(config: MvsConfig) -> bool:
    """Both passes in one COLMAP run, as every depth map before 2026-12-03 was made."""
    return config.processes <= 1 and config.geometric_iterations in (None, config.iterations)


def part_configs(work: Path, config: MvsConfig) -> list[Path]:
    """The partner lists of the processes of one pass (``stereo/part<k>.cfg``)."""
    if config.processes <= 1:
        return [work / "dense" / "stereo" / "patch-match.cfg"]
    return [work / "dense" / "stereo" / f"part{k}.cfg" for k in range(config.processes)]


def _commands(work: Path, config: MvsConfig, depth_range) -> list[tuple[float, str, list]]:
    """(progress, text, arguments) per step. A step whose arguments are a list of argument lists runs those COLMAP
    processes at the same time."""
    dense = str(work / "dense")
    common = ["patch_match_stereo", "--workspace_path", dense,
              "--PatchMatchStereo.depth_min", str(depth_range[0]), "--PatchMatchStereo.depth_max", str(depth_range[1]),
              "--PatchMatchStereo.window_radius", str(config.window_radius),
              *(["--PatchMatchStereo.window_step", str(config.window_step)] if config.window_step != 1 else []),
              *(["--PatchMatchStereo.num_samples", str(config.num_samples)] if config.num_samples != 15 else [])]
    if config.use_pixel_centers:
        common.extend(["--PatchMatchStereo.use_pixel_centers", "1"])
    refine = ["--PatchMatchStereo.geom_depth_refine", "1"] if config.geom_depth_refine else []
    tail = ["--PatchMatchStereo.filter_min_num_consistent", str(config.min_consistent),
            "--PatchMatchStereo.filter_geom_consistency_max_cost", str(config.max_reproj_px),
            "--PatchMatchStereo.max_image_size", str(config.max_side)]
    undistort = (0.02, "Preparing stereo",
                 ["image_undistorter", "--image_path", str(work / "images"), "--input_path", str(work / "sparse"),
                  "--output_path", dense, "--output_type", "COLMAP"])
    if _single_run(config):
        return [undistort, (0.05, "Measuring surface depth from the photos",
                            [*common, "--PatchMatchStereo.num_iterations", str(config.iterations),
                             "--PatchMatchStereo.geom_consistency", "1", "--PatchMatchStereo.filter", "1", *refine, *tail])]
    # COLMAP's own photometric pass is this one: no geometric term, no filter (patch_match.cc, PatchMatchController).
    parts = [["--config_path", str(path)] for path in part_configs(work, config)] if config.processes > 1 else [[]]
    geometric = config.iterations if config.geometric_iterations is None else config.geometric_iterations
    if geometric < 1 or config.iterations < 1:
        raise ValueError("PatchMatch needs at least one iteration per pass")
    return [undistort,
            (0.05, "Measuring surface depth from the photos",
             [[*common, *part, "--PatchMatchStereo.num_iterations", str(config.iterations),
               "--PatchMatchStereo.geom_consistency", "0", "--PatchMatchStereo.filter", "0", *tail] for part in parts]),
            (0.5, "Checking surface depth between the photos",
             [[*common, *part, "--PatchMatchStereo.num_iterations", str(geometric),
               "--PatchMatchStereo.geom_consistency", "1", "--PatchMatchStereo.filter", "1", *refine, *tail] for part in parts])]


def _settings(config: MvsConfig) -> dict:
    """The settings as the fingerprint reads them. The partner settings removed with dense stereo stay in, at
    the values every saved depth map was made with, so that those maps keep matching their stamps; settings added
    later are left out while they have their old meaning."""
    settings = asdict(config)
    # "partners" sits where the removed setting of that name was (the fingerprint is the dict's repr, in order).
    settings = {**{k: v for k, v in settings.items() if k != "partners"}, "partners": settings["partners"], "each_side": 6}
    if settings["partners"] == "auto":
        settings.pop("partner_min_deg")
    settings.pop("probe_views", None)                    # changes when maps are made, not what they hold
    if settings["geometric_iterations"] in (None, settings["iterations"]):   # one COLMAP run, as before
        settings.pop("geometric_iterations")
    for name, old in (("processes", 1), ("window_step", 1), ("num_samples", 15),
                      ("use_pixel_centers", False), ("geom_depth_refine", False)):
        if settings[name] == old:
            settings.pop(name)
    return settings


def _fingerprint(work: Path, segment: int, config: MvsConfig, revision: str, commands) -> str:
    """Identity of one stereo problem: settings, the tool, the exact commands it is given, and
    every file COLMAP will read (the crops carry images, masks and frame choice; the text model
    carries poses, intrinsics, tracks)."""
    import hashlib

    settings = _settings(config)
    digest = hashlib.sha256(repr((segment, settings, revision, tool_identity(),
                                  command_identity(work, commands))).encode())
    for folder in ("images", "sparse"):
        for path in sorted((work / folder).iterdir()):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def direction_partners(names: list[str], centres: np.ndarray, target, count: int, min_deg: float) -> dict:
    """Each view's ``count`` nearest viewing directions (from ``target`` to the camera centre), skipping views
    closer than ``min_deg``; views run short only when too few others are far enough apart."""
    d = np.asarray(centres, float) - np.asarray(target, float)
    d /= np.linalg.norm(d, axis=1, keepdims=True).clip(min=1e-12)
    angle = np.degrees(np.arccos(np.clip(d @ d.T, -1.0, 1.0)))
    out = {}
    for i, name in enumerate(names):
        order = [j for j in np.argsort(angle[i], kind="stable") if j != i and angle[i, j] >= min_deg]
        out[name] = [names[j] for j in order[:count]]
    return out


def partner_list(names: list[str], config: MvsConfig, partners: dict | None = None) -> str:
    """COLMAP's patch-match.cfg: each view's name, then its partners: the given ones, else COLMAP's own choice
    of ``config.sources``."""
    if partners is None:
        return "".join(f"{name}\n__auto__, {config.sources}\n" for name in names)
    return "".join(f"{name}\n{', '.join(partners[name])}\n" for name in names)


def write_partner_lists(stereo: Path, names: list[str], config: MvsConfig, partners: dict | None = None) -> None:
    """patch-match.cfg with every view and, for several processes, one list each (every n-th view: neighbours in
    time land in different processes). The partner choice does not depend on the list a view is in."""
    (stereo / "patch-match.cfg").write_text(partner_list(names, config, partners))
    if config.processes > 1:
        for k in range(config.processes):
            (stereo / f"part{k}.cfg").write_text(partner_list(names[k::config.processes], config, partners))


def _run_step(colmap: str, args: list, log: Path, env, cancel) -> None:
    """One step: a COLMAP run, or several at once (each logs to its own file, appended to ``log`` afterwards)."""
    if not args or isinstance(args[0], str):
        run([colmap, *args], log, env=env, cancel=cancel)
        return
    if len(args) == 1:
        run([colmap, *args[0]], log, env=env, cancel=cancel)
        return
    from concurrent.futures import ThreadPoolExecutor

    logs = [log.with_name(f"{log.stem}.part{k}{log.suffix}") for k in range(len(args))]
    for path in logs:
        path.unlink(missing_ok=True)
    class _Stop:                                         # a failed part stops its siblings instead of waiting on them
        failed = False

        def is_set(self):
            return self.failed or (cancel is not None and cancel.is_set())

    stop = _Stop()

    def part(a, path):
        try:
            run([colmap, *a], path, env=env, cancel=stop)
        except BaseException:
            stop.failed = True
            raise

    try:
        with ThreadPoolExecutor(len(args)) as pool:
            futures = [pool.submit(part, a, path) for a, path in zip(args, logs)]
        errors = [f.exception() for f in futures if f.exception() is not None]
        if errors:                                       # the part that failed, not a sibling it stopped
            raise next((e for e in errors if not isinstance(e, Cancelled)), errors[0])
    finally:
        with open(log, "a", encoding="utf-8", errors="replace") as out:
            for path in logs:
                if path.is_file():
                    out.write(path.read_text(encoding="utf-8", errors="replace"))
                    path.unlink(missing_ok=True)


def _drop_incomplete_maps(stereo: Path, names: list[str]) -> None:
    """Before resuming: COLMAP skips a view when its depth and normal map files exist, so a file cut short by
    the interruption is removed with its partner and that view is computed again. COLMAP runs every view's
    photometric pass before any geometric one, and a geometric map is built from its partners' photometric maps:
    if any photometric map has to be (re)computed, every geometric map may rest on one that is gone, so all of
    them are computed again (reviewed 2026-11-16)."""
    def complete(name, kind):
        depth_path, normal_path = (stereo / folder / f"{name}.{kind}.bin" for folder in ("depth_maps", "normal_maps"))
        try:
            read_colmap_array(depth_path)
            read_colmap_array(normal_path)
            return True
        except (OSError, ToolError, ValueError):
            depth_path.unlink(missing_ok=True)
            normal_path.unlink(missing_ok=True)
            return False

    photometric_complete = all([complete(name, "photometric") for name in names])   # every view checked
    for name in names:
        if not photometric_complete:
            for folder in ("depth_maps", "normal_maps"):
                (stereo / folder / f"{name}.geometric.bin").unlink(missing_ok=True)
        else:
            complete(name, "geometric")


def _read_views(dense: Path, views, poses: dict, only=None) -> list[StereoView]:
    """The geometric depth maps on disk of ``views`` (or of those in ``only``)."""
    result = []
    for fid, name, K, mask in views:
        if only is not None and fid not in only:
            continue
        path = dense / "stereo/depth_maps" / f"{name}.geometric.bin"
        if not path.is_file():
            continue
        depth = read_colmap_array(path).astype(np.float32)
        if depth.shape != mask.shape:
            raise ToolError(f"Stereo depth of frame {fid} has an unexpected size")
        depth = np.where(np.isfinite(depth) & (depth > 0) & mask, depth, 0).astype(np.float32)
        result.append(StereoView(fid, K, np.asarray(poses[fid], float), depth, mask))
    return result


def run_mvs(obs: Observations, sfm: SfmResult, poses: dict, segment: int, work: Path, *,
            config: MvsConfig | None = None, cancel=None, progress=None, stop_early=None) -> list[StereoView]:
    """Geometrically consistent stereo depth maps for a spread of the given views.

    ``sfm`` and ``poses`` must be metric and share one frame (``poses`` may be refined).

    ``stop_early(views) -> bool``: asked with the maps of ``config.probe_views`` spread views, made first; True
    returns those alone and leaves the rest of the geometric pass undone (``inputs.probe`` records it)."""
    config = config or MvsConfig()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    chosen = select_views(poses, config.max_views, np.median(sfm.points, axis=0))
    views = prepare(obs, sfm, {i: poses[i] for i in chosen}, segment, work, config)
    if len(views) < 5:
        raise NotReconstructable("too few views show enough of the segment for stereo")
    centre = np.median(sfm.points, axis=0)
    radius = np.percentile(np.linalg.norm(sfm.points - centre, axis=1), 98)
    distance = [float((poses[v[0]][:3, :3] @ centre + poses[v[0]][:3, 3])[2]) for v in views]
    depth_min = max(0.02, min(distance) - config.range_margin * radius)
    depth_max = max(distance) + config.range_margin * radius
    # ``inputs.sha256``: the depth maps are complete for these inputs. ``inputs.pending``: stereo for these
    # inputs was started and its partner list written; a run stopped by a crash, a cancel or a restart
    # continues there, because COLMAP's patch_match_stereo skips every view whose maps are already written
    # (measured 2026-11-16: one missing view of 260 took 8 s instead of the whole 2 h pass).
    stamp, pending = work / "inputs.sha256", work / "inputs.pending"
    commands = _commands(work, config, (round(depth_min, 6), round(depth_max, 6)))
    fingerprint = _fingerprint(work, segment, config, obs.revision, commands)
    reuse = stamp.is_file() and stamp.read_text() == fingerprint
    colmap, env, log = str(colmap_executable()), tool_env(), work / "colmap.log"
    dense = work / "dense"
    probed = work / "inputs.probe"
    names = [name for _, name, _, _ in views]
    partners = None
    if config.partners == "directions":
        centres = np.array([-(poses[v[0]][:3, :3].T @ poses[v[0]][:3, 3]) for v in views])
        partners = direction_partners(names, centres, centre, config.sources, config.partner_min_deg)
    elif config.partners != "auto":
        raise ValueError(f"unknown stereo partner choice {config.partners!r}")
    probe = None
    if (stop_early is not None and config.probe_views and len(views) > config.probe_views
            and not _single_run(config) and config.processes <= 1):
        centre_ = np.median(sfm.points, axis=0)
        probe = set(select_views({v[0]: poses[v[0]] for v in views}, config.probe_views, centre_))
    probe_stamp = None if probe is None else f"{fingerprint}\n" + " ".join(str(i) for i in sorted(probe))
    if not reuse and probe is not None and probed.is_file() and probed.read_text() == probe_stamp:
        first = [v for v in _read_views(dense, views, poses, probe) if (v.depth > 0).any()]
        if first and stop_early(first):                  # stopped here before, and nothing it read has changed
            if progress:
                progress(1.0, "Surface depth measured on a first set of views (reused)")
            return first
    if not reuse:
        stamp.unlink(missing_ok=True)
        resume = (pending.is_file() and pending.read_text() == fingerprint
                  and (dense / "stereo/patch-match.cfg").is_file()
                  and all(p.is_file() for p in part_configs(work, config)))
        if resume:
            _drop_incomplete_maps(dense / "stereo", [name for _, name, _, _ in views])
        else:
            pending.unlink(missing_ok=True)
            shutil.rmtree(dense, ignore_errors=True)
        probed.unlink(missing_ok=True)
        for index, (fraction, text, args) in enumerate(commands):
            if resume and index == 0:                        # crops, model and partner list are in place
                continue
            if probe is not None and index == len(commands) - 1:
                # The geometric pass of a spread of views first: every photometric map exists, so these are the
                # maps the whole pass would make. COLMAP then skips them in the pass over all views.
                config_path = dense / "stereo" / "probe.cfg"
                config_path.write_text(partner_list([v[1] for v in views if v[0] in probe], config, partners))
                if progress:
                    progress(fraction, "Checking surface depth on a first set of photos")
                _run_step(colmap, [[*args[0], "--config_path", str(config_path)]], log, env, cancel)
                first = [v for v in _read_views(dense, views, poses, probe) if (v.depth > 0).any()]
                if first and stop_early(first):
                    probed.write_text(probe_stamp)             # these inputs, and this set of views
                    if progress:
                        progress(1.0, "Surface depth measured on a first set of views")
                    return first
            if progress:
                progress(fraction, text)
            _run_step(colmap, args, log, env, cancel)
            if index == 0:                                   # the undistorter wrote a default source list
                write_partner_lists(dense / "stereo", names, config, partners)
                pending.write_text(fingerprint)
        stamp.write_text(fingerprint)
        pending.unlink(missing_ok=True)
    result = _read_views(dense, views, poses)
    if progress:
        progress(1.0, "Surface depth measured")
    return result
