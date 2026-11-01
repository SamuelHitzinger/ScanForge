"""BundleSDF route adapter (docs/BUNDLESDF-ROUTE.md): one dense RGB-D video, upstream FAIL
semantics, the textured neural-SDF mesh is the product.

``run_route(job_dir, cfg, progress=, cancel=)`` probes the environment, writes the upstream
video (prepare_route_input), runs the container, converts (convert_route_output) and
publishes ``poses/bundlesdf/<revision>/`` with the OBJ, its MTL and texture image under their
original names. The caller selects the revision. poses/bundlesdf.py remains the classic
route's sparse pose contender; this module reuses its environment/probe/depth helpers.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ...config import settings
from .. import labels, transitions as transition_policy
from ..provenance import atomic_json, mask_directory, sha256
from .bundlesdf import (DEFAULT_IMAGE, SCRIPTS, UPSTREAM_COMMIT, EnvironmentBlocked, _code_hash, _command,
                        _depth_mm, _inside, _read, _usable, _wsl_path, probe_environment)
from . import surface_support
from .contract import Component, FramePose, PoseResult, backend_block, orthonormalize, write_revision

__all__ = ["EnvironmentBlocked", "WorkerDied", "RouteStalled", "AnchorError", "ROUTE_DEFAULTS", "route_config",
           "fast_route_config", "prepare_route_input", "convert_route_output", "publish_route_result", "run_route",
           "image_id"]

ROUTE_DEFAULTS = {
    "runtime": "docker", "image": DEFAULT_IMAGE, "max_side": 640, "timeout_s": 10800, "probe_timeout_s": 180,
    # Upstream values (run_custom.py / config.yml); None keeps upstream's config.yml value.
    # R5/R7: lowered only if the GPU memory gate fails, and then recorded.
    "refine_steps": 2000, "n_train_image": 500, "n_rand": None, "chunk": None, "netchunk": None,
    "texture": True, "tex_res": 512,
    # Online-phase GPU memory (None = upstream: a keyframe every 5 deg, online SDF at full scale).
    # Memory grows with keyframes x pixels. Upstream's values ran out of the 16 GB card on the first
    # real capture (249 keyframes by frame 887); 10 deg / 2 fit it (162-169 keyframes, 11.8 GB peak)
    # in three runs. Not yet re-verified on the synthetic quality cases (docs/BUNDLESDF-ROUTE.md).
    "keyframe_min_rot": 10, "online_down_scale": 2,
    # Omit frames whose object mask is cut by the image border (more than this many object
    # pixels within EDGE_BAND_PX of an edge); None keeps them. A truncated view's mask edge is not
    # the object's edge and its partial cloud registers confidently but wrongly.
    "edge_cut_max_px": None,
    # Temporal depth consistency of the global refinement's depth (scanforge_route.py
    # filter_refinement_depth): overrides of its DEPTH_DEFAULTS ({} = the defaults); None = upstream
    # (raw video depth). Silhouette / depth-jump pixels of the upsampled LiDAR fused into spiky
    # sheets on a real capture (docs/BUNDLESDF-ROUTE.md "Depth consistency").
    "depth_consistency": {},
    # Silhouette carving of the product mesh (poses/silhouette_carve.py): overrides of its
    # CARVE_DEFAULTS ({} = the defaults); None = off. Removes surface the tracked views saw through.
    "silhouette_carve": {},
    # BundleSDF's frame 0 (the anchor): upstream fixes the object frame and its first model on it.
    # The video starts at the first frame that passes every anchor check (_anchor); leading frames
    # only, so no gap opens inside the video, and a recording without such a frame fails instead
    # of starting on a bad one. Both real recordings began on a bad anchor (duck: a sliver of hat
    # at the border; second recording: an underexposed, border-cut frame 0, after which every
    # pose was off by ~0.1-0.2 m). None switches the single check off.
    # PHYSICAL object size, area x (median object depth)^2, >= this x its median: the whole object,
    # wherever it is. Apparent area skipped every frame of an object lying farther away (the fast
    # tier's pick-up slice started after the pick-up).
    "lead_min_area_fraction": .7,
    # median object depth <= this x its median: the anchor sees the object at the recording's usual
    # distance (fewer and noisier LiDAR samples farther away). The duck recording's approach frames
    # 97-122 are whole but 1.3-1.6x farther; its entry frames registered ~62 mm off in an earlier run.
    # Provisional value (1.2-1.25 gave the same anchors on both real recordings, 1.4 did not).
    "anchor_max_depth_ratio": 1.25,
    # mean luma of the frame and of the object's box >= this x their medians (second recording:
    # frame 0 at 85 while auto-exposure ramped, ~140 a second later)
    "anchor_min_luma_fraction": .7,
    "anchor_min_depth_fraction": .5,  # object pixels with valid depth
    # Runs of the whole route when the registration check finds the result inconsistent; the most
    # consistent attempt is kept (bundlesdf_stage.py). Each extra attempt costs a full run.
    "attempts": 2,
    # Runner watchdog: upstream prints several lines per tracked frame and every 50 training
    # steps; this long without any output is a hung run (RouteStalled). None disables it.
    "stall_timeout_s": 1200,
    # TEST ONLY (fast tier / scripts/bundlesdf/fault_check.py): deterministic faults injected by
    # the runner, e.g. {"kill_worker_after_s": 120} or {"stall_after_s": 120}. Never set in jobs.
    "test_faults": None,
}
EDGE_BAND_PX = 3
# An anchor's object may touch the border by at most this many pixels (edge_cut_max_px if set).
ANCHOR_EDGE_MAX_PX = 20
_NULLABLE = ("n_rand", "chunk", "netchunk", "keyframe_min_rot", "online_down_scale", "edge_cut_max_px", "depth_consistency", "silhouette_carve",
             "lead_min_area_fraction", "anchor_max_depth_ratio", "anchor_min_luma_fraction",
             "anchor_min_depth_fraction", "stall_timeout_s")
# runner.py reads these; the host sets them only from cfg["test_faults"].
TEST_FAULTS = {"kill_worker_after_s": "SCANFORGE_TEST_KILL_WORKER_AFTER_S",
               "stall_after_s": "SCANFORGE_TEST_STALL_AFTER_S"}
STALL_ENV = "SCANFORGE_STALL_TIMEOUT_S"


class WorkerDied(RuntimeError):
    """A BundleSDF worker died without a traceback (runner watchdog); usually GPU memory."""


class RouteStalled(WorkerDied):
    """Upstream printed nothing for stall_timeout_s (runner watchdog). Seen causes of a hang are a
    worker blocked or thrashing on GPU memory, so the stage retries it like a dead worker."""


class AnchorError(ValueError):
    """No frame of the recording can be BundleSDF's frame 0; the message says why (user-facing)."""


def fast_route_config(cfg: dict | None = None) -> dict:
    """FAST TEST TIER ONLY, not a quality setting: a short smoke run that exercises every phase
    (tracking, global refinement, texturing, conversion) with low refinement and texture settings
    and a single attempt. Keyframe / online SDF settings stay the route defaults, so the tracking
    phase's memory behaviour is the production one. ``cfg`` overrides these values."""
    return route_config({"refine_steps": 150, "n_train_image": 32, "tex_res": 256, "attempts": 1, **(cfg or {})})


def container_env(cfg: dict) -> dict:
    """Environment for runner.py: the stall timeout, plus test faults only when cfg sets them."""
    env = {}
    if cfg.get("stall_timeout_s") is not None:
        if not float(cfg["stall_timeout_s"]) > 0:
            raise ValueError("stall_timeout_s must be positive (or None to disable the watchdog)")
        env[STALL_ENV] = f"{float(cfg['stall_timeout_s']):g}"
    faults = cfg.get("test_faults") or {}
    unknown = set(faults) - set(TEST_FAULTS)
    if unknown:
        raise ValueError(f"unknown test_faults {sorted(unknown)}; known: {sorted(TEST_FAULTS)}")
    for key, value in faults.items():
        if value is not None:
            if not float(value) > 0:
                raise ValueError(f"test_faults.{key} must be a positive number of seconds")
            env[TEST_FAULTS[key]] = f"{float(value):g}"
    return env


def _with_env(cmd: list[str], cfg: dict, env: dict) -> list[str]:
    """``cmd`` from bundlesdf._command with ``env`` set for runner.py inside the container/distro."""
    if not env:
        return cmd
    pairs = [f"{k}={v}" for k, v in sorted(env.items())]
    if cfg.get("runtime", "docker") == "docker":
        i = cmd.index("/scanforge/runner.py") - 2  # ... <image> python /scanforge/runner.py <args>
        return cmd[:i] + [x for pair in pairs for x in ("-e", pair)] + cmd[i:]
    i = cmd.index("--") + 1  # wsl -d <distro> -- timeout ...
    return cmd[:i] + ["env", *pairs] + cmd[i:]


def lighter(cfg: dict) -> dict:
    """Settings for a retry after a worker died: half the online SDF resolution again and 1.5x
    the keyframe spacing (fewer keyframes); the global refinement keeps full resolution."""
    out = dict(cfg)
    out["online_down_scale"] = int(cfg.get("online_down_scale") or 1) * 2
    out["keyframe_min_rot"] = float(cfg.get("keyframe_min_rot") or 5) * 1.5
    return out


def route_config(cfg: dict | None = None) -> dict:
    out = dict(ROUTE_DEFAULTS)
    out.update({k: v for k, v in (cfg or {}).items() if v is not None or k in _NULLABLE})
    return out


def _pixel_centre_scale(K, source, target):
    """K for an image resized source (w, h) -> target (w, h), pixel centres at integer coordinates
    (the adapter's working -> tracking convention: p' = (p + .5) * s - .5)."""
    sx, sy = target[0] / source[0], target[1] / source[1]
    S = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return S @ np.asarray(K, float).reshape(3, 3)


def _edge_pixels(mask):
    """Object pixels within EDGE_BAND_PX of the image border."""
    b = EDGE_BAND_PX
    inner = mask[b:-b, b:-b].sum() if min(mask.shape) > 2 * b else 0
    return int(mask.sum() - inner)


_ANCHOR_ADVICE = {"object_too_small": "only part of the object is visible",
                  "object_farther_than_usual": "the object is farther away than in the rest of the recording",
                  "object_cut_by_image_border": "the object is cut by the image border",
                  "underexposed": "the picture is darker than the rest of the recording",
                  "no_paired_depth": "the frame has no depth",
                  "too_little_object_depth": "too little of the object has depth"}


def _reason_counts(skipped):
    counts = {}
    for reasons in skipped.values():
        for reason in reasons:
            counts[reason] = counts.get(reason, 0) + 1
    return counts


def _anchor(root, frames, statuses, masks, size, inference, cfg):
    """BundleSDF's frame 0: the first usable tracking frame (time order) that passes every check.

    Checks: physical object size, area x (median object depth)^2, >= lead_min_area_fraction x its
    median; median object depth <= anchor_max_depth_ratio x its median (both medians over the
    whole, depth-backed usable frames: not border-cut, enough object depth); object not cut by the
    border (<= edge_cut_max_px or ANCHOR_EDGE_MAX_PX pixels in the edge band); mean luma of the
    whole frame and of the object's bounding box >= anchor_min_luma_fraction x their medians over
    usable frames; paired depth with valid depth (the input video's own validity, so the frame
    cannot be dropped later) on >= anchor_min_depth_fraction of the object. Images, labels and
    depth are compared on the inference grid exactly as prepare_route_input writes them.
    Returns (id, report); raises AnchorError when no frame qualifies.
    """
    rows = []
    depth_fraction = cfg["anchor_min_depth_fraction"]
    edge_limit = cfg["edge_cut_max_px"] if cfg["edge_cut_max_px"] is not None else ANCHOR_EDGE_MAX_PX
    for f in frames:
        fid = int(f["id"])
        if f.get("use", {}).get("track") is not True or not _usable(statuses.get(fid, {})):
            continue
        lab, rgb = masks / f"labels_track/f_{fid:06d}.png", root / f"hh/track/f_{fid:06d}.jpg"
        if not lab.exists() or not rgb.exists():
            continue
        label = labels.load(lab)
        gray = cv2.cvtColor(np.array(Image.open(rgb).convert("RGB")), cv2.COLOR_RGB2GRAY)
        if label.shape[::-1] != tuple(size):
            label = cv2.resize(label, size, interpolation=cv2.INTER_NEAREST_EXACT)
        if gray.shape[::-1] != tuple(size):
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        obj = label == labels.OBJECT
        area = int(obj.sum())
        box = 0.
        if area:
            ys, xs = np.nonzero(obj)
            box = float(gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1].mean())
        depth_valid = z = None
        path = root / f"hh/depth/f_{fid:06d}.npz"
        if area and f.get("depth") is not None and path.exists():
            mm = _depth_mm(path, inference)[obj]
            depth_valid = int((mm > 0).sum()) / area
            z = float(np.median(mm[mm > 0])) / 1000 if depth_valid else None
        rows.append({"id": fid, "area": area, "edge": _edge_pixels(obj), "luma": float(gray.mean()),
                     "object_luma": box, "depth_valid": depth_valid, "depth_m": z,
                     "physical": area * z * z if z else None})
    if not rows:
        raise AnchorError("BundleSDF cannot start: no tracking frame has a usable object mask.")
    median = {k: float(np.median([r[k] for r in rows])) for k in ("area", "luma", "object_luma")}
    # Size and distance references: the whole object with depth (a border-cut or depth-less view
    # says nothing about the object's size); every frame with depth if there is none such.
    whole = [r for r in rows if r["physical"] and r["edge"] <= edge_limit
             and (depth_fraction is None or r["depth_valid"] >= depth_fraction)] or [r for r in rows if r["physical"]]
    for key in ("physical", "depth_m"):
        median[key] = float(np.median([r[key] for r in whole])) if whole else None
    area_fraction, luma_fraction = cfg["lead_min_area_fraction"], cfg["anchor_min_luma_fraction"]
    depth_ratio = cfg["anchor_max_depth_ratio"]
    checks = {"min_physical_px_m2": area_fraction * median["physical"]
              if area_fraction is not None and median["physical"] else None,
              "max_depth_m": depth_ratio * median["depth_m"] if depth_ratio is not None and median["depth_m"] else None,
              "max_edge_px": edge_limit,
              "min_luma": luma_fraction * median["luma"] if luma_fraction is not None else None,
              "min_object_luma": luma_fraction * median["object_luma"] if luma_fraction is not None else None,
              "min_depth_fraction": depth_fraction, "medians": median}
    skipped = {}
    for r in rows:
        reasons = []
        if r["area"] == 0 or (checks["min_physical_px_m2"] is not None and r["physical"] is not None
                              and r["physical"] < checks["min_physical_px_m2"]):
            reasons.append("object_too_small")
        if checks["max_depth_m"] is not None and r["depth_m"] is not None and r["depth_m"] > checks["max_depth_m"]:
            reasons.append("object_farther_than_usual")
        if r["edge"] > edge_limit:
            reasons.append("object_cut_by_image_border")
        if checks["min_luma"] is not None and (r["luma"] < checks["min_luma"]
                                               or r["object_luma"] < checks["min_object_luma"]):
            reasons.append("underexposed")
        if r["area"] and r["depth_valid"] is None:
            reasons.append("no_paired_depth")
        elif r["area"] and (r["depth_valid"] == 0 or (depth_fraction is not None and r["depth_valid"] < depth_fraction)):
            reasons.append("too_little_object_depth")
        if not reasons:
            return r["id"], {"frame_id": r["id"], "checks": checks,
                             "measured": {"area_px": r["area"], "depth_m": round(r["depth_m"], 4),
                                          "physical_px_m2": round(r["physical"], 2), "edge_px": r["edge"],
                                          "luma": round(r["luma"], 1), "object_luma": round(r["object_luma"], 1),
                                          "depth_fraction": round(r["depth_valid"], 3)},
                             "skipped_counts": _reason_counts(skipped), "skipped": {str(k): v for k, v in list(skipped.items())[:500]}}
        skipped[r["id"]] = reasons
    counts = _reason_counts(skipped)
    text = "; ".join(f"{n} frame(s): {_ANCHOR_ADVICE[k]}" for k, n in sorted(counts.items(), key=lambda kv: -kv[1]))
    raise AnchorError(f"BundleSDF cannot start: none of the {len(rows)} usable frames shows the whole object "
                      f"well exposed and with depth ({text}). Record again with the whole object in view the "
                      "whole time, evenly lit, 25-40 cm from the phone.")


def prepare_route_input(job_dir: Path, destination: Path, cfg: dict | None = None) -> dict:
    """Write ONE upstream video (``<destination>/0/``) from the tracking stream, in time order.

    Images are hh/track/*.jpg with labels_track/ (the tracking grid). K is the working camera's
    K scaled to that grid exactly as the adapter maps working -> tracking pixels, then to
    max_side for inference; depth is re-registered into that grid by its own K. Tracking frames
    with unusable identity, no paired depth or no object pixels with depth are omitted and
    counted, as are the frames before the anchor (_anchor; AnchorError when there is none). No
    splitting at events or gaps: BundleTrack decides per frame (Frame.FAIL).
    """
    cfg = route_config(cfg)
    root, destination = Path(job_dir).resolve(), Path(destination).resolve()
    if not destination.is_relative_to(root):
        raise ValueError("BundleSDF input must stay inside the job")
    if destination.exists():
        raise ValueError("BundleSDF input destination must be fresh")
    masks = mask_directory(root)
    if masks is None or not (masks / "labels_track").is_dir():
        raise ValueError("BundleSDF requires a current immutable mask revision with labels_track/")
    camera = _read(root / "hh/camera.json")
    working = {k: camera[k] for k in ("width", "height", "K", "model")}
    PoseResult(backend_block("bundlesdf", UPSTREAM_COMMIT, {}), "m", "metric", working).validate()
    table = _read(root / "hh/frames.json")
    frames = sorted(table["frames"], key=lambda f: (float(f["t"]), int(f["id"])))
    grid = table.get("tracking") or {}
    track_size = (int(grid.get("width") or 0), int(grid.get("height") or 0))
    if min(track_size) < 1:
        raise ValueError("hh/frames.json has no tracking grid size")
    K_track = _pixel_centre_scale(working["K"], (working["width"], working["height"]), track_size)
    max_side = int(cfg["max_side"])
    if max_side < 2:
        raise ValueError("max_side must be >=2")
    scale = min(1., max_side / max(track_size))
    size = (max(1, round(track_size[0] * scale)), max(1, round(track_size[1] * scale)))
    K = _pixel_centre_scale(K_track, track_size, size)
    inference = {"width": size[0], "height": size[1], "K": K.reshape(-1).tolist(), "model": "PINHOLE"}
    report = _read(masks / "report.json")
    statuses = {int(f["id"]): f for f in report["frames"]}
    events_path = masks / "events.jsonl"
    events = ([json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
              if events_path.exists() else [])
    transitions = transition_policy.unverified_backend_events(table["frames"], report, events)
    fingerprints = {}

    def record(path):
        path = _inside(root, path)
        fingerprints[path.relative_to(root).as_posix()] = sha256(path)
    for path in [root / "hh/camera.json", root / "hh/frames.json", root / "hh/masks/current.json", masks / "report.json"]:
        record(path)
    if events_path.exists():
        record(events_path)
    seq = destination / "0"
    for folder in ["rgb", "depth", "masks", "occluders", "unavailable"]:
        (seq / folder).mkdir(parents=True)
    excluded, used, times = {}, [], []
    anchor_id, anchor = _anchor(root, frames, statuses, masks, size, inference, cfg)
    for f in frames:
        fid = int(f["id"])
        if f.get("use", {}).get("track") is not True:
            excluded[str(fid)] = "not_tracking_sample"
            continue
        depth = root / f"hh/depth/f_{fid:06d}.npz"
        if not _usable(statuses.get(fid, {})):
            excluded[str(fid)] = "identity_not_tracking"
            continue
        if fid < anchor_id:
            excluded[str(fid)] = "before_anchor_frame"
            continue
        if f.get("depth") is None or not depth.exists():
            excluded[str(fid)] = "no_paired_depth"
            continue
        rgb, lab = root / f"hh/track/f_{fid:06d}.jpg", masks / f"labels_track/f_{fid:06d}.png"
        for path in [rgb, lab, depth]:
            record(path)
        label = labels.load(lab)
        color = np.array(Image.open(rgb).convert("RGB"))
        if label.shape != track_size[::-1] or color.shape[:2] != track_size[::-1]:
            raise ValueError(f"frame {fid}: tracking RGB/labels must match the tracking grid {track_size}")
        if size != track_size:
            label = cv2.resize(label, size, interpolation=cv2.INTER_NEAREST_EXACT)
            color = cv2.resize(color, size, interpolation=cv2.INTER_AREA)
        mm = _depth_mm(depth, inference)
        if not np.any((label == labels.OBJECT) & (mm > 0)):
            excluded[str(fid)] = "no_valid_object_depth"
            continue
        if cfg["edge_cut_max_px"] is not None and _edge_pixels(label == labels.OBJECT) > cfg["edge_cut_max_px"]:
            excluded[str(fid)] = "object_cut_by_image_border"
            continue
        if used and fid <= used[-1]:
            raise ValueError("frame ids must increase with time: upstream orders the video by file name")
        name = f"f_{fid:06d}.png"
        Image.fromarray(color).save(seq / "rgb" / name)
        Image.fromarray(mm).save(seq / "depth" / name)
        labels.save_mask(seq / "masks" / name, label == labels.OBJECT)
        labels.save_mask(seq / "occluders" / name, label == labels.OCCLUDER)
        labels.save_mask(seq / "unavailable" / name,
                         (label == labels.OCCLUDER) | (label == labels.UNCERTAIN) | (mm == 0))
        used.append(fid)
        times.append(float(f["t"]))
    if len(used) < 2:
        raise ValueError("BundleSDF: fewer than two usable RGB-D frames of the object")
    if used[0] != anchor_id:  # _anchor applies every omission rule above; a mismatch is a bug
        raise RuntimeError(f"BundleSDF input starts at frame {used[0]}, not at the anchor frame {anchor_id}")
    np.savetxt(seq / "cam_K.txt", K)
    gaps = np.diff(times)
    track_ids = [int(f["id"]) for f in frames if f.get("use", {}).get("track") is True]
    omitted = {}
    for fid in track_ids:
        reason = excluded.get(str(fid))
        if reason:
            omitted[reason] = omitted.get(reason, 0) + 1
    duration = times[-1] - times[0]
    stream = {"tracking_frames": len(track_ids), "input_frames": len(used), "omitted": omitted,
              "duration_s": duration, "cadence_fps": (len(used) - 1) / duration if duration > 0 else None,
              "longest_gap_s": float(gaps.max()), "longest_gap_after": used[int(gaps.argmax())],
              "anchor_frame": anchor_id}
    # Ingest checked the recorded cadence; omitted frames (lost identity, mask edits, no depth)
    # can thin it below what frame-to-frame tracking needs, so check what is actually fed.
    if (stream["cadence_fps"] or 0) < settings.bundlesdf_min_fps:
        raise ValueError(f"only {len(used)} of {len(track_ids)} tracking frames have the object with depth "
                         f"({stream['cadence_fps'] or 0:.1f} fps over {duration:.1f} s); BundleSDF tracking needs "
                         f"at least {settings.bundlesdf_min_fps:g} fps. Omitted: {omitted}")
    options = {k: cfg[k] for k in ("refine_steps", "n_train_image", "n_rand", "chunk", "netchunk", "texture", "tex_res",
                                   "keyframe_min_rot", "online_down_scale", "depth_consistency")}
    manifest = dict(route="bundlesdf", intrinsics=inference,
                    track_intrinsics={"width": track_size[0], "height": track_size[1],
                                      "K": K_track.reshape(-1).tolist(), "model": "PINHOLE"},
                    working_intrinsics=working, components=[{"id": 0, "frame_ids": used, "tracklet_id": None}],
                    excluded=excluded, frame_ids=[int(f["id"]) for f in frames], mask_revision=masks.name,
                    input_fingerprint=fingerprints, transitions=transitions, stream=stream, options=options,
                    anchor=anchor)
    atomic_json(destination / "manifest.json", manifest)
    return manifest


def _texture_files(obj_path: Path) -> list[str]:
    """The OBJ's material libraries and the images they reference: plain names next to the OBJ."""
    def plain(name):
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"textured mesh references a non-local file: {name!r}")
        if not (obj_path.parent / name).is_file():
            raise ValueError(f"textured mesh file is missing: {name}")
        return name
    names = [plain(line.split(None, 1)[1].strip())
             for line in obj_path.read_text(encoding="utf-8", errors="replace").splitlines()
             if line.startswith("mtllib ")]
    for mtl in list(names):
        for line in (obj_path.parent / mtl).read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split()
            if parts and parts[0].lower().startswith("map_"):
                names.append(plain(parts[-1]))
    return list(dict.fromkeys(names))


def _rigid(T):
    T = np.asarray(T, float).reshape(4, 4)
    if (not np.isfinite(T).all() or np.max(np.abs(T[:3, :3].T @ T[:3, :3] - np.eye(3))) > 1e-3
            or np.linalg.det(T[:3, :3]) < .999 or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-10)):
        return None
    return orthonormalize(T)


DEPTH_REPORT, DEPTH_REJECTED = "scanforge_depth_filter.json", "scanforge_depth_rejected.npz"


def _depth_consistency(native_dir: Path, manifest: dict):
    """(report, {frame id: rejected (H, W) bool}) of the container's depth consistency filter.

    The report keeps the totals and the lowest per-frame kept fractions; status "off" when the run
    did not ask for the filter. A run that asked for it and wrote no report ran an image without
    the patch (fails: the result would silently be unfiltered)."""
    requested = (manifest.get("options") or {}).get("depth_consistency") is not None
    path = native_dir / DEPTH_REPORT
    if not path.exists():
        if requested:
            raise ValueError("BundleSDF ran without the depth consistency filter it was asked for: rebuild the "
                             "image (scripts/bundlesdf, docker build)")
        return {"status": "off"}, {}
    report = _read(path)
    if not requested:
        raise ValueError("BundleSDF filtered the depth although this run did not ask for it (environment leak?)")
    helper = SCRIPTS / "scanforge_route.py"
    expected = hashlib.sha256(helper.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")).hexdigest()
    if report.get("implementation_sha256") != expected:
        raise ValueError("BundleSDF ran a different depth consistency filter than this server's "
                         "scripts/bundlesdf/scanforge_route.py: rebuild the image")
    rejected = {}
    if report.get("status") == "applied":
        size = (manifest["intrinsics"]["height"], manifest["intrinsics"]["width"])
        known = set(manifest["components"][0]["frame_ids"])
        with np.load(native_dir / DEPTH_REJECTED, allow_pickle=False) as data:
            shape = tuple(int(x) for x in data["__shape__"])
            if shape != size:
                raise ValueError(f"depth consistency masks are {shape}, the video is {size}")
            for name in data.files:
                if name == "__shape__":
                    continue
                fid = int(name.removeprefix("f_"))
                if fid not in known:
                    raise ValueError(f"depth consistency mask for frame {fid}, which is not in the video")
                rejected[fid] = np.unpackbits(data[name], count=size[0] * size[1]).reshape(size).astype(bool)
    frames = report.pop("frames", [])
    report["frames_filtered"] = sum(1 for f in frames if "kept" in f)
    report["lowest_kept"] = sorted(({"frame": f["frame"], "kept": f["kept"]} for f in frames if "kept" in f),
                                   key=lambda f: f["kept"])[:5]
    return report, rejected


def convert_route_output(manifest: dict, output_dir: Path, cfg: dict | None = None,
                         input_dir: Path | None = None) -> PoseResult:
    """Native route result -> one metre component whose geometry is the textured OBJ.

    Only globally refined keyframes are valid poses: tracking poses are saved before global
    refinement moves keyframes and the mesh (upstream bundlesdf.py:771/889/927). Other tracked
    frames keep their online tracking pose as an invalid, provisional diagnostic. FAIL frames
    carry the logged reason and no pose. Hard failures: first frame failed, <2 refined frames,
    an untextured or empty mesh.

    Honest surface (surface_support.py): the product geometry is the textured mesh without the
    surface that no OBJECT-labelled depth of the input video supports (refined poses); the
    unclipped native mesh stays published as ``diagnostics["surface_support"]["unclipped"]``.
    input_dir: the upstream input written by prepare_route_input (default: next to output_dir).
    """
    output_dir = Path(output_dir)
    native = _read(output_dir / "result.json")
    if native["upstream_commit"] != UPSTREAM_COMMIT:
        raise ValueError("unexpected BundleSDF upstream revision")
    if native.get("units") != "m" or native.get("route") != "bundlesdf":
        raise ValueError("BundleSDF route results must be route-tagged and in metres")
    if [c["id"] for c in native["components"]] != [0] or [c["id"] for c in manifest["components"]] != [0]:
        raise ValueError("the BundleSDF route runs exactly one video")
    nc = native["components"][0]
    known = manifest["components"][0]["frame_ids"]
    if [f["id"] for f in nc["frames"]] != known:
        raise ValueError("native frames do not match the input video")
    if nc.get("first_frame_failed"):
        raise RuntimeError("BundleSDF could not initialise tracking on the first frame")
    result = PoseResult(backend_block("bundlesdf", UPSTREAM_COMMIT, route_config(cfg)), "m", "metric",
                        manifest["working_intrinsics"])
    frames = {fid: FramePose(fid, diagnostics={"reason": manifest["excluded"].get(str(fid), "not_in_video")})
              for fid in manifest["frame_ids"]}
    refined = tracked_ok = 0
    failed, run, longest_run = [], 0, 0
    for nf in nc["frames"]:
        fid = nf["id"]
        if nf.get("failed"):
            failed.append({"id": fid, "reason": nf.get("reason") or "Frame.FAIL"})
            frames[fid] = FramePose(fid, diagnostics={"reason": "tracking_failed", "detail": nf.get("reason")})
            run += 1
            longest_run = max(longest_run, run)
            continue
        run = 0
        tracked_ok += 1
        if nf.get("valid") is True:
            T = _rigid(nf["T_CO"])
            if T is None:
                raise ValueError(f"frame {fid}: invalid refined rigid pose")
            frames[fid] = FramePose(fid, 0, True, T, {"source": "global_refinement"})
            refined += 1
            continue
        T = _rigid(nf["tracking_T_CO"]) if nf.get("tracking_T_CO") is not None else None
        frames[fid] = FramePose(fid, 0 if T is not None else None, False, T,
                                {"reason": "tracking_pose_provisional" if T is not None else "no_tracking_pose",
                                 "source": "online_tracking"})
    if refined < 2:
        raise RuntimeError(f"BundleSDF globally refined only {refined} keyframe(s); at least 2 are required")
    obj = _inside(output_dir, nc["geometry"])
    texture = _texture_files(obj)
    if not any(Path(n).suffix.lower() == ".mtl" for n in texture) or len(texture) < 2:
        raise ValueError("BundleSDF route: the mesh has no texture (material + image)")
    import trimesh
    mesh = trimesh.load(obj, force="mesh", process=False)
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("empty BundleSDF mesh")
    if getattr(mesh.visual, "kind", None) != "texture":
        raise ValueError("BundleSDF route: the mesh did not load with its texture")
    dest = output_dir / "geometry"
    dest.mkdir(exist_ok=True)
    for name in [obj.name, *texture]:
        shutil.copyfile(obj.parent / name, dest / name)
    sequence = Path(input_dir if input_dir is not None else output_dir.parent / "input") / "0"
    if not (sequence / "depth").is_dir():
        raise ValueError(f"BundleSDF route input is missing ({sequence}); cannot check surface support")
    supported_name = f"{obj.stem}_supported.obj"
    if supported_name in texture:
        raise ValueError(f"textured mesh file name clash: {supported_name}")
    refined_poses = {fid: f.T_CO for fid, f in frames.items() if f.valid}
    depth_check, rejected = _depth_consistency(obj.parent, manifest)
    from .registration_check import registration_consistency
    registration = registration_consistency(dest / obj.name, sequence, refined_poses, manifest["intrinsics"]["K"])
    carve_cfg = route_config(cfg).get("silhouette_carve")
    remove, max_carved = None, .6
    if carve_cfg is None:
        carving = {"status": "off"}
    elif registration.get("status") != "consistent":
        # Views registered to another phase would carve true surface.
        carving = {"status": "skipped_registration_" + str(registration.get("status"))}
    else:
        from . import silhouette_carve
        tracked = {fid: f.T_CO for fid, f in frames.items() if f.T_CO is not None}
        remove, carving = silhouette_carve.carve(dest / obj.name, sequence, tracked, manifest["intrinsics"]["K"],
                                                 carve_cfg)
        max_carved = carving["params"]["max_removed_fraction"]
    support = surface_support.clip_unsupported(dest / obj.name, dest / supported_name, sequence, refined_poses,
                                               manifest["intrinsics"]["K"], rejected=rejected, remove_faces=remove,
                                               max_carved_fraction=max_carved)
    if remove is not None:  # the clip decides against the support-clipped product (surface_support)
        carving.update(support.pop("carve", {}))
    support["unclipped"] = f"geometry/{obj.name}"
    geometry_file = f"geometry/{supported_name}" if support["status"] == "applied" else f"geometry/{obj.name}"
    n_input = len(known)
    coverage = {"input_frames": n_input, "refined_keyframes": refined, "tracked_frames": tracked_ok,
                "failed_frames": len(failed), "refined_fraction": refined / n_input,
                "tracked_fraction": tracked_ok / n_input, "longest_fail_run": longest_run}
    events = [e for e in manifest.get("transitions", []) if all(i in frames for i in e.get("frame_range", []))]
    comp = Component(0, units="m", scale={"status": "metric", "provisional_meters_per_unit": 1., "uncertainty": None},
                     geometry={"file": geometry_file, "units": "m"},
                     points=support.get("vertices_kept", len(mesh.vertices)),
                     diagnostics={"scale_source": "metric_depth", "export_scale_status": "depth_metric",
                                  "validation_status": "none", "route": "bundlesdf",
                                  "inference_intrinsics": manifest["intrinsics"],
                                  "track_intrinsics": manifest.get("track_intrinsics"),
                                  "texture_files": [f"geometry/{n}" for n in texture],
                                  "coverage": coverage, "stream": manifest.get("stream", {}), "failed_frames": failed,
                                  "surface_support": support, "registration": registration,
                                  "depth_consistency": depth_check, "silhouette_carve": carving,
                                  "anchor": manifest.get("anchor"),
                                  "settings": nc.get("settings", {}), "deviations": native.get("deviations", []),
                                  "note": "Depth-derived metre gauge (device depth); not E3-calibrated.",
                                  "transitions": {"events": events, "verified_connections": [], "splits": []}})
    result.components.append(comp)
    result.frames = [frames[fid] for fid in manifest["frame_ids"]]
    result.recount()
    result.validate()
    return result


def route_artifacts(result: PoseResult, output_dir: Path) -> dict:
    comp = result.component(0)
    names = [comp.geometry["file"], *comp.diagnostics["texture_files"]]
    unclipped = (comp.diagnostics.get("surface_support") or {}).get("unclipped")
    if unclipped and unclipped not in names:
        names.append(unclipped)
    artifacts = {name: Path(output_dir) / name for name in names}
    artifacts["native_result.json"] = Path(output_dir) / "result.json"
    return artifacts


def publish_route_result(job_dir, manifest, output_dir, result):
    root = Path(job_dir)
    for name, digest in manifest["input_fingerprint"].items():
        if sha256(_inside(root, name)) != digest:
            raise RuntimeError("BundleSDF inputs changed while running; refusing stale publication")
    return write_revision(result, root / "poses", input_fingerprint=manifest["input_fingerprint"],
                          model_revisions={"bundlesdf": UPSTREAM_COMMIT, "route": "bundlesdf",
                                           "environment": result.backend["config"].get("environment", {})},
                          code_version=_code_hash(), artifacts=route_artifacts(result, output_dir))


def image_id(cfg: dict | None = None) -> str:
    """The Docker image ID (cheap, no GPU): part of the route stage's resume fingerprint."""
    cfg = route_config(cfg)
    if cfg.get("runtime", "docker") != "docker":
        return f"{cfg['runtime']}:{cfg.get('upstream', '')}"
    try:
        p = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", cfg["image"]],
                           capture_output=True, text=True, timeout=60, check=True)
        return p.stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"unavailable: {type(e).__name__}"


_PROCESS = re.compile(r"process frame (f_\d+)")
_TRAIN = re.compile(r"train progress (\d+)/(\d+)")
_TEXTURE = re.compile(r"project train_images (\d+)/(\d+)")
_GLOBAL = "Start training"  # printed by run_global_nerf only
# scripts/bundlesdf/scanforge_route.py: printed (flushed) before each phase's setup.
PHASE_MARKER = "SCANFORGE_PHASE"


# runner.py watchdog markers (printed by the runner, also in its final error message).
WORKER_DIED = "SCANFORGE_WORKER_DIED"
STALLED = "SCANFORGE_STALLED"


def _remove_container(cfg, name):
    if cfg.get("runtime", "docker") != "docker":
        return
    try:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        pass


def run_route(job_dir: Path, cfg: dict | None = None, *, progress=None, cancel=None) -> PoseResult:
    """probe -> prepare -> run -> convert -> publish; the caller selects the revision."""
    from ...pipeline.tools import Cancelled, ToolError, run as run_tool
    cfg = route_config(cfg)
    report = probe_environment(cfg)
    if not report["ok"]:
        raise EnvironmentBlocked(report["status"])
    cfg["environment"] = report["environment"]
    base = Path(job_dir).resolve() / "hh/bundlesdf_work"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="route-", dir=base))
    say = progress or (lambda fraction, text="": None)
    say(.02, "Preparing the RGB-D video for BundleSDF")
    manifest = prepare_route_input(job_dir, work / "input", cfg)
    order = {f"f_{fid:06d}": i for i, fid in enumerate(manifest["components"][0]["frame_ids"])}
    n = len(order)

    refining = []

    def on_line(line):
        m = _PROCESS.search(line)
        if m and m.group(1) in order:
            say(.05 + .55 * (order[m.group(1)] + 1) / n, f"Tracking frame {order[m.group(1)] + 1}/{n}")
            return
        if line.strip() in (_GLOBAL, f"{PHASE_MARKER} global_refinement"):  # online SDF logs "train progress" too
            refining.append(True)
        m = _TRAIN.search(line) if refining else None
        if m:
            say(.6 + .3 * int(m.group(1)) / max(1, int(m.group(2))), "Refining the object globally")
            return
        m = _TEXTURE.search(line)
        if m:
            say(.9 + .08 * int(m.group(1)) / max(1, int(m.group(2))), "Texturing the surface")
    name = "scanforge-bundlesdf-" + uuid.uuid4().hex
    run_path = "/job" if cfg.get("runtime", "docker") == "docker" else _wsl_path(work, cfg)
    cmd = _with_env(_command(cfg, ["--work", run_path], work=work, name=name), cfg, container_env(cfg))
    started = time.monotonic()
    died, stalled = [], []

    def watch_line(line):
        if STALLED in line:
            stalled.append(line.strip())
        elif WORKER_DIED in line:
            died.append(line.strip())
        on_line(line)
    try:
        run_tool(cmd, work / "run.log", cancel=cancel, on_line=watch_line, timeout=float(cfg["timeout_s"]))
    except BaseException as e:
        # Cancel, timeout, a failed run or an error in a callback: killing (or abandoning) the
        # docker CLI does not stop the container, which would keep the GPU busy.
        _remove_container(cfg, name)
        if not isinstance(e, (ToolError, OSError)):
            raise  # Cancelled included
        if stalled:
            raise RouteStalled(f"BundleSDF made no progress for {cfg['stall_timeout_s']} s (no output) and "
                               f"was stopped; see {work / 'run.log'}") from e
        if died:
            raise WorkerDied(f"a BundleSDF worker died without a traceback (most likely out of GPU memory); "
                             f"see {work / 'run.log'}") from e
        if time.monotonic() - started >= float(cfg["timeout_s"]):
            raise RuntimeError(f"BundleSDF timed out after {cfg['timeout_s']} s; see {work / 'run.log'}") from e
        raise RuntimeError(f"BundleSDF failed: {e}; see {work / 'run.log'}") from e
    say(.98, "Publishing the textured model")
    result = convert_route_output(manifest, work / "output", cfg, input_dir=work / "input")
    publish_route_result(job_dir, manifest, work / "output", result)
    return result
