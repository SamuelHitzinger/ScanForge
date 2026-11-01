"""BundleSDF route adapter (docs/BUNDLESDF-ROUTE.md): one dense RGB-D video, upstream FAIL
semantics, the textured neural-SDF mesh is the product.

``run_route(job_dir, cfg, progress=, cancel=)`` probes the environment, writes the upstream
video (prepare_route_input), runs the container, converts (convert_route_output) and
publishes ``poses/bundlesdf/<revision>/`` with the OBJ, its MTL and texture image under their
original names. The caller selects the revision. poses/bundlesdf.py remains the classic
route's sparse pose contender; this module reuses its environment/probe/depth helpers.
"""
from __future__ import annotations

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
from .bundlesdf import (DEFAULT_IMAGE, UPSTREAM_COMMIT, EnvironmentBlocked, _code_hash, _command,
                        _depth_mm, _inside, _read, _usable, _wsl_path, probe_environment)
from . import surface_support
from .contract import Component, FramePose, PoseResult, backend_block, orthonormalize, write_revision

__all__ = ["EnvironmentBlocked", "ROUTE_DEFAULTS", "route_config", "prepare_route_input",
           "convert_route_output", "publish_route_result", "run_route", "image_id"]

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
    # Start the video at the first frame that shows the whole object (not cut by the border, at
    # least this fraction of the median object area): upstream fixes the object frame and its
    # first model on frame 0. Leading frames only, so no gap opens inside the video. Both real
    # recordings began on a bad anchor (duck: a sliver of hat at the border; second recording:
    # an underexposed, border-cut frame 0, after which every pose was off by ~0.1-0.2 m).
    "lead_min_area_fraction": .7,
    # Runs of the whole route when the registration check finds the result inconsistent; the most
    # consistent attempt is kept (bundlesdf_stage.py). Each extra attempt costs a full run.
    "attempts": 2,
}
EDGE_BAND_PX = 3
_NULLABLE = ("n_rand", "chunk", "netchunk", "keyframe_min_rot", "online_down_scale", "edge_cut_max_px",
             "lead_min_area_fraction")


class WorkerDied(RuntimeError):
    """A BundleSDF worker died without a traceback (runner watchdog); usually GPU memory."""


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


def _lead_start(frames, statuses, masks, size, cfg):
    """Id of the first usable frame whose object is not cut by the border and covers at least
    ``lead_min_area_fraction`` of the median object area of usable frames (None: no such frame)."""
    rows = []
    for f in frames:
        fid = int(f["id"])
        if f.get("use", {}).get("track") is not True or not _usable(statuses.get(fid, {})):
            continue
        path = masks / f"labels_track/f_{fid:06d}.png"
        if not path.exists():
            continue
        label = labels.load(path)
        if label.shape[::-1] != tuple(size):
            label = cv2.resize(label, size, interpolation=cv2.INTER_NEAREST_EXACT)
        obj = label == labels.OBJECT
        rows.append((fid, int(obj.sum()), _edge_pixels(obj)))
    if not rows:
        return None
    floor = cfg["lead_min_area_fraction"] * float(np.median([r[1] for r in rows]))
    limit = cfg["edge_cut_max_px"] if cfg["edge_cut_max_px"] is not None else 20
    return next((fid for fid, area, edge in rows if area >= floor and edge <= limit), None)


def prepare_route_input(job_dir: Path, destination: Path, cfg: dict | None = None) -> dict:
    """Write ONE upstream video (``<destination>/0/``) from the tracking stream, in time order.

    Images are hh/track/*.jpg with labels_track/ (the tracking grid). K is the working camera's
    K scaled to that grid exactly as the adapter maps working -> tracking pixels, then to
    max_side for inference; depth is re-registered into that grid by its own K. Tracking frames
    with unusable identity, no paired depth or no object pixels with depth are omitted and
    counted. No splitting at events or gaps: BundleTrack decides per frame (Frame.FAIL).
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
    lead_start = _lead_start(frames, statuses, masks, size, cfg) if cfg["lead_min_area_fraction"] is not None else None
    for f in frames:
        fid = int(f["id"])
        if f.get("use", {}).get("track") is not True:
            excluded[str(fid)] = "not_tracking_sample"
            continue
        depth = root / f"hh/depth/f_{fid:06d}.npz"
        if not _usable(statuses.get(fid, {})):
            excluded[str(fid)] = "identity_not_tracking"
            continue
        if lead_start is not None and fid < lead_start:
            excluded[str(fid)] = "before_first_whole_view"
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
              "longest_gap_s": float(gaps.max()), "longest_gap_after": used[int(gaps.argmax())]}
    # Ingest checked the recorded cadence; omitted frames (lost identity, mask edits, no depth)
    # can thin it below what frame-to-frame tracking needs, so check what is actually fed.
    if (stream["cadence_fps"] or 0) < settings.bundlesdf_min_fps:
        raise ValueError(f"only {len(used)} of {len(track_ids)} tracking frames have the object with depth "
                         f"({stream['cadence_fps'] or 0:.1f} fps over {duration:.1f} s); BundleSDF tracking needs "
                         f"at least {settings.bundlesdf_min_fps:g} fps. Omitted: {omitted}")
    options = {k: cfg[k] for k in ("refine_steps", "n_train_image", "n_rand", "chunk", "netchunk", "texture", "tex_res",
                                   "keyframe_min_rot", "online_down_scale")}
    manifest = dict(route="bundlesdf", intrinsics=inference,
                    track_intrinsics={"width": track_size[0], "height": track_size[1],
                                      "K": K_track.reshape(-1).tolist(), "model": "PINHOLE"},
                    working_intrinsics=working, components=[{"id": 0, "frame_ids": used, "tracklet_id": None}],
                    excluded=excluded, frame_ids=[int(f["id"]) for f in frames], mask_revision=masks.name,
                    input_fingerprint=fingerprints, transitions=transitions, stream=stream, options=options)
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
    support = surface_support.clip_unsupported(dest / obj.name, dest / supported_name, sequence, refined_poses,
                                               manifest["intrinsics"]["K"])
    support["unclipped"] = f"geometry/{obj.name}"
    from .registration_check import registration_consistency
    registration = registration_consistency(dest / obj.name, sequence, refined_poses, manifest["intrinsics"]["K"])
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
    cmd = _command(cfg, ["--work", run_path], work=work, name=name)
    started = time.monotonic()
    died = []

    def watch_line(line):
        if "SCANFORGE_WORKER_DIED" in line:
            died.append(line.strip())
        on_line(line)
    try:
        run_tool(cmd, work / "run.log", cancel=cancel, on_line=watch_line, timeout=float(cfg["timeout_s"]))
    except (Cancelled, ToolError, OSError) as e:
        if cfg.get("runtime", "docker") == "docker":
            try:  # killing the docker CLI does not stop the container
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)
            except (OSError, subprocess.SubprocessError):
                pass
        if isinstance(e, Cancelled):
            raise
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
