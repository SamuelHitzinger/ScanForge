"""Isolated BundleSDF adapter. See scripts/bundlesdf/README.md for environment status.

Only current, immutable mask revisions are accepted. BundleSDF's depth-derived metre
gauge is provisional: backend metric status NEVER certifies calibrated export scale.
Unverified identity/transition boundaries split runs; no cross-run joins are invented.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import labels, provenance, transitions as transition_policy
from ..provenance import atomic_json, mask_directory, sha256, tracked
from .contract import (Component, FramePose, PoseResult, backend_block,
                       change_gauge, config_hash, orthonormalize,
                       write_revision)

UPSTREAM_COMMIT = "ffa67d425240b5b76d2e387a7dd3d3735a7cf1a1"
SCRIPTS = Path(__file__).resolve().parents[3] / "scripts/bundlesdf"
DEFAULT_IMAGE = "scanforge-bundlesdf:sm120"


class EnvironmentBlocked(RuntimeError):
    pass


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _inside(root, path):
    root = Path(root).resolve()
    dest = (root / path).resolve()
    if not dest.is_relative_to(root):
        raise ValueError(f"path escapes {root}: {path}")
    return dest


def _usable(frame):
    # The shared owner currently exports this from masks; accept the planned
    # labels alias when it lands. Never duplicate the identity/review gate here.
    gate = getattr(labels, "reconstruction_usable", None)
    if gate is None:
        from ..masks import reconstruction_usable as gate
    return bool(gate(frame))


def _depth_mm(path, camera):
    with np.load(path, allow_pickle=False) as data:
        z = np.asarray(data["depth"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool)
        Kd = np.asarray(data["K"], dtype=float).reshape(3, 3)
        if z.ndim != 2 or valid.shape != z.shape or not np.isfinite(Kd).all():
            raise ValueError(f"invalid registered z-depth: {path}")
        valid &= np.isfinite(z) & (z > 0)
        z = np.where(valid, z, 0)
        if np.any(z > 65.535):
            raise ValueError(f"depth exceeds uint16 millimetres: {path}")
        # Both grids are registered to the same RGB camera. Map pixel centres by
        # their actual calibrated K, never interpolate depths across boundaries.
        K = np.array(camera["K"]).reshape(3, 3)
        h, w = camera["height"], camera["width"]
        y, x = np.indices((h, w), dtype=np.float64)
        q = Kd @ np.linalg.inv(K) @ np.stack([x.ravel(), y.ravel(), np.ones(h*w)])
        mx = (q[0] / q[2]).reshape(h, w).astype(np.float32)
        my = (q[1] / q[2]).reshape(h, w).astype(np.float32)
        z = cv2.remap(z, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return np.rint(z * 1000).astype(np.uint16)


def prepare_input(job_dir: Path, destination: Path, cfg: dict | None = None) -> dict:
    """Write custom-data component directories and a hashed input manifest.

    Depth is paired/registered by ingest already. Missing depth excludes a frame;
    explicit unavailable masks include occluder, uncertain and invalid-depth pixels.
    RGB remains original colour. Default max_side=640 bounds the contender's memory.
    """
    cfg = dict(cfg or {})
    root, destination = Path(job_dir).resolve(), Path(destination).resolve()
    if not destination.is_relative_to(root):
        raise ValueError("BundleSDF input must stay inside the job")
    if destination.exists():
        raise ValueError("BundleSDF input destination must be fresh")
    masks = mask_directory(root)
    if masks is None or not masks.is_dir():
        raise ValueError("BundleSDF requires a current immutable mask revision")
    camera = _read(root / "hh/camera.json")
    camera = {k: camera[k] for k in ("width", "height", "K", "model")}
    working_camera = dict(camera)
    PoseResult(backend_block("bundlesdf", UPSTREAM_COMMIT, {}), "m", "metric", camera).validate()
    original_shape = (camera["height"], camera["width"])
    max_side = int(cfg.get("max_side", 640))
    if max_side < 2:
        raise ValueError("max_side must be >=2")
    scale = min(1., max_side / max(original_shape))
    if scale < 1:
        h, w = original_shape
        camera["height"], camera["width"] = max(1, round(h*scale)), max(1, round(w*scale))
        sx, sy = camera["width"]/w, camera["height"]/h
        K = np.array(camera["K"], float).reshape(3, 3)
        camera["K"] = (np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]]) @ K).reshape(-1).tolist()
    frames = _read(root / "hh/frames.json")["frames"]
    report = _read(masks / "report.json")
    statuses = {int(f["id"]): f for f in report["frames"]}
    events_path = masks / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()] if events_path.exists() else []
    # No explicit cross-boundary BundleSDF tracking check is implemented: shared
    # detector events always get separate backend invocations/object gauges.
    transitions = transition_policy.unverified_backend_events(frames, report, events)
    boundaries = {e['cut_after'] for e in transitions}
    fingerprints = {}
    def record(path):
        path = _inside(root, path)
        fingerprints[path.relative_to(root).as_posix()] = sha256(path)
    for path in [root / "hh/camera.json", root / "hh/frames.json", root / "hh/masks/current.json", masks / "report.json"]:
        record(path)
    if events_path.exists():
        record(events_path)
    destination.mkdir(parents=True)
    components, excluded = [], {}
    previous, previous_t, previous_tracklet = None, None, None
    for f in sorted(frames, key=lambda f: f["id"]):
        fid = int(f["id"])
        if f.get('use', {}).get('track') is False:
            excluded[str(fid)] = 'not_tracking_sample'
            continue
        status = statuses.get(fid, {})
        depth = root / f"hh/depth/f_{fid:06d}.npz"
        reason = None
        if not _usable(status):
            reason = "identity_not_tracking"
        elif any(e['exclude_range'] and e['exclude_range'][0] <= fid <= e['exclude_range'][1] for e in transitions):
            reason = "unverified_transition"
        elif not f.get("use", {}).get("pose", False):
            reason = "not_pose_keyframe"
        elif f.get("depth") is None or not depth.exists():
            reason = "no_paired_depth"
        if reason:
            excluded[str(fid)] = reason
            if reason != "not_pose_keyframe":
                previous = None
            continue
        rgb = root / f"images/f_{fid:06d}.jpg"
        lab = masks / f"labels/f_{fid:06d}.png"
        for path in [rgb, lab, depth]:
            record(path)
        label = labels.load(lab)
        color = np.array(Image.open(rgb).convert("RGB"))
        if label.shape != original_shape or color.shape[:2] != original_shape:
            raise ValueError(f"frame {fid}: RGB/labels must match the common camera")
        shape = (camera["width"], camera["height"])
        if label.shape != (shape[1], shape[0]):
            label = cv2.resize(label, shape, interpolation=cv2.INTER_NEAREST_EXACT)
            color = cv2.resize(color, shape, interpolation=cv2.INTER_AREA)
        mm = _depth_mm(depth, camera)
        if not np.any((label == labels.OBJECT) & (mm > 0)):
            excluded[str(fid)] = "no_valid_object_depth"
            previous = None
            continue
        t = float(f["t"])
        tracklet = status.get("tracklet_id")
        split = (previous is None or tracklet != previous_tracklet
                 or t - previous_t > float(cfg.get("max_gap_s", .5))
                 or any(previous <= b < fid for b in boundaries))
        if split:
            components.append({"id": len(components), "frame_ids": [], "tracklet_id": tracklet})
        component = components[-1]
        component["frame_ids"].append(fid)
        seq = destination / str(component["id"])
        for folder in ["rgb", "depth", "masks", "occluders", "unavailable"]:
            (seq / folder).mkdir(parents=True, exist_ok=True)
        name = f"f_{fid:06d}.png"
        Image.fromarray(color).save(seq / "rgb" / name)
        Image.fromarray(mm).save(seq / "depth" / name)
        labels.save_mask(seq / "masks" / name, label == labels.OBJECT)
        labels.save_mask(seq / "occluders" / name, label == labels.OCCLUDER)
        labels.save_mask(seq / "unavailable" / name, (label == labels.OCCLUDER) | (label == labels.UNCERTAIN) | (mm == 0))
        np.savetxt(seq / "cam_K.txt", np.array(camera["K"]).reshape(3, 3))
        previous, previous_t, previous_tracklet = fid, t, tracklet
    manifest = dict(intrinsics=camera, working_intrinsics=working_camera, components=components, excluded=excluded,
                    frame_ids=[int(f["id"]) for f in frames], mask_revision=masks.name,
                    input_fingerprint=fingerprints, transitions=transitions)
    atomic_json(destination / "manifest.json", manifest)
    return manifest


def convert_output(manifest: dict, output_dir: Path, cfg: dict) -> PoseResult:
    """Convert runner result.json and SDF geometry into one consistent metre gauge.

    Only globally refined keyframes are validated: upstream's saved tracking poses
    can be stale after BA/refinement. Unrefined frames remain explicitly invalid.
    """
    output_dir = Path(output_dir)
    native = _read(output_dir / "result.json")
    if native["upstream_commit"] != UPSTREAM_COMMIT:
        raise ValueError("unexpected BundleSDF upstream revision")
    factor = {"m": 1., "mm": .001}.get(native["units"])
    if factor is None:
        raise ValueError("native BundleSDF units must be m or mm")
    # Resizing changes inference K, never the rigid object-to-camera transform.
    # Dense and all other consumers use the original common working camera.
    result = PoseResult(backend_block("bundlesdf", UPSTREAM_COMMIT, cfg), "m", "metric",
                        manifest.get('working_intrinsics', manifest['intrinsics']))
    known = {c["id"]: set(c["frame_ids"]) for c in manifest["components"]}
    frames = {fid: FramePose(fid, diagnostics={"reason": manifest["excluded"].get(str(fid), "no_refined_pose")}) for fid in manifest["frame_ids"]}
    seen = set()
    for nc in native["components"]:
        cid = nc["id"]
        if cid not in known or cid in seen:
            raise ValueError("unexpected/duplicate native component")
        seen.add(cid)
        scale = {"status": "metric" if factor == 1 else "similarity", "provisional_meters_per_unit": factor, "uncertainty": None}
        comp = Component(cid, units="m" if factor == 1 else "model", scale=scale,
                         diagnostics={"scale_source": "metric_depth", "export_scale_status": "unscaled", "validation_status": "none",
                                      "inference_intrinsics": manifest['intrinsics'],
                                      "note": "Depth-derived metre gauge; device/format/distance calibration must be checked by the scale stage.",
                                      "transitions": {"events": list(manifest.get("transitions", [])), "verified_connections": [], "splits": []}})
        result.components.append(comp)
        frame_seen = set()
        for nf in nc["frames"]:
            fid = nf["id"]
            if fid not in known[cid] or fid in frame_seen:
                raise ValueError("unexpected/duplicate native frame")
            frame_seen.add(fid)
            if nf.get("valid") is not True:
                frames[fid].diagnostics = {"reason": nf.get("reason", "native_invalid")}
                continue
            T = np.asarray(nf["T_CO"], float).reshape(4, 4)
            # Only repair floating-point orthogonality drift, never invalid fits.
            if not np.isfinite(T).all() or np.max(np.abs(T[:3,:3].T @ T[:3,:3] - np.eye(3))) > 1e-3 or np.linalg.det(T[:3,:3]) < .999 or not np.allclose(T[3], [0,0,0,1], atol=1e-10):
                raise ValueError(f"frame {fid}: invalid native rigid pose")
            T = orthonormalize(T)
            frames[fid] = FramePose(fid, cid, True, T, {"source": "global_refinement", **nf.get("diagnostics", {})})
        result.frames = list(frames.values())
        result.recount()
        geometry = nc.get("geometry")
        if geometry is None:
            raise ValueError(f"component {cid}: missing SDF geometry")
        import trimesh
        mesh = trimesh.load(_inside(output_dir, geometry), force="mesh", process=False)
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            raise ValueError("empty SDF mesh")
        if factor != 1:
            result, vertices = change_gauge(result, cid, np.asarray(mesh.vertices), scale=factor, units="m")
            mesh.vertices = vertices
            comp = result.component(cid)
            frames = {f.id: f for f in result.frames}
        comp.scale["status"] = "metric"
        comp.units = "m"
        comp.scale["provisional_meters_per_unit"] = 1.
        dest = output_dir / f"geometry/component_{cid}.ply"
        dest.parent.mkdir(exist_ok=True)
        mesh.export(dest)
        comp.geometry = {"file": dest.relative_to(output_dir).as_posix(), "units": "m"}
        comp.points = len(mesh.vertices)
    result.frames = list(frames.values())
    result.recount()
    # Record only splits whose endpoints actually registered in separate gauges.
    valid_components = [c for c in result.components if result.component_frames(c.id)]
    for a, b in zip(valid_components, valid_components[1:]):
        split = {"frames": [result.component_frames(a.id)[-1].id, result.component_frames(b.id)[0].id], "reason": "unverified transition / identity or depth gap"}
        for c in [a, b]:
            c.diagnostics["transitions"]["splits"].append(split)
    result.validate()
    return result


# The BundleSDF implementation: both adapters' import closures plus the container scripts.
CODE_ROOTS = ('scanforge_server.handheld.poses.bundlesdf', 'scanforge_server.handheld.poses.bundlesdf_route')


def implementation_files():
    # Evidence snapshots (probe/metrics JSON) are not implementation inputs.
    return provenance.script_files(SCRIPTS)


def _code_hash():
    return config_hash({'server': provenance.stage_code_version(CODE_ROOTS),
        'scripts': {p.relative_to(SCRIPTS).as_posix(): sha256(p) for p in implementation_files()}})


def publish_result(job_dir, manifest, output_dir, result):
    root = Path(job_dir)
    for name, digest in manifest["input_fingerprint"].items():
        if sha256(_inside(root, name)) != digest:
            raise RuntimeError("BundleSDF inputs changed while running; refusing stale publication")
    artifacts = {c.geometry["file"]: Path(output_dir) / c.geometry["file"] for c in result.components if c.geometry}
    artifacts["native_result.json"] = Path(output_dir) / "result.json"
    return write_revision(result, root / "poses", input_fingerprint=manifest["input_fingerprint"],
                          model_revisions={"bundlesdf": UPSTREAM_COMMIT, "environment": result.backend["config"].get("environment", {})},
                          code_version=_code_hash(), artifacts=artifacts)


def _wsl_path(path, cfg):
    p = subprocess.run(["wsl", "-d", cfg.get("distro", "Ubuntu"), "--", "wslpath", "-a", str(Path(path).resolve())], capture_output=True, text=True, timeout=30, check=True)
    return p.stdout.strip()


def _command(cfg, args, *, work=None, name=None):
    runtime = cfg.get("runtime", "docker")
    if runtime == "docker":
        cmd = ["docker", "run", "--rm", "--pull=never", "--gpus", "all", "--shm-size=4g", "--network=none"]
        if name:
            cmd += ["--name", name]
        cmd += ["--mount", f"type=bind,source={SCRIPTS},target=/scanforge,readonly"]
        if work:
            cmd += ["--mount", f"type=bind,source={Path(work).resolve()},target=/job"]
        return cmd + [cfg.get("image", DEFAULT_IMAGE), "python", "/scanforge/runner.py", *args]
    if runtime == "wsl":
        python = cfg.get("python", "/home/samue/scanforge-bundlesdf/env/bin/python")
        if not python.startswith("/"):
            raise ValueError("WSL python must be an absolute Linux path")
        limit = cfg.get("probe_timeout_s", 120) if "--probe" in args else cfg.get("timeout_s", 7200)
        return ["wsl", "-d", cfg.get("distro", "Ubuntu"), "--", "timeout", "--kill-after=10s", str(float(limit)),
                python, _wsl_path(SCRIPTS / "runner.py", cfg), "--upstream", cfg.get("upstream", "/home/samue/scanforge-bundlesdf/BundleSDF"), *args]
    raise ValueError("runtime must be docker or wsl")


def probe_environment(cfg: dict | None = None) -> dict:
    """Check actual CUDA kernels, extension imports, patch and weights; never infer readiness."""
    cfg = dict(cfg or {})
    name = "scanforge-bundlesdf-probe-" + uuid.uuid4().hex
    try:
        p = subprocess.run(_command(cfg, ["--probe"], name=name), capture_output=True, text=True, timeout=float(cfg.get("probe_timeout_s", 120)), check=True)
        line = next(line for line in reversed(p.stdout.splitlines()) if line.startswith("SCANFORGE_PROBE="))
        report = json.loads(line.split("=", 1)[1])
        if not isinstance(report, dict):
            raise ValueError("probe returned an invalid result object")
        if report.get("ok") is not True:
            raise RuntimeError(report.get("reason", "probe failed"))
        if cfg.get("runtime", "docker") == "docker":
            inspected = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", cfg.get("image", DEFAULT_IMAGE)],
                                       capture_output=True, text=True, timeout=30, check=True)
            report["image_id"] = inspected.stdout.strip()
        return {"ok": True, "status": "ok", "environment": report}
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, StopIteration) as e:
        if isinstance(e, subprocess.TimeoutExpired) and cfg.get("runtime", "docker") == "docker":
            try:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)
            except (OSError, subprocess.SubprocessError):
                pass
        detail = (getattr(e, "stderr", None) or str(e) or "probe emitted no structured result").strip()[-3000:]
        if isinstance(detail, bytes):
            detail = detail.decode("utf-8", errors="replace")
        stdout = getattr(e, "stdout", None) or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        for line in reversed(stdout.splitlines()):
            if line.startswith("SCANFORGE_PROBE="):
                try:
                    native = json.loads(line.split("=", 1)[1])
                    if isinstance(native, dict) and native.get("reason"):
                        detail = str(native["reason"]) + "; native exit: " + detail
                except ValueError:
                    pass
                break
        return {"ok": False, "status": "not evaluated — environment blocked: " + detail}


@tracked(inputs=["hh/frames.json", "hh/camera.json", "hh/depth", "images", "hh/masks/current.json", "hh/masks/*/report.json", "hh/masks/*/labels", "hh/masks/*/events.jsonl"], model_revisions={"bundlesdf": UPSTREAM_COMMIT})
def run_bundlesdf(job_dir: Path, cfg: dict | None = None) -> PoseResult:
    """Run an isolated environment, publish poses/bundlesdf/<revision>, return PoseResult.

    The stage caller owns its Context/provenance record; this function publishes
    the pose revision provenance itself. Config: runtime, image OR distro/python/
    upstream; max_side=640, max_gap_s=.5, timeout_s=7200, probe_timeout_s=120.
    """
    cfg = dict(cfg or {})
    report = probe_environment(cfg)
    if not report["ok"]:
        raise EnvironmentBlocked(report["status"])
    cfg["environment"] = report["environment"]
    base = Path(job_dir).resolve() / "hh/bundlesdf_work"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    manifest = prepare_input(job_dir, work / "input", cfg)
    if not manifest["components"]:
        raise ValueError("BundleSDF: no reconstruction-usable RGB-D frames")
    container_name = "scanforge-bundlesdf-" + uuid.uuid4().hex
    run_path = "/job" if cfg.get("runtime", "docker") == "docker" else _wsl_path(work, cfg)
    cmd = _command(cfg, ["--work", run_path], work=work, name=container_name)
    try:
        with (work / "run.log").open("w", encoding="utf-8") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=float(cfg.get("timeout_s", 7200)), check=True)
    except subprocess.TimeoutExpired as e:
        if cfg.get("runtime", "docker") == "docker":
            subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, timeout=30)
        raise RuntimeError(f"BundleSDF timed out; see {work / 'run.log'}") from e
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError(f"BundleSDF failed; see {work / 'run.log'}: {e}") from e
    result = convert_output(manifest, work / "output", cfg)
    publish_result(job_dir, manifest, work / "output", result)
    return result
