"""Stage 1: immutable recording -> common-camera handheld observations.

RGB is streamed twice (analysis, then selected output), never spooled at full
resolution. hh/ingest.json records a conservative uncompressed storage estimate,
actual published bytes, recording hashes, verification and budget decisions.
All files are individually atomically replaced; stages/ingest.done is the
transaction commit marker, owned by the runner (or by this standalone entry).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from ..config import settings
from scanforge_server.tools import ToolError, ordered_map
from . import quality
from . import adapter as a
from .bundle import Bundle, BundleError, extract_zip, find_root
from .capture_calibration import CalibrationResolver
from .provenance import StageProvenance, atomic_json, declare, sha256, tracked
from .source_catalog import build_catalog, INGEST_CONTRACT

def writers(pixels: int, budget: float = 3e9) -> int:
    """Frames rectified and written at once: up to 6, fewer for large frames. A frame in flight holds its decoded
    image, its remap grids and their float64 intermediates, ~120 bytes per working pixel (0.3 GB at 1920 x 1440,
    1.5 GB at 4032 x 3024)."""
    return max(1, min(6, (os.cpu_count() or 2) - 1, int(budget // (120 * pixels))))

# The settings ingest (and adapter, its frame selection) reads. Only these enter its
# fingerprint, so a new hh_ setting of a later stage does not rerun ingest; a test audits it.
SETTINGS = (
    "hh_max_track_frames",
    "hh_track_hard_cap",
    "hh_max_track_gap_s",
    "hh_track_side",
    "hh_max_pose_frames",
    "hh_max_side",
    "hh_max_decoded_bytes",
    "hh_clock_bound_ms",
)


def _native_side(ctx):
    """The recording's longer native RGB side, from its manifest; None when it cannot be read yet."""
    job = Path(ctx.job_dir)
    named = (getattr(ctx, "job", None) or {}).get("recording", {}).get("root")
    try:  # read only: never extracts an upload (unlike _locate)
        root = find_root(job / named) if named and (job / named).exists() else find_root(job / "bundle")
        fmt = json.loads((root / "manifest.json").read_text(encoding="utf-8")).get("rgb_format") or {}
        return max(int(fmt["width"]), int(fmt["height"]))
    except (BundleError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _config(ctx):
    config = {k: getattr(settings, k) for k in SETTINGS}
    config.update(hh_route="v2", ingest_contract_version=INGEST_CONTRACT)
    # Only a recording above hh_max_side reads hh_full_res_max_side (adapter.working_side); every other job keeps
    # the fingerprint it had before the setting existed.
    # Read with getattr on purpose: provenance fingerprints the values of every literal ``settings.<name>`` read in
    # the stage's code, which would tie every job to this setting again (Sol's review, 2026-11-18).
    native = _native_side(ctx)
    if native is not None and native > settings.hh_max_side:
        config["hh_full_res_max_side"] = getattr(settings, "hh_full_res_max_side")
    return config


def _inputs(ctx):
    # The CLI may start with only a ZIP. Extraction is a preparation step; its
    # products become dynamic inputs before any of them is consumed.
    if (ctx.job_dir / "bundle").exists():
        return ["bundle"]
    return ["upload/*.zip"]


def _locate(ctx):
    job = Path(ctx.job_dir).resolve()
    named = ctx.job.get("recording", {}).get("root")
    if named:
        candidate = (job / named).resolve()
        if not candidate.is_relative_to(job):
            raise ToolError("Recording root must stay inside the job folder")
        if candidate.exists():
            return find_root(candidate)
    try:
        return find_root(job / "bundle")
    except BundleError:
        archives = sorted((job / "upload").rglob("*.zip"))
        if not archives:
            raise ToolError("No handheld recording or uploaded recording zip was found")
        # Do not remove an existing bundle tree. extract_zip owns only this new
        # isolated destination, which has been resolved inside the job folder.
        destination = Path(tempfile.mkdtemp(prefix="recording_", dir=job))
        try:
            root = extract_zip(archives[0], destination)
            relative = root.relative_to(destination)
            final = job / "bundle"
            if final.exists():
                raise ToolError("Existing bundle has no readable manifest; refusing to overwrite it")
            os.replace(destination, final)
            return final / relative
        finally:
            # An empty extraction directory may remain after a failed archive;
            # keeping it is safer than deleting an unvalidated source tree.
            if destination.exists() and not any(destination.iterdir()):
                destination.rmdir()


def _hashes(root):
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}


def _atomic_bytes(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _image(path, image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 98])
    if not ok:
        raise ToolError(f"Could not encode {path.name}")
    _atomic_bytes(path, encoded.tobytes())


def _depth(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **data)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def decoded_limit(sp, cfg=settings):
    """hh_max_decoded_bytes, which was set for 1920x1440 working images, grown with the working images' pixels for a
    full-resolution recording (4032x3024: 4.4 times). The estimate bounds uncompressed bytes; the JPEGs written are a
    fraction of it."""
    W, H = sp["working"]
    return int(cfg.hh_max_decoded_bytes * max(1.0, (W * H) / (1920 * 1440)))


def estimate_storage(bundle, cam, sp, cfg=settings):
    """Bound selected uncompressed RGB/depth + streaming frame and map scratch.

    Estimate precedes verify's depth decoding and both ffmpeg passes. JPEG/NPZ
    overhead is covered with per-file allowance; source recording is retained and
    accounted separately in the report, not charged as decoded storage.
    """
    n = sum("seg" in f for f in bundle.frames)
    nw = min(n, cfg.hh_max_pose_frames)
    nt = min(n, cfg.hh_track_hard_cap)
    df = bundle.depth_format or {}
    dw, dh = df.get("width") or 0, df.get("height") or 0
    W, H = sp["working"]
    tw, th = sp["tracking"]
    # z, validity, confidence, two int32 source coordinates, NPZ metadata.
    output = nw * (W * H * 3 + 8192) + nt * (tw * th * 3 + dw * dh * 14 + 16384)
    scratch = np.prod(sp["native"]) * 6 + W * H * 32
    return int(output + scratch)


def _analyse(bundle, cam, sp, ctx, warnings):
    source = {f["id"]: f for f in bundle.frames}
    result, previous, previous_row = [], None, None
    samples = bundle.depth_samples()
    df = bundle.depth_format or {}
    interval = 1 / df["fps"] if df.get("fps") else float(np.median(np.diff([s["t"] for s in samples])))
    if not np.isfinite(interval) or interval <= 0:
        raise ToolError("Cannot determine a positive depth frame interval")
    for id, image in a.decode_rgb(bundle, warnings=warnings, cancel=ctx.cancel):
        f = source[id]
        if image.shape[1::-1] != tuple(sp["native"]):
            raise ToolError("Video dimensions differ from the calibrated RGB dimensions")
        if bundle.orientation["mirrored"]:
            image = np.fliplr(image)
        small = cv2.resize(image, a.fit_size(sp["native"], 160), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        roi = Bundle.frame_roi(f)
        crop = gray
        if roi:
            x0, y0, x1, y1 = roi
            h, w = gray.shape
            crop = gray[
                max(0, int(y0 * h)) : min(h, max(int(y0 * h) + 1, int(y1 * h))),
                max(0, int(x0 * w)) : min(w, max(int(x0 * w) + 1, int(x1 * w))),
            ]
        sharpness = float(cv2.Laplacian(crop, cv2.CV_64F).var()) if crop.size else 0.0
        transitions = []
        difference, flow_px, flow_object_px = 0.0, 0.0, None
        if previous is not None:
            difference = float(np.mean(cv2.absdiff(gray, previous)) / 255)
            if (roi is None) != (previous_row.get("roi") is None):
                transitions.append("roi_loss" if roi is None else "roi_return")
            # Optical flow observes object/camera motion without assuming IMU
            # measures object rotation. Only a transition-retention heuristic.
            flow = cv2.calcOpticalFlowFarneback(previous, gray, None, 0.5, 2, 15, 2, 5, 1.1, 0)
            magnitude = np.linalg.norm(flow, axis=2)
            flow_px = float(np.percentile(magnitude, 90))
            box = previous_row.get("roi") or roi
            if box:
                # The object's own motion: it covers a few percent of the frame, so the whole-image
                # figure hardly sees it, and it is the object that must be sharp. The flow field is
                # given at the PREVIOUS frame's pixels, so it is read where the object was then.
                x0, y0, x1, y1 = box
                h, w = gray.shape
                inside = magnitude[
                    max(0, int(y0 * h)) : min(h, max(int(y0 * h) + 1, int(y1 * h))),
                    max(0, int(x0 * w)) : min(w, max(int(x0 * w) + 1, int(x1 * w))),
                ]
                if inside.size:
                    flow_object_px = float(np.percentile(inside, 90))
            dt = max(float(f["t_rgb"] - previous_row["t"]), 1e-6)
            if flow_px / max(gray.shape) / dt > 0.8 or (
                roi is not None and previous_row.get("roi") is not None and a._roi_iou(roi, previous_row["roi"]) < 0.25
            ):
                transitions.append("fast_motion")
            if difference > 0.12:
                transitions.append("large_frame_difference")
        row = dict(
            f,
            id=int(id),
            t=float(f["t_rgb"]),
            phase=bundle.phase_at(f["t_rgb"]),
            depth=a.pair_depth(f["t_rgb"], samples, interval),
            sharpness=sharpness,
            roi=roi,
            transitions=transitions,
            frame_difference=difference,
            source_interval_s=dt if previous is not None else 1 / bundle.rgb_format["fps"],
            flow_px=flow_px,
            flow_object_px=flow_object_px,
        )
        result.append(row)
        previous, previous_row = gray, row
        if len(result) % 30 == 0:
            ctx.progress(0.1 + 0.35 * len(result) / max(1, len(source)), "Analysing handheld frames")
    return result, interval


@tracked(
    inputs=_inputs,
    outputs=[
        "hh/ingest.json",
        "hh/source.json",
        "hh/frames.json",
        "hh/camera.json",
        "hh/spaces.json",
        "hh/track",
        "hh/depth",
        "images",
        "image_meta.json",
    ],
    config=_config,
    model_revisions={},
)
def st_ingest(ctx):
    start = time.perf_counter()
    own_provenance = not hasattr(ctx, "provenance")
    if own_provenance:
        StageProvenance(ctx, "ingest", st_ingest)
    try:
        root = _locate(ctx)
        declare(ctx, inputs=[root.relative_to(ctx.job_dir.resolve()).as_posix()])
        before = _hashes(root)
        previous = ctx.job_dir / "hh/ingest.json"
        if previous.exists():
            old = json.loads(previous.read_text(encoding="utf-8"))
            if old.get("ingest_contract_version") != INGEST_CONTRACT:
                raise ToolError("Ingest contract changed. Use a new job; previous observations are retained.")
            if old.get("recording_sha256") != before:
                raise ToolError("Recording files changed after ingest; the recording must remain immutable")
            if old.get("derivation_version") != a.DERIVATION_VERSION:
                raise ToolError(
                    "Capture calibration derivation changed. Use a new experiment/job destination; existing derived outputs remain immutable."
                )
        bundle = Bundle.load(root)
        cam, sp = a.build_camera(bundle)
        estimated = estimate_storage(bundle, cam, sp)
        limit = decoded_limit(sp)
        if estimated > limit:
            raise ToolError(
                f"Handheld decoded-storage limit exceeded: estimated {estimated:,} bytes, limit {limit:,}. Reduce frame size/budgets or increase hh_max_decoded_bytes."
            )
        verification = bundle.verify()
        errors = bundle.validate_for_handheld(verification)
        if errors:
            raise ToolError("Cannot ingest handheld recording: " + "; ".join(errors))
        source_catalog = build_catalog(bundle, ctx.job_dir)
        warnings = bundle.handheld_warnings(verification)
        if not cam["rectified"]:
            warnings.append(
                "Lens rectification unavailable (no LUT, e.g. ARKit); PINHOLE resampling uses reported intrinsics, residual distortion is uncorrected."
            )
        frames, interval = _analyse(bundle, cam, sp, ctx, warnings)
        select = a.select_route_frames
        frames, budget = select(frames, bundle.seed["frame_id"], stationary=bundle.manifest.get("workflow") == "static")
        warnings.extend(budget["warnings"])
        selected = {f["id"]: f for f in frames if f["use"]["track"]}
        coordinates = a.CoordinateSpaces(sp)
        meta, published = {}, set()
        for rel in ("images", "hh/track", "hh/depth"):
            (ctx.job_dir / rel).mkdir(parents=True, exist_ok=True)
        if any(f["depth"] is not None for f in selected.values()) and not hasattr(
            bundle, "_capture_calibration_resolver"
        ):
            bundle._capture_calibration_resolver = CalibrationResolver(bundle)  # before the workers share it

        def write(item):
            """Rectified images and registered depth of one decoded frame: a function of that frame alone."""
            id, image = item
            f = selected[id]
            images = []
            for target, path in [
                ("tracking", a.track_image_path(ctx.job_dir, id)),
                *([("working", a.working_image_path(ctx.job_dir, id))] if f["use"]["pose"] else []),
            ]:
                mx, my = coordinates.remap(id, target)
                corrected = quality.remap(image, mx, my)
                _image(path, corrected)
                images.append((target, path))
            depth = None
            if f["depth"] is not None:
                d = a.adapt_depth(bundle, f, f["depth"], cam, coordinates, settings.hh_clock_bound_ms)
                if d is not None:
                    depth = ctx.job_dir / "hh/depth" / f"f_{id:06d}.npz"
                    _depth(depth, d)
            return id, images, depth

        decoder = a.decode_rgb(bundle, warnings=warnings, cancel=ctx.cancel, wanted_ids=set(selected))
        decoded = (item for item in decoder if item[0] in selected)
        workers = writers(cam["width"] * cam["height"])
        with closing(decoder):  # a failure stops ffmpeg now, not when the traceback is collected
            for id, images, depth in ordered_map(write, decoded, workers=workers, cancel=ctx.cancel):
                f = selected[id]
                for target, path in images:
                    published.add(path)
                    if target == "working":
                        meta[path.name] = dict(
                            orientation=1,
                            width=cam["width"],
                            height=cam["height"],
                            group="hh",
                            source=f"{root.relative_to(ctx.job_dir.resolve()).as_posix()}/video/seg_{f['seg']:04d}.mov#frame={f['seg_frame']}",
                            camera="hh PINHOLE",
                            frame_id=id,
                            color=f.get("color"),
                            wb_provenance=f.get("wb_provenance"),
                            sample_exif=f.get("sample_exif"),
                            exposure_provenance=f.get("exposure_provenance"),
                            iso_provenance=f.get("iso_provenance"),
                            decoded_color=("Apple Log BT.2020 decoded via fixed shoulder to display RGB; native video is authoritative"
                                if (bundle.manifest.get("rgb_format") or {}).get("encoding") == "apple_log_10bit_bt2020"
                                else "unverified 8-bit ffmpeg display decode; rectified/resampled working JPEG; native video is authoritative"),
                        )
                if depth is not None:
                    published.add(depth)
                ctx.progress(0.5 + 0.45 * len(meta) / max(1, budget["pose"]), "Writing calibrated handheld observations")
        # A rerun with smaller budgets must not leave stale selected observations.
        for rel, pattern in [("images", "f_*.jpg"), ("hh/track", "f_*.jpg"), ("hh/depth", "f_*.npz")]:
            for p in (ctx.job_dir / rel).glob(pattern):
                if p not in published:
                    p.unlink()
        if _hashes(root) != before:
            raise ToolError("Recording files changed while ingest was running")
        warnings = list(dict.fromkeys(warnings))
        ctx.warnings.extend(w for w in warnings if w not in ctx.warnings)
        revision = hashlib.sha256(
            json.dumps(dict(recording=before, camera=cam, config=_config(ctx)), sort_keys=True).encode()
        ).hexdigest()[:16]
        cam["image_revision"] = sp["image_revision"] = revision
        table = dict(
            version=1,
            rgb=dict(width=cam["width"], height=cam["height"]),
            tracking=dict(width=sp["tracking"][0], height=sp["tracking"][1]),
            depth_interval_s=interval,
            frames=frames,
            image_revision=revision,
            seed={**bundle.seed, "space": "native_norm"},
            phases=bundle.phases,
        )
        atomic_json(ctx.job_dir / "hh/camera.json", cam)
        atomic_json(ctx.job_dir / "hh/spaces.json", sp)
        atomic_json(ctx.job_dir / "hh/frames.json", table)
        atomic_json(ctx.job_dir / "hh/source.json", source_catalog)
        atomic_json(ctx.job_dir / "image_meta.json", meta)
        atomic_json(
            ctx.job_dir / "hh/ingest.json",
            dict(
                version=3,
                ingest_contract_version=INGEST_CONTRACT,
                derivation_version=a.DERIVATION_VERSION,
                recording_sha256=before,
                physical_hash_scope="whole physical files for immutability, NOT committed observation limits",
                source_catalog="hh/source.json",
                recording_root=root.relative_to(ctx.job_dir.resolve()).as_posix(),
                committed_prefix_only=bundle._partial,
                verification=verification,
                budget=budget,
                estimated_decoded_bytes=estimated,
                decoded_bytes=sum(p.stat().st_size for p in published),
                warnings=warnings,
                seconds=time.perf_counter() - start,
                image_revision=revision,
                transition_thresholds=dict(frame_difference=0.12, flow_image_fraction_per_second=0.8, roi_iou=0.25),
            ),
        )
        ctx.update_job(
            dict(
                image_count=len(meta),
                recording={**ctx.job.get("recording", {}), "root": root.relative_to(ctx.job_dir.resolve()).as_posix()},
                handheld=dict(frames=len(frames), tracking=budget["track"], selected=len(meta)),
            )
        )
        if own_provenance:
            ctx.provenance.publish()
        ctx.progress(1.0, "Handheld recording ingested")
    except (BundleError, ValueError, KeyError, OSError) as e:
        raise ToolError(f"Cannot ingest handheld recording: {e}") from e
