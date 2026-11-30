"""Synthetic handheld RGB-D recordings with ground truth (docs/HANDHELD-IMPL.md §2, plan §6).

    python -m scanforge_server.handheld.synthetic pack <raw> <out> [--noise iphone_lidar|iphone_lidar_close|none]
                                                       [--drop-depth N] [--gap S] [--segment-seconds 5]
    python -m scanforge_server.handheld.synthetic make <out> [--scenario turntable_hand] [--mirrored] ...
                                                       [--edge-case NAME] [--target-hidden 0:1,2:2.5] [--hand-hidden ...]
                                                       [--border-cut T0:T1:FRACTION] [--exposure T0:T1:G0:G1,...]

``pack`` turns a folder of rendered frames (the raw format below, written by ``make_scene`` here
or by benchmarks/make_handheld_scene.py in Blender) into a bundle v1 exactly as the phone writes
it (``<out>/recording``: HEVC segments, raw-DEFLATE depth chunks, checksums) plus ground truth
(``<out>/gt``, never inside the recording). Depth gets iPhone-like noise (σ ∝ z², edge bleeding
and flying pixels at discontinuities, small holes; independent per frame, no temporal
smoothing). ``iphone_lidar_close`` is the measured close-range model instead: a smooth
(~10 px) error blob fixed to the sensor that drifts across frames, a low-pass pull of the
object towards its surroundings, and 2-3 px fore/background mixing at silhouettes. ``make_scene`` renders a handheld scenario on the CPU (numpy ray casting of analytic
primitives with procedural textures; deterministic, no Blender) into ``<out>/raw`` and packs it.

Raw format (metres; OpenCV camera; pixel (0, 0) is the centre of the top-left pixel):

  raw/meta.json
    {"format": "scanforge-synthetic-raw", "version": 1, "generator": str,
     "scenario": str, "object": str, "prompt": str | null,
     "fps": float, "rgb_size": [W, H], "depth_size": [w, h],
     "K": [9]  RGB intrinsics (row-major) of the native landscape image. Depth covers the same
               view: K scaled to the depth size like bundle.Bundle.depth_intrinsics,
     "camera_position": "back" | "front", "mirrored": bool (pack flips the stored pixels),
     "seed": {"frame_id", "x", "y"}  tap on the target, normalised (0..1 spans the image),
     "phases": [{"name": "settle" | "upright" | "scan", "t0", "t1"}],
     "calibration_frames": [id], "eval_frames": [id],
     "events": [{"name", "frames": [a, b], "calibration_frames": [id], "observability": str}],
     "up_O": [3] object up axis, "connectable": bool, "observability": "connectable" | "ambiguous",
     "split": "dev" | "eval", "variant": int, "variant_factors": {object, material, distractor, motion, lighting},
     "grips": [{"grip", "frames": [first, last], "T_OH": [16]}]   hand proxy pose per grip,
     "edge_options": {"target_hidden", "hand_hidden", "border_cut", "exposure"}   SceneSpec edge cases,
     "frames": [{"id", "t", "gravity_dev": [3] (g units, CoreMotion device frame),
                 "attitude": [x, y, z, w] (device -> reference frame with z up),
                 "roi": [x0, y0, x1, y1] | null,
                 optional GT presence (make_scene; pack copies it to gt/meta.json "frame_presence"):
                 "target_px", "hand_px": labelled pixels, "target_visible", "hand_visible": >= 0.2 % of
                 the image, "border_cut": the target touches the image border, "exposure_gain": RGB gain,
                 "target_hidden", "hand_hidden": not rendered at all in this frame}]}   ids consecutive from 0
  raw/rgb/f_{id:06d}.png      uint8 colour W x H
  raw/depth/f_{id:06d}.npy    float32 clean z in metres, h x w, 0 = no hit
  raw/labels/f_{id:06d}.png   uint8 instance labels at RGB size (LABELS)
  raw/poses.json              {"frames": [{"id", "T_CO": [16]}]}  true object -> camera
  raw/object.ply              full object surface, object frame
  raw/hand.ply                optional: hand proxy of every grip in the object frame (vertex "grip")
  raw/hand_poses.json         optional: {"frames": [{"id", "hands": [{"hand", "grip", "T_OH": [16]}]}]}
                               Actual per-frame hand transforms, including release/approach.
                               Apply T_OH(t) @ inverse(grips[grip].T_OH) to that grip's vertices.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import shutil
import subprocess
import sys
import zlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from .bundle import FORMAT, R_CAM_FROM_DEVICE

RAW_FORMAT = "scanforge-synthetic-raw"
LABELS = {0: "background", 1: "target", 2: "hand", 3: "distractor", 4: "occluder", 5: "table"}
SCENARIOS = ("turntable_hand", "camera_orbit", "both", "regrip", "setdown", "clutter",
             "release_recontact", "support_contact", "feature_covered", "underside",
             "same_depth_distractor", "foreground_crossing", "exit_reentry", "locally_symmetric", "co_motion",
             "surface_sweep", "room_walk")
AMBIGUOUS = ("feature_covered", "locally_symmetric", "co_motion")
EVENTS = {"regrip": [("regrip", .4, .6)],
          "setdown": [("set_down", .2, .4), ("pick_up", .6, .8)],
          "clutter": [("occluder_crossing", .35, .65)],
          "release_recontact": [("release", .2, .4), ("recontact", .6, .8)],
          "support_contact": [("support_contact", .25, .65)],
          "feature_covered": [("feature_covered", .3, .8)],
          "underside": [("reveal_underside", .35, .75)],
          "same_depth_distractor": [("same_depth_distractor", .3, .7)],
          "foreground_crossing": [("foreground_crossing", .35, .65)],
          "exit_reentry": [("exit", .25, .4), ("reentry", .6, .8)],
          "locally_symmetric": [("symmetric_view", .3, .8)],
          "co_motion": [("no_relative_baseline", .25, .8)]}
FRAMES_PER_CHUNK = 30          # RGBDRecordingWriter.framesPerChunk
PRESENCE_KEYS = ("target_px", "hand_px", "target_visible", "hand_visible", "border_cut", "exposure_gain",
                 "target_hidden", "hand_hidden")


# ============================================================================ depth noise

@dataclass(frozen=True)
class DepthNoise:
    """iPhone-LiDAR-like depth errors (provisional until E0 measures the real sensor)."""
    sigma_at_30cm_m: float = 0.001   # per-pixel std at 30 cm; grows with z²
    correlation_px: float = 0.7      # densified LiDAR noise is spatially smooth (0 = white)
    edge_rel_jump: float = 0.04      # a neighbour this much (× z) nearer/farther = discontinuity
    edge_px: int = 1                 # band around a discontinuity that bleeds
    flying_fraction: float = 0.5     # band pixels between fore- and background (rest: foreground)
    hole_fraction: float = 0.003     # seeds of small holes (each 1-5 px)
    max_range_m: float = 5.0
    # Close-range terms (iphone_lidar_close). All off by default: older presets are unchanged.
    mix_px: float = 0.0              # σ (depth px) of fore/background mixing in the silhouette band
    pull_px: float = 0.0             # σ (depth px) of a low-pass that pulls depth towards its surroundings
    pull_weight: float = 0.0         # fraction of (low-pass - z) added to every valid pixel
    blob_sigma_m: float = 0.0        # std at 20 cm (∝ z) of a smooth error field fixed to the sensor
    blob_px: float = 0.0             # its spatial Gaussian σ in depth px
    blob_frames: float = 0.0         # key spacing in frames; the field drifts smoothly between keys


NOISE_PRESETS: dict[str, DepthNoise | None] = {
    "none": None, "iphone_lidar": DepthNoise(),
    # Calibrated to the real phone on a ~65 mm object at ~20 cm (2026-11-10): object-pixel error
    # MAD ~4.5 mm, p05/p95 ~ -10/+12 mm, smooth over ~10 depth px, correlated across frames,
    # 2-3 px silhouette mixing, no confidence map (pack's default).
    "iphone_lidar_close": DepthNoise(sigma_at_30cm_m=0.0015, correlation_px=0.7, edge_rel_jump=0.04, edge_px=1,
                                     flying_fraction=0.0, hole_fraction=0.0005, mix_px=1.2, pull_px=6.0,
                                     pull_weight=0.06, blob_sigma_m=0.0068, blob_px=5.0, blob_frames=20.0),
}
_CLOSE_FIELDS = ("mix_px", "pull_px", "pull_weight", "blob_sigma_m", "blob_px", "blob_frames")


def noise_dict(noise: DepthNoise | None) -> dict | None:
    """asdict without close-range fields left at their defaults (keeps older manifests unchanged)."""
    if noise is None:
        return None
    d = asdict(noise)
    for k in _CLOSE_FIELDS:
        if d[k] == 0.0:
            del d[k]
    return d


def _unit_smooth(n: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian-filtered white noise rescaled to unit variance per pixel."""
    impulse = np.zeros((2 * int(4 * sigma) + 3,) * 2)
    impulse[impulse.shape[0] // 2, impulse.shape[1] // 2] = 1.0
    gain = np.sqrt((ndimage.gaussian_filter(impulse, sigma) ** 2).sum())
    return ndimage.gaussian_filter(n, sigma) / gain


def _lowpass_valid(z: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised convolution: Gaussian mean of the valid neighbours (invalid pixels excluded)."""
    num = ndimage.gaussian_filter(np.where(valid, z, 0.0), sigma, mode="nearest")
    den = ndimage.gaussian_filter(valid.astype(np.float64), sigma, mode="nearest")
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)


def _blob_field(shape: tuple[int, int], noise: DepthNoise, key: tuple[int, int] | None,
                rng: np.random.Generator) -> np.ndarray:
    """Unit-variance smooth field; with ``key=(seed, frame_id)`` it is a deterministic function of
    the frame that drifts between independent keys every ``blob_frames`` frames."""
    if key is None or noise.blob_frames <= 0:
        return _unit_smooth(rng.standard_normal(shape), noise.blob_px)
    seed, frame = key
    pos = frame / noise.blob_frames
    k = math.floor(pos)
    a = 0.5 * math.pi * (pos - k)
    f0, f1 = (_unit_smooth(np.random.default_rng([seed, 0xB10B, k + j]).standard_normal(shape), noise.blob_px)
              for j in (0, 1))
    return math.cos(a) * f0 + math.sin(a) * f1     # unit variance throughout


def add_depth_noise(z: np.ndarray, noise: DepthNoise | None, rng: np.random.Generator,
                    key: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(noisy float32 z, uint8 confidence 0..2) from clean z (metres, 0 = no hit). ``key`` =
    (seed, frame id) makes the close-range blob field temporally correlated across frames."""
    z = np.asarray(z, dtype=np.float64)
    valid = (z > 0) & np.isfinite(z)
    z = np.where(valid, z, 0.0)
    if noise is None:
        return z.astype(np.float32), np.where(valid, 2, 0).astype(np.uint8)
    size = 2 * noise.edge_px + 1
    near = ndimage.minimum_filter(np.where(valid, z, np.inf), size=size, mode="nearest")
    far = ndimage.maximum_filter(np.where(valid, z, 0.0), size=size, mode="nearest")
    has = np.isfinite(near)
    band = has & ((far - near > noise.edge_rel_jump * np.where(has, near, 1.0)) | ~valid)
    out = z.copy()
    fly = band & (rng.random(z.shape) < noise.flying_fraction)
    mix = rng.random(z.shape)
    out[fly] = near[fly] + mix[fly] * (far[fly] - near[fly])      # mixed fore/background return
    bleed = band & ~fly
    out[bleed] = near[bleed]                                      # foreground grows outwards
    if noise.mix_px > 0:      # fore/background returns mixed over 2-3 px behind silhouettes
        behind = ~(valid & (z - np.where(has, near, 0.0) <= noise.edge_rel_jump * np.where(has, near, 1.0)))
        region = ndimage.binary_dilation(band) & (out > 0) & behind
        blurred = _lowpass_valid(out, out > 0, noise.mix_px)
        out[region] = blurred[region]
    if noise.pull_weight > 0:  # densified low-res depth: the object is pulled towards its surroundings
        ok = out > 0
        out[ok] += noise.pull_weight * (_lowpass_valid(out, ok, noise.pull_px) - out)[ok]
    if noise.blob_sigma_m > 0:
        ok = out > 0
        out[ok] += noise.blob_sigma_m * (out[ok] / 0.2) * _blob_field(z.shape, noise, key, rng)[ok]
    n = rng.standard_normal(z.shape)
    if noise.correlation_px > 0:
        impulse = np.zeros((31, 31))
        impulse[15, 15] = 1.0
        gain = np.sqrt((ndimage.gaussian_filter(impulse, noise.correlation_px) ** 2).sum())
        n = ndimage.gaussian_filter(n, noise.correlation_px) / gain   # unit variance per pixel
    ok = out > 0
    out[ok] += noise.sigma_at_30cm_m * (out[ok] / 0.3) ** 2 * n[ok]
    seeds = rng.random(z.shape) < noise.hole_fraction
    grow = ndimage.binary_dilation(seeds) & (rng.random(z.shape) < 0.6)
    out[seeds | grow] = 0.0
    out[(out <= 0) | (out > noise.max_range_m) | ~np.isfinite(out)] = 0.0
    conf = np.where(out > 0, np.where(band, 1, 2), 0).astype(np.uint8)
    return out.astype(np.float32), conf


def noisy_depth(clean: np.ndarray, frame_id: int, noise: str | DepthNoise | None = "iphone_lidar",
                seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Exactly the depth ``pack`` stores for this frame (before mirroring) and its confidence."""
    return add_depth_noise(clean, _noise(noise), np.random.default_rng([seed, frame_id]), key=(seed, frame_id))


def _noise(noise: str | DepthNoise | None) -> DepthNoise | None:
    if noise is None or isinstance(noise, DepthNoise):
        return noise
    if noise not in NOISE_PRESETS:
        raise ValueError(f"unknown noise preset {noise!r} (have {', '.join(NOISE_PRESETS)})")
    return NOISE_PRESETS[noise]


# ============================================================================ pack

def _json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _deflate(raw: bytes) -> bytes:
    """Raw DEFLATE (RFC 1951, no header), like NSData's .zlib compression on the phone."""
    c = zlib.compressobj(level=6, wbits=-15)
    return c.compress(raw) + c.flush()


def video_frame_count(path: Path, ffprobe: str = "ffprobe") -> int:
    """Packets (= frames: HEVC without B-frames, one frame per packet) in a segment."""
    out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=nb_read_packets", "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {out.stderr.strip()[-300:]}")
    return int(out.stdout.strip().split(",")[0])


def _encode_segment(pngs: list[Path], times: list[float], fps: float, out: Path, size: tuple[int, int],
                    mirrored: bool, ffmpeg: str, tmp: Path) -> int:
    """HEVC like the phone: hvc1 tag, no B-frames, keyframe every second, presentation times =
    the frame timestamps relative to the segment start (gaps preserved). Returns the bitrate."""
    w, h = size
    bitrate = int(w * h * max(fps, 1) * 0.25)   # RGBDRecordingWriter's average bitrate
    t0 = times[0]
    rel = [round(t - t0, 6) for t in times] + [round(times[-1] - t0 + 1.0 / fps, 6)]
    lines = ["ffconcat version 1.0"]
    for p, a, b in zip(pngs, rel[:-1], rel[1:]):
        # image2 would quantise durations to its 25 fps default; framerate 1e6 keeps them exact
        quoted = p.resolve().as_posix().replace("'", "'\\''")
        lines += [f"file '{quoted}'", "option framerate 1000000", f"duration {b - a:.6f}"]
    listing = tmp / (out.stem + ".ffconcat")
    listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
    vf = ("hflip," if mirrored else "") + "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
    # The concat microsecond clock is for PTS, not encoder rate control. Without
    # nominal fps, x265 budgets bits at 1,000,000 fps and destroys stereo texture.
    cmd = [ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-vf", vf,
           "-fps_mode", "passthrough", "-an", "-c:v", "libx265", "-preset", "fast", "-tag:v", "hvc1",
           "-b:v", str(bitrate), "-x265-params", f"fps={fps:g}:bframes=0:keyint={max(1, round(fps))}:min-keyint=1:log-level=error",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
           "-video_track_timescale", "1000000", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {out.name}: {r.stderr.strip()[-500:]}")
    return bitrate


def _slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th = math.acos(d)
        q = (math.sin((1 - a) * th) * q0 + math.sin(a * th) * q1) / math.sin(th)
    return q / np.linalg.norm(q)


def _motion(times: np.ndarray, quats: np.ndarray, hz: float = 100.0) -> list[dict]:
    """CoreMotion-like samples interpolated from the per-frame attitudes. user_acc is not
    modelled (zeros)."""
    ts = np.arange(times[0], times[-1] + 1e-9, 1.0 / hz)
    j = np.clip(np.searchsorted(times, ts, side="right") - 1, 0, len(times) - 2) if len(times) > 1 else np.zeros(len(ts), int)
    qs = []
    for t, k in zip(ts, j):
        if len(times) == 1:
            qs.append(quats[0])
            continue
        a = float(np.clip((t - times[k]) / max(times[k + 1] - times[k], 1e-9), 0, 1))
        qs.append(_slerp(quats[k], quats[k + 1], a))
    Rs = [_quat_to_R(q) for q in qs]
    rates = [_rotvec(Rs[i].T @ Rs[i + 1]) * hz for i in range(len(Rs) - 1)]   # body rates, device frame
    rates.append(rates[-1] if rates else np.zeros(3))
    out = []
    for t, q, R, rate in zip(ts, qs, Rs, rates):
        g = R.T @ np.array([0.0, 0.0, -1.0])
        out.append({"t": round(float(t), 6), "q": [round(float(x), 7) for x in q], "gravity": [round(float(x), 6) for x in g],
                    "rot_rate": [round(float(x), 6) for x in rate], "user_acc": [0.0, 0.0, 0.0]})
    return out


def _load_raw(raw: Path) -> dict:
    meta = json.loads((raw / "meta.json").read_text(encoding="utf-8"))
    if meta.get("format") != RAW_FORMAT:
        raise ValueError(f"{raw}: not a {RAW_FORMAT} folder")
    frames = sorted(meta["frames"], key=lambda f: f["id"])
    ids = [f["id"] for f in frames]
    if not ids or ids != list(range(ids[0], ids[0] + len(ids))):
        raise ValueError("raw frame ids must be consecutive")
    meta["frames"] = frames
    for key in ("fps", "rgb_size", "depth_size", "K", "seed", "phases"):
        if key not in meta:
            raise ValueError(f"raw meta.json lacks {key!r}")
    return meta


def pack(raw_dir: Path, out_dir: Path, noise: str | DepthNoise | None = "iphone_lidar", drop_depth_every: int = 0,
         gap: float | None = None, segment_seconds: float = 5.0, seed: int = 0, *, confidence: bool = False,
         depth_offset_s: float = 0.001, ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe") -> Path:
    """Raw frames -> ``<out>/recording`` (bundle v1, handheld, as the phone writes it) and
    ``<out>/gt``. ``drop_depth_every=N`` drops the depth of every Nth frame (flag
    ``depth_missing``); ``gap=S`` inserts an S-second capture stall in the middle of the scan
    phase (both streams); ``seed`` seeds the depth noise. Returns ``out``."""
    raw, out = Path(raw_dir), Path(out_dir)
    meta = _load_raw(raw)
    if drop_depth_every < 0 or (gap is not None and (not math.isfinite(gap) or gap < 0)):
        raise ValueError("drop_depth_every and gap must be non-negative")
    if not math.isfinite(segment_seconds) or segment_seconds <= 0:
        raise ValueError("segment_seconds must be positive")
    noise_cfg = _noise(noise)
    rec, gt = out / "recording", out / "gt"
    for d in (rec, gt):
        shutil.rmtree(d, ignore_errors=True)
    for sub in ("video", "depth", "conf"):
        (rec / sub).mkdir(parents=True)
    tmp = out / ".pack_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    frames = meta["frames"]
    n = len(frames)
    fps = float(meta["fps"])
    (W, H), (w, h) = meta["rgb_size"], meta["depth_size"]
    K = [float(x) for x in meta["K"]]
    mirrored = bool(meta.get("mirrored", False))
    position = meta.get("camera_position", "back")
    if position not in R_CAM_FROM_DEVICE:
        raise ValueError(f"camera_position must be back or front, not {position!r}")

    # timeline: an optional stall in the middle of the scan phase shifts everything after it
    t_raw = np.array([float(f["t"]) for f in frames])
    shift_from = math.inf
    if gap:
        scan = next((p for p in meta["phases"] if p["name"] == "scan"), None)
        inside = [i for i, t in enumerate(t_raw) if scan and scan["t0"] <= t <= scan["t1"]] or list(range(n))
        k = inside[len(inside) // 2] if len(inside) > 1 else max(1, n // 2)
        shift_from = (t_raw[k - 1] + t_raw[k]) / 2 if k > 0 else t_raw[0]

    def at(t: float) -> float:
        return float(t + gap) if gap and t >= shift_from else float(t)

    t_pack = np.array([at(t) for t in t_raw])

    # depth chunks (30 depth frames each, frames without depth don't advance the chunk)
    has_depth = [not (drop_depth_every and (i + 1) % drop_depth_every == 0) for i in range(n)]
    chunks, lines = [], [dict() for _ in range(n)]
    buf_d, buf_c, first = [], [], None
    bytes_depth = 0

    def flush():
        nonlocal buf_d, buf_c, first, bytes_depth
        if not buf_d:
            return
        idx = len(chunks)
        depth = np.stack(buf_d).astype("<f4")
        entry = {"index": idx, "file": f"depth/chunk_{idx:04d}.bin", "frames": len(buf_d),
                 "first_frame_id": first, "width": w, "height": h, "bytes_raw": depth.nbytes}
        (rec / entry["file"]).write_bytes(_deflate(depth.tobytes()))
        entry["sha256"] = _sha(rec / entry["file"])
        bytes_depth += depth.nbytes
        if confidence:
            entry["conf_file"] = f"conf/chunk_{idx:04d}.bin"
            (rec / entry["conf_file"]).write_bytes(_deflate(np.stack(buf_c).astype(np.uint8).tobytes()))
            entry["conf_sha256"] = _sha(rec / entry["conf_file"])
        chunks.append(entry)
        buf_d, buf_c, first = [], [], None

    for i, f in enumerate(frames):
        if not has_depth[i]:
            lines[i]["depth_missing"] = True
            continue
        clean = np.load(raw / "depth" / f"f_{f['id']:06d}.npy")
        if clean.shape != (h, w):
            raise ValueError(f"depth f_{f['id']:06d}.npy is {clean.shape}, meta says {(h, w)}")
        z, conf = noisy_depth(clean, f["id"], noise_cfg, seed)
        if mirrored:
            z, conf = np.fliplr(z), np.fliplr(conf)
        if first is None:
            first = f["id"]
        lines[i].update(t_depth=round(float(t_pack[i] + depth_offset_s), 6), chunk=len(chunks), chunk_frame=len(buf_d))
        buf_d.append(z)
        buf_c.append(conf)
        if len(buf_d) >= FRAMES_PER_CHUNK:
            flush()
    flush()

    # video segments: a new one when t - start >= segment_seconds (RGBDRecordingWriter)
    groups: list[list[int]] = []
    for i in range(n):
        if not groups or t_pack[i] - t_pack[groups[-1][0]] >= segment_seconds:
            groups.append([])
        groups[-1].append(i)
    segs = []
    for si, g in enumerate(groups):
        name = f"video/seg_{si:04d}.mov"
        pngs = [raw / "rgb" / f"f_{frames[i]['id']:06d}.png" for i in g]
        bitrate = _encode_segment(pngs, [float(t_pack[i]) for i in g], fps, rec / name, (W, H), mirrored, ffmpeg, tmp)
        got = video_frame_count(rec / name, ffprobe)
        if got != len(g):
            raise RuntimeError(f"{name}: encoded {got} frames, expected {len(g)}")
        segs.append({"index": si, "file": name, "width": W, "height": H, "bitrate": bitrate, "frames": len(g),
                     "first_pts": round(float(t_pack[g[0]]), 6), "last_pts": round(float(t_pack[g[-1]]), 6),
                     "complete": True, "sha256": _sha(rec / name)})
        for k, i in enumerate(g):
            lines[i].update(seg=si, seg_frame=k)

    # frames.jsonl
    with open(rec / "frames.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for i, f in enumerate(frames):
            line = {"id": f["id"], "t_rgb": round(float(t_pack[i]), 6), **lines[i], "K": K, "K_ref": [W, H],
                    "exposure_s": 1 / 120, "iso": 100.0, "lens_position": 0.8, "thermal": 0,
                    "attitude": [float(x) for x in f["attitude"]], "gravity": [float(x) for x in f["gravity_dev"]]}
            if f.get("roi") is not None:
                line["roi"] = [float(x) for x in f["roi"]]
            fh.write(json.dumps(line) + "\n")

    # motion.jsonl (100 Hz, on the packed clock)
    quats = np.array([f["attitude"] for f in frames], dtype=float)
    with open(rec / "motion.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for row in _motion(t_pack, quats):
            fh.write(json.dumps(row) + "\n")

    cx, cy = K[2], K[5]
    calibration = {"source": "synthetic (ideal pinhole, no lens distortion)", "intrinsics": K,
                   "intrinsics_reference": [W, H], "extrinsics_3x4": [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0],
                   "pixel_size_mm": None, "distortion_center": [cx, cy], "distortion_lut": [0.0] * 42,
                   "inverse_distortion_lut": [0.0] * 42, "rectified": False,
                   "depth_to_rgb": [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0]}
    _json(rec / "calibration.json", calibration)
    _json(rec / "capabilities.json", {"synthetic": True, "note": "written by scanforge_server.handheld.synthetic"})

    # manifest (written last, like the phone's final checkpoint)
    phases = [{"name": p["name"], "t0": round(at(p["t0"]), 6), "t1": round(at(p["t1"]), 6)} for p in meta["phases"]]
    sd = meta["seed"]
    seed_i = next(i for i, f in enumerate(frames) if f["id"] == sd["frame_id"])
    seed_roi = sd.get("roi", frames[seed_i].get("roi"))
    settle = next((p for p in phases if p["name"] == "settle"), None)
    duration = float(t_pack[-1] - t_pack[0])
    video_bytes = sum((rec / s["file"]).stat().st_size for s in segs)
    checksums = {c["file"]: c["sha256"] for c in chunks}
    checksums.update({c["conf_file"]: c["conf_sha256"] for c in chunks if c.get("conf_file")})
    checksums.update({s["file"]: s["sha256"] for s in segs})
    checksums.update({name: _sha(rec / name) for name in ("frames.jsonl", "motion.jsonl", "calibration.json", "capabilities.json")})
    metadata = {name: {"bytes": (rec / name).stat().st_size,
                       "lines": len((rec / name).read_bytes().splitlines()), "sha256": checksums[name]}
                for name in ("frames.jsonl", "motion.jsonl")}
    metadata["calibration.json"] = {"sha256": checksums["calibration.json"]}
    checksums.update({name: metadata[name] for name in ("frames.jsonl", "motion.jsonl")})
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest = {
        "format": FORMAT, "version": 1, "status": "complete",
        "mode": "avf-lidar" if position == "back" else "avf-truedepth",
        "capture_mode": "handheld", "clock_domain": "host_uptime_s", "created": now, "updated": now,
        "device": {"model": "synthetic", "generator": meta.get("generator", "?")},
        "app": {"version": "synthetic", "build": "0"},
        "synthetic": {"scenario": meta.get("scenario"), "object": meta.get("object"),
                      "noise": noise_dict(noise_cfg), "noise_seed": seed,
                      "drop_depth_every": drop_depth_every, "gap_s": gap},
        "tags": {"target": str(meta.get("object", "")), "note": f"synthetic {meta.get('scenario', '')}"},
        "seed": {"frame_id": sd["frame_id"], "x": sd["x"], "y": sd["y"], "t": round(float(t_pack[seed_i]), 6),
                 "space": "native_norm", "image_revision": "native-v1",
                 "prompt": sd.get("prompt", meta.get("prompt")), "roi": seed_roi},
        "phases": phases,
        "rgb_format": {"codec": "hevc", "lossy": True, "width": W, "height": H, "fps": fps, "stabilization": "off",
                       "camera": "back_wide" if position == "back" else "front_truedepth", "auto_macro": False,
                       "locks": {"focus": True, "exposure": True, "white_balance": True,
                                 "t_locked": settle["t1"] if settle else None}},
        "depth_format": {"units": "m", "type": "z", "dtype": "float32", "invalid": "<=0 or non-finite",
                         "accuracy": "absolute", "filtered": False, "registered_to_rgb": True,
                         "confidence": "uint8 0..2" if confidence else None, "width": w, "height": h, "fps": fps},
        "orientation": {"sensor": "landscape_native", "mirrored": mirrored, "interface": "portrait",
                        "camera_position": position},
        "size_estimate": {"bytes_per_s_raw_depth": int(w * h * 4 * fps),
                          "bytes_per_s_video": int(video_bytes / max(duration, 1e-6)), "seconds_max": 60},
        "stop_reason": "user",
        "settings": {"camera_locked": True, "max_seconds": 60},
        "depth_source": {"source_kind": "depth", "accuracy": "absolute", "filtered": False,
                         "stored": "float32 z-depth metres (synthetic)"},
        "calibration_file": "calibration.json",
        "video_segments": segs,
        "depth_chunks": chunks,
        "stats": {"frames": n, "rgb_frames": n, "depth_frames": int(sum(has_depth)), "rgb_writer_dropped": 0,
                  "rgb_source_dropped": 0, "depth_source_dropped": int(n - sum(has_depth)), "duration_s": duration,
                  "thermal_max": 0},
        "checksums": checksums,
        "metadata": metadata,
        "motion_format": {"quaternion": "xyzw", "direction": "device_to_reference",
                          "reference_frame": "z_up", "clock_domain": "host_uptime_s", "hz": 100},
    }
    if meta.get("scene_request"):                           # Scene mode: no selection (SCAN-MODES.md)
        manifest["scan_request"] = {
            "schema": "scanforge-scan-request-v1", "mode": "scene",
            "target": {"id": "scene-1", "kind": "static_world"}, "tracking": {"source": "static_world"},
            "selections": [], "calibration_groups": [{"id": "g1", "frames": "all"}]}
    if meta.get("surface_region"):                          # Surface mode: the phone's rectangle (SCAN-MODES.md)
        first = manifest["seed"]
        region = meta["surface_region"]
        manifest["scan_request"] = {
            "schema": "scanforge-scan-request-v1", "mode": "surface",
            "target": {"id": "surface-1", "kind": "static_world"}, "tracking": {"source": "static_world"},
            "selections": [{"id": "r1", "kind": "rectangle", "frame_id": first["frame_id"], "t": first["t"],
                            "image_revision": "native-v1",
                            "geometry": {"corners": region["corners"], "plane": region["plane"]},
                            "operation": "include", "roles": ["tracking", "output"], "scope": "region"}],
            "calibration_groups": [{"id": "g1", "frames": "all"}]}
    if meta.get("taps"):                                    # several taps: the phone's scan request (SCAN-MODES.md)
        first = manifest["seed"]
        manifest["scan_request"] = {
            "schema": "scanforge-scan-request-v1", "mode": "normal_object",
            "target": {"id": "target-1", "kind": "rigid_object"}, "tracking": {"source": "selections"},
            "selections": [{"id": f"s{k + 1}", "kind": "tap", "frame_id": first["frame_id"], "t": first["t"],
                            "image_revision": "native-v1", "geometry": {"point": [float(x), float(y)]},
                            "operation": "include", "roles": ["tracking", "output"], "scope": "whole_object",
                            "prompt": first["prompt"] if k == 0 else None}
                           for k, (x, y) in enumerate(meta["taps"])],
            "calibration_groups": [{"id": "g1", "frames": "all"}]}
    _json(rec / "manifest.json", manifest)

    # ground truth, next to the recording
    gt.mkdir(parents=True)
    shutil.copytree(raw / "labels", gt / "labels")
    if (raw / "instances").is_dir():
        shutil.copytree(raw / "instances", gt / "instances")
    for name in ("poses.json", "object.ply", "companion.ply", "companion_poses.json", "hand.ply", "hand_poses.json",
                 "scene.ply"):
        if (raw / name).exists():
            shutil.copy2(raw / name, gt / name)
    _json(gt / "meta.json", {
        "scenario": meta.get("scenario"), "object": meta.get("object"), "units": "m", "labels": LABELS,
        "calibration_frames": meta.get("calibration_frames", []), "eval_frames": meta.get("eval_frames", []),
        "events": meta.get("events", []), "up_O": meta.get("up_O", [0.0, 0.0, 1.0]),
        "connectable": meta.get("connectable"), "observability": meta.get("observability"),
        "split": meta.get("split"), "variant": meta.get("variant"), "variant_factors": meta.get("variant_factors"),
        "grips": meta.get("grips", []),
        **({"surface_region": meta["surface_region"]} if meta.get("surface_region") else {}),
        "hand_poses": "hand_poses.json" if (gt / "hand_poses.json").exists() else None,
        "rgb_size": [W, H], "depth_size": [w, h], "K": K, "camera_position": position, "mirrored": mirrored,
        "seed": manifest["seed"], "phases": phases, "frames": n, "recording": "../recording",
        "noise": manifest["synthetic"]["noise"], "noise_seed": seed, "drop_depth_every": drop_depth_every,
        "gap_s": gap, "generator": meta.get("generator"), "edge_options": meta.get("edge_options"),
        # expected presence per frame on the packed clock (null for raws without it, e.g. Blender)
        "frame_presence": [{"id": f["id"], "t": round(float(t_pack[i]), 6), **{k: f[k] for k in PRESENCE_KEYS}}
                           for i, f in enumerate(frames)] if all("target_px" in f for f in frames) else None})
    shutil.rmtree(tmp, ignore_errors=True)
    return out


pack_raw = pack


# ============================================================================ geometry helpers

def _rot(axis, deg: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    th = math.radians(deg)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(th) * k + (1 - math.cos(th)) * (k @ k)


def _T(R=None, t=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def _inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return _T(R.T, -R.T @ t)


def _quat(R: np.ndarray) -> np.ndarray:
    """[x, y, z, w] of a rotation matrix."""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[3] >= 0 else -1)


def _quat_to_R(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _rotvec(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * th / (2 * math.sin(th))


def device_pose(C, P, position: str = "back", roll_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(T_WC, R_WD) for a phone at C held upright in portrait, its camera looking at P
    (world z up). The camera frame follows bundle.R_CAM_FROM_DEVICE."""
    C, P = np.asarray(C, float), np.asarray(P, float)
    f = (P - C) / np.linalg.norm(P - C)
    z_dev = -f if position == "back" else f          # rear camera looks out of the back
    up = np.array([0.0, 0.0, 1.0])
    y_dev = up - (up @ z_dev) * z_dev
    if np.linalg.norm(y_dev) < 1e-6:
        y_dev = np.array([0.0, 1.0, 0.0])
    y_dev /= np.linalg.norm(y_dev)
    x_dev = np.cross(y_dev, z_dev)
    R_WD = np.column_stack([x_dev, y_dev, z_dev]) @ _rot([0, 0, 1], roll_deg)
    R_WC = R_WD @ np.array(R_CAM_FROM_DEVICE[position], dtype=float).T
    return _T(R_WC, C), R_WD


# ============================================================================ renderer

_NEAR = 1e-4


def _hash(ix, iy, iz, seed: int) -> np.ndarray:
    """Integer lattice hash -> [0, 1)."""
    with np.errstate(over="ignore"):
        h = (ix.astype(np.int64).astype(np.uint32) * np.uint32(0x8DA6B343)
             ^ iy.astype(np.int64).astype(np.uint32) * np.uint32(0xD8163841)
             ^ iz.astype(np.int64).astype(np.uint32) * np.uint32(0xCB1AB31F)
             ^ np.uint32((seed * 0x9E3779B1) & 0xFFFFFFFF))
        h ^= h >> np.uint32(16)
        h *= np.uint32(0x7FEB352D)
        h ^= h >> np.uint32(15)
        h *= np.uint32(0x846CA68B)
        h ^= h >> np.uint32(16)
    return h.astype(np.float64) / 4294967296.0


_GRID = 64


@lru_cache(maxsize=1)
def _noise_grid() -> np.ndarray:
    return np.random.default_rng(20261028).random((_GRID,) * 3)


def _vnoise(p: np.ndarray, seed: int) -> np.ndarray:
    """3-D value noise in [0, 1): trilinear samples of one periodic random lattice (one lattice
    cell per unit of ``p``); the seed shifts the sampling position."""
    off = (np.array([0.6180339, 0.4142136, 0.7320508]) * ((seed * 7919) % 10007 + 1)) % _GRID
    return ndimage.map_coordinates(_noise_grid(), (p + off).T, order=1, mode="grid-wrap")


def _fbm(p: np.ndarray, seed: int, octaves: int = 3) -> np.ndarray:
    total, amp, norm = np.zeros(len(p)), 1.0, 0.0
    for k in range(octaves):
        total += amp * _vnoise(p * (2.0 ** k), seed + 17 * k)
        norm += amp
        amp *= 0.5
    return total / norm


def _albedo(tex: dict, p: np.ndarray, face: np.ndarray) -> np.ndarray:
    """Procedural colour in local coordinates (moves with the surface)."""
    kind, seed = tex["kind"], tex.get("seed", 0)
    cols = np.asarray(tex["colors"], dtype=float)
    if kind == "faces":   # box: own colour and motif per face -> visibly asymmetric
        base = cols[face]
        v = _fbm(p * tex.get("freq", 70.0), seed)
        out = base * (0.5 + 0.7 * v)[:, None]
        axis = face // 2
        uv = np.stack([np.where(axis == 0, p[:, 1], p[:, 0]), np.where(axis == 2, p[:, 1], p[:, 2])], axis=1)
        motif = (face + seed % 4) % 4
        fine = _vnoise(p * 160.0, seed + 5)
        stripes = np.sin(2 * np.pi * uv[:, 0] / 0.014 + 4 * v) > 0.35
        cell = np.floor(uv / 0.016)
        cu = _hash(cell[:, 0], cell[:, 1], face.astype(np.float64), seed + 9)
        cv_ = _hash(cell[:, 0], cell[:, 1], face.astype(np.float64), seed + 13)
        centre = (cell + 0.25 + 0.5 * np.stack([cu, cv_], 1)) * 0.016
        dots = np.linalg.norm(uv - centre, axis=1) < 0.0035 + 0.003 * cu
        checker = (np.floor(uv[:, 0] / 0.018) + np.floor(uv[:, 1] / 0.018)) % 2 == 0
        rings = np.sin(2 * np.pi * np.linalg.norm(uv - 0.01, axis=1) / 0.011) > 0.5
        dark = np.select([motif == 0, motif == 1, motif == 2, motif == 3], [stripes, dots, checker, rings])
        out = np.where(dark[:, None], out * 0.35 + 0.05 * fine[:, None], out * (0.85 + 0.3 * fine)[:, None])
    elif kind == "continuous":   # one matte texture in 3-D: no face seams, no repeat at object scale
        hue = np.stack([_fbm(p * 14.0, seed + 31 * c) for c in range(3)], axis=1)
        v = _fbm(p * tex.get("freq", 60.0), seed)
        fine = _vnoise(p * 220.0, seed + 5)
        out = (0.12 + 0.88 * hue) * ((0.45 + 0.8 * v) * (0.85 + 0.3 * fine))[:, None]
        blot = _fbm(p * 140.0, seed + 21, octaves=2)        # dense dark blotches, a few mm, on every face
        out = np.where((blot > 0.6)[:, None], out * 0.3, out)
        cell = np.floor(p / 0.012)                         # dark spots of random size and place (3-D cells)
        r = _hash(cell[:, 0], cell[:, 1], cell[:, 2], seed + 9)
        centre = (cell + 0.25 + 0.5 * np.stack([_hash(cell[:, 0], cell[:, 1], cell[:, 2], seed + 11 + c)
                                               for c in range(3)], axis=1)) * 0.012
        spots = (np.linalg.norm(p - centre, axis=1) < 0.0015 + 0.0025 * r) & (r > 0.3)
        out = np.where(spots[:, None], out * 0.25, out)
    elif kind == "noise":
        v = _fbm(p * tex.get("freq", 30.0), seed)[:, None]
        fine = _vnoise(p * tex.get("freq", 30.0) * 6, seed + 3)[:, None]
        out = (cols[0] * (1 - v) + cols[1] * v) * (0.75 + 0.45 * fine)
    elif kind == "wood":
        warp = _fbm(p * 6.0, seed)
        s = 0.5 + 0.5 * np.sin(2 * np.pi * (p[:, 0] * 40.0 + 3.0 * warp))
        fine = _vnoise(p * 140.0, seed + 1)[:, None]
        out = (cols[0] * (1 - s[:, None]) + cols[1] * s[:, None]) * (0.75 + 0.45 * fine)
    elif kind == "solid":
        out = np.broadcast_to(cols[0], (len(p), 3))
    else:                 # flat: low texture, conspicuous colour (hand proxy)
        out = cols[0] * (0.9 + 0.15 * _fbm(p * 40.0, seed))[:, None]
    return np.clip(out, 0.0, 1.0)


def _hit_box(o, D, size):
    h = np.asarray(size, dtype=float)
    Dn = np.where(np.abs(D) < 1e-12, 1e-12, D)
    t1, t2 = (-h - o) / Dn, (h - o) / Dn
    tmin, tmax = np.minimum(t1, t2), np.maximum(t1, t2)
    ax = tmin.argmax(1)
    r = np.arange(len(D))
    tn, tf = tmin[r, ax], tmax.min(1)
    t = np.where((tn <= tf) & (tn > _NEAR), tn, np.inf)
    s = -np.sign(Dn[r, ax])
    n = np.zeros_like(D)
    n[r, ax] = s
    return t, n, (ax * 2 + (s > 0)).astype(np.int8)


def _hit_cylinder(o, D, size):
    rad, hz = size
    a = D[:, 0] ** 2 + D[:, 1] ** 2
    b = 2 * (o[0] * D[:, 0] + o[1] * D[:, 1])
    c = o[0] ** 2 + o[1] ** 2 - rad * rad
    disc = b * b - 4 * a * c
    with np.errstate(invalid="ignore", divide="ignore"):
        ts = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
        zs = o[2] + ts * D[:, 2]
    t = np.where((disc >= 0) & (a > 1e-12) & (ts > _NEAR) & (np.abs(zs) <= hz), ts, np.inf)
    face = np.zeros(len(D), np.int8)
    Dz = np.where(np.abs(D[:, 2]) < 1e-12, 1e-12, D[:, 2])
    for s, fid in ((1.0, 1), (-1.0, 2)):
        tc = (s * hz - o[2]) / Dz
        x, y = o[0] + tc * D[:, 0], o[1] + tc * D[:, 1]
        ok = (tc > _NEAR) & (x * x + y * y <= rad * rad) & (tc < t)
        t = np.where(ok, tc, t)
        face[ok] = fid
    n = np.zeros_like(D)
    hit = np.isfinite(t)
    p = o + np.where(hit, t, 0)[:, None] * D
    side = hit & (face == 0)
    n[side, 0], n[side, 1] = p[side, 0] / rad, p[side, 1] / rad
    n[face == 1, 2], n[face == 2, 2] = 1.0, -1.0
    return t, n, face


def _hit_ellipsoid(o, D, size):
    r = np.asarray(size, dtype=float)
    o2, D2 = o / r, D / r
    a = (D2 * D2).sum(1)
    b = 2 * (D2 @ o2)
    c = o2 @ o2 - 1
    disc = b * b - 4 * a * c
    t = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
    t = np.where((disc >= 0) & (t > _NEAR), t, np.inf)
    p = o + np.where(np.isfinite(t), t, 0)[:, None] * D
    n = p / r ** 2
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return t, n, np.zeros(len(D), np.int8)


def _hit_rect(o, D, size):
    hx, hy = size
    Dz = np.where(np.abs(D[:, 2]) < 1e-12, 1e-12, D[:, 2])
    t = -o[2] / Dz
    x, y = o[0] + t * D[:, 0], o[1] + t * D[:, 1]
    t = np.where((t > _NEAR) & (np.abs(x) <= hx) & (np.abs(y) <= hy), t, np.inf)
    n = np.zeros_like(D)
    n[:, 2] = 1.0
    return t, n, np.zeros(len(D), np.int8)


def _hit_dome(o, D, size):
    """Inside of a sphere around the scene (room background)."""
    R = size[0]
    a = (D * D).sum(1)
    b = 2 * (D @ o)
    c = o @ o - R * R
    t = (-b + np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
    p = o + t[:, None] * D
    return t, -p / R, np.zeros(len(D), np.int8)


_HIT = {"box": _hit_box, "cylinder": _hit_cylinder, "ellipsoid": _hit_ellipsoid, "rect": _hit_rect, "dome": _hit_dome}


@dataclass
class _Prim:
    kind: str          # box (half extents) | cylinder (radius, half height, axis z) | ellipsoid (radii) | rect | dome
    size: tuple
    body: str          # whose pose it follows
    T_BP: np.ndarray   # primitive in the body frame
    label: int
    tex: dict

    @property
    def radius(self) -> float:
        """Bounding sphere about the local origin (inf: covers the whole view)."""
        if self.kind == "box":
            return float(np.linalg.norm(self.size))
        if self.kind == "cylinder":
            return math.hypot(*self.size)
        return float(max(self.size)) if self.kind == "ellipsoid" else math.inf

    def contains(self, p_local: np.ndarray) -> bool:
        x = np.abs(p_local)
        if self.kind == "box":
            return bool((x <= np.asarray(self.size)).all())
        if self.kind == "cylinder":
            return bool(math.hypot(x[0], x[1]) <= self.size[0] and x[2] <= self.size[1])
        return bool(((p_local / np.asarray(self.size)) ** 2).sum() <= 1) if self.kind == "ellipsoid" else False


_LIGHTS = [(np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7]), 0.6),
           (np.array([0.6, 0.3, 0.5]) / np.linalg.norm([0.6, 0.3, 0.5]), 0.3)]
_AMBIENT = 0.35


def _rays(K: np.ndarray, W: int, H: int) -> np.ndarray:
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)


def _window(radius: float, c: np.ndarray, K: np.ndarray, W: int, H: int):
    """Pixel rows/cols that a bounding sphere (camera-frame centre c) can cover."""
    if not math.isfinite(radius):
        return slice(0, H), slice(0, W)
    x, y, z = c[:3]
    if z + radius <= 1e-3:
        return None
    if z - radius <= 1e-3:
        return slice(0, H), slice(0, W)
    xs = [(x + sx * radius) / (z + sz * radius) for sx in (-1, 1) for sz in (-1, 1)]
    ys = [(y + sy * radius) / (z + sz * radius) for sy in (-1, 1) for sz in (-1, 1)]
    u0, u1 = math.floor(K[0, 0] * min(xs) + K[0, 2]) - 1, math.ceil(K[0, 0] * max(xs) + K[0, 2]) + 2
    v0, v1 = math.floor(K[1, 1] * min(ys) + K[1, 2]) - 1, math.ceil(K[1, 1] * max(ys) + K[1, 2]) + 2
    u0, u1, v0, v1 = max(u0, 0), min(u1, W), max(v0, 0), min(v1, H)
    return (slice(v0, v1), slice(u0, u1)) if u0 < u1 and v0 < v1 else None


def render(prims: list[_Prim], poses: dict, T_WC: np.ndarray, K: np.ndarray, size: tuple[int, int],
           shade: bool = True, rays: np.ndarray | None = None, lights=None):
    """Nearest-hit ray casting. Returns (rgb float HxWx3 in 0..1 | None, z HxW (0 = no hit),
    labels uint8 HxW). Pass 1 finds the nearest primitive per pixel, pass 2 shades each
    primitive's own pixels only."""
    W, H = size
    d = _rays(K, W, H) if rays is None else rays
    zbuf = np.full((H, W), np.inf)
    pid = np.full((H, W), -1, np.int32)
    T_CW = _inv(T_WC)
    T_PC: dict[int, np.ndarray] = {}
    for k, pr in enumerate(prims):
        T_WB = poses.get(pr.body)
        if T_WB is None:
            continue
        T = T_WB @ pr.T_BP
        win = _window(pr.radius, T_CW @ T[:, 3], K, W, H)
        if win is None:
            continue
        rs, cs = win
        T_PC[k] = _inv(T) @ T_WC
        sub = d[rs, cs]
        t = _HIT[pr.kind](T_PC[k][:3, 3], sub.reshape(-1, 3) @ T_PC[k][:3, :3].T, pr.size)[0].reshape(sub.shape[:2])
        zsub = zbuf[rs, cs]
        better = t < zsub
        zsub[better] = t[better]
        pid[rs, cs][better] = k
    labels = np.zeros((H, W), np.uint8)
    rgb = np.zeros((H, W, 3)) if shade else None
    for k in np.unique(pid[pid >= 0]):
        m = pid == k
        pr = prims[k]
        labels[m] = pr.label
        if not shade:
            continue
        o, R_PC = T_PC[k][:3, 3], T_PC[k][:3, :3]
        D = d[m] @ R_PC.T
        _, n, f = _HIT[pr.kind](o, D, pr.size)
        p = o + zbuf[m][:, None] * D
        nW = n @ R_PC          # local normal -> camera frame (R_CP = R_PC^T)
        nW = nW @ T_WC[:3, :3].T
        dW = d[m] @ T_WC[:3, :3].T
        nW[(nW * dW).sum(1) > 0] *= -1          # two-sided surfaces face the camera
        light = _AMBIENT + sum(I * np.clip(nW @ L, 0, None) for L, I in (lights if lights is not None else _LIGHTS))
        albedo = _albedo(pr.tex, p, f)
        rgb[m] = albedo * light[:, None]
    z = np.where(np.isfinite(zbuf), zbuf, 0.0).astype(np.float32)
    return (np.clip(rgb, 0, 1) if shade else None), z, labels


# ============================================================================ scenes

BOX_HALF = (0.045, 0.03, 0.06)      # target: 9 x 6 x 12 cm box, object frame at its centre, +z up
HOLD_Z = 0.17                       # held target centre above the table
_FACE_COLORS = [(0.85, 0.25, 0.15), (0.2, 0.45, 0.85), (0.95, 0.8, 0.2), (0.25, 0.7, 0.35),
                (0.9, 0.9, 0.85), (0.55, 0.3, 0.75)]
_HAND_COLOR = (1.0, 0.1, 0.85)      # conspicuous magenta
# grips: (contact face axis, face sign, finger axis) in the object frame
GRIPS = {"below": (2, -1, 1), "side_x": (0, 1, 1), "back_y": (1, 1, 0)}


@dataclass
class SceneSpec:
    """One synthetic handheld recording. Defaults keep tests fast (~90 frames at 320x240)."""
    scenario: str = "turntable_hand"
    fps: float = 30.0
    settle_s: float = 0.5           # the phone settles for 2 s; shortened for speed
    upright_s: float = 0.5
    scan_s: float = 2.0
    rgb_size: tuple[int, int] = (320, 240)
    depth_size: tuple[int, int] = (64, 48)
    hfov_deg: float = 65.0
    distance_m: float = 0.30
    camera_position: str = "back"
    mirrored: bool = False
    noise: str = "iphone_lidar"
    drop_depth_every: int = 0
    gap_s: float | None = None
    segment_seconds: float = 5.0
    confidence: bool = False
    prompt: str | None = None
    seed: int = 0
    t0: float = 1000.0
    split: str = "dev"
    variant: int = 0               # deterministic factors; dev uses even indices, eval odd
    # Edge cases for the fast pipeline tier. Times are seconds from the first frame, intervals
    # are half-open [t0, t1). The defaults render exactly the plain scenario.
    target_hidden: tuple[tuple[float, float], ...] = ()   # target + tab not rendered at all
    hand_hidden: tuple[tuple[float, float], ...] = ()     # no hand prim (palm, fingers, forearm)
    border_cut: tuple[float, float, float] | None = None  # (t0, t1, fraction of the target width outside)
    exposure: tuple[tuple[float, float, float, float], ...] = ()   # (t0, t1, gain0, gain1) RGB gain ramps
    hand_color: tuple[float, float, float] | None = None   # None: the conspicuous magenta proxy
    # A second selected object beside the target, not touching it (docs/SCAN-MODES.md, multi-tap): "rigid" moves
    # with the target; "independent" also turns and slides on its own during the scan. The recording then carries
    # a two-tap scan request and the truth an instance map (instances/: 1 target, 2 companion).
    companion: str | None = None
    companion_motion: float = 1.0      # scales the independent companion's turn and slide
    # Milestone 2 redesign fixtures (SCAN-MODES.md section 7). The defaults render exactly the fixtures above.
    # companion_path, independent only (u = 0..1 over the scan, k = companion_motion):
    #   turn_slide: turns 120k deg about its own vertical axis and slides 4k cm along y and back (the first fixture);
    #   turn: turns 120k deg in place;   slide: slides 4k cm along y and stays;   drift: 1.5k cm and 8k deg, linear;
    #   return: turns 90k deg and slides 4k cm, then back to where it started;
    #   knock: 3k cm and 30k deg within companion_window of the scan, then stays;
    #   excursion: out to 3k cm and 30k deg and back again, all within companion_window.
    companion_path: str = "turn_slide"
    companion_window: tuple[float, float] = (0.45, 0.55)
    # distinct: the smaller box with its own texture; similar: the target's size, shape and texture (a twin);
    # symmetric: a plain, untextured cylinder (its turn about its axis is unobservable)
    companion_style: str = "distinct"
    companion_gap: float = 0.03        # free space between the two (0 = in contact; then only "slide" moves it)
    companion_hidden: tuple[tuple[float, float], ...] = ()   # companion not rendered (seconds from the first frame)
    # faces: each box face its own colour and motif; continuous: one matte, non-repeating texture across faces
    texture: str = "faces"
    orbit_flip: bool = False
    target_scale: float = 1.0          # the target (body and tab) scaled about its centre (Small mode: 0.25 = 23 x 15 x 30 mm)           # camera_orbit only: the target lies upside down (a flip pass, SCAN-MODES.md M4)


VISIBLE_FRACTION = 0.002            # target_visible / hand_visible: >= 0.2 % of the image
# surface_sweep (Surface mode): the selected table region (world x, y; table top z = 0), relief blocks inside it
# ((centre x, y), (half x, y, z)) and where the box stands, outside the region.
SURFACE_REGION = ((-0.11, -0.07), (0.11, -0.07), (0.11, 0.07), (-0.11, 0.07))
SURFACE_RELIEF = (((-0.05, 0.0), (0.035, 0.025, 0.005)), ((0.05, 0.015), (0.025, 0.02, 0.002)))
SURFACE_BOX_AT = (0.2, 0.16)
SURFACE_DISTANCE = 0.4
# room_walk (Scene mode): a 3.2 x 2.8 m room, 2.2 m high, with shelves and a table; the target box stands on the table
# as a static object to keep; a passer-by crosses during the middle of the walk; the phone walks a loop looking out.
ROOM_HALF = (1.6, 1.4, 1.1)
ROOM_TABLE = ((0.9, 0.6), (0.4, 0.3), 0.75)          # centre, half extents, top height
ROOM_LOOP = (0.55, 1.35)                              # radius, eye height
ROOM_PASSER = ((-1.0, -0.9), (1.0, -0.9), (0.55, 0.85))   # from, to, during these shares of the walk (in view)
FLIP_LIFT = 0.0                     # orbit_flip: the tab sticks out of a side, so the box rests on its top
SEED_MIN_GAIN = 0.75                # the seed tap needs a well exposed frame
_CUT_RAMP_S = 0.15                  # border_cut eases in and out over this long (at most a quarter)


def _inside(intervals, t: float) -> bool:
    return any(a <= t < b for a, b in intervals)


def _exposure_gain(spec: SceneSpec, t: float) -> float:
    """RGB gain at ``t`` seconds from the first frame; overlapping ramps multiply."""
    gain = 1.0
    for a, b, g0, g1 in spec.exposure:
        if a <= t < b:
            gain *= g0 + (g1 - g0) * (t - a) / (b - a)
    return gain


def _cut_weight(spec: SceneSpec, t: float) -> float:
    """0..1: how far the border_cut shift is applied at ``t`` (smooth in and out)."""
    if spec.border_cut is None:
        return 0.0
    a, b, _ = spec.border_cut
    if not a <= t < b:
        return 0.0
    r = min(_CUT_RAMP_S, (b - a) / 4)
    return _ramp(t, a, a + r) - _ramp(t, b - r, b)


def _border_shift(spec: SceneSpec, verts_O: np.ndarray, T_CO: np.ndarray, K: np.ndarray, weight: float,
                  right: bool | None) -> tuple[np.ndarray, bool | None]:
    """(camera-frame translation along x, side): ``weight`` × the shift that puts fraction of the
    target's projected width (its vertices' bbox) past the right (or left) image border;
    ``right=None`` picks the nearer one."""
    p = verts_O @ T_CO[:3, :3].T + T_CO[:3, 3]
    p = p[p[:, 2] > 1e-3]
    if not len(p) or weight <= 0:
        return np.zeros(3), right
    W = 2 * (K[0, 2] + 0.5)
    frac = spec.border_cut[2]

    def outside(dx: float) -> float:    # cut fraction after shifting by dx; increases with |dx|
        u = K[0, 0] * (p[:, 0] + dx) / p[:, 2] + K[0, 2]
        lo, hi = float(u.min()), float(u.max())
        return ((hi - (W - 0.5)) if right else (-0.5 - lo)) / max(hi - lo, 1e-9)

    if right is None:
        u = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]
        right = (u.min() + u.max()) / 2 >= K[0, 2]
    step = (1 if right else -1) * W * float(p[:, 2].max()) / K[0, 0]   # moves every vertex >= W px
    a, b = 0.0, step
    for _ in range(40):                 # bisection: perspective makes the depth of the edge matter
        mid = (a + b) / 2
        a, b = (mid, b) if outside(mid) < frac else (a, mid)
    return np.array([weight * (a + b) / 2, 0.0, 0.0]), right


def _validate_edges(spec: SceneSpec) -> None:
    def ok(x):
        return isinstance(x, (int, float)) and math.isfinite(x)
    for name in ("target_hidden", "hand_hidden"):
        for iv in getattr(spec, name):
            if len(iv) != 2 or not all(map(ok, iv)) or not 0 <= iv[0] < iv[1]:
                raise ValueError(f"{name} intervals must be (t0, t1) with 0 <= t0 < t1, not {iv!r}")
    for iv in spec.exposure:
        if len(iv) != 4 or not all(map(ok, iv)) or not 0 <= iv[0] < iv[1] or min(iv[2:]) < 0:
            raise ValueError(f"exposure ramps must be (t0, t1, gain0, gain1) with 0 <= t0 < t1 and gains >= 0, not {iv!r}")
    bc = spec.border_cut
    if bc is not None and (len(bc) != 3 or not all(map(ok, bc)) or not 0 <= bc[0] < bc[1] or not 0 < bc[2] < 1):
        raise ValueError(f"border_cut must be (t0, t1, fraction) with 0 <= t0 < t1 and 0 < fraction < 1, not {bc!r}")


def _variant(spec: SceneSpec) -> int:
    return 2 * spec.variant + int(spec.split == "eval")


def _half(spec: SceneSpec) -> tuple[float, float, float]:
    v = _variant(spec)
    half = (.045 + .001 * (v % 4), .03 + .001 * ((v // 2) % 5), .06 + .001 * (v % 7))
    k = spec.target_scale
    return half if k == 1.0 else tuple(k * h for h in half)


COMPANION_LABEL = 6                 # render-internal; written as target (1) in labels and as 2 in instances
COMPANION_HALF = (0.03, 0.025, 0.04)
COMPANION_GAP = 0.03                # free space between the target's +x face and the companion's -x face


COMPANION_PATHS = ("turn_slide", "turn", "slide", "drift", "return", "knock", "excursion")
COMPANION_STYLES = ("distinct", "similar", "symmetric")
TEXTURES = ("faces", "continuous")
SYMMETRIC_SIZE = (0.03, 0.04)       # symmetric companion: cylinder radius, half height


def _continuous_tex(seed: int, freq: float) -> dict:
    return {"kind": "continuous", "colors": [], "seed": seed, "freq": freq}


def _companion_half(spec: SceneSpec) -> tuple[float, float, float]:
    if spec.companion_style == "similar":
        return _half(spec)
    if spec.companion_style == "symmetric":
        return (SYMMETRIC_SIZE[0], SYMMETRIC_SIZE[0], SYMMETRIC_SIZE[1])
    return COMPANION_HALF


def _companion_prims(spec: SceneSpec) -> list[_Prim]:
    """A smaller, differently textured box with its own tab, so that its pose is not ambiguous (distinct); the
    target's twin (similar); or a plain cylinder without a tab (symmetric)."""
    if spec.companion_style == "similar":
        return [_Prim(p.kind, p.size, "companion", p.T_BP, COMPANION_LABEL, p.tex) for p in _target_prims(spec)]
    if spec.companion_style == "symmetric":
        return [_Prim("cylinder", SYMMETRIC_SIZE, "companion", _T(), COMPANION_LABEL,
                      {"kind": "solid", "colors": [(0.62, 0.6, 0.58)]})]
    v = _variant(spec)
    colors = np.roll(np.asarray(_FACE_COLORS), (v + 3) % 6, axis=0).tolist()
    tex = ({"kind": "faces", "colors": colors, "seed": spec.seed + 13 + 37 * v, "freq": 55 + v % 11}
           if spec.texture == "faces" else _continuous_tex(spec.seed + 13 + 37 * v, 55 + v % 11))
    body = _Prim("box", COMPANION_HALF, "companion", _T(), COMPANION_LABEL, tex)
    tab = _Prim("box", (.012, .01, .012), "companion", _T(t=[0, COMPANION_HALF[1] + .006, .015]), COMPANION_LABEL, tex)
    return [body, tab]


def _companion_T(spec: SceneSpec, phase: str, u: float) -> np.ndarray:
    """The companion in the target's object frame. Independent: during the scan it moves on its own along
    ``companion_path`` (SceneSpec), which the target's frame cannot explain."""
    T = _T(t=[_half(spec)[0] + spec.companion_gap + _companion_half(spec)[0], 0.0, 0.0])
    if spec.companion == "independent" and phase == "scan":
        k, path, z = spec.companion_motion, spec.companion_path, [0, 0, 1]
        if path == "turn_slide":
            T = T @ _T(_rot(z, 120.0 * k * u), [0.0, 0.04 * k * math.sin(math.pi * u), 0.0])
        elif path == "turn":
            T = T @ _T(_rot(z, 120.0 * k * u))
        elif path == "slide":
            T = T @ _T(t=[0.0, 0.04 * k * _smooth(u), 0.0])
        elif path == "drift":
            T = T @ _T(_rot(z, 8.0 * k * u), [0.0, 0.015 * k * u, 0.0])
        elif path == "return":
            s = math.sin(math.pi * u)
            T = T @ _T(_rot(z, 90.0 * k * s), [0.0, 0.04 * k * s, 0.0])
        elif path == "excursion":
            a, b = spec.companion_window
            s = math.sin(math.pi * min(max((u - a) / (b - a), 0.0), 1.0))
            T = T @ _T(_rot(z, 30.0 * k * s), [0.0, 0.03 * k * s, 0.0])
        else:                                                # knock
            w = _ramp(u, *spec.companion_window)
            T = T @ _T(_rot(z, 30.0 * k * w), [0.0, 0.03 * k * w, 0.0])
    return T


def _validate_companion(spec: SceneSpec) -> None:
    if spec.texture not in TEXTURES:
        raise ValueError(f"texture must be one of {', '.join(TEXTURES)}")
    if spec.companion_path not in COMPANION_PATHS:
        raise ValueError(f"companion_path must be one of {', '.join(COMPANION_PATHS)}")
    if spec.companion_style not in COMPANION_STYLES:
        raise ValueError(f"companion_style must be one of {', '.join(COMPANION_STYLES)}")
    a, b = spec.companion_window
    if not 0 <= a < b <= 1:
        raise ValueError("companion_window must be (a, b) with 0 <= a < b <= 1")
    if not math.isfinite(spec.companion_gap) or spec.companion_gap < 0:
        raise ValueError("companion_gap must be >= 0")
    if spec.companion == "independent" and spec.companion_path != "slide" and spec.companion_gap < 0.015:
        raise ValueError("a companion this close can only slide (a turn would push into the target)")
    for iv in spec.companion_hidden:
        if len(iv) != 2 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in iv) or not 0 <= iv[0] < iv[1]:
            raise ValueError(f"companion_hidden intervals must be (t0, t1) with 0 <= t0 < t1, not {iv!r}")


def _target_prims(spec: SceneSpec) -> list[_Prim]:
    v, half = _variant(spec), _half(spec)
    colors = np.roll(np.asarray(_FACE_COLORS), v % 6, axis=0).tolist()
    freq = 70 + v % 13 if spec.target_scale == 1.0 else (70 + v % 13) / spec.target_scale   # texture scales too
    tex = ({"kind": "faces", "colors": colors, "seed": spec.seed + 7 + 31 * v, "freq": freq}
           if spec.texture == "faces" else _continuous_tex(spec.seed + 7 + 31 * v, freq))
    keyed = spec.scenario in ("feature_covered", "locally_symmetric")
    body = _Prim("cylinder" if keyed else "box", (half[0], half[2]) if keyed else half,
                 "target", _T(), 1, {"kind": "solid", "colors": [colors[0]]} if keyed else tex)
    # A raised, textured tab breaks shape symmetry; covering it makes the cylinder ambiguous.
    k = spec.target_scale
    tab = _Prim("box", (.016 * k, .012 * k, .014 * k), "target",
                _T(t=[0, -(half[0] if keyed else half[1]) - .006 * k, .025 * k]), 1, tex)
    return [body, tab]


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _ramp(u: float, a: float, b: float) -> float:
    return _smooth((u - a) / (b - a))


def _held(yaw: float, tilt: float = 0.0, z: float = HOLD_Z, xy=(0.0, 0.0)) -> np.ndarray:
    """Object pose: tilt about the world x axis (towards / away from the start camera), yaw about up."""
    return _T(_rot([1, 0, 0], tilt) @ _rot([0, 0, 1], yaw), [xy[0], xy[1], z])


def _grip_T(name: str, half=BOX_HALF) -> np.ndarray:
    """Hand frame H in the object frame: origin at the contact face centre, +z into the object,
    +y towards the fingers' face."""
    if name == "feature":
        return _T(t=[0, -half[0] - .032, .025])
    axis, sign, finger = GRIPS[name]
    e = np.eye(3)
    z_h, y_h = -sign * e[axis], e[finger]
    return _T(np.column_stack([np.cross(y_h, z_h), y_h, z_h]), sign * half[axis] * e[axis])


def _hand_prims(body: str, grip: str, half=BOX_HALF, color=None) -> list[_Prim]:
    """Palm, four fingers, thumb and forearm around the grip's contact face (hand frame)."""
    tex = {"kind": "flat", "colors": [color or _HAND_COLOR], "seed": 3}
    if grip == "feature":
        return [_Prim("box", (.025, .012, .022), body, _T(), 2, tex)]
    hy = half[GRIPS[grip][2]]
    out = [_Prim("box", (0.04, hy + 0.012, 0.01), body, _T(t=[0, 0, -0.011]), 2, tex)]
    for x in (-0.027, -0.009, 0.009, 0.027):
        out.append(_Prim("cylinder", (0.0085, 0.03), body, _T(t=[x, hy + 0.0095, 0.02]), 2, tex))
    out.append(_Prim("cylinder", (0.01, 0.022), body, _T(t=[0.0, -(hy + 0.011), 0.012]), 2, tex))
    a = np.array([0.0, -0.35, -1.0])
    a /= np.linalg.norm(a)
    axis = np.cross([0, 0, 1], a)
    R = _rot(axis, math.degrees(math.acos(a[2])))
    out.append(_Prim("cylinder", (0.028, 0.12), body, _T(R, np.array([0, -0.01, -0.02]) + 0.12 * a), 2, tex))
    return out


def _room_prims(spec: SceneSpec) -> list[_Prim]:
    """room_walk: floor, walls, a sky dome over the open top, shelves along two walls, a table; the target stands on it
    (the target prims follow T_WO). A passer-by (label 4, body "occluder") is added when it is in view."""
    s = spec.seed + 31 * _variant(spec)
    hx, hy, hz = ROOM_HALF
    noise = lambda k, a, b, f: {"kind": "noise", "colors": [a, b], "seed": s + k, "freq": f}  # noqa: E731
    prims = [_Prim("dome", (4.0,), "world", _T(), 0, noise(200, (0.7, 0.72, 0.75), (0.85, 0.85, 0.82), 3.0)),
             _Prim("rect", (hx, hy), "world", _T(), 5, {"kind": "wood", "colors": [(0.4, 0.3, 0.2), (0.65, 0.5, 0.35)],
                                                        "seed": s + 201})]
    walls = [((hx, 0, hz), (0.01, hy, hz)), ((-hx, 0, hz), (0.01, hy, hz)), ((0, hy, hz), (hx, 0.01, hz)),
             ((0, -hy, hz), (hx, 0.01, hz))]
    palette = [((0.8, 0.75, 0.6), (0.35, 0.4, 0.5)), ((0.7, 0.8, 0.7), (0.3, 0.35, 0.3)),
               ((0.85, 0.7, 0.7), (0.45, 0.3, 0.3)), ((0.75, 0.75, 0.85), (0.3, 0.3, 0.45))]
    for k, ((x, y, z), half) in enumerate(walls):
        prims.append(_Prim("box", half, "world", _T(t=[x, y, z]), 0, noise(210 + k, *palette[k], 18.0)))
    # shelves: boxes along the +x and -y walls, repeated (repetition is one of Scene's hard cases)
    for k in range(4):
        prims.append(_Prim("box", (0.15, 0.3, 0.45), "world", _T(t=[hx - 0.16, -0.9 + 0.62 * k, 0.45]), 0,
                           {"kind": "faces", "colors": _FACE_COLORS, "seed": s + 230 + k, "freq": 25.0}))
        prims.append(_Prim("box", (0.3, 0.12, 0.35), "world", _T(t=[-1.0 + 0.7 * k, -hy + 0.13, 0.35]), 0,
                           {"kind": "faces", "colors": _FACE_COLORS[::-1], "seed": s + 240 + k, "freq": 25.0}))
    (tx, ty), (thx, thy), top = ROOM_TABLE
    prims.append(_Prim("box", (thx, thy, 0.02), "world", _T(t=[tx, ty, top - 0.02]), 5,
                       {"kind": "wood", "colors": [(0.45, 0.28, 0.14), (0.7, 0.5, 0.3)], "seed": s + 102}))
    prims.append(_Prim("box", (0.03, 0.03, (top - 0.04) / 2), "world", _T(t=[tx, ty, (top - 0.04) / 2]), 5,
                       {"kind": "solid", "colors": [(0.3, 0.2, 0.1)]}))
    prims.extend(_target_prims(spec))
    prims.append(_Prim("cylinder", (0.2, 0.8), "occluder", _T(t=[0, 0, 0.8]), 4,
                       noise(250, (0.2, 0.25, 0.5), (0.6, 0.55, 0.5), 12.0)))
    prims.append(_Prim("ellipsoid", (0.11, 0.11, 0.13), "occluder", _T(t=[0, 0, 1.73]), 4,
                       noise(251, (0.85, 0.65, 0.55), (0.6, 0.45, 0.4), 20.0)))
    return prims


def _static_prims(spec: SceneSpec) -> list[_Prim]:
    if spec.scenario == "room_walk":
        return _room_prims(spec)
    s = spec.seed + 31 * _variant(spec)
    prims = [_Prim("dome", (1.6,), "world", _T(), 0, {"kind": "noise", "colors": [(0.55, 0.6, 0.65), (0.8, 0.75, 0.65)],
                                                       "seed": s + 101, "freq": 4.0}),
             _Prim("rect", (0.45, 0.35), "world", _T(t=[0, 0.05, 0]), 5,
                   {"kind": "wood", "colors": [(0.45, 0.28, 0.14), (0.7, 0.5, 0.3)], "seed": s + 102})]
    prims.extend(_target_prims(spec))
    if spec.scenario == "clutter":
        similar = [_FACE_COLORS[i] for i in (1, 0, 3, 2, 4, 5)]   # same palette, other faces / motifs
        prims.append(_Prim("box", _half(spec), "world", _T(_rot([0, 0, 1], 35 + _variant(spec) % 40), [0.12, 0.13, _half(spec)[2]]), 3,
                           {"kind": "faces", "colors": similar, "seed": s + 8}))
        prims += [_Prim("cylinder", (0.04, 0.05), "world", _T(t=[-0.17, 0.12, 0.05]), 0,
                        {"kind": "noise", "colors": [(0.9, 0.9, 0.9), (0.2, 0.3, 0.6)], "seed": s + 11, "freq": 50.0}),
                  _Prim("ellipsoid", (0.035, 0.035, 0.035), "world", _T(t=[0.05, 0.26, 0.035]), 0,
                        {"kind": "noise", "colors": [(0.95, 0.5, 0.1), (0.6, 0.2, 0.05)], "seed": s + 12, "freq": 60.0}),
                  _Prim("box", (0.09, 0.065, 0.012), "world", _T(_rot([0, 0, 1], 10), [-0.05, 0.3, 0.012]), 0,
                        {"kind": "noise", "colors": [(0.2, 0.5, 0.3), (0.85, 0.85, 0.7)], "seed": s + 13, "freq": 40.0}),
                  _Prim("cylinder", (0.025, 0.09), "world", _T(t=[0.3, 0.05, 0.09]), 0,
                        {"kind": "noise", "colors": [(0.3, 0.15, 0.1), (0.75, 0.6, 0.4)], "seed": s + 14, "freq": 45.0}),
                  _Prim("cylinder", (0.025, 0.11), "occluder", _T(), 4,
                        {"kind": "noise", "colors": [(0.1, 0.55, 0.2), (0.6, 0.9, 0.5)], "seed": s + 15, "freq": 35.0})]
    if spec.scenario == "same_depth_distractor":
        prims.append(_Prim("box", _half(spec), "distractor", _T(), 3,
                           {"kind": "faces", "colors": _FACE_COLORS[::-1], "seed": s + 8}))
    if spec.scenario == "foreground_crossing":
        prims.append(_Prim("box", (.025, .03, .09), "occluder", _T(), 4,
                           {"kind": "noise", "colors": [(0.1, .55, .2), (.6, .9, .5)], "seed": s + 15}))
    if spec.scenario == "feature_covered":
        prims.extend(_hand_prims("feature_hand", "feature", _half(spec), spec.hand_color))
    if spec.scenario == "surface_sweep":                  # relief on the table inside the selected region
        for k, (centre, half) in enumerate(SURFACE_RELIEF):
            prims.append(_Prim("box", half, "world", _T(t=[centre[0], centre[1], half[2]]), 5,
                               {"kind": "noise", "colors": [(0.85, 0.8, 0.7), (0.25, 0.3, 0.45)], "seed": s + 40 + k,
                                "freq": 45.0}))
    return prims


def _tremor(t: float, seed: int, amp_m: float, amp_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Small deterministic hand tremor: (translation, rotation), a few Hz."""
    rng = np.random.default_rng(seed)
    f, ph = rng.uniform(1.5, 4.5, 6), rng.uniform(0, 2 * np.pi, 6)
    s = np.sin(2 * np.pi * f * t + ph)
    return amp_m * s[:3], _rot(s[3:] + 1e-9, amp_deg * float(np.linalg.norm(s[3:]) / math.sqrt(3)))


def _timeline(spec: SceneSpec) -> list[tuple[str, float]]:
    """(phase, u) per frame; u runs 0..1 through the scan phase."""
    n_s, n_u, n_c = (max(0, round(x * spec.fps)) for x in (spec.settle_s, spec.upright_s, spec.scan_s))
    out = [("settle", 0.0)] * n_s + [("upright", 0.0)] * n_u
    out += [("scan", i / max(n_c - 1, 1)) for i in range(n_c)]
    return out


def _state(spec: SceneSpec, phase: str, u: float, t: float) -> dict:
    """Poses of everything at one frame: target, hands (attached or moving), occluder, phone.
    Forearms point down or away from the phone, so a turning hand never sweeps into it."""
    sc = spec.scenario
    half = _half(spec)
    hands: dict[str, tuple[np.ndarray, str]] = {}
    attached: dict[str, str] = {}
    cam = {"az": -90.0, "el": 15.0, "dist": spec.distance_m, "tremor_m": 0.0006, "roll_deg": 0.8}
    occluder = None

    def hand(name, grip, T_WO, d=0.0):  # noqa: E306
        """Hand on the object, or ``d`` metres back from its contact pose (and raised)."""
        hands[name] = (_T(t=[0, 0, 0.6 * d]) @ T_WO @ _grip_T(grip, half) @ _T(t=[0, 0, -d]), grip)
        if d == 0.0:
            attached[name] = grip

    if sc in ("turntable_hand", "both", "clutter"):
        yaw = {"turntable_hand": 360.0, "both": 200.0, "clutter": 270.0}[sc] * u
        tilt = {"turntable_hand": 25.0, "both": 20.0, "clutter": 15.0}[sc] * math.sin(2 * math.pi * u)
        T_WO = _held(yaw, tilt)
        hand("hand0", "below", T_WO)
        if sc == "turntable_hand":
            cam.update(tremor_m=0.0, roll_deg=0.0)            # phone on a stand
        elif sc == "both":
            cam.update(az=-90.0 - 60.0 * u, el=12.0 + 18.0 * u)
        else:
            cam.update(az=-90.0 + 20.0 * math.sin(2 * math.pi * u), el=15.0 + 8.0 * u)
    elif sc == "camera_orbit":
        T_WO = _T(_rot([0, 0, 1], 20.0), [0, 0, half[2]])
        if spec.orbit_flip:                               # turned over where it stood: it rests on its top
            T_WO = _T(_rot([0, 0, 1], 20.0) @ _rot([1, 0, 0], 180.0), [0, 0, half[2] + FLIP_LIFT])
        cam.update(az=-90.0 + 360.0 * u, el=20.0 + 15.0 * math.sin(math.pi * u),
                   dist=spec.distance_m * (1 + 0.08 * math.sin(2 * math.pi * u)))
    elif sc == "regrip":
        # hand0 holds from below, hand1 takes over at the +x side, then the underside is shown
        yaw = 160.0 * _ramp(u, 0.0, 0.4) - 140.0 * _ramp(u, 0.6, 1.0)
        tilt = -40.0 * math.sin(math.pi * _ramp(u, 0.6, 1.0))
        T_WO = _held(yaw, tilt)
        if u <= 0.6:
            hand("hand0", "below", T_WO, 0.25 * _ramp(u, 0.5, 0.6))
        if u >= 0.4:
            hand("hand1", "side_x", T_WO, 0.25 * (1 - _ramp(u, 0.4, 0.5)))
    elif sc in ("setdown", "release_recontact"):
        # held from behind, set down, phone moves round, picked up at the side, turned again
        yaw = 120.0 * _ramp(u, 0.0, 0.2) + 120.0 * _ramp(u, 0.8, 1.0)
        z = HOLD_Z + (half[2] - HOLD_Z) * (_ramp(u, 0.2, 0.3) - _ramp(u, 0.7, 0.8))
        tilt = -30.0 * math.sin(math.pi * _ramp(u, 0.8, 1.0))
        T_WO = _held(yaw, tilt, z)
        if u <= 0.4:
            hand("hand0", "back_y", T_WO, 0.25 * _ramp(u, 0.3, 0.4))
        if u >= 0.6:
            hand("hand1", "side_x", T_WO, 0.25 * (1 - _ramp(u, 0.6, 0.7)))
        cam.update(az=-90.0 + 100.0 * _ramp(u, 0.35, 0.65), el=18.0)
        if sc == "release_recontact":
            cam.update(az=-90.0 + 25.0 * u)
    elif sc == "support_contact":
        z = HOLD_Z + (half[2] - HOLD_Z) * (_ramp(u, .25, .4) - _ramp(u, .65, .85))
        T_WO = _held(35 * u, z=z)
        hand("hand0", "back_y", T_WO)
    elif sc == "underside":
        T_WO = _held(50 * u, -110 * _ramp(u, .35, .75))
        hand("hand0", "side_x", T_WO)
        cam.update(el=5.0)
    elif sc in ("feature_covered", "locally_symmetric"):
        T_WO = _held(180 * _ramp(u, .3, .8) if sc == "locally_symmetric" else 30 * u)
        hand("hand0", "below", T_WO)
        cam.update(tremor_m=0.0, roll_deg=0.0)
    elif sc == "room_walk":
        (tx, ty), _, top = ROOM_TABLE
        T_WO = _T(_rot([0, 0, 1], 20.0), [tx, ty, top + half[2]])
        cam.update(roll_deg=0.5)
        a, b, (u0, u1) = ROOM_PASSER
        if phase == "scan" and u0 <= u <= u1:
            w = (u - u0) / (u1 - u0)
            occluder = _T(_rot([0, 0, 1], 0.0), [a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1]), 0.0])
    elif sc == "surface_sweep":
        # Surface mode: the box stands beside the selected region; the phone sweeps over the region looking down.
        T_WO = _T(_rot([0, 0, 1], 20.0), [SURFACE_BOX_AT[0], SURFACE_BOX_AT[1], half[2]])
        cam.update(az=-90.0 + 50.0 * (u - 0.5), el=62.0, dist=SURFACE_DISTANCE)
    elif sc in ("same_depth_distractor", "foreground_crossing", "exit_reentry", "co_motion"):
        T_WO = _held(65 * u if sc != "co_motion" else 0)
        hand("hand0", "below", T_WO)
        cam.update(tremor_m=0.0, roll_deg=0.0)
    else:
        raise ValueError(f"unknown scenario {sc!r} (have {', '.join(SCENARIOS)})")

    P = T_WO[:3, 3].copy()                                  # the phone follows the nominal position
    if sc == "surface_sweep":                             # ... except over a surface: it looks along the region
        P = np.array([-0.05 + 0.1 * u, 0.01 * math.sin(2 * math.pi * u), 0.0]) if phase == "scan" else np.zeros(3)
    amp = {"settle": 1.0, "upright": 0.3, "scan": 1.0}[phase]
    if attached and sc != "co_motion":                    # held: hand tremor moves object + hands
        dt, dR = _tremor(t, spec.seed + 1, 0.0005 * amp, 0.3 * amp)
        T_WO = _T(dR, dt) @ T_WO
        for name, grip in attached.items():
            hands[name] = (T_WO @ _grip_T(grip, half), grip)
    # Camera path varies independently of the frozen transition times.
    if sc != "co_motion":
        cam["az"] += (_variant(spec) % 11) * math.sin(2 * math.pi * u)
    el, az = math.radians(cam["el"]), math.radians(cam["az"])
    C = P + cam["dist"] * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    if sc == "room_walk":                                 # a loop in the middle of the room, looking out
        r, eye = ROOM_LOOP
        ang = 2 * math.pi * (u if phase == "scan" else 0.0)
        C = np.array([r * math.cos(ang), r * math.sin(ang), eye])
        P = C + np.array([math.cos(ang + 0.5), math.sin(ang + 0.5), -0.35])
    dC, _ = _tremor(t, spec.seed + 2, cam["tremor_m"] * amp, 0.0)
    C = C + dC
    roll = cam["roll_deg"] * amp * math.sin(2 * math.pi * 1.3 * t + spec.seed)
    if sc in ("clutter", "foreground_crossing") and phase == "scan" and 0.35 <= u <= 0.65:
        s = -1 + 2 * (u - 0.35) / 0.3                     # a bottle crosses between phone and target
        lateral = np.cross(P - C, [0, 0, 1])
        lateral /= np.linalg.norm(lateral)
        occluder = _T(t=C + 0.45 * (P - C) + 0.13 * s * lateral)
    extra = {}
    if sc == "same_depth_distractor":
        lateral = np.cross(P - C, [0, 0, 1])
        lateral /= np.linalg.norm(lateral)
        extra["distractor"] = _T(_rot([0, 0, 1], 30 + _variant(spec) % 40),
                                 P + lateral * (.12 + .025 * math.sin(2 * math.pi * u)))
    if sc == "feature_covered" and phase == "scan" and .3 <= u <= .8:
        extra["feature_hand"] = T_WO @ _grip_T("feature", half)
    if sc == "exit_reentry":
        lateral = np.cross(P - C, [0, 0, 1])
        lateral /= np.linalg.norm(lateral)
        shift = _T(t=lateral * .45 * (_ramp(u, .25, .4) - _ramp(u, .6, .8)))
        T_WO = shift @ T_WO
        hands = {name: (shift @ T, grip) for name, (T, grip) in hands.items()}
    if sc == "co_motion":
        shared = _T(_rot([0, 0, 1], (100 + _variant(spec) % 11) * u), [.06 * math.sin(math.pi * u), .03 * u, .02 * u])
        T_WO = shared @ T_WO
        hands = {name: (shared @ T, grip) for name, (T, grip) in hands.items()}
        C, P = (shared[:3, :3] @ p + shared[:3, 3] for p in (C, P))
    return {"T_WO": T_WO, "hands": hands, "attached": attached, "C": C, "P": P,
            "roll": roll, "occluder": occluder, "extra": extra}


def _target_mesh(spec: SceneSpec) -> tuple[np.ndarray, np.ndarray]:
    """Exterior of the body + tab union; internal overlap faces are not ground truth."""
    return _body_tab_mesh(*_target_prims(spec))


def _companion_mesh(spec: SceneSpec) -> tuple[np.ndarray, np.ndarray]:
    """The companion's exterior in the target's object frame (where it rests before any independent motion)."""
    if spec.companion_style == "symmetric":
        import trimesh
        m = trimesh.creation.cylinder(radius=SYMMETRIC_SIZE[0], height=2 * SYMMETRIC_SIZE[1], sections=128)
        v, f = np.asarray(m.vertices), np.asarray(m.faces)
    else:
        v, f = _body_tab_mesh(*_companion_prims(spec))
    T = _companion_T(spec, "settle", 0.0)
    return v @ T[:3, :3].T + T[:3, 3], f


def _body_tab_mesh(body: _Prim, tab: _Prim) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    vertices, faces, indices = [], [], {}

    def polygon(points):
        ids = []
        for p in points:
            key = tuple(np.round(p, 12))
            if key not in indices:
                indices[key] = len(vertices)
                vertices.append(key)
            ids.append(indices[key])
        for i in range(1, len(ids) - 1):
            faces.append([ids[0], ids[i], ids[i + 1]])

    lo, hi = tab.T_BP[:3, 3] - tab.size, tab.T_BP[:3, 3] + tab.size
    if body.kind == "box":
        half = np.asarray(body.size)
        grid = [np.unique([-half[k], half[k], lo[k], hi[k]]) for k in range(3)]
        shape = tuple(len(g) - 1 for g in grid)
        occupied = np.zeros(shape, bool)
        for cell in np.ndindex(shape):
            p = np.array([(grid[k][cell[k]] + grid[k][cell[k] + 1]) / 2 for k in range(3)])
            occupied[cell] = body.contains(p) or tab.contains(p - tab.T_BP[:3, 3])
        for cell in np.ndindex(shape):
            if not occupied[cell]:
                continue
            for axis in range(3):
                other = [k for k in range(3) if k != axis]
                for side in (0, 1):
                    neighbour = list(cell)
                    neighbour[axis] += 2 * side - 1
                    if 0 <= neighbour[axis] < shape[axis] and occupied[tuple(neighbour)]:
                        continue
                    points = []
                    for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        idx = list(cell)
                        idx[axis] += side
                        idx[other[0]] += a
                        idx[other[1]] += b
                        points.append([grid[k][idx[k]] for k in range(3)])
                    polygon(points)
    else:
        # Cut the tab's attachment window out of the cylinder, and close the tab's sides
        # against that same ring. 128 sides keep the analytic/mesh difference below 0.02 mm.
        radius, hz = body.size
        alpha = math.asin(hi[0] / radius)
        angles = np.unique(np.r_[np.linspace(-math.pi, math.pi, 129)[:-1], -math.pi / 2 - alpha, -math.pi / 2 + alpha])
        ring = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
        zs = [-hz, lo[2], hi[2], hz]
        for i, a in enumerate(ring):
            b = ring[(i + 1) % len(ring)]
            in_window = -math.pi / 2 - alpha - 1e-10 <= angles[i] < -math.pi / 2 + alpha - 1e-10
            polygon([[0, 0, -hz], [*b, -hz], [*a, -hz]])
            polygon([[0, 0, hz], [*a, hz], [*b, hz]])
            for layer in range(3):
                if layer == 1 and in_window:
                    continue
                polygon([[*a, zs[layer]], [*b, zs[layer]], [*b, zs[layer + 1]], [*a, zs[layer + 1]]])
            if in_window:
                for z in (lo[2], hi[2]):
                    polygon([[*a, z], [*b, z], [b[0], lo[1], z], [a[0], lo[1], z]])
                polygon([[a[0], lo[1], lo[2]], [b[0], lo[1], lo[2]],
                         [b[0], lo[1], hi[2]], [a[0], lo[1], hi[2]]])
        for x in (lo[0], hi[0]):
            y = -math.sqrt(radius * radius - x * x)
            polygon([[x, y, lo[2]], [x, lo[1], lo[2]], [x, lo[1], hi[2]], [x, y, hi[2]]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.fix_normals()
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def _prim_mesh(pr: _Prim) -> tuple[np.ndarray, np.ndarray]:
    import trimesh
    if pr.kind == "box":
        m = trimesh.creation.box(extents=2 * np.asarray(pr.size))
    elif pr.kind == "cylinder":
        m = trimesh.creation.cylinder(radius=pr.size[0], height=2 * pr.size[1], sections=24)
    else:
        m = trimesh.creation.icosphere(subdivisions=2)
        m.vertices *= np.asarray(pr.size)
    v = np.asarray(m.vertices) @ pr.T_BP[:3, :3].T + pr.T_BP[:3, 3]
    return v, np.asarray(m.faces)


def write_ply(path: Path, vertices: np.ndarray, faces: np.ndarray, vertex_ints: dict[str, np.ndarray] | None = None) -> None:
    """Binary little-endian PLY with optional uint8 vertex properties."""
    vertex_ints = vertex_ints or {}
    dtype = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")] + [(k, "u1") for k in vertex_ints]
    vert = np.zeros(len(vertices), dtype=dtype)
    vert["x"], vert["y"], vert["z"] = vertices.T
    for k, v in vertex_ints.items():
        vert[k] = v
    face = np.zeros(len(faces), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    face["n"], face["i"] = 3, faces
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
              + "".join(f"property uchar {k}\n" for k in vertex_ints)
              + f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(vert.tobytes())
        f.write(face.tobytes())


def _intrinsics(spec: SceneSpec) -> np.ndarray:
    W, H = spec.rgb_size
    fx = (W / 2) / math.tan(math.radians(spec.hfov_deg) / 2)
    return np.array([[fx, 0, (W - 1) / 2], [0, fx, (H - 1) / 2], [0, 0, 1.0]])


def depth_K(K: np.ndarray, rgb_size: tuple[int, int], depth_size: tuple[int, int]) -> np.ndarray:
    """RGB intrinsics scaled to the depth map (same field of view, pixel-centre convention)."""
    sx, sy = depth_size[0] / rgb_size[0], depth_size[1] / rgb_size[1]
    return np.array([[K[0, 0] * sx, 0, (K[0, 2] + 0.5) * sx - 0.5], [0, K[1, 1] * sy, (K[1, 2] + 0.5) * sy - 0.5], [0, 0, 1.0]])


def render_raw(raw_dir: Path, spec: SceneSpec) -> Path:
    """Render ``spec`` into the raw format (no bundle). Returns ``raw_dir``."""
    if spec.scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {spec.scenario!r} (have {', '.join(SCENARIOS)})")
    if spec.camera_position not in R_CAM_FROM_DEVICE:
        raise ValueError("camera_position must be back or front")
    if spec.split not in ("dev", "eval") or not isinstance(spec.variant, int) or spec.variant < 0:
        raise ValueError("split must be dev/eval and variant must be a non-negative integer")
    if not math.isfinite(spec.fps) or spec.fps <= 0:
        raise ValueError("fps must be positive")
    if any(not math.isfinite(s) or s < 0 for s in (spec.settle_s, spec.upright_s, spec.scan_s)):
        raise ValueError("phase durations must be non-negative")
    if any(not isinstance(s, int) or s < 2 for s in (*spec.rgb_size, *spec.depth_size)):
        raise ValueError("image sizes must be positive integer pairs")
    if any(s % 2 for s in spec.rgb_size):
        raise ValueError("HEVC yuv420 requires even RGB dimensions")
    if not 0 < spec.hfov_deg < 180 or spec.distance_m <= 0:
        raise ValueError("field of view and camera distance must be positive")
    _validate_edges(spec)
    if spec.companion not in (None, "rigid", "independent"):
        raise ValueError("companion must be None, 'rigid' or 'independent'")
    _validate_companion(spec)
    raw = Path(raw_dir)
    shutil.rmtree(raw, ignore_errors=True)
    for sub in ("rgb", "depth", "labels") + (("instances",) if spec.companion else ()):
        (raw / sub).mkdir(parents=True)
    (W, H), (w, h) = spec.rgb_size, spec.depth_size
    K = _intrinsics(spec)
    Kd = depth_K(K, spec.rgb_size, spec.depth_size)
    rays_rgb, rays_d = _rays(K, W, H), _rays(Kd, w, h)
    prims = _static_prims(spec) + (_companion_prims(spec) if spec.companion else [])
    v = _variant(spec)
    light_R = _rot([0, 0, 1], v * 13 % 120)
    lights = [(light_R @ L, I * (1 - .02 * (v % 4))) for L, I in _LIGHTS]
    timeline = _timeline(spec)
    n = len(timeline)
    if n == 0:
        raise ValueError("the scene has no frames")
    frames, poses_out, grip_frames, hand_poses, companion_poses = [], [], {}, [], []
    prims_by_hand: dict[str, list[_Prim]] = {}   # each hand body keeps one grip shape
    verts_O = _target_mesh(spec)[0] if spec.border_cut is not None else None
    cut_right = None            # one side for the whole cut, chosen at its first frame
    for i, (phase, u) in enumerate(timeline):
        t = spec.t0 + i / spec.fps
        t_rel = i / spec.fps
        st = _state(spec, phase, u, t)
        weight = _cut_weight(spec, t_rel)
        if weight > 0:
            # Shift target + hands sideways in the image plane; the phone stays where it was.
            T_WC0, _ = device_pose(st["C"], st["P"], spec.camera_position, st["roll"])
            dx, cut_right = _border_shift(spec, verts_O, _inv(T_WC0) @ st["T_WO"], K, weight, cut_right)
            shift = _T(t=T_WC0[:3, :3] @ dx)
            st["T_WO"] = shift @ st["T_WO"]
            st["hands"] = {name: (shift @ T, grip) for name, (T, grip) in st["hands"].items()}
            st["extra"] = {name: (shift @ T if name == "feature_hand" else T) for name, T in st["extra"].items()}
        for name, (_, grip) in st["hands"].items():
            prims_by_hand.setdefault(name, _hand_prims(name, grip, _half(spec), spec.hand_color))
        for name, grip in st["attached"].items():
            grip_frames.setdefault((name, grip), []).append(i)
        actual_hands = dict(st["hands"])
        if "feature_hand" in st["extra"]:
            actual_hands["feature_hand"] = (st["extra"]["feature_hand"], "feature")
            grip_frames.setdefault(("feature_hand", "feature"), []).append(i)
        hand_poses.append({"id": i, "hands": [
            {"hand": name, "name": grip, "T_OH": (_inv(st["T_WO"]) @ T).ravel().tolist()}
            for name, (T, grip) in actual_hands.items()]})
        T_WC, R_WD = device_pose(st["C"], st["P"], spec.camera_position, st["roll"])
        body = {"world": np.eye(4), "target": st["T_WO"], "occluder": st["occluder"],
                **{name: T for name, (T, _) in st["hands"].items()}, **st["extra"]}
        if spec.companion:
            T_OC2 = _companion_T(spec, phase, u)
            body["companion"] = st["T_WO"] @ T_OC2
            companion_poses.append({"id": i, "T_O_companion": [float(x) for x in T_OC2.ravel()]})
        scene = prims + [p for ps in prims_by_hand.values() for p in ps]
        target_hidden, hand_hidden = _inside(spec.target_hidden, t_rel), _inside(spec.hand_hidden, t_rel)
        if target_hidden or hand_hidden:
            scene = [p for p in scene if not (target_hidden and p.label == 1 or hand_hidden and p.label == 2)]
        companion_hidden = bool(spec.companion) and _inside(spec.companion_hidden, t_rel)
        if companion_hidden:
            scene = [p for p in scene if p.label != COMPANION_LABEL]
        for pr in scene:
            if body.get(pr.body) is not None:
                local = _inv(body[pr.body] @ pr.T_BP) @ np.append(st["C"], 1.0)
                if pr.contains(local[:3]):
                    raise RuntimeError(f"frame {i}: the phone is inside a {pr.kind} ({pr.body})")
        rgb, _, labels = render(scene, body, T_WC, K, (W, H), rays=rays_rgb, lights=lights)
        if spec.companion:                                  # both selected objects are the target in the labels
            instances = np.where(labels == 1, 1, np.where(labels == COMPANION_LABEL, 2, 0)).astype(np.uint8)
            cv2.imwrite(str(raw / "instances" / f"f_{i:06d}.png"), instances)
            labels = np.where(labels == COMPANION_LABEL, 1, labels).astype(np.uint8)
        _, z, _ = render(scene, body, T_WC, Kd, (w, h), shade=False, rays=rays_d)
        noise = np.random.default_rng([spec.seed, 7, i]).normal(0, 1.0, rgb.shape)   # sensor noise, ~1 level
        gain = _exposure_gain(spec, t_rel)
        img = np.clip((rgb * gain if gain != 1.0 else rgb) * 255 + noise, 0, 255).astype(np.uint8)
        cv2.imwrite(str(raw / "rgb" / f"f_{i:06d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(raw / "labels" / f"f_{i:06d}.png"), labels)
        np.save(raw / "depth" / f"f_{i:06d}.npy", z)
        ys, xs = np.nonzero(labels == 1)
        roi = ([round(xs.min() / W, 5), round(ys.min() / H, 5), round((xs.max() + 1) / W, 5), round((ys.max() + 1) / H, 5)]
               if len(xs) >= 30 else None)
        g = R_WD.T @ np.array([0.0, 0.0, -1.0])
        target_px, hand_px = len(xs), int((labels == 2).sum())
        edge = labels == 1
        touches = bool(edge[0].any() or edge[-1].any() or edge[:, 0].any() or edge[:, -1].any())
        frames.append({"id": i, "t": round(t, 6), "gravity_dev": [round(float(x), 7) for x in g],
                       "attitude": [round(float(x), 8) for x in _quat(R_WD)], "roi": roi, "phase": phase,
                       "target_px": target_px, "hand_px": hand_px,
                       "target_visible": target_px >= VISIBLE_FRACTION * W * H,
                       "hand_visible": hand_px >= VISIBLE_FRACTION * W * H,
                       "border_cut": touches, "exposure_gain": round(gain, 6),
                       "target_hidden": target_hidden, "hand_hidden": hand_hidden,
                       **({"companion_hidden": companion_hidden} if spec.companion_hidden else {})})
        poses_out.append({"id": i, "T_CO": [float(x) for x in (_inv(T_WC) @ st["T_WO"]).ravel()],
                          "T_WC": [float(x) for x in T_WC.ravel()], "T_WO": [float(x) for x in st["T_WO"].ravel()]})

    # seed: the most interior target pixel in the middle of the settle phase (the tap). If the
    # target is hidden, dark or cut by the border there, the first good frame of the scan phase.
    settle = [f for f in frames if f["phase"] == "settle"] or frames[:1]
    first_scan = next((f["id"] for f in frames if f["phase"] == "scan"), 0)
    order = [settle[len(settle) // 2]] + frames[first_scan:] + frames[:first_scan]
    seed_f = next((f for f in order if f["target_visible"] and not f["border_cut"]
                   and f["exposure_gain"] >= SEED_MIN_GAIN), None)
    if seed_f is None and spec.scenario not in ("surface_sweep", "room_walk"):
        raise ValueError("no frame shows the target visible, well exposed and inside the image for the seed tap")
    def interior(mask):
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
        sy, sx = np.unravel_index(int(dist.argmax()), dist.shape)
        return round((sx + 0.5) / W, 6), round((sy + 0.5) / H, 6), float(dist.max())

    taps = None
    surface_region = None
    if spec.scenario == "room_walk":                        # Scene: no tap; the seed is the anchor frame's centre
        seed_f = settle[len(settle) // 2]
        x, y = 0.5, 0.5
        meta_scene = True
    else:
        meta_scene = False
    if spec.scenario == "room_walk":
        pass
    elif spec.scenario == "surface_sweep":                  # the rectangle on the settle frame; the seed at its centre
        if spec.mirrored or spec.camera_position != "back":
            raise ValueError("surface_sweep is rendered for the back camera, unmirrored")
        seed_f = settle[len(settle) // 2]
        T_CW = _inv(np.asarray(poses_out[seed_f["id"]]["T_WC"]).reshape(4, 4))
        world = np.array([[x, y, 0.0] for x, y in SURFACE_REGION])
        cam_pts = world @ T_CW[:3, :3].T + T_CW[:3, 3]
        uv = cam_pts @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        corners = [[round((u_ + 0.5) / W, 6), round((v_ + 0.5) / H, 6)] for u_, v_ in uv]
        if not all(0 <= c <= 1 for xy in corners for c in xy):
            raise ValueError("the surface region does not fit the seed frame")
        normal = T_CW[:3, :3] @ np.array([0.0, 0.0, 1.0])
        offset = float(normal @ T_CW[:3, 3])               # n . x = d for camera points x on the table plane
        surface_region = {"corners": corners, "corners_world": world.tolist(), "relief": [list(c) + list(h) for c, h in SURFACE_RELIEF],
                          "plane": {"frame": "camera", "normal": [float(v_) for v_ in normal], "offset_m": offset,
                                    "rms_m": 0.0, "inlier_fraction": 1.0, "points": 3}}
        x, y = (round(float(np.mean([c[0] for c in corners])), 6), round(float(np.mean([c[1] for c in corners])), 6))
    elif spec.companion:                                    # the seed on the target, a second tap on the companion
        inst = cv2.imread(str(raw / "instances" / f"f_{seed_f['id']:06d}.png"), cv2.IMREAD_UNCHANGED)
        x, y, _ = interior(inst == 1)
        cx, cy, depth_px = interior(inst == 2)
        if depth_px < 3:
            raise ValueError("the companion is not visible on the seed frame")
        taps = [[x, y], [cx, cy]]
    else:
        x, y, _ = interior(cv2.imread(str(raw / "labels" / f"f_{seed_f['id']:06d}.png"), cv2.IMREAD_UNCHANGED) == 1)
    seed = {"frame_id": seed_f["id"], "x": x, "y": y, "prompt": spec.prompt}
    phases, dt = [], 1.0 / spec.fps
    for name in ("settle", "upright", "scan"):
        ids = [f["id"] for f in frames if f["phase"] == name]
        if ids:
            phases.append({"name": name, "t0": round(spec.t0 + (ids[0] - 0.5) * dt, 6),
                           "t1": round(spec.t0 + (ids[-1] + 0.5) * dt, 6)})
    scan = [i for i, (p, _) in enumerate(timeline) if p == "scan"]
    events = EVENTS.get(spec.scenario, [])
    pre_event = min((a for _, a, _ in events), default=1.0)
    window = [i for i in scan if not events or timeline[i][1] < pre_event]
    if not window:
        window = [i for i, (phase, _) in enumerate(timeline) if phase != "scan"]
    calib = sorted({window[round(k * (len(window) - 1) / 4)] for k in range(5)}) if window else []
    ev = []
    for name, a, b in events:
        ids = [i for i in scan if a <= timeline[i][1] <= b]
        if ids:
            # One alignment for the whole clip, never fitted again after a grip change.
            ev.append({"name": name, "frames": [ids[0], ids[-1]], "calibration_frames": calib,
                       "observability": "ambiguous" if spec.scenario in AMBIGUOUS else "connectable"})
    grips = []
    for g, ((name, grip), ids) in enumerate(sorted(grip_frames.items(), key=lambda kv: kv[1][0])):
        grips.append({"grip": g, "hand": name, "name": grip, "frames": [ids[0], ids[-1]],
                      "T_OH": [float(x) for x in _grip_T(grip, _half(spec)).ravel()]})
    meta = {
        "format": RAW_FORMAT, "version": 1, "generator": "scanforge synthetic.py (CPU procedural ray casting)",
        "scenario": spec.scenario, "object": f"keyed_{'cylinder' if spec.scenario in ('feature_covered', 'locally_symmetric') else 'box'}_{v}",
        "prompt": spec.prompt, "fps": spec.fps,
        "rgb_size": [W, H], "depth_size": [w, h], "K": [float(x) for x in K.ravel()],
        "camera_position": spec.camera_position, "mirrored": spec.mirrored, "seed": seed, "phases": phases,
        "calibration_frames": calib, "eval_frames": [i for i in scan if i not in calib], "events": ev,
        "up_O": [0.0, 0.0, 1.0], "connectable": spec.scenario not in AMBIGUOUS,
        "observability": "ambiguous" if spec.scenario in AMBIGUOUS else "connectable",
        "split": spec.split, "variant": spec.variant, "grips": grips,
        "variant_factors": {"object": list(_half(spec)), "material": {"seed": spec.seed + 7 + 31 * v, "palette": v % 6},
                            "distractor": {"seed": spec.seed + 31 * v + 8, "yaw": 35 + v % 40},
                            "motion": {"azimuth_amplitude_deg": v % 11},
                            "lighting": [{"direction": L.tolist(), "intensity": I} for L, I in lights]},
        "object_half_extents_m": list(_half(spec)),
        "edge_options": {"target_hidden": [list(x) for x in spec.target_hidden],
                         "hand_hidden": [list(x) for x in spec.hand_hidden],
                         "border_cut": list(spec.border_cut) if spec.border_cut else None,
                         "exposure": [list(x) for x in spec.exposure]},
        "frames": [{k: v for k, v in f.items() if k != "phase"} for f in frames],
    }
    if surface_region is not None:
        meta["surface_region"] = surface_region
    if meta_scene:
        meta["scene_request"] = True
    if taps is not None:
        meta["taps"] = taps
        meta["companion"] = {"motion": spec.companion, "half_extents_m": list(_companion_half(spec)),
                             "T_O_companion": [float(x) for x in _companion_T(spec, "settle", 0.0).ravel()]}
        defaults = SceneSpec()
        extra = {name: getattr(spec, name) for name in ("companion_motion", "companion_path", "companion_window",
                                                         "companion_style", "companion_gap", "companion_hidden")
                 if getattr(spec, name) != getattr(defaults, name)}
        if extra:                                           # the redesign's fixtures; earlier ones stay unchanged
            meta["companion"].update({k: ([list(x) for x in v] if k == "companion_hidden" else
                                          list(v) if isinstance(v, tuple) else v) for k, v in extra.items()})
    if spec.texture != "faces":
        meta["texture"] = spec.texture
    if spec.orbit_flip:
        meta["orbit_flip"] = True
    if spec.target_scale != 1.0:
        meta["target_scale"] = spec.target_scale
    (raw / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (raw / "poses.json").write_text(json.dumps({"frames": poses_out}), encoding="utf-8")
    grip_ids = {(g["hand"], g["name"]): g["grip"] for g in grips}
    for frame in hand_poses:
        for hnd in frame["hands"]:
            hnd["grip"] = grip_ids[(hnd["hand"], hnd.pop("name"))]
    _json(raw / "hand_poses.json", {"frames": hand_poses})
    write_ply(raw / "object.ply", *_target_mesh(spec))
    if spec.scenario == "room_walk":                        # every static surface of the room, world frame
        T_WO0 = np.asarray(poses_out[0]["T_WO"]).reshape(4, 4)
        verts, faces, offset = [], [], 0
        for pr in _room_prims(spec):
            if pr.body == "occluder" or pr.kind == "dome":
                continue
            if pr.kind == "rect":                           # the floor: a flat rectangle at its frame's z = 0
                hx, hy = pr.size
                v = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]], float)
                v = v @ pr.T_BP[:3, :3].T + pr.T_BP[:3, 3]
                f = np.array([[0, 1, 2], [0, 2, 3]])
            else:
                v, f = _prim_mesh(pr)                       # in the body frame (T_BP applied)
            T = T_WO0 if pr.body == "target" else np.eye(4)
            verts.append(v @ T[:3, :3].T + T[:3, 3])
            faces.append(f + offset)
            offset += len(v)
        write_ply(raw / "scene.ply", np.concatenate(verts), np.concatenate(faces))
    if spec.companion:
        write_ply(raw / "companion.ply", *_companion_mesh(spec))
        _json(raw / "companion_poses.json", {"frame": "target object frame O", "frames": companion_poses})
    if grips:
        verts, faces, tags, offset = [], [], [], 0
        for g in grips:
            T_OH = np.asarray(g["T_OH"]).reshape(4, 4)
            for pr in _hand_prims("hand", g["name"], _half(spec), spec.hand_color):
                v, f = _prim_mesh(pr)
                verts.append(v @ T_OH[:3, :3].T + T_OH[:3, 3])
                faces.append(f + offset)
                tags.append(np.full(len(v), g["grip"], np.uint8))
                offset += len(v)
        write_ply(raw / "hand.ply", np.concatenate(verts), np.concatenate(faces), {"grip": np.concatenate(tags)})
    return raw


def make_scene(out_dir: Path, spec: SceneSpec | None = None, keep_raw: bool = True) -> Path:
    """Render ``spec`` into ``<out>/raw`` and pack it into ``<out>/recording`` + ``<out>/gt``.
    Returns ``out``."""
    spec = spec or SceneSpec()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = render_raw(out / "raw", spec)
    pack(raw, out, noise=spec.noise, drop_depth_every=spec.drop_depth_every, gap=spec.gap_s,
         segment_seconds=spec.segment_seconds, seed=spec.seed, confidence=spec.confidence)
    if not keep_raw:
        shutil.rmtree(raw, ignore_errors=True)
    return out


# Fast pipeline tier: 3 s at 30 fps (settle 0.5 s, upright 0.5 s, scan 2 s from t = 1 s), 320x240.
EDGE_CASES: dict[str, SceneSpec] = {
    "empty_start": SceneSpec(target_hidden=((0.0, 1.0),), hand_hidden=((0.0, 0.5),)),
    "leave_return": SceneSpec(scenario="camera_orbit", target_hidden=((1.5, 2.2),)),
    "no_hand": SceneSpec(scenario="camera_orbit"),
    "hand_only": SceneSpec(target_hidden=((1.3, 2.4),)),
    "hand_object": SceneSpec(),
    "background_only": SceneSpec(target_hidden=((1.5, 2.2),), hand_hidden=((1.5, 2.2),)),
    "border_cut": SceneSpec(border_cut=(1.4, 2.4, 0.4)),
    "dark": SceneSpec(exposure=((0.0, 0.5, 0.05, 1.0), (2.0, 2.3, 0.1, 0.1))),
}


# ============================================================================ CLI

def _floats(text: str, n: int) -> tuple[tuple[float, ...], ...]:
    """'0:1,2:2.5' -> ((0, 1), (2, 2.5)); every item has ``n`` colon-separated numbers."""
    out = []
    for item in filter(None, (s.strip() for s in text.split(","))):
        parts = item.split(":")
        if len(parts) != n:
            raise argparse.ArgumentTypeError(f"{item!r}: expected {n} numbers separated by ':'")
        try:
            out.append(tuple(float(x) for x in parts))
        except ValueError as e:
            raise argparse.ArgumentTypeError(f"{item!r}: {e}") from None
    return tuple(out)

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scanforge_server.handheld.synthetic", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="raw frames -> <out>/recording (bundle v1) + <out>/gt")
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    m = sub.add_parser("make", help="render a procedural scene and pack it")
    m.add_argument("out", type=Path)
    m.add_argument("--scenario", choices=SCENARIOS, default="turntable_hand")
    m.add_argument("--fps", type=float, default=30.0)
    m.add_argument("--scan-s", type=float, default=2.0)
    m.add_argument("--settle-s", type=float, default=0.5)
    m.add_argument("--upright-s", type=float, default=0.5)
    m.add_argument("--size", type=int, nargs=2, default=(320, 240), metavar=("W", "H"))
    m.add_argument("--depth-size", type=int, nargs=2, default=(64, 48), metavar=("W", "H"))
    m.add_argument("--front", action="store_true", help="front (TrueDepth) camera")
    m.add_argument("--mirrored", action="store_true")
    m.add_argument("--prompt")
    m.add_argument("--split", choices=("dev", "eval"), default="dev")
    m.add_argument("--variant", type=int, default=0)
    m.add_argument("--edge-case", choices=sorted(EDGE_CASES), help="start from an EDGE_CASES preset; "
                   "options given explicitly override it")
    m.add_argument("--target-hidden", type=lambda s: _floats(s, 2), default=(), metavar="T0:T1,...",
                   help="seconds from the start during which the target is not rendered")
    m.add_argument("--hand-hidden", type=lambda s: _floats(s, 2), default=(), metavar="T0:T1,...")
    m.add_argument("--border-cut", type=lambda s: _floats(s, 3)[0], default=None, metavar="T0:T1:FRACTION")
    m.add_argument("--exposure", type=lambda s: _floats(s, 4), default=(), metavar="T0:T1:G0:G1,...")
    for q in (p, m):
        q.add_argument("--noise", choices=sorted(NOISE_PRESETS), default="iphone_lidar")
        q.add_argument("--drop-depth", type=int, default=0, metavar="N", help="drop the depth of every Nth frame")
        q.add_argument("--gap", type=float, default=None, metavar="S", help="insert an S-second capture stall")
        q.add_argument("--segment-seconds", type=float, default=5.0)
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--confidence", action="store_true", help="also write confidence chunks")
    a = ap.parse_args(argv)
    if a.cmd == "pack":
        out = pack(a.raw, a.out, noise=a.noise, drop_depth_every=a.drop_depth, gap=a.gap,
                   segment_seconds=a.segment_seconds, seed=a.seed, confidence=a.confidence)
    else:
        fields = {"scenario": "scenario", "fps": "fps", "scan_s": "scan_s", "settle_s": "settle_s",
                  "upright_s": "upright_s", "size": "rgb_size", "depth_size": "depth_size", "front": "camera_position",
                  "mirrored": "mirrored", "prompt": "prompt", "noise": "noise", "drop_depth": "drop_depth_every",
                  "gap": "gap_s", "segment_seconds": "segment_seconds", "seed": "seed", "confidence": "confidence",
                  "split": "split", "variant": "variant", "target_hidden": "target_hidden",
                  "hand_hidden": "hand_hidden", "border_cut": "border_cut", "exposure": "exposure"}
        convert = {"size": tuple, "depth_size": tuple, "front": lambda x: "front" if x else "back"}
        given = {dest: v for dest, v in vars(a).items() if dest in fields
                 and (a.edge_case is None or v != m.get_default(dest))}
        spec = dataclasses.replace(EDGE_CASES[a.edge_case] if a.edge_case else SceneSpec(),
                                   **{fields[d]: convert.get(d, lambda x: x)(v) for d, v in given.items()})
        out = make_scene(a.out, spec)
    print(out / "recording")
    return 0


if __name__ == "__main__":
    sys.exit(main())
