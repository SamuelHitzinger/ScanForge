"""Reader and checker for "scanforge-rgbd" v1 recordings (iOS Sensor Lab and handheld scans).

Written by ScanForge/Lab/RGBDRecordingWriter.swift. Folder layout:

  manifest.json         status ("recording" | "complete" | "interrupted" | "failed"), mode, device,
                        tags, settings, depth_source, video_segments[], depth_chunks[], stats
  frames.jsonl          one line per frame: id, t_rgb, seg, seg_frame, t_depth, chunk, chunk_frame,
                        K (3x3 row-major, RGB pixels of K_ref = [w, h]), exposure_s, iso,
                        lens_position, thermal, ARKit only: arkit_camera_to_world, arkit_tracking
  motion.jsonl          CoreMotion: t, q [x,y,z,w], gravity, rot_rate, user_acc (100 Hz)
  calibration.json      AVCameraCalibrationData of the first depth frame (intrinsics with their
                        reference size, extrinsics, distortion LUTs) or an ARKit note
  capabilities.json     the phone's camera/depth format report
  video/seg_NNNN.mov    HEVC, frames appended in order without reordering; ``seg_frame`` is the
                        decode index inside the segment, ``t_rgb`` its presentation time
  depth/chunk_NNNN.bin  raw DEFLATE (zlib wbits=-15) of ``frames`` consecutive float32 LE z-depth
                        maps in metres, row-major ``height`` x ``width``; <=0 or non-finite = invalid
  conf/chunk_NNNN.bin   same for uint8 confidence (0 low, 1 medium, 2 high; ARKit only)

All timestamps are seconds of host uptime (the same clock for video, depth and motion).
Frames are in the sensor's native landscape orientation.

Handheld recordings (``capture_mode: "handheld"``, docs/HANDHELD-IMPL.md §2) add:

  manifest.json   capture_mode, clock_domain ("host_uptime_s"), app {version, build},
                  seed {frame_id, x, y, t, prompt, roi}: the tap on the target, normalised
                    (x+0.5)/width, (y+0.5)/height in the native, top-left-origin image,
                  phases [{name: settle | upright | scan, t0, t1}],
                  rgb_format {codec, lossy, width, height, fps, stabilization, camera,
                              auto_macro, locks {focus, exposure, white_balance, t_locked}},
                  depth_format {units, type z | range | disparity, dtype, invalid, accuracy,
                                filtered, registered_to_rgb, confidence, width, height, fps},
                  orientation {sensor, mirrored, interface, camera_position back | front},
                  size_estimate, stop_reason,
                  checksums {path: sha256 hex | {"sha256", "bytes"}}: payloads and metadata
                    files; the {"sha256", "bytes"} form hashes the first ``bytes`` of
                    an append-only file (frames/motion) as of an interrupted checkpoint
                  depth_chunks[i].sha256 (+ conf_sha256), video_segments[i].sha256
                  metadata {"frames.jsonl": {bytes, lines, sha256},
                            "motion.jsonl": {bytes, lines, sha256},
                            "calibration.json": {sha256}} at every checkpoint. Interrupted
                    readers consume only these prefixes and omit unpublished RGB/depth halves.
  frames.jsonl    + attitude [x,y,z,w] (nearest CoreMotion sample), gravity [x,y,z] (device
                  frame, g), roi [x0,y0,x1,y1] (normalised; tracker feedback, never a mask),
                  rgb_dropped / depth_missing flags when that half is absent
  calibration.json + rectified (false: frames are not undistorted), depth_to_rgb (16 floats)

Mirroring: with ``orientation.mirrored`` the stored pixels (video, depth, confidence) are
flipped left-right; K, seed and roi always describe the native, unmirrored image.
Lab recordings (no capture_mode) stay valid without any of these fields.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import zipfile
import zlib

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from scanforge_server.tools import ToolError
from .capture_calibration import CalibrationResolver
from .capture_cadence import capture_cadence

FORMAT = "scanforge-rgbd"
VERSION = 1
MAX_UNPACKED = 8 * 1024**3
MAX_FILES = 20_000
MAX_CHUNK_DECODED = 512 * 1024**2   # one depth chunk after decompression
MAX_SIDE = 8192
MAX_CHUNK_FRAMES = 1000
# Manifest paths must be exactly these (no traversal out of the recording folder).
_PATHS = {"depth": re.compile(r"^depth/chunk_\d{4,6}\.bin$"), "conf": re.compile(r"^conf/chunk_\d{4,6}\.bin$"),
          "video": re.compile(r"^video/seg_\d{4,6}\.mov$")}
_META_FILES = ("frames.jsonl", "motion.jsonl", "calibration.json", "capabilities.json")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

CAPTURE_MODES = ("lab", "handheld")
STOP_REASONS = ("user", "target_lost", "thermal", "storage", "time_limit", "interrupted", "failed")
DEPTH_TYPES = {"z": "m", "range": "m", "disparity": "1/m"}   # type -> units
# CoreMotion device frame (x right edge, y top, z out of the screen) -> OpenCV frame of the
# native landscape image: v_cam = R @ v_dev. Front = unmirrored image; derived, not yet
# verified on the device (E0).
R_CAM_FROM_DEVICE = {"back": [[0, -1, 0], [-1, 0, 0], [0, 0, -1]], "front": [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]}

_W_UNFINISHED = "Recording was not finished (status 'recording'); treated as interrupted."
_W_INTERRUPTED = "Recording was interrupted; data up to the last checkpoint is usable."


class BundleError(Exception):
    pass


def find_root(path: Path) -> Path:
    """The folder that contains manifest.json (the zip holds one top-level folder)."""
    path = Path(path)
    if (path / "manifest.json").exists():
        return path
    for candidate in sorted(path.rglob("manifest.json")):
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("format") == FORMAT:
            return candidate.parent
    raise BundleError(f"No {FORMAT} manifest.json under {path}")


def extract_zip(archive: Path, dest: Path) -> Path:
    """Safe extraction (no path traversal, bounded size); returns the bundle root."""
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    base = dest.resolve()
    try:
        z = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as e:
        raise BundleError(f"Not a valid zip file ({e})") from e
    with z:
        members = [m for m in z.infolist() if not m.is_dir()]
        if len(members) > MAX_FILES:
            raise BundleError("The recording zip contains too many files.")
        written = 0
        for m in members:
            target = (dest / m.filename).resolve()
            if not target.is_relative_to(base):
                raise BundleError("Invalid archive (path traversal)")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as dst:
                while block := src.read(1 << 20):
                    written += len(block)
                    if written > MAX_UNPACKED:
                        raise BundleError("The recording is too large when unpacked.")
                    dst.write(block)
    return find_root(dest)


def _read_jsonl(path: Path, limit: int | None = None) -> tuple[list[dict], int]:
    """Lines that parse; a torn last line (interrupted write) is counted, not fatal."""
    rows, bad = [], 0
    if not path.exists():
        return rows, bad
    with path.open("rb") as f:
        data = f.read() if limit is None else f.read(limit)
    for line in data.decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            bad += 1
    return rows, bad


_INT_FIELDS = ("id", "chunk", "chunk_frame", "seg", "seg_frame")
_NUM_FIELDS = ("t_rgb", "t_depth")


def _well_typed(frame: dict) -> bool:
    """Frame lines with wrong field types are rejected up front, so nothing downstream has to
    defend against e.g. ``"chunk_frame": null``."""
    for k in _INT_FIELDS:
        if k in frame and not _int(frame[k]):
            return False
    for k in _NUM_FIELDS:
        if k in frame and not _num(frame[k]):
            return False
    if "id" not in frame:
        return False
    if ("chunk" in frame) != ("chunk_frame" in frame) or ("seg" in frame) != ("seg_frame" in frame):
        return False
    return True


# ---------------------------------------------------------------------- typed values

def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _text(v, limit: int = 200) -> str | None:
    return v[:limit] if isinstance(v, str) else None


def _flag(v) -> bool | None:
    return v if isinstance(v, bool) else None


def _pos(v) -> float | None:
    return float(v) if _num(v) and v > 0 else None


def _posint(v) -> int | None:
    return v if _int(v) and 0 < v <= MAX_SIDE * 4 else None


def _vec(v, n: int) -> list[float] | None:
    return [float(x) for x in v] if isinstance(v, list) and len(v) == n and all(_num(x) for x in v) else None


def _unit_box(v) -> list[float] | None:
    """Normalised [x0, y0, x1, y1] inside 0..1 with x0 < x1 and y0 < y1."""
    b = _vec(v, 4)
    if b is None or not all(0.0 <= x <= 1.0 for x in b) or b[0] >= b[2] or b[1] >= b[3]:
        return None
    return b


def _parse_seed(raw) -> tuple[dict | None, str | None]:
    """(typed seed, problem). Both None when the manifest has no seed at all."""
    if raw is None:
        return None, None
    if not isinstance(raw, dict):
        return None, "it is not an object"
    if not _int(raw.get("frame_id")) or raw["frame_id"] < 0:
        return None, "frame_id must be a non-negative integer"
    x, y = raw.get("x"), raw.get("y")
    if not (_num(x) and _num(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return None, "x and y must be numbers between 0 and 1"
    if not _num(raw.get("t")) or raw["t"] < 0:
        return None, "t must be a non-negative finite timestamp"
    if raw.get("prompt") is not None and not isinstance(raw["prompt"], str):
        return None, "prompt must be text"
    if raw.get("roi") is not None and _unit_box(raw["roi"]) is None:
        return None, "roi must be a normalised box inside the image"
    if raw.get("space", "native_norm") != "native_norm":
        return None, "space must be native_norm"
    if "image_revision" in raw and not isinstance(raw["image_revision"], str):
        return None, "image_revision must be text"
    prompt = _text(raw.get("prompt"))
    return {"frame_id": raw["frame_id"], "x": float(x), "y": float(y),
            "t": float(raw["t"]) if _num(raw.get("t")) else None,
            "space": "native_norm", "image_revision": _text(raw.get("image_revision", "native-v1"), 80),
            "prompt": prompt.strip() or None if prompt is not None else None,
            "roi": _unit_box(raw.get("roi"))}, None


def _parse_checksum(v) -> tuple[str, int | None] | None:
    """sha256 hex, or {"sha256", "bytes"} for a prefix of an append-only file."""
    if isinstance(v, str) and _SHA256.match(v.lower()):
        return v.lower(), None
    if (isinstance(v, dict) and isinstance(v.get("sha256"), str) and _SHA256.match(v["sha256"].lower())
            and (v.get("bytes") is None or (_int(v["bytes"]) and v["bytes"] >= 0))):
        return v["sha256"].lower(), v.get("bytes")
    return None


def _sha256(path: Path, limit: int | None = None) -> tuple[str, int]:
    """(hex digest, bytes hashed) of the whole file or of its first ``limit`` bytes."""
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while limit is None or n < limit:
            block = f.read(1 << 20 if limit is None else min(1 << 20, limit - n))
            if not block:
                break
            h.update(block)
            n += len(block)
    return h.hexdigest(), n


GAP_FACTOR = 2.0


# Longest timestamp gap that is merely counted (frame-to-frame tracking limit, hh_max_track_gap_s).
TRACK_GAP_WARN_S = 0.2


def _nearest_offsets(t_rgb, t_dep):
    """t_depth - t_rgb of each RGB frame's nearest depth sample within half a depth interval
    (adapter.pair_depth's rule); RGB frames without such a sample are left out."""
    if len(t_rgb) == 0 or len(t_dep) == 0:
        return np.array([], dtype=float)
    half = (float(np.median(np.diff(t_dep))) / 2 if len(t_dep) > 1 else np.inf) + 1e-9
    j = np.clip(np.searchsorted(t_dep, t_rgb), 1, max(1, len(t_dep) - 1))
    lo, hi = t_dep[np.clip(j - 1, 0, len(t_dep) - 1)], t_dep[np.clip(j, 0, len(t_dep) - 1)]
    nearest = np.where(np.abs(lo - t_rgb) <= np.abs(hi - t_rgb), lo, hi)
    off = nearest - t_rgb
    return off[np.abs(off) <= half]


def _gaps(t: list[float], ids: list[int]) -> dict:
    """Intervals > 2x the median interval, and timestamps that don't increase."""
    out = {"count": 0, "median_interval_s": None, "longest_s": None, "backwards": 0, "list": []}
    if len(t) < 3:
        return out
    d = np.diff(np.asarray(t, dtype=float))
    pos = d[d > 0]
    out["backwards"] = int((d <= 0).sum())
    if not len(pos):
        return out
    med = float(np.median(pos))
    idx = np.nonzero(d > GAP_FACTOR * med)[0]
    out.update(count=int(len(idx)), median_interval_s=med, longest_s=float(d[idx].max()) if len(idx) else None,
               list=[{"after_id": int(ids[i]), "t": float(t[i]), "dt_s": float(d[i])} for i in idx[:20]])
    return out


def _names(paths: list[str], n: int = 3) -> str:
    return ", ".join(paths[:n]) + (f" and {len(paths) - n} more" if len(paths) > n else "")


@dataclass
class Bundle:
    root: Path
    manifest: dict
    frames: list[dict]
    bad_frame_lines: int = 0
    invalid_frame_lines: int = 0
    _chunks: dict[int, dict] = field(default_factory=dict)

    @property
    def recoverable_failure(self) -> bool:
        """Only an explicitly checkpoint-recovered failure can be processed as partial."""
        return (self.capture_mode == 'handheld' and self.manifest.get('status') == 'failed'
                and self.manifest.get('committed_prefix_only') is True
                and isinstance(self.manifest.get('failure_reason_detail'), str)
                and bool(self.manifest['failure_reason_detail'].strip()))

    @property
    def _partial(self) -> bool:
        return self.capture_mode == "handheld" and (self.manifest.get("status") in ("recording", "interrupted")
                                                    or self.recoverable_failure)

    def _metadata_limit(self, name: str) -> int | None:
        metadata = self.manifest.get("metadata", {})
        entry = metadata.get(name) if isinstance(metadata, dict) else None
        parsed = _parse_checksum(entry)
        return parsed[1] if self._partial and parsed else None

    @classmethod
    def load(cls, path: Path) -> "Bundle":
        root = find_root(Path(path))
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise BundleError("manifest.json is not an object")
        if manifest.get("format") != FORMAT:
            raise BundleError(f"Not a {FORMAT} recording")
        if int(manifest.get("version", 0)) > VERSION:
            raise BundleError(f"Recording format v{manifest.get('version')} is newer than this reader (v{VERSION})")
        for key in ("mode", "status", "capture_mode", "clock_domain", "stop_reason"):
            if key in manifest and not isinstance(manifest[key], str):
                raise BundleError(f"Malformed manifest: {key!r} must be text")
        b = cls(root=root, manifest=manifest, frames=[])
        rows, bad = _read_jsonl(root / "frames.jsonl", b._metadata_limit("frames.jsonl"))
        frames = [f for f in rows if _well_typed(f)]
        b = cls(root=root, manifest=manifest, frames=frames, bad_frame_lines=bad,
                invalid_frame_lines=len(rows) - len(frames))
        try:
            b._chunks = {int(c["index"]): _checked_chunk(c) for c in manifest.get("depth_chunks", [])}
            for seg in manifest.get("video_segments", []):
                int(seg["index"]), int(seg.get("frames", 0))
                if seg.get("sha256") is not None and not isinstance(seg["sha256"], str):
                    raise TypeError("segment sha256 must be a string")
        except (TypeError, ValueError, KeyError, AttributeError) as e:
            raise BundleError(f"Malformed manifest entry: {e!r}") from e
        if b._partial:
            segments = {int(s["index"]) for s in manifest.get("video_segments", [])}
            committed = []
            for row in b.frames:
                f = row.copy()
                for key, known, fields, flag in (
                    ("seg", segments, ("seg", "seg_frame", "t_rgb"), "rgb_dropped"),
                    ("chunk", b._chunks, ("chunk", "chunk_frame", "t_depth"), "depth_missing"),
                ):
                    if key in f and f[key] not in known:
                        for name in fields:
                            f.pop(name, None)
                        f[flag] = True
                if "seg" in f or "chunk" in f or "callback_id" in f:
                    committed.append(f)
            b.frames = committed
        return b

    # ------------------------------------------------------------------ metadata

    @property
    def mode(self) -> str:
        return self.manifest.get("mode", "?")

    @property
    def tags(self) -> dict:
        """Typed copy of the user's tags (numbers are numbers, text is bounded)."""
        raw = self.manifest.get("tags") or {}
        out: dict = {}
        for key in ("distance_cm", "angle_deg"):
            v = raw.get(key)
            out[key] = float(v) if _num(v) else None
        for key in ("target", "note"):
            out[key] = str(raw.get(key, ""))[:200]
        return out

    @property
    def capture_mode(self) -> str:
        """"lab" (Sensor Lab, also when absent) or "handheld"; other text is returned bounded."""
        return self.manifest.get("capture_mode", "lab")[:40]

    @property
    def clock_domain(self) -> str:
        return (self.manifest.get("clock_domain") or "host_uptime_s")[:80]

    @property
    def stop_reason(self) -> str | None:
        v = self.manifest.get("stop_reason")
        return v if v in STOP_REASONS else None

    @property
    def seed(self) -> dict | None:
        """The tap on the target: {"frame_id", "x", "y", "t", "prompt", "roi"} (x, y, roi
        normalised in the native image), or None when absent or malformed."""
        seed = _parse_seed(self.manifest.get("seed"))[0]
        if seed and self._partial and not any(f["id"] == seed["frame_id"] for f in self.frames):
            return None
        return seed

    def seed_frame(self) -> dict | None:
        s = self.seed
        return next((f for f in self.frames if s and f["id"] == s["frame_id"]), None)

    @property
    def phases(self) -> list[dict]:
        """[{"name", "t0", "t1"}] in manifest order; malformed entries are dropped."""
        raw = self.manifest.get("phases")
        out = []
        for p in raw if isinstance(raw, list) else []:
            if (isinstance(p, dict) and isinstance(p.get("name"), str) and _num(p.get("t0")) and _num(p.get("t1"))
                    and p["t1"] >= p["t0"]):
                out.append({"name": p["name"][:40], "t0": float(p["t0"]), "t1": float(p["t1"])})
        return out

    def phase_at(self, t: float) -> str | None:
        """Name of the phase containing ``t`` (t0 <= t < t1; the last phase includes t1)."""
        phases = self.phases
        for i, p in enumerate(phases):
            if p["t0"] <= t < p["t1"] or (i == len(phases) - 1 and t == p["t1"]):
                return p["name"]
        return None

    @property
    def rgb_format(self) -> dict | None:
        raw = self.manifest.get("rgb_format")
        if not isinstance(raw, dict):
            return None
        locks = raw.get("locks") if isinstance(raw.get("locks"), dict) else {}
        return {"codec": _text(raw.get("codec"), 40), "lossy": _flag(raw.get("lossy")),
                "width": _posint(raw.get("width")), "height": _posint(raw.get("height")), "fps": _pos(raw.get("fps")),
                "stabilization": _text(raw.get("stabilization"), 40), "camera": _text(raw.get("camera"), 40),
                "auto_macro": _flag(raw.get("auto_macro")),
                "locks": {"focus": _flag(locks.get("focus")), "exposure": _flag(locks.get("exposure")),
                          "white_balance": _flag(locks.get("white_balance")),
                          "t_locked": float(locks["t_locked"]) if _num(locks.get("t_locked")) else None}}

    @property
    def depth_format(self) -> dict | None:
        raw = self.manifest.get("depth_format")
        if not isinstance(raw, dict):
            return None
        acc = raw.get("accuracy")
        return {"units": _text(raw.get("units"), 20), "type": _text(raw.get("type"), 20),
                "dtype": _text(raw.get("dtype"), 20), "invalid": _text(raw.get("invalid"), 80),
                "accuracy": acc if acc in ("absolute", "relative") else "unknown",
                "filtered": _flag(raw.get("filtered")), "registered_to_rgb": _flag(raw.get("registered_to_rgb")),
                "confidence": _text(raw.get("confidence"), 40),
                "width": _posint(raw.get("width")), "height": _posint(raw.get("height")), "fps": _pos(raw.get("fps"))}

    @property
    def orientation(self) -> dict:
        """{"sensor", "mirrored", "interface", "camera_position"}. Lab recordings: from the lab
        "video" block and the mode. ``mirrored`` is None when the manifest has a non-boolean."""
        raw = self.manifest.get("orientation")
        if isinstance(raw, dict):
            pos = raw.get("camera_position")
            return {"sensor": _text(raw.get("sensor"), 40) or "landscape_native",
                    "mirrored": _flag(raw.get("mirrored")) if "mirrored" in raw else False,
                    "interface": _text(raw.get("interface"), 40),
                    "camera_position": pos if pos in R_CAM_FROM_DEVICE else None}
        video = self.manifest.get("video") if isinstance(self.manifest.get("video"), dict) else {}
        pos = {"avf-lidar": "back", "arkit-scenedepth": "back", "avf-truedepth": "front"}.get(self.mode)
        return {"sensor": "landscape_native", "mirrored": video.get("mirrored") is True, "interface": None,
                "camera_position": pos}

    @property
    def calibration(self) -> dict | None:
        """None for a partial recording whose checkpoint never declared its calibration: the
        phone writes calibration.json once, at the first depth frame, and an interruption
        before the next checkpoint leaves an uncommitted file that must not be used."""
        p = self.root / "calibration.json"
        if not p.exists() or (self._partial and not self._calibration_declared()):
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def _calibration_declared(self) -> bool:
        m = self.manifest
        return bool(m.get("calibration_file")) or any(
            isinstance(m.get(key), dict) and "calibration.json" in m[key] for key in ("metadata", "checksums"))

    def _calibration_or_none(self) -> dict | None:
        try:
            cal = self.calibration
        except (OSError, ValueError):
            return None
        return cal if isinstance(cal, dict) else None

    def motion(self) -> list[dict]:
        return _read_jsonl(self.root / "motion.jsonl", self._metadata_limit("motion.jsonl"))[0]

    def depth_frames(self) -> list[dict]:
        """Frames whose depth chunk is on disk."""
        return [f for f in self.frames if "chunk" in f and int(f["chunk"]) in self._chunks]

    def depth_samples(self) -> list[dict]:
        """Every listed depth sample, sorted by time: {"t", "chunk", "chunk_frame", "frame_id"}.
        For independent RGB pairing (nearest within half a depth interval); ``depth(sample)``
        reads one. Samples without a timestamp or outside their chunk are left out."""
        out, seen = [], set()
        for f in self.frames:
            if "chunk" not in f or "t_depth" not in f:
                continue
            c = self._chunks.get(f["chunk"])
            key = (f["chunk"], f["chunk_frame"])
            if c is None or not 0 <= f["chunk_frame"] < c["frames"] or key in seen:
                continue
            seen.add(key)
            out.append({"t": float(f["t_depth"]), "chunk": f["chunk"], "chunk_frame": f["chunk_frame"], "frame_id": f["id"]})
        out.sort(key=lambda s: s["t"])
        return out

    @staticmethod
    def frame_roi(frame: dict) -> list[float] | None:
        return _unit_box(frame.get("roi"))

    @staticmethod
    def frame_gravity(frame: dict) -> list[float] | None:
        return _vec(frame.get("gravity"), 3)

    @staticmethod
    def frame_attitude(frame: dict) -> list[float] | None:
        return _vec(frame.get("attitude"), 4)

    # ------------------------------------------------------------------ depth

    def _chunk_array(self, index: int, kind: str) -> np.ndarray:
        return _load_chunk(str(self.root), json.dumps(self._chunks[index], sort_keys=True), kind)

    def depth(self, frame: dict) -> np.ndarray | None:
        """float32 (H, W) metres, invalid pixels as NaN (stored orientation, see mirroring)."""
        if "chunk" not in frame or int(frame["chunk"]) not in self._chunks:
            return None
        chunk = self._chunk_array(int(frame["chunk"]), "depth")
        k = int(frame.get("chunk_frame", -1))
        if not 0 <= k < len(chunk):
            return None
        arr = chunk[k].copy()
        arr[~np.isfinite(arr) | (arr <= 0)] = np.nan
        return arr

    def confidence(self, frame: dict) -> np.ndarray | None:
        c = self._chunks.get(int(frame.get("chunk", -1)))
        if not c or not c.get("conf_file"):
            return None
        chunk = self._chunk_array(int(frame["chunk"]), "conf")
        k = int(frame.get("chunk_frame", -1))
        return chunk[k] if 0 <= k < len(chunk) else None

    def depth_intrinsics(self, frame: dict, shape: tuple[int, int]) -> tuple[float, float, float, float] | None:
        """(fx, fy, cx, cy), resolved from this depth sample, timestamp-associated RGB,
        or labelled first-calibration fallback. Invalid inline metadata is an error."""
        h, w = shape
        try:
            resolved = CalibrationResolver(self).depth(frame, (w, h))
        except ToolError:
            if 'depth_cal' in frame:
                raise  # New metadata must never silently fall back.
            return None
        K = resolved['K']
        return float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    # ------------------------------------------------------------------ checks

    def verify(self, decode_depth: bool = True) -> dict:
        """Consistency report: {"ok", "errors", "warnings", ...counts and timing}. Handheld
        recordings are also checked for their required fields (seed, formats, checksums)."""
        errors: list[str] = []
        warnings: list[str] = []
        m = self.manifest
        status = m.get("status")
        if status == "recording":
            warnings.append(_W_UNFINISHED)
        elif status == "interrupted":
            warnings.append(_W_INTERRUPTED)
        elif status == "failed":
            detail = m.get('failure_reason_detail') or m.get('disk_error') or 'unknown error'
            if self.recoverable_failure:
                warnings.append(f"Recording stopped with a phone failure: {detail}. Only the verified committed checkpoint is usable.")
            else:
                errors.append(f"Recording failed on the phone: {detail}")
        if self.bad_frame_lines:
            warnings.append(f"{self.bad_frame_lines} unreadable frames.jsonl line(s) (torn write).")
        if self.invalid_frame_lines:
            errors.append(f"{self.invalid_frame_lines} frames.jsonl line(s) have invalid field types and were ignored.")
        ids = [int(f["id"]) for f in self.frames if "id" in f]
        if ids and (len(set(ids)) != len(ids) or ids != sorted(ids)
                    or (not self._partial and ids != list(range(ids[0], ids[0] + len(ids))))):
            errors.append("Frame ids are not consecutive.")

        # depth chunks
        referenced: dict[int, int] = {}
        offsets: dict[int, set[int]] = {}
        bad_refs = 0
        for f in self.frames:
            if "chunk" in f:
                ci, k = int(f["chunk"]), int(f.get("chunk_frame", -1))
                referenced[ci] = referenced.get(ci, 0) + 1
                c = self._chunks.get(ci)
                if c is not None and (not 0 <= k < int(c["frames"]) or k in offsets.setdefault(ci, set())):
                    bad_refs += 1
                offsets.setdefault(ci, set()).add(k)
        if bad_refs:
            errors.append(f"{bad_refs} frame(s) have an out-of-range or duplicate depth position (chunk_frame).")
        missing = sorted(set(referenced) - set(self._chunks))
        if missing:
            (warnings if status != "complete" else errors).append(
                f"{sum(referenced[i] for i in missing)} frame(s) point to {len(missing)} depth chunk(s) that are missing.")
        depth_shapes = set()
        for idx, c in self._chunks.items():
            if not _PATHS["depth"].match(str(c.get("file", ""))) or (c.get("conf_file") and not _PATHS["conf"].match(str(c["conf_file"]))):
                errors.append(f"Chunk {idx}: invalid file name.")
                continue
            depth_shapes.add((int(c["height"]), int(c["width"])))
            if referenced.get(idx, 0) != int(c["frames"]):
                errors.append(f"Chunk {idx}: manifest says {c['frames']} frames, frames.jsonl has {referenced.get(idx, 0)}.")
            if not (self.root / c["file"]).exists():
                errors.append(f"Chunk {idx}: {c['file']} missing.")
                continue
            if decode_depth:
                try:
                    self._chunk_array(idx, "depth")
                    if c.get("conf_file"):
                        self._chunk_array(idx, "conf")
                except (BundleError, zlib.error, ValueError, OSError) as e:
                    errors.append(f"Chunk {idx}: {e}")

        # video segments
        segs = m.get("video_segments", [])
        seg_frames: dict[int, int] = {}
        seg_offsets: dict[int, set[int]] = {}
        bad_seg = 0
        for f in self.frames:
            if "seg" in f:
                si, k = int(f["seg"]), int(f.get("seg_frame", -1))
                seg_frames[si] = seg_frames.get(si, 0) + 1
                if k < 0 or k in seg_offsets.setdefault(si, set()):
                    bad_seg += 1
                seg_offsets[si].add(k)
        if bad_seg:
            errors.append(f"{bad_seg} frame(s) have an invalid or duplicate video position (seg_frame).")
        known_segs = {int(s["index"]) for s in segs}
        if set(seg_frames) - known_segs:
            errors.append("Some frames point to video segments that the manifest doesn't list.")
        for s in segs:
            if not _PATHS["video"].match(str(s.get("file", ""))):
                errors.append(f"Video segment {s.get('index')}: invalid file name.")
                continue
            offs = seg_offsets.get(int(s["index"]), set())
            if s.get("complete") and offs and max(offs) >= int(s.get("frames", 0)):
                errors.append(f"Video segment {s['index']}: frames point past its {s.get('frames')} frames.")
            if not (self.root / s["file"]).exists():
                errors.append(f"Video segment {s['index']}: {s['file']} missing.")
            if s.get("error"):
                errors.append(f"Video segment {s['index']}: the phone couldn't finish it ({str(s['error'])[:200]}).")
            elif not s.get("complete"):
                warnings.append(f"Video segment {s['index']} was not finalised; only its fragments are readable.")
            n = seg_frames.get(int(s["index"]), 0)
            if n != int(s.get("frames", n)):
                warnings.append(f"Video segment {s['index']}: manifest {s.get('frames')} frames, frames.jsonl {n}.")
        if m.get("video_error") and not self.recoverable_failure:
            errors.append(f"Video writer error on the phone: {m['video_error']}")

        # checksums
        sums = self._verify_checksums(status, errors, warnings)

        # timing
        rgb_rows = [f for f in self.frames if "t_rgb" in f and "seg" in f]
        dep_rows = self.depth_frames()
        t_rgb = np.array([f["t_rgb"] for f in rgb_rows], dtype=float)
        t_dep = np.array([f["t_depth"] for f in dep_rows], dtype=float)
        # Same callback row is not evidence of simultaneity. Report timestamp pairing and
        # callback offsets separately; their physical timing still needs device validation.
        same_row = np.array([f["t_depth"] - f["t_rgb"] for f in self.frames if "t_depth" in f and "t_rgb" in f],
                            dtype=float)
        pair = _nearest_offsets(t_rgb, np.sort(t_dep))
        gaps = {"rgb": _gaps(t_rgb.tolist(), [f["id"] for f in rgb_rows]),
                "depth": _gaps(t_dep.tolist(), [f["id"] for f in dep_rows])}
        timing = {
            "rgb_fps": _rate(t_rgb), "depth_fps": _rate(t_dep),
            "rgb_max_gap_s": float(np.diff(t_rgb).max()) if len(t_rgb) > 1 else None,
            "depth_max_gap_s": float(np.diff(t_dep).max()) if len(t_dep) > 1 else None,
            "rgb_depth_offset_median_ms": float(np.median(pair) * 1000) if len(pair) else None,
            "rgb_depth_offset_max_ms": float(np.abs(pair).max() * 1000) if len(pair) else None,
            "rgb_gaps": gaps["rgb"]["count"], "depth_gaps": gaps["depth"]["count"],
            "same_row_offset_median_ms": float(np.median(same_row) * 1000) if len(same_row) else None,
        }
        if timing["rgb_depth_offset_max_ms"] is not None and timing["rgb_depth_offset_max_ms"] > 20:
            warnings.append(f"RGB and depth timestamps differ by up to {timing['rgb_depth_offset_max_ms']:.0f} ms.")
        for name, label in (("rgb", "RGB"), ("depth", "depth")):
            g = gaps[name]
            # Short gaps (a dropped frame or two) are counted in timing; only a gap longer than
            # frame-to-frame tracking bridges is worth a warning.
            if g["count"] and g["longest_s"] > TRACK_GAP_WARN_S:
                warnings.append(f"{g['count']} gap(s) in the {label} timestamps (longest {g['longest_s']:.2f} s).")
            if g["backwards"]:
                warnings.append(f"{g['backwards']} {label} timestamp(s) repeat or go backwards.")
        sensor_rows = [f for f in self.frames if 'seg' in f or 'chunk' in f]
        flags = {"rgb_dropped": sum(f.get("rgb_dropped") is True for f in sensor_rows),
                 "depth_missing": sum(f.get("depth_missing") is True for f in sensor_rows)}
        def summary(values):
            values = np.asarray(values, float)
            return dict(count=len(values), median=float(np.median(values)) if len(values) else None,
                        max_abs=float(np.max(np.abs(values))) if len(values) else None)
        observability = {
            "rgb_sample_minus_sync_s": summary([f['rgb_sample_pts']-f['synchronized_rgb_timestamp']
                for f in self.frames if _num(f.get('rgb_sample_pts')) and _num(f.get('synchronized_rgb_timestamp'))]),
            "host_delivery_minus_sample_pts_s": summary([f['host_delivery_time']-f['rgb_sample_pts']
                for f in self.frames if _num(f.get('host_delivery_time')) and _num(f.get('rgb_sample_pts'))]),
            "motion_association_error_s": summary([f['motion_association_error_s']
                for f in self.frames if _num(f.get('motion_association_error_s'))]),
            "metadata_only_callbacks": sum('callback_id' in f and 'seg' not in f and 'chunk' not in f for f in self.frames),
            "depth_cal_samples": sum('depth_cal' in f and 'chunk' in f for f in self.frames),
            "timing_interpretation": "reported clock differences; not physical exposure/depth simultaneity proof",
        }
        for stream in ('rgb', 'depth'):
            field = f'{stream}_sync_state'
            counts = {}
            for f in self.frames:
                state = f.get(field, 'not_recorded')
                state = state if isinstance(state, str) else 'invalid_metadata'
                counts[state] = counts.get(state, 0) + 1
            observability[field] = counts
        observability['encoder_rejected'] = sum(f.get('rgb_storage_state') == 'encoder_rejected' for f in self.frames)
        if flags["rgb_dropped"]:
            warnings.append(f"{flags['rgb_dropped']} callback row(s) have no stored video image; see sync/storage states when recorded.")
        if flags["depth_missing"]:
            n = len(self.frames)
            warnings.append(f"{flags['depth_missing']} of {n} frames ({flags['depth_missing'] / max(n, 1):.0%}) have no "
                            "stored depth; absence alone does not establish a late drop. RGB may pair with depth from another callback by timestamp.")
        with_k = [f for f in self.frames if "K" in f or "K_ref" in f]
        if not with_k:
            warnings.append("No per-frame intrinsics recorded.")
        elif bad_k := sum(not _valid_intrinsics(f.get("K"), f.get("K_ref")) for f in with_k):
            errors.append(f"{bad_k} frame(s) have invalid intrinsics (K / K_ref).")
        if self.capture_mode == "handheld":
            e, w = self._handheld_fields()
            errors += e
            warnings += w
        motion = self.motion()
        stats = m.get("stats", {})
        orientation = self.orientation
        return {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
            "status": status,
            "mode": self.mode,
            "capture_mode": self.capture_mode,
            "device": m.get("device", {}),
            "tags": self.tags,
            "frames": len(self.frames),
            "rgb_frames": int(len(t_rgb)),
            "depth_frames": int(len(t_dep)),
            "depth_shapes": sorted(depth_shapes),
            "depth_source": m.get("depth_source"),
            "video_segments": len(segs),
            "motion_samples": len(motion),
            "motion_hz": _rate(np.array([x["t"] for x in motion if _num(x.get("t"))], dtype=float)),
            "dropped": {k: stats.get(k) for k in ("rgb_source_dropped", "rgb_writer_dropped", "depth_source_dropped")},
            "flags": flags,
            "thermal_max": stats.get("thermal_max"),
            "duration_s": float(t_rgb[-1] - t_rgb[0]) if len(t_rgb) > 1 else stats.get("duration_s"),
            "timing": timing,
            "cadence": capture_cadence(self),
            "capture_observability": observability,
            "gaps": gaps,
            "checksums": sums,
            "has_calibration": self._calibration_or_none() is not None,
            "clock_domain": self.clock_domain,
            "seed": self.seed,
            "phases": self.phases,
            "mirrored": orientation["mirrored"],
            "camera_position": orientation["camera_position"],
            "stop_reason": self.stop_reason,
        }

    def _verify_checksums(self, status, errors: list[str], warnings: list[str]) -> dict:
        """Verify all committed payloads and checkpoint metadata, including required hashes."""
        m = self.manifest
        expected: dict[str, tuple[str, int | None]] = {}
        malformed: list[str] = []
        conflicts: list[str] = []

        def add(path, value):
            parsed = _parse_checksum(value)
            if parsed is None or not (any(p.match(str(path)) for p in _PATHS.values()) or path in _META_FILES):
                malformed.append(str(path)[:80])
            elif parsed[1] is not None and path not in ("frames.jsonl", "motion.jsonl"):
                # Only append-only JSONL streams have checkpoint prefixes. Every
                # committed binary payload and calibration is consumed in full.
                malformed.append(str(path)[:80])
            elif path in expected and expected[path] != parsed:
                conflicts.append(path)
            else:
                expected[path] = parsed

        listed = m.get("checksums")
        if listed is not None and not isinstance(listed, dict):
            errors.append("Malformed manifest: 'checksums' must be an object.")
            listed = None
        committed = {c[key] for c in self._chunks.values() for key in ("file", "conf_file") if c.get(key)}
        committed.update(s.get("file") for s in m.get("video_segments", []))
        for path, value in (listed or {}).items():
            if self._partial and any(p.match(path) for p in _PATHS.values()) and path not in committed:
                continue
            add(path, value)
        metadata = m.get("metadata", {})
        if not isinstance(metadata, dict):
            errors.append("Malformed manifest: 'metadata' must be an object.")
            metadata = {}
        calibration_required = not self._partial or self._calibration_declared()
        for name in ("frames.jsonl", "motion.jsonl", "calibration.json"):
            entry = metadata.get(name)
            if entry is None:
                # An interrupted recording may end before its calibration was committed.
                if self.capture_mode == "handheld" and (name != "calibration.json" or calibration_required):
                    errors.append(f"Missing checkpoint metadata for {name}.")
                continue
            parsed = _parse_checksum(entry)
            if parsed is None:
                malformed.append(name)
                continue
            digest, limit = parsed
            if limit is not None and name not in ("frames.jsonl", "motion.jsonl"):
                malformed.append(name)
                continue
            if name.endswith(".jsonl"):
                if (limit is None or not isinstance(entry, dict) or not _int(entry.get("lines"))
                        or entry["lines"] < 0):
                    errors.append(f"Invalid checkpoint byte length / line count for {name}.")
                    continue
                p = self.root / name
                if p.is_file():
                    with p.open("rb") as f:
                        data = f.read(limit)
                    if len(data.splitlines()) != entry["lines"] or (data and not data.endswith(b"\n")):
                        errors.append(f"Checkpoint line count does not match {name}.")
                    if not self._partial and p.stat().st_size != limit:
                        errors.append(f"Checkpoint byte length does not match complete {name}.")
            # A complete bundle hashes the whole file; a partial one hashes the prefix.
            if name in expected and expected[name][1] is None:
                if expected[name][0] != digest:
                    conflicts.append(name)
                elif self._partial:
                    expected[name] = parsed
            else:
                add(name, entry)
        payloads: list[str] = []   # files that a handheld recording must have a checksum for
        for c in self._chunks.values():
            for key, sum_key in (("file", "sha256"), ("conf_file", "conf_sha256")):
                if c.get(key):
                    payloads.append(c[key])
                    if c.get(sum_key) is not None:
                        add(c[key], c[sum_key])
        for s in m.get("video_segments", []):
            if s.get("sha256") is not None:
                add(s.get("file"), s["sha256"])
            payloads.append(s.get("file"))
        if self.capture_mode == "handheld":
            payloads.extend(("frames.jsonl", "motion.jsonl"))
            if calibration_required:
                payloads.append("calibration.json")
            if (self.root / "capabilities.json").exists():
                payloads.append("capabilities.json")
        if malformed:
            errors.append(f"Malformed checksum entries: {_names(malformed)}.")
        if conflicts:
            errors.append(f"The manifest lists different checksums for {_names(sorted(conflicts))}.")

        mismatched, absent, verified = [], [], 0
        for path, (digest, limit) in sorted(expected.items()):
            p = self.root / path
            if not p.is_file():
                absent.append(path)
                continue
            got, n = _sha256(p, limit)
            if (got != digest or (limit is not None and n < limit)
                    or (status == "complete" and limit is not None and p.stat().st_size != limit)):
                mismatched.append(path)
            else:
                verified += 1
        if mismatched:
            errors.append(f"Checksum mismatch: {_names(mismatched)} (damaged or changed after recording).")
        handheld = self.capture_mode == "handheld"
        # Some payloads (confidence with decode_depth=False, metadata) have no earlier check.
        absent_other = absent if handheld else [p for p in absent if p not in payloads]
        unlisted = sorted({p for p in payloads if isinstance(p, str)} - set(expected)) if handheld else []
        target = errors if handheld or status == "complete" else warnings
        if absent_other:
            target.append(f"{len(absent_other)} file(s) with a checksum are missing: {_names(absent_other)}.")
        if unlisted:
            target.append(f"{len(unlisted)} file(s) have no checksum: {_names(unlisted)}.")
        return {"listed": len(expected), "verified": verified, "mismatched": mismatched, "missing_files": absent,
                "unlisted": unlisted}

    def _handheld_fields(self) -> tuple[list[str], list[str]]:
        """Fields a handheld recording needs: (errors, warnings)."""
        errors: list[str] = []
        warnings: list[str] = []
        m = self.manifest
        seed, problem = _parse_seed(m.get("seed"))
        if problem:
            errors.append(f"The tap on the object (seed) is malformed: {problem}.")
        elif seed is None:
            errors.append("The recording has no tap on the object (seed), so the PC can't tell which object to scan. "
                          "Record it again and tap the object.")
        else:
            frame = self.seed_frame()
            if frame is None:
                errors.append(f"The tapped frame (id {seed['frame_id']}) is not in the recording.")
            elif "seg" not in frame:
                errors.append(f"The tapped frame (id {seed['frame_id']}) has no video image.")
        df = self.depth_format
        if df is None:
            warnings.append("The manifest has no depth format; assuming float32 z-depth in metres.")
        elif df["type"] not in DEPTH_TYPES or df["units"] != DEPTH_TYPES[df["type"]] or df["dtype"] != "float32":
            errors.append(f"Unsupported depth format (type {df['type']!r}, units {df['units']!r}, dtype {df['dtype']!r}).")
        for name, fmt in (("RGB", self.rgb_format), ("depth", df)):
            if fmt is not None and any(fmt[k] is None for k in ("width", "height", "fps")):
                errors.append(f"The {name} format needs positive width, height and fps.")
        orientation = self.orientation
        if not isinstance(m.get("orientation"), dict):
            warnings.append("The manifest has no orientation; assuming the rear camera, not mirrored.")
        elif orientation["mirrored"] is None:
            errors.append("The manifest doesn't say whether the video is mirrored.")
        if isinstance(m.get("orientation"), dict) and orientation["camera_position"] is None:
            errors.append("The camera position must be back or front.")
        if "clock_domain" in m and m["clock_domain"] != "host_uptime_s":
            errors.append("Unsupported recording clock domain; expected host_uptime_s.")
        if "stop_reason" in m and self.stop_reason is None:
            errors.append("The recording has an unknown stop reason.")
        if m.get("stop_reason") == "failed" and m.get("status") != "failed":
            errors.append("Recording failed on the phone.")
        if "phases" in m:
            phases = self.phases
            if (not isinstance(m["phases"], list) or len(phases) != len(m["phases"])
                    or any(p["name"] not in ("settle", "upright", "scan") for p in phases)
                    or any(a["t1"] > b["t0"] for a, b in zip(phases, phases[1:]))):
                errors.append("Recording phases must be ordered, non-overlapping settle/upright/scan intervals.")
        absent = [k for k in ("clock_domain", "app", "phases", "rgb_format", "depth_format", "orientation",
                              "size_estimate", "stop_reason", "checksums") if k not in m]
        if absent:
            warnings.append(f"The manifest lacks handheld fields: {', '.join(absent)} (older app build?).")
        if not any(p["name"] == "upright" for p in self.phases):
            warnings.append("No 'upright' phase was recorded; the up direction may need a manual correction.")
        reason = self.stop_reason
        if reason in ("target_lost", "thermal", "storage"):
            warnings.append({"target_lost": "The phone stopped because the object was lost from view.",
                             "thermal": "The phone stopped early because it got too hot.",
                             "storage": "The phone stopped early because storage ran low."}[reason])
        return errors, warnings

    def handheld_check(self, report: dict | None = None) -> tuple[list[str], list[str]]:
        """(errors that block a handheld reconstruction, warnings), user-facing. ``report`` is a
        ``verify()`` result to reuse (verifying checksums reads every file)."""
        r = report if report is not None else self.verify()
        errors: list[str] = []
        if self.capture_mode != "handheld":
            errors.append(f"This is not a handheld scan recording (capture mode {self.capture_mode!r}).")
            errors += self._handheld_fields()[0]
        errors += r["errors"]
        warnings = [w for w in r["warnings"] if w not in (_W_UNFINISHED, _W_INTERRUPTED)]
        if self._partial:
            why = f" ({self.stop_reason.replace('_', ' ')})" if self.stop_reason else ""
            warnings.insert(0, f"Partial recording{why}: only the data up to the phone's last checkpoint is used.")
        mismatched = set((r.get("checksums") or {}).get("mismatched", []))
        usable = self._usable_segments(mismatched)
        if not usable:
            errors.append("The recording has no readable video.")
        else:
            frame = self.seed_frame()
            if frame is not None and "seg" in frame and frame["seg"] not in usable:
                errors.append(f"The video of the tapped frame (id {frame['id']}) is missing or damaged.")
        if not self.depth_samples():
            errors.append("The recording has no depth frames.")
        cal = self._calibration_or_none() or {}
        if not (any(_valid_intrinsics(f.get("K"), f.get("K_ref")) for f in self.frames)
                or _valid_intrinsics(cal.get("intrinsics"), cal.get("intrinsics_reference"))):
            errors.append("The recording has no camera intrinsics.")
        return list(dict.fromkeys(errors)), list(dict.fromkeys(warnings))

    def validate_for_handheld(self, report: dict | None = None) -> list[str]:
        """User-facing errors that block a handheld reconstruction (empty = can be processed)."""
        return self.handheld_check(report)[0]

    def handheld_warnings(self, report: dict | None = None) -> list[str]:
        return self.handheld_check(report)[1]

    def _usable_segments(self, mismatched: set[str]) -> set[int]:
        """Segments that can be decoded: listed, present, not failed, not damaged, with frames."""
        import cv2

        referenced = {f["seg"] for f in self.frames if "seg" in f}
        out = set()
        for s in self.manifest.get("video_segments", []):
            name = str(s.get("file", ""))
            p = self.root / name
            if (_PATHS["video"].match(name) and not s.get("error") and name not in mismatched and p.is_file()
                    and p.stat().st_size > 0 and int(s.get("frames", 0)) > 0 and int(s["index"]) in referenced):
                cap = cv2.VideoCapture(str(p))
                try:
                    if cap.isOpened() and cap.read()[0]:
                        out.add(int(s["index"]))
                finally:
                    cap.release()
        return out


def _valid_intrinsics(k, ref) -> bool:
    """K = 9 finite numbers with positive focal lengths; reference size = 2 positive numbers."""
    return (isinstance(k, list) and len(k) == 9 and all(_num(v) for v in k) and k[0] > 0 and k[4] > 0
            and isinstance(ref, list) and len(ref) == 2 and all(_num(v) and v > 0 for v in ref))


def _checked_chunk(c: dict) -> dict:
    for k in ("index", "frames", "width", "height"):
        if not _int(c[k]):
            raise TypeError(f"chunk field {k!r} must be an integer")
    if not isinstance(c["file"], str) or not (c.get("conf_file") is None or isinstance(c["conf_file"], str)):
        raise TypeError("chunk file names must be strings")
    for k in ("sha256", "conf_sha256"):
        if c.get(k) is not None and not isinstance(c[k], str):
            raise TypeError(f"chunk field {k!r} must be a string")
    return c


def _rate(t: np.ndarray) -> float | None:
    """Historical reciprocal median positive interval, NOT effective delivered rate."""
    if len(t) < 2:
        return None
    d = np.diff(np.sort(t))
    d = d[d > 0]
    return float(1.0 / np.median(d)) if len(d) else None


@lru_cache(maxsize=4)
def _load_chunk(root: str, chunk_json: str, kind: str) -> np.ndarray:
    c = json.loads(chunk_json)
    rel = c["file"] if kind == "depth" else c.get("conf_file")
    if not rel:
        raise BundleError("no confidence file")
    if not _PATHS[kind].match(str(rel)):
        raise BundleError(f"invalid chunk file name {rel!r}")
    h, w, n = int(c["height"]), int(c["width"]), int(c["frames"])
    if not (0 < h <= MAX_SIDE and 0 < w <= MAX_SIDE and 0 < n <= MAX_CHUNK_FRAMES):
        raise BundleError(f"{rel}: implausible size {n}x{h}x{w}")
    dtype, size = (np.dtype("<f4"), 4) if kind == "depth" else (np.dtype(np.uint8), 1)
    expected = n * h * w * size
    if expected > MAX_CHUNK_DECODED:
        raise BundleError(f"{rel}: chunk too large ({expected} bytes)")
    d = zlib.decompressobj(-15)
    raw = d.decompress((Path(root) / rel).read_bytes(), expected + 1)  # bounded output
    if len(raw) != expected or not d.eof:
        raise BundleError(f"{rel}: decoded size doesn't match {n}x{h}x{w}x{size}")
    arr = np.frombuffer(raw, dtype=dtype).reshape(n, h, w)
    arr.setflags(write=False)
    return arr
