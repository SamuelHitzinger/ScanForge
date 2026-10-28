"""Reader and checker for "scanforge-rgbd" v1 recordings (iOS Sensor Lab, handheld Phase 0).

Written by ScanForge/Lab/RGBDRecordingWriter.swift. Folder layout:

  manifest.json         status ("recording" | "complete" | "interrupted"), mode, device, tags,
                        settings, depth_source, video_segments[], depth_chunks[], stats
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
Frames are in the sensor's native landscape orientation and never mirrored.
"""
from __future__ import annotations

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
        if data.get("format") == FORMAT:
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


def _read_jsonl(path: Path) -> tuple[list[dict], int]:
    """Lines that parse; a torn last line (interrupted write) is counted, not fatal."""
    rows, bad = [], 0
    if not path.exists():
        return rows, bad
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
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
        if k in frame and (not isinstance(frame[k], int) or isinstance(frame[k], bool)):
            return False
    for k in _NUM_FIELDS:
        if k in frame and (not isinstance(frame[k], (int, float)) or isinstance(frame[k], bool)
                           or not math.isfinite(frame[k])):
            return False
    if "id" not in frame:
        return False
    if ("chunk" in frame) != ("chunk_frame" in frame) or ("seg" in frame) != ("seg_frame" in frame):
        return False
    return True


@dataclass
class Bundle:
    root: Path
    manifest: dict
    frames: list[dict]
    bad_frame_lines: int = 0
    invalid_frame_lines: int = 0
    _chunks: dict[int, dict] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "Bundle":
        root = find_root(Path(path))
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != FORMAT:
            raise BundleError(f"Not a {FORMAT} recording")
        if int(manifest.get("version", 0)) > VERSION:
            raise BundleError(f"Recording format v{manifest.get('version')} is newer than this reader (v{VERSION})")
        if not isinstance(manifest, dict):
            raise BundleError("manifest.json is not an object")
        for key in ("mode", "status"):
            if key in manifest and not isinstance(manifest[key], str):
                raise BundleError(f"Malformed manifest: {key!r} must be text")
        rows, bad = _read_jsonl(root / "frames.jsonl")
        frames = [f for f in rows if _well_typed(f)]
        b = cls(root=root, manifest=manifest, frames=frames, bad_frame_lines=bad,
                invalid_frame_lines=len(rows) - len(frames))
        try:
            b._chunks = {int(c["index"]): _checked_chunk(c) for c in manifest.get("depth_chunks", [])}
            for seg in manifest.get("video_segments", []):
                int(seg["index"]), int(seg.get("frames", 0))
        except (TypeError, ValueError, KeyError, AttributeError) as e:
            raise BundleError(f"Malformed manifest entry: {e!r}") from e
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
            out[key] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None
        for key in ("target", "note"):
            out[key] = str(raw.get(key, ""))[:200]
        return out

    @property
    def calibration(self) -> dict | None:
        p = self.root / "calibration.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def motion(self) -> list[dict]:
        return _read_jsonl(self.root / "motion.jsonl")[0]

    def depth_frames(self) -> list[dict]:
        """Frames whose depth chunk is on disk."""
        return [f for f in self.frames if "chunk" in f and int(f["chunk"]) in self._chunks]

    # ------------------------------------------------------------------ depth

    def _chunk_array(self, index: int, kind: str) -> np.ndarray:
        return _load_chunk(str(self.root), json.dumps(self._chunks[index], sort_keys=True), kind)

    def depth(self, frame: dict) -> np.ndarray | None:
        """float32 (H, W) metres, invalid pixels as NaN."""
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
        """(fx, fy, cx, cy) in depth-map pixels, scaled from the frame's RGB intrinsics (or the
        calibration intrinsics) assuming depth covers the same field of view."""
        h, w = shape
        if _valid_intrinsics(frame.get("K"), frame.get("K_ref")):
            k, (rw, rh) = frame["K"], frame["K_ref"]
        else:
            cal = self.calibration or {}
            if not _valid_intrinsics(cal.get("intrinsics"), cal.get("intrinsics_reference")):
                return None
            k, (rw, rh) = cal["intrinsics"], cal["intrinsics_reference"]
        sx, sy = w / float(rw), h / float(rh)
        return (k[0] * sx, k[4] * sy, (k[2] + 0.5) * sx - 0.5, (k[5] + 0.5) * sy - 0.5)

    # ------------------------------------------------------------------ checks

    def verify(self, decode_depth: bool = True) -> dict:
        """Consistency report: {"ok", "errors", "warnings", ...counts and timing}."""
        errors: list[str] = []
        warnings: list[str] = []
        m = self.manifest
        status = m.get("status")
        if status == "recording":
            warnings.append("Recording was not finished (status 'recording'); treated as interrupted.")
        elif status == "interrupted":
            warnings.append("Recording was interrupted; data up to the last checkpoint is usable.")
        elif status == "failed":
            errors.append(f"Recording failed on the phone: {m.get('disk_error') or 'unknown error'}")
        if self.bad_frame_lines:
            warnings.append(f"{self.bad_frame_lines} unreadable frames.jsonl line(s) (torn write).")
        if self.invalid_frame_lines:
            errors.append(f"{self.invalid_frame_lines} frames.jsonl line(s) have invalid field types and were ignored.")
        ids = [int(f["id"]) for f in self.frames if "id" in f]
        if ids and ids != list(range(ids[0], ids[0] + len(ids))):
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
                except (BundleError, zlib.error, ValueError) as e:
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
        if m.get("video_error"):
            errors.append(f"Video writer error on the phone: {m['video_error']}")

        # timing
        t_rgb = np.array([f["t_rgb"] for f in self.frames if "t_rgb" in f and "seg" in f], dtype=float)
        t_dep = np.array([f["t_depth"] for f in self.depth_frames()], dtype=float)
        pair = np.array([f["t_depth"] - f["t_rgb"] for f in self.frames if "t_depth" in f and "t_rgb" in f], dtype=float)
        timing = {
            "rgb_fps": _rate(t_rgb), "depth_fps": _rate(t_dep),
            "rgb_max_gap_s": float(np.diff(t_rgb).max()) if len(t_rgb) > 1 else None,
            "depth_max_gap_s": float(np.diff(t_dep).max()) if len(t_dep) > 1 else None,
            "rgb_depth_offset_median_ms": float(np.median(pair) * 1000) if len(pair) else None,
            "rgb_depth_offset_max_ms": float(np.abs(pair).max() * 1000) if len(pair) else None,
        }
        if timing["rgb_depth_offset_max_ms"] is not None and timing["rgb_depth_offset_max_ms"] > 20:
            warnings.append(f"RGB and depth timestamps differ by up to {timing['rgb_depth_offset_max_ms']:.0f} ms.")
        with_k = [f for f in self.frames if "K" in f or "K_ref" in f]
        if not with_k:
            warnings.append("No per-frame intrinsics recorded.")
        elif bad_k := sum(not _valid_intrinsics(f.get("K"), f.get("K_ref")) for f in with_k):
            errors.append(f"{bad_k} frame(s) have invalid intrinsics (K / K_ref).")
        motion = self.motion()
        stats = m.get("stats", {})
        return {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
            "status": status,
            "mode": self.mode,
            "device": m.get("device", {}),
            "tags": self.tags,
            "frames": len(self.frames),
            "rgb_frames": int(len(t_rgb)),
            "depth_frames": int(len(t_dep)),
            "depth_shapes": sorted(depth_shapes),
            "depth_source": m.get("depth_source"),
            "video_segments": len(segs),
            "motion_samples": len(motion),
            "motion_hz": _rate(np.array([x["t"] for x in motion], dtype=float)),
            "dropped": {k: stats.get(k) for k in ("rgb_source_dropped", "rgb_writer_dropped", "depth_source_dropped")},
            "thermal_max": stats.get("thermal_max"),
            "duration_s": float(t_rgb[-1] - t_rgb[0]) if len(t_rgb) > 1 else stats.get("duration_s"),
            "timing": timing,
            "has_calibration": self.calibration is not None,
        }


def _valid_intrinsics(k, ref) -> bool:
    """K = 9 finite numbers with positive focal lengths; reference size = 2 positive numbers."""
    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    return (isinstance(k, list) and len(k) == 9 and all(num(v) for v in k) and k[0] > 0 and k[4] > 0
            and isinstance(ref, list) and len(ref) == 2 and all(num(v) and v > 0 for v in ref))


def _checked_chunk(c: dict) -> dict:
    for k in ("index", "frames", "width", "height"):
        if not isinstance(c[k], int) or isinstance(c[k], bool):
            raise TypeError(f"chunk field {k!r} must be an integer")
    if not isinstance(c["file"], str) or not (c.get("conf_file") is None or isinstance(c["conf_file"], str)):
        raise TypeError("chunk file names must be strings")
    return c


def _rate(t: np.ndarray) -> float | None:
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
