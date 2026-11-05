"""Turns uploads (photos, a video, or a native-app capture zip) into the working image set.

Working images keep their ORIGINAL pixels (no re-encoding for JPEGs). The EXIF orientation tag is
recorded in image_meta.json and set to 1 in the working copy (lossless EXIF edit), so every tool
(COLMAP, OpenMVS, Vision models) sees the same raw pixel grid.
"""
from __future__ import annotations


import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from ..config import settings
from .tools import ProgressFn, ToolError, run

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
VIDEO_EXT = {".mov", ".mp4", ".m4v", ".avi", ".mkv", ".webm"}

EXIF_ORIENTATION, EXIF_MAKE, EXIF_MODEL = 274, 271, 272
EXIF_FOCAL, EXIF_LENS = 37386, 42036


def safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(name).stem)[:60] or "img"
    return stem


def _exif_info(im: Image.Image) -> dict:
    exif = im.getexif()
    ifd = exif.get_ifd(0x8769) if exif else {}
    def get(tag):
        v = exif.get(tag) if tag in exif else ifd.get(tag)
        return str(v) if v is not None else ""
    return {"orientation": int(exif.get(EXIF_ORIENTATION, 1) or 1) if exif else 1,
            "make": get(EXIF_MAKE), "model": get(EXIF_MODEL), "lens": get(EXIF_LENS), "focal": get(EXIF_FOCAL)}


def _write_working_jpeg(src: Path, dst: Path) -> dict:
    """Copies/converts one photo. Returns metadata (raw size, orientation, camera key)."""
    import piexif

    suffix = src.suffix.lower()
    if suffix in (".heic", ".heif"):
        from pillow_heif import register_heif_opener
        register_heif_opener()
    with Image.open(src) as im:
        info = _exif_info(im)
        w, h = im.size  # raw pixel grid (orientation not applied)
        if suffix in (".jpg", ".jpeg"):
            shutil.copyfile(src, dst)
            if info["orientation"] != 1:
                try:
                    exif = piexif.load(str(dst))
                    exif["0th"][piexif.ImageIFD.Orientation] = 1
                    piexif.insert(piexif.dump(exif), str(dst))
                except Exception:
                    # Unparseable EXIF: re-encode raw pixels without EXIF orientation.
                    im.convert("RGB").save(dst, quality=97, subsampling=0)
        else:
            # HEIC/PNG: one high-quality encode of the raw pixel grid; EXIF kept minus orientation.
            exif = im.getexif()
            if EXIF_ORIENTATION in exif:
                exif[EXIF_ORIENTATION] = 1
            im.convert("RGB").save(dst, quality=97, subsampling=0, exif=exif.tobytes() if exif else b"")
    info.update(width=w, height=h)
    return info


def ingest_photos(job_dir: Path, files: list[Path], progress: ProgressFn) -> dict:
    images = job_dir / "images"
    shutil.rmtree(images, ignore_errors=True)
    files = sorted(files, key=lambda p: p.name)
    warnings = []
    if len(files) > settings.max_images:
        idx = np.linspace(0, len(files) - 1, settings.max_images).round().astype(int)
        files = [files[i] for i in sorted(set(idx))]
        warnings.append(f"Used {len(files)} evenly spaced photos (limit {settings.max_images}).")
    groups: dict[tuple, str] = {}
    meta = {}
    used = set()
    for i, src in enumerate(files):
        tmp = job_dir / "tmp_ingest.jpg"
        info = _write_working_jpeg(src, tmp)
        key = (info["make"], info["model"], info["lens"], info["focal"], info["width"], info["height"])
        group = groups.setdefault(key, f"g{len(groups)}")
        base = safe_name(src.name)
        name = f"{group}/{base}.jpg"
        n = 1
        while name in used:
            name = f"{group}/{base}_{n}.jpg"
            n += 1
        used.add(name)
        (images / group).mkdir(parents=True, exist_ok=True)
        shutil.move(tmp, images / name)
        meta[name] = {"orientation": info["orientation"], "width": info["width"], "height": info["height"],
                      "group": group, "source": src.name, "camera": " ".join(filter(None, key[:4]))}
        progress((i + 1) / len(files), f"Preparing photo {i + 1}/{len(files)}")
    if len(groups) > 1:
        warnings.append(f"{len(groups)} different camera/lens settings detected; each gets its own calibration.")
    return {"meta": meta, "warnings": warnings}


def _probe_duration(video: Path) -> float:
    ffprobe = shutil.which("ffprobe") or "ffprobe"
    out = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration", "-of",
                          "default=nw=1:nk=1", str(video)], capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        raise ToolError("Couldn't read the video (unsupported format?)")


def sharpness(path: Path) -> float:
    """Variance of the Laplacian on the central 60% (where the object usually is), downscaled."""
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    crop = img[int(0.2 * h):int(0.8 * h), int(0.2 * w):int(0.8 * w)]
    s = 960 / max(crop.shape)
    if s < 1:
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def ingest_video(job_dir: Path, video: Path, progress: ProgressFn, log: Path, cancel=None) -> dict:
    duration = _probe_duration(video)
    if duration > settings.max_video_seconds:
        raise ToolError(f"Video is {duration:.0f} s long; the limit is {settings.max_video_seconds} s.")
    if duration < 5:
        raise ToolError("Video is too short. Record at least a full slow circle around the object.")
    cand = job_dir / "frames_all"
    shutil.rmtree(cand, ignore_errors=True)
    cand.mkdir(parents=True)
    fps = 4 if duration <= 90 else 3
    progress(0.05, "Extracting video frames")
    # ffmpeg applies the rotation metadata, so frames are upright (orientation 1).
    run([settings.ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(video), "-vf", f"fps={fps}",
         "-q:v", "2", str(cand / "f_%05d.jpg")], log, cancel=cancel)
    frames = sorted(cand.glob("f_*.jpg"))
    if len(frames) < 20:
        raise ToolError("Too few usable frames in the video.")
    scores = []
    for i, f in enumerate(frames):
        scores.append(sharpness(f))
        if i % 20 == 0:
            progress(0.1 + 0.6 * i / len(frames), f"Checking sharpness {i}/{len(frames)}")
    scores = np.array(scores)
    target = int(np.clip(duration * 1.6, 60, min(220, settings.max_images)))
    windows = np.array_split(np.arange(len(frames)), min(target, len(frames)))
    blur_floor = 0.35 * np.median(scores)
    chosen = []
    for win in windows:
        best = win[np.argmax(scores[win])]
        if scores[best] >= blur_floor:
            chosen.append(best)
    warnings = []
    if len(chosen) < 0.6 * len(windows):
        warnings.append("Much of the video is blurry. Move slower or add light for a better result.")
    if len(chosen) < 20:
        raise ToolError("The video is too blurry to reconstruct. Move slower and use more light.")
    images = job_dir / "images" / "g0"
    shutil.rmtree(job_dir / "images", ignore_errors=True)
    images.mkdir(parents=True)
    meta = {}
    for k, idx in enumerate(chosen):
        name = f"g0/frame_{k:04d}.jpg"
        shutil.copyfile(frames[idx], job_dir / "images" / name)
        with Image.open(frames[idx]) as im:
            w, h = im.size
        meta[name] = {"orientation": 1, "width": w, "height": h, "group": "g0", "source": frames[idx].name,
                      "camera": "video", "sharpness": float(scores[idx])}
    shutil.rmtree(cand, ignore_errors=True)
    progress(1.0, f"Selected {len(chosen)} sharp frames")
    return {"meta": meta, "warnings": warnings}


def ingest_native(job_dir: Path, archive: Path, progress: ProgressFn, reference: dict | None = None) -> dict:
    """ScanForge iOS 'Export for PC' zip: pass_N/*.jpg (+ optional masks) and manifest.json with
    ARKit metadata. v1 reconstructs the largest pass; ARKit camera centres provide metric scale."""
    extract = job_dir / "native"
    shutil.rmtree(extract, ignore_errors=True)
    extract.mkdir(parents=True)
    base = extract.resolve()
    allowed = PHOTO_EXT | {".json", ".png"}
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if not m.is_dir()]
        if len(members) > 4 * settings.max_images + 50:
            raise ToolError("The capture zip contains too many files.")
        if sum(m.file_size for m in members) > settings.max_upload_bytes:
            raise ToolError("The capture zip is too large when unpacked.")
        written = 0
        for m in members:
            if Path(m.filename).suffix.lower() not in allowed:
                continue  # only images, masks and the manifest are needed
            target = (extract / m.filename).resolve()
            if not target.is_relative_to(base):
                raise ToolError("Invalid archive (path traversal)")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as dst:
                while block := src.read(1 << 20):
                    written += len(block)
                    if written > settings.max_upload_bytes:  # don't trust declared sizes
                        raise ToolError("The capture zip is too large when unpacked.")
                    dst.write(block)
    manifests = list(extract.rglob("manifest.json"))
    if not manifests:
        raise ToolError("This zip has no manifest.json. Is it a ScanForge 'Export for PC' file?")
    root = manifests[0].parent.resolve()
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    if reference is not None:
        from ..reference import validate_native_manifest
        try:
            validate_native_manifest(manifest, root, reference)
        except ValueError as e:
            raise ToolError(str(e)) from e

    def capture_file(rel: str) -> Path | None:
        """Manifest paths must stay inside the extracted capture and name an image file."""
        p = (root / str(rel)).resolve()
        if not p.is_relative_to(root) or not p.is_file() or p.suffix.lower() not in PHOTO_EXT:
            return None
        return p
    passes: dict[int, list[dict]] = {}
    for rec in manifest.get("images", []):
        passes.setdefault(int(rec.get("pass", 0)), []).append(rec)
    if not passes:
        raise ToolError("The capture contains no images.")
    main_pass = max(passes, key=lambda p: len(passes[p]))
    warnings = []
    if len(passes) > 1 and reference is None:
        warnings.append(f"Capture has {len(passes)} passes (flipped object). Pass {main_pass} was reconstructed; "
                        "merging flipped passes is not supported yet.")
    records = manifest["images"] if reference is not None else passes[main_pass]
    files = [p for p in (capture_file(rec.get("file", "")) for rec in records) if p]
    if len(files) < 10:
        raise ToolError(f"Only {len(files)} usable photos in the capture.")
    result = ingest_photos(job_dir, files, progress)
    # ARKit camera centres (metric) for scale; matched by original file name.
    by_source = {Path(rec["file"]).name: rec for rec in records}
    arkit = {}
    for name, info in result["meta"].items():
        rec = by_source.get(info["source"])
        if rec and rec.get("cameraToWorld"):
            m = np.array(rec["cameraToWorld"], dtype=float).reshape(4, 4)
            arkit[name] = m[:3, 3].tolist()
    (job_dir / "arkit_centres.json").write_text(json.dumps(arkit), encoding="utf-8")
    result["warnings"] = warnings + result["warnings"]
    return result
