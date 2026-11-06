"""E0 sensor comparison for Sensor Lab recordings (docs/HANDHELD-PLAN.md §6).

    python -m scanforge_server.handheld.e0 <recording folder | .zip | lab job folder> [...] [--json out.json]

Per recording (phone static, scene static, see the in-app test protocol):
- valid depth coverage (whole map, centre box)
- centre-box median depth and its jitter over time (std of the per-frame medians)
- temporal noise: median over the central 60 % of the per-pixel std across frames
- flat targets: RANSAC plane through the per-pixel median depth (central 60 %) ->
  flatness (RMS / p95 residual), tilt vs. the optical axis, distance along the optical axis,
  and bias vs. the distance typed into the app (tape measure, so only indicative: ±5 mm and the
  camera's entrance pupil isn't the phone's front face)
- RGB sharpness (variance of the Laplacian, central third) if ffmpeg is available

Legacy plane diagnostics retain their labelled central-region distortion approximation.
New inline data uses bounded per-sample calibrated raw rays, including nonzero LUTs.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import warnings
import zlib
from pathlib import Path

import numpy as np

from .bundle import _PATHS, Bundle, BundleError, extract_zip

MAX_FRAMES = 300


def _box(h: int, w: int, frac: float) -> tuple[slice, slice]:
    bh, bw = max(4, int(h * frac)), max(4, int(w * frac))
    y0, x0 = (h - bh) // 2, (w - bw) // 2
    return slice(y0, y0 + bh), slice(x0, x0 + bw)


def backproject(depth: np.ndarray, intr: tuple[float, float, float, float], region: tuple[slice, slice]) -> np.ndarray:
    fx, fy, cx, cy = intr
    ys, xs = np.mgrid[region[0], region[1]]
    z = depth[region]
    ok = np.isfinite(z)
    x = (xs[ok] - cx) * z[ok] / fx
    y = (ys[ok] - cy) * z[ok] / fy
    return np.column_stack([x, y, z[ok]]).astype(np.float64)


def fit_plane(points: np.ndarray, threshold: float = 0.005, iters: int = 300, seed: int = 0):
    """RANSAC + SVD refit. Returns (normal, d, inlier mask) with n·p + d = 0 and n_z < 0
    (normal points back towards the camera)."""
    if len(points) < 50:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        p = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        d = -n @ p[0]
        inliers = np.abs(points @ n + d) < threshold
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.sum() < 30:
        return None
    sel = points[best]
    centroid = sel.mean(axis=0)
    _, _, vt = np.linalg.svd(sel - centroid, full_matrices=False)
    n = vt[-1]
    if n[2] > 0:
        n = -n
    d = -n @ centroid
    inliers = np.abs(points @ n + d) < threshold
    return n, d, inliers


def sharpness(bundle: Bundle, ffmpeg: str = "ffmpeg", fps: float = 2.0) -> float | None:
    """Median variance-of-Laplacian of the central third of the frames (grey, full resolution)."""
    values = []
    for seg in bundle.manifest.get("video_segments", []):
        if not _PATHS["video"].match(str(seg.get("file", ""))):
            continue
        path = bundle.root / seg["file"]
        w, h = int(seg.get("width", 0)), int(seg.get("height", 0))
        if not path.exists() or not w or not h:
            continue
        cw, ch = w // 3 // 2 * 2, h // 3 // 2 * 2
        cmd = [ffmpeg, "-v", "error", "-i", str(path), "-vf",
               f"fps={fps},crop={cw}:{ch},format=gray", "-f", "rawvideo", "-"]
        try:
            out = subprocess.run(cmd, capture_output=True, timeout=300).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        n = len(out) // (cw * ch)
        frames = np.frombuffer(out[: n * cw * ch], dtype=np.uint8).reshape(n, ch, cw).astype(np.float32)
        for f in frames:
            lap = f[1:-1, 2:] + f[1:-1, :-2] + f[2:, 1:-1] + f[:-2, 1:-1] - 4 * f[1:-1, 1:-1]
            values.append(float(lap.var()))
    return float(np.median(values)) if values else None


def analyse(bundle: Bundle, with_sharpness: bool = True, ffmpeg: str = "ffmpeg") -> dict:
    report: dict = {"recording": bundle.root.name, "mode": bundle.mode, "tags": bundle.tags,
                    "verify": bundle.verify(decode_depth=True)}
    frames = bundle.depth_frames()
    if not frames:
        report["error"] = "no depth frames"
        return report
    step = max(1, math.ceil(len(frames) / MAX_FRAMES))
    sel = frames[::step]
    maps = [m for m in (bundle.depth(f) for f in sel) if m is not None]
    stack = np.stack(maps)
    n, h, w = stack.shape
    valid = np.isfinite(stack)
    centre = _box(h, w, 0.10)
    central = _box(h, w, 0.60)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        series = np.array([np.nanmedian(s[centre]) for s in stack])
        median_map = np.nanmedian(stack, axis=0)
        std_map = np.nanstd(stack, axis=0)
    enough = valid.sum(axis=0) >= max(2, n // 2)
    noise = std_map[central][enough[central]]
    ok_series = series[np.isfinite(series)]
    report.update({
        "depth_shape": [h, w],
        "frames_used": int(n),
        "valid_fraction": float(valid.mean()),
        "valid_fraction_centre": float(valid[:, centre[0], centre[1]].mean()),
        "centre_depth_m": float(np.median(ok_series)) if len(ok_series) else None,
        "centre_jitter_mm": float(np.std(ok_series) * 1000) if len(ok_series) > 1 else None,
        "temporal_noise_mm": float(np.median(noise) * 1000) if noise.size else None,
    })
    intr = bundle.depth_intrinsics(sel[0], (h, w))
    report["depth_intrinsics"] = list(intr) if intr else None
    if any('depth_cal' in f for f in sel):
        from .capture_calibration import CalibrationResolver, depth_rays
        resolver = CalibrationResolver(bundle)
        clouds = []
        per_frame_limit = max(1, 30_000 // len(sel))
        for f, raw in zip(sel, maps):
            yy, xx = np.indices((h, w))
            mask = np.zeros((h, w), bool)
            mask[central] = True
            yy, xx = np.where(mask & np.isfinite(raw) & (raw > 0))
            if len(xx) > per_frame_limit:
                take = np.linspace(0, len(xx)-1, per_frame_limit, dtype=int)
                xx, yy = xx[take], yy[take]
            resolved = resolver.depth(f, (w, h))
            rays = depth_rays(np.c_[xx, yy], (w, h), resolved, mirrored=bundle.orientation['mirrored'])
            z = raw[yy, xx].astype(float)
            df = bundle.depth_format or {'type': 'z', 'units': 'm'}
            if (df['type'], df['units']) == ('range', 'm'):
                z /= np.linalg.norm(rays, axis=1)
            elif (df['type'], df['units']) == ('disparity', '1/m'):
                z = 1/z
            elif (df['type'], df['units']) != ('z', 'm'):
                raise ValueError('Unsupported calibrated E0 depth units')
            clouds.append(rays*z[:, None])
        pts = np.concatenate(clouds)
        single_points = clouds[len(clouds)//2]
        report['plane_input'] = 'per_sample_calibrated_original_rays; max_30000_points; static_scene_protocol_assumed'
    else:
        pts = backproject(median_map, intr, central) if intr else np.empty((0, 3))
        single_points = backproject(maps[len(maps)//2], intr, central) if intr else np.empty((0, 3))
        report['plane_input'] = 'legacy_median_map_single_K_distortion_ignored; historical_approximation'
    report['temporal_noise_provenance'] = 'raw pixel-grid statistic; calibration changes and motion can confound it; not certified sensor noise'
    if len(pts):
        fit = fit_plane(pts)
        if fit:
            nrm, d, inl = fit
            res = pts @ nrm + d
            axis_dist = -d / nrm[2] if abs(nrm[2]) > 1e-6 else None
            plane = {
                "inlier_fraction": float(inl.mean()),
                "rms_mm": float(np.sqrt(np.mean(res[inl] ** 2)) * 1000),
                "p95_abs_mm": float(np.percentile(np.abs(res[inl]), 95) * 1000),
                "tilt_deg": float(math.degrees(math.acos(min(1.0, abs(nrm[2]))))),
                "perpendicular_distance_m": float(abs(d)),
                "axis_distance_m": float(axis_dist) if axis_dist is not None else None,
            }
            # single-frame flatness (what one depth map looks like, before temporal averaging)
            p1 = single_points
            if len(p1):
                r1 = p1 @ nrm + d
                plane["single_frame_rms_mm"] = float(np.sqrt(np.mean(np.clip(r1, -0.05, 0.05) ** 2)) * 1000)
            tag = bundle.tags.get("distance_cm")
            if isinstance(tag, (int, float)) and plane["axis_distance_m"] is not None:
                plane["bias_vs_tag_mm"] = float((plane["axis_distance_m"] - tag / 100.0) * 1000)
            report["plane"] = plane
    if with_sharpness:
        report["rgb_sharpness"] = sharpness(bundle, ffmpeg)
    return report


def _fmt(v, spec=".1f"):
    return "-" if v is None else format(v, spec)


def table(reports: list[dict]) -> str:
    head = ["recording", "mode", "target", "cm", "deg", "valid%", "centre m", "jitter mm", "tnoise mm",
            "plane rms", "1-frame rms", "bias mm", "tilt", "rgb/d fps", "sharp"]
    rows = [head]
    for r in reports:
        p = r.get("plane", {})
        t = r.get("verify", {}).get("timing", {})
        tags = r.get("tags", {})
        rows.append([
            str(r["recording"])[:28], str(r["mode"]), str(tags.get("target", "")), _fmt(tags.get("distance_cm"), ".0f"),
            _fmt(tags.get("angle_deg"), ".0f"), _fmt(100 * r["valid_fraction"], ".0f") if "valid_fraction" in r else "-",
            _fmt(r.get("centre_depth_m"), ".3f"), _fmt(r.get("centre_jitter_mm")), _fmt(r.get("temporal_noise_mm")),
            _fmt(p.get("rms_mm")), _fmt(p.get("single_frame_rms_mm")), _fmt(p.get("bias_vs_tag_mm")),
            _fmt(p.get("tilt_deg")), f"{_fmt(t.get('rgb_fps'), '.0f')}/{_fmt(t.get('depth_fps'), '.0f')}",
            _fmt(r.get("rgb_sharpness"), ".0f"),
        ])
    widths = [max(len(row[i]) for row in rows) for i in range(len(head))]
    return "\n".join("  ".join(c.ljust(widths[i]) for i, c in enumerate(row)) for row in rows)


def _open(path: Path, tmp: Path) -> Bundle:
    if path.suffix.lower() == ".zip":
        return Bundle.load(extract_zip(path, tmp / path.stem))
    return Bundle.load(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E0 sensor comparison for Sensor Lab recordings")
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, help="write all reports to this file")
    ap.add_argument("--no-sharpness", action="store_true")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    args = ap.parse_args(argv)
    reports, failed = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for p in args.paths:
            # One broken recording must not stop the others.
            try:
                b = _open(p, Path(tmp))
                r = analyse(b, with_sharpness=not args.no_sharpness, ffmpeg=args.ffmpeg)
            except (BundleError, zlib.error, ValueError, KeyError, IndexError, TypeError, AttributeError, OSError) as e:
                print(f"{p}: FAILED {e!r}", file=sys.stderr)
                failed += 1
                continue
            for msg in r["verify"]["errors"]:
                print(f"{b.root.name}: ERROR {msg}", file=sys.stderr)
            if not r["verify"]["ok"]:
                failed += 1  # still shown in the table, but the exit status says something is wrong
            reports.append(r)
    if reports:
        print(table(reports))
    if args.json:
        args.json.write_text(json.dumps(reports, indent=1), encoding="utf-8")
    return 1 if failed or not reports else 0


if __name__ == "__main__":
    sys.exit(main())
