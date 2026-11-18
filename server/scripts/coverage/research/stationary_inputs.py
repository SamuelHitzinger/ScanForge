"""Prepare per-sample RGB, depth, and gyro inputs for the causal stationary replay."""
from __future__ import annotations

import argparse
from collections import Counter, deque
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scanforge_server.handheld.bundle import Bundle
from scanforge_server.handheld.capture_calibration import CalibrationResolver, lens_spec, lut_from_spec, rgb_K, scaled_K
from scanforge_server.handheld.recon.attitude import DEVICE_TO_CAMERA, quaternion_matrix


IMAGE_SIZE = (640, 480)


class Segments:
    def __init__(self, root, size):
        self.root = root
        self.size = size
        self.segment = None
        self.images = None

    def get(self, row):
        index = row["seg"]
        if self.segment != index:
            w, h = self.size
            movie = self.root / "video" / f"seg_{index:04d}.mov"
            result = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-filter_threads", "1", "-noautorotate",
                "-i", str(movie), "-vf", f"scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                stdout=subprocess.PIPE, check=True)
            self.images = np.frombuffer(result.stdout, np.uint8).reshape(-1, h, w)
            self.segment = index
        return self.images[row["seg_frame"]]


def lift(pixels, depth, K_rgb, K_depth, lens, *, max_depth=3.0):
    """Rectified RGB feature ray to same optical depth frame's raw bilinear samples."""
    pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(K_rgb).T
    h, w = depth.shape
    uv = (rays @ K_depth.T)[:, :2]
    if lens is not None:
        uv = lens.map_grid(uv, (w, h))
    i, j = np.floor(uv).astype(int).T
    inside = np.flatnonzero((i >= 0) & (i < w-1) & (j >= 0) & (j < h-1))
    i, j = i[inside], j[inside]
    z = np.stack([depth[j, i], depth[j, i+1], depth[j+1, i], depth[j+1, i+1]], axis=1)
    good = ((z > .10) & (z <= max_depth)).all(axis=1) & (np.ptp(z, axis=1) < np.maximum(.009, .018*z[:, 0]))
    x, y = (uv[inside[good]] - np.c_[i[good], j[good]]).T
    weights = np.stack([(1-x)*(1-y), x*(1-y), (1-x)*y, x*y], axis=1)
    distance = 1 / np.sum(weights/z[good], axis=1)
    xyz = np.full((len(pixels), 3), np.nan)
    xyz[inside[good]] = distance[:, None] * rays[inside[good]]
    return xyz


def export(bundle_path, output, stride, size, limit=None):
    bundle = Bundle.load(bundle_path)
    if (bundle.orientation["camera_position"] != "back" or bundle.orientation["mirrored"] is not False
            or (bundle.depth_format or {}).get("registered_to_rgb") is not True):
        raise ValueError("Stationary replay requires the registered rear sensor")
    calibration = CalibrationResolver(bundle)
    scan = next(p for p in bundle.phases if p["name"] == "scan")
    recent = deque(maxlen=8)
    counts = Counter()
    rows = []
    output.mkdir(parents=True, exist_ok=True)
    decoder = Segments(bundle.root, size)
    u, v = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    grid = np.c_[u.ravel(), v.ravel()]
    for f in bundle.frames:
        stamp = f.get("t_rgb", f.get("t_depth"))
        if stamp is None or not scan["t0"] <= stamp <= scan["t1"]:
            continue
        if "seg" in f and "t_rgb" in f and (not recent or f["t_rgb"] > recent[-1]["t_rgb"]):
            recent.append(f)
        while recent and stamp - recent[0]["t_rgb"] > .2:
            recent.popleft()
        if "chunk" not in f or "t_depth" not in f:
            continue
        counts["depth_callbacks"] += 1
        if (counts["depth_callbacks"] - 1) % stride:
            continue
        counts["sampled"] += 1
        if not recent:
            counts["unpaired"] += 1
            continue
        match = min(recent, key=lambda r: abs(r["t_rgb"] - f["t_depth"]))
        delta = match["t_rgb"] - f["t_depth"]
        if abs(delta) > min(.025, calibration.interval / 2) + 1e-9:
            counts["unpaired"] += 1
            continue
        raw_cal = calibration.inline(f)
        if raw_cal is None or "K" not in match or "K_ref" not in match:
            counts["missing_inline_calibration"] += 1
            continue
        depth = bundle.depth(f)
        if depth is None:
            counts["missing_depth"] += 1
            continue
        q = bundle.frame_attitude(match)
        error = match.get("motion_association_error_s")
        if q is None or error is None or abs(error) > .020 or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-6:
            counts["missing_attitude"] += 1
            continue
        K_depth = scaled_K(raw_cal["depth_intrinsics"], raw_cal["depth_intrinsics_reference"], depth.shape[::-1], raw_cal["pixel_origin"])
        K_rgb = rgb_K(match, raw_cal, size)
        spec = lens_spec(raw_cal, depth.shape[::-1])
        if spec["state"] == "unavailable":
            counts["missing_lens_map"] += 1
            continue
        lens = lut_from_spec(spec)
        map_uv = lens.map_grid(grid, size).reshape(size[1], size[0], 2).astype(np.float32) if lens else None
        gray = decoder.get(match)
        if map_uv is not None:
            gray = cv2.remap(gray, map_uv, None, cv2.INTER_LINEAR)
        file_stem = f"{match['id']:06d}"
        if not cv2.imwrite(str(output / f"{file_stem}.png"), gray, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Could not write frame {file_stem}")
        np.save(output / f"{file_stem}.npy", depth, allow_pickle=False)
        rows.append(dict(id=match["id"], time=match["t_rgb"], depth_id=f["id"], depth_time=f["t_depth"],
                         delta_s=delta, motion_error_s=error, K_rgb=K_rgb.tolist(), K_depth=K_depth.tolist(),
                         lens=spec, gyro_R=(quaternion_matrix(q) @ DEVICE_TO_CAMERA.T).tolist()))
        counts["exported"] += 1
        counts["earlier_rgb_callback"] += int(match["id"] != f["id"])
        if limit is not None and len(rows) >= limit:
            break
    result = dict(scan=[scan["t0"], scan["t1"]], source=bundle.root.name, stride=stride, size=size,
                  counts=dict(counts), frames=rows)
    (output / "frames.json").write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    print(json.dumps({**result, "frames": len(rows)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--width", type=int, default=IMAGE_SIZE[0])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.stride < 1 or args.width < 80 or args.width % 4 or (args.limit is not None and args.limit < 1):
        parser.error("stride/limit must be positive and width a multiple of four, ≥80")
    cv2.setNumThreads(1)
    export(args.bundle, args.output, args.stride, (args.width, args.width*3//4), args.limit)


if __name__ == "__main__":
    main()
