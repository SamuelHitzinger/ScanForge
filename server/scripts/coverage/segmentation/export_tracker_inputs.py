"""Export unmasked common-camera RGB and depth on the causal mask schedule."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scanforge_server.handheld.adapter import CoordinateSpaces, adapt_depth, decode_rgb
from scanforge_server.handheld.bundle import Bundle
from scanforge_server.handheld.capture_calibration import scaled_K
from scanforge_server.handheld.provenance import atomic_json, sha256
from scripts.coverage.segmentation.mask_stream import (
    CausalMaskStream, TIME_TOLERANCE, artifact, grid_centres, read_json,
)


MAX_DEPTH_AGE_S = 0.0167
TRACK_SIZE = (640, 480)


class UnmaskedTrackerInputs:
    """Reader with the image and depth fields needed by the common-camera tracker."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest = read_json(self.root / "manifest.json")
        done = read_json(self.root / "inputs.done")
        if done["frames"] != len(self.manifest["frames"]):
            raise ValueError("Unmasked tracker inputs have an incomplete frame index")
        self.K = np.asarray(self.manifest["K"]).reshape(3, 3)
        self.size = tuple(self.manifest["rgb_size"])
        self.info = {r["id"]: r for r in self.manifest["frames"]}
        self.by_id = {
            r["id"]: SimpleNamespace(id=r["id"], t=r["time_s"], phase=r["phase"],
                                     depth=artifact(self.root, r["depth"]) if r["depth"] else None)
            for r in self.info.values()
        }

    def K_for(self, size):
        return scaled_K(self.K, self.size, size)

    def image(self, frame_id, prefer="tracking"):
        path = artifact(self.root, self.info[frame_id]["rgb"])
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape[1::-1] != self.size:
            raise ValueError(f"Invalid unmasked RGB artifact at frame {frame_id}")
        return image, self.K


def export(bundle, camera, spaces, masks, output, phase, size):
    if (sha256(bundle.root / "manifest.json") != masks.manifest["bundle_manifest_sha256"]
            or sha256(bundle.root / "frames.jsonl") != masks.manifest["frame_log_sha256"]):
        raise ValueError("The mask schedule and raw inputs identify different recordings")
    if not camera["rectified"] or tuple(spaces.data["native"]) != tuple(masks.manifest["native_size"]):
        raise ValueError("Expected an RGB coordinate chain matching the recording")
    selected = {r["id"]: r for r in masks.frames if r["phase"] == phase}
    if not selected:
        raise ValueError(f"No queued RGB masks appear in {phase!r}")
    source = {r["id"]: r for r in bundle.frames}
    samples = bundle.depth_samples()
    sample_times = [s["t"] for s in samples]
    grid = grid_centres(size, spaces.data["tracking"])
    K = scaled_K(camera["K"], (camera["width"], camera["height"]), size)
    output.mkdir(parents=True, exist_ok=False)
    (output / "rgb").mkdir()
    (output / "depth").mkdir()

    rows = []
    counts = Counter()
    warnings = []
    with closing(decode_rgb(bundle, warnings=warnings)) as frames:
        for frame_id, bgr in frames:
            if frame_id not in selected:
                continue
            mask_row = selected.pop(frame_id)
            rgb = source[frame_id]
            t = float(rgb["t_rgb"])
            if abs(t - mask_row["time_s"]) > TIME_TOLERANCE:
                raise ValueError(f"Raw RGB and mask schedule timestamps differ at {frame_id}")
            if bgr.shape[1::-1] != tuple(spaces.data["native"]):
                raise ValueError(f"Raw RGB dimensions changed at {frame_id}")
            xy = spaces.convert(grid, "tracking", "native", frame_id).reshape(size[1], size[0], 2)
            xy[~np.isfinite(xy)] = -10_000
            rectified = cv2.remap(bgr, xy.astype(np.float32), None, cv2.INTER_LINEAR)
            gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
            rgb_path = f"rgb/f_{frame_id:06d}.png"
            if not cv2.imwrite(str(output / rgb_path), gray, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Could not save raw-derived RGB {frame_id}")
            row = dict(id=frame_id, time_s=t, phase=phase, rgb=rgb_path, depth=None,
                       depth_association=None, rgb_delivery_s=rgb.get("host_delivery_time"),
                       depth_delivery_s=None, available_s=rgb.get("host_delivery_time"))

            # Pair with the latest eligible depth exposure. That depth can be delivered
            # one callback later than RGB, so record when the pair was actually available.
            i = bisect_right(sample_times, t + TIME_TOLERANCE) - 1
            if i >= 0 and t - sample_times[i] <= MAX_DEPTH_AGE_S:
                pair = dict(samples[i], dt_ms=(sample_times[i] - t) * 1000)
                depth = adapt_depth(bundle, rgb, pair, camera, spaces)
                if depth is not None:
                    depth_path = f"depth/f_{frame_id:06d}.npz"
                    np.savez_compressed(output / depth_path, **depth)
                    delivery = source[pair["frame_id"]].get("host_delivery_time")
                    deliveries = (row["rgb_delivery_s"], delivery)
                    row.update(depth=depth_path, depth_association=pair,
                               depth_delivery_s=delivery,
                               available_s=max(deliveries) if all(v is not None for v in deliveries) else None)
            counts["unmasked_depth" if row["depth"] else "no_eligible_depth"] += 1
            rows.append(row)
            if len(rows) % 50 == 0 or not selected:
                print(f"{len(rows)} RGB and {counts['unmasked_depth']} unmasked depth frames", flush=True)
            if not selected:
                break
    if selected:
        raise ValueError(f"Raw RGB decode omitted {len(selected)} scheduled frames")

    manifest = dict(schema="scanforge-coverage-tracker-inputs-v1", frames=rows, phase=phase,
                    rgb_size=list(size), K=K.ravel().tolist(), counts=dict(counts), warnings=warnings,
                    depth_pairing="latest depth sample at or before RGB exposure within 16.7 ms; buffer until both delivered",
                    calibration="saved ingest common camera and per-frame sensor calibration",
                    bundle_manifest_sha256=masks.manifest["bundle_manifest_sha256"],
                    frame_log_sha256=masks.manifest["frame_log_sha256"])
    atomic_json(output / "manifest.json", manifest)
    atomic_json(output / "inputs.done", {"frames": len(rows)})
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("ingest", type=Path, help="directory containing camera.json and spaces.json")
    parser.add_argument("masks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", default="scan")
    args = parser.parse_args()
    camera = read_json(args.ingest / "camera.json")
    spaces = CoordinateSpaces(read_json(args.ingest / "spaces.json"))
    print(export(Bundle.load(args.bundle), camera, spaces, CausalMaskStream(args.masks),
                 args.output, args.phase, TRACK_SIZE))


if __name__ == "__main__":
    main()
