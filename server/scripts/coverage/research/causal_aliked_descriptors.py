"""Extract independent ALIKED descriptors for chronological replay using COLMAP CPU.

This writes a new feature database from source images. It never opens a
reconstruction, match graph or existing SfM feature database.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import tempfile

import cv2
import numpy as np

from proto_obj6 import TRACK_SIZE, replay_inputs


def extract(job, revision, colmap, model, stride, out):
    obs, available, _, _, _ = replay_inputs(job, revision)
    with tempfile.TemporaryDirectory(prefix="scanforge-aliked-") as directory:
        scratch = Path(directory)
        images, masks = scratch / "images", scratch / "masks"
        images.mkdir()
        masks.mkdir()
        for frame in available[::stride]:
            name = f"{frame.id:06d}.png"
            image, _ = obs.image(frame.id, prefer="tracking")
            reduced = cv2.resize(image, TRACK_SIZE, interpolation=cv2.INTER_AREA)
            labels = obs.labels(frame.id, TRACK_SIZE) == 1
            interior = cv2.erode(labels.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
            if not cv2.imwrite(str(images / name), reduced) or not cv2.imwrite(str(masks / f"{name}.png"), interior):
                raise OSError(f"Failed to prepare image {frame.id} for ALIKED")
        db = scratch / "descriptors.db"
        process = subprocess.run([str(colmap), "feature_extractor", "--database_path", str(db),
            "--image_path", str(images), "--ImageReader.mask_path", str(masks), "--ImageReader.single_camera", "1",
            "--FeatureExtraction.type", "ALIKED_N16ROT", "--FeatureExtraction.use_gpu", "0",
            "--FeatureExtraction.num_threads", "2", "--FeatureExtraction.max_image_size", str(max(TRACK_SIZE)),
            "--AlikedExtraction.max_num_features", "900", "--AlikedExtraction.min_score", ".10",
            "--AlikedExtraction.n16rot_model_path", str(model)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", timeout=450)
        if process.returncode:
            raise RuntimeError(process.stdout[-6000:])
        output = {}
        with closing(sqlite3.connect(db)) as sql:
            rows = sql.execute(
                "SELECT i.name,k.rows,k.cols,k.data,d.rows,d.cols,d.data FROM images AS i "
                "JOIN keypoints AS k ON i.image_id=k.image_id JOIN descriptors AS d ON i.image_id=d.image_id")
            for name, n, dims, kdata, m, channels, data in rows:
                if n != m or n == 0 or dims < 2 or data is None:
                    continue
                frame_id = int(Path(name).stem)
                # COLMAP uses top-left image corner as origin, OpenCV integer pixel centres.
                output[f"xy_{frame_id}"] = np.frombuffer(kdata, np.float32).reshape(n, dims)[:, :2] - .5
                # COLMAP's SQLite descriptor matrix is byte-shaped for all feature
                # types. ALIKED N16ROT stores 128 float32 values, or 512 bytes/row.
                descriptor = np.frombuffer(data, dtype="<f4").reshape(n, -1)
                if (descriptor.shape[1] != 128 or channels not in (128, 512)
                        or not np.allclose(np.linalg.norm(descriptor, axis=1), 1.0, atol=.005)):
                    raise ValueError("Expected unit-normalized ALIKED N16ROT float32 descriptors")
                output[f"descriptor_{frame_id}"] = descriptor
        output["image_size"] = np.array(TRACK_SIZE)
        output["stride"] = stride
        print(f"Extracted {len([key for key in output if key.startswith('xy_')])} fresh CPU ALIKED frames")
        np.savez_compressed(out, **output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--colmap", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    extract(args.job, args.revision, args.colmap, args.model, args.stride, args.out)
