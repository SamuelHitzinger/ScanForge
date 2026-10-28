"""Explicit occlusion transport used by both tracking and SDF refinement."""
from pathlib import Path
import cv2
import numpy as np


def load_exclusion(reader, index):
    """Do not silently replace missing occluder/unknown masks with all-visible."""
    name = Path(reader.color_files[index]).name
    root = Path(reader.video_dir)
    result = np.zeros((reader.H, reader.W), np.uint8)
    for folder in ("occluders", "unavailable"):
        image = cv2.imread(str(root / folder / name), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 2 or image.dtype != np.uint8:
            raise ValueError(f"missing/invalid explicit {folder} mask for {name}")
        # The runner disables upstream resizing; shape mismatch means bad alignment.
        if image.shape != result.shape:
            raise ValueError(f"unaligned {folder} mask for {name}: {image.shape} != {result.shape}")
        result[image > 0] = 255
    return result
