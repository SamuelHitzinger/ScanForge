"""Read timestamped causal masks and sample calibrated RGB-grid centres."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np


SCHEMA = "scanforge-causal-edgetam-masks-v1"
TIME_TOLERANCE = 1e-6


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def artifact(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Artifact escapes its root: {relative}")
    return path


def read_mask(path, size):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape[::-1] != tuple(size):
        raise ValueError(f"Unexpected mask dimensions: {path}")
    return image


def sample_native_mask(mask, xy, foreground=255):
    """Use LiveSegmenter's native_norm sampling and reject out-of-grid points."""
    valid = (np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1) & (xy < 1).all(axis=1))
    indices = (xy[valid] * mask.shape[::-1]).astype(int)
    values = np.zeros(len(xy), dtype=bool)
    values[valid] = mask[indices[:, 1], indices[:, 0]] == foreground
    return values


def grid_centres(size, calibrated_size):
    """Pixel centres in a resized common grid expressed in its calibrated grid."""
    w, h = size
    tw, th = calibrated_size
    yy, xx = np.indices((h, w))
    return np.c_[(xx.ravel() + .5) * tw / w - .5,
                 (yy.ravel() + .5) * th / h - .5]


class CausalMaskStream:
    """Read only the selected PNG for an exact frame. Missing masks stay missing."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest = read_json(self.root / "manifest.json")
        done = read_json(self.root / "replay.done")
        if (self.manifest["schema"] != SCHEMA or self.manifest["mask_space"] != "native_norm"
                or self.manifest["mask_size"] != [256, 256]
                or self.manifest["mask_foreground"] != 255):
            raise ValueError("Expected the 256×256 native_norm causal mask stream")
        journal = artifact(self.root, self.manifest["frames"])
        with journal.open(encoding="utf-8") as stream:
            self.frames = tuple(json.loads(line) for line in stream)
        self.by_id = {row["id"]: row for row in self.frames}
        if len(self.by_id) != len(self.frames) or len(self.frames) != done["frames"]:
            raise ValueError("Committed count disagrees with the causal mask journal")
        if (len(self.frames) != self.manifest["requested_frames"]
                or any(not math.isfinite(row["time_s"]) for row in self.frames)
                or any(a["time_s"] >= b["time_s"] for a, b in zip(self.frames, self.frames[1:]))):
            raise ValueError("Causal masks must follow the declared increasing RGB schedule")

    def read(self, frame_id, time_s, *, strict_gate=True):
        """Return the native mask for this RGB frame, or None if it has no accepted mask."""
        row = self.by_id.get(frame_id)
        if row is None:
            return None
        if not math.isclose(row["time_s"], time_s, rel_tol=0, abs_tol=TIME_TOLERANCE):
            raise ValueError(f"Causal mask timestamp disagrees at frame {frame_id}")
        if row["status"] != "accepted" or (strict_gate and not row["strict_gate_active"]):
            return None
        return read_mask(artifact(self.root, row["mask"]), self.manifest["mask_size"])

    def common_grid(self, frame_id, time_s, spaces, size, *, strict_gate=True):
        """Pull the mask onto a centre-scaled common RGB grid using its frame calibration.

        A registered depth grid can use this after its K is verified to be the same
        centre scaling of the common RGB K. This does not handle an independent depth K.
        """
        mask = self.read(frame_id, time_s, strict_gate=strict_gate)
        if mask is None:
            return None
        if tuple(spaces.data["native"]) != tuple(self.manifest["native_size"]):
            raise ValueError("Mask and calibration disagree on native RGB dimensions")
        tracking = grid_centres(size, spaces.data["tracking"])
        native = spaces.convert(tracking, "tracking", "native_norm", frame_id)
        return sample_native_mask(mask, native).reshape(size[1], size[0])
