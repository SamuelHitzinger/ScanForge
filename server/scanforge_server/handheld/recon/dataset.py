"""Read-only view of a published v2 observation dataset for one chosen segment.

The dataset (docs/V2-PIPELINE.md, ``scanforge-segmented-observations-v3``) keeps every
frame in its own camera frame. This module only reads it: rectified RGB, categorical
labels, registered depth and the shared pinhole camera. Nothing here estimates a pose.

Conventions: OpenCV camera axes (x right, y down, z forward), metres, integer pixel
centres. ``K`` always belongs to the image size it is returned with.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..capture_calibration import scaled_K

SCHEMA = "scanforge-segmented-observations-v3"
SEGMENTS = {"background": 0, "focus": 1, "occluder": 2, "uncertain": 3}


class DatasetError(ValueError):
    pass


class NoDataset(DatasetError):
    """Nothing has been published to read (segmentation has not finished, or its dataset was
    deselected). Unlike a dataset that exists and cannot be read, this is not a fault."""


def segment_value(segment) -> int:
    """'focus' / 'background' / 'occluder' or a label value -> label value."""
    if isinstance(segment, str):
        if segment not in SEGMENTS or segment == "uncertain":
            raise DatasetError(f"Unknown segment {segment!r}; choose one of focus, background, occluder")
        return SEGMENTS[segment]
    value = int(segment)
    if value not in (0, 1, 2):
        raise DatasetError(f"Segment label {value} cannot be reconstructed")
    return value


@dataclass(frozen=True)
class Frame:
    id: int
    t: float | None
    phase: str | None
    confident: bool                 # machine checks accept the focus label of this frame
    rgb_working: Path | None        # up to the full working side; a subset of frames
    rgb_tracking: Path | None       # smaller, every segmented frame
    labels_working: Path | None
    labels_tracking: Path | None
    depth: Path | None
    status: dict

    @property
    def has_rgb(self) -> bool:
        return bool(self.rgb_working or self.rgb_tracking)

    @property
    def has_labels(self) -> bool:
        return bool(self.labels_working or self.labels_tracking)


def capture_workflow(obs) -> str | None:
    """What the person recording said they were doing: "static" (the object stands, the phone walks
    round it) or "in_hand", from the recording's own manifest; None when the dataset does not say
    (older builds, synthetic recordings). A statement, not a measurement: it may order or skip a
    test, it never replaces one."""
    root = getattr(obs, "job_dir", None)
    if root is None:
        return None
    for path in sorted(Path(root).glob("bundle/*/manifest.json")) + sorted(Path(root).glob("bundle/manifest.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8")).get("workflow")
        except (OSError, ValueError):
            continue
        return value if value in ("static", "in_hand") else None
    return None


class Observations:
    """One immutable dataset revision of a job."""

    def __init__(self, job_dir: Path, manifest: dict):
        self.job_dir = Path(job_dir)
        self.manifest = manifest
        self.revision = manifest["revision"]
        camera = manifest["camera"]
        self.size = (int(camera["width"]), int(camera["height"]))
        self.K = np.asarray(camera["K"], float).reshape(3, 3)
        if manifest.get("axes") != "OpenCV x-right,y-down,z-forward" or manifest.get("units") != "m":
            raise DatasetError("Unsupported dataset coordinate convention")

        def path(record):
            return self.job_dir / record["path"] if record else None

        self.frames: list[Frame] = []
        for row in manifest["frames"]:
            self.frames.append(Frame(
                id=int(row["id"]), t=row.get("timestamp_s"), phase=row.get("phase"),
                confident=bool(row.get("object_confident_machine")),
                rgb_working=path(row.get("rgb_working")), rgb_tracking=path(row.get("rgb_tracking")),
                labels_working=path(row.get("labels_working")), labels_tracking=path(row.get("labels_tracking")),
                depth=path(row.get("depth")), status=row.get("segmentation_status") or {}))
        self.by_id = {f.id: f for f in self.frames}
        # Tests can substitute known-true label maps: frame id -> uint8 map or None (keep the dataset's).
        self.labels_hook = None

    @classmethod
    def open(cls, job_dir, revision: str | None = None) -> "Observations":
        job_dir = Path(job_dir)
        if revision is None:
            pointer = job_dir / "prepared/current.json"
            if not pointer.is_file():
                raise NoDataset("No published observation dataset (segmentation has not finished)")
            revision = json.loads(pointer.read_text(encoding="utf-8"))["revision"]
        path = job_dir / "prepared" / str(revision) / "manifest.json"
        if not path.is_file():
            raise DatasetError(f"Observation dataset {revision} is missing")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("schema") != SCHEMA:
            raise DatasetError(f"Unsupported observation schema {manifest.get('schema')!r}")
        return cls(job_dir, manifest)

    # ------------------------------------------------------------------ access
    def K_for(self, size) -> np.ndarray:
        return scaled_K(self.K, self.size, size)

    def usable(self, segment=1) -> list[Frame]:
        """Frames that can contribute to the chosen segment: RGB and labels exist, and for the
        focus target the machine checks accepted the frame."""
        value = segment_value(segment)
        return [f for f in self.frames if f.has_rgb and f.has_labels and (f.confident or value != 1)]

    def image(self, frame_id: int, prefer: str = "working"):
        """(BGR image, K of that image). ``prefer`` picks working or tracking RGB when both exist."""
        f = self.by_id[frame_id]
        order = (f.rgb_working, f.rgb_tracking) if prefer == "working" else (f.rgb_tracking, f.rgb_working)
        for p in order:
            if p is not None:
                image = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if image is None:
                    raise DatasetError(f"Unreadable RGB for frame {frame_id}")
                return image, self.K_for(image.shape[1::-1])
        raise DatasetError(f"Frame {frame_id} has no RGB")

    def labels(self, frame_id: int, size=None) -> np.ndarray:
        """Categorical label map, resampled without interpolation to ``size`` (w, h) if given."""
        f = self.by_id[frame_id]
        best = self.labels_hook(frame_id) if self.labels_hook is not None else None
        if best is not None and (size is None or best.shape[1::-1] == tuple(size)):
            return best
        for p in () if best is not None else (f.labels_working, f.labels_tracking):
            if p is None:
                continue
            lab = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if lab is None:
                raise DatasetError(f"Unreadable labels for frame {frame_id}")
            if size is None or lab.shape[1::-1] == tuple(size):
                return lab
            best = lab if best is None else best
        if best is None:
            raise DatasetError(f"Frame {frame_id} has no labels")
        return cv2.resize(best, tuple(size), interpolation=cv2.INTER_NEAREST_EXACT)

    def depth(self, frame_id: int):
        """Registered depth of the frame: dict(depth [h, w] metres with 0 = none, K, conf | None)."""
        f = self.by_id[frame_id]
        if f.depth is None:
            return None
        with np.load(f.depth, allow_pickle=False) as data:
            z = np.asarray(data["depth"], np.float32)
            valid = np.isfinite(z) & (z > 0)
            if "valid" in data.files:
                valid &= np.asarray(data["valid"], bool)
            return {"depth": np.where(valid, z, 0).astype(np.float32),
                    "K": np.asarray(data["K"], float).reshape(3, 3),
                    "conf": np.asarray(data["conf"]) if "conf" in data.files else None}
