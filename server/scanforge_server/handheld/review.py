"""Revision-bound review output: segmented camera-frame observations, never object poses."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
import cv2
import numpy as np
from . import adapter, masks
from .provenance import (
    atomic_json,
    current_mask_revision,
    declare,
    mask_directory,
    sha256,
    tracked,
)
from scanforge_server.tools import Cancelled, ToolError

SCHEMA = "scanforge-segmented-observations-v2"


def _read(path):
    return json.loads(Path(path).read_text())


def _inputs(ctx):
    directory = mask_directory(ctx.job_dir)
    return [
        "hh/frames.json",
        "hh/camera.json",
        "hh/spaces.json",
        "hh/ingest.json",
        "hh/depth",
        "images",
        "hh/track",
        "hh/masks/current.json",
        *([directory.relative_to(ctx.job_dir).as_posix()] if directory else []),
    ]


def clear_selection(root):
    """Invalidate the active handoff without deleting previous immutable datasets."""
    (Path(root) / "prepared/current.json").unlink(missing_ok=True)


def camera_points(depth, label_map):
    """Own rectified depth K; integer pixel centres; OpenCV x-right/y-down/z-forward, metres."""
    z = np.asarray(depth["depth"], dtype=np.float32)
    K = np.asarray(depth["K"], dtype=float)
    if (
        z.ndim != 2
        or K.shape != (3, 3)
        or not np.isfinite(K).all()
        or abs(np.linalg.det(K)) < 1e-12
    ):
        raise ValueError("Invalid depth grid/intrinsics")
    if label_map is None:
        mapped = np.full(z.shape, 255, dtype=np.uint8)
    else:
        mapped = cv2.resize(
            np.asarray(label_map, dtype=np.uint8),
            z.shape[::-1],
            interpolation=cv2.INTER_NEAREST_EXACT,
        )
    ys, xs = np.nonzero(np.isfinite(z) & (z > 0))
    rays = np.stack([xs, ys, np.ones_like(xs)], axis=1) @ np.linalg.inv(K).T
    if not np.isfinite(rays).all() or np.any(np.abs(rays[:, 2]) < 1e-12):
        raise ValueError("Invalid depth rays")
    xyz = rays * (z[ys, xs] / rays[:, 2])[:, None]
    return (
        xyz.astype(np.float32),
        np.stack([xs, ys], axis=1).astype(np.int32),
        mapped[ys, xs],
    )


@tracked(
    inputs=_inputs,
    config=lambda ctx: {"schema": SCHEMA, "approval": ctx.job.get("review_approval")},
    model_revisions={},
)
def st_review(ctx):
    root = Path(ctx.job_dir)
    revision = current_mask_revision(root)
    approval = ctx.job.get("review_approval") or {}
    if (
        not revision
        or approval.get("mask_revision") != revision
        or approval.get("gate") != "review"
    ):
        raise ToolError(
            "Review approval does not match the current segmentation revision"
        )
    directory = mask_directory(root)
    table, camera, ingest = (
        _read(root / p) for p in ("hh/frames.json", "hh/camera.json", "hh/ingest.json")
    )
    spaces_reference = root / "hh/spaces.json"
    if not spaces_reference.is_file():
        raise ToolError("Coordinate-spaces record is unavailable")
    report = _read(directory / "report.json")
    statuses = {r["id"]: r for r in report.get("frames", [])}
    binding = {
        "schema": SCHEMA,
        "image_revision": table["image_revision"],
        "mask_revision": revision,
        "approval": approval,
        "input_hashes": {
            p: sha256(root / p)
            for p in (
                "hh/frames.json",
                "hh/camera.json",
                "hh/spaces.json",
                "hh/ingest.json",
            )
        },
        "mask_report_sha256": sha256(directory / "report.json"),
    }
    dataset_revision = hashlib.sha256(
        json.dumps(binding, sort_keys=True).encode()
    ).hexdigest()[:16]
    parent = root / "prepared"
    parent.mkdir(exist_ok=True)
    target = parent / dataset_revision
    staging = Path(tempfile.mkdtemp(prefix=".preparing-", dir=parent))

    def reference(path):
        path = Path(path)
        if not path.is_file():
            return None
        if not path.resolve().is_relative_to(root.resolve()):
            raise ToolError("Observation reference escaped the job")
        return {"path": path.relative_to(root).as_posix(), "sha256": sha256(path)}

    frames = []
    try:
        for index, frame in enumerate(table["frames"]):
            if ctx.cancel.is_set():
                raise Cancelled()
            fid = frame["id"]
            status = statuses.get(fid, {})
            usable = bool(status and masks.reconstruction_usable(status))
            rgb = reference(adapter.working_image_path(root, fid))
            tracking_rgb = reference(adapter.track_image_path(root, fid))
            working_label = reference(directory / "labels" / f"f_{fid:06d}.png")
            track_label = reference(directory / "labels_track" / f"f_{fid:06d}.png")
            depth_file = reference(root / "hh/depth" / f"f_{fid:06d}.npz")
            row = {
                "id": fid,
                "timestamp_s": frame.get("t", frame.get("t_rgb")),
                "capture_metadata": frame,
                "rgb_working": rgb,
                "rgb_tracking": tracking_rgb,
                "labels_working": working_label,
                "labels_tracking": track_label,
                "depth": depth_file,
                "segmentation_status": status,
                "usable_object_segmentation": usable,
                "object_pose": None,
                "points": None,
                "support": "no_depth" if depth_file is None else "no_segmentation",
                "availability": {
                    "selected_rgb": bool(rgb or tracking_rgb),
                    "depth": (
                        "available"
                        if depth_file
                        else (
                            "not_selected"
                            if not (rgb or tracking_rgb)
                            else (
                                "unpaired_source"
                                if frame.get("depth") is None
                                else "adaptation_unavailable"
                            )
                        )
                    ),
                    "segmentation": (
                        "available"
                        if working_label or track_label
                        else (
                            "not_selected"
                            if not (rgb or tracking_rgb)
                            else "unavailable"
                        )
                    ),
                },
                "camera_to_world_arkit": (
                    {
                        "matrix": frame["arkit_camera_to_world"],
                        "tracking_state": frame.get("arkit_tracking"),
                        "source": "recorded_arkit",
                        "convention": "ARKit camera/world axes; NOT an object pose",
                    }
                    if frame.get("arkit_camera_to_world") is not None
                    else None
                ),
            }
            if depth_file is not None:
                depth = adapter.load_depth(root, fid)
                point_label = working_label or track_label
                label = (
                    cv2.imread(str(root / point_label["path"]), cv2.IMREAD_GRAYSCALE)
                    if point_label
                    else None
                )
                if point_label and label is None:
                    raise ToolError(f"Unreadable segmentation for frame {fid}")
                xyz, pixels, values = camera_points(depth, label)
                name = f"f_{fid:06d}.npz"
                np.savez_compressed(
                    staging / name,
                    points_camera_m=xyz,
                    pixel_xy_depth=pixels,
                    labels=values,
                    usable_object=(values == 1) & usable,
                    K=depth["K"],
                    depth_shape=np.asarray(depth["depth"].shape),
                )
                row["points"] = {
                    "path": f"prepared/{dataset_revision}/{name}",
                    "sha256": sha256(staging / name),
                    "count": len(xyz),
                    "object_count": int(((values == 1) & usable).sum()),
                }
                row["support"] = (
                    "segmented_depth" if point_label else "depth_without_mask"
                )
            frames.append(row)
            ctx.progress(
                (index + 1) / max(1, len(table["frames"])),
                "Preparing reviewed observations",
            )
        manifest = {
            **binding,
            "revision": dataset_revision,
            "frame_count": len(frames),
            "coordinate_frame": "each_frame_camera",
            "axes": "OpenCV x-right, y-down, z-forward",
            "units": "m",
            "pixel_origin": "integer_pixel_centres",
            "object_poses": "unresolved",
            "points_scope": "all finite positive saved depth; labels attached; usable_object is explicit",
            "label_values": {
                "background": 0,
                "object": 1,
                "occluder": 2,
                "uncertain": 3,
                "unavailable": 255,
            },
            "mask_resampling": "INTER_NEAREST_EXACT working-to-depth pixel-centre grid",
            "camera": camera,
            "spaces": reference(root / "hh/spaces.json"),
            "original_recording": {
                "root": ingest["recording_root"],
                "sha256": ingest["recording_sha256"],
                "note": "Raw calibration, own depth-sample calibration, timestamps and motion retained unchanged",
            },
            "frames": frames,
        }
        atomic_json(staging / "manifest.json", manifest)
        if target.exists():
            if _read(target / "manifest.json") != manifest:
                raise ToolError("An immutable prepared dataset was changed")
            for row in frames:
                if (
                    row["points"]
                    and sha256(root / row["points"]["path"]) != row["points"]["sha256"]
                ):
                    raise ToolError("An immutable prepared point file was changed")
        else:
            os.replace(staging, target)
        if current_mask_revision(root) != revision:
            raise ToolError("Segmentation changed during review publication")
        atomic_json(
            parent / "current.json",
            {"revision": dataset_revision, "mask_revision": revision},
        )
        declare(ctx, outputs=[f"prepared/{dataset_revision}", "prepared/current.json"])
        ctx.update_job(
            {
                "result": {
                    "kind": SCHEMA,
                    "revision": dataset_revision,
                    "manifest": f"prepared/{dataset_revision}/manifest.json",
                    "object_poses": "unresolved",
                }
            }
        )
    finally:
        # Only task-owned temporary files; old immutable observations are never removed.
        if staging.exists():
            for file in staging.iterdir():
                file.unlink()
            staging.rmdir()
