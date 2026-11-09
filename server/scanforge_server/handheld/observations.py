"""Automatic CPU observation publication after segmentation; no approval or pose estimation."""

from __future__ import annotations
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile
import cv2
import numpy as np
from . import adapter, masks
from .capture_calibration import scaled_K
from .provenance import (
    atomic_json,
    current_mask_revision,
    declare,
    mask_directory,
    sha256,
    tracked,
)
from .source_catalog import file_record
from ..tools import Cancelled, ToolError

SCHEMA = "scanforge-segmented-observations-v3"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _inputs(ctx):
    directory = mask_directory(ctx.job_dir)
    return [
        "hh/frames.json",
        "hh/source.json",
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
    (Path(root) / "prepared/current.json").unlink(missing_ok=True)


def project_points(xyz, K):
    q = np.asarray(xyz, float) @ np.asarray(K, float).reshape(3, 3).T
    return q[:, :2] / q[:, 2:]


def categorical_sample(image, xy, unavailable=255):
    """Nearest pixel centre with exact-half ties to the lower index, no interpolation."""
    a = np.asarray(image)
    xy = np.asarray(xy, float)
    valid = (
        np.isfinite(xy).all(axis=1)
        & (xy[:, 0] >= -0.5)
        & (xy[:, 0] <= a.shape[1] - 0.5)
        & (xy[:, 1] >= -0.5)
        & (xy[:, 1] <= a.shape[0] - 0.5)
    )
    indices = np.ceil(np.where(np.isfinite(xy), xy, 0) - 0.5 - 1e-9).astype(np.int64)
    indices[:, 0] = np.clip(indices[:, 0], 0, a.shape[1] - 1)
    indices[:, 1] = np.clip(indices[:, 1], 0, a.shape[0] - 1)
    values = np.full(len(xy), unavailable, dtype=np.uint8)
    values[valid] = a[indices[valid, 1], indices[valid, 0]]
    return values


def camera_points(depth, label_map, label_K=None):
    """Own rectified depth K; integer centres; OpenCV x-right/y-down/z-forward, metres."""
    z = np.asarray(depth["depth"], np.float32)
    K = np.asarray(depth["K"], float)
    if (
        z.ndim != 2
        or K.shape != (3, 3)
        or not np.isfinite(K).all()
        or abs(np.linalg.det(K)) < 1e-12
    ):
        raise ValueError("Invalid depth grid/intrinsics")
    ys, xs = np.nonzero(np.isfinite(z) & (z > 0))
    rays = np.stack([xs, ys, np.ones_like(xs)], axis=1) @ np.linalg.inv(K).T
    if not np.isfinite(rays).all() or np.any(np.abs(rays[:, 2]) < 1e-12):
        raise ValueError("Invalid depth rays")
    precise_xyz = rays * (z[ys, xs] / rays[:, 2])[:, None]
    xyz = precise_xyz.astype(np.float32)
    if label_map is None:
        values = np.full(len(xyz), 255, np.uint8)
    else:
        if label_K is None:
            label_K = scaled_K(K, z.shape[::-1], np.asarray(label_map).shape[::-1])
        # Preserve the existing categorical resize on a verified centre-scaled
        # common grid, including OpenCV's fixed-point half-tie policy.
        scaled_label_K = scaled_K(
            label_K, np.asarray(label_map).shape[::-1], z.shape[::-1]
        )
        if np.allclose(K, scaled_label_K, rtol=0, atol=1e-10):
            values = cv2.resize(
                label_map, z.shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT
            )[ys, xs]
        else:
            values = categorical_sample(label_map, project_points(precise_xyz, label_K))
    return xyz, np.stack([xs, ys], axis=1).astype(np.int32), values


def point_payload(
    depth,
    label_map,
    label_K,
    camera,
    image=None,
    image_K=None,
    spaces=None,
    frame_id=None,
):
    xyz, pixels, values = camera_points(depth, label_map, label_K)
    xy_working = project_points(xyz, np.asarray(camera["K"]).reshape(3, 3)).astype(
        np.float32
    )
    confidence = np.full(len(xyz), 255, np.uint8)
    if "conf" in depth:
        confidence = np.asarray(depth["conf"])[pixels[:, 1], pixels[:, 0]].astype(
            np.uint8
        )
    source_xy = np.full((len(xyz), 2), -1, np.int32)
    if "source_xy" in depth:
        source_xy = np.asarray(depth["source_xy"])[pixels[:, 1], pixels[:, 0]].astype(
            np.int32
        )
    colors = np.zeros((len(xyz), 3), np.uint8)
    color_valid = np.zeros(len(xyz), bool)
    rgb_xy = np.full((len(xyz), 2), np.nan, np.float32)
    native_xy = (
        spaces.convert(xy_working, "working", "native", frame_id).astype(np.float32)
        if spaces is not None
        else np.full((len(xyz), 2), np.nan, np.float32)
    )
    if image is not None and image_K is not None:
        rgb_xy = project_points(xyz, image_K).astype(np.float32)
        color_valid = (
            np.isfinite(rgb_xy).all(axis=1)
            & (rgb_xy[:, 0] >= 0)
            & (rgb_xy[:, 0] <= image.shape[1] - 1)
            & (rgb_xy[:, 1] >= 0)
            & (rgb_xy[:, 1] <= image.shape[0] - 1)
        )
        if spaces is not None:
            color_valid &= np.isfinite(native_xy).all(axis=1)
        # Stored RGB is an 8-bit display decode. These are preview samples, not photometric measurements.
        if len(xyz):
            xy = np.where(np.isfinite(rgb_xy), rgb_xy, 0)
            x = np.clip(xy[:, 0], 0, image.shape[1] - 1)
            y = np.clip(xy[:, 1], 0, image.shape[0] - 1)
            x0 = np.floor(x).astype(int)
            y0 = np.floor(y).astype(int)
            x1 = np.minimum(x0 + 1, image.shape[1] - 1)
            y1 = np.minimum(y0 + 1, image.shape[0] - 1)
            ax = (x - x0)[:, None]
            ay = (y - y0)[:, None]
            sample = (
                image[y0, x0] * (1 - ax) * (1 - ay)
                + image[y0, x1] * ax * (1 - ay)
                + image[y1, x0] * (1 - ax) * ay
                + image[y1, x1] * ax * ay
            )
            colors[color_valid] = np.clip(
                np.rint(sample[color_valid, ::-1]), 0, 255
            ).astype(np.uint8)
    return dict(
        points_camera_m=xyz,
        pixel_xy_depth=pixels,
        labels=values,
        K=depth["K"],
        depth_z_m=xyz[:, 2],
        depth_shape=np.asarray(depth["depth"].shape),
        confidence=confidence,
        confidence_available=np.asarray("conf" in depth),
        source_depth_xy=source_xy,
        source_depth_xy_available=np.asarray("source_xy" in depth),
        rgb_xy_working=xy_working,
        rgb_xy_native=native_xy,
        rgb_native_valid=np.isfinite(native_xy).all(axis=1),
        rgb_xy_preview=rgb_xy,
        rgb_preview_u8=colors,
        rgb_valid=color_valid,
    )


def result_from_current(root):
    pointer = _read(Path(root) / "prepared/current.json")
    manifest = _read(Path(root) / "prepared" / pointer["revision"] / "manifest.json")
    return {
        "kind": manifest["schema"],
        "revision": manifest["revision"],
        "manifest": f"prepared/{manifest['revision']}/manifest.json",
        "object_poses": "unresolved",
    }


@tracked(inputs=_inputs, config=lambda ctx: {"schema": SCHEMA}, model_revisions={})
def st_observations(ctx):
    root = Path(ctx.job_dir)
    revision = current_mask_revision(root)
    directory = mask_directory(root)
    if not revision or directory is None:
        raise ToolError("No segmentation revision to publish")
    table, camera, ingest, catalog = (
        _read(root / p)
        for p in (
            "hh/frames.json",
            "hh/camera.json",
            "hh/ingest.json",
            "hh/source.json",
        )
    )
    space_data = _read(root / "hh/spaces.json")
    spaces = (
        adapter.CoordinateSpaces(space_data)
        if all(
            k in space_data for k in ("lens", "frames", "native", "working", "tracking")
        )
        else None
    )
    report = _read(directory / "report.json")
    statuses = {r["id"]: r for r in report.get("frames", [])}
    processed = {r["id"]: r for r in table["frames"]}
    depth_consumers = {}
    for frame in table["frames"]:
        pair = frame.get("depth") or {}
        if (
            pair.get("frame_id") is not None
            and (root / "hh/depth" / f"f_{frame['id']:06d}.npz").is_file()
        ):
            depth_consumers.setdefault(pair["frame_id"], []).append(frame["id"])
    counts = dict(
        Counter(
            r.get("identity_status", "unavailable") for r in report.get("frames", [])
        )
    )
    corrections = ctx.job.get("segmentation_corrections_revision")
    binding = {
        "schema": SCHEMA,
        "producer_code_version": ctx.provenance.fingerprint["code_version"],
        "image_revision": table["image_revision"],
        "mask_revision": revision,
        "publication": "automatic",
        "human_review": "none",
        "object_assignment": "machine+corrections" if corrections else "machine",
        "corrections_revision": corrections,
        "segmentation_flags": {
            "report_status": report.get("status", "unavailable"),
            "counts": counts,
            "warnings": report.get("warnings", []),
            "reasons": report.get("review_reasons", []),
        },
        "input_hashes": {
            p: sha256(root / p)
            for p in (
                "hh/frames.json",
                "hh/source.json",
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

    def reference(path, role):
        return file_record(root, path, role=role)

    frozen = {}
    for name, source_path in [
        ("spaces.json", root / "hh/spaces.json"),
        ("source.json", root / "hh/source.json"),
        ("ingest.json", root / "hh/ingest.json"),
    ]:
        payload = source_path.read_bytes()
        (staging / name).write_bytes(payload)
        frozen[name] = {
            "path": f"prepared/{dataset_revision}/{name}",
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
            "role": (
                "immutable_coordinate_spaces"
                if name == "spaces.json"
                else (
                    "immutable_committed_source_catalog"
                    if name == "source.json"
                    else "immutable_ingest_diagnostics"
                )
            ),
        }
    frames = []
    try:
        for index, source in enumerate(catalog["frames"]):
            if ctx.cancel.is_set():
                raise Cancelled()
            fid = source["id"]
            raw = source["capture_metadata"]
            frame = processed.get(fid, {})
            status = statuses.get(fid, {})
            confident = bool(status and masks.reconstruction_usable(status))
            rgb = reference(
                adapter.working_image_path(root, fid), "derived_working_rgb"
            )
            tracking_rgb = reference(
                adapter.track_image_path(root, fid), "derived_tracking_rgb"
            )
            working_label = reference(
                directory / "labels" / f"f_{fid:06d}.png", "segmentation_labels_working"
            )
            track_label = reference(
                directory / "labels_track" / f"f_{fid:06d}.png",
                "segmentation_labels_tracking",
            )
            depth_file = reference(
                root / "hh/depth" / f"f_{fid:06d}.npz", "registered_depth_observation"
            )
            row = {
                "id": fid,
                "timestamp_s": raw.get("t_rgb", raw.get("t_depth")),
                "capture_metadata": raw,
                "phase": frame.get("phase"),
                "source_rgb": source.get("source_rgb"),
                "source_depth_callback": source.get("source_depth_callback"),
                "depth_association": frame.get("depth"),
                "depth_consumed_by_rgb_frame_ids": depth_consumers.get(fid, []),
                "rgb_working": rgb,
                "rgb_tracking": tracking_rgb,
                "labels_working": working_label,
                "labels_tracking": track_label,
                "depth": depth_file,
                "segmentation_status": status,
                "object_confident_machine": confident,
                "object_pose": None,
                "scene_object_identities": None,
                "points": None,
                "capture_feedback": {
                    "role": "capture_feedback_only",
                    "not_segmentation_or_pose_evidence": True,
                },
                "selection": {
                    "segmentation_rgb": bool(frame.get("use", {}).get("track")),
                    "working_rgb": bool(frame.get("use", {}).get("pose")),
                },
                "availability": {
                    "rgb": (
                        "processed"
                        if rgb or tracking_rgb
                        else (
                            "selected_product_unavailable"
                            if frame.get("use", {}).get("track")
                            else (
                                "decoded_not_selected"
                                if fid in processed
                                else (
                                    "decode_unavailable"
                                    if source.get("source_rgb")
                                    else "unavailable"
                                )
                            )
                        )
                    ),
                    "depth": (
                        "processed"
                        if depth_file
                        else (
                            "processed_for_other_rgb"
                            if fid in depth_consumers
                            else (
                                "source_only"
                                if source.get("source_depth_callback")
                                else "unavailable"
                            )
                        )
                    ),
                    "segmentation": (
                        "available"
                        if working_label or track_label
                        else (
                            "not_segmented"
                            if source.get("source_rgb")
                            else "unavailable"
                        )
                    ),
                },
                "time": {
                    "clock_domain": catalog["capture"].get("clock_domain"),
                    "rgb_s": raw.get("t_rgb"),
                    "callback_depth_s": raw.get("t_depth"),
                    "associated_depth_s": None,
                    "depth_minus_rgb_ms": None,
                    "uncertainty_ms": None,
                    "uncertainty_model": "heuristic when provided; not a measured sensor delay",
                },
                "camera_to_world_arkit": (
                    {
                        "matrix": raw["arkit_camera_to_world"],
                        "tracking_state": raw.get("arkit_tracking"),
                        "source": "recorded_arkit",
                        "axes": "ARKit camera local x-right,y-up,z-back in landscapeLeft; world axes depend on session configuration; NOT object pose",
                        "axis_documentation": "https://developer.apple.com/documentation/arkit/arcamera/transform",
                        "axis_basis_hint": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
                        "axis_basis_hint_role": "convention only; not a validated native-image-to-working-camera pose conversion",
                        "working_rectification": "image remapping; use spaces metadata; no world/object alignment implied",
                        "stored_pixels_mirrored": (
                            catalog["capture"].get("orientation", {}).get("mirrored")
                            if isinstance(catalog["capture"].get("orientation"), dict)
                            else None
                        ),
                    }
                    if raw.get("arkit_camera_to_world") is not None
                    else None
                ),
            }
            label_ref = working_label or track_label
            label = (
                cv2.imread(str(root / label_ref["path"]), cv2.IMREAD_GRAYSCALE)
                if label_ref
                else None
            )
            if label_ref and label is None:
                raise ToolError(f"Unreadable labels for frame {fid}")
            row["segments"] = [
                {
                    "role": role,
                    "label_value": value,
                    "mask_pixel_count": (
                        int((label == value).sum()) if label is not None else None
                    ),
                    "mask": label_ref,
                    "object_class": "unresolved",
                    "selection_id": "focus:0" if value == 1 else None,
                    "tracklet_id": status.get("tracklet_id") if value == 1 else None,
                    "identity_scope": (
                        "selection_intent_and_machine_local_tracklet"
                        if value == 1
                        else "unresolved"
                    ),
                }
                for value, role in (
                    (1, "focus"),
                    (2, "occluder"),
                    (3, "uncertain"),
                    (0, "other_or_background"),
                )
            ]
            if depth_file:
                depth = adapter.load_depth(root, fid)
                common_K = np.asarray(camera["K"]).reshape(3, 3)
                size = (camera["width"], camera["height"])
                label_K = (
                    scaled_K(common_K, size, label.shape[::-1])
                    if label is not None
                    else None
                )
                color_ref = rgb or tracking_rgb
                image = cv2.imread(str(root / color_ref["path"])) if color_ref else None
                if color_ref and image is None:
                    raise ToolError(f"Unreadable RGB for frame {fid}")
                image_K = (
                    scaled_K(common_K, size, image.shape[1::-1])
                    if image is not None
                    else None
                )
                payload = point_payload(
                    depth, label, label_K, camera, image, image_K, spaces, fid
                )
                payload["focus_confident_machine"] = (
                    payload["labels"] == 1
                ) & confident
                name = f"f_{fid:06d}.npz"
                np.savez_compressed(staging / name, **payload)
                row["points"] = {
                    "path": f"prepared/{dataset_revision}/{name}",
                    "sha256": sha256(staging / name),
                    "bytes": (staging / name).stat().st_size,
                    "count": len(payload["points_camera_m"]),
                    "object_count": int(payload["focus_confident_machine"].sum()),
                    "rgb_preview_source": color_ref,
                    "colorimetry": "unverified 8-bit display decode, bilinear preview; native encoded RGB remains authoritative",
                }
                for segment in row["segments"]:
                    segment["point_count"] = int(
                        (payload["labels"] == segment["label_value"]).sum()
                    )
                row["segments"].append(
                    {
                        "role": "unassigned",
                        "label_value": 255,
                        "point_count": int((payload["labels"] == 255).sum()),
                        "object_class": "unresolved",
                        "identity_scope": "unresolved",
                        "mask": None,
                    }
                )
                if "t" in depth:
                    row["time"]["associated_depth_s"] = float(depth["t"])
                    if raw.get("t_rgb") is not None:
                        row["time"]["depth_minus_rgb_ms"] = (
                            float(depth["t"]) - raw["t_rgb"]
                        ) * 1000
                if "t_unc_ms" in depth:
                    row["time"]["uncertainty_ms"] = float(depth["t_unc_ms"])
            frames.append(row)
            ctx.progress(
                (index + 1) / max(1, len(catalog["frames"])),
                "Categorizing segmented scan data",
            )
        manifest = {
            **binding,
            "revision": dataset_revision,
            "frame_count": len(frames),
            "coordinate_frame": "each_frame_camera",
            "axes": "OpenCV x-right,y-down,z-forward",
            "units": "m",
            "pixel_origin": "integer_pixel_centres",
            "object_poses": "unresolved",
            "segmentation_scope": {
                "focus": "single tapped target with full scene retained",
                "other_object_discovery": "not_estimated",
                "cross_view_scene_identities": "unresolved",
                "occluder_role": "any intervening object, not a semantic hand class",
                "automatic_occluder_detection": "current target segmenter evidence; primarily hand proposals and occlusion cues; not exhaustive generic-object detection",
                "extension": "additional object-instance maps belong alongside existing focus/occluder labels; never overwrite them",
            },
            "label_values": {
                "other_or_background": 0,
                "focus": 1,
                "occluder": 2,
                "uncertain": 3,
                "unavailable": 255,
            },
            "points_scope": "all finite positive processed depth; labels, source coordinates, confidence and RGB previews attached",
            "mask_resampling": "verified centre-scaled grids: OpenCV INTER_NEAREST_EXACT; otherwise calibrated categorical nearest centre with exact-half ties lower",
            "segmentation_artifacts": [
                reference(path, "immutable_segmentation_evidence")
                for path in sorted(directory.rglob("*"))
                if path.is_file()
            ],
            "camera": camera,
            "spaces": frozen["spaces.json"],
            "capture": catalog["capture"],
            "source_streams": catalog["source_streams"],
            "motion": catalog.get("motion"),
            "source_row_count": catalog["source_row_count"],
            "invalid_source_rows": catalog.get("invalid_source_rows", 0),
            "bad_json_lines": catalog.get("bad_json_lines", 0),
            "selection_policy": ingest.get("budget", {}),
            "source_catalog": frozen["source.json"],
            "ingest_diagnostics": frozen["ingest.json"],
            "ingest_warnings": ingest.get("warnings", []),
            "original_recording": {
                "root": ingest["recording_root"],
                "immutable_physical_file_hashes": ingest["recording_sha256"],
                "hash_scope": "physical files may contain uncommitted tails; use source_streams byte limits for observations",
            },
            "frames": frames,
        }
        atomic_json(staging / "manifest.json", manifest)
        if target.exists():
            if _read(target / "manifest.json") != manifest:
                raise ToolError("Immutable observation manifest changed")
            for row in frames:
                if (
                    row["points"]
                    and sha256(root / row["points"]["path"]) != row["points"]["sha256"]
                ):
                    raise ToolError("Immutable point data changed")
        else:
            os.replace(staging, target)
        if current_mask_revision(root) != revision:
            raise ToolError("Segmentation changed during publication")
        atomic_json(
            parent / "current.json",
            {"revision": dataset_revision, "mask_revision": revision},
        )
        declare(ctx, outputs=[f"prepared/{dataset_revision}", "prepared/current.json"])
        ctx.update_job({"result": result_from_current(root)})
    finally:
        if staging.exists():
            for f in staging.iterdir():
                f.unlink()
            staging.rmdir()
