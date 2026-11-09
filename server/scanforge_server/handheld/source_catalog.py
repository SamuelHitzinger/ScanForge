"""Committed phone observations and raw stream references, independent of segmentation."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess
from ..config import settings
from ..tools import ToolError
from .bundle import _read_jsonl, _well_typed

INGEST_CONTRACT = 3


def file_record(root, path, *, role, limit=None):
    root, path = Path(root).resolve(), Path(path).resolve()
    if not path.is_relative_to(root):
        raise ToolError("Source stream escaped the job")
    if not path.is_file():
        return None
    length = path.stat().st_size if limit is None else int(limit)
    if length < 0 or length > path.stat().st_size:
        raise ToolError("Source checkpoint exceeds available bytes")
    digest, remaining, lines, last = hashlib.sha256(), length, 0, b""
    with path.open("rb") as stream:
        while remaining:
            block = stream.read(min(1024 * 1024, remaining))
            if not block:
                raise ToolError("Source stream changed while reading")
            digest.update(block)
            lines += block.count(b"\n")
            last = block[-1:]
            remaining -= len(block)
    record = {
        "path": path.relative_to(root).as_posix(),
        "sha256": digest.hexdigest(),
        "bytes": length,
        "role": role,
        "scope": "committed_prefix" if limit is not None else "complete_file",
    }
    if path.suffix == ".jsonl":
        record["lines"] = lines + int(bool(length) and last != b"\n")
        record["format"] = "UTF-8 JSON Lines"
    return record


def probe_video(path):
    ffmpeg = Path(settings.ffmpeg)
    command = (
        str(ffmpeg.with_name("ffprobe" + ffmpeg.suffix))
        if ffmpeg.parent != Path(".")
        else "ffprobe"
    )
    try:
        result = subprocess.run(
            [
                command,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=index,codec_name,profile,width,height,pix_fmt,color_range,color_space,color_transfer,color_primaries,r_frame_rate,avg_frame_rate,time_base,duration,nb_frames",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        return {
            "state": "reported",
            "streams": json.loads(result.stdout).get("streams", []),
            "role": "encoded_stream_metadata; not colorimetric validation",
        }
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"state": "unavailable", "reason": type(exc).__name__}


def build_catalog(bundle, job_root, *, probe=True):
    """Include every valid committed callback, even if no RGB was decoded from it.

    Raw frames/motion are exposed only through their checkpoint byte limits. Extra
    physical files and tails stay on disk but never become usable stream references.
    """
    root = Path(job_root).resolve()
    source = bundle.root.resolve()
    manifest = bundle.manifest
    streams = []

    def add(relative, role, limit=None):
        path = (source / relative).resolve()
        if not path.is_relative_to(source):
            raise ToolError("Raw stream escaped the original recording")
        record = file_record(root, path, role=role, limit=limit)
        if record:
            streams.append(record)
        return record

    add("manifest.json", "capture_manifest")
    add(
        "frames.jsonl", "all_recorded_callbacks", bundle._metadata_limit("frames.jsonl")
    )
    motion = add(
        "motion.jsonl", "full_rate_motion", bundle._metadata_limit("motion.jsonl")
    )
    if bundle.calibration is not None:
        add(
            "calibration.json",
            "first_calibration_summary; own sample calibration is in callback rows",
        )
    # Capabilities are useful when present, but an undeclared file in a partial
    # checkpoint is not evidence delivered by that checkpoint.
    declared = set(manifest.get("checksums", {})) | set(manifest.get("metadata", {}))
    if not bundle._partial or "capabilities.json" in declared:
        add("capabilities.json", "runtime_sensor_inventory")
    videos, depths, confidence = {}, {}, {}
    for segment in manifest.get("video_segments", []):
        record = add(segment["file"], "native_encoded_rgb")
        if record:
            record["segment"] = int(segment["index"])
            record["declared_frames"] = segment.get("frames")
            record["completion_state"] = segment.get("complete")
            record["access_policy"] = (
                "decode only frame indexes referenced by committed source rows"
            )
            record["encoded_metadata"] = (
                probe_video(source / segment["file"])
                if probe
                else {"state": "not_probed"}
            )
            videos[int(segment["index"])] = record["path"]
    for chunk in manifest.get("depth_chunks", []):
        record = add(chunk["file"], "native_depth_chunk")
        if record:
            record["chunk"] = int(chunk["index"])
            record["declared_layout"] = {
                key: chunk[key]
                for key in (
                    "frames",
                    "width",
                    "height",
                    "bytes_per_frame",
                    "pixel_format",
                )
                if key in chunk
            }
            depths[int(chunk["index"])] = record["path"]
        if chunk.get("conf_file"):
            record = add(chunk["conf_file"], "native_confidence_chunk")
            if record:
                confidence[int(chunk["index"])] = record["path"]
    # The processing reader intentionally strips unpublished halves and may
    # omit metadata-only rows in partial captures. Inventory the checkpoint
    # itself; stream references below still require manifest-declared payloads.
    source_rows, bad_lines = _read_jsonl(
        source / "frames.jsonl", bundle._metadata_limit("frames.jsonl")
    )
    valid_rows = [row for row in source_rows if _well_typed(row)]
    frames = []
    for row in valid_rows:
        frames.append(
            {
                "id": row["id"],
                "capture_metadata": row,
                "source_rgb": (
                    {
                        "stream_path": videos.get(row.get("seg")),
                        "segment": row["seg"],
                        "segment_frame": row.get("seg_frame"),
                        "pts_s": row.get("t_rgb"),
                        "space": "stored_native_sensor_grid",
                    }
                    if row.get("seg") in videos
                    else None
                ),
                "source_depth_callback": (
                    {
                        "stream_path": depths.get(row.get("chunk")),
                        "chunk": row["chunk"],
                        "chunk_frame": row.get("chunk_frame"),
                        "timestamp_s": row.get("t_depth"),
                        "confidence_stream_path": confidence.get(row.get("chunk")),
                        "association": "callback observation, NOT automatically this row RGB",
                    }
                    if row.get("chunk") in depths
                    else None
                ),
            }
        )
    device = manifest.get("device", {})
    device_model = device.get("model") if isinstance(device, dict) else device
    capture = {
        key: manifest.get(key)
        for key in (
            "rgb_format",
            "depth_format",
            "orientation",
            "camera_setup",
            "phases",
            "stop_reason",
            "status",
            "app",
            "motion_format",
            "clock_domain",
            "settings",
            "tags",
            "depth_source",
        )
    }
    capture.update(
        device_model=device_model,
        mode=bundle.mode,
        partial=bundle._partial,
        raw_color_authority="native encoded video + recorded color tags; derived 8-bit display RGB is not photometrically validated",
        physical_registration_validation="unvalidated",
    )
    return {
        "version": INGEST_CONTRACT,
        "capture": capture,
        "source_streams": streams,
        "motion": motion,
        "frames": frames,
        "committed_prefix_only": bundle._partial,
        "invalid_source_rows": len(source_rows) - len(valid_rows),
        "bad_json_lines": bad_lines,
        "source_row_count": len(frames),
        "original_root": source.relative_to(root).as_posix(),
        "motion_role": "CoreMotion device/reference measurements as recorded; not object poses",
        "all_callbacks_policy": "valid committed source rows, including depth-only and metadata-only; raw committed JSONL also retained",
    }
