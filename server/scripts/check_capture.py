"""Check phone recordings for the device test protocol (2026-11-18; docs/CAPTURE-INPUT-QUALITY.md).

Reads what the app wrote (manifest.json, frames.jsonl, video/) and prints one block per recording: the format
asked for and the size the camera delivered, frame rate, dropped frames, depth cadence, heat, file size, how often
each capture warning was shown, automatic setup and coverage telemetry, and pass bookkeeping. Nothing is judged from the
picture; every number comes from the recording itself.

    python check_capture.py 20261118-150000-abcdef ...    # job ids under data/jobs (or --jobs-dir)
    python check_capture.py path/to/recording ...         # a recording folder, a job folder or a manifest
    python check_capture.py --json ...                    # the same as JSON
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import json
import math
import statistics
import sys
from pathlib import Path

DEFAULT_JOBS = Path(r"C:/Users/samue/ScanForgeServer/data/jobs")
THERMAL = {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}
PRESSURE = ["Nominal", "Fair", "Serious", "Critical", "Shutdown"]


def find_recording(arg: str, jobs: Path) -> Path:
    """The folder holding manifest.json for a job id, a job folder, a recording folder or a manifest path."""
    path = Path(arg)
    if not path.exists() and (jobs / arg).exists():
        path = jobs / arg
    if path.is_file():
        return path.parent
    if (path / "manifest.json").exists() and (path / "frames.jsonl").exists():
        return path
    found = sorted(p.parent for p in (path / "bundle").glob("**/manifest.json") if (p.parent / "frames.jsonl").exists())
    if not found:
        raise SystemExit(f"{arg}: no recording (manifest.json + frames.jsonl) found")
    return found[0]


def runs(flags: list[bool], fps: float) -> dict:
    """Share of frames flagged, number of separate times the flag came on, and the longest stretch in seconds."""
    onsets, longest, current = 0, 0, 0
    for i, on in enumerate(flags):
        if on:
            current += 1
            onsets += not (i and flags[i - 1])
            longest = max(longest, current)
        else:
            current = 0
    known = len(flags)
    return {"share": round(sum(flags) / known, 3) if known else None, "times_shown": onsets,
            "longest_s": round(longest / fps, 1) if fps else None}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def timestamp_check(rows: list[dict], stream: str, nominal_fps) -> dict:
    """Inspect every delivered interval, including long discontinuities, in recorded order."""
    key = f"t_{stream}"
    storage_key = "seg" if stream == "rgb" else "chunk"
    samples = [r for r in rows if key in r or storage_key in r]
    valid = [r for r in samples if _number(r.get(key))]
    invalid = [r.get("id") for r in samples if not _number(r.get(key))]
    gaps, nonincreasing = [], []
    declared_interval = 1 / nominal_fps if _number(nominal_fps) and nominal_fps > 0 else None
    inspected = 0
    for a, b in zip(valid, valid[1:]):
        ta, tb = a.get(key), b.get(key)
        dt = tb - ta
        expected = a.get(f"{stream}_sample_duration_s")
        if not (_number(expected) and expected > 0):
            expected = declared_interval
        if a.get(f"target_{stream}_fps") == 15 or b.get(f"target_{stream}_fps") == 15:
            expected = max(expected or 0, 1 / 15)
        event = {"after_frame_id": a.get("id"), "before_frame_id": b.get("id"), "dt_s": dt}
        if dt <= 0:
            nonincreasing.append(event)
        if expected is None:
            continue
        inspected += 1
        if dt >= 1.5 * expected:
            event["expected_interval_s"] = expected
            gaps.append(event)
    return {
        "samples": len(samples), "intervals_with_reference": inspected,
        "declared_interval_s": declared_interval, "invalid_timestamp_frame_ids": invalid,
        "nonincreasing_intervals": nonincreasing if len(valid) > 1 else None,
        "gaps": gaps if inspected else None,
        "gap_definition": "interval at least 1.5 times the sample duration or declared period; cause unknown",
    }


def drop_rows(rows: list[dict]) -> dict:
    """Flagged callback rows are evidence separate from the capture counters and timestamp gaps."""
    keys = ("rgb_sync_state", "depth_sync_state", "rgb_storage_state", "rgb_dropped", "depth_missing")
    if not any(any(key in r for key in keys) for r in rows):
        return {"events": None, "counts": None}
    events, counts = [], {}
    for row in rows:
        states = {key: row[key] for key in keys if key in row and (
            row[key] is True or isinstance(row[key], str) and row[key] not in ("delivered", "stored"))}
        if row.get("expected_depth_share") == 0.5 and states.get("depth_sync_state") == "nil_synchronized_data":
            states.pop("depth_sync_state")
            states.pop("depth_missing", None)
        if states:
            events.append({"frame_id": row.get("id"), "callback_id": row.get("callback_id"), **states})
            for key, value in states.items():
                label = f"{key}:{value}" if isinstance(value, str) else key
                counts[label] = counts.get(label, 0) + 1
    return {"events": events, "counts": counts}


def coverage_metrics(raw, rows: list[dict]) -> dict | None:
    manifest = dict(raw) if isinstance(raw, dict) else {}
    logged = manifest.pop("samples", None)
    poses = ([s["live_pose"] for s in logged if isinstance(s, dict) and isinstance(s.get("live_pose"), dict)]
             if isinstance(logged, list) else
             [f["live_pose"] for f in rows if isinstance(f.get("live_pose"), dict)])
    if not manifest and not poses and not isinstance(logged, list):
        return None
    tracked = sum(p.get("tracking") is True for p in poses)
    known = sum(type(p.get("tracking")) is bool for p in poses)
    diagnostics = {}
    if isinstance(logged, list):
        samples = [s for s in logged if isinstance(s, dict)]
        rgb = sorted(r["t_rgb"] for r in rows if "seg" in r and _number(r.get("t_rgb")))
        depth = sorted(r["t_depth"] for r in rows if "chunk" in r and _number(r.get("t_depth")))

        def committed(value, times):
            if not _number(value):
                return False
            i = bisect_left(times, value)
            return any(abs(times[j] - value) <= 1e-6 for j in (i - 1, i) if 0 <= j < len(times))

        faults = []
        previous = None
        tracked_times = []
        for i, sample in enumerate(samples):
            t = sample.get("rgb_time")
            issues = []
            if not committed(t, rgb):
                issues.append("rgb_not_committed")
            if "depth_time" in sample and not committed(sample["depth_time"], depth):
                issues.append("depth_not_committed")
            if sample.get("geometry_available") is True and "depth_time" not in sample:
                issues.append("geometry_without_depth")
            pose = sample.get("live_pose")
            if isinstance(pose, dict):
                pt = pose.get("timestamp")
                if not (_number(t) and _number(pt) and abs(t - pt) <= 1e-6):
                    issues.append("pose_timestamp_mismatch")
                if pose.get("tracking") is True and _number(t):
                    tracked_times.append(t)
            if "mask_time" in sample and not (_number(t) and _number(sample["mask_time"])
                                               and abs(t - sample["mask_time"]) <= 1e-6):
                issues.append("mask_timestamp_mismatch")
            if _number(t):
                if previous is not None and t <= previous:
                    issues.append("nonincreasing_timestamp")
                previous = t
            if issues:
                faults.append({"sample_index": i, "rgb_time": t, "issues": issues})
        intervals = [b - a for a, b in zip(tracked_times, tracked_times[1:]) if b > a]
        latencies = [s["processing_ms"] for s in samples if _number(s.get("processing_ms"))]
        mask_ages = [s["mask_processing_age_s"] for s in samples if _number(s.get("mask_processing_age_s"))]
        mesh_rows = [(s, s["surface_mesh"]) for s in samples
                     if isinstance(s.get("surface_mesh"), dict) and "source_rgb_time" in s["surface_mesh"]]
        mesh_faults = []
        mesh_ages = []
        for sample, mesh in mesh_rows:
            source = mesh.get("source_rgb_time")
            if not committed(source, rgb):
                mesh_faults.append({"source_rgb_time": source, "issue": "mesh_rgb_not_committed"})
            if _number(source) and _number(sample.get("rgb_time")):
                age = sample["rgb_time"] - source
                if age < -1e-6:
                    mesh_faults.append({"source_rgb_time": source, "issue": "mesh_from_future_frame"})
                else:
                    mesh_ages.append(max(0, age))
        revisit_rows = [(s, s["object_revisits"]) for s in samples
                        if isinstance(s.get("object_revisits"), dict) and "source_rgb_time" in s["object_revisits"]]
        revisit_faults = []
        for sample, revisit in revisit_rows:
            source = revisit.get("source_rgb_time")
            if not committed(source, rgb):
                revisit_faults.append({"source_rgb_time": source, "issue": "revisit_rgb_not_committed"})
            if _number(source) and _number(sample.get("rgb_time")) and source > sample["rgb_time"] + 1e-6:
                revisit_faults.append({"source_rgb_time": source, "issue": "revisit_from_future_frame"})
            older = revisit.get("candidate_source_time")
            if older is not None and (not committed(older, rgb) or not _number(source) or older >= source):
                revisit_faults.append({"source_rgb_time": source, "issue": "invalid_revisit_reference"})
        diagnostics = {
            "sample_integrity_faults": faults,
            "tracked_interval_max_s": max(intervals, default=None),
            "worker_processing_median_ms": statistics.median(latencies) if latencies else None,
            "mask_processing_age_max_s": max(mask_ages, default=None),
            "qualified_surface_samples": sum(s.get("observation_eligible") is True for s in samples),
            "mesh_source_faults": mesh_faults,
            "revisit_source_faults": revisit_faults,
            "accepted_revisit_corrections": max((r.get("accepted_loops", 0) for _, r in revisit_rows
                                                if _number(r.get("accepted_loops"))), default=None),
            "mesh_global_pose_revision": max((m.get("global_pose_revision", 0) for _, m in mesh_rows
                                              if _number(m.get("global_pose_revision"))), default=None),
            "mesh_age_max_s": max(mesh_ages, default=None),
            "mesh_publications_observed": len({m.get("revision") for _, m in mesh_rows}),
            "mesh_capacity_reached": any(m.get("retention_capacity_reached") is True
                                         or m.get("triangle_capacity_reached") is True
                                         or (_number(m.get("capacity_omissions")) and m["capacity_omissions"] > 0)
                                         for _, m in mesh_rows),
        }
    return {**manifest, "pose_samples": len(poses) if poses or isinstance(logged, list) else None,
            "pose_samples_tracked": tracked if known else None,
            "pose_samples_with_tracking_state": known if poses else None,
            "pose_sample_tracked_share": tracked / known if known else None, **diagnostics}


def frame_quality(rows: list[dict]) -> dict | None:
    """Only stored RGB counts. Keep missing readings distinct from zero."""
    stored = [r for r in rows if "seg" in r and _number(r.get("t_rgb"))]
    samples = [r["frame_quality"] for r in stored if isinstance(r.get("frame_quality"), dict)
               and r["frame_quality"].get("version") == 1]
    if not samples:
        return None

    def summary(items, key):
        values = [item[key] for item in items if _number(item.get(key))]
        return ({"n": len(values), "min": min(values), "median": statistics.median(values), "max": max(values)}
                if values else None)

    return {
        "stored": len(stored), "measured": len(samples),
        "centre": {k: summary(samples, k) for k in ("mean", "p95", "dark", "bright", "laplacian_variance", "flat_noise_rms")},
        "camera": {k: summary(stored, k) for k in ("exposure_s", "iso", "iso_relative_to_lock", "exposure_relative_to_lock", "lens_position", "torch_level")},
        "shutter_requests": sum("next_shutter_request_s" in r for r in rows),
        "refocus_frames": sum(r.get("focus_transition") is True for r in rows),
        "gain_requests": sum("next_iso_request" in r for r in rows),
        "gain_hold_reasons": sorted({r["gain_hold"] for r in rows if isinstance(r.get("gain_hold"), str)}),
    }


def check(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    fmt = manifest.get("rgb_format") or {}
    stats = manifest.get("stats") or {}
    settings = manifest.get("capture_settings") or {}
    segments = manifest.get("video_segments") or []

    duration = stats.get("duration_s") or 0
    rgb_frames = stats.get("rgb_frames") or 0
    depth_frames = stats.get("depth_frames") or 0
    fps = rgb_frames / duration if duration else None
    stored = [r for r in rows if "seg" in r]
    expected_share = sum(0.5 if r.get("expected_depth_share") == 0.5 else 1 for r in stored) / max(1, len(stored))
    slow = sum(r.get("target_rgb_fps") == 15 for r in stored)
    nominal = fmt.get("fps") if _number(fmt.get("fps")) and fmt["fps"] > 0 else 30
    expected_rate = nominal / (1 + (nominal / 15 - 1) * slow / max(1, len(stored)))

    # Depth cadence: gaps between frames that carry depth, counted in frames.
    with_depth = [i for i, r in enumerate(rows) if "chunk" in r and _number(r.get("t_depth"))]
    gaps = [b - a for a, b in zip(with_depth, with_depth[1:])]
    pressure = [r.get("system_pressure_level", "") for r in rows]
    observed_pressure = [i for level in pressure if isinstance(level, str)
                         for i, p in enumerate(PRESSURE) if p in level]
    worst_pressure = max(observed_pressure) if observed_pressure else None
    thermal = stats.get("thermal_max")

    video = folder / "video"
    video_bytes = sum(p.stat().st_size for p in video.glob("*") if p.is_file()) if video.exists() else 0
    total_bytes = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())

    asked = [fmt.get("width"), fmt.get("height")]
    delivered = manifest.get("rgb_delivered_size")
    seg_sizes = sorted({(s.get("width"), s.get("height")) for s in segments})

    too_fast = [bool(r.get("warning_moving_too_fast")) for r in rows]
    too_close = [bool(r.get("warning_too_close")) for r in rows]
    has_warning_fields = any("warning_moving_too_fast" in r for r in rows)
    gyro = [r["gyro_rad_s"] for r in rows if isinstance(r.get("gyro_rad_s"), (int, float))]

    result = {
        "recording": str(folder),
        "device": manifest.get("device"),
        "created": manifest.get("created"),
        "status": manifest.get("status"),
        "stop_reason": manifest.get("stop_reason"),
        "pass": {k: manifest.get(k) for k in ("capture_group_id", "pass_id", "pass_index", "pass_role",
                                              "previous_pass_id", "replaces_pass_id", "workflow")},
        "resolution": {
            "setting": settings.get("resolution"),
            "format": asked,
            "delivered": delivered,
            "video_segments": [list(s) for s in seg_sizes],
            "delivered_matches": delivered == asked if delivered else None,
        },
        "frames": {
            "duration_s": round(duration, 1),
            "rgb_frames": rgb_frames,
            "rgb_fps": round(fps, 2) if fps else None,
            "rgb_dropped_source": stats.get("rgb_source_dropped"),
            "rgb_dropped_writer": stats.get("rgb_writer_dropped"),
            "depth_frames": depth_frames,
            "expected_depth_share": expected_share if stored else 1, "expected_rgb_fps": expected_rate,
            "depth_share": round(depth_frames / rgb_frames, 3) if rgb_frames else None,
            "depth_dropped_source": stats.get("depth_source_dropped"),
            "depth_gap_median_frames": statistics.median(gaps) if gaps else None,
            "depth_gap_max_frames": max(gaps) if gaps else None,
        },
        "cadence": {"rgb": timestamp_check(rows, "rgb", fmt.get("fps")),
                    "depth": timestamp_check(rows, "depth", (manifest.get("depth_format") or {}).get("fps"))},
        "drops": drop_rows(rows),
        "frame_quality": frame_quality(rows),
        "auto_setup": settings.get("auto_setup") if isinstance(settings.get("auto_setup"), dict) else None,
        "coverage": coverage_metrics(manifest.get("coverage"), rows),
        "heat": {"thermal_max": THERMAL.get(thermal) if _number(thermal) else None,
                 "system_pressure_max": PRESSURE[worst_pressure] if worst_pressure is not None else None},
        "size": {"video_mb": round(video_bytes / 1e6, 1), "recording_mb": round(total_bytes / 1e6, 1),
                 "mb_per_minute": round(total_bytes / 1e6 / (duration / 60), 1) if duration else None,
                 "bitrate_mbps": round(segments[0]["bitrate"] / 1e6, 1) if segments and segments[0].get("bitrate") else None,
                 "segments_complete": all(s.get("complete") for s in segments) if segments else None},
        "warnings": {
            "recorded": has_warning_fields,
            "moving_too_fast": runs(too_fast, fps or 30) if has_warning_fields else None,
            "too_close": runs(too_close, fps or 30) if has_warning_fields else None,
            **{name: runs([r[key] for r in rows if type(r.get(key)) is bool], fps or 30)
               if any(type(r.get(key)) is bool for r in rows) else None
               for name, key in (("too_far_for_focus", "warning_too_far_for_focus"),
                                 ("too_close_for_focus", "warning_too_close_for_focus"))},
            "gyro_rad_s_p90": round(sorted(gyro)[int(0.9 * (len(gyro) - 1))], 2) if gyro else None,
            "minimum_focus_distance_mm": (manifest.get("camera_setup") or {}).get("minimum_focus_distance_mm"),
            "too_close_limit_m": next((r["near_focus_guidance_m"] for r in rows if r.get("near_focus_guidance_m")), None),
        },
    }
    result["problems"] = problems(result)
    return result


def problems(r: dict) -> list[str]:
    """Things the device test protocol treats as failures (or as needing a look)."""
    out = []
    res, fr, heat, size = r["resolution"], r["frames"], r["heat"], r["size"]
    if res["delivered"] is None:
        out.append("no rgb_delivered_size in the manifest (recorded by an app build before 2026-11-18?)")
    elif not res["delivered_matches"]:
        out.append(f"camera delivered {res['delivered']} but the format says {res['format']}")
    if res["video_segments"] and res["video_segments"] != [res["format"]]:
        out.append(f"video segments are {res['video_segments']}, format {res['format']}")
    expected = fr.get("expected_rgb_fps", 30)
    if fr["rgb_fps"] is not None and not expected - 1 <= fr["rgb_fps"] <= expected + 0.5:
        out.append(f"RGB at {fr['rgb_fps']} fps (expected {expected:g})")
    drop_counters = {"RGB source drops": fr["rgb_dropped_source"],
                     "RGB writer drops": fr["rgb_dropped_writer"], "depth source drops": fr["depth_dropped_source"]}
    for name, count in drop_counters.items():
        if _number(count) and count > 0:
            out.append(f"{name} {count}")
    if counts := r["drops"]["counts"]:
        out.append("callback flags " + ", ".join(f"{key}={value}" for key, value in counts.items()))
    for stream, cadence in r["cadence"].items():
        if cadence["gaps"]:
            longest = max(gap["dt_s"] for gap in cadence["gaps"])
            out.append(f"{stream} timestamp gaps {len(cadence['gaps'])}, longest {longest:.3f} s")
        if cadence["nonincreasing_intervals"]:
            out.append(f"{stream} non-increasing timestamps {len(cadence['nonincreasing_intervals'])}")
        if cadence["invalid_timestamp_frame_ids"]:
            out.append(f"{stream} invalid timestamps {len(cadence['invalid_timestamp_frame_ids'])}")
    if fr["depth_share"] is not None and fr["depth_share"] < 0.85 * fr.get("expected_depth_share", 1):
        out.append(f"depth on only {fr['depth_share']:.0%} of RGB frames")
    if fr["depth_gap_max_frames"] and fr["depth_gap_max_frames"] > 15:
        out.append(f"longest depth gap {fr['depth_gap_max_frames']} frames")
    if heat["thermal_max"] in ("serious", "critical") or heat["system_pressure_max"] in ("Serious", "Critical", "Shutdown"):
        out.append(f"heat: thermal {heat['thermal_max']}, camera pressure {heat['system_pressure_max']}")
    if size["segments_complete"] is False:
        out.append("a video segment is incomplete")
    if not r["warnings"]["recorded"]:
        out.append("no warning fields per frame (app build before 2026-11-18?)")
    return out


def show(r: dict) -> str:
    lines = [f"== {r['recording']}",
             f"   device {r['device']}, created {r['created']}, status {r['status']} ({r['stop_reason']})"]
    for key in ("pass", "resolution", "frames", "heat", "size", "warnings"):
        lines.append(f"   {key}: " + ", ".join(f"{k}={v}" for k, v in r[key].items()))
    for stream, cadence in r["cadence"].items():
        gaps = len(cadence["gaps"]) if cadence["gaps"] is not None else "unknown"
        lines.append(f"   {stream} cadence: {cadence['samples']} delivered timestamps, {gaps} gaps")
    lines.append(f"   callback drop evidence: {r['drops']['counts'] if r['drops']['counts'] is not None else 'unknown'}")
    for key in ("auto_setup", "frame_quality", "coverage"):
        lines.append(f"   {key}: {json.dumps(r[key]) if r[key] is not None else 'unknown'}")
    lines.append("   problems: " + ("none" if not r["problems"] else "; ".join(r["problems"])))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("recordings", nargs="+")
    parser.add_argument("--jobs-dir", type=Path, default=DEFAULT_JOBS)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    results = [check(find_recording(a, args.jobs_dir)) for a in args.recordings]
    print(json.dumps(results, indent=1) if args.json else "\n\n".join(show(r) for r in results))
    return 1 if any(r["problems"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
