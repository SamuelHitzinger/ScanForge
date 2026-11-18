"""Check phone recordings for the device test protocol (2026-11-18; docs/CAPTURE-INPUT-QUALITY.md).

Reads what the app wrote (manifest.json, frames.jsonl, video/) and prints one block per recording: the format
asked for and the size the camera delivered, frame rate, dropped frames, depth cadence, heat, file size, how often
each capture warning was shown, and the pass bookkeeping (group, index, role). Nothing is judged from the
picture; every number comes from the recording itself.

    python check_capture.py 20261118-150000-abcdef ...    # job ids under data/jobs (or --jobs-dir)
    python check_capture.py path/to/recording ...         # a recording folder, a job folder or a manifest
    python check_capture.py --json ...                    # the same as JSON
"""
from __future__ import annotations

import argparse
import json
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

    # Depth cadence: gaps between frames that carry depth, counted in frames.
    with_depth = [i for i, r in enumerate(rows) if not r.get("depth_missing")]
    gaps = [b - a for a, b in zip(with_depth, with_depth[1:])]
    pressure = [r.get("system_pressure_level", "") for r in rows]
    worst_pressure = max((next((i for i, p in enumerate(PRESSURE) if p in level), 0) for level in pressure), default=0)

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
            "depth_share": round(depth_frames / rgb_frames, 3) if rgb_frames else None,
            "depth_dropped_source": stats.get("depth_source_dropped"),
            "depth_gap_median_frames": statistics.median(gaps) if gaps else None,
            "depth_gap_max_frames": max(gaps) if gaps else None,
        },
        "heat": {"thermal_max": THERMAL.get(int(stats.get("thermal_max") or 0)),
                 "system_pressure_max": PRESSURE[worst_pressure]},
        "size": {"video_mb": round(video_bytes / 1e6, 1), "recording_mb": round(total_bytes / 1e6, 1),
                 "mb_per_minute": round(total_bytes / 1e6 / (duration / 60), 1) if duration else None,
                 "bitrate_mbps": round(segments[0]["bitrate"] / 1e6, 1) if segments and segments[0].get("bitrate") else None,
                 "segments_complete": all(s.get("complete") for s in segments) if segments else None},
        "warnings": {
            "recorded": has_warning_fields,
            "moving_too_fast": runs(too_fast, fps or 30) if has_warning_fields else None,
            "too_close": runs(too_close, fps or 30) if has_warning_fields else None,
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
    if fr["rgb_fps"] is not None and not 29.0 <= fr["rgb_fps"] <= 30.5:
        out.append(f"RGB at {fr['rgb_fps']} fps (expected 30)")
    dropped = (fr["rgb_dropped_source"] or 0) + (fr["rgb_dropped_writer"] or 0)
    if fr["rgb_frames"] and dropped > 0.005 * fr["rgb_frames"]:
        out.append(f"{dropped} RGB frames dropped ({dropped / fr['rgb_frames']:.1%})")
    if fr["depth_share"] is not None and fr["depth_share"] < 0.85:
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
