#!/usr/bin/env python3
"""Prints what one or more SF Probe logs (Documents/probe-*.json) measured.

    python3 Probe/summarize.py Probe/results/<run>/probe/*.json

Standard library only. Rates are in million evaluations per second of wall clock unless a
column says GPU; the pure-sampling run is in thousand million bilinear taps per second.
"""
import json
import sys
from collections import defaultdict


def mrate(v):
    return "-" if v is None else f"{v / 1e6:.0f}"


def clock(e):
    return e.get("time", "")[11:19]


def summarize(path):
    with open(path, encoding="utf-8") as f:
        events = json.load(f)["events"]
    by = defaultdict(list)
    for e in events:
        by[e["event"]].append(e)

    for e in by["launch"]:
        print(f"{path}")
        print(f"  {e['bundle_id']}, {e['model']}, iOS {e['ios']}, started {e['time']}, "
              f"steps from the Mac: {e.get('autorun') or 'none'}")
        print(f"  Memory at start: physical {e['physical_mb']:.0f} MB, limit estimate "
              f"{e['limit_estimate_mb']:.0f} MB (available {e['available_mb']:.0f} + footprint "
              f"{e['footprint_mb']:.0f}), thermal {e['thermal']}")
    for e in by["previous_memtest_unfinished"]:
        print(f"  Earlier memory test did not finish: {e['message']}")

    warnings = by["memory_warning"]
    for e in by["memtest_start"]:
        print(f"  Memory test started: available {e['available_mb']:.0f} MB, target {e['target_mb']:.0f} MB")
    for e in by["memtest_finished"]:
        first = f", first at footprint {warnings[0]['footprint_mb']:.0f} MB" if warnings else ""
        print(f"  Memory test finished: allocated {e['allocated_mb']:.0f} MB, peak footprint "
              f"{e['peak_footprint_mb']:.0f} MB, available at peak {e['available_at_peak_mb']:.0f} MB, "
              f"memory warnings {len(warnings)}{first}; stop: {e['stop_reason']}")
    if by["memtest_start"] and not by["memtest_finished"]:
        blocks = by["memtest_block"]
        last = f"{blocks[-1]['total_mb']:.0f} MB, footprint {blocks[-1]['footprint_mb']:.0f} MB" if blocks else "none"
        print(f"  Memory test DID NOT FINISH in this log. Last completed block: {last}; "
              f"memory warnings {len(warnings)}")

    runs = by["stereo_run"]
    if runs:
        print("  Stereo runs (million evaluations per second):")
        print("    label | hyp | taps | s | wall | GPU | first 30 s | last 30 s | min 5 s | worst thermal | valid")
        for r in runs:
            ok = "yes" if r.get("valid") else f"NO ({r.get('stop_reason') or r.get('first_error') or 'failed buffers'})"
            print(f"    {r['label']} | {r.get('hypotheses', '-')} | {r.get('taps', '-')} | "
                  f"{r['wall_seconds']:.0f} | {mrate(r['wall_rate_per_s'])} | {mrate(r['gpu_rate_per_s'])} | "
                  f"{mrate(r.get('first30_wall_rate'))} | {mrate(r.get('last30_wall_rate'))} | "
                  f"{mrate(r.get('min5s_wall_rate'))} | {r['worst_thermal']} | {ok}"
                  + (f" | {r['errors']} failed buffers" if r.get("errors") else ""))
    for r in by["sampling_run"]:
        ok = "valid" if r.get("valid") else f"NOT VALID ({r.get('stop_reason')})"
        print(f"  Pure sampling: {r['gpu_rate_per_s'] / 1e9:.1f} G bilinear taps/s GPU, "
              f"{r['wall_rate_per_s'] / 1e9:.1f} wall, {ok}")

    # Per-minute means from the sample events, so a run that was cut off still shows its course.
    starts = {e["label"]: (e["t_s"], e.get("seconds", 0.0)) for e in by["stereo_run_start"]}
    per = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    thermal_at = defaultdict(dict)
    for s in by["sample"]:
        label = s.get("label", "")
        if label not in starts or s.get("wall_rate_per_s") is None:
            continue
        # A sample covers the span_s before its time; it counts for the minute its middle is in.
        # The short last sample of a run belongs to the run's last minute.
        t0, planned = starts[label]
        minute = int(max(0.0, s["t_s"] - t0 - s["span_s"] / 2) // 60)
        if planned > 0:
            minute = min(minute, int((planned - 1e-6) // 60))
        acc = per[label][minute]
        acc[0] += s["wall_rate_per_s"] * s["span_s"]
        acc[1] += s["span_s"]
        thermal_at[label][minute] = s.get("thermal", "?")
    long_runs = {k: v for k, v in per.items() if len(v) > 1}
    if long_runs:
        print("  Wall rate per minute (million evaluations per second, thermal state at the minute's end):")
        for label, minutes in long_runs.items():
            cells = [f"{minutes[m][0] / minutes[m][1] / 1e6:.0f} {thermal_at[label][m]}"
                     for m in sorted(minutes) if minutes[m][1] > 0]
            print(f"    {label}: " + " | ".join(cells))

    marks = [f"{clock(e)} {e['thermal']}" for e in by["thermal_change"]]
    if marks:
        print("  Thermal changes: " + ", ".join(marks))
    fg = [f"{clock(e)} {e['event']}" for e in events
          if e["event"] in ("app_resign_active", "app_background", "app_active")]
    if fg:
        print("  Foreground: " + ", ".join(fg))
    for e in by["autorun_step_end"]:
        print(f"  Step ended {clock(e)}: {e['outcome']}")
    if by["autorun_step"] and not by["autorun_done"]:
        print("  The steps from the Mac did not all finish in this log.")
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        summarize(p)
