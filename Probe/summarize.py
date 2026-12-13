#!/usr/bin/env python3
"""Prints what one or more SF Probe logs (Documents/probe-*.json) measured.

    python3 Probe/summarize.py Probe/results/<run>/probe/*.json

Standard library only. Rates are in million evaluations per second of wall clock unless a
column says GPU; the pure-sampling run is in thousand million bilinear taps per second.
Model times are in milliseconds; memory in MB (MiB). Also reads the command-line dry run's
logs (probe-cli-*.json).
"""
import json
import sys
from collections import defaultdict


def mrate(v):
    return "-" if v is None else f"{v / 1e6:.0f}"


def clock(e):
    return e.get("time", "")[11:19]


def num(v, digits=0):
    return "-" if not isinstance(v, (int, float)) else f"{v:.{digits}f}"


def ms3(d):
    """median / p90 / max of a Stats.ms dictionary."""
    if not isinstance(d, dict) or not d.get("n"):
        return "-"
    return f"{d['median']:.1f} / {d['p90']:.1f} / {d['max']:.1f}"


def plan_text(p):
    if not isinstance(p, dict):
        return "-"
    if p.get("error"):
        return "plan error: " + p["error"][:60]
    ops = p.get("ops_by_device") or {}
    cost = p.get("cost_by_device") or {}
    total = sum(cost.values()) or 1.0
    devs = [d for d in ("gpu", "ane", "cpu", "none", "other") if d in ops]
    cells = [f"{d} {ops[d]}" + (f" ({100 * cost.get(d, 0) / total:.0f}%)" if cost else "") for d in devs]
    text = f"{p.get('ops', '?')} ops: " + ", ".join(cells) if cells else p.get("structure", "?")
    cpu = p.get("cpu_op_types") or {}
    if cpu:
        text += "; on CPU: " + ", ".join(f"{k} {v}" for k, v in sorted(cpu.items(), key=lambda kv: -kv[1])[:5])
    return text


def mem_text(m):
    if not isinstance(m, dict) or "start_mb" not in m:
        return ""
    t = f"memory start {num(m['start_mb'])}, sampled peak >= {num(m.get('peak_sampled_mb'))}"
    if m.get("peak_exact_mb") is not None:
        t += f" (exact {num(m['peak_exact_mb'])})"
    t += f", end {num(m.get('end_mb'))} MB"
    if m.get("min_available_mb") is not None:
        t += f", min available {num(m['min_available_mb'])} MB"
    if m.get("warnings"):
        t += f", {m['warnings']} memory warnings"
    return t


def summarize(path):
    with open(path, encoding="utf-8") as f:
        events = json.load(f)["events"]
    by = defaultdict(list)
    for e in events:
        by[e["event"]].append(e)

    for e in by["launch"]:
        print(f"{path}")
        print(f"  {e['bundle_id']}, {e['model']}, iOS {e['ios']}, started {e['time']}, "
              f"steps from the Mac: {e.get('autorun') or 'none'}"
              + (f", run {e['run_id']}" if e.get("run_id") else ""))
        if e.get("limit_estimate_mb") is None:
            print(f"  Memory at start: physical {num(e.get('physical_mb'))} MB, footprint "
                  f"{num(e.get('footprint_mb'))} MB (no per-app limit here), thermal {e['thermal']}")
        else:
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

    print_models(by)

    marks = [f"{clock(e)} {e['thermal']}" for e in by["thermal_change"]]
    if marks:
        print("  Thermal changes: " + ", ".join(marks))
    fg = [f"{clock(e)} {e['event']}" for e in events
          if e["event"] in ("app_resign_active", "app_background", "app_active")]
    if fg:
        print("  Foreground: " + ", ".join(fg))
    for e in by["autorun_step_end"]:
        print(f"  Step ended {clock(e)}: {e['outcome']}")
        if "status" in e:
            print(f"    {e.get('step')}: {e['status']}, {'valid' if e.get('valid') else 'NOT VALID'}, "
                  f"{num(e.get('seconds'), 1)} s of {num(e.get('limit_s'))} s limit")
            m = mem_text(e.get("memory"))
            if m:
                print(f"    {m}")
    if by["autorun_step"] and not by["autorun_done"]:
        print("  The steps from the Mac did not all finish in this log.")
    print()


def print_models(by):
    for e in by["model_prepare"]:
        how = "compiled copy from an earlier launch" if e.get("cache_hit") else \
            f"unpacked {num(e.get('unpack_s'), 2)} s, compiled {num(e.get('compile_s'), 2)} s"
        print(f"  Model {e['model']}: {e['source']}, {num((e.get('source_bytes') or 0) / 1048576, 1)} MB; {how}")
    for e in by["model_prepare_failed"]:
        print(f"  Model {e['model']}: NOT FOUND or failed: {e['error']}")
    loads = by["model_load"]
    if loads:
        print("  Model loads (s; first prediction in ms; compute plan: operations per device, estimated cost share):")
        print("    model | units | first load | second load | first predict | plan")
        for e in loads:
            fp = e.get("first_predict_s")
            print(f"    {e['model']} | {e['units']} | {num(e.get('first_load_s'), 2)} | {num(e.get('second_load_s'), 2)} | "
                  f"{num(fp * 1000 if isinstance(fp, (int, float)) else None, 0)} | {plan_text(e.get('compute_plan'))}")
    for e in by["model_load_failed"]:
        print(f"  Model {e['model']} on {e['units']} refused at {e.get('stage')}: {e.get('error')}")
    if by["model_timing"]:
        print("  Model timing, synthetic inputs (ms: median / p90 / max):")
        for e in by["model_timing"]:
            print(f"    {e['model']} | {e['units']} | {e.get('iters')} calls | {ms3(e.get('predict_ms'))}"
                  + (f" | {e['result']}" if e.get("result") and e.get("result") != "timed" else "")
                  + (f" | ERROR {e['error']}" if e.get("error") else ""))
    timings = by["edgetam_model_timing"]
    if timings:
        print("  EdgeTAM per model (ms: median / p90 / max; caller = packing inputs + prediction + reading outputs).")
        print("  Times the models on a synthetic image, not mask quality:")
        print("    model | units | calls | prediction | caller")
        for e in timings:
            print(f"    {e['model'].replace('EdgeTAMVideo', '')} | {e['units']} | {e.get('iters')} | "
                  f"{ms3(e.get('predict_ms'))} | {ms3(e.get('caller_ms'))}"
                  + (f" | ERROR {e['error']}" if e.get("error") else "")
                  + (" | stopped" if e.get("stopped") else ""))
    for e in by["edgetam_seed"]:
        if e.get("errors"):
            print(f"  EdgeTAM seed on {e['units']}: " + "; ".join(e["errors"]))
    for e in by["edgetam_choice"]:
        est = ", ".join(f"{x['units']} {num(x.get('per_frame_ms'), 1)}" for x in e.get("estimates", []))
        print(f"  EdgeTAM encoder + propagator per frame, caller medians (ms): {est}; fastest {e.get('fastest')}")
    runs = by["edgetam_sustained"]
    if runs:
        print("  EdgeTAM tracked frames back to back (frames per second):")
        print("    label | s | frames | fps | first 30 s | last 30 s | worst 5 s | frame ms med/p90/max | worst thermal | valid")
        for r in runs:
            ok = "yes" if r.get("valid") else f"NO ({r.get('stop_reason') or r.get('first_error') or r.get('error') or 'failed'})"
            print(f"    {r['label']} | {num(r.get('wall_seconds'))} | {r.get('frames', 0)} | {num(r.get('fps'), 1)} | "
                  f"{num(r.get('first30_fps'), 1)} | {num(r.get('last30_fps'), 1)} | {num(r.get('min5s_fps'), 1)} | "
                  f"{ms3(r.get('frame_ms'))} | {r.get('worst_thermal', '-')} | {ok}")
            rejected = r.get("gate_rejects") or 0
            if rejected:
                why = ", ".join(f"{k} {v}" for k, v in (r.get("gate_reasons") or {}).items())
                first = r.get("gate_first")
                print(f"      MASKS FAILED the acceptance check: {rejected} of {r.get('frames', 0)} frames"
                      + (f" ({why})" if why else " (reasons not logged by this build)")
                      + (f"; first rejected values {first}" if first else ""))
            fill = r.get("fill_gate") or []
            failed = [g for g in fill if not g.get("passed")]
            if fill:
                if failed:
                    g = failed[0]
                    print(f"      fill frames (6 after the seed): {len(failed)} of {len(fill)} failed; first failed: fill {g.get('fill')} "
                          f"(iou {g.get('iou')}, score {g.get('object_score')}, area {g.get('mask_area')}"
                          + (f", error {g['error']}" if g.get("error") else "") + ")")
                else:
                    print(f"      fill frames (6 after the seed): all {len(fill)} passed")
            if r.get("seed_errors"):
                print("      seed errors: " + "; ".join(r["seed_errors"]))
            parts = r.get("parts_ms") or {}
            if parts:
                print("      parts, median ms: " + ", ".join(f"{k} {num(v.get('median'), 1)}" for k, v in parts.items()))
            m = mem_text(r.get("memory"))
            if m:
                print(f"      {m}")
            if r.get("rate_hz"):
                print(f"      paced at {num(r['rate_hz'], 1)} Hz: {r.get('late_frames', 0)} late frames; frame ms is processing only")
            windows = [s for s in by["edgetam_sample"] if s.get("label") == r.get("label") and s.get("frames")]
            if windows:
                print("      5 s windows: t since launch | fps | frame ms | encoder ms | propagator ms | late | thermal | brightness")
                for s in windows:
                    print(f"        {num(s.get('since_launch_s'))} | {num(s.get('fps'), 1)} | {num(s.get('frame_ms_mean'), 1)} | "
                          f"{num(s.get('encoder_ms_mean'), 1)} | {num(s.get('propagator_ms_mean'), 1)} | {s.get('late_frames', '-')} | "
                          f"{s.get('thermal', '-')} | {num(s.get('brightness'), 2)}")
    for e in by["out_file"]:
        print(f"  Result file: {e['file']} ({e.get('bytes')} bytes)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        summarize(p)
