#!/usr/bin/env python3
"""Checks the logs of the CI dry run of SF Probe (.github/workflows/probe-build.yml).

    python3 Probe/check_dryrun.py <docs-folder>

Standard library only. Fails (exit 1) if an expected event or outcome is missing. It checks
that the code ran, not any timing.
"""
import glob
import json
import os
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(docs):
    logs = sorted(glob.glob(os.path.join(docs, "probe-cli-*.json")))
    problems = []

    def need(cond, what):
        print(("ok   " if cond else "FAIL ") + what)
        if not cond:
            problems.append(what)

    need(len(logs) >= 2, f"two dry-run logs ({len(logs)} found)")
    if len(logs) < 2:
        return 1
    first, second = load(logs[0]), load(logs[1])
    ev = first["events"]
    run_id = first.get("run_id")
    need(all(e.get("run_id") == run_id for e in ev), f"every event carries run id {run_id}")
    ends = {e["name"]: e for e in ev if e["event"] == "autorun_step_end"}
    need(ends.get("idle", {}).get("status") == "ok", "idle: status ok")
    need(ends.get("fail", {}).get("status") == "error", "fail: status error, and later steps still ran")
    need(ends.get("sleep", {}).get("status") == "time_limit", "sleep:s=30:limit=3 ended by its time limit")
    need(ends.get("models", {}).get("status") == "partial", "models: one model missing -> partial")
    need(any(e["event"] == "model_prepare_failed" and e["model"] == "NoSuchModel" for e in ev), "missing model logged")
    need(any(e["event"] == "model_timing" and e["model"] == "EdgeTAMVideoMemoryEncoder" and e["iters"] > 0 for e in ev),
         "models: memory encoder timed (plain .mlpackage folder)")
    need("edgetam" in ends, "edgetam step ended")
    need(all(isinstance(e.get("memory", {}).get("peak_sampled_mb"), (int, float)) for e in ends.values()),
         "every step end has a sampled memory peak")
    sources = {e["model"]: e["source"] for e in ev if e["event"] == "model_prepare"}
    print("     model sources:", sources)
    need(sources.get("EdgeTAMVideoImageEncoder") == "documents_zip", "encoder from a stored ZIP")
    need(sources.get("EdgeTAMVideoInitializer") == "documents_zip", "initializer from a deflated ZIP")
    need(sources.get("EdgeTAMVideoMemoryEncoder") == "documents_mlpackage", "memory encoder from a folder")
    loads = [e for e in ev if e["event"] == "model_load" and e.get("units") == "cpuOnly"]
    need(len({e["model"] for e in loads}) >= 4, "all four EdgeTAM models loaded on cpuOnly")
    plans = [e["compute_plan"] for e in loads if isinstance(e.get("compute_plan"), dict)]
    need(any(p.get("ops", 0) > 0 for p in plans), "compute plan read (operations counted)")
    if plans:
        print("     compute plan example:", json.dumps({k: plans[0].get(k) for k in ("ops", "ops_by_device", "cost_by_device")}))
    timings = [e for e in ev if e["event"] == "edgetam_model_timing" and e.get("units") == "cpuOnly"]
    good = {e["model"] for e in timings if e.get("iters", 0) > 0 and not e.get("error")}
    need(len(good) == 4, f"edgetam: all four models timed on cpuOnly ({sorted(good)})")
    need(all("caller_ms" in e for e in timings if e.get("iters", 0) > 0), "edgetam: caller time next to prediction time")
    seeds = [e for e in ev if e["event"] == "edgetam_seed" and e.get("units") == "cpuOnly"]
    need(any(e.get("chained") for e in seeds), "edgetam: seed chain ran with real tensors on cpuOnly")
    sus = [e for e in ev if e["event"] == "edgetam_sustained"]
    need(any(e.get("frames", 0) > 0 for e in sus), "edgetam: sustained tracked frames ran")
    need(any(e["event"] == "edgetam_sample" for e in ev), "edgetam: 5 s samples logged")
    outs = glob.glob(os.path.join(docs, "out", run_id, "*.json"))
    need(any(os.path.basename(o).startswith("edgetam-") for o in outs), f"result file in out/{run_id}/ ({len(outs)} files)")
    need(any(e["event"] == "autorun_done" for e in ev), "autorun_done logged")

    ev2 = second["events"]
    need(second.get("run_id") != run_id, "second launch has its own run id")
    need(any(e["event"] == "model_prepare" and e.get("cache_hit") for e in ev2), "second launch: compiled model from the cache")

    print()
    print("dry run checks:", "all passed" if not problems else f"{len(problems)} FAILED")
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
