"""Container fault check for the BundleSDF route watchdogs (needs Docker + the GPU; run by hand).

Runs the fast route preset (bundlesdf_route.fast_route_config) on a small job with each
TEST-ONLY fault injected by runner.py and asserts the right host-side exception within a bound:

  kill  : SCANFORGE_TEST_KILL_WORKER_AFTER_S -> upstream's largest child is SIGKILLed; the zombie
          watchdog must stop the run: route.WorkerDied (not RouteStalled).
  stall : SCANFORGE_TEST_STALL_AFTER_S -> upstream's process group is SIGSTOPped; the no-output
          watchdog must stop the run: route.RouteStalled.

After each case no scanforge-bundlesdf-* container may be left running. The job is copied (hh/
only, without old bundlesdf_work) into a scratch dir first unless --in-place is given; the fault
must fire while upstream is still tracking, so pick a job whose tracking lasts longer than the
fault delay (default 90 s).

  C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe server/scripts/bundlesdf/fault_check.py <job_dir>
      [--case kill|stall|both] [--after 90] [--stall-timeout 60] [--slack 240]

Exit code 0 when every case passed. Never run while another GPU job is running.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SERVER = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER))

from scanforge_server.handheld.poses import bundlesdf_route as route  # noqa: E402

WATCH_S = 30  # runner.WATCH_S


def _containers() -> list[str]:
    p = subprocess.run(["docker", "ps", "-q", "--filter", "name=scanforge-bundlesdf-"],
                       capture_output=True, text=True, timeout=60)
    return p.stdout.split()


def _latest_log(job: Path) -> str:
    logs = sorted((job / "hh/bundlesdf_work").glob("route-*/run.log"), key=lambda p: p.stat().st_mtime)
    return logs[-1].read_text(encoding="utf-8", errors="replace") if logs else ""


def run_case(job: Path, case: str, after: float, stall_timeout: float, slack: float) -> tuple[bool, str]:
    if case == "kill":
        # A long stall timeout, so only the zombie watchdog can stop the run in time.
        cfg = route.fast_route_config({"test_faults": {"kill_worker_after_s": after},
                                       "stall_timeout_s": max(600., 4 * (after + slack))})
        expected, bound = route.WorkerDied, after + 2 * WATCH_S + slack
    else:
        cfg = route.fast_route_config({"test_faults": {"stall_after_s": after}, "stall_timeout_s": stall_timeout})
        expected, bound = route.RouteStalled, after + stall_timeout + min(WATCH_S, stall_timeout / 4) + slack
    started = time.monotonic()
    try:
        route.run_route(job, cfg, progress=lambda f, text="": None)
        raised = None
    except Exception as e:  # noqa: BLE001 - reported below
        raised = e
    elapsed = time.monotonic() - started
    log = _latest_log(job)
    left = _containers()
    problems = []
    if raised is None:
        problems.append(f"the run finished without a fault (in {elapsed:.0f} s): pick a longer job or a shorter --after")
    elif type(raised) is not expected:
        problems.append(f"raised {type(raised).__name__}: {raised}")
    if elapsed > bound:
        problems.append(f"took {elapsed:.0f} s, bound {bound:.0f} s")
    if "SCANFORGE_TEST_FAULT" not in log:
        problems.append("run.log has no SCANFORGE_TEST_FAULT line (the fault was not armed or did not fire)")
    if left:
        problems.append(f"containers left running: {left}")
        subprocess.run(["docker", "rm", "-f", *left], capture_output=True, timeout=120)
    detail = f"{case}: {type(raised).__name__ if raised else 'no exception'} after {elapsed:.0f} s (bound {bound:.0f} s)"
    return not problems, detail + ("" if not problems else " -- " + "; ".join(problems))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", type=Path)
    parser.add_argument("--case", choices=("kill", "stall", "both"), default="both")
    parser.add_argument("--after", type=float, default=90., help="seconds after upstream starts to inject the fault")
    parser.add_argument("--stall-timeout", type=float, default=60.)
    parser.add_argument("--slack", type=float, default=240., help="extra seconds allowed (probe, input preparation)")
    parser.add_argument("--in-place", action="store_true", help="run in the job itself instead of a copy")
    args = parser.parse_args(argv)
    if _containers():
        print("a scanforge-bundlesdf container is already running; refusing to share the GPU", file=sys.stderr)
        return 2
    job = args.job.resolve()
    if not args.in_place:
        scratch = Path(tempfile.mkdtemp(prefix="scanforge-fault-check-")) / job.name
        shutil.copytree(job / "hh", scratch / "hh", ignore=shutil.ignore_patterns("bundlesdf_work"))
        job = scratch
        print(f"copied the job's hh/ to {job}")
    ok = True
    for case in (("kill", "stall") if args.case == "both" else (args.case,)):
        passed, detail = run_case(job, case, args.after, args.stall_timeout, args.slack)
        ok &= passed
        print(("PASS " if passed else "FAIL ") + detail, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
