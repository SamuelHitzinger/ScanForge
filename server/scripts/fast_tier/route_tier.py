"""Fast tier, route part: the real BundleSDF route on a short real slice (docs/PIPELINE-ROBUSTNESS-PLAN.md).

Runs the masks code on the slice, publishes the masks like the stage does, then the BundleSDF route
with the FAST preset (bundlesdf_route.fast_route_config: short refinement, small texture, one attempt;
production keyframe / online SDF settings) while sampling board GPU memory, and checks:

- the run finishes within a time bound (no hang) and leaves no container behind;
- the anchor (BundleSDF frame 0) is a whole, well-exposed, depth-backed view;
- the registration check ran and says whether the result is consistent (on a slice that contains
  the put-down / pick-up, the moment real runs broke at);
- board memory stays below a budget;
- optionally (--faults) the watchdogs: a killed worker -> WorkerDied, a stalled run -> RouteStalled,
  each within a bound (scripts/bundlesdf/fault_check.py).

What it cannot establish: long-run memory (a 1200-frame run makes 160-230 keyframes; this slice makes
far fewer) and BundleTrack's run-to-run variance. Those still need a real long run.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

MEMORY_BUDGET_GB = 14.5
MAX_PIECES = 50   # pieces of the object surface after the support filter (the duck + a hat brim, not debris)
TIME_BOUND_S = 1800


class GpuSampler(threading.Thread):
    """Board memory (nvidia-smi, all processes) every ``every`` seconds; ``peak`` in GB."""

    def __init__(self, every=2.):
        super().__init__(daemon=True)
        self.every, self.peak, self.baseline, self.stop = every, 0., None, threading.Event()

    def sample(self):
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=10).stdout
            return float(out.split()[0]) / 1024
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    def run(self):
        self.baseline = self.sample()
        while not self.stop.wait(self.every):
            value = self.sample()
            if value is not None:
                self.peak = max(self.peak, value)


def containers():
    p = subprocess.run(['docker', 'ps', '-q', '--filter', 'name=scanforge-bundlesdf-'], capture_output=True, text=True)
    return [c for c in p.stdout.split() if c]


def run(root: Path, case_name: str, faults: bool, production: bool = False, overrides: dict | None = None):
    from fast_tier import build
    from scanforge_server.config import settings
    from scanforge_server.handheld.poses import bundlesdf_route as route
    from scanforge_server.handheld.provenance import publish_masks
    from scanforge_server.handheld.track_video import TrackerModels, run_tracker, tracker_config
    if containers():
        raise SystemExit('A ScanForge BundleSDF container is already running: one GPU job at a time.')
    (name, covers, job, request, expect), = build(root, [case_name])
    synthetic = (job.parent / 'scene' / 'gt').is_dir()
    base = root / 'route' / name
    shutil.rmtree(base, ignore_errors=True)
    # Synthetic cases keep verify_route's layout (<base>/gt, <base>/job) for its GT metrics.
    work = base / 'job' if synthetic else base
    work.mkdir(parents=True)
    if synthetic:
        shutil.copytree(job.parent / 'scene' / 'gt', base / 'gt')
    for rel in ('hh/frames.json', 'hh/camera.json', 'hh/spaces.json'):
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(job / rel, work / rel)
    for rel in ('hh/track', 'hh/depth', 'images'):
        for p in (job / rel).iterdir():
            (work / rel).mkdir(parents=True, exist_ok=True)
            try:
                (work / rel / p.name).hardlink_to(p)
            except OSError:
                shutil.copy2(p, work / rel / p.name)
    result = {'case': name, 'covers': covers}
    models = TrackerModels(str(settings.models_cache), tracker_config())
    try:
        report = run_tracker(work, {**request, 'staging': 'hh/mask_work'}, models)
    finally:
        models.close()
    revision = publish_masks(work, work / 'hh/mask_work', {'inputs': {}, 'config': {}, 'model_revisions': {},
                                                            'code_version': 'fast-tier'})
    result['masks'] = {'revision': revision, 'counts': report['counts'], 'status': report['status']}
    sampler = GpuSampler()
    sampler.start()
    began = time.perf_counter()
    failures = []
    try:
        # production=True: the job's real settings (one attempt), to tell fast-preset effects from data limits.
        knobs = {'stall_timeout_s': 1200, 'timeout_s': 3 * TIME_BOUND_S, 'attempts': 1} if production else             {'stall_timeout_s': 600, 'timeout_s': TIME_BOUND_S}
        knobs.update(overrides or {})  # measurement runs only (e.g. {"depth_consistency": null} for a before run)
        cfg = route.route_config(knobs) if production else route.fast_route_config(knobs)
        result['overrides'] = overrides or {}
        result['quality'] = 'production' if production else 'fast'
        pose = route.run_route(work, cfg,
                               progress=lambda f, text='': print(f'@@route {time.perf_counter() - began:6.0f}s {f:.3f} {text}',
                                                                 flush=True))
        diagnostics = pose.component(0).diagnostics
        registration = {k: v for k, v in (diagnostics.get('registration') or {}).items() if k != 'per_frame_mm'}
        anchor = diagnostics.get('anchor') or {}
        support = diagnostics.get('surface_support') or {}
        result.update(depth_consistency=diagnostics.get('depth_consistency'),
                      surface_support={k: support.get(k) for k in ('status', 'removed_area_fraction', 'faces',
                                                                   'faces_removed', 'observed_points')})
        result.update(route_seconds=round(time.perf_counter() - began, 1), registration=registration, anchor=anchor,
                      frames_tracked=diagnostics.get('frames_tracked'), keyframes=diagnostics.get('keyframes'))
        if registration.get('status') not in ('consistent', 'inconsistent'):
            failures.append(f"registration not measured: {registration.get('status')}")
        elif registration['status'] == 'inconsistent':
            failures.append(f"registration inconsistent: {registration.get('agreeing_fraction')}")
        if not anchor:
            failures.append('no anchor diagnostics')
        if synthetic:
            # Against the generator's truth: pose error and mesh vs the true object surface.
            sys_path = str(Path(__file__).resolve().parents[1] / 'bundlesdf')
            import sys
            if sys_path not in sys.path:
                sys.path.insert(0, sys_path)
            import verify_route
            result['gt_poses'] = verify_route.pose_metrics(pose, base, [f.id for f in pose.frames])
            result['gt_geometry'] = verify_route.geometry_checks(pose, base)
    except Exception as exc:
        result['route_seconds'] = round(time.perf_counter() - began, 1)
        failures.append(f'route failed: {type(exc).__name__}: {exc}')
    finally:
        sampler.stop.set()
        sampler.join()
    # The object-support filter's report (scanforge_route.keep_supported) from BundleSDF's log: the
    # mesh that goes on to texturing must be the object, not the SDF's debris in its bounding cube.
    support = None
    for log in sorted((work / 'hh/bundlesdf_work').glob('*/run.log'), key=lambda p: p.stat().st_mtime):
        lines = [l for l in log.read_text(encoding='utf-8', errors='replace').splitlines() if l.startswith('SCANFORGE_SUPPORT')]
        support = lines[-1] if lines else support
    result['support'] = support
    if support is None and result.get('registration'):
        failures.append('no object-support report (patched image missing?)')
    elif support and 'nothing within' in support:
        failures.append(f'object-support filter kept nothing: {support}')
    elif support:
        import re
        m = re.search(r'pieces \d+ -> (\d+)', support)
        if m and int(m.group(1)) > MAX_PIECES:
            failures.append(f'{m.group(1)} mesh pieces after the object-support filter (> {MAX_PIECES})')
    result['gpu_peak_gb'] = round(sampler.peak, 2)
    result['gpu_baseline_gb'] = round(sampler.baseline or 0, 2)
    if sampler.peak > MEMORY_BUDGET_GB:
        failures.append(f'board memory {sampler.peak:.1f} GB > {MEMORY_BUDGET_GB} GB')
    if containers():
        failures.append('a container was left running')
    if faults:
        script = Path(__file__).resolve().parents[1] / 'bundlesdf' / 'fault_check.py'
        p = subprocess.run([sys_executable(), str(script), str(work), '--case', 'both', '--after', '45',
                            '--stall-timeout', '60'], capture_output=True, text=True)
        result['faults'] = {'exit': p.returncode, 'tail': p.stdout[-1500:]}
        if p.returncode:
            failures.append('fault check failed')
    result['failures'] = failures
    out = root / 'results'
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    (out / f'route-{stamp}.json').write_text(json.dumps(result, indent=1, default=str), encoding='utf-8')
    print(json.dumps(result, indent=1, default=str))
    return result


def sys_executable():
    import sys
    return sys.executable
