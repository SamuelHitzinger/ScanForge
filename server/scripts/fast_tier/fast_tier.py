"""Fast pipeline test tier: minutes, not hours (docs/PIPELINE-ROBUSTNESS-PLAN.md §3.3, §5).

    python scripts/fast_tier/fast_tier.py masks [--cases a,b] [--gt DIR] [--out DIR]
    python scripts/fast_tier/fast_tier.py build [--cases a,b]
    python scripts/fast_tier/fast_tier.py route [--cases rec2_pickup] [--faults]   (see route_tier.py)

``masks`` runs the real masks code (tracker, real models loaded once) on short slices of the two
real recordings and on synthetic edge-case recordings (rendered, packed as phone bundles and read
by the real ingest), and scores every case against its expected per-frame presence: no object
accepted where none is visible, no hand detector call and no occluder pixel on hand-free frames,
the hand found where it holds the object, no false absence, no isolated drops where the object is
visible, GT IoU (the generator's exact labels; the duck job's hand-checked GT with --gt), speed and
GPU memory. It exits non-zero when a check fails. Results: <out>/results/masks-<time>.json/.md.

Cases are built once and cached under <data>/fast_tier (slices are hardlinks of read-only inputs).
Run from server/ with the server venv. One GPU job at a time: never while the server works on a job.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from scanforge_server.config import settings  # noqa: E402
from scanforge_server.handheld import labels  # noqa: E402

from cases import REAL_CASES, REFERENCE, in_ranges  # noqa: E402

LIMITS = {
    'false_presence_frames': 0,      # object pixels accepted where the object is not visible
    'hand_free_calls': 2,            # detector calls on frames without any hand in view
    'hand_free_occluder_frames': 0,  # occluder pixels on frames without any hand in view
    'hand_recall': .9,               # share of hold frames with an occluder found
    'false_absence_fraction': .02,   # visible-object frames declared lost
    'isolated_drops': 2,             # non-tracking frames between tracking neighbours, object visible
    'usable_fraction': .9,           # tracking frames among frames where the object is visible
    'longest_unusable_run': 30,      # consecutive visible-object frames that are not usable
    'gt_mean_iou': .85,
    'seconds_per_frame': .25,
}
REFERENCE_GT_JOB = '20261031-012757-6ba849'
BAND_PX = 8   # synthetic IoU: don't-care band around the true boundary (640x480 renders)


def root_dir(out=None):
    return Path(out) if out else settings.data / 'fast_tier'


def build(root, names=None, gt_dir=None):
    """Every case as (name, covers, job dir, masks request, {frame id: expectation})."""
    from slices import make_slice
    import synthetic_cases
    from scanforge_server.handheld import synthetic as syn
    out = []
    for case in REAL_CASES:
        if names and case['name'] not in names:
            continue
        src = settings.jobs_dir / case['job']
        dst = root / 'slices' / case['name']
        if not (dst / 'hh/mask_request.json').exists():
            base = json.loads((src / 'hh/mask_request.json').read_text(encoding='utf-8'))
            # Only environment keys: the tracker config always comes from the code under test.
            base = {k: base[k] for k in ('cache_dir', 'camera_position', 'prompt') if k in base}
            make_slice(src, dst, case['first'], case['last'], case['seed'], src / 'hh/masks' / REFERENCE[case['job']], base)
        request = json.loads((dst / 'hh/mask_request.json').read_text(encoding='utf-8'))
        request.pop('tracker', None)
        frames = json.loads((dst / 'hh/frames.json').read_text(encoding='utf-8'))['frames']
        expect = {}
        for f in frames:
            fid = int(f['id'])
            obj = (False if in_ranges(fid, case['object_absent']) else
                   None if in_ranges(fid, case['object_unknown']) else True)
            hand = 'hold' if in_ranges(fid, case['hand_hold']) else 'view' if in_ranges(fid, case['hand_view']) else 'free'
            gt = ('real', Path(gt_dir), fid) if gt_dir is not None and case['job'] == REFERENCE_GT_JOB else None
            expect[fid] = {'object': obj, 'hand': hand, 'gt': gt}
        out.append((case['name'], case['covers'], dst, request, expect))
    for name in syn.EDGE_CASES:
        key = f'synthetic_{name}'
        if names and key not in names:
            continue
        job, request, expect, spec = synthetic_cases.build(root, name)
        # The synthetic hand is a blocky proxy, not a hand a learnt detector should know:
        # hand recall is reported, not enforced, there (it is enforced on the real slices).
        for e in expect.values():
            e['proxy_hand'] = True
        covers = f'synthetic {name} ({spec.scenario})'
        if name in synthetic_cases.KNOWN_LIMITS:
            covers += f'; known limit, not scored: {synthetic_cases.KNOWN_LIMITS[name]}'
        out.append((key, covers, job, request, expect))
    return out


def isolated_drops(statuses, visible=None):
    """Non-tracking frames between tracking neighbours (within 3 frames) where the object is
    visible (``visible[i]`` not False)."""
    n = 0
    for i in range(1, len(statuses) - 1):
        if statuses[i] == 'tracking' or (visible is not None and visible[i] is False):
            continue
        if 'tracking' in statuses[max(0, i - 3):i] and 'tracking' in statuses[i + 1:i + 4]:
            n += 1
    return n


def gt_mask(gt_dir, fid, shape):
    prompts = json.loads((Path(gt_dir).parent / 'gt_prompts.json').read_text())
    p = prompts.get(str(fid))
    if p is None or p.get('ignore'):
        return None
    if p.get('empty'):
        return np.zeros(shape, bool)
    return np.array(Image.open(Path(gt_dir) / f'f_{fid:06d}.png')) > 0


def gt_object(gt, shape):
    if gt is None:
        return None
    if isinstance(gt, tuple):
        return gt_mask(gt[1], gt[2], shape)
    import synthetic_cases
    return synthetic_cases.gt_object(gt, shape)


def score(job, report, expect):
    stage = job / 'hh/mask_work'
    frames = report['frames']
    calls = report.get('detector', {}).get('frames', [])
    m = {'frames': len(frames), 'counts': report['counts'], 'status': report['status'],
         'review_reasons': report.get('review_reasons', []),
         'seconds_per_frame': round(report['resources']['seconds_per_frame'], 3),
         'peak_vram_gb': round(report['resources'].get('peak_vram_bytes', 0) / 1e9, 2),
         'detector_calls': len(calls), 'detector_triggers': report.get('detector', {}).get('by_trigger', {}),
         'hand_free_calls': sum(1 for fid, trigger in calls
                                if trigger != 'tap' and expect.get(int(fid), {}).get('hand') == 'free')}
    false_presence, false_absence, present, hand_free_occ, hold, held = [], [], 0, [], 0, 0
    ious, usable, run, longest, known_lost = {}, 0, 0, 0, 0
    for row in frames:
        fid = row['id']
        e = expect[fid]
        lab = labels.load(stage / f'labels_track/f_{fid:06d}.png')
        obj, occ = lab == labels.OBJECT, lab == labels.OCCLUDER
        if e['object'] is False:
            if obj.any():
                false_presence.append(fid)
        elif e['object']:
            present += 1
            if row['identity_status'] == 'lost' and not row.get('excluded'):
                false_absence.append([fid, row['scores'].get('reason')])
            if row['identity_status'] == 'tracking':
                usable, run = usable + 1, 0
            else:
                run += 1
                longest = max(longest, run)
        if e.get('known_limit') and row['identity_status'] != 'tracking':
            known_lost += 1
        if e['hand'] == 'free' and occ.any():
            hand_free_occ.append(fid)
        if e['hand'] == 'hold':
            hold += 1
            held += int(occ.mean() > .002)
        if e['object'] is not None:
            g = gt_object(e['gt'], obj.shape)
            if g is not None:
                if not isinstance(e['gt'], tuple):
                    # Exact synthetic labels: a fixed band around the TRUE boundary is don't-care
                    # (the tracker's contact / no-hand bands live there); the prediction cannot
                    # widen it. The duck GT keeps the published-OBJECT metric of earlier reports.
                    band = labels.distance_to_non_object(g.astype(np.uint8)) <= BAND_PX
                    band |= labels.distance_to_non_object((~g).astype(np.uint8)) <= BAND_PX
                    g, pred = g & ~band, obj & ~band
                else:
                    pred = obj
                union = (g | pred).sum()
                ious[fid] = round(float((g & pred).sum() / union) if union else 1., 3)
    m.update(false_presence_frames=len(false_presence), false_presence=false_presence[:20],
             false_absence=false_absence[:20], false_absence_fraction=round(len(false_absence) / max(present, 1), 4),
             hand_free_occluder_frames=len(hand_free_occ), hand_free_occluder=hand_free_occ[:20],
             hand_recall=round(held / hold, 3) if hold else None,
             usable_fraction=round(usable / present, 3) if present else None, longest_unusable_run=longest,
             known_limit_frames_unusable=known_lost,
             isolated_drops=isolated_drops([r['identity_status'] for r in frames],
                                           [expect[r['id']]['object'] for r in frames]))
    if ious:
        m['gt_frames'] = len(ious)
        m['gt_mean_iou'] = round(float(np.mean(list(ious.values()))), 3)
        m['gt_worst'] = sorted(ious.items(), key=lambda kv: kv[1])[:5]
    failures = []
    for key, limit in LIMITS.items():
        value = m.get(key)
        if value is None:
            continue
        if key == 'hand_recall' and any(e.get('proxy_hand') for e in expect.values()):
            continue
        bad = value < limit if key in ('hand_recall', 'gt_mean_iou', 'usable_fraction') else value > limit
        if bad:
            failures.append(f'{key}={value} (limit {limit})')
    m['failures'] = failures
    return m


def run_masks(root, names=None, gt_dir=None):
    from scanforge_server.handheld.track_video import TrackerModels, run_tracker, tracker_config
    started = time.perf_counter()
    cases = build(root, names, gt_dir)
    build_seconds = time.perf_counter() - started
    models = TrackerModels(str(settings.models_cache), tracker_config())
    results = {}
    try:
        for name, covers, job, request, expect in cases:
            for stale in ('hh/mask_work', 'hh/review', 'hh/seg'):
                shutil.rmtree(job / stale, ignore_errors=True)
            began = time.perf_counter()
            try:
                report = run_tracker(job, dict(request), models)
                results[name] = {'covers': covers, **score(job, report, expect),
                                 'wall_seconds': round(time.perf_counter() - began, 1)}
            except Exception as exc:  # a crash is a failure of the case, not of the tier
                results[name] = {'covers': covers, 'failures': [f'crashed: {type(exc).__name__}: {exc}']}
    finally:
        load = models.load_seconds
        models.close()
    summary = {'tier': 'masks', 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'model_load_seconds': round(load, 1),
               'build_seconds': round(build_seconds, 1), 'total_seconds': round(time.perf_counter() - started, 1),
               'cases': results, 'passed': all(not r['failures'] for r in results.values())}
    out = root / 'results'
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    (out / f'masks-{stamp}.json').write_text(json.dumps(summary, indent=1, default=str), encoding='utf-8')
    (out / f'masks-{stamp}.md').write_text(markdown(summary), encoding='utf-8')
    print(markdown(summary))
    return summary


def markdown(summary):
    cols = ['frames', 'seconds_per_frame', 'detector_calls', 'hand_free_calls', 'hand_free_occluder_frames',
            'hand_recall', 'false_presence_frames', 'false_absence_fraction', 'usable_fraction', 'isolated_drops',
            'gt_mean_iou', 'status']
    lines = [f"Fast tier `{summary['tier']}` {summary['started']}: {'PASSED' if summary['passed'] else 'FAILED'} "
             f"in {summary['total_seconds']} s (case build {summary.get('build_seconds')} s, "
             f"model load {summary['model_load_seconds']} s)", '',
             '| case | ' + ' | '.join(cols) + ' | failures |', '|' + '---|' * (len(cols) + 2)]
    for name, r in summary['cases'].items():
        lines.append(f'| {name} | ' + ' | '.join(str(r.get(c, '')) for c in cols) + f" | {'; '.join(r['failures']) or 'ok'} |")
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['build', 'masks', 'route'])
    ap.add_argument('--faults', action='store_true', help='route: also run the watchdog fault checks')
    ap.add_argument('--quality', choices=['fast', 'production'], default='fast',
                    help='route: fast preset (default, the tier) or the production settings (diagnosis)')
    ap.add_argument('--cases', default='')
    ap.add_argument('--gt', default=None, help='hand-checked GT masks dir of the duck job (gt_prompts.json beside it)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--route-config', default=None,
                    help='route: JSON overrides of the route settings for a measurement run (never stamps validation)')
    a = ap.parse_args(argv)
    root = root_dir(a.out)
    names = [c for c in a.cases.split(',') if c] or None
    if a.command == 'build':
        for name, covers, job, request, expect in build(root, names, a.gt):
            print(name, job, len(expect), 'frames')
        return 0
    from scanforge_server.handheld import validation
    if a.command == 'route':
        import route_tier
        overrides = json.loads(a.route_config) if a.route_config else None
        result = route_tier.run(root, (names or ['rec2_pickup'])[0], a.faults, a.quality == 'production', overrides)
        if not result['failures'] and a.out is None and a.quality == 'fast' and not overrides:
            validation.record('bundlesdf', {'case': result['case'], 'faults': bool(a.faults)})
        return 0 if not result['failures'] else 1
    summary = run_masks(root, names, a.gt)
    if summary['passed'] and names is None and a.out is None:
        # Only a full, passing run of every case certifies this code (the stage warns otherwise).
        validation.record('masks', {'cases': len(summary['cases']), 'seconds': summary['total_seconds']})
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
