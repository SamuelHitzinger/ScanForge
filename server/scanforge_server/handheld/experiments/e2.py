"""E2 masks/identity: leakage beside retention, including absent-target frames.

python -m scanforge_server.handheld.experiments.e2 masks LABELS GT --meta META --out REPORT
python -m scanforge_server.handheld.experiments.e2 calibrate RUNS.json --out REPORT
python -m scanforge_server.handheld.experiments.e2 scores SCORES.json --out REPORT

calibrate consumes full development benchmark reruns for each candidate configuration.
scores is a fast scalar-evidence development probe, NOT proof of feature-memory behaviour;
its output requires full-route validation before freeze_identity will accept it.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .. import labels
from ..identity import config_with
from ..provenance import atomic_json
from .gates import digest


def evaluate(predictions, truth, *, eval_ids=None, events=(), times=None,
             truth_kind='ground_truth', wrong_joins=None, retained_floor=None):
    ids = list(eval_ids if eval_ids is not None else sorted(truth))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Nonempty unique evaluation frames required')
    if any(i not in truth for i in ids):
        raise ValueError('Every evaluation frame needs reference annotations')
    frames, missing = [], []
    for i in ids:
        gt = np.asarray(truth[i], np.uint8)
        pred = predictions.get(i)
        if pred is None:
            missing.append(i)
            pred = np.zeros_like(gt)
        frames.append(labels.leakage(pred, gt, truth_kind=truth_kind, frame_id=i))
    summary = labels.clip_leakage(frames)
    summary['wrong_joins'] = wrong_joins  # Unknown is not zero.
    absent = [f for f in frames if not f['target_px']]
    transition = []
    by_id = {f['id']: f for f in frames}
    ordered_events = sorted(events, key=lambda e: e.get('frame_range', e.get('frames')))
    for index, event in enumerate(ordered_events):
        a, b = event.get('frame_range', event.get('frames'))
        next_start = ordered_events[index+1].get('frame_range', ordered_events[index+1].get('frames'))[0] if index+1 < len(ordered_events) else max(ids)+1
        window = [f for f in frames if a <= f['id'] <= b]
        visible = [f for f in frames if b < f['id'] < next_start and f['target_px']]
        # Raw positive retention delay is descriptive only. A frozen floor, when supplied,
        # defines the stronger floor-based re-acquisition metric.
        candidates = [f for f in visible if not f['identity_switch'] and
                      (f['retained'] >= retained_floor if retained_floor is not None else f['retained_px'] > 0)]
        first, recovered = visible[0]['id'] if visible else None, candidates[0]['id'] if candidates else None
        delay = recovered-first if recovered is not None else None
        transition.append({'event': event, 'retained_target_area': labels.clip_leakage(window)['retained'],
                           'first_visible_post_event': first, 'reacquired_frame': recovered,
                           'reacquisition_delay_frames': delay,
                           'reacquisition_delay_s': float(times[recovered]-times[first]) if times is not None and recovered is not None else None,
                           'reacquired': recovered is not None,
                           'reacquisition_retained_floor': retained_floor,
                           'status': 'evaluated' if visible else 'no_visible_post_event_target'})
    return {'status': 'evaluated', 'summary': summary, 'frames': frames, 'transitions': transition,
            'missing_predictions': missing,
            'absent_target': {'frames': len(absent),
                              'false_positive_frames': sum(f['object_px'] > 0 for f in absent),
                              'false_positive_pixels': sum(f['object_px'] for f in absent),
                              'frame_ids': [f['id'] for f in absent]},
            'switch_count_definition': 'Frames where a non-target instance dominates OBJECT pixels; never component-id changes'}


def parameter_grid(*, tau_hi=(.72, .78, .84), tau_lo=(.45, .52, .60),
                   margin=(.04, .08, .12), memory_every=(3, 5, 10), memory_quality=(.8, .9)):
    return [config_with({'tau_hi': hi, 'tau_lo': lo, 'runner_up_margin': m,
                         'memory_every': every, 'memory_quality': quality})
            for hi, lo, m, every, quality in itertools.product(tau_hi, tau_lo, margin, memory_every, memory_quality)
            if lo < hi]


def _select(candidates, *, scenes, run_id, method):
    safe = [r for r in candidates if r['false_acceptances'] == 0 and r['retained'] > 0
            and r['reacquired_share'] > 0]
    if not safe:
        raise ValueError('No configuration retained/reacquired the target with zero false acceptance')
    # Lexicographic, declared before evaluation: retention first, recovery share second,
    # lower recovery delay third; deterministic config hash breaks ties.
    selected = min(safe, key=lambda r: (-r['retained'], -r['reacquired_share'],
                                      r.get('mean_reacquisition_delay_frames', 0), digest(r['config'])))
    return {'run_id': run_id, 'split': 'dev', 'kind': 'synthetic', 'scenes': list(scenes),
            'calibration_method': method, 'selected_config': selected['config'],
            'false_acceptances': selected['false_acceptances'], 'retained': selected['retained'],
            'reacquired_share': selected['reacquired_share'], 'candidates': candidates,
            'objective': 'Zero identity switches, wrong joins and absent-target false positives; '
                         'maximize retained area, then reacquisition share, then minimize delay.'}


def calibrate_reports(runs, *, dev_scenes, run_id, leakage_limits=None):
    """Each candidate is {config, report: full benchmark report} from an actual rerun.

    Memory rules require rerunning the tracker/features, not just thresholding logged
    scores whose gallery was generated by a different configuration. Evaluate pass1 AND 2.
    A route failure is insufficient evidence and cannot win. Oracle is diagnostic only.
    """
    # Pixel leakage is a separate calibration constraint from the surface proxy
    # gate. Declare these limits before reruns; never average a leaking clip away.
    leakage_limits = dict(leakage_limits or {'distractor_leakage': .005, 'occluder_leakage': .005})
    if set(leakage_limits) != {'distractor_leakage', 'occluder_leakage'} or any(
            not np.isfinite(v) or not 0 <= v <= 1 for v in leakage_limits.values()):
        raise ValueError('Require finite distractor and occluder pixel leakage limits')
    candidates = []
    for candidate in runs:
        cfg, report = config_with(candidate['config']), candidate['report']
        if (report.get('split') != 'dev' or report.get('kind') != 'synthetic' or report.get('quick')
                or set(report.get('scenes', [])) != set(dev_scenes)):
            raise ValueError('Identity calibration requires full synthetic development reruns')
        if report.get('identity_config_sha256') != digest(cfg):
            raise ValueError('Candidate identity config does not match benchmark run provenance')
        if report.get('complete') is not True:
            continue
        rows = [r for r in report['results'] if r['configuration'] in ('pass1', 'pass2')
                and r.get('backend_status') != 'environment blocked']
        if not rows or any(r.get('route_completed') is not True or
                           r.get('e2', {}).get('status') != 'evaluated' or
                           r.get('metrics', {}).get('wrong_joins') is None for r in rows):
            continue
        if any({r['scene'] for r in rows if r['configuration'] == config} != set(dev_scenes)
               for config in ('pass1', 'pass2')):
            continue
        summaries = [r['e2']['summary'] for r in rows]
        if any(s.get(key) is None or not np.isfinite(s[key]) or s[key] > limit
               for s in summaries for key, limit in leakage_limits.items()):
            continue
        false = sum(s['identity_switches'] + s['false_positive_frames'] for s in summaries)
        false += sum(r['metrics']['wrong_joins'] for r in rows)
        total = sum(s['totals']['target_px'] for s in summaries)
        retained = sum(s['totals']['retained_px'] for s in summaries)/total if total else 0.
        transitions = [t for r in rows for t in r['e2']['transitions'] if t['status'] == 'evaluated']
        recovered = [t for t in transitions if t['reacquired']]
        candidates.append({'config': cfg, 'run_id': report['run_id'], 'report_sha256': digest(report),
                           'false_acceptances': false, 'retained': retained,
                           'reacquired_share': len(recovered)/len(transitions) if transitions else 0.,
                           'mean_reacquisition_delay_frames': float(np.mean([t['reacquisition_delay_frames'] for t in recovered])) if recovered else 0.})
    selected = _select(candidates, scenes=dev_scenes, run_id=run_id, method='full_route_reruns')
    selected['pixel_leakage_limits'] = leakage_limits
    return selected


def calibrate_scores(rows, configurations, *, dev_scenes, run_id):
    """Synthetic scalar-evidence probe for sweep tests, NOT a deployable calibration.

    Every clip's first target row is an explicit trusted seed. Score thresholds use tau_hi
    for acceptance and tau_lo for loss. Optional memory_scores maps accepted memory frame
    ids to new scores, allowing controlled tests of memory poisoning/update cadence.
    For real calibration use calibrate_reports over actual tracker reruns.
    """
    if not rows or any(r['scene'] not in dev_scenes for r in rows):
        raise ValueError('Score calibration accepts synthetic development scenes only')
    candidates = []
    for overrides in configurations:
        cfg = config_with(overrides)
        false, retained, total, reacq, recovered, delays = 0, 0., 0., 0, 0, []
        clips = {}
        for row in rows:
            clips.setdefault((row['scene'], row.get('clip', row['scene'])), []).append(row)
        for clip in clips.values():
            tracking, memory, pending, since_memory, loss_start, seed = False, [], 0, 0, None, True
            for row in sorted(clip, key=lambda r: r['id']):
                present = bool(row['target_present'])
                total += int(present)
                if seed and present:
                    tracking, seed = True, False
                    memory = [row['id']]
                    retained += row.get('retained_if_accepted', 1.)
                    continue
                ts, ds = row['target_score'], row.get('distractor_score', 0.)
                for ref in memory:
                    scored = row.get('memory_scores', {}).get(str(ref))
                    if scored:
                        ts, ds = max(ts, scored['target']), max(ds, scored['distractor'])
                score, target = (ts, True) if ts >= ds and present else (ds, False)
                accepted = score >= cfg['tau_hi'] and abs(ts-ds) >= cfg['runner_up_margin']
                if accepted and not tracking:
                    pending += 1
                    accepted = pending >= cfg['confirm_frames']
                elif not accepted:
                    pending = 0
                if accepted:
                    if target:
                        retained += row.get('retained_if_accepted', 1.)
                        if loss_start is not None:
                            recovered += 1
                            delays.append(row['id']-loss_start)
                            loss_start = None
                    else:
                        false += 1
                    false += int(row.get('wrong_join', False))
                    since_memory += 1
                    if since_memory >= cfg['memory_every'] and row.get('memory_quality', 0.) >= cfg['memory_quality']:
                        memory = (memory + [row['id']])[-cfg['gallery_size']:]
                        since_memory = 0
                elif present and loss_start is None:
                    loss_start = row['id']
                    reacq += 1
                tracking = accepted
                if score < cfg['tau_lo']:
                    pending = 0
        candidates.append({'config': cfg, 'false_acceptances': false,
                           'retained': retained/total if total else 0.,
                           'reacquired_share': recovered/reacq if reacq else 1.,
                           'mean_reacquisition_delay_frames': float(np.mean(delays)) if delays else 0.})
    return _select(candidates, scenes=dev_scenes, run_id=run_id, method='scalar_score_probe_only')


def load_masks(directory):
    return {int(p.stem[2:]): labels.load(p) for p in Path(directory).glob('f_*.png')}


def main(argv=None):
    from . import gates
    from .e1 import claim_cli_evaluation
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['masks', 'calibrate', 'scores'])
    p.add_argument('input', type=Path)
    p.add_argument('truth', type=Path, nargs='?')
    p.add_argument('--meta', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference-annotations', action='store_true')
    p.add_argument('--gates', type=Path, default=gates.DEFAULT_PATH)
    a = p.parse_args(argv)
    if a.action == 'masks':
        if not a.truth or not a.meta:
            p.error('masks requires GT directory and --meta')
        meta = json.loads(a.meta.read_text(encoding='utf-8'))
        claim_cli_evaluation(meta, a.gates, a.out)
        truth = {int(f.stem[2:]): labels.load_instances(f) for f in a.truth.glob('f_*.png')}
        report = evaluate(load_masks(a.input), truth, eval_ids=meta['eval_frames'], events=meta.get('events', []),
                          truth_kind='reference_annotation' if a.reference_annotations else 'ground_truth')
    else:
        data = json.loads(a.input.read_text(encoding='utf-8'))
        report = (calibrate_reports(**data) if a.action == 'calibrate' else calibrate_scores(**data))
    atomic_json(a.out, report)
    print(a.out)


if __name__ == '__main__':
    main()
