"""E2 masks/identity: leakage beside retention, including absent-target frames.

python -m scanforge_server.handheld.experiments.e2 masks LABELS GT --out REPORT
python -m scanforge_server.handheld.experiments.e2 calibrate RUNS.json --out REPORT
python -m scanforge_server.handheld.experiments.e2 scores SCORES.json --out REPORT

masks reads the split from the GT directory's own meta.json (GT or its parent); a --meta,
if given, must be that file. RUNS.json is {runs, run_id, backends[, oracle_control,
ambiguous_scenes]}; constraints come from the frozen --gates, never from the caller.
calibrate consumes full development benchmark reruns for each candidate configuration.
scores is a fast scalar-evidence development probe, NOT proof of feature-memory behaviour;
its output requires full-route validation before freeze_identity will accept it.
"""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np

from .. import labels
from ..identity import config_with
from ..provenance import atomic_json
from .gates import digest

ROUTE_CONFIGURATIONS = ('pass1', 'pass2')
ORACLE_CONFIGURATION = 'oracle'
# The pose back-ends' explicit refusal when no component of at least two frames exists
# (poses.colmap_masked, poses.runner).
POSE_REFUSAL = "Couldn't place enough frames"


class NoEligibleConfiguration(ValueError):
    """No candidate met the declared constraints; `candidates` keeps every rejection."""

    def __init__(self, message, candidates):
        super().__init__(message)
        self.candidates = candidates


def _transitions(frames, events, *, times=None, retained_floor=None):
    ids = [f['id'] for f in frames]
    transition = []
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
    return transition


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
    transition = _transitions(frames, events, times=times, retained_floor=retained_floor)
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


def _basic_reasons(r):
    return [reason for reason, bad in (('false acceptance', r['false_acceptances'] != 0),
                                       ('no retained target', not r['retained'] > 0),
                                       ('no re-acquisition', not r['reacquired_share'] > 0)) if bad]


SCORE_PROBE_OBJECTIVE = ('Zero identity switches, wrong joins and absent-target false positives; '
                         'maximize retained area, then reacquisition share, then minimize delay.')
# Protocol v4 (plan §6, §13, user's choice "Restart as v4"): identity calibration judges
# only what identity causes. Eligibility is identity safety in EVERY development clip; the
# frozen retention/transition floors are evaluation gates and only RANK eligible candidates.
# The E1 wrong-join and accuracy GATES of the held-out evaluation are unchanged.
WRONG_JOIN_RULE = ('Wrong joins count only beyond the same scene\'s oracle-mask control (same backend, same '
                   'protocol run): an automatic wrong-join event the oracle control does not share, or more '
                   'automatic than oracle wrong-join frames (in total or on any one event), blocks; so does any '
                   'automatic wrong join when the oracle control has none, is missing or was not evaluated. '
                   'Joins within the control are reported, not blocking.')
UNKNOWN_RULE = ('An unknown wrong-join verdict (E1 evaluated but inconclusive, e.g. inconsistent_calibration or '
                'no_post_event_evaluation) is reported per clip and does not block. An E1 evaluation that '
                'failed is not a verdict and blocks.')
ABSTENTION_RULE = ('On a clip the declared manifest labels deliberately ambiguous (not connectable, also in the '
                   'scene metadata), an explicit pose refusal ("Couldn\'t place enough frames" at the poses stage, '
                   'no pose component) is a correct abstention, not an incomplete route; its masks are still '
                   'judged (identity switch, absent-target false positive, leakage block). Any other route '
                   'failure blocks.')
ELIGIBILITY = ('Identity calibration judges only what identity causes. In every development clip, pass and '
               'backend: zero identity switches, zero absent-target false positives and pixel '
               'distractor/occluder leakage within the frozen limits (E2, ground truth); no wrong join beyond '
               'the same scene\'s oracle-mask control; unknown wrong-join verdicts reported, not blocking; on a '
               'declared deliberately ambiguous clip an explicit pose refusal is a correct abstention; every '
               'other route failure, an E1 or E2 evaluation failure and missing clip evidence block; some '
               'retained target and some re-acquisition (abstaining everywhere is a failure).')
RANKING = ('1. most development clips meeting the frozen retention AND transition floors (every pass and '
           'backend of the clip), so pooled retention cannot hide an abstaining clip; 2. pooled '
           'pixel-weighted retention; 3. re-acquisition share under the frozen floor; 4. lower mean '
           're-acquisition delay; 5. config hash.')
FLOOR_GATES = ('clutter_retention', 'clutter_transitions')


def _select(candidates, *, scenes, run_id, method, objective=SCORE_PROBE_OBJECTIVE):
    eligible = [r for r in candidates if r['eligible']]
    if not eligible:
        reasons = Counter(reason for r in candidates for reason in r['rejection_reasons'])
        raise NoEligibleConfiguration(f'No configuration is eligible under the declared constraints '
                                      f'({len(candidates)} tried); rejections: {dict(sorted(reasons.items()))}',
                                      candidates)
    # Lexicographic, declared before evaluation: clips meeting the frozen floors first (full
    # route reruns only; score probes have none), then retention, recovery share, lower
    # recovery delay; deterministic config hash breaks ties.
    selected = min(eligible, key=lambda r: (-r.get('clips_meeting_floors', 0), -r['retained'],
                                          -r['reacquired_share'], r.get('mean_reacquisition_delay_frames', 0),
                                          digest(r['config'])))
    out = {'run_id': run_id, 'split': 'dev', 'kind': 'synthetic', 'scenes': list(scenes),
           'calibration_method': method, 'selected_config': selected['config'],
           'false_acceptances': selected['false_acceptances'], 'retained': selected['retained'],
           'reacquired_share': selected['reacquired_share'], 'candidates': candidates,
           'candidates_tried': len(candidates), 'candidates_eligible': len(eligible), 'objective': objective}
    if 'clips_meeting_floors' in selected:
        out.update(clips_meeting_floors=selected['clips_meeting_floors'], clips_total=selected.get('clips_total'))
    return out


def _join_evidence(row):
    """Wrong-join evidence of one row: measured joins and frames per E1 transition event.

    None when E1 did not evaluate the row: it failed, or the row carries no E1 block at all
    (missing evidence is never an inconclusive verdict). When E1 evaluated the row without
    transition event detail, the scalar metric is used and frames stay unknown.
    """
    e1, metrics = row.get('e1'), row.get('metrics') or {}
    if not isinstance(e1, dict) or e1.get('status') != 'evaluated':
        return None
    transitions = (e1 or {}).get('transitions')
    if isinstance(transitions, dict) and isinstance(transitions.get('events'), list):
        events = [{'type': e.get('type'), 'frame_range': list(e.get('frame_range') or ()),
                   'wrong_join': e.get('wrong_join'), 'frames': len(e.get('wrong_join_frames') or ()),
                   'status': e.get('status')} for e in transitions['events']]
        measured = [e for e in events if e['wrong_join'] is True]
        return {'detail': 'e1 events', 'events': events, 'joins': len(measured),
                'frames': sum(e['frames'] for e in measured),
                'unknown_events': [e for e in events if e['wrong_join'] is None]}
    joins = metrics.get('wrong_joins')
    return {'detail': 'summary', 'events': [], 'joins': joins or 0, 'frames': None,
            'unknown_events': [{'status': 'unknown (summary only)'}] if joins is None else []}


def _oracle_evidence(rows):
    """The same scene's oracle-mask control (same backend): (evidence or None, status)."""
    if len(rows) != 1:
        return None, 'missing or duplicated'
    evidence = _join_evidence(rows[0])
    return evidence, 'evaluated' if evidence is not None else 'E1 not evaluated'


def _beyond_oracle(auto, oracle):
    """Automatic wrong joins the oracle-mask control of the same scene does not explain."""
    if not auto['joins']:
        return {'blocking': False, 'joins': 0, 'excess_frames': 0, 'unshared_events': []}
    measured = [e for e in auto['events'] if e['wrong_join'] is True]
    if oracle is None or not oracle['joins']:
        unshared, excess, blocking = measured, auto['frames'], True
    elif auto['detail'] == oracle['detail'] == 'e1 events':
        # Per transition event (fewer frames on one event cannot offset more on another).
        control = {tuple(e['frame_range']): e['frames'] for e in oracle['events'] if e['wrong_join'] is True}
        unshared = [e for e in measured if tuple(e['frame_range']) not in control]
        excess = auto['frames'] - oracle['frames']
        blocking = bool(unshared) or excess > 0 or any(
            e['frames'] > control[tuple(e['frame_range'])] for e in measured if tuple(e['frame_range']) in control)
    else:  # summary-only evidence on either side: compare join counts
        unshared, excess = [], None
        blocking = auto['joins'] > oracle['joins']
    return {'blocking': blocking, 'joins': auto['joins'] if blocking else 0, 'excess_frames': excess,
            'unshared_events': unshared}


def _abstention(row):
    """An explicit pose refusal with no pose component (only judged on declared ambiguous clips)."""
    if (row.get('route_completed') is not True and not row.get('synthesized_by_driver')
            and row.get('failed_stage') == 'poses' and POSE_REFUSAL in str(row.get('error') or '')
            and row.get('measured_pose_selection') is None):
        return {'kind': 'explicit pose refusal, no pose component', 'failed_stage': 'poses',
                'error': row.get('error')}
    return None


def _compact(evidence):
    return None if evidence is None else {k: evidence[k] for k in ('detail', 'joins', 'frames', 'events')}


def _clip_row(row, gates_cfg, limits, *, oracle_rows=(), ambiguous=False):
    """Per pass/backend evidence of one clip: eligibility reasons, floor verdicts, numbers.

    Protocol v4: wrong joins are judged against the same scene's oracle-mask control, unknown
    wrong-join verdicts are reported only, and on a declared ambiguous clip an explicit pose
    refusal is a correct abstention (its masks are still judged).
    """
    from . import gates
    e2, metrics = row.get('e2') or {}, row.get('metrics') or {}
    floors = gates.evaluate(metrics, gates_cfg)
    entry = {'configuration': row.get('configuration'), 'backend': row.get('backend'),
             'status': row.get('status'), 'route_completed': row.get('route_completed'),
             'floors': {g: {k: floors[g][k] for k in ('status', 'value', 'limit', 'reason')} for g in FLOOR_GATES},
             'floors_met': all(floors[g]['status'] == 'passed' for g in FLOOR_GATES),
             'abstention': None, 'unknown_wrong_join_events': []}
    reasons, usable = [], None
    abstention = _abstention(row) if ambiguous else None
    if row.get('backend_status') == 'environment blocked':
        reasons.append('backend environment blocked')
    elif row.get('route_completed') is not True and abstention is None:
        reasons.append('route incomplete')
    elif abstention is not None and metrics.get('connectable') is not False:
        reasons.append('ambiguity declaration differs from the scene metadata')
    elif e2.get('status') != 'evaluated' or 'frames' not in e2:
        reasons.append('E2 not evaluated')
    else:
        s = e2['summary']
        for name, limit in limits.items():
            if s.get(name) is None or not np.isfinite(s[name]):
                reasons.append(f'{name} unmeasured')
            elif s[name] > limit:
                reasons.append(f'{name} over limit')
        entry.update(identity_switches=s['identity_switches'], absent_false_positive_frames=s['false_positive_frames'],
                     wrong_joins=metrics.get('wrong_joins'), retained=s['retained'],
                     **{name: s.get(name) for name in limits})
        blocking_joins = None
        if abstention is not None:
            entry.update(abstention=abstention, wrong_join_verdict='none: correct abstention (no pose component)',
                         wrong_joins_detail={'automatic': None, 'oracle': None, 'oracle_status': 'not needed',
                                             'beyond_oracle': {'blocking': False, 'joins': 0}})
            blocking_joins = 0
        else:
            auto = _join_evidence(row)
            if auto is None:
                reasons.append('E1 not evaluated')
                entry['wrong_join_verdict'] = ('not evaluated (E1 failed)' if isinstance(row.get('e1'), dict)
                                               else 'not evaluated (no E1 evidence)')
            else:
                oracle, oracle_status = _oracle_evidence(list(oracle_rows))
                beyond = _beyond_oracle(auto, oracle)
                blocking_joins = beyond['joins']
                unknown = auto['unknown_events']
                verdict = ('beyond the oracle control' if beyond['blocking'] else
                           'within the oracle control' if auto['joins'] else
                           'unknown (E1 inconclusive)' if unknown else 'none')
                if unknown and auto['joins']:
                    verdict += f'; unknown on {len(unknown)} event(s)'
                entry.update(wrong_join_verdict=verdict, unknown_wrong_join_events=unknown,
                             wrong_joins_detail={'automatic': _compact(auto), 'oracle': _compact(oracle),
                                                 'oracle_status': oracle_status, 'beyond_oracle': beyond})
        for name, count in (('identity switch', s['identity_switches']), ('wrong join', blocking_joins or 0),
                            ('absent-target false positive', s['false_positive_frames'])):
            if count:
                entry.setdefault('false_acceptance', []).append(name)
        if blocking_joins is not None:
            usable = (s, blocking_joins)
    entry['rejection_reasons'] = reasons
    return entry, usable


def _rerun(report, gates_cfg, *, backends, limits, floor, oracle_report=None, ambiguous=()):
    """Evidence, rejection reasons and per-clip report of one full-route development rerun.

    Every declared backend x pass1/pass2 x development clip needs its own evaluated row (a
    complete route, or a correct abstention on a declared ambiguous clip). Eligibility (plan
    §6, protocol v4) is identity safety in every clip, wrong joins judged beyond the oracle
    rows of `oracle_report` (default: this report's own); the frozen retention/transition
    floors are evaluation gates, so here they only decide the candidate's rank (clips meeting
    both floors in every pass and backend), never eligibility.
    """
    reasons, usable, index, oracles, clips = set(), [], {}, {}, []
    if report.get('complete') is not True:
        reasons.add('report incomplete')
    for row in report.get('results', []):
        index.setdefault((row.get('scene'), row.get('configuration'), row.get('backend')), []).append(row)
    for row in (oracle_report if oracle_report is not None else report).get('results', []):
        if row.get('configuration') == ORACLE_CONFIGURATION:
            oracles.setdefault((row.get('scene'), row.get('backend')), []).append(row)
    for scene in gates_cfg['dev']:
        clip = {'scene': scene, 'declared_ambiguous': scene in ambiguous, 'rows': [], 'rejection_reasons': []}
        for configuration, backend in itertools.product(ROUTE_CONFIGURATIONS, backends):
            found = index.get((scene, configuration, backend), [])
            if len(found) != 1:
                clip['rejection_reasons'].append('missing or duplicated clip evidence')
                clip['rows'].append({'configuration': configuration, 'backend': backend, 'floors_met': False,
                                     'rejection_reasons': ['missing or duplicated clip evidence']})
                continue
            entry, evidence = _clip_row(found[0], gates_cfg, limits, oracle_rows=oracles.get((scene, backend), []),
                                        ambiguous=scene in ambiguous)
            clip['rows'].append(entry)
            clip['rejection_reasons'].extend(entry['rejection_reasons'])
            if evidence is not None:
                s, wrong = evidence
                # Recomputed under the frozen floor, whatever floor the run itself recorded.
                usable.append((s, wrong, _transitions(
                    found[0]['e2']['frames'], [t['event'] for t in found[0]['e2'].get('transitions', [])],
                    retained_floor=floor)))
        clip['rejection_reasons'] = sorted(set(clip['rejection_reasons']))
        clip['false_acceptance'] = sorted({x for r in clip['rows'] for x in r.get('false_acceptance', [])})
        clip['floors_met'] = all(r['floors_met'] for r in clip['rows'])
        label = lambda r: f"{r['configuration']}/{r['backend']}"
        clip['unknown_wrong_joins'] = [label(r) for r in clip['rows'] if r.get('unknown_wrong_join_events')]
        clip['wrong_joins_within_oracle'] = [label(r) for r in clip['rows']
                                             if str(r.get('wrong_join_verdict', '')).startswith('within')]
        clip['abstained'] = [label(r) for r in clip['rows'] if r.get('abstention')]
        clip['eligible'] = not clip['rejection_reasons'] and not clip['false_acceptance']
        reasons.update(clip['rejection_reasons'])
        clips.append(clip)
    summaries = [s for s, _, _ in usable]
    total = sum(s['totals']['target_px'] for s in summaries)
    transitions = [t for _, _, ts in usable for t in ts if t['status'] == 'evaluated']
    recovered = [t for t in transitions if t['reacquired']]
    result = {'false_acceptances': sum(s['identity_switches'] + s['false_positive_frames'] for s in summaries)
                                   + sum(w for _, w, _ in usable),
              'retained': sum(s['totals']['retained_px'] for s in summaries)/total if total else 0.,
              'reacquired_share': len(recovered)/len(transitions) if transitions else 0.,
              'mean_reacquisition_delay_frames': float(np.mean([t['reacquisition_delay_frames'] for t in recovered])) if recovered else 0.,
              'clips_meeting_floors': sum(c['floors_met'] for c in clips), 'clips_total': len(clips),
              'unknown_wrong_join_clips': [c['scene'] for c in clips if c['unknown_wrong_joins']],
              'wrong_joins_within_oracle_clips': [c['scene'] for c in clips if c['wrong_joins_within_oracle']],
              'abstained_clips': [c['scene'] for c in clips if c['abstained']],
              'clips': clips}
    reasons.update(_basic_reasons(result))
    return result, sorted(reasons)


def _admit(report, *, dev_scenes, measured, freeze, gates):
    """A full synthetic development rerun measured under the frozen gates (or the run that froze them)."""
    if (report.get('split') != 'dev' or report.get('kind') != 'synthetic' or report.get('quick')
            or set(report.get('scenes', [])) != set(dev_scenes)):
        raise ValueError('Identity calibration requires full synthetic development reruns')
    snapshot = report.get('config_snapshot') or {}
    try:
        same_gates = gates.measurement_payload(snapshot) == measured
    except (KeyError, TypeError, AttributeError):
        same_gates = False
    if not same_gates or (snapshot.get('freeze') != freeze and report.get('run_id') != freeze['run_id']):
        raise ValueError('Candidate was not measured under the frozen gates (nor is it the run that froze them)')
    if not report.get('source_digest'):
        raise ValueError('Calibration candidates must share one recorded source digest')


def calibrate_reports(runs, *, gates_cfg, run_id, backends, oracle_control=None, ambiguous_scenes=()):
    """Each candidate is {config, report: full benchmark report} from an actual rerun.

    Memory rules require rerunning the tracker/features, not just thresholding logged
    scores whose gallery was generated by a different configuration. Evaluate pass1 AND 2
    on every declared backend (the set the frozen identity is later evaluated on): a
    blocked backend, a route failure or a missing clip is insufficient evidence and cannot
    win. Oracle rows never compete; they are only the wrong-join control.

    Constraints come from the frozen gates, never the caller (protocol v4, plan §6, §13):
    identity calibration judges only what identity causes. Eligibility is zero identity
    switches and absent-target false positives and pixel leakage within the frozen limits
    in EVERY clip (E2, ground truth); wrong joins count only beyond the same scene's
    oracle-mask control (`oracle_control`: the complete development report holding the
    oracle rows of this protocol run, default each candidate's own report); an unknown
    (E1-inconclusive) wrong-join verdict is reported, not blocking; on a clip in
    `ambiguous_scenes` (declared deliberately ambiguous / not connectable) an explicit pose
    refusal with no pose component is a correct abstention, while its masks are judged as
    everywhere; any other route failure blocks. The E1 wrong-join and accuracy GATES of the
    held-out evaluation are unchanged. The frozen retention/transition floors stay
    evaluation gates: they rank eligible candidates by the NUMBER of clips meeting both
    floors first, so pooled retention cannot hide an abstaining clip, but a single hard clip
    can no longer block every freeze. Candidates (and the oracle control) must be measured
    under those gates (or be the run that froze them) from one source digest; re-acquisition
    is recomputed under the frozen floor, so they compare. Reruns of one effective config
    are all reported: any rejected rerun disqualifies the config and its worst rerun ranks
    it, so a clean rerun cannot be cherry-picked. Every candidate stays in the report with
    per-clip identity metrics, oracle vs automatic wrong joins, unknown verdicts,
    abstentions, floor verdicts and rejection reasons.
    """
    from . import gates
    freeze = gates_cfg.get('freeze')
    if not freeze:
        raise ValueError('Gate thresholds must be frozen before identity calibration')
    backends = sorted(set(backends or ()))
    if not backends:
        raise ValueError('Declare the backend set the identity is calibrated (and evaluated) on')
    dev_scenes = gates_cfg['dev']
    ambiguous = sorted(set(ambiguous_scenes or ()))
    if set(ambiguous) - set(dev_scenes):
        raise ValueError('Declared ambiguous scenes must be development scenes')
    limits = gates.calibration_limits(gates_cfg)
    floor = gates_cfg['thresholds']['clutter']['retained_target_area_floor']
    measured = gates.measurement_payload(gates_cfg)
    admit = lambda report: _admit(report, dev_scenes=dev_scenes, measured=measured, freeze=freeze, gates=gates)
    groups, source, control = {}, None, None
    if oracle_control is not None:
        admit(oracle_control)
        if oracle_control.get('complete') is not True or not any(
                row.get('configuration') == ORACLE_CONFIGURATION for row in oracle_control.get('results', [])):
            raise ValueError('The oracle-mask control must be a complete development run with oracle rows')
        source = oracle_control['source_digest']
        control = {'run_id': oracle_control.get('run_id'), 'report_sha256': digest(oracle_control),
                   'source': 'declared oracle-mask control of this protocol run'}
    for candidate in runs:
        cfg, report = config_with(candidate['config']), candidate['report']
        admit(report)
        if report.get('identity_config_sha256') != digest(cfg):
            raise ValueError('Candidate identity config does not match benchmark run provenance')
        if source not in (None, report['source_digest']):
            raise ValueError('Calibration candidates must share one recorded source digest')
        source = report['source_digest']
        result, reasons = _rerun(report, gates_cfg, backends=backends, limits=limits, floor=floor,
                                 oracle_report=oracle_control, ambiguous=ambiguous)
        group = groups.setdefault(digest(cfg), {'config': cfg, 'reruns': []})
        group['reruns'].append({'run_id': report['run_id'], 'report_sha256': digest(report), **result,
                                'eligible': not reasons, 'rejection_reasons': reasons})
    union = lambda group, key: sorted({x for r in group['reruns'] for x in r[key]})
    candidates = [{**group, 'false_acceptances': sum(r['false_acceptances'] for r in group['reruns']),
                   'clips_meeting_floors': min(r['clips_meeting_floors'] for r in group['reruns']),
                   'clips_total': len(dev_scenes),
                   'retained': min(r['retained'] for r in group['reruns']),
                   'reacquired_share': min(r['reacquired_share'] for r in group['reruns']),
                   'mean_reacquisition_delay_frames': max(r['mean_reacquisition_delay_frames'] for r in group['reruns']),
                   'unknown_wrong_join_clips': union(group, 'unknown_wrong_join_clips'),
                   'wrong_joins_within_oracle_clips': union(group, 'wrong_joins_within_oracle_clips'),
                   'abstained_clips': union(group, 'abstained_clips'),
                   'eligible': all(r['eligible'] for r in group['reruns']),
                   'rejection_reasons': union(group, 'rejection_reasons')}
                  for group in groups.values()]
    policy = {'selection_policy': gates.SELECTION_POLICY, 'eligibility': ELIGIBILITY, 'ranking': RANKING,
              'wrong_join_rule': WRONG_JOIN_RULE, 'unknown_wrong_join_rule': UNKNOWN_RULE,
              'abstention_rule': ABSTENTION_RULE, 'ambiguous_scenes': ambiguous,
              'oracle_control': control or {'source': "each candidate report's own oracle rows"}}
    try:
        selected = _select(candidates, scenes=dev_scenes, run_id=run_id, method='full_route_reruns',
                           objective=f'Eligible: {ELIGIBILITY} Ranked: {RANKING}')
    except NoEligibleConfiguration as exc:
        exc.policy = policy
        raise
    selected.update(**policy,
                    floors_role='evaluation gates frozen with the gates; they rank eligible candidates and '
                                'decide the evaluation gates, never calibration eligibility',
                    evaluation_gates='E1 wrong-join and accuracy gates of the held-out evaluation unchanged '
                                     '(exactly as frozen); this policy only decides identity-calibration eligibility',
                    gates_sha256=freeze['config_sha256'],
                    pixel_leakage_limits=limits, retained_floor=floor,
                    transition_floor=gates_cfg['thresholds']['clutter']['transition_registration_floor'],
                    source_digest=source, backends=backends,
                    rerun_policy='Every rerun of an effective config counts: any rejected rerun disqualifies '
                                 'it; ranking uses its fewest clips meeting the floors and its worst retention, '
                                 're-acquisition and delay.')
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
        result = {'config': cfg, 'false_acceptances': false,
                  'retained': retained/total if total else 0.,
                  'reacquired_share': recovered/reacq if reacq else 1.,
                  'mean_reacquisition_delay_frames': float(np.mean(delays)) if delays else 0.}
        reasons = _basic_reasons(result)
        candidates.append({**result, 'eligible': not reasons, 'rejection_reasons': reasons})
    return _select(candidates, scenes=dev_scenes, run_id=run_id, method='scalar_score_probe_only')


def load_masks(directory):
    return {int(p.stem[2:]): labels.load(p) for p in Path(directory).glob('f_*.png')}


def main(argv=None):
    from . import gates
    from .e1 import guard_cli_evaluation
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['masks', 'calibrate', 'scores'])
    p.add_argument('input', type=Path)
    p.add_argument('truth', type=Path, nargs='?')
    p.add_argument('--meta', type=Path, help='Optional; must be the GT directory\'s own meta.json')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference-annotations', action='store_true')
    p.add_argument('--gates', type=Path, default=gates.DEFAULT_PATH)
    a = p.parse_args(argv)
    if a.action == 'masks':
        if not a.truth:
            p.error('masks requires the GT labels directory')
        # The split comes from the truth's own metadata, never from an unrelated file.
        gt_dir = a.truth if (a.truth/'meta.json').exists() else a.truth.parent
        meta_path = gt_dir/'meta.json'
        if a.meta and a.meta.resolve() != meta_path.resolve() and (
                not meta_path.exists() or a.meta.read_bytes() != meta_path.read_bytes()):
            raise ValueError('--meta must be the GT directory\'s own meta.json')
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        guard_cli_evaluation(meta, gt_dir, a.gates, [a.input])
        truth = {int(f.stem[2:]): labels.load_instances(f) for f in a.truth.glob('f_*.png')}
        report = evaluate(load_masks(a.input), truth, eval_ids=meta['eval_frames'], events=meta.get('events', []),
                          truth_kind='reference_annotation' if a.reference_annotations else 'ground_truth')
    elif a.action == 'calibrate':
        data = json.loads(a.input.read_text(encoding='utf-8'))
        try:
            report = calibrate_reports(**data, gates_cfg=gates.load(a.gates))
        except NoEligibleConfiguration as exc:
            atomic_json(a.out, {'status': 'failed', 'error': str(exc), 'split': 'dev', 'candidates': exc.candidates})
            raise
    else:
        report = calibrate_scores(**json.loads(a.input.read_text(encoding='utf-8')))
    atomic_json(a.out, report)
    print(a.out)


if __name__ == '__main__':
    main()
