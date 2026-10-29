"""Versioned development-only calibration and one-shot held-out evaluation controls.

CLI: python -m scanforge_server.handheld.experiments.gates CONFIG
     {freeze-gates,freeze-identity,check-eval,revise} [--report REPORT] [--version N]
Gate snapshots include scene lists and geomcheck; identity has an independent version.
Hashes detect accidental edits, not adversarial rewriting of the entire audit directory.

Order (plan §6): gates, then identity (calibrated under those frozen gates), then one
held-out look. The evaluation ledger is one directory per server installation
(SCANFORGE_HOME/data/experiments/evaluation-ledger), never beside a config copy, and is
keyed by the held-out split and scene set. A held-out scene is claimed at most once,
whatever the gates/identity version, config file location or output directory; another
look needs new, untouched held-out scenes.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from ..identity import config_with
from ..provenance import atomic_json

DEFAULT_PATH = Path(__file__).with_name('gates.json')
# Calibration reports from any other selection rule (e.g. before leakage, floor, backend
# and rerun checks existed) cannot be frozen. v3: identity safety in every clip decides
# eligibility; the frozen retention/transition floors rank (clips meeting them first).
# v4: calibration judges only what identity causes: wrong joins only beyond the same
# scene's oracle-mask control, unknown (E1-inconclusive) verdicts reported, a pose refusal
# on a declared ambiguous clip is a correct abstention (e2.calibrate_reports). The
# evaluation gates below are unchanged.
SELECTION_POLICY = 'e2-full-route-v4'
# Identity-calibration constraints frozen WITH the gates, i.e. declared before the reruns.
# Older stored configs without the block take these documented defaults at use time;
# freeze_gates writes them explicitly so a frozen config never depends on code defaults.
CALIBRATION_DEFAULTS = {
    # Occluder (hand / passing object) pixels labelled OBJECT, as a fraction of target area,
    # allowed in EVERY development clip. The same 0.5 % budget plan §6 sets for distractor
    # leakage (which itself comes from thresholds.clutter.distractor_leakage). A calibration
    # constraint, not an extra gate.
    'occluder_leakage': .005,
}
_FLOORS = ('retained_target_area_floor', 'transition_registration_floor')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _payload(cfg, identity=False):
    if identity:
        return {'version': cfg['identity']['version'], 'config': cfg['identity']['config'],
                'dev': cfg['dev'], 'eval': cfg['eval'], 'real_test_set': cfg.get('real_test_set')}
    payload = {k: cfg[k] for k in ('version', 'thresholds', 'geomcheck', 'dev', 'eval')}
    if 'calibration' in cfg:  # Absent from older stored configs, whose hashes stay valid.
        payload['calibration'] = cfg['calibration']
    return payload


def calibration_limits(cfg):
    """Pixel-leakage limits for identity calibration, taken only from the gate config."""
    extra = {**CALIBRATION_DEFAULTS, **cfg.get('calibration', {})}
    return {'distractor_leakage': cfg['thresholds']['clutter']['distractor_leakage'],
            'occluder_leakage': extra['occluder_leakage']}


def measurement_payload(cfg):
    """The part of a gate config that can change what a development route measures.

    The retention/transition floors and the calibration limits only judge evidence (and
    calibration recomputes re-acquisition under the frozen floor), so they are excluded.
    """
    payload = copy.deepcopy({k: cfg[k] for k in ('version', 'thresholds', 'geomcheck', 'dev', 'eval')})
    for key in _FLOORS:
        payload['thresholds']['clutter'].pop(key, None)
    return payload


def _validate(cfg):
    if cfg.get('schema_version') != 1 or type(cfg.get('version')) is not int or cfg['version'] < 1:
        raise ValueError('Invalid gates schema/version')
    for split in ('dev', 'eval'):
        ids = cfg[split]
        if not ids or any(not isinstance(s, str) or not s for s in ids) or len(set(ids)) != len(ids):
            raise ValueError('Scene lists must contain unique nonempty ids')
    if set(cfg['dev']) & set(cfg['eval']):
        raise ValueError('Development and evaluation scenes overlap')
    if type(cfg['identity']['version']) is not int or cfg['identity']['version'] < 1:
        raise ValueError('Invalid identity version')
    config_with(cfg['identity']['config'])
    for group in cfg['thresholds'].values():
        for key, value in group.items():
            if value is None and key.endswith('_floor'):
                continue
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid gate threshold {key}')
    limits = cfg.get('calibration', {})
    if (not isinstance(limits, dict) or set(limits) - set(CALIBRATION_DEFAULTS) or
            not all(_fraction(v) for v in limits.values())):
        raise ValueError('Invalid identity-calibration constraints')
    for block, identity in ((cfg, False), (cfg['identity'], True)):
        freeze = block.get('freeze')
        if freeze and freeze['config_sha256'] != digest(_payload(cfg, identity)):
            raise ValueError('Frozen configuration modified: hash mismatch; create a new version')
    return cfg


def _fraction(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float)) and
            math.isfinite(value) and 0 <= value <= 1)


def _history(path):
    return Path(path).parent / (Path(path).stem + '.history')


def load(path=DEFAULT_PATH):
    cfg = _validate(json.loads(Path(path).read_text(encoding='utf-8')))
    for identity, name in ((False, 'gates'), (True, 'identity')):
        block = cfg['identity'] if identity else cfg
        archive = _history(path) / f'{name}-v{block["version"]}.json'
        if archive.exists():
            old = json.loads(archive.read_text(encoding='utf-8'))
            if old != {'payload': _payload(cfg, identity), 'freeze': block.get('freeze')}:
                raise ValueError(f'Frozen {name} version modified; bump the version')
    return cfg


def save(cfg, path=DEFAULT_PATH):
    path = Path(path)
    _validate(cfg)
    if path.exists():
        old = load(path)
        for identity, name in ((False, 'gates'), (True, 'identity')):
            previous, current = (old['identity'], cfg['identity']) if identity else (old, cfg)
            if current['version'] < previous['version']:
                raise ValueError(f'{name} version cannot decrease')
            if previous.get('freeze') and current['version'] == previous['version']:
                if (_payload(old, identity) != _payload(cfg, identity) or
                        previous['freeze'] != current.get('freeze')):
                    raise ValueError(f'Frozen {name} changes require a new version')
    for identity, name in ((False, 'gates'), (True, 'identity')):
        block = cfg['identity'] if identity else cfg
        archive = _history(path) / f'{name}-v{block["version"]}.json'
        record = {'payload': _payload(cfg, identity), 'freeze': block.get('freeze')}
        if archive.exists() and json.loads(archive.read_text(encoding='utf-8')) != record:
            raise ValueError(f'Frozen {name} version already exists')
        if block.get('freeze'):
            atomic_json(archive, record)
    atomic_json(path, cfg)
    return cfg


def _development(report, cfg):
    if (report.get('split') != 'dev' or report.get('kind') != 'synthetic' or
            report.get('quick', False) or not report.get('run_id') or
            set(report.get('scenes', [])) != set(cfg['dev'])):
        raise ValueError('Freeze requires a full synthetic development report, never quick/evaluation/real data')


def _freeze(cfg, report, identity=False):
    return {'config_sha256': digest(_payload(cfg, identity)), 'report_sha256': digest(report),
            'run_id': report['run_id'], 'date': datetime.now(timezone.utc).isoformat(),
            'source': 'synthetic development'}


def freeze_gates(dev_run_report, path=DEFAULT_PATH):
    cfg = load(path)
    _development(dev_run_report, cfg)
    if cfg.get('freeze'):
        raise ValueError('Gates already frozen; bump version before changing them')
    if cfg['identity'].get('freeze'):
        raise ValueError('Identity is frozen; gates are frozen before identity calibration, never after')
    if not dev_run_report.get('complete'):
        raise ValueError('Development run must be complete (failed gates are allowed)')
    floors = dev_run_report['floor_proposals']
    for source, dest in (('retained_target_area', 'retained_target_area_floor'),
                         ('transition_registration', 'transition_registration_floor')):
        value = floors[source]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
            raise ValueError('Development floors must be positive fractions; rejecting everything fails')
        cfg['thresholds']['clutter'][dest] = value
    cfg['calibration'] = {**CALIBRATION_DEFAULTS, **cfg.get('calibration', {})}
    cfg['freeze'] = _freeze(cfg, dev_run_report)
    return save(cfg, path)


def freeze_identity(calibration_report, path=DEFAULT_PATH):
    cfg = load(path)
    _development(calibration_report, cfg)
    if not cfg.get('freeze'):
        raise ValueError('Gate thresholds must be frozen before identity calibration')
    if cfg['identity'].get('freeze'):
        raise ValueError('Identity already frozen; bump version before recalibration')
    if calibration_report.get('calibration_method') != 'full_route_reruns':
        raise ValueError('Identity freeze requires full-route development reruns, not scalar score probes')
    if (calibration_report.get('selection_policy') != SELECTION_POLICY or
            calibration_report.get('gates_sha256') != cfg['freeze']['config_sha256']):
        raise ValueError(f'Identity calibration must use the {SELECTION_POLICY} selection over '
                         'candidates measured under these frozen gates')
    limits, frozen = calibration_report.get('pixel_leakage_limits'), calibration_limits(cfg)
    if (not isinstance(limits, dict) or set(limits) != set(frozen) or
            not all(_fraction(limits[k]) and limits[k] <= frozen[k] for k in frozen)):
        raise ValueError('Calibration leakage limits must be recorded and no looser than the frozen gates')
    backends = calibration_report.get('backends')
    if not calibration_report.get('source_digest') or not backends or not isinstance(backends, list):
        raise ValueError('Identity calibration must record its source digest and backend set')
    if (calibration_report.get('false_acceptances') != 0 or
            not 0 < calibration_report.get('retained', 0) <= 1 or
            not 0 < calibration_report.get('reacquired_share', 0) <= 1 or
            not calibration_report.get('candidates')):
        raise ValueError('Identity calibration must jointly demonstrate zero false acceptance and retention/re-acquisition')
    cfg['identity']['config'] = config_with(calibration_report['selected_config'])
    # Evaluation is bound to what was calibrated: these gates, this source and these backends.
    cfg['identity']['freeze'] = {**_freeze(cfg, calibration_report, True),
                                 'gates_sha256': cfg['freeze']['config_sha256'],
                                 'source_digest': calibration_report['source_digest'],
                                 'backends': sorted(set(backends)), 'pixel_leakage_limits': limits}
    return save(cfg, path)


def revise(path, *, version=None, identity_version=None, real_test_set=None):
    cfg = load(path)
    if version is not None and cfg['identity'].get('freeze') and identity_version is None:
        raise ValueError('A gate revision invalidates the identity calibration (plan §6: gates, then '
                         'identity); bump the identity version too and recalibrate')
    for name, new in (('gates', version), ('identity', identity_version)):
        if new is None:
            continue
        block = cfg if name == 'gates' else cfg['identity']
        if type(new) is not int or new <= block['version']:
            raise ValueError('New version must increase')
        block.update(version=new, freeze=None)
    if real_test_set is not None:
        if identity_version is None or real_test_set == cfg.get('real_test_set'):
            raise ValueError('Real retuning requires a new identity version and untouched real test set')
        cfg['real_test_set'] = real_test_set
    return save(cfg, path)


def identity_certificate(cfg):
    """The identity-freeze record {payload, freeze} (as archived) certifying cfg, or None."""
    freeze = cfg['identity'].get('freeze')
    return {'payload': _payload(cfg, True), 'freeze': freeze} if freeze else None


def require_evaluation(path=DEFAULT_PATH):
    cfg = load(path)
    if not cfg.get('freeze'):
        raise ValueError('Gate thresholds must be frozen before evaluation')
    identity = cfg['identity'].get('freeze')
    if not identity:
        raise ValueError('identity configuration must be frozen before evaluation')
    if identity.get('gates_sha256') != cfg['freeze']['config_sha256']:
        raise ValueError('Identity freeze is not bound to these frozen gates (other gates, or a freeze record '
                         'that predates the binding); recalibrate under a new identity version')
    return cfg


def ledger_dir():
    """One persistent ledger per server installation, never beside a configuration copy."""
    from ...config import Settings
    return Settings().data / 'experiments' / 'evaluation-ledger'


def _claims():
    ledger = ledger_dir()
    return [json.loads(p.read_text(encoding='utf-8')) for p in sorted(ledger.glob('*.json'))] if ledger.is_dir() else []


def _claim_key(split, scenes):
    return digest({'split': split, 'scenes': sorted(scenes)})


def claim_evaluation(path, run_id, *, output, backends):
    """Exclusive claim BEFORE touching held-out scenes. Failures also consume the run.

    The claim covers the whole held-out scene set and binds the gate and identity freezes,
    the effective identity config, the source digest, the backends and the run's output
    directory. Resumption/retesting is deliberately not automatic.
    """
    cfg = require_evaluation(path)
    identity = cfg['identity']
    effective = config_with(identity['config'])
    if effective != identity['config']:
        raise ValueError('Identity defaults changed since the freeze, so the frozen config no longer '
                         'describes what would run; recalibrate under a new identity version')
    from ..provenance import code_version
    source = code_version()
    if source != identity['freeze'].get('source_digest'):
        raise ValueError('Source changed since identity calibration; evaluate the calibrated code or recalibrate')
    if sorted(set(backends)) != identity['freeze'].get('backends'):
        raise ValueError('Evaluation must run exactly the backends the identity was calibrated on')
    split, scenes = 'eval', sorted(cfg['eval'])
    ledger = ledger_dir()
    legacy = Path(path).resolve().parent / 'evaluation-ledger'
    if legacy != ledger.resolve() and legacy.is_dir() and any(legacy.glob('*.json')):
        raise ValueError('An earlier per-config evaluation ledger beside this configuration already '
                         'claimed its held-out set')
    message = ('These held-out scenes already claimed their one evaluation run ({}); '
               'another look needs a new untouched scene list')
    for claim in _claims():
        if claim.get('split') == split and set(claim.get('scenes', ())) & set(scenes):
            raise ValueError(message.format(claim.get('run_id')))
    record = {'split': split, 'scenes': scenes, 'run_id': run_id, 'output': str(Path(output).resolve()),
              'backends': sorted(set(backends)), 'gates_path': str(Path(path).resolve()),
              'gates_version': cfg['version'], 'gates_sha256': cfg['freeze']['config_sha256'],
              'identity_version': identity['version'], 'identity_sha256': identity['freeze']['config_sha256'],
              'identity_config_sha256': digest(effective), 'source_digest': source,
              'date': datetime.now(timezone.utc).isoformat()}
    ledger.mkdir(parents=True, exist_ok=True)
    target = ledger / f'{_claim_key(split, scenes)}.json'
    try:
        with target.open('x', encoding='utf-8') as f:
            json.dump(record, f)
    except FileExistsError as exc:
        raise ValueError(message.format('same scene set')) from exc
    return target


def evaluation_claim(cfg, scene, *, split='eval'):
    """The ledger claim that authorised touching `scene`, under exactly these freezes."""
    for claim in _claims():
        if claim.get('split') == split and scene in claim.get('scenes', ()):
            if (claim.get('gates_sha256') != (cfg.get('freeze') or {}).get('config_sha256') or
                    claim.get('identity_sha256') != (cfg['identity'].get('freeze') or {}).get('config_sha256')):
                raise ValueError('Held-out scene was claimed under other frozen gates or identity; '
                                 'its results cannot be extended or re-scored under this configuration')
            return claim
    raise ValueError('Held-out scene has no evaluation claim; only the claimed benchmark run may touch it')


def claim_heldout_route(cfg, scene, configuration, backend, job_root):
    """Once-only marker for one held-out route of the claimed run, taken before it starts."""
    claim = evaluation_claim(cfg, scene)
    if digest(config_with(cfg['identity']['config'])) != claim['identity_config_sha256']:
        raise ValueError('Held-out routes must run the claimed frozen identity config')
    if backend not in claim['backends']:
        raise ValueError('Held-out routes are limited to the calibrated backends')
    if not Path(job_root).resolve().is_relative_to(claim['output']):
        raise ValueError('Held-out routes must write inside the claimed run output')
    routes = ledger_dir() / (_claim_key(claim['split'], claim['scenes']) + '.routes')
    routes.mkdir(parents=True, exist_ok=True)
    try:
        with (routes / f'{scene}--{configuration}--{backend}.json').open('x', encoding='utf-8') as f:
            json.dump({'run_id': claim['run_id'], 'job_root': str(Path(job_root).resolve()),
                       'date': datetime.now(timezone.utc).isoformat()}, f)
    except FileExistsError as exc:
        raise ValueError('This held-out route was already measured under the claim; failures also count') from exc


def evaluate(metrics, cfg=None, *, real=False):
    """Missing synthetic evidence fails; missing real recordings are pending real data.

    Apply separately to every clip/config/backend. Never average away a wrong join.
    """
    cfg = cfg or load()
    t = cfg['thresholds']
    rows = {}
    def gate(name, key, limit, lower=False, real_gate=False, provisional=False):
        value = metrics.get(key)
        missing = value is None or (isinstance(value, (int, float)) and not math.isfinite(value))
        if real_gate and not real:
            status, reason = 'pending real data', 'No real recording supplied'
        elif limit is None:
            status, reason = 'failed', 'Development floor not frozen'
        elif missing:
            status, reason = 'failed', 'Required evidence unavailable'
        else:
            status = 'passed' if (value >= limit if lower else value <= limit) else 'failed'
            reason = None
        rows[name] = {'status': status, 'value': value, 'limit': limit,
                      'comparison': '>=' if lower else '<=', 'reason': reason,
                      'provisional': provisional}
    s, r, c = t['synthetic'], t['real'], t['clutter']
    if not real:
        gate('synthetic_rotation', 'rotation_deg', s['rotation_deg'])
        gate('synthetic_translation', 'translation_mm', s['translation_mm'])
        gate('synthetic_surface', 'fscore_1mm', s['fscore_1mm'], True)
        gate('hand_proxy_off_surface', 'hand_proxy_off_surface', s['hand_proxy_fraction'])
    gate('real_registration', 'registration_share', r['registration_share'], True, True)
    gate('real_reference_rotation', 'rotation_deg', r['rotation_deg'], real_gate=True)
    gate('real_reference_translation', 'translation_mm', r['translation_mm'], real_gate=True)
    gate('real_reference_visibility', 'reference_share', r['reference_share'], True, True)
    gate('real_scale', 'dimension_relative_error', r['dimension_relative_error'], real_gate=True)
    if real and metrics.get('scale_status') == 'unscaled':
        rows['real_scale'].update(status='passed', reason='Ships explicitly unscaled; no metric-scale claim')
    gate('clutter_identity', 'identity_switches', 0)
    gate('clutter_wrong_joins', 'wrong_joins', 0)
    gate('clutter_distractor', 'distractor_leakage', c['distractor_leakage'])
    gate('clutter_absent_target', 'absent_false_positive_frames', 0)
    gate('clutter_retention', 'retained_target_area', c['retained_target_area_floor'], True)
    gate('clutter_transitions', 'transition_registration', c['transition_registration_floor'], True)
    gate('clutter_connectable_component', 'one_correct_component', 1, True)
    if metrics.get('connectable') is False:
        rows['clutter_connectable_component'].update(status='passed', reason='Deliberately ambiguous: splitting allowed; wrong joins still gated')
    if metrics.get('has_transitions') is False:
        rows['clutter_transitions'].update(status='passed', reason='No transition in this clip')
    gate('processing_time', 'processing_seconds_per_60s', t['processing']['seconds_per_60s'], provisional=True)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('action', choices=['freeze-gates', 'freeze-identity', 'check-eval', 'revise'])
    p.add_argument('--report', type=Path)
    p.add_argument('--version', type=int)
    p.add_argument('--identity-version', type=int)
    a = p.parse_args(argv)
    if a.action.startswith('freeze-'):
        if not a.report:
            p.error('--report is required')
        report = json.loads(a.report.read_text(encoding='utf-8'))
        (freeze_gates if a.action == 'freeze-gates' else freeze_identity)(report, a.config)
    elif a.action == 'revise':
        revise(a.config, version=a.version, identity_version=a.identity_version)
    else:
        require_evaluation(a.config)
    print(a.config)


if __name__ == '__main__':
    main()
