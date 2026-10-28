"""Versioned development-only calibration and one-shot held-out evaluation controls.

CLI: python -m scanforge_server.handheld.experiments.gates CONFIG
     {freeze-gates,freeze-identity,check-eval,revise} [--report REPORT] [--version N]
Gate snapshots include scene lists and geomcheck; identity has an independent version.
Hashes detect accidental edits, not adversarial rewriting of the entire audit directory.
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


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _payload(cfg, identity=False):
    if identity:
        return {'version': cfg['identity']['version'], 'config': cfg['identity']['config'],
                'dev': cfg['dev'], 'eval': cfg['eval'], 'real_test_set': cfg.get('real_test_set')}
    return {k: cfg[k] for k in ('version', 'thresholds', 'geomcheck', 'dev', 'eval')}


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
    for block, identity in ((cfg, False), (cfg['identity'], True)):
        freeze = block.get('freeze')
        if freeze and freeze['config_sha256'] != digest(_payload(cfg, identity)):
            raise ValueError('Frozen configuration modified: hash mismatch; create a new version')
    return cfg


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
    if not dev_run_report.get('complete'):
        raise ValueError('Development run must be complete (failed gates are allowed)')
    floors = dev_run_report['floor_proposals']
    for source, dest in (('retained_target_area', 'retained_target_area_floor'),
                         ('transition_registration', 'transition_registration_floor')):
        value = floors[source]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
            raise ValueError('Development floors must be positive fractions; rejecting everything fails')
        cfg['thresholds']['clutter'][dest] = value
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
    if (calibration_report.get('false_acceptances') != 0 or
            not 0 < calibration_report.get('retained', 0) <= 1 or
            not 0 < calibration_report.get('reacquired_share', 0) <= 1 or
            not calibration_report.get('candidates')):
        raise ValueError('Identity calibration must jointly demonstrate zero false acceptance and retention/re-acquisition')
    cfg['identity']['config'] = config_with(calibration_report['selected_config'])
    cfg['identity']['freeze'] = _freeze(cfg, calibration_report, True)
    return save(cfg, path)


def revise(path, *, version=None, identity_version=None, real_test_set=None):
    cfg = load(path)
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


def require_evaluation(path=DEFAULT_PATH):
    cfg = load(path)
    if not cfg.get('freeze'):
        raise ValueError('Gate thresholds must be frozen before evaluation')
    if not cfg['identity'].get('freeze'):
        raise ValueError('identity configuration must be frozen before evaluation')
    return cfg


def claim_evaluation(path, run_id, ledger_dir):
    """Exclusive claim BEFORE touching held-out scenes. Failures also consume the run.

    Keep ledger_dir persistent across runs. Resumption/retesting is deliberately not automatic.
    """
    cfg = require_evaluation(path)
    # A gate-only bump must not provide another look at the same identity holdout.
    key = digest({'identity': _payload(cfg, True)})
    ledger = Path(ledger_dir)
    ledger.mkdir(parents=True, exist_ok=True)
    target = ledger / f'{key}.json'
    try:
        with target.open('x', encoding='utf-8') as f:
            json.dump({'run_id': run_id, 'config_sha256': key,
                       'date': datetime.now(timezone.utc).isoformat()}, f)
    except FileExistsError as exc:
        raise ValueError('This frozen configuration has already claimed its one evaluation run') from exc
    return target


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
