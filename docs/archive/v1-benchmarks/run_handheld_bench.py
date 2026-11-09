"""Phase-0 handheld benchmark, with failures preserved as results.

python benchmarks/run_handheld_bench.py --quick --out C:/.../experiments/quick
python benchmarks/run_handheld_bench.py --split dev --blender BLENDER --out OUT
python benchmarks/run_handheld_bench.py --split eval --gates FROZEN.json --out OUT

Each configuration/backend gets a real handheld job and documented stage entry points.
Oracle masks are an immutable published mask revision. No GT poses reach the route.
Review requests are recorded, and the benchmark continues ONLY with already accepted
machine labels; this is an experiment, not automatic approval of a user scan.
The report records pass-2 rollback/skips, not an invented second estimate.
An eval run claims its held-out scene set once in the installation-wide ledger
(gates.ledger_dir); every held-out route then runs at most once inside that run.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scanforge_server.handheld import labels, synthetic
from scanforge_server.handheld.experiments import e1, e2, gates
from scanforge_server.handheld.identity import config_with
from scanforge_server.handheld.poses import contract, metrics as pose_metrics
from scanforge_server.handheld.provenance import (StageProvenance, atomic_json, code_version, mask_directory,
                                                  publish_masks, sha256)
from scanforge_server.jobs import JobStore, review_passes, stages_for, stage_func
from scanforge_server.pipeline.stages import Context

CONFIGURATIONS = e1.CONFIGURATIONS
SCENARIOS = Path(__file__).with_name('handheld_scenarios.json')
REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = Path('C:/Users/samue/ScanForgeServer/data/experiments')


def read(path, default=None):
    return json.loads(Path(path).read_text(encoding='utf-8')) if Path(path).exists() else default


def mapped_truth(gt_dir, camera, ids):
    """Synthetic GT uses a fixed, undistorted camera. Warp to the route's common K.

    This adapter deliberately refuses real/mirrored/distorted recordings; those require
    annotations transformed through the recording's spaces chain, never a guessed resize.
    """
    meta = read(gt_dir/'meta.json')
    if meta.get('mirrored') or not meta.get('generator'):
        raise ValueError('Ground-truth mapper requires unmirrored synthetic PINHOLE frames')
    native_K, K = np.asarray(meta['K']).reshape(3,3), np.asarray(camera['K']).reshape(3,3)
    M = K @ np.linalg.inv(native_K)
    truth = {}
    for fid in ids:
        raw = labels.load_instances(gt_dir/'labels'/f'f_{fid:06d}.png')
        truth[fid] = cv2.warpPerspective(raw, M, (camera['width'], camera['height']),
                                         flags=cv2.INTER_NEAREST, borderValue=labels.IGNORE)
    return truth


def publish_oracle(ctx, scene):
    table, cam = read(ctx.job_dir/'hh/frames.json'), read(ctx.job_dir/'hh/camera.json')
    ids = [f['id'] for f in table['frames'] if f.get('use', {}).get('track') or f.get('use', {}).get('pose')]
    truth = mapped_truth(scene/'gt', cam, ids)
    staging = ctx.job_dir/'oracle_staging'
    (staging/'labels').mkdir(parents=True)
    rows = []
    for fid, gt in truth.items():
        lab = labels.compose(gt == 1, np.isin(gt, [2, 4]), contact_band_px=0)
        lab[gt == labels.IGNORE] = labels.UNCERTAIN
        labels.save(staging/'labels'/f'f_{fid:06d}.png', lab)
        present = bool((lab == labels.OBJECT).any())
        rows.append({'id': fid, 'identity_status': 'tracking' if present else 'lost',
                     'tracklet_id': 'oracle_target' if present else None, 'scores': {},
                     'label_counts': labels.label_counts(lab)})
    report = {'status': 'ok', 'oracle': True, 'frames': rows,
              'identity_config': ctx.job['hh_identity_config'],
              'counts': dict(Counter(f['identity_status'] for f in rows))}
    atomic_json(staging/'report.json', report)
    (staging/'events.jsonl').write_text('', encoding='utf-8')
    provenance = {'inputs': {str(scene/'gt'/'meta.json'): sha256(scene/'gt'/'meta.json'),
                             **{str(scene/'gt/labels'/f'f_{i:06d}.png'): sha256(scene/'gt/labels'/f'f_{i:06d}.png') for i in ids}},
                  'config': {'oracle_masks': True}, 'model_revisions': {}, 'code_version': 'e1-oracle-v1'}
    revision = publish_masks(ctx.job_dir, staging, provenance)
    return revision


def _evaluation_plan(job_dir, scene, frozen_plan=None):
    """Freeze sampled evaluation ids AFTER budget selection, BEFORE masks or poses.

    Both the generator's original sets and deterministic budget subsets are recorded.
    All configs/backends must use the same subsets, even if later frames fail registration.
    """
    meta, table = read(scene/'gt/meta.json'), read(job_dir/'hh/frames.json')
    pose = {f['id'] for f in table['frames'] if f.get('use', {}).get('pose')}
    track = {f['id'] for f in table['frames'] if f.get('use', {}).get('track') or f.get('use', {}).get('pose')}
    plan = {'pose_eval_ids': [i for i in meta['eval_frames'] if i in pose],
            'mask_eval_ids': [i for i in meta['eval_frames'] if i in track],
            'calibration_frames': meta['calibration_frames'],
            'generator_eval_ids': meta['eval_frames'],
            'selection': 'ingest budget only; before any backend; fixed across configurations'}
    if not plan['pose_eval_ids'] or not plan['mask_eval_ids']:
        raise ValueError('Ingest selected no evaluation frames')
    if frozen_plan is not None and plan != frozen_plan:
        raise ValueError('Evaluation frame selection changed across configurations')
    atomic_json(job_dir/'experiment_evaluation_frames.json', plan)
    return plan


def read_predictions(directory, camera):
    """Pose masks are authoritative; remaining tracking masks share a scaled common K."""
    predictions = e2.load_masks(directory/'labels')
    for fid, lab in e2.load_masks(directory/'labels_track').items():
        if fid not in predictions:
            predictions[fid] = labels.resize_nearest(lab, (camera['width'], camera['height']))
    return predictions


def _measure(job_dir, scene, cfg, plan, row):
    meta = read(scene/'gt/meta.json')
    values = {'connectable': meta['connectable'], 'has_transitions': bool(meta.get('events'))}
    directory = mask_directory(job_dir)
    if directory and plan:
        try:
            predictions = read_predictions(directory, read(job_dir/'hh/camera.json'))
            truth = mapped_truth(scene/'gt', read(job_dir/'hh/camera.json'), plan['mask_eval_ids'])
            times = {f['id']: f['t'] for f in read(job_dir/'hh/frames.json')['frames']}
            row['e2'] = e2.evaluate(predictions, truth, eval_ids=plan['mask_eval_ids'],
                                    events=meta.get('events', []), times=times,
                                    retained_floor=cfg['thresholds']['clutter']['retained_target_area_floor'])
            s = row['e2']['summary']
            values.update(identity_switches=s['identity_switches'], distractor_leakage=s['distractor_leakage'],
                           retained_target_area=s['retained'], absent_false_positive_frames=s['false_positive_frames'])
        except Exception as exc:
            row['e2'] = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
    try:
        selected = read(job_dir/'poses/selected.json')
        result = contract.read_revision(job_dir/'poses', selected['backend'], selected['revision']) if selected else contract.read_revision(job_dir/'poses', row['backend'])
        values['registration_share'] = pose_metrics.registration_share(result, plan['pose_eval_ids'])
        if not any(f.valid for f in result.frames):
            values.update(wrong_joins=0, one_correct_component=False,
                           transition_registration=0. if meta.get('events') else None)
        pose_meta = {**meta, 'eval_frames': plan['pose_eval_ids']}
        s = cfg['thresholds']['synthetic']
        row['e1'] = e1.evaluate(result, pose_metrics.read_gt_poses(scene/'gt/poses.json'), pose_meta,
                               rotation_deg=s['rotation_deg'], translation_mm=s['translation_mm'],
                               loop_pairs=meta.get('loop_pairs'))
        pose = row['e1']['pose']['summary']
        transition = row['e1']['transitions']
        values.update(rotation_deg=pose['rot_deg']['median'] if pose['rot_deg'] else None,
                       translation_mm=pose['trans_mm']['median'] if pose['trans_mm'] else None,
                       registration_share=row['e1']['registration_share'],
                       one_correct_component=row['e1']['one_correct_component'],
                       wrong_joins=(transition['summary']['wrong_joins'] if
                                    transition['summary']['evaluable_events'] == transition['summary']['events'] else None) if transition else 0,
                       transition_registration=transition['summary']['transition_window_registration_share'] if transition else None)
        if 'e2' in row and row['e2']['status'] == 'evaluated':
            row['e2']['summary']['wrong_joins'] = values['wrong_joins']
        mesh = read(job_dir/'mesh.json')
        if mesh and mesh.get('textured'):
            if selected is None or selected['component'] != row['e1']['pose']['component']:
                raise ValueError('Mesh component differs from the pre-event calibration gauge; surface not evaluated')
            # Mesh stages preserve the selected pose gauge. Exports may rescale/reorient,
            # so never measure output/model.ply without inverting its export transform.
            row['surface_truth'], row['surface'] = e1.measure_surface(
                job_dir/mesh['textured'], scene/'gt', row['e1']['pose']['alignment'],
                distance_mm=s['hand_proxy_distance_mm'])
            values.update(fscore_1mm=row['surface']['gate_fscore_1mm'],
                           full_surface_fscore_1mm=row['surface']['full_surface']['fscore_1mm'],
                           hand_proxy_literal=row['surface']['hand_proxy']['literal_fraction'],
                           hand_proxy_off_surface=row['surface']['hand_proxy']['off_surface_fraction'])
    except Exception as exc:
        row.setdefault('e1', {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
                              'registration_share': values.get('registration_share')})
        if row['e1']['status'] == 'evaluated':
            row['surface_error'] = f'{type(exc).__name__}: {exc}'
    row['metrics'] = values


def backend_options(*, quick):
    return {'colmap_masked': {'timeout_s': 180},
            'bundlesdf': {'timeout_s': 180, 'probe_timeout_s': 45}} if quick else {}


def run_configuration(store, scene, scene_id, configuration, backend, cfg, *, frozen_plan=None, quick=False):
    meta = read(Path(scene)/'gt/meta.json') or {}
    if scene_id in cfg['eval'] or meta.get('split') == 'eval':
        # Whoever the caller is: held-out routes run only inside their claimed run, once
        # each, with the claimed frozen identity config and backends.
        gates.claim_heldout_route(cfg, scene_id, configuration, backend, store.root)
    # E1-E3 evaluate the classic route's pose back-ends, whatever new jobs default to.
    job = store.create(f'{scene_id}-{configuration}-{backend}', 'handheld', auto_confirm=True, hh_route='classic')
    # The effective config (defaults applied) is what runs, so it is what the job records.
    changes = {'pose_backend': backend, 'hh_identity_config': config_with(cfg['identity']['config']),
               'pose_config': backend_options(quick=quick), 'experiment': True}
    certificate = gates.identity_certificate(cfg)
    if certificate:  # Segmentation verifies it itself; a config's own label certifies nothing.
        changes['hh_identity_certificate'] = certificate
    job = store.update(job['id'], changes)
    root = store.dir(job['id'])
    shutil.copytree(scene/'recording', root/'bundle/recording')
    for directory in ('logs', 'stages'):
        (root/directory).mkdir(exist_ok=True)
    def update(changes):
        job.update(changes)
        return store.update(job['id'], changes)
    def progress(fraction, message):
        pass  # Native stage logs retain detailed progress; console is per-stage only.
    ctx = Context(root, job, threading.Event(), progress, update)
    row = {'scene': scene_id, 'configuration': configuration, 'backend': backend,
           'job_dir': str(root), 'stages': [], 'status': 'running', 'review_requests': [],
           'backend_options': job['pose_config']}
    plan, start = None, time.monotonic()
    active_stage = None
    try:
        for name, _, _ in stages_for(job):
            if name in ('review', 'review2'):
                if not review_passes(job, root, name):
                    row['review_requests'].append(name)
                continue
            if name == 'identity' and configuration in ('oracle', 'pass1'):
                continue
            print(f"{scene_id} {backend} {configuration}: {name}", flush=True)
            update({'stage': name, 'status': 'running'})
            stage_start = time.monotonic()
            active_stage = name
            if name == 'masks' and configuration == 'oracle':
                publish_oracle(ctx, scene)
            else:
                fn = stage_func(job, name)
                provenance = StageProvenance(ctx, name, fn)
                fn(ctx)
                provenance.publish()
            row['stages'].append({'name': name, 'seconds': time.monotonic()-stage_start, 'status': 'completed'})
            active_stage = None
            if name == 'ingest':
                plan = _evaluation_plan(root, scene, frozen_plan)
        row['status'] = 'needs_review' if row['review_requests'] else 'completed'
        row['route_completed'] = True
    except Exception as exc:
        if active_stage is not None:
            row['stages'].append({'name': active_stage, 'seconds': time.monotonic()-stage_start, 'status': 'failed'})
        row.update(status='failed', route_completed=False, failed_stage=job.get('stage'),
                   error=f'{type(exc).__name__}: {exc}')
        (root/'logs/experiment_error.log').write_text(traceback.format_exc(), encoding='utf-8')
        print(f"  FAILED {row['failed_stage']}: {row['error']}", flush=True)
    elapsed = time.monotonic()-start
    row['seconds'] = elapsed
    row['evaluation_plan'] = plan
    row['pass2_decision'] = read(root/'hh/geomcheck/report.json') if configuration == 'pass2' else None
    _measure(root, scene, cfg, plan, row)
    duration = read(scene/'recording/manifest.json')['stats']['duration_s']
    row['metrics']['processing_seconds_per_60s'] = elapsed*60/duration if row['route_completed'] and duration > 0 else None
    row['gates'] = gates.evaluate(row['metrics'], cfg)
    update({'status': row['status'], 'error': row.get('error'), 'warnings': ctx.warnings})
    atomic_json(root/'experiment.json', row)
    return row


def _scene(out, spec, catalog, *, quick, blender):
    destination = out/'scenes'/spec['id']
    settings = {'spec': spec, 'quick': quick, 'renderer': 'cpu' if quick else 'blender',
                'rgb_size': [320, 240] if quick else catalog['rgb_size'],
                'generator_sha256': sha256(Path(synthetic.__file__) if quick else Path(__file__).with_name('make_handheld_scene.py'))}
    if (destination/'recording/manifest.json').exists():
        if read(destination/'cache.json') != settings:
            raise ValueError('Cached render settings changed; use a fresh --out directory')
        return destination
    if quick:
        synthetic.make_scene(destination, synthetic.SceneSpec(scenario=spec['scenario'], split='dev',
                             variant=spec['variant'], seed=spec['seed'], fps=12., settle_s=.5,
                             upright_s=.5, scan_s=2., rgb_size=(320,240), depth_size=(64,48)))
    else:
        if not blender:
            raise ValueError('Uncached full scenes require --blender (or BLENDER on PATH)')
        raw = destination/'raw'
        raw.mkdir(parents=True, exist_ok=True)
        cmd = [str(blender), '--background', '--python', str(Path(__file__).with_name('make_handheld_scene.py')),
               '--', str(raw), spec['scenario'], '--variant', str(spec['variant']), '--frames', str(spec['frames']),
               '--seed', str(spec['seed']), '--size', 'x'.join(map(str,catalog['rgb_size'])),
               '--depth-size', 'x'.join(map(str,catalog['depth_size'])), '--engine', catalog['engine']]
        with (destination/'render.log').open('w', encoding='utf-8') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        synthetic.pack(raw, destination, seed=spec['seed'])
    atomic_json(destination/'cache.json', settings)
    return destination


def aggregate(results):
    names = sorted({key for r in results for key in r['gates']})
    table = {}
    for name in names:
        statuses = [r['gates'][name]['status'] for r in results]
        table[name] = {'status': 'failed' if 'failed' in statuses else
                       'pending real data' if 'pending real data' in statuses else 'passed',
                       'counts': dict(Counter(statuses))}
    return table


def backend_passes(results, backend):
    rows = [r for r in results if r['backend'] == backend and r['configuration'] != 'oracle']
    return bool(rows) and all(r['status'] == 'completed' and
                             all(g['status'] == 'passed' for g in r['gates'].values()) for r in rows)


def run_benchmark(out, *, split='dev', quick=False, gates_path=gates.DEFAULT_PATH,
                  scene_ids=None, limit=None, blender=None, backends=('colmap_masked', 'bundlesdf'),
                  identity_config=None):
    if split not in ('dev', 'eval'):
        raise ValueError('split must be dev or eval')
    if split == 'eval' and (quick or limit or scene_ids or identity_config is not None):
        raise ValueError('Evaluation cannot use quick mode, a subset or identity overrides')
    cfg = gates.require_evaluation(gates_path) if split == 'eval' else gates.load(gates_path)
    from scanforge_server.handheld.geomcheck import load_config
    if cfg['geomcheck'] != load_config():
        raise ValueError('Frozen geomcheck differs from runtime configuration; update/version the runtime config before evaluation')
    if identity_config is not None:
        cfg['identity']['config'] = config_with(identity_config)
        cfg['identity']['freeze'] = None
    effective = config_with(cfg['identity']['config'])
    out = Path(out).resolve()
    if out.is_relative_to(REPO):
        raise ValueError('Experiment outputs must stay outside the repository')
    catalog = read(SCENARIOS)
    specifications = {s['id']: s for s in catalog[split]}
    chosen = list(scene_ids or cfg[split])
    if any(i not in cfg[split] or i not in specifications for i in chosen):
        raise ValueError('Scene ids must belong to the declared split')
    if quick and scene_ids is None:
        chosen = [next(s['id'] for s in catalog['dev'] if s['scenario'] == name)
                  for name in ('turntable_hand', 'regrip')]
    if limit:
        chosen = chosen[:limit]
    if not chosen or not backends or any(b not in ('colmap_masked', 'bundlesdf') for b in backends):
        raise ValueError('Nonempty scenes and supported backends required')
    out.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    # One installation-wide ledger keyed by the held-out scene set (never the config path).
    if split == 'eval':
        gates.claim_evaluation(gates_path, run_id, output=out, backends=backends)
    report = {'schema_version': 1, 'run_id': run_id, 'split': split, 'kind': 'synthetic', 'quick': quick,
              'complete': False, 'scenes': chosen, 'gates_version': cfg['version'],
              'identity_version': cfg['identity']['version'], 'identity_config_sha256': gates.digest(effective),
              'identity_effective_config': effective, 'source_digest': code_version(),
              'backends': sorted(backends),
              'gates_sha256': gates.digest(cfg), 'config_snapshot': cfg, 'results': [],
              'floor_proposals': None,
              'notes': ['Neither backend passed is a valid result.',
                        'Quick CPU scenes are development smoke tests, not held-out evidence.',
                        'Retention/transition floors require an explicit development-run decision; never auto-tuned.',
                        'Marker references and measured scale await real recordings.']}
    store = JobStore(out/'jobs'/run_id)
    availability = {}
    for backend in backends:
        try:
            if backend == 'bundlesdf':
                from scanforge_server.handheld.poses.bundlesdf import probe_environment
                availability[backend] = probe_environment({'probe_timeout_s': 45})
            else:
                from scanforge_server.handheld.poses.colmap_masked import colmap_version
                availability[backend] = {'ok': True, 'version': colmap_version()}
        except Exception as exc:
            availability[backend] = {'ok': False, 'status': f'{type(exc).__name__}: {exc}'}
    report['backend_environment'] = availability
    for scene_id in chosen:
        plan, scene, render_error = None, None, None
        try:
            print(f'Rendering/reusing {scene_id}', flush=True)
            scene = _scene(out, specifications[scene_id], catalog, quick=quick, blender=blender)
        except Exception as exc:
            render_error = f'{type(exc).__name__}: {exc}'
        for backend in backends:
            for config in CONFIGURATIONS:
                if render_error or not availability[backend]['ok']:
                    row = {'scene': scene_id, 'configuration': config, 'backend': backend,
                           'status': 'failed' if render_error else 'not evaluated',
                           'backend_status': 'environment blocked' if not availability[backend]['ok'] else 'available',
                           'error': render_error or availability[backend].get('status'), 'metrics': {},
                           'gates': gates.evaluate({}, cfg)}
                else:
                    row = run_configuration(store, scene, scene_id, config, backend, cfg, frozen_plan=plan, quick=quick)
                    plan = plan or row['evaluation_plan']
                report['results'].append(row)
                report['gate_table'] = aggregate(report['results'])
                atomic_json(out/f'report-{run_id}.json', report)
    report['complete'] = True
    report['gate_table'] = aggregate(report['results'])
    report['backend_passed'] = {backend: backend_passes(report['results'], backend) for backend in backends}
    atomic_json(out/f'report-{run_id}.json', report)
    atomic_json(out/'latest.json', {'report': f'report-{run_id}.json'})
    print(json.dumps(report['gate_table'], indent=2), flush=True)
    print(f"Report: {out / ('report-'+run_id+'.json')}", flush=True)
    return report


def calibrate_identity(out, *, gates_path=gates.DEFAULT_PATH, configurations=None, blender=None,
                       backends=('colmap_masked', 'bundlesdf')):
    """Sequential real-route grid sweep on all DEV scenes; never freeze automatically."""
    cfg = gates.load(gates_path)
    if not cfg.get('freeze'):
        raise ValueError('Freeze gate thresholds from the first development run before the identity sweep')
    if cfg['identity'].get('freeze'):
        raise ValueError('Bump the identity version before recalibration')
    configurations = configurations if configurations is not None else e2.parameter_grid()
    def reruns():
        for config in configurations:
            report = run_benchmark(out, gates_path=gates_path, identity_config=config,
                                   blender=blender, backends=backends)
            yield {'config':config, 'report':report}
    try:
        calibration = e2.calibrate_reports(reruns(), gates_cfg=cfg, backends=backends,
                             run_id='identity-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    except e2.NoEligibleConfiguration as exc:
        # Every candidate and its rejection reasons stay auditable; nothing is frozen.
        atomic_json(Path(out)/'identity-calibration.json', {'status': 'failed', 'error': str(exc), 'split': 'dev',
                    'candidates': exc.candidates, 'evaluation': 'untouched: no identity freeze, no ledger claim'})
        raise
    atomic_json(Path(out)/'identity-calibration.json', calibration)
    return calibration


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--split', choices=['dev', 'eval'], default='dev')
    p.add_argument('--quick', action='store_true')
    p.add_argument('--gates', type=Path, default=gates.DEFAULT_PATH)
    p.add_argument('--scene', action='append')
    p.add_argument('--limit', type=int)
    p.add_argument('--blender', default=shutil.which('blender'))
    p.add_argument('--backend', action='append', choices=['colmap_masked', 'bundlesdf'])
    p.add_argument('--identity-config', type=Path, help='Development sweep overrides; forbidden for eval')
    p.add_argument('--calibrate-identity', action='store_true', help='Full DEV route reruns for a joint threshold/memory sweep')
    p.add_argument('--identity-grid', type=Path, help='JSON list of candidate config overrides (default: e2.parameter_grid)')
    a = p.parse_args(argv)
    if a.calibrate_identity:
        if a.quick or a.split != 'dev' or a.scene or a.limit or a.identity_config:
            p.error('Identity calibration requires full DEV runs without per-run overrides')
        calibrate_identity(a.out, gates_path=a.gates, configurations=read(a.identity_grid) if a.identity_grid else None,
                           blender=a.blender, backends=a.backend or ('colmap_masked', 'bundlesdf'))
        return
    run_benchmark(a.out, split=a.split, quick=a.quick, gates_path=a.gates, scene_ids=a.scene,
                  limit=a.limit, blender=a.blender, backends=a.backend or ('colmap_masked', 'bundlesdf'),
                  identity_config=read(a.identity_config) if a.identity_config else None)


if __name__ == '__main__':
    main()
