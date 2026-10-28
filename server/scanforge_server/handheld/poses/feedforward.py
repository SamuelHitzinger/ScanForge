"""Opt-in recovery adapters for MapAnything, VGGT and MASt3R-SLAM.

These publish PoseResult candidates without selecting them. A hash-bound baseline
failure record (or explicit force) is mandatory. Learned metric output remains
provisional: calibrated export scale still requires handheld.scale.

MapAnything lacks an object-mask input. Its runner therefore uses a conservative
all-valid rectangular crop per frame, with translated intrinsics and unchanged
RGB values. No hand/background/uncertain pixels enter the model; original files
and masks are retained. This can discard useful object pixels and is reported.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import adapter, labels
from ..provenance import atomic_json, mask_directory, sha256
from .contract import Component, FramePose, PoseResult, backend_block, write_revision

BACKENDS = ('mapanything', 'vggt', 'mast3r_slam')
VERSIONS = {'mapanything': '3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9',
            'vggt': 'a288dd0f14786c93483e45524328726ab7b1b4ce',
            'mast3r_slam': 'e6f4e3d474fad0e11f561482012be864ba8c3f17'}
SCRIPTS = Path(__file__).resolve().parents[3] / 'scripts/feedforward'
DEFAULT_IMAGE = 'scanforge-feedforward:sm120'


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _inside(root, path):
    path = (root / path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Recovery artifact escapes job')
    return path


def _input_state(root):
    paths = [root / 'hh/camera.json', root / 'hh/frames.json', root / 'hh/masks/current.json',
             root / 'poses/selected.json']
    masks = mask_directory(root)
    paths += list((masks / 'labels' if masks else root / 'hh/labels').glob('*.png'))
    status_root = masks if masks else root / 'hh/seg'
    paths += [status_root / 'report.json', status_root / 'events.jsonl']
    return {p.relative_to(root).as_posix(): sha256(p) for p in paths if p.is_file()}


def _failed(report, threshold):
    if report.get('status') in ('registration_failed', 'failed'):
        return True
    registered, total = report.get('registered'), report.get('total')
    if isinstance(registered, (int, float)) and isinstance(total, (int, float)):
        return np.isfinite(registered) and np.isfinite(total) and 0 <= registered < total and registered / total < threshold
    coverage = report.get('registration_coverage')
    return isinstance(coverage, (int, float)) and np.isfinite(coverage) and 0 <= coverage < threshold


def record_failure(job_dir, backend, report_path, *, reason, coverage_threshold=.9):
    root = Path(job_dir).resolve()
    if backend not in ('colmap_masked', 'bundlesdf') or not str(reason).strip() or not 0 < coverage_threshold <= 1:
        raise ValueError('Baseline failure needs backend, reason and a coverage threshold in (0,1]')
    source = _inside(root, report_path)
    report = _read(source)
    if not _failed(report, coverage_threshold):
        raise ValueError('Supplied report does not document a baseline failure')
    record = {'backend': backend, 'reason': reason, 'report': source.relative_to(root).as_posix(),
              'report_sha256': sha256(source), 'coverage_threshold': coverage_threshold,
              'input_fingerprint': _input_state(root), 'forced': False}
    dest = root / 'poses/failures' / (uuid.uuid4().hex[:16] + '.json')
    atomic_json(dest, record)
    return dest


def require_recovery(job_dir, *, force=False):
    root = Path(job_dir).resolve()
    if force:
        return {'forced': True, 'reason': 'explicit caller override; candidate still requires validation'}
    for path in sorted((root / 'poses/failures').glob('*.json'), reverse=True):
        try:
            record = _read(path)
            report = _inside(root, record['report'])
            if (record.get('backend') in ('colmap_masked', 'bundlesdf') and record.get('reason')
                    and record['report_sha256'] == sha256(report)
                    and record['input_fingerprint'] == _input_state(root)
                    and _failed(_read(report), record['coverage_threshold'])):
                return record
        except (OSError, KeyError, TypeError, ValueError):
            continue
    raise ValueError('Feed-forward recovery requires a current documented baseline failure record, or explicit force')


def valid_rectangle(valid):
    """Largest all-true rectangle, O(HW), bounds [x0,y0,x1,y1] (exclusive end)."""
    h, w = valid.shape
    heights, best, area = np.zeros(w, int), None, 0
    for y in range(h):
        heights = np.where(valid[y], heights + 1, 0)
        stack = []
        for x in range(w + 1):
            current = int(heights[x]) if x < w else 0
            start = x
            while stack and stack[-1][1] > current:
                start, height = stack.pop()
                candidate = height * (x - start)
                if candidate > area:
                    area, best = candidate, [start, y + 1 - height, x, y + 1]
            if not stack or stack[-1][1] < current:
                stack.append((start, current))
    if best is None:
        raise ValueError('No surface-valid crop for learned recovery')
    return best


def prepare_input(job_dir, destination, *, backend, force=False):
    root, dest = Path(job_dir).resolve(), Path(destination).resolve()
    if backend not in BACKENDS:
        raise ValueError('Unknown feed-forward backend')
    gate = require_recovery(root, force=force)
    if dest.exists() or not dest.is_relative_to(root):
        raise ValueError('Feed-forward destination must be fresh and inside its job')
    camera = {k: adapter.camera(root)[k] for k in ('width', 'height', 'K', 'model')}
    PoseResult(backend_block(backend, VERSIONS[backend], {}), 'model', 'unknown', camera).validate()
    frames = adapter.load_frame_table(root)['frames']
    masks = mask_directory(root)
    label_dir, status_path = (masks / 'labels', masks / 'report.json') if masks else (root / 'hh/labels', root / 'hh/seg/report.json')
    statuses = {int(f['id']): f for f in _read(status_path)['frames']}
    event_path = (masks if masks else root / 'hh/seg') / 'events.jsonl'
    events = [json.loads(line) for line in event_path.read_text().splitlines() if line.strip()] if event_path.exists() else []
    transitions = []
    for event in events:
        if event.get('type') in ('regrip', 'setdown', 'exit', 'occlusion'):
            span = event.get('frame_range', [event.get('frame_id'), event.get('frame_id')])
            if len(span) != 2 or any(not isinstance(i, int) for i in span) or span[1] < span[0]:
                raise ValueError('Recovery transition requires a valid frame range')
            transitions.append(span)
    dest.mkdir(parents=True)
    for folder in ('images', 'masks', 'depth'):
        (dest / folder).mkdir()
    components, records, excluded = [], [], {}
    previous, previous_t, previous_tracklet = None, None, None
    fingerprints = _input_state(root)
    fingerprints[status_path.relative_to(root).as_posix()] = sha256(status_path)
    if event_path.exists():
        fingerprints[event_path.relative_to(root).as_posix()] = sha256(event_path)
    for frame in sorted(frames, key=lambda f: f['id']):
        fid = int(frame['id'])
        status = statuses.get(fid, {})
        usable = getattr(labels, 'reconstruction_usable', lambda f: f.get('identity_status') == 'tracking')
        if not usable(status) or status.get('excluded'):
            excluded[str(fid)] = 'identity not tracking'
            previous = None
            continue
        if not frame.get('use', {}).get('pose'):
            continue
        if any(lo <= fid <= hi for lo, hi in transitions):
            excluded[str(fid)] = 'unverified transition'
            previous = None
            continue
        rgb, lab = root / f'images/f_{fid:06d}.jpg', label_dir / f'f_{fid:06d}.png'
        valid = labels.surface_validity(labels.load(lab))
        if valid.shape != (camera['height'], camera['width']):
            raise ValueError('Recovery mask does not match calibrated camera')
        with Image.open(rgb) as im:
            if im.size != (camera['width'], camera['height']):
                raise ValueError('Recovery image does not match calibrated camera')
        if not valid.any():
            excluded[str(fid)] = 'no surface-valid pixels'
            previous = None
            continue
        crop = valid_rectangle(valid)
        tracklet, t = status.get('tracklet_id'), float(frame.get('t', fid))
        if (previous is None or tracklet != previous_tracklet or t - previous_t > .5
                or any(previous < lo <= fid for lo, hi in transitions)):
            components.append({'id': len(components), 'frame_ids': [], 'tracklet_id': tracklet})
        components[-1]['frame_ids'].append(fid)
        shutil.copyfile(rgb, dest / 'images' / rgb.name)
        Image.fromarray(valid.astype(np.uint8) * 255).save(dest / 'masks' / lab.name)
        rec = {'id': fid, 'component': components[-1]['id'], 'crop_xyxy': crop,
               'retained_valid_fraction': ((crop[2] - crop[0]) * (crop[3] - crop[1])) / int(valid.sum())}
        for path in (rgb, lab):
            fingerprints[path.relative_to(root).as_posix()] = sha256(path)
        depth = adapter.load_depth(root, fid) if frame.get('depth') is not None else None
        if depth is not None:
            z, good = np.asarray(depth['depth']), np.asarray(depth['valid'], bool)
            Kd, K = np.asarray(depth['K']).reshape(3, 3), np.asarray(camera['K']).reshape(3, 3)
            yy, xx = np.indices(valid.shape)
            q = Kd @ np.linalg.inv(K) @ np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
            mx, my = [(q[i] / q[2]).reshape(valid.shape).astype(np.float32) for i in (0, 1)]
            z = np.where(good & np.isfinite(z) & (z > 0), z, 0).astype(np.float32)
            registered = cv2.remap(z, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            registered[~valid] = 0
            np.save(dest / 'depth' / f'f_{fid:06d}.npy', registered, allow_pickle=False)
            rec['depth_z'] = f'depth/f_{fid:06d}.npy'
            dp = root / f'hh/depth/f_{fid:06d}.npz'
            fingerprints[dp.relative_to(root).as_posix()] = sha256(dp)
        records.append(rec)
        previous, previous_t, previous_tracklet = fid, t, tracklet
    if not any(len(c['frame_ids']) >= 2 for c in components):
        raise ValueError('No recovery component contains multiple usable frames')
    manifest = {'backend': backend, 'intrinsics': camera, 'components': components, 'frames': records,
                'frame_ids': [f['id'] for f in frames], 'excluded': excluded, 'gate': gate,
                'input_fingerprint': fingerprints, 'automatic_selection': False,
                'mask_policy': 'largest all-surface-valid rectangle; original RGB retained; crop changes intrinsics only',
                'note': 'Unverified transitions and tracklets are separate components; no joins inferred.'}
    atomic_json(dest / 'manifest.json', manifest)
    return manifest


def _execute(backend, cfg, args, *, work=None, timeout=60):
    name = 'scanforge-feedforward-' + uuid.uuid4().hex
    command = ['docker', 'run', '--rm', '--name', name, '--gpus', 'all',
               '-v', f'{SCRIPTS.resolve()}:/adapter:ro']
    if work is not None:
        command += ['-v', f'{Path(work).resolve()}:/work']
    if cfg.get('cache'):
        command += ['-v', f'{Path(cfg["cache"]).resolve()}:/cache', '-e', 'HF_HOME=/cache', '-e', 'TORCH_HOME=/cache/torch']
    command += ['-e', 'HF_HUB_DISABLE_XET=1']
    command += [cfg.get('image', DEFAULT_IMAGE), 'python', '/adapter/runner.py', '--backend', backend, *args]
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=True)
    except subprocess.TimeoutExpired:
        try:
            subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            pass
        raise


def probe_environment(backend='mapanything', cfg=None):
    if backend not in BACKENDS:
        raise ValueError('Unknown feed-forward backend')
    cfg = dict(cfg or {})
    try:
        p = _execute(backend, cfg, ['--probe'], timeout=float(cfg.get('probe_timeout_s', 60)))
        data = json.loads(next(line.split('=', 1)[1] for line in p.stdout.splitlines() if line.startswith('SCANFORGE_PROBE=')))
        if not data.get('ok'):
            raise ValueError(data.get('reason', 'probe failed'))
        inspected = subprocess.run(['docker', 'image', 'inspect', '--format', '{{.Id}}', cfg.get('image', DEFAULT_IMAGE)],
                                   capture_output=True, text=True, check=True, timeout=20)
        data.update(image_id=inspected.stdout.strip(), runner_sha256=sha256(SCRIPTS / 'runner.py'))
        return {'ok': True, 'status': 'environment ready; model execution still required', 'environment': data}
    except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as exc:
        detail = getattr(exc, 'stderr', None) or getattr(exc, 'stdout', None) or str(exc)
        return {'ok': False, 'backend': backend, 'status': 'not evaluated — environment blocked: ' + str(detail)[-4000:]}


def convert_output(manifest, output, *, config=None):
    """Canonical bridge format: frame_ids + OpenCV camera_to_world matrices.

    The bridge reports the original common camera: image cropping changes K,
    never the camera axes/extrinsics. Unknown IDs, duplicate IDs, nonrigid matrices,
    uncalibrated camera changes and undocumented units are rejected.
    """
    backend = manifest['backend']
    if backend not in BACKENDS:
        raise ValueError('Unknown feed-forward backend')
    camera = output['intrinsics']
    if camera != manifest['intrinsics']:
        raise ValueError('Recovery intrinsics must map back to the original calibrated camera')
    ids, matrices = output['frame_ids'], output['camera_to_world']
    if len(ids) != len(set(ids)) or len(ids) != len(matrices):
        raise ValueError('Duplicate/missing recovery frame poses')
    component_of = {fid: c['id'] for c in manifest['components'] for fid in c['frame_ids']}
    if any(fid not in component_of for fid in ids):
        raise ValueError('Recovery output references excluded or unknown frames')
    units = output.get('units')
    if units not in ('m', 'model') or (backend != 'mapanything' and units != 'model'):
        raise ValueError('Unsupported recovery scale claim')
    status = 'metric' if units == 'm' else 'similarity'
    by_id = dict(zip(ids, matrices))
    frames = []
    for fid in manifest['frame_ids']:
        if fid not in by_id:
            frames.append(FramePose(fid, diagnostics={'reason': 'not returned by recovery backend'}))
            continue
        T = np.linalg.inv(np.asarray(by_id[fid], float).reshape(4, 4))
        frames.append(FramePose(fid, component_of[fid], True, T,
                    {'role': 'initialization/recovery candidate', 'export_calibration': 'required',
                     'pose_validation': 'required', 'crop_policy': manifest.get('mask_policy')}))
    components = [Component(c['id'], sum(f.valid and f.component == c['id'] for f in frames), units=units,
                    scale={'status': status, 'provisional_meters_per_unit': 1. if units == 'm' else None,
                           'uncertainty': None}, diagnostics={'joins': 'none; unverified components kept separate'})
                  for c in manifest['components']]
    result = PoseResult(backend_block(backend, output.get('version', VERSIONS[backend]), config or {}),
                        units, status, camera, components, frames)
    result.validate(expected_frame_ids=manifest['frame_ids'])
    return result


def run_feedforward(job_dir, backend='mapanything', cfg=None, *, force=False):
    root, cfg = Path(job_dir).resolve(), dict(cfg or {})
    gate = require_recovery(root, force=force)
    work = root / 'alternatives/feedforward' / uuid.uuid4().hex[:16]
    work.mkdir(parents=True)
    probe = probe_environment(backend, cfg)
    atomic_json(work / 'environment.json', probe)
    if not probe['ok']:
        atomic_json(work / 'report.json', {**probe, 'gate': gate})
        return None
    cfg['image'] = probe['environment']['image_id']
    try:
        manifest = prepare_input(root, work / 'input', backend=backend, force=force)
        p = _execute(backend, cfg, ['--input', '/work/input', '--output', '/work/output.json'],
                     work=work, timeout=float(cfg.get('run_timeout_s', 1800)))
        (work / 'run.log').write_text(p.stdout + p.stderr, encoding='utf-8')
        for path, digest in manifest['input_fingerprint'].items():
            if sha256(root / path) != digest:
                raise ValueError('Recovery inputs changed during inference')
        output = _read(work / 'output.json')
        result = convert_output(manifest, output, config={**cfg, 'gate': gate})
        path = write_revision(result, root / 'poses', input_fingerprint=manifest['input_fingerprint'],
                    model_revisions={backend: VERSIONS[backend], 'checkpoint': output.get('checkpoint', 'external-bridge')},
                    code_version=sha256(Path(__file__)), artifacts={'recovery_input.json': work / 'input/manifest.json',
                    'native_output.json': work / 'output.json', 'environment.json': work / 'environment.json', 'run.log': work / 'run.log'})
        atomic_json(work / 'report.json', {'status': 'recovery candidate published', 'selected': False,
                    'poses': path.relative_to(root).as_posix(), 'revision': result.revision, 'gate': gate,
                    'note': 'Pose validation and §8 calibration are required before measurement/export claims.'})
        return result
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        if isinstance(exc, subprocess.SubprocessError):
            (work / 'run.log').write_text(str(getattr(exc, 'stdout', '') or '') + '\n' +
                                         str(getattr(exc, 'stderr', '') or ''), encoding='utf-8')
        detail = getattr(exc, 'stderr', None) or str(exc)
        atomic_json(work / 'report.json', {'ok': False, 'status': 'not evaluated — environment/data blocked: ' + str(detail)[-6000:], 'gate': gate})
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path, nargs='?')
    parser.add_argument('--backend', choices=BACKENDS, default='mapanything')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--failure-report', type=Path)
    parser.add_argument('--failed-backend', choices=['colmap_masked', 'bundlesdf'])
    parser.add_argument('--reason')
    args = parser.parse_args()
    cfg = {'cache': str(args.cache)} if args.cache else {}
    if args.probe:
        print(json.dumps(probe_environment(args.backend, cfg), indent=2))
    elif args.job and args.failure_report:
        print(record_failure(args.job, args.failed_backend, args.failure_report, reason=args.reason or ''))
    elif args.job:
        result = run_feedforward(args.job, args.backend, cfg, force=args.force)
        print(result.revision if result else 'not evaluated; see alternatives/feedforward/*/report.json')
    else:
        parser.error('job or --probe required')


if __name__ == '__main__':
    main()
