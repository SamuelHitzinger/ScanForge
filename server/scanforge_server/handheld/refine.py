"""On-demand 2DGS fixed-pose alternative surfaces; never a Phase 1 stage.

Validation is a revision-bound record, supplied explicitly or read from
poses/validation.json: {pose_revision, component, status:'validated', checks:{...}}.
Mask files accompany unchanged RGB. The isolated runner masks losses and depth
fusion, not RGB values. Backend readiness and data validation are separate gates.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import uuid
from pathlib import Path

import numpy as np
import cv2
import trimesh
from PIL import Image

from . import labels
from .evidence import evaluate_faces, load_measured, mesh_path
from .poses.contract import Points, frame_name, read_selected, resolve_selected, revision_path
from .provenance import atomic_json, mask_directory, sha256

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts/refine'
DEFAULT_IMAGE = 'scanforge-refine:sm120'


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _execute(cfg, args, *, work=None, timeout=120):
    """Docker-only isolation. A named container is removed even after a timeout."""
    name = 'scanforge-refine-' + uuid.uuid4().hex
    command = ['docker', 'run', '--rm', '--name', name, '--gpus', 'all', '--network', 'none',
               '-v', f'{SCRIPTS.resolve()}:/adapter:ro']
    if work is not None:
        command += ['-v', f'{Path(work).resolve()}:/work']
    command += [cfg.get('image', DEFAULT_IMAGE), 'python', '/adapter/runner.py', *args]
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=True)
    except subprocess.TimeoutExpired:
        try:
            subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            pass
        raise


def probe_environment(cfg=None):
    cfg = dict(cfg or {})
    try:
        if cfg.get('method', '2dgs') != '2dgs':
            raise ValueError('Only the 2DGS fixed-pose adapter is implemented; PGSR not evaluated')
        p = _execute(cfg, ['--probe'], timeout=float(cfg.get('probe_timeout_s', 60)))
        block = next(line.split('=', 1)[1] for line in p.stdout.splitlines() if line.startswith('SCANFORGE_PROBE='))
        result = json.loads(block)
        if not result.get('ok') or not result.get('fixed_poses') or not result.get('masked_loss'):
            raise ValueError('Probe did not certify fixed poses and masked losses')
        inspected = subprocess.run(['docker', 'image', 'inspect', '--format', '{{.Id}}', cfg.get('image', DEFAULT_IMAGE)],
                                   capture_output=True, text=True, check=True, timeout=20)
        result.update(image_id=inspected.stdout.strip(), runner_sha256=sha256(SCRIPTS / 'runner.py'))
        return {'ok': True, 'status': 'environment ready; surface quality not evaluated', 'environment': result}
    except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as exc:
        detail = getattr(exc, 'stderr', None) or getattr(exc, 'stdout', None) or str(exc)
        return {'ok': False, 'status': 'not evaluated — environment blocked: ' + str(detail)[-4000:]}


def prepare_input(job_dir, destination, *, validation=None):
    root, destination = Path(job_dir).resolve(), Path(destination).resolve()
    if not destination.is_relative_to(root) or destination.exists():
        raise ValueError('Refinement destination must be fresh and inside its job')
    selected, poses = read_selected(root / 'poses'), resolve_selected(root / 'poses')
    if validation is None and (root / 'poses/validation.json').exists():
        validation = _read(root / 'poses/validation.json')
    if (not isinstance(validation, dict) or validation.get('status') != 'validated'
            or not poses.revision or validation.get('pose_revision') != poses.revision
            or validation.get('component') != selected['component'] or not validation.get('checks')):
        raise ValueError('Fixed-pose refinement requires explicit validation of the selected pose revision/component')
    frames = poses.component_frames(selected['component'])
    if len(frames) < 2:
        raise ValueError('Refinement needs multiple validated views')
    masks = mask_directory(root)
    label_dir = masks / 'labels' if masks else root / 'hh/labels'
    inputs = {'poses/selected.json': sha256(root / 'poses/selected.json')}
    pose_path = revision_path(root / 'poses', selected['backend'], poses.revision)
    inputs[pose_path.relative_to(root).as_posix()] = sha256(pose_path)
    if (root / 'poses/validation.json').exists():
        inputs['poses/validation.json'] = sha256(root / 'poses/validation.json')
    width, height = poses.intrinsics['width'], poses.intrinsics['height']
    transform = np.eye(3)
    transform[:2, 2] = [(width - 1)/2 - poses.K[0, 2], (height - 1)/2 - poses.K[1, 2]]
    recenter = np.max(np.abs(transform - np.eye(3))) > 1e-7
    exported_poses = copy.deepcopy(poses)
    exported_poses.intrinsics['K'] = (transform @ poses.K).ravel().tolist()
    destination.mkdir(parents=True)
    for folder in ['images', 'originals', 'masks', 'sparse/0']:
        (destination / folder).mkdir(parents=True)
    for frame in frames:
        name = frame_name(frame.id)
        rgb, label = root / 'images' / name, label_dir / f'f_{frame.id:06d}.png'
        valid = labels.surface_validity(labels.load(label))
        with Image.open(rgb) as im:
            if im.size != (poses.intrinsics['width'], poses.intrinsics['height']) or valid.shape != (im.height, im.width):
                raise ValueError('Refinement RGB, masks and validated intrinsics must share one calibrated grid')
        if not valid.any():
            raise ValueError('Refinement selected frame has no surface-valid pixels')
        shutil.copyfile(rgb, destination / 'originals' / name)
        if recenter:
            # Warp original RGB geometrically; never paint excluded pixels. Masks
            # exclude borders and any bilinear footprint touching an invalid pixel.
            with Image.open(rgb) as im:
                colour = np.asarray(im.convert('RGB'))
            yy, xx = np.indices((height, width), dtype=np.float32)
            mx, my = xx - np.float32(transform[0, 2]), yy - np.float32(transform[1, 2])
            warped = cv2.remap(colour, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            valid = cv2.remap(valid.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT) >= 1 - 1e-7
            if not valid.any():
                raise ValueError('Calibrated recentering leaves no surface-valid pixels')
            Image.fromarray(warped).save(destination / 'images' / (Path(name).stem + '.png'))
        else:
            shutil.copyfile(rgb, destination / 'images' / name)
        Image.fromarray(valid.astype(np.uint8) * 255).save(destination / 'masks' / (name + '.png'))
        for p in (rgb, label):
            inputs[p.relative_to(root).as_posix()] = sha256(p)
    seed = None
    if (root / 'mesh.json').exists():
        source = mesh_path(root, _read(root / 'mesh.json'))
        measured = load_measured(source)
        side = _read(root / 'evidence/evidence.json')
        if (side.get('mesh_sha256') != sha256(source) or side.get('pose_revision') != poses.revision
                or side.get('component') != selected['component']):
            raise ValueError('Refinement seed evidence must match the validated pose revision/component')
        inputs['evidence/evidence.json'] = sha256(root / 'evidence/evidence.json')
        vertices = np.asarray(measured.vertices)
        if len(vertices) > 100000:
            vertices = vertices[np.linspace(0, len(vertices) - 1, 100000, dtype=int)]
        seed = Points(vertices.copy(), [[] for _ in vertices], np.full((len(vertices), 3), 128, np.uint8))
        inputs[source.relative_to(root).as_posix()] = sha256(source)
    exported_poses.to_colmap(selected['component'], destination / 'sparse/0')
    if recenter:
        path = destination / 'sparse/0/images.txt'
        text = path.read_text(encoding='utf-8')
        for frame in frames:
            name = frame_name(frame.id)
            text = text.replace(name, Path(name).stem + '.png')
        path.write_text(text, encoding='utf-8')
    if seed is not None:
        # COLMAP deliberately drops points with no observed feature tracks. Supply
        # an explicit geometry-only seed PLY instead of fabricating observations.
        header = ('ply\nformat ascii 1.0\n' + f'element vertex {len(seed.xyz)}\n' +
                  ''.join(f'property float {key}\n' for key in ('x', 'y', 'z', 'nx', 'ny', 'nz')) +
                  ''.join(f'property uchar {key}\n' for key in ('red', 'green', 'blue')) + 'end_header')
        data = np.c_[seed.xyz, np.zeros_like(seed.xyz), seed.rgb]
        np.savetxt(destination / 'sparse/0/points3D.ply', data, fmt=['%.12g']*6 + ['%d']*3,
                   header=header, comments='')
    manifest = {'method': '2dgs', 'fixed_poses': True, 'pose_revision': poses.revision,
                'component': selected['component'], 'validation': validation, 'intrinsics': exported_poses.intrinsics,
                'original_intrinsics': poses.intrinsics, 'image_transform': transform.tolist(),
                'seed_policy': 'measured mesh vertices, neutral initial colour; no synthetic feature tracks',
                'frames': [{'id': f.id, 'T_CO': f.T_CO.tolist()} for f in frames],
                'input_fingerprint': inputs, 'seed_points': len(seed.xyz) if seed else 0,
                'units': poses.component_units(selected['component']), 'automatic_promotion': False,
                'mask_semantics': 'surface validity; excluded pixels are unavailable, never empty-space evidence'}
    manifest['fixed_camera_hashes'] = {p.name: sha256(p) for p in (destination / 'sparse/0').iterdir() if p.is_file()}
    atomic_json(destination / 'manifest.json', manifest)
    return manifest


def run_refinement(job_dir, cfg=None, *, validation=None):
    root, cfg = Path(job_dir).resolve(), dict(cfg or {})
    parent = root / 'alternatives/refine'
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / uuid.uuid4().hex[:16]
    dest.mkdir()
    probe = probe_environment(cfg)
    atomic_json(dest / 'environment.json', probe)
    if not probe['ok']:
        atomic_json(dest / 'report.json', probe)
        return dest
    cfg['image'] = probe['environment']['image_id']
    try:
        manifest = prepare_input(root, dest / 'input', validation=validation)
        if not manifest['seed_points']:
            raise ValueError('Refinement requires a measured seed mesh in the selected model frame')
        p = _execute(cfg, ['--input', '/work/input', '--output', '/work/result',
                          '--iterations', str(int(cfg.get('iterations', 7000)))], work=dest,
                     timeout=float(cfg.get('run_timeout_s', 7200)))
        (dest / 'run.log').write_text(p.stdout + p.stderr, encoding='utf-8')
        for name, digest in manifest['fixed_camera_hashes'].items():
            if sha256(dest / 'input/sparse/0' / name) != digest:
                raise ValueError('Refinement changed fixed camera input')
        for name, digest in manifest['input_fingerprint'].items():
            if sha256(root / name) != digest:
                raise ValueError('Refinement source changed during run')
        poses = resolve_selected(root / 'poses')
        if poses.revision != manifest['pose_revision']:
            raise ValueError('Selected pose revision changed during refinement')
        candidate = load_measured(dest / 'result/mesh.ply')
        views = [{'id': f['id'], 'T_CO': f['T_CO'], 'K': manifest['intrinsics']['K'],
                  'validity': np.asarray(Image.open(dest / 'input/masks' / (frame_name(f['id']) + '.png'))) > 0}
                 for f in manifest['frames']]
        cloud = root / 'dense/fused.ply'
        points = trimesh.load(cloud, process=False).vertices if cloud.exists() else np.empty((0, 3))
        evidence = evaluate_faces(candidate, views, points)
        from .evidence import decode_labels
        candidate.face_attributes['evidence'] = decode_labels(evidence['labels'], len(candidate.faces))
        candidate.export(dest / 'model.ply', include_attributes=True)
        candidate.export(dest / 'model.glb')
        evidence.update(mesh_sha256=sha256(dest / 'model.ply'), pose_revision=poses.revision,
                        component=manifest['component'], units=manifest['units'])
        atomic_json(dest / 'evidence.json', evidence)
        atomic_json(dest / 'report.json', {'status': 'alternative evaluated', 'promoted': False,
                    'note': 'Fixed-pose alternative surface. Recomputed support is not a surface accuracy claim.',
                    'environment': probe, 'input': manifest, 'evidence': evidence,
                    'run_log_sha256': sha256(dest / 'run.log')})
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        if isinstance(exc, subprocess.SubprocessError):
            (dest / 'run.log').write_text(str(getattr(exc, 'stdout', '') or '') + '\n' +
                                          str(getattr(exc, 'stderr', '') or ''), encoding='utf-8')
        detail = str(getattr(exc, 'stderr', None) or str(exc))[-6000:]
        atomic_json(dest / 'report.json', {'ok': False, 'status': 'not evaluated — environment/data blocked: ' + detail,
                    'promoted': False, 'environment': probe})
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', nargs='?', type=Path)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--validation', type=Path)
    parser.add_argument('--iterations', type=int, default=7000)
    args = parser.parse_args()
    validation = _read(args.validation) if args.validation else None
    if args.probe:
        print(json.dumps(probe_environment(), indent=2))
    elif args.job and args.prepare:
        print(json.dumps(prepare_input(args.job, args.prepare, validation=validation), indent=2))
    elif args.job:
        print(run_refinement(args.job, {'iterations': args.iterations}, validation=validation))
    else:
        parser.error('job or --probe required')


if __name__ == '__main__':
    main()
