"""Isolated NVlabs/FoundationPose model registration, never an implicit join.

Model and depth use metres inside the container; returned join T maps B's
similarity gauge into A's. All final joins still require join.py evidence checks.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np

from .contract import rigid_problem, similarity_problem, revision_path

UPSTREAM_COMMIT = 'a1b694b83e633c2cb6115b9063d940a687759392'
SCRIPTS = Path(__file__).resolve().parents[3] / 'scripts/foundationpose'
DEFAULT_IMAGE = 'scanforge-foundationpose:sm120'


def _command(config, args, *, work=None, name=None):
    # Deliberately Docker-only: an image is isolated and removable, including all
    # compiled CUDA extensions. No host Python/site-packages are changed.
    cmd = [config.get('docker', 'docker'), 'run', '--rm', '--pull=never', '--gpus', 'all',
           '--network=none', '--shm-size=4g']
    if name:
        cmd += ['--name', name]
    cmd += ['--mount', f'type=bind,source={SCRIPTS},target=/scanforge,readonly']
    if work:
        cmd += ['--mount', f'type=bind,source={Path(work).resolve()},target=/job']
    return cmd + [config.get('image', DEFAULT_IMAGE), 'python', '/scanforge/runner.py', *args]


def _run(config, args, work=None, timeout=120):
    name = 'scanforge-foundationpose-' + uuid.uuid4().hex
    try:
        return subprocess.run(_command(config, args, work=work, name=name), capture_output=True,
                              text=True, timeout=timeout, check=True)
    except subprocess.TimeoutExpired:
        try:
            subprocess.run([config.get('docker', 'docker'), 'rm', '-f', name], capture_output=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            pass
        raise


def probe_environment(config=None):
    """Probe actual sm_120 CUDA/raster kernels, imports, weights and model loading."""
    config = dict(config or {})
    try:
        p = _run(config, ['--probe'], timeout=float(config.get('probe_timeout_s', 180)))
        line = next(line for line in reversed(p.stdout.splitlines()) if line.startswith('SCANFORGE_PROBE='))
        report = json.loads(line.split('=', 1)[1])
        if report.get('ok') is not True or report.get('upstream_commit') != UPSTREAM_COMMIT:
            raise ValueError(report.get('reason', 'unexpected upstream revision'))
        image = subprocess.run([config.get('docker', 'docker'), 'image', 'inspect', '--format', '{{.Id}}',
                                config.get('image', DEFAULT_IMAGE)], capture_output=True, text=True, timeout=30, check=True)
        return {'ok': True, 'status': 'ok', 'environment': {**report, 'image_id': image.stdout.strip()}}
    except (OSError, ValueError, subprocess.SubprocessError, StopIteration) as exc:
        detail = getattr(exc, 'stderr', None) or str(exc) or 'probe emitted no structured result'
        if isinstance(detail, bytes):
            detail = detail.decode(errors='replace')
        return {'ok': False, 'status': 'not evaluated — environment blocked: ' + detail[-3000:].strip()}


def candidate_from_poses(native, frames, meters_per_unit_a, meters_per_unit_b, *,
                         min_frames=3, max_rotation_deg=5., max_translation_units=.02):
    """Convert independently registered A->camera poses to B->A similarities.

    The camera translation in B's rigid T_CO is in B units. It must be scaled
    along with coordinates before composing with the metric FoundationPose pose.
    """
    sa, sb = float(meters_per_unit_a), float(meters_per_unit_b)
    if not np.isfinite([sa, sb]).all() or min(sa, sb) <= 0:
        raise ValueError('positive measured component scales required')
    known = {f['id']: f for f in frames}
    if len(known) != len(frames):
        raise ValueError('duplicate source frame IDs')
    transforms, ids = [], []
    for row in native:
        fid = row['id']
        if fid not in known or fid in ids:
            raise ValueError('unexpected or duplicate FoundationPose frame ID')
        A = np.asarray(row['T_CO'], float).reshape(4, 4)
        B = np.asarray(known[fid]['T_CO'], float).reshape(4, 4).copy()
        if rigid_problem(A) or rigid_problem(B):
            raise ValueError('FoundationPose/source poses must be proper rigid transforms')
        B[:3, :] *= sb
        T = np.linalg.inv(A) @ B
        T[:3, :] /= sa
        if similarity_problem(T):
            raise ValueError('invalid converted FoundationPose similarity')
        transforms.append(T)
        ids.append(fid)
    if not transforms:
        raise ValueError('no registered frames')
    scale = sb/sa
    rotations = np.asarray([t[:3, :3]/scale for t in transforms])
    U, _, Vt = np.linalg.svd(rotations.mean(0))
    R = U @ np.diag([1., 1., np.linalg.det(U @ Vt)]) @ Vt
    t = np.median([v[:3, 3] for v in transforms], axis=0)
    angles = np.degrees(np.arccos(np.clip((np.trace(rotations @ R.T, axis1=1, axis2=2)-1)/2, -1, 1)))
    shifts = np.linalg.norm(np.asarray([v[:3, 3] for v in transforms])-t, axis=1)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = scale*R, t
    consistency = {'ok': len(ids) >= min_frames and float(angles.max()) <= max_rotation_deg and float(shifts.max()) <= max_translation_units,
                   'frames': len(ids), 'frame_ids': ids, 'max_rotation_deg': float(angles.max()),
                   'max_translation_units': float(shifts.max()),
                   'per_frame': [{'id': fid, 'rotation_deg': float(a), 'translation_units': float(s)} for fid, a, s in zip(ids, angles, shifts)]}
    return {'T': T.tolist(), 'consistency': consistency}


def register_model(mesh_path, frames, *, meters_per_unit_a, meters_per_unit_b, config=None):
    """mesh in A gauge + [{id,rgb,depth,mask,K,T_CO}] -> B->A and consistency.

    RGB/depth/mask must share an explicitly calibrated pixel grid; depth is
    registered z in metres. Each frame is registered independently (not tracked)
    so a self-consistent tracker drift cannot masquerade as repeated evidence.
    """
    import trimesh
    cfg = dict(config or {})
    mesh = trimesh.load(str(mesh_path), force='mesh', process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) < 4:
        raise ValueError('FoundationPose needs a mesh/TSDF surface, not sparse points')
    mesh = mesh.copy()
    mesh.apply_scale(float(meters_per_unit_a))
    with tempfile.TemporaryDirectory(prefix='scanforge-foundationpose-') as temp:
        root = Path(temp)
        mesh.export(root/'model.ply')
        rows = []
        for frame in frames:
            rgb, depth = np.asarray(frame['rgb']), np.asarray(frame['depth'], dtype=np.float32)
            mask = np.asarray(frame['mask'], bool)
            K = np.asarray(frame['K'], float).reshape(3, 3)
            if depth.ndim != 2 or mask.shape != depth.shape or rgb.shape != (*depth.shape, 3):
                raise ValueError('FoundationPose RGB/depth/mask must share the same calibrated grid')
            if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
                raise ValueError('invalid camera intrinsics')
            valid = mask & np.isfinite(depth) & (depth > 0)
            if valid.sum() < 20:
                continue
            name = f'frame_{int(frame["id"])}.npz'
            np.savez_compressed(root/name, rgb=rgb.astype(np.uint8), depth=np.where(valid, depth, 0), mask=valid, K=K)
            rows.append({'id': frame['id'], 'file': name, 'T_CO': np.asarray(frame['T_CO']).reshape(-1).tolist()})
        if len(rows) < 3:
            raise ValueError('at least three usable independent frames required')
        (root/'input.json').write_text(json.dumps({'frames': rows, 'iterations': int(cfg.get('iterations', 5)), 'upstream_commit': UPSTREAM_COMMIT}))
        try:
            process = _run(cfg, ['--job', '/job'], work=root, timeout=float(cfg.get('timeout_s', 900)))
        except subprocess.SubprocessError as exc:
            raise RuntimeError((getattr(exc, 'stderr', None) or str(exc))[-3000:]) from exc
        output = json.loads((root/'result.json').read_text())
        if output['upstream_commit'] != UPSTREAM_COMMIT:
            raise ValueError('unexpected FoundationPose upstream revision')
        result = candidate_from_poses(output['frames'], rows, meters_per_unit_a, meters_per_unit_b,
                                      max_translation_units=float(cfg.get('max_translation_units', .02)))
        result['upstream_commit'] = UPSTREAM_COMMIT
        result['runtime'] = output.get('runtime', {})
        result['log_tail'] = process.stdout[-1000:]
        return result


def mesh_from_tsdf(model):
    """Triangulate only supported TSDF ray hits, never unknown-space completion.

    CoarseModel exposes a ray scene rather than its internal extraction mesh.
    Stitching neighbouring hits supplies a model-based proposal surface; long
    edges across depth discontinuities are discarded. Independent join checks
    remain mandatory and retain the original observations as evidence.
    """
    import trimesh
    from ..coarse_model import unproject
    if model is None or model.scene is None:
        raise ValueError('no supported TSDF surface for FoundationPose')
    vertices, triangles, offset = [], [], 0
    for sample in model.samples[:8]:
        depth = model.render(sample)
        xyz = unproject(depth, sample.K, sample.T).reshape(-1, 3)
        h, w = depth.shape
        i = (np.arange(h-1)[:, None]*w + np.arange(w-1)).ravel()
        faces = np.concatenate([np.stack([i, i+w, i+1], -1), np.stack([i+1, i+w, i+w+1], -1)])
        good = np.all(depth.ravel()[faces] > 0, axis=1)
        edges = xyz[faces] - np.roll(xyz[faces], 1, axis=1)
        good &= np.max(np.linalg.norm(edges, axis=2), axis=1) < model.voxel*6
        vertices.append(xyz)
        triangles.append(faces[good]+offset)
        offset += len(xyz)
    if not triangles or not any(len(f) for f in triangles):
        raise ValueError('insufficient connected supported TSDF surface')
    mesh = trimesh.Trimesh(vertices=np.concatenate(vertices), faces=np.concatenate(triangles), process=False)
    mesh.remove_unreferenced_vertices()
    return mesh


def register_component(a, b, *, config=None):
    from ..coarse_model import interior
    comp = a['result'].component(a['component'])
    base = revision_path(a['job']/'poses', a['result'].backend['name'], a['result'].revision).parent
    mesh = (base/comp.geometry['file']).resolve() if comp.geometry else None
    if mesh is not None and not mesh.is_relative_to(base.resolve()):
        raise ValueError('mesh path escapes revision')
    frames = []
    for sample in b['samples'][:int((config or {}).get('max_frames', 8))]:
        image = cv2.imread(str(b['job']/f'images/f_{sample.id:06d}.jpg'))
        if image is None:
            continue
        # Both grids are registered to RGB. Remap via K, not an assumed resize.
        y, x = np.indices(sample.depth.shape)
        q = b['result'].K @ np.linalg.inv(sample.K) @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
        rgb = cv2.remap(image, (q[0]/q[2]).reshape(x.shape).astype(np.float32),
                        (q[1]/q[2]).reshape(y.shape).astype(np.float32), cv2.INTER_LINEAR)
        frames.append({'id': sample.id, 'rgb': cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), 'depth': sample.depth,
                       'mask': interior(sample, 2), 'K': sample.K, 'T_CO': sample.T})
    import trimesh
    candidate_mesh = trimesh.load(str(mesh), process=False) if mesh is not None else None
    if not isinstance(candidate_mesh, trimesh.Trimesh) or len(candidate_mesh.faces) < 4:
        # Sparse COLMAP geometry is not a CAD mesh. Use the supported per-component
        # TSDF, when available, rather than inventing faces across sparse points.
        candidate_mesh = mesh_from_tsdf(a['model'])
        with tempfile.TemporaryDirectory(prefix='scanforge-foundationpose-tsdf-') as temp:
            mesh = Path(temp)/'model.ply'
            candidate_mesh.export(mesh)
            return register_model(mesh, frames, meters_per_unit_a=a['scale']['meters_per_unit'],
                                  meters_per_unit_b=b['scale']['meters_per_unit'], config=config)
    return register_model(mesh, frames, meters_per_unit_a=a['scale']['meters_per_unit'],
                          meters_per_unit_b=b['scale']['meters_per_unit'], config=config)
