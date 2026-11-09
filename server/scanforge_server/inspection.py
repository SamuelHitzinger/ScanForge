"""Read-only, authenticated inspection of real pipeline artifacts.

The inspector never enqueues work or edits a benchmark. RGB-D playback uses one
selected pose revision/component and a pinned mask publication. It is a diagnostic
point cloud, not a fused mesh, a live SLAM estimate, or certified metric geometry.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse, JSONResponse

from .config import settings
from .handheld import adapter, labels, provenance, masks
from .handheld.poses import contract

router = APIRouter(prefix='/api/inspect')
_catalog_lock = threading.RLock()
_catalog_cache = None
_geometry_lock = threading.Lock()
REPORTS = {'capture': 'hh/ingest.json', 'camera': 'hh/camera.json',
           'geometry': 'hh/geomcheck/report.json', 'scale': 'scale.json', 'orientation': 'orient.json',
           'dense': 'dense/report.json', 'mesh': 'mesh.json', 'evidence': 'output/evidence.json',
           'export': 'output/report.json', 'coverage': 'coverage/report.json',
           'consistency': 'consistency/report.json', 'completion': 'completion/report.json'}


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


def inside(root, path):
    path = Path(path).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise HTTPException(404, 'Artifact is outside this scan')
    return path


def _scan_catalog():
    roots = [(settings.jobs_dir, 'scan')]
    # Explicit development-only allowlist: never discover/decode held-out scenes.
    base = settings.data / 'experiments/final-gates-20261029'
    roots += [(base / name / 'jobs', 'saved development · ' + name)
              for name in ('v4-dev-candidate-0', 'v4-dev-candidate-1')]
    out = {}
    for root, source in roots:
        for job in sorted(root.glob('*/job.json')):
            try:
                p = inside(settings.data, job.parent)
                data = read(inside(p, job), {})
                if not isinstance(data, dict):
                    continue
                ingested = inside(p, p / 'hh/frames.json').is_file()
            except (HTTPException, OSError):
                # A bad link or unreadable entry must not hide unrelated scans.
                continue
            if source == 'scan' and data.get('input_type') != 'handheld':
                continue
            if source != 'scan' and not ingested:
                continue
            key = hashlib.sha256(str(p).encode()).hexdigest()[:20]
            status = data.get('status')
            if source != 'scan' and status in ('running', 'queued'):
                status = 'stopped (saved)'
            out[key] = (p, dict(id=key, job_id=data.get('id', p.name), name=data.get('name', p.name),
                                  status=status, recorded_status=data.get('status'), source=source,
                                  ingested=ingested,
                                  reference=source != 'scan' and 'oracle' in str(data.get('name', '')).lower()))
    return out


def catalog(*, refresh=False):
    global _catalog_cache
    key, now = str(settings.data.resolve()), time.monotonic()
    with _catalog_lock:
        if refresh or _catalog_cache is None or _catalog_cache[0] != key or now >= _catalog_cache[1]:
            _catalog_cache = (key, now + 2., _scan_catalog())
        return _catalog_cache[2]


def run_path(run_id):
    entry = catalog().get(run_id)
    if entry is None:
        entry = catalog(refresh=True).get(run_id)
    if entry is None:
        raise HTTPException(404, 'No such inspection run')
    return entry


def signature(root):
    paths = ['hh/frames.json', 'hh/camera.json', 'hh/masks/current.json', 'poses/selected.json',
             'poses/selection_required.json', 'scale.json', 'hh/geomcheck/report.json', 'hh/seg/report.json']
    return hashlib.sha256(json.dumps([(p, (q.stat().st_mtime_ns, q.stat().st_size) if q.exists() else None)
                                      for p in paths for q in [inside(root, root / p)]]).encode()).hexdigest()[:20]


@lru_cache(maxsize=12)
def context(root_string, stamp):
    root = Path(root_string)
    table = read(inside(root, root / 'hh/frames.json'), {}).get('frames', [])
    mask = provenance.mask_directory(root)
    mask = inside(root, mask) if mask else root / 'hh/seg'
    label_root = mask / 'labels' if provenance.current_mask_revision(root) else root / 'hh/labels'
    report = read(inside(root, mask / 'report.json'), {})
    rows = {f['id']: f for f in report.get('frames', [])}
    selection, poses, error = None, None, None
    try:
        selection = contract.read_selected(root / 'poses')
        # Resolve exactly the selection we read, avoiding a second mutable-pointer read.
        if not selection.get('revision'):
            raise ValueError('Pose publication is not immutable yet')
        poses = contract.read_revision(root / 'poses', selection['backend'], selection['revision'])
        if (root / 'poses/selection_required.json').exists():
            error = 'Choose a reconstruction component in the scan page before accumulating geometry.'
            poses = None
    except (ValueError, OSError, KeyError) as exc:
        error = 'Selected object poses are not available yet.'
    return dict(root=root, frames=table, mask=mask, labels=inside(root, label_root), rows=rows, poses=poses,
                selection=selection, pose_error=error, view=stamp)


def get_context(run_id, view=None):
    root, summary = run_path(run_id)
    stamp = signature(root)
    if view and view != stamp:
        raise HTTPException(409, 'Pipeline artifacts changed. Refresh the inspection view.')
    return context(str(root), stamp), summary


def image_path(ctx, fid):
    root = ctx['root']
    for p in (adapter.working_image_path(root, fid), adapter.track_image_path(root, fid)):
        if inside(root, p).is_file():
            return p
    return None


def label_path(ctx, fid):
    return inside(ctx['root'], ctx.get('labels', ctx['mask'] / 'labels') / f'f_{fid:06d}.png')


def stage_list(ctx):
    from .jobs import stages_for
    job = read(ctx['root'] / 'job.json', {})
    active = [(name, label) for name, _, label in stages_for({'input_type':'handheld', **job})]
    if active: return active
    names = {p.stem for p in (ctx['root']/'stages').glob('*.json')}
    names.update(p.stem for p in (ctx['root']/'stages').glob('*.done'))
    if job.get('stage'): names.add(job['stage'])
    return [(name, 'Saved '+name) for name in sorted(names)]


def artifacts(ctx):
    root = ctx['root']
    paths = {**REPORTS, 'segmentation': str(ctx['mask'].relative_to(root) / 'report.json'),
             'events': str(ctx['mask'].relative_to(root) / 'events.jsonl'),
             'poses': 'poses/selected.json'}
    paths.update({'stage-' + name: 'stages/' + name + '.json' for name, _ in stage_list(ctx)})
    paths.update({name: 'output/' + name for name in
                  ('model.glb', 'model_evidence.glb', 'model.ply', 'model.stl', 'model_obj.zip')})
    return {name: p for name, rel in paths.items() if (p := inside(root, root / rel)).is_file()}


@router.get('/runs')
def runs():
    return [v[1] for v in catalog(refresh=True).values()]


@router.get('/runs/{run_id}')
def overview(run_id: str):
    ctx, summary = get_context(run_id)
    result, selection = ctx['poses'], ctx['selection']
    rows = []
    for f in ctx['frames']:
        fid = f['id']; status = ctx['rows'].get(fid, {})
        pose = result.frame(fid) if result else None
        rows.append(dict(id=fid, t=f.get('t', f.get('t_rgb')), use=f.get('use', {}),
                         identity=status.get('identity_status', 'pending'),
                         excluded=status.get('excluded', False), tracklet=status.get('tracklet_id'),
                         counts=status.get('working_label_counts', status.get('label_counts')),
                         pose_valid=bool(pose and pose.valid), component=pose.component if pose else None,
                         diagnostics=pose.diagnostics if pose else {},
                         image=image_path(ctx, fid) is not None, labels=label_path(ctx, fid).is_file(),
                         depth=inside(ctx['root'], ctx['root'] / 'hh/depth' / f'f_{fid:06d}.npz').is_file(),
                         transitions=f.get('transitions', [])))
    root = ctx['root']; files = artifacts(ctx)
    stages = []
    job = read(root / 'job.json', {})
    for name, title in stage_list(ctx):
        report = read(root / 'stages' / (name + '.json'), {})
        done = (root / 'stages' / (name + '.done')).exists()
        stages.append(dict(name=name, title=title, state='needs review' if job.get('stage') == name and job.get('status') in ('review', 'needs_review') else 'complete' if done else
                           summary.get('status', 'running') if job.get('stage') == name else
                           'artifact available' if 'stage-' + name in files else 'pending',
                           seconds=report.get('elapsed_s')))
    return dict(**summary, view=ctx['view'], frames=rows, selection=selection,
                components=[dict(id=c.id, frames=c.frames) for c in result.components] if result else [],
                stages=stages, artifacts=list(files), scale=read(root / 'scale.json'),
                pose_error=ctx['pose_error'],
                note='Recording is not ingested yet. This view will update when ingest publishes its frame table.'
                if not summary['ingested'] else
                'Saved development data predates the pending hand-pixel fixes. No held-out validation exists.'
                if summary['source'] != 'scan' else 'Diagnostic observations; real-device validation is pending.')


@router.get('/runs/{run_id}/artifact')
def artifact(run_id: str, name: str, view: str | None = None):
    ctx, _ = get_context(run_id, view)
    path = artifacts(ctx).get(name)
    if path is None:
        raise HTTPException(404, 'Artifact not available yet')
    return FileResponse(path, headers={'Cache-Control': 'no-store'})


@router.get('/runs/{run_id}/frames/{fid}/{kind}')
def frame_image(run_id: str, fid: int, kind: str, view: str | None = None):
    ctx, _ = get_context(run_id, view)
    if fid not in {f['id'] for f in ctx['frames']}:
        raise HTTPException(404, 'Frame not present')
    p = image_path(ctx, fid)
    cache_headers = {'Cache-Control': 'private, max-age=86400, immutable'} if view and provenance.current_mask_revision(ctx['root']) else {'Cache-Control': 'no-store'}
    if kind == 'rgb':
        if not p:
            raise HTTPException(404, 'RGB not available yet')
        return FileResponse(p, headers=cache_headers)
    if kind == 'depth':
        inside(ctx['root'], ctx['root'] / 'hh/depth' / f'f_{fid:06d}.npz')
        d = adapter.load_depth(ctx['root'], fid)
        if d is None:
            raise HTTPException(404, 'Depth not available')
        z = d['depth']; good = d['valid'] & np.isfinite(z) & (z > 0)
        # Fixed 0–1 m range across frames, avoiding misleading per-frame normalization.
        out = cv2.applyColorMap(np.clip(np.where(good, z, 0) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)[:, :, ::-1]
        out[~good] = 0
    elif kind in ('overlay', 'labels', 'object'):
        lp = label_path(ctx, fid)
        if not lp.is_file():
            raise HTTPException(404, 'Segmentation not available yet')
        lab = labels.load(lp)
        if kind == 'labels':
            palette = np.array([[18, 23, 30], [40, 220, 90], [230, 50, 50], [250, 210, 40]], np.uint8)
            out = palette[lab]
        else:
            if not p:
                raise HTTPException(404, 'RGB not available yet')
            rgb = np.array(Image.open(p).convert('RGB').resize((lab.shape[1], lab.shape[0])))
            if kind == 'object':
                out = rgb.copy(); out[lab != labels.OBJECT] = 20
            else:
                out = labels.overlay(rgb, lab)
    else:
        raise HTTPException(404, 'Unknown image kind')
    im = Image.fromarray(out); im.thumbnail((960, 720))
    png = kind in ('labels', 'depth')
    buf = io.BytesIO(); im.save(buf, format='PNG' if png else 'JPEG', **({} if png else {'quality': 88}))
    return Response(buf.getvalue(), media_type='image/png' if png else 'image/jpeg', headers=cache_headers)


def observation_points(depth, label, rgb, T, meters_per_unit, limit):
    if meters_per_unit is None or not np.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError('An explicit positive depth-to-pose scale is required')
    z = depth['depth']; h, w = z.shape
    lab = labels.resize_conservative(label, (w, h))
    good = (lab == labels.OBJECT) & depth['valid'].astype(bool) & np.isfinite(z) & (z > 0)
    if 'conf' in depth:
        good &= depth['conf'] > 0
    y, x = np.nonzero(good)
    take = np.linspace(0, len(x) - 1, min(len(x), limit), dtype=int)
    x, y = x[take], y[take]
    rays = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(depth['K']).T
    camera = rays * z[y, x, None] / meters_per_unit
    T = np.asarray(T).reshape(4, 4)
    xyz = (camera - T[:3, 3]) @ T[:3, :3]
    colour = cv2.resize(np.asarray(rgb, np.uint8), (w, h), interpolation=cv2.INTER_AREA)[y, x]
    return xyz, colour


def diagnostic_scale(ctx, component):
    result, root, sel = ctx['poses'], ctx['root'], ctx['selection']
    if result.component_units(component) == 'm':
        return 1., 'Backend metre gauge; sensor calibration is not certified.'
    scale = read(root / 'scale.json', {})
    if scale.get('pose_revision') == result.revision and scale.get('component') == component:
        estimate = scale.get('meters_per_unit') or (scale.get('uncalibrated_estimate') or {}).get('meters_per_unit')
        if estimate and np.isfinite(estimate) and estimate > 0:
            return estimate, 'Depth fitted to this pose revision; provisional, not certified metric scale.'
    # Fit directly from this revision's sparse geometry and accepted depth pixels.
    # This only serves the inspector and never writes/applies export calibration.
    from .handheld.scale import _points, _samples, fit_depth_scale
    try:
        folder = inside(root, contract.revision_path(root / 'poses', sel['backend'], sel['revision']).parent)
        points, tracks = _points(folder, result, component)
        # The scale stage's sampler uses actual sparse observations, a nearest-z
        # buffer, object interior support and sensor-depth discontinuity filters.
        # No viewer-specific ratio estimator or mutable calibration is written.
        inside(root, root / 'hh/camera.json')
        for pose in result.component_frames(component):
            inside(root, root / 'hh/depth' / f'f_{pose.id:06d}.npz')
            label_path(ctx, pose.id)
        samples = _samples(SimpleNamespace(job_dir=root, cancel=threading.Event()), result, component, points, tracks)
        fit = fit_depth_scale(np.concatenate(list(samples.values()))) if samples else None
    except (ValueError, OSError, KeyError):
        return None, 'Depth-to-pose scale unavailable; accumulation is withheld.'
    if fit is None:
        return None, 'Insufficient matched sparse/depth evidence for accumulation.'
    factor = fit['meters_per_unit']
    if not np.isfinite(factor) or factor <= 0:
        return None, 'Invalid depth-to-pose scale.'
    return factor, 'Inspector-only fit using the scale-stage sampler; provisional model units, not certified metric scale.'


@lru_cache(maxsize=4)
def geometry_data(root_string, stamp, component):
    ctx = context(root_string, stamp)
    result = ctx['poses']
    empty = dict(points=[], frames=[], reason=ctx['pose_error'] or 'No object poses available.', scale_note=None)
    if not result:
        return empty
    ids = {c.id for c in result.components}
    if component not in ids:
        raise HTTPException(404, 'Unknown pose component')
    factor, note = diagnostic_scale(ctx, component)
    if factor is None:
        return dict(empty, reason=note)
    data, frames = [], []
    limit = min(600, max(1, 100000 // max(1, len(ctx['frames']))))
    for index, frame in enumerate(ctx['frames']):
        fid = frame['id']; pose = result.frame(fid); row = ctx['rows'].get(fid, {})
        camera = None
        if pose and pose.valid and pose.component == component:
            camera = dict(centre=(-pose.R.T @ pose.t).tolist(), axes=pose.R.T.reshape(-1).tolist())
            if masks.reconstruction_usable(row):
                lp, ip = label_path(ctx, fid), image_path(ctx, fid)
                inside(ctx['root'], ctx['root'] / 'hh/depth' / f'f_{fid:06d}.npz')
                depth = adapter.load_depth(ctx['root'], fid)
                if depth is not None and lp.is_file() and ip:
                    xyz, rgb = observation_points(depth, labels.load(lp), np.array(Image.open(ip).convert('RGB')),
                                                  pose.T_CO, factor, limit)
                    data.extend(np.column_stack([xyz.round(6), rgb, np.full(len(xyz), index)]).tolist())
        frames.append(dict(id=fid, end=len(data), camera=camera))
    return dict(points=data, frames=frames, reason=None if data else 'No accepted object depth samples.',
                meters_per_pose_unit=factor, scale_note=note,
                note='Diagnostic accumulation of raw object-labelled RGB-D samples using final saved poses. '
                     'Dense reconstruction applies additional boundary/source-support filtering. '
                     'No surface fusion, hidden-surface completion, or claim of live online reconstruction.')


@router.get('/runs/{run_id}/geometry')
def geometry(run_id: str, view: str | None = None, component: int | None = None):
    ctx, _ = get_context(run_id, view)
    component = component if component is not None else (ctx['selection'] or {}).get('component', 0)
    # Check the cache under a lock so simultaneous requests do not prepare the
    # same expensive component twice. This is CPU-only diagnostic work.
    with _geometry_lock:
        result = geometry_data(str(ctx['root']), ctx['view'], component)
    if signature(ctx['root']) != ctx['view']:
        raise HTTPException(409, 'Pipeline artifacts changed during geometry preparation. Refresh the view.')
    # Avoid FastAPI walking 100k nested point rows through jsonable_encoder.
    return JSONResponse(result, headers={'Cache-Control': 'no-store'})
