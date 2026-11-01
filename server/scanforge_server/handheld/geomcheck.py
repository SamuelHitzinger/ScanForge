"""Handheld stage 4b: one conservative correction and pose re-estimation cycle.

The provisional scale is fold-local and never an export scale. E is frozen before
re-estimating poses; missing candidate evidence fails those pixels instead of
shrinking E. Pass-1 revisions remain immutable and selection is restored on error.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from .labels import BACKGROUND, OBJECT, OCCLUDER, UNCERTAIN, resize_nearest
from .provenance import atomic_json, current_mask_revision, mask_directory, tracked


DEFAULTS = {
    'version': 1, 'block_size': 8, 'guard_s': .2,
    'erode_px': 2, 'silhouette_dilation_px': 2, 'voxel_m': .003,
    'max_grid_resolution': 96, 'truncation_voxels': 4.,
    'min_views': 3, 'min_surface_views': 2, 'min_free_views': 2, 'max_views': 48,
    'view_angle_deg': 3., 'view_translation_m': .01, 'min_interior_pixels': 20,
    'depth_sigma_at_30cm_m': .001, 'sigma_multiplier': 3.,
    'pose_sigma_default_units': .002, 'pose_rotation_sigma_default_rad': .005,
    'max_timing_motion_m': .01,
    'scale_min_samples': 40, 'scale_min_frames': 3, 'scale_max_relative_uncertainty': .15,
    'scale_noise_floor_relative': .002, 'scale_max_points': 100000,
    'epsilon': .005, 'delta': .03, 'min_evaluable_pixels': 100,
    'min_evaluable_frame_share': .25, 'min_evaluable_pixel_share': .1,
    'retained_area_floor': .85, 'registration_coverage_floor': .9,
    'large_change_fraction': .15,
}


def load_config():
    path = Path(__file__).parent / 'experiments/gates.json'
    overrides = json.loads(path.read_text(encoding='utf-8')).get('geomcheck', {}) if path.exists() else {}
    cfg = {**DEFAULTS, **overrides}
    if not isinstance(cfg['version'], (str, int)):
        raise ValueError('geomcheck config requires a version')
    for k, default in DEFAULTS.items():
        if k != 'version' and (not isinstance(cfg[k], (int, float)) or not np.isfinite(cfg[k]) or cfg[k] < 0):
            raise ValueError(f'invalid geomcheck threshold: {k}')
    for k in ('block_size', 'erode_px', 'silhouette_dilation_px', 'max_grid_resolution', 'min_views',
              'min_surface_views', 'min_free_views', 'max_views', 'scale_min_frames',
              'scale_max_points', 'min_interior_pixels', 'scale_min_samples', 'min_evaluable_pixels'):
        if isinstance(cfg[k], bool) or int(cfg[k]) != cfg[k]:
            raise ValueError(f'{k} must be an integer')
        cfg[k] = int(cfg[k])
    if not (1 <= cfg['max_views'] <= 64 and cfg['block_size'] > 0 and cfg['voxel_m'] > 0
            and cfg['min_free_views'] > 0 and cfg['min_views'] >= 2 and cfg['min_surface_views'] >= 2):
        raise ValueError('invalid TSDF support/cap configuration')
    return cfg


@dataclass
class Verdict:
    labels: np.ndarray
    agree: np.ndarray
    contradict: np.ndarray
    unknown: np.ndarray
    leak: np.ndarray
    occluder: np.ndarray
    silhouette: np.ndarray
    regrip: np.ndarray


def classify(labels, depth, rendered, tol, *, free, target_like=None,
             occluder_track=None, regrip=None, dilation_px=2):
    """Pure conservative classifier; depths and tolerances share model units."""
    valid = np.isfinite(depth) & (depth > 0)
    visible = np.isfinite(rendered) & (rendered > 0)
    silhouette = visible.copy()
    if dilation_px:
        silhouette = cv2.dilate(visible.astype(np.uint8),
                                np.ones((2 * dilation_px + 1,) * 2, np.uint8)).astype(bool)
    target_like = np.ones_like(valid) if target_like is None else np.asarray(target_like, bool)
    occluder_track = np.zeros_like(valid) if occluder_track is None else np.asarray(occluder_track, bool)
    regrip = np.zeros_like(valid) if regrip is None else np.asarray(regrip, bool) & valid
    agree = valid & visible & (np.abs(depth - rendered) <= tol) & ~regrip
    front = valid & visible & (depth < rendered - tol)
    leak = valid & ~silhouette & free & ~regrip
    contradict = front | leak | regrip
    unknown = ~(agree | contradict)
    changed = labels.copy()
    obj = labels == OBJECT
    changed[obj & leak] = BACKGROUND
    candidates = obj & (front | regrip)
    # A regrip contradiction proposes an occluder; it does not invent appearance
    # or track evidence. Target-like candidates still become UNCERTAIN.
    certain = ~target_like | occluder_track
    changed[candidates & certain] = OCCLUDER
    changed[candidates & ~certain] = UNCERTAIN
    return Verdict(changed, agree, contradict, unknown, obj & leak,
                   candidates & certain, silhouette, regrip)


def temporal_folds(samples, *, block_size, guard_s):
    ordered = sorted(samples, key=lambda s: (s.t, s.id))
    folds = []
    for i in range(0, len(ordered), block_size):
        held = ordered[i:i + block_size]
        lo, hi = held[0].t - guard_s, held[-1].t + guard_s
        folds.append({'heldout': [s.id for s in held],
                      'train': [s.id for s in ordered if s.t < lo or s.t > hi],
                      'guard_interval_s': [lo, hi]})
    return folds


def fit_scale(model_z, sensor_z, frame_ids, cfg):
    """Robust depth/model ratios, balanced per frame, with a systematic noise floor."""
    model_z, sensor_z, frame_ids = np.asarray(model_z), np.asarray(sensor_z), np.asarray(frame_ids)
    valid = np.isfinite(model_z) & np.isfinite(sensor_z) & (model_z > 0) & (sensor_z > 0)
    ratios = sensor_z[valid] / model_z[valid]
    ids = frame_ids[valid]
    report = {'status': 'unobservable', 'meters_per_unit': None, 'uncertainty': None,
              'samples': int(valid.sum()), 'fit_frames': sorted(int(i) for i in np.unique(ids)),
              'internal_only': True}
    if len(ratios) < cfg['scale_min_samples'] or len(np.unique(ids)) < cfg['scale_min_frames']:
        report['reason'] = 'insufficient training depth/model correspondences'
        return report
    medians = np.array([np.median(ratios[ids == i]) for i in np.unique(ids)])
    scale = float(np.median(medians))
    # Do not divide residual scatter by sqrt(pixel count): correlated sensor errors
    # and bad correspondences are not independent observations.
    spread = max(1.4826 * float(np.median(np.abs(ratios - scale))),
                 1.4826 * float(np.median(np.abs(medians - scale))),
                 scale * cfg['scale_noise_floor_relative'])
    if spread / scale > cfg['scale_max_relative_uncertainty']:
        report['reason'] = 'inconsistent provisional scale'
        return report
    report.update(status='observable', meters_per_unit=scale, uncertainty=spread, reason=None)
    return report


def scale_for_fold(samples, geometry, cfg):
    from .coarse_model import interior, project

    mz, sz, ids = [], [], []
    for sample in samples:
        if sample.timing_s * sample.motion_m_s > cfg['max_timing_motion_m']:
            continue
        u, v, z, inside = project(geometry, sample.K, sample.T, sample.depth.shape)
        usable = interior(sample, cfg['erode_px'])
        # Z-buffer the sparse model; many vertices in one pixel count only once.
        rendered = np.full(sample.depth.size, np.inf)
        np.minimum.at(rendered, (v * sample.depth.shape[1] + u)[inside], z[inside])
        rendered = rendered.reshape(sample.depth.shape)
        good = usable & np.isfinite(rendered)
        mz.extend(rendered[good]); sz.extend(sample.depth[good]); ids.extend([sample.id] * int(good.sum()))
    return fit_scale(mz, sz, ids, cfg)


def fixed_score(labelled_target, agree, E, known=None):
    if not np.any(E):
        return None
    correct = np.asarray(labelled_target) == np.asarray(agree)
    if known is not None:
        correct &= known
    return float(correct[E].mean())


def acceptance(score1, score2, E_size, frame_share, pixel_share, floors, cfg):
    if (E_size < cfg['min_evaluable_pixels'] or frame_share < cfg['min_evaluable_frame_share']
            or pixel_share < cfg['min_evaluable_pixel_share']):
        return 'skipped', False, 'insufficient evidence'
    if score1 is None or score2 is None or score2 < score1 + cfg['epsilon']:
        return 'ok', False, 'rolled back: score did not improve'
    if not all(floors.values()):
        return 'ok', False, 'rolled back: acceptance floor failed'
    return 'ok', True, 'accepted'


def _json(path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def _entry(job_dir):
    """Normalize our own published selections to the pinned pass-1 input on resume.

    A user component selection has manual=True and must never be mistaken for our
    automatic pass-2 pointer, even when its numeric component happens to match.
    """
    root = Path(job_dir)
    selected = _json(root / 'poses/selected.json')
    mask = current_mask_revision(root)
    cycle = _json(root / 'hh/geomcheck/cycle.json', {})
    accepted = cycle.get('candidate_selection')
    if selected == accepted and mask == cycle.get('candidate_mask'):
        return cycle['selection'], cycle['mask']
    if selected == cycle.get('selection') and mask == cycle.get('candidate_mask'):
        return cycle['selection'], cycle['mask']
    return selected, mask


def _stage_config(ctx):
    selection, mask = _entry(ctx.job_dir)
    return {'geomcheck': load_config(), 'selection': selection, 'mask_revision': mask,
            'pose_config': ctx.job.get('pose_config', {})}


def _read_geometry(job_dir, poses, component, cfg):
    import open3d as o3d

    if component.geometry is None:
        return np.empty((0, 3))
    base = Path(job_dir) / 'poses' / poses.backend['name']
    if poses.revision:
        base /= poses.revision
    path = (base / component.geometry['file']).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError('component geometry leaves revision directory')
    points = np.asarray(o3d.io.read_point_cloud(str(path)).points)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) > cfg['scale_max_points']:
        points = points[np.linspace(0, len(points) - 1, cfg['scale_max_points'], dtype=int)]
    return points


def _load_samples(job_dir, poses, mask_dir, cfg):
    from .adapter import load_depth, load_frame_table
    from .coarse_model import Sample
    from .masks import reconstruction_usable

    table = load_frame_table(job_dir)
    rows = {f['id']: f for f in _json(mask_dir / 'report.json', {}).get('frames', [])}
    events_path = mask_dir / 'events.jsonl'
    events = [json.loads(line) for line in events_path.read_text(encoding='utf-8').splitlines() if line.strip()] if events_path.exists() else []
    samples = []
    for frame in table['frames']:
        fid = frame['id']
        pose = poses.frame(fid)
        row = rows.get(fid, {})
        if not reconstruction_usable(row) or pose is None or not pose.valid:
            continue
        d = load_depth(job_dir, fid)
        path = mask_dir / 'labels' / f'f_{fid:06d}.png'
        if d is None or not path.exists():
            continue
        original = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        from .labels import resize_conservative
        label = resize_conservative(original, (d['depth'].shape[1], d['depth'].shape[0]))
        # Optional evidence maps are explicit; absent appearance evidence abstains.
        hints = {}
        for key in ('target_like', 'occluder_track'):
            hint_path = mask_dir / key / path.name
            if hint_path.exists():
                hint = cv2.imread(str(hint_path), cv2.IMREAD_GRAYSCALE)
                hints[key] = cv2.resize(hint, (label.shape[1], label.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            elif isinstance(row.get(key), bool):
                hints[key] = np.full(label.shape, row[key], bool)
        samples.append(Sample(fid, float(frame['t']), label, d['depth'], d['valid'].astype(bool),
                              np.asarray(d['K']).reshape(3, 3), pose.T_CO,
                              _grip_segment(fid, row, poses.component(pose.component), events), d.get('conf'),
                              float(d.get('t_unc_ms', abs(float(d.get('dt_ms', 0))))) / 1000,
                              float(row.get('apparent_motion_m_s', 0)),
                              float(pose.diagnostics.get('translation_sigma_units', cfg['pose_sigma_default_units'])),
                              **hints, metadata={'original_shape': original.shape, 'component': pose.component},
                              rotation_sigma_rad=float(pose.diagnostics.get('rotation_sigma_rad', cfg['pose_rotation_sigma_default_rad']))))
    # Pose-derived apparent motion includes rotation. It is a conservative fallback
    # when the tracker has no measured scene-flow speed.
    for component in poses.components:
        group = sorted((s for s in samples if s.metadata['component'] == component.id), key=lambda s: s.t)
        for a, b in zip(group, group[1:]):
            dt = b.t - a.t
            if dt <= 0:
                continue
            angle = np.arccos(np.clip((np.trace(a.T[:3, :3] @ b.T[:3, :3].T) - 1) / 2, -1, 1))
            # Store model-unit speed separately; converted after each fold fits scale.
            speed = (np.linalg.norm(b.T[:3, 3] - a.T[:3, 3]) + angle * np.linalg.norm(a.T[:3, 3])) / dt
            for s in (a, b):
                s.metadata['pose_motion_units_s'] = max(s.metadata.get('pose_motion_units_s', 0), float(speed))
    return samples, rows


def _grip_segment(fid, row, component, events):
    if row.get('grip_segment') is not None:
        return str(row['grip_segment'])
    transitions = component.diagnostics.get('transitions', {}).get('events', [])
    ranges = sorted({tuple(e['frame_range']) for e in [*events, *transitions]
                     if e.get('type') == 'regrip' and len(e.get('frame_range', [])) == 2})
    if not ranges or any(lo <= fid <= hi for lo, hi in ranges):
        return 'unknown'
    return f"component-{component.id}/grip-{sum(fid > hi for _, hi in ranges)}"


def evaluate_fold(samples, geometry, fold, cfg):
    from .coarse_model import CoarseModel, tolerance, unproject

    by_id = {s.id: copy.copy(s) for s in samples}
    train = [by_id[i] for i in fold['train'] if i in by_id]
    scale = scale_for_fold(train, geometry, cfg)
    info = {**fold, 'scale': scale}
    if scale['status'] != 'observable':
        return {}, info, None
    for sample in by_id.values():
        sample.motion_m_s = max(sample.motion_m_s, sample.metadata.get('pose_motion_units_s', 0) * scale['meters_per_unit'])
    trusted_train = [s for s in train if s.timing_s * s.motion_m_s <= cfg['max_timing_motion_m']]
    if len(trusted_train) != len(train):
        scale = scale_for_fold(trusted_train, geometry, cfg)
        info['scale'] = scale
        kept_ids = {s.id for s in trusted_train}
        info['timing_rejected_training_frames'] = [s.id for s in train if s.id not in kept_ids]
        if scale['status'] != 'observable':
            return {}, info, None
        train = trusted_train
    model = CoarseModel(train, scale, cfg)
    info['model'] = model.summary()
    if model.reason:
        return {}, info, model
    verdicts = {}
    for fid in fold['heldout']:
        if fid not in by_id:
            continue
        s = by_id[fid]
        if s.timing_s * s.motion_m_s > cfg['max_timing_motion_m']:
            info.setdefault('timing_rejected_frames', []).append(fid)
            continue
        rendered = model.render(s)
        depth = s.depth / scale['meters_per_unit']
        tol = tolerance(s, scale, model.voxel, cfg)
        valid = s.valid & np.isfinite(depth) & (depth > 0)
        if s.conf is not None:
            valid &= s.conf > 0
        points = unproject(np.where(valid, depth, 0), s.K, s.T)
        free, regrip = np.zeros_like(valid), np.zeros_like(valid)
        free[valid] = model.observed_free(points[valid], margin=tol[valid])
        regrip[valid] = model.regrip_candidates(points[valid])
        verdicts[fid] = classify(s.labels, np.where(valid, depth, 0), rendered, tol,
                                free=free, target_like=s.target_like, occluder_track=s.occluder_track,
                                regrip=regrip, dilation_px=cfg['silhouette_dilation_px'])
        # E requires a real render hit, not just dilation or free space.
        verdicts[fid].evaluable = valid & (rendered > 0) & ~verdicts[fid].unknown
    return verdicts, info, model


def _correct_full(original, prior, candidate):
    """Lift removals to working pixels without turning another label into OBJECT."""
    resized = resize_nearest(candidate, (original.shape[1], original.shape[0]))
    result = original.copy()
    changed = resize_nearest(prior != candidate, (original.shape[1], original.shape[0]))
    remove = (original == OBJECT) & (resized != OBJECT) & changed
    result[remove] = resized[remove]
    return result


def _iou(mask, silhouette):
    union = int((mask | silhouette).sum())
    return float((mask & silhouette).sum() / union) if union else 1.


def _support_shares(samples, rows, mask_dir, E):
    """Count missing poses/depth against BOTH support floors, using normalized area.

    A working pixel and a depth pixel cover different areas. Normalize by image
    area before summing across frames, including tracking-only label maps.
    """
    from .masks import reconstruction_usable
    tracking = [r for r in rows.values() if reconstruction_usable(r)]
    total_area = 0.
    for row in tracking:
        name = f"f_{row['id']:06d}.png"
        path = mask_dir / 'labels' / name
        if not path.exists():
            path = mask_dir / 'labels_track' / name
        if not path.exists():
            # Cannot certify the fraction of target pixels without their labels.
            return 0., 0.
        label = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        total_area += float((label == OBJECT).mean())
    by_id = {s.id: s for s in samples}
    evidence_area = sum(float(e.sum()) / by_id[fid].labels.size for fid, e in E.items())
    return (sum(bool(e.any()) for e in E.values()) / max(len(tracking), 1),
            min(1., evidence_area / total_area) if total_area else 0.)


def _pose_floors(first, second, selection):
    ids1 = {f.id for f in first.frames if f.valid}
    ids2 = {f.id for f in second.frames if f.valid}
    counts1 = [len(first.component_frames(c.id)) for c in first.components]
    counts2 = [len(second.component_frames(c.id)) for c in second.components]
    counts1, counts2 = [n for n in counts1 if n], [n for n in counts2 if n]
    share1 = max(counts1, default=0) / max(len(ids1), 1)
    share2 = max(counts2, default=0) / max(len(ids2), 1)
    old = {f.id for f in first.component_frames(selection['component'])}
    matches = [(len(old & {f.id for f in second.component_frames(c.id)}), c.id) for c in second.components]
    overlap, component = max(matches, default=(0, None))
    # No silent jump from a manually selected component to a disjoint largest model.
    mapping_ok = overlap > 0 and all(f.component == component for f in second.frames if f.valid and f.id in old)
    return {'registration_coverage_ratio': len(ids1 & ids2) / max(len(ids1), 1),
            'selected_registration_ratio': len(old & ids2) / max(len(old), 1),
            'components_pass1': len(counts1), 'components_pass2': len(counts2),
            'largest_share_pass1': share1, 'largest_share_pass2': share2,
            'connectivity': len(counts2) <= len(counts1) and share2 + 1e-12 >= share1 and mapping_ok,
            'selected_component': component}


@tracked(inputs=['hh/frames.json', 'hh/camera.json', 'hh/depth', 'hh/track', 'hh/spaces.json',
                 'hh/mask_request.json', 'stages/poses.json'],
         outputs=['hh/geomcheck/report.json', 'hh/geomcheck/cycle.json'], config=_stage_config,
         model_revisions={'geomcheck': 'weighted-tsdf-v1'},
         # Pass 2 reruns the pose runner, which imports BundleSDF by name.
         code={'modules': ['scanforge_server.handheld.poses.bundlesdf']})
def st_identity(ctx):
    """Called by the identity stage; dependencies on masks/runner are lazy."""
    from .poses import contract

    root = Path(ctx.job_dir)
    cfg = load_config()
    selection, mask = _entry(root)
    if selection is None or mask is None:
        raise ValueError('geomcheck requires published pass-1 masks and selected poses')
    first = contract.read_revision(root / 'poses', selection['backend'], selection.get('revision'))
    mask_dir = root / 'hh/masks' / mask
    work = root / 'hh/geomcheck'
    work.mkdir(parents=True, exist_ok=True)
    inputs = [f'hh/masks/{mask}', f"poses/{selection['backend']}/{first.revision}"]
    if hasattr(ctx, 'provenance'):
        ctx.provenance.declare(inputs=inputs)
    cycle = {'selection': selection, 'mask': mask, 'candidate_selection': None, 'candidate_mask': None}
    atomic_json(work / 'cycle.json', cycle)
    report = {'status': 'skipped', 'reason': 'insufficient evidence', 'accepted': False,
              'config': cfg, 'components': [], 'folds': [], 'frames': [], 'events': [],
              'scores': {'pass1': None, 'pass2': None, 'E_size': 0}, 'floors': {},
              'pass1': {'poses': first.revision, 'masks': mask, 'selection': selection}}
    accepted = False
    try:
        samples, rows = _load_samples(root, first, mask_dir, cfg)
        by_id = {s.id: s for s in samples}
        baseline, fold_specs = {}, []
        for comp in first.components:
            group = [s for s in samples if s.metadata['component'] == comp.id]
            geometry = _read_geometry(root, first, comp, cfg)
            component_info = {'id': comp.id, 'scales': []}
            for fold in temporal_folds(group, block_size=cfg['block_size'], guard_s=cfg['guard_s']):
                verdicts, info, model = evaluate_fold(group, geometry, fold, cfg)
                info.update(component=comp.id, pass_number=1, id=len(fold_specs))
                baseline.update(verdicts)
                fold_specs.append((comp.id, fold))
                report['folds'].append(info)
                component_info['scales'].append(info['scale'])
                if model is not None and model.surface_bits is not None:
                    path = work / f"fold_{info['id']:03d}_pass1.npz"
                    model.save_provenance(path)
                    info['provenance'] = path.relative_to(root).as_posix()
            component_info['status'] = 'observable' if any(s['status'] == 'observable' for s in component_info['scales']) else 'unobservable'
            report['components'].append(component_info)
        E = {fid: v.evaluable & ((by_id[fid].labels == OBJECT) | (v.labels == OBJECT)) for fid, v in baseline.items()}
        E_size = sum(int(e.sum()) for e in E.values())
        frame_share, pixel_share = _support_shares(samples, rows, mask_dir, E)
        report['scores'].update(E_size=E_size, evaluable_frame_share=frame_share, evaluable_pixel_share=pixel_share)
        evaluation_path = work / 'evaluation.npz'
        np.savez_compressed(evaluation_path, **{f'f_{fid:06d}': e for fid, e in E.items()})
        report['scores']['E_file'] = evaluation_path.relative_to(root).as_posix()
        report['scores']['E_sha256'] = hashlib.sha256(evaluation_path.read_bytes()).hexdigest()
        for fid in sorted(set(rows) - set(by_id)):
            report['frames'].append({'id': fid, 'changed_fraction': 0., 'large_change': False,
                                     'flags': ['insufficient_pose_depth_or_identity_support']})
        for s in samples:
            v = baseline.get(s.id)
            original = cv2.imread(str(mask_dir / 'labels' / f'f_{s.id:06d}.png'), cv2.IMREAD_GRAYSCALE)
            corrected = original if v is None else _correct_full(original, s.labels, v.labels)
            changed = int((original != corrected).sum())
            fraction = changed / max(int((original == OBJECT).sum()), 1)
            flags = []
            if v is not None and v.regrip.any():
                flags.append('single_grip_surface_seen_free_in_other_grip')
            report['frames'].append({'id': s.id, 'changed_fraction': fraction,
                                     'large_change': fraction > cfg['large_change_fraction'], 'flags': flags})
            if changed or flags:
                report['events'].append({'type': 'geometric_correction', 'frame': s.id,
                                         'source_mask_revision': mask, 'source_pose_revision': first.revision,
                                         'changed_pixels': changed, 'changed_grid': 'working',
                                         'evidence_grid': 'depth', 'leak_pixels': int(v.leak.sum()),
                                         'occluder_pixels': int(v.occluder.sum()), 'flags': flags,
                                         'fold': next(i for i, (_, f) in enumerate(fold_specs) if s.id in f['heldout'])})
        report['frames'].sort(key=lambda f: f['id'])
        support_status = acceptance(None, None, E_size, frame_share, pixel_share, {}, cfg)
        if support_status[0] == 'skipped':
            if report['components'] and all(c['status'] == 'unobservable' for c in report['components']):
                report['reason'] = 'insufficient evidence: provisional scale unobservable'
            return report
        if not any(e['changed_pixels'] for e in report['events']):
            report.update(status='ok', reason='no supported corrections')
            report['scores']['pass1'] = sum(int(((by_id[f].labels == OBJECT) == baseline[f].agree)[e].sum()) for f, e in E.items()) / E_size
            report['scores']['pass2'] = report['scores']['pass1']
            return report
        with tempfile.TemporaryDirectory(prefix='candidate-', dir=work) as temp:
            staging = Path(temp)
            shutil.copytree(mask_dir, staging, dirs_exist_ok=True)
            for fid, v in baseline.items():
                for label_folder in ('labels', 'labels_track'):
                    path = staging / label_folder / f'f_{fid:06d}.png'
                    if path.exists():
                        original = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                        if not cv2.imwrite(str(path), _correct_full(original, by_id[fid].labels, v.labels)):
                            raise OSError(f'could not write {path}')
            seg_report = _json(staging / 'report.json', {})
            seg_report.update(pass_number=2, source_mask_revision=mask)
            from .labels import label_counts
            for row in seg_report.get('frames', []):
                path = staging / 'labels' / f"f_{row['id']:06d}.png"
                if path.exists():
                    row['working_label_counts'] = label_counts(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
                track = staging / 'labels_track' / path.name
                if track.exists() or path.exists():
                    row['label_counts'] = label_counts(cv2.imread(str(track if track.exists() else path), cv2.IMREAD_GRAYSCALE))
            atomic_json(staging / 'report.json', seg_report)
            with (staging / 'events.jsonl').open('a', encoding='utf-8') as stream:
                for event in report['events']:
                    stream.write(json.dumps(event) + '\n')
            from .masks import regenerate_review_assets
            regenerate_review_assets(root, staging, report['frames'])
            from .provenance import publish_masks, sha256, revision_id, stage_fingerprint
            fingerprint = ctx.provenance.fingerprint if hasattr(ctx, 'provenance') else {
                'inputs': {p.relative_to(root).as_posix(): sha256(p)
                           for folder in inputs for p in (root / folder).rglob('*') if p.is_file()},
                'config': cfg, 'model_revisions': {'geomcheck': 'weighted-tsdf-v1'}, 'code_version': stage_fingerprint(st_identity)}
            expected = revision_id(fingerprint, {p.relative_to(staging).as_posix(): sha256(p)
                                                 for p in staging.rglob('*') if p.is_file()})
            # Journal BEFORE the atomic publication changes current.json, so a crash
            # cannot turn a candidate into the next run's pass 1. Keep the original
            # among the publisher's retained directories (contents stay immutable).
            cycle['candidate_mask'] = expected
            atomic_json(work / 'cycle.json', cycle)
            mask_dir.touch()
            candidate_mask = (ctx.provenance.publish_masks(staging) if hasattr(ctx, 'provenance')
                              else publish_masks(root, staging, fingerprint))
            if candidate_mask != expected:
                raise RuntimeError('candidate publication differs from its journal')
        cycle['candidate_mask'] = candidate_mask
        atomic_json(work / 'cycle.json', cycle)
        from .poses.runner import run_poses
        # The runner may update selection; finally restores it unless all gates pass.
        result = run_poses(root, root / 'hh/masks' / candidate_mask / 'labels',
                           pass_number=2, backend=selection['backend'],
                           config=ctx.job.get('pose_config', {selection['backend']: first.backend['config']}),
                           select=False, cancel=getattr(ctx, 'cancel', None),
                           progress=getattr(ctx, 'progress', None), warnings=getattr(ctx, 'warnings', None))
        second = result if isinstance(result, contract.PoseResult) else contract.read_revision(root / 'poses', selection['backend'])
        report['pass2'] = {'poses': second.revision, 'masks': candidate_mask}
        if hasattr(ctx, 'provenance'):
            ctx.provenance.declare(outputs=[f"poses/{second.backend['name']}/{second.revision}"])
        second_samples, _ = _load_samples(root, second, root / 'hh/masks' / candidate_mask, cfg)
        second_by_id = {s.id: s for s in second_samples}
        after = {}
        # Rebuild independent candidate folds in their own component gauges, retaining
        # EXACTLY the original frame split/guard and frozen E pixel coordinates.
        for index, (old_component, fold) in enumerate(fold_specs):
            old_ids = {s.id for s in samples if s.metadata['component'] == old_component}
            for comp in second.components:
                group = [s for s in second_samples if s.metadata['component'] == comp.id and s.id in old_ids]
                if not group:
                    continue
                geometry = _read_geometry(root, second, comp, cfg)
                verdicts, info, model = evaluate_fold(group, geometry, fold, cfg)
                after.update(verdicts)
                info.update(component=comp.id, pass_number=2, id=index)
                report['folds'].append(info)
                if model is not None and model.surface_bits is not None:
                    path = work / f'fold_{index:03d}_pass2_component_{comp.id}.npz'
                    model.save_provenance(path)
                    info['provenance'] = path.relative_to(root).as_posix()
        correct1 = correct2 = retained = reference_area = 0
        iou1, iou2 = [], []
        for fid, e in E.items():
            before = baseline[fid]
            obj1 = by_id[fid].labels == OBJECT
            # Actual resampled published labels, not a hypothetical second correction.
            obj2 = second_by_id[fid].labels == OBJECT if fid in second_by_id else np.zeros_like(obj1)
            correct1 += int(((obj1 == before.agree) & e).sum())
            if fid in after:
                v = after[fid]
                correct2 += int(((obj2 == v.agree) & ~v.unknown & e).sum())
            region = obj1 & ~before.leak
            reference_area += int(region.sum()); retained += int((region & obj2).sum())
            # A fixed reference silhouette prevents an eroded candidate model from
            # making its own mask IoU look better.
            iou1.append(_iou(obj1, before.silhouette)); iou2.append(_iou(obj2, before.silhouette))
        score1, score2 = correct1 / E_size, correct2 / E_size
        pose_stats = _pose_floors(first, second, selection)
        floor_metrics = {**pose_stats, 'retained_area_ratio': retained / max(reference_area, 1),
                         'silhouette_iou_pass1': float(np.mean(iou1)), 'silhouette_iou_pass2': float(np.mean(iou2))}
        floors = {'retained_area': floor_metrics['retained_area_ratio'] >= cfg['retained_area_floor'],
                  'registration': min(pose_stats['registration_coverage_ratio'], pose_stats['selected_registration_ratio']) >= cfg['registration_coverage_floor'],
                  'connectivity': pose_stats['connectivity'],
                  'silhouette': floor_metrics['silhouette_iou_pass2'] >= floor_metrics['silhouette_iou_pass1'] - cfg['delta']}
        status, decision, reason = acceptance(score1, score2, E_size, frame_share, pixel_share, floors, cfg)
        report.update(status=status, accepted=decision, reason=reason, floors={'passed': floors, **floor_metrics})
        report['scores'].update(pass1=score1, pass2=score2)
        if decision:
            candidate_selection = {'backend': second.backend['name'], 'revision': second.revision,
                                   'component': pose_stats['selected_component'], 'pass': 2,
                                   'manual': selection.get('manual', False)}
            cycle['candidate_selection'] = candidate_selection
            atomic_json(work / 'cycle.json', cycle)
            contract.write_selected(root / 'poses', candidate_selection['backend'], second.revision,
                                    candidate_selection['component'], pass_number=2, manual=candidate_selection['manual'])
            atomic_json(root / 'hh/masks/current.json', {'revision': candidate_mask})
            accepted = True
        return report
    except Exception as exc:
        report.update(status='skipped', accepted=False, reason=f'cycle failed; rolled back: {type(exc).__name__}: {exc}')
        raise
    finally:
        if not accepted:
            if _json(root / 'poses/selected.json') != selection:
                atomic_json(root / 'poses/selected.json', selection)
            if current_mask_revision(root) != mask:
                atomic_json(root / 'hh/masks/current.json', {'revision': mask})
        report['accepted'] = accepted
        if any(f['large_change'] for f in report['frames']):
            report['status'] = 'needs_review'
            report['reason'] += '; large per-frame corrections require review'
        report['events'].append({'type': 'acceptance', 'accepted': accepted, 'reason': report['reason'],
                                 'source_mask_revision': mask, 'source_pose_revision': first.revision,
                                 'candidate_mask_revision': cycle['candidate_mask']})
        atomic_json(work / 'report.json', report)
        if hasattr(ctx, 'provenance'):
            ctx.provenance.declare(outputs=[p.relative_to(root).as_posix() for p in work.glob('*.npz')])
