"""E1 fixed-alignment pose, transition and full-surface reconstruction evaluation.

python -m scanforge_server.handheld.experiments.e1 POSES GT_DIR --out REPORT
    [--before BEFORE_POSES] [--mesh MODEL_MESH] [--real-reference REFERENCE_JSON]
An unavailable pre-optimisation pose history stays unavailable, never copied from final poses.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..poses import metrics
from ..poses.contract import PoseResult
from ..provenance import atomic_json

CONFIGURATIONS = ('oracle', 'pass1', 'pass2')
EVENT_TYPES = {'set_down': 'setdown', 'pick_up': 'setdown', 'support_contact': 'setdown',
               'release': 'regrip', 'recontact': 'regrip', 'reveal_underside': 'regrip',
               'reentry': 'exit'}


def events_from_meta(meta):
    return [{**e, 'type': e.get('type', EVENT_TYPES.get(e.get('name'),
                     e.get('name') if e.get('name') in ('regrip', 'exit') else 'occlusion')),
             'frame_range': e.get('frame_range', e.get('frames'))} for e in meta.get('events', [])]


def evaluate(result, gt, meta, *, rotation_deg=1., translation_mm=1., before=None, loop_pairs=None):
    calib, evals = meta['calibration_frames'], meta['eval_frames']
    events = events_from_meta(meta)
    if events and any(i >= min(e['frame_range'][0] for e in events) for i in calib):
        raise ValueError('Transition alignment requires only pre-event calibration frames')
    # Use the same pre-event component for clip-wide and transition metrics.
    c = None
    if events:
        counts = {c.id: sum(i in result.poses(c.id) for i in calib) for c in result.components}
        eligible = [c for c in counts if counts[c]]
        c = min(eligible, key=lambda c: (-counts[c], c)) if eligible else None
    pose = metrics.pose_errors(result, gt, calib, evals, c, gt_units=meta.get('units', 'm'))
    transition = metrics.transition_metrics(result, gt, events, calib, evals, c,
                     rot_threshold_deg=rotation_deg, trans_threshold_mm=translation_mm,
                     gt_units=meta.get('units', 'm')) if events else None
    registered_components = sorted({f.component for f in result.frames if f.valid and f.id in evals})
    rows = [r for r in pose['frames'] if r['registered']]
    # Occluded/absent frames may be unregistered without splitting the object gauge.
    # Coverage has a separate frozen floor; do not silently impose 100% registration.
    correct = (bool(rows) and registered_components == [pose['component']] and
               pose['summary']['rot_deg']['median'] <= rotation_deg and
               pose['summary']['trans_mm']['median'] <= translation_mm and
               (transition is None or (transition['summary']['wrong_joins'] == 0 and
                transition['summary']['evaluable_events'] == transition['summary']['events'] and
                all(event['post_event']['registered'] > 0 for event in transition['events']))))
    loop = {'name': 'loop consistency', 'before': None, 'after': None,
            'note': 'Consistency, not accuracy. Independent relative-pose pairs required.'}
    if loop_pairs:
        loop['after'] = metrics.loop_consistency(result, loop_pairs)
        loop['before'] = metrics.loop_consistency(before, loop_pairs) if before is not None else None
    return {'status': 'evaluated', 'pose': pose, 'transitions': transition,
            'components': [{'id': c.id, 'registered_frames': len(result.component_frames(c.id))}
                           for c in result.components], 'one_correct_component': bool(correct),
            'registration_share': metrics.registration_share(result, evals, pose['component']),
            'loop_consistency': loop, 'calibration_frames': list(calib), 'eval_frames': list(evals)}


def hand_proxy_metrics(hand_distances_m, object_distances_m, area_weights, *, object_area, distance_mm=1.):
    dh, do, weights = [np.asarray(x, float) for x in (hand_distances_m, object_distances_m, area_weights)]
    if (dh.shape != do.shape or dh.shape != weights.shape or dh.ndim != 1 or not len(dh)
            or not all(np.isfinite(x).all() for x in (dh, do, weights))
            or any((x < 0).any() for x in (dh, do, weights))
            or not np.isfinite(object_area) or object_area <= 0 or distance_mm <= 0):
        raise ValueError('Finite distances, nonnegative area weights and positive object area required')
    near = dh <= distance_mm / 1000.
    literal, off = float(weights[near].sum()), float(weights[near & (do > distance_mm / 1000.)].sum())
    return {'distance_mm': distance_mm, 'literal_area': literal, 'off_surface_area': off,
            'literal_fraction': literal / object_area, 'off_surface_fraction': off / object_area,
            'object_area': float(object_area), 'gate_metric': 'off_surface_fraction',
            'definition': 'Literal: reconstructed surface within d mm of hand proxy. '
                          'Off-surface (gated): also > d mm from true object. Finger contact is real geometry.'}


def surface_metrics(mesh_path, object_path, hand_path, alignment, *, samples=200000, distance_mm=1.):
    """Area-uniform Monte Carlo quadrature and exact triangle-surface distances.

    Full GT surface, including underside. Align using E1's calibration-only similarity;
    never ICP-fit a mesh to evaluation geometry. Input mesh is in the pose component gauge.
    hand.ply is the union of grip proxies. Seed/sample count recorded for reproducibility.
    """
    import trimesh
    import open3d as o3d
    rec, obj, hand = [trimesh.load(p, force='mesh', process=False) for p in (mesh_path, object_path, hand_path)]
    if any(not len(m.faces) or m.area <= 0 for m in (rec, obj, hand)):
        raise ValueError('Surface metrics require nonempty triangle meshes')
    R, t, s = np.asarray(alignment['R']), np.asarray(alignment['t']), alignment['scale']
    rec.vertices = (np.asarray(rec.vertices) - t) @ R / s
    rp, _ = trimesh.sample.sample_surface(rec, samples, seed=17)
    gp, _ = trimesh.sample.sample_surface(obj, samples, seed=23)
    def distance(mesh, points):
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                            o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
        return scene.compute_distance(o3d.core.Tensor(np.asarray(points, np.float32))).numpy().astype(float)
    d_obj, d_rec, d_hand = distance(obj, rp), distance(rec, gp), distance(hand, rp)
    precision, recall = float((d_obj <= .001).mean()), float((d_rec <= .001).mean())
    return {'fscore_1mm': 2*precision*recall/(precision+recall) if precision+recall else 0.,
            'precision_1mm': precision, 'recall_1mm': recall,
            'hand_proxy': hand_proxy_metrics(d_hand, d_obj, np.full(samples, rec.area/samples),
                                            object_area=obj.area, distance_mm=distance_mm),
            'samples': samples, 'seeds': [17, 23], 'method': 'area-uniform samples / exact triangle distance',
            'surface': 'full object surface', 'mesh_gauge': 'pose component; one calibration alignment',
            'hand_proxy_geometry': 'union of supplied grip proxies'}


def evaluate_real(result, reference, meta, *, minimum_reference_share, **kwargs):
    rows = {int(f['id']): f for f in reference['frames']}
    valid = {i: f['T_CO'] for i, f in rows.items() if f['valid']}
    evals = meta['eval_frames']
    share = sum(i in valid for i in evals)/len(evals) if evals else 0.
    report = {'reference_share': share, 'required_reference_share': minimum_reference_share,
              'excluded_reference_frames': [i for i in evals if i not in valid],
              'registration_share': metrics.registration_share(result, evals)}
    if share < minimum_reference_share:
        return {**report, 'status': 'failed', 'reason': 'Insufficient independent reference visibility'}
    filtered = {**meta, 'calibration_frames': [i for i in meta['calibration_frames'] if i in valid],
                'eval_frames': [i for i in evals if i in valid]}
    evaluated = evaluate(result, valid, filtered, translation_mm=2., **kwargs)
    return {**evaluated, **report, 'reference': 'independent object-mounted ArUco board'}


def main(argv=None):
    from . import gates
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('poses', type=Path)
    p.add_argument('gt', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--before', type=Path)
    p.add_argument('--mesh', type=Path)
    p.add_argument('--real-reference', type=Path)
    p.add_argument('--gates', type=Path, default=gates.DEFAULT_PATH)
    a = p.parse_args(argv)
    cfg = gates.load(a.gates)
    meta = json.loads((a.gt/'meta.json').read_text())
    result = PoseResult.read(a.poses)
    opts = {'before': PoseResult.read(a.before) if a.before else None, 'loop_pairs': meta.get('loop_pairs')}
    if a.real_reference:
        report = evaluate_real(result, json.loads(a.real_reference.read_text()), meta,
                               minimum_reference_share=cfg['thresholds']['real']['reference_share'], **opts)
    else:
        report = evaluate(result, metrics.read_gt_poses(a.gt/'poses.json'), meta,
                          rotation_deg=cfg['thresholds']['synthetic']['rotation_deg'],
                          translation_mm=cfg['thresholds']['synthetic']['translation_mm'], **opts)
        if a.mesh:
            report['surface'] = surface_metrics(a.mesh, a.gt/'object.ply', a.gt/'hand.ply', report['pose']['alignment'])
    atomic_json(a.out, report)
    print(a.out)


if __name__ == '__main__':
    main()
