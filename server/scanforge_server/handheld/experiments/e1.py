"""E1 fixed-alignment pose, transition and full-surface reconstruction evaluation.

python -m scanforge_server.handheld.experiments.e1 POSES GT_DIR --out REPORT
    [--before BEFORE_POSES] [--mesh MODEL_MESH] [--real-reference REFERENCE_JSON]
An unavailable pre-optimisation pose history stays unavailable, never copied from final poses.
On a held-out (eval) GT_DIR it only re-scores outputs of the claimed benchmark run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..poses import metrics
from ..poses.contract import PoseResult
from ..provenance import atomic_json, sha256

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


def _ray_scene(mesh):
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    return scene


def observable_surface(obj, poses, camera, load_labels, *, max_edge_m=.002, minimum_views=2):
    """GT-only visibility quadrature, never restricted by successful reconstruction.

    Subdivide to bounded microtriangles and test each centroid against the nearest
    object intersection and native target-instance raster. The latter excludes hands,
    distractors and foreground objects. Occlusion boundaries have native pixel precision;
    partial-face visibility has max_edge_m discretization, not exact polygon clipping.
    """
    import trimesh
    import open3d as o3d
    if max_edge_m <= 0 or minimum_views < 2:
        raise ValueError('Positive tessellation size and at least two views required')
    vertices, faces = trimesh.remesh.subdivide_to_size(obj.vertices, obj.faces, max_edge=max_edge_m, max_iter=12)
    fine = trimesh.Trimesh(vertices, faces, process=False)
    points = fine.triangles_center
    counts = np.zeros(len(points), np.uint32)
    scene = _ray_scene(obj)
    K = np.asarray(camera['K']).reshape(3, 3)
    width, height = camera['rgb_size']
    for fid, T in sorted(poses.items()):
        T = np.asarray(T).reshape(4, 4)
        pc = points @ T[:3, :3].T + T[:3, 3]
        front = np.flatnonzero(pc[:, 2] > 0)
        uv = pc[front] @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        q = np.floor(uv + .5).astype(np.int64)
        inside = (q[:, 0] >= 0) & (q[:, 0] < width) & (q[:, 1] >= 0) & (q[:, 1] < height)
        ix, q = front[inside], q[inside]
        lab = load_labels(fid)
        if lab is None or np.asarray(lab).shape != (height, width):
            raise ValueError(f'Missing/mismatched ground-truth instance labels for {fid}')
        ix = ix[np.asarray(lab)[q[:, 1], q[:, 0]] == 1]
        if not len(ix):
            continue
        origin = -T[:3, 3] @ T[:3, :3]
        directions = points[ix] - origin
        lengths = np.linalg.norm(directions, axis=1)
        rays = np.column_stack([np.broadcast_to(origin, directions.shape), directions / lengths[:, None]])
        hit = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))['t_hit'].numpy()
        counts[ix[np.abs(hit - lengths) <= 1e-5]] += 1
    fine.update_faces(counts >= minimum_views)
    fine.remove_unreferenced_vertices()
    return fine, {'version': 'observable-v1', 'minimum_views': minimum_views,
                  'max_edge_m': max_edge_m, 'full_area_m2': float(obj.area),
                  'observable_area_m2': float(fine.area), 'observable_fraction': float(fine.area / obj.area),
                  'frame_ids': sorted(poses), 'microfaces': len(counts),
                  'method': 'microtriangle centroid; nearest object ray hit and native target-instance label',
                  'limitation': 'Partial faces approximated by tessellation; occluder boundaries by native pixels.'}


def hand_proxy_union(gt_dir):
    """Union of all distinct recorded rigid-part poses, in object metres."""
    import trimesh
    gt_dir = Path(gt_dir)
    meta = json.loads((gt_dir/'meta.json').read_text())
    path = gt_dir/'hand_poses.json'
    if not (gt_dir/'hand.ply').exists() and meta.get('grips') == [] and path.exists():
        frames = json.loads(path.read_text())['frames']
        if frames and all(row.get('hands') == [] for row in frames):
            return trimesh.Trimesh(), {'method': 'explicitly no hands in every GT frame',
                                       'distinct_part_poses': 0, 'absent': True}
    hand = trimesh.load(gt_dir/'hand.ply', force='mesh', process=False)
    if not path.exists():
        return hand, {'method': 'supplied static proxy', 'distinct_part_poses': None}
    data = hand.metadata.get('_ply_raw', {}).get('vertex', {}).get('data')
    if data is None or 'grip' not in data.dtype.names:
        raise ValueError('Articulated proxy requires per-vertex grip ids')
    grip_ids = data['grip']
    parts = {}
    for grip in meta['grips']:
        gid = grip['grip']
        indices = np.flatnonzero(np.all(grip_ids[hand.faces] == gid, axis=1))
        part = hand.submesh([indices], append=True)
        base = np.asarray(grip['T_OH']).reshape(4, 4)
        part.vertices = (part.vertices - base[:3, 3]) @ base[:3, :3]
        parts[gid] = part
    meshes, seen = [], set()
    for frame in json.loads(path.read_text())['frames']:
        for row in frame['hands']:
            key = (row['grip'], tuple(row['T_OH']))
            if key in seen:
                continue
            seen.add(key)
            part = parts[row['grip']].copy()
            part.apply_transform(np.asarray(row['T_OH']).reshape(4, 4))
            meshes.append(part)
    if not meshes:
        raise ValueError('No recorded hand proxy poses')
    return trimesh.util.concatenate(meshes), {'method': 'union of distinct recorded articulated-part poses',
                                               'distinct_part_poses': len(seen)}


def prepare_surface_truth(gt_dir):
    """Cache GT-only metrics beside external experiment data, bound to all inputs."""
    import trimesh
    from .. import labels
    gt_dir = Path(gt_dir)
    sources = [gt_dir/n for n in ('meta.json', 'poses.json', 'object.ply', 'hand.ply', 'hand_poses.json')]
    sources += sorted((gt_dir/'labels').glob('f_*.png'))
    source_hashes = {str(p.name if p.parent == gt_dir else 'labels/'+p.name): sha256(p)
                     for p in sources if p.exists()}
    source_hashes['metric_code'] = sha256(Path(__file__))
    cache = gt_dir/'surface-truth.json'
    if cache.exists():
        report = json.loads(cache.read_text())
        if report['inputs'] == source_hashes and all(sha256(gt_dir/n) == h for n,h in report['outputs'].items()):
            return report
        raise ValueError('Cached surface truth changed; preserve old artifacts and use a fresh scene')
    meta = json.loads((gt_dir/'meta.json').read_text())
    obj = trimesh.load(gt_dir/'object.ply', force='mesh', process=False)
    visible, visibility = observable_surface(obj, metrics.read_gt_poses(gt_dir/'poses.json'), meta,
                    lambda fid: labels.load_instances(gt_dir/'labels'/f'f_{fid:06d}.png'))
    if not len(visible.faces):
        raise ValueError('No GT surface observable in at least two frames')
    visible.export(gt_dir/'observable.ply')
    hand, hand_report = hand_proxy_union(gt_dir)
    outputs = ['observable.ply']
    if not hand_report.get('absent'):
        hand.export(gt_dir/'hand-union.ply')
        outputs.append('hand-union.ply')
    report = {'inputs': source_hashes, 'visibility': visibility, 'hand_proxy': hand_report,
              'outputs': {n:sha256(gt_dir/n) for n in outputs}}
    atomic_json(cache, report)
    return report


def measure_surface(mesh_path, gt_dir, alignment, *, distance_mm=1., samples=200000):
    """The gated surface definition, shared by the benchmark and the E1 CLI.

    Observable GT surface for the F-score gate, and the hand-proxy union over every
    recorded part pose (None only when GT explicitly has no hand) for the off-surface gate.
    Returns (surface truth report, surface metrics).
    """
    gt_dir = Path(gt_dir)
    truth = prepare_surface_truth(gt_dir)
    hand = truth['hand_proxy']
    result = surface_metrics(mesh_path, gt_dir/'object.ply', None if hand.get('absent') else gt_dir/'hand-union.ply',
                             alignment, samples=samples, distance_mm=distance_mm,
                             observable_path=gt_dir/'observable.ply')
    result['hand_proxy_geometry'] = hand['method']
    return truth, result


def surface_metrics(mesh_path, object_path, hand_path, alignment, *, samples=200000, distance_mm=1.,
                    observable_path=None):
    """Area-uniform Monte Carlo quadrature and exact triangle-surface distances.

    Full GT surface, including underside. Align using E1's calibration-only similarity;
    never ICP-fit a mesh to evaluation geometry. Input mesh is in the pose component gauge.
    hand_path is the supplied hand-proxy mesh; the gate uses measure_surface's union.
    Seed/sample count recorded for reproducibility.
    """
    import trimesh
    import open3d as o3d
    rec, obj = [trimesh.load(p, force='mesh', process=False) for p in (mesh_path, object_path)]
    # None is an explicit caller assertion of no GT hand, never a missing-file fallback.
    hand = trimesh.load(hand_path, force='mesh', process=False) if hand_path is not None else None
    if any(not len(m.faces) or m.area <= 0 for m in (rec, obj, hand) if m is not None):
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
    d_obj, d_rec = distance(obj, rp), distance(rec, gp)
    hand_metrics = (hand_proxy_metrics(distance(hand, rp), d_obj, np.full(samples, rec.area/samples),
                                     object_area=obj.area, distance_mm=distance_mm) if hand is not None else
                    {'absent': True, 'distance_mm': distance_mm, 'literal_area': 0., 'off_surface_area': 0.,
                     'literal_fraction': 0., 'off_surface_fraction': 0., 'object_area': float(obj.area),
                     'gate_metric': 'off_surface_fraction', 'definition': 'No hand present in supplied GT.'})
    precision, recall = float((d_obj <= .001).mean()), float((d_rec <= .001).mean())
    result = {'fscore_1mm': 2*precision*recall/(precision+recall) if precision+recall else 0.,
            'precision_1mm': precision, 'recall_1mm': recall,
            'hand_proxy': hand_metrics,
            'samples': samples, 'seeds': [17, 23], 'method': 'area-uniform samples / exact triangle distance',
            'surface': 'full object surface', 'mesh_gauge': 'pose component; one calibration alignment',
            'hand_proxy_geometry': 'supplied hand-proxy mesh' if hand is not None else None}
    result['full_surface'] = {k:result[k] for k in ('fscore_1mm','precision_1mm','recall_1mm')}
    result['gate_fscore_1mm'] = None
    if observable_path is not None:
        observed = trimesh.load(observable_path, force='mesh', process=False)
        if not len(observed.faces) or observed.area <= 0:
            raise ValueError('Observable GT surface must be nonempty')
        op, _ = trimesh.sample.sample_surface(observed, samples, seed=29)
        po = float((distance(observed, rp) <= .001).mean())
        ro = float((distance(rec, op) <= .001).mean())
        result['observable'] = {'precision_1mm': po, 'recall_1mm': ro,
                                'fscore_1mm': 2*po*ro/(po+ro) if po+ro else 0.,
                                'area_m2': float(observed.area), 'sample_seed':29}
        result['gate_fscore_1mm'] = result['observable']['fscore_1mm']
    return result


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


def guard_cli_evaluation(meta, gt_dir, gates_path, inputs):
    """Guard standalone metric entry points before reading any held-out results.

    Development reports remain available before calibration. Missing split metadata
    fails closed; relabelling an evaluation scene as development is rejected. The scene is
    meta's scene_id, else its scene directory (SCENE/gt). Held-out scenes are never
    claimed here, since one clip would consume the whole set's single look: they can only
    be re-scored from the outputs of the benchmark run that claimed them, under the same
    gate and identity freezes.
    """
    from . import gates
    split = meta.get('split')
    if split not in ('dev', 'eval'):
        raise ValueError('Evaluation metadata must declare split dev or eval')
    cfg = gates.require_evaluation(gates_path) if split == 'eval' else gates.load(gates_path)
    named, directory = meta.get('scene_id'), Path(gt_dir).resolve().parent.name
    if named is not None and directory in set(cfg['dev']) | set(cfg['eval']) and directory != named:
        raise ValueError('GT metadata names another scene than its scene directory')
    scene = named if named is not None else directory
    if scene in cfg['dev' if split == 'eval' else 'eval'] or (named is not None and scene not in cfg[split]):
        raise ValueError('Scene must belong to its declared split')
    if split == 'eval':
        if scene not in cfg['eval']:
            raise ValueError('Held-out scene must be identified by scene_id or its scene directory')
        output = Path(gates.evaluation_claim(cfg, scene)['output'])
        if any(p is not None and not Path(p).resolve().is_relative_to(output) for p in inputs):
            raise ValueError('Held-out results can only be re-scored from the claimed run outputs')
    return cfg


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
    meta = json.loads((a.gt/'meta.json').read_text())
    cfg = guard_cli_evaluation(meta, a.gt, a.gates, [a.poses, a.before, a.mesh])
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
            report['surface_truth'], report['surface'] = measure_surface(
                a.mesh, a.gt, report['pose']['alignment'],
                distance_mm=cfg['thresholds']['synthetic']['hand_proxy_distance_mm'])
    atomic_json(a.out, report)
    print(a.out)


if __name__ == '__main__':
    main()
