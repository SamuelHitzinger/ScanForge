"""Opt-in static scale-sheet transfer. Publishes alternatives/static_merge/<rev>.

Geometry registration cannot establish object identity: callers must provide two
jobs of the same rigid object. Competing plausible registrations are rejected.
The new `static_merge` scale source is a Phase 3 extension; existing §8 enums and
the selected measured revision are deliberately not mutated here.
"""
from __future__ import annotations

import argparse
import itertools
import json
import tempfile
import uuid
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .evidence import decode_labels, encode_labels, load_measured
from .provenance import atomic_json, sha256


def _points(mesh, limit=2500):
    # Vertices make exact repeatability possible; cap large meshes deterministically.
    points = np.unique(np.asarray(mesh.vertices), axis=0)
    if len(points) > limit:
        points = points[np.linspace(0, len(points) - 1, limit, dtype=int)]
    if len(points) < 6 or not np.isfinite(points).all():
        raise ValueError('Registration requires at least six finite points')
    return points


def _similarity(a, b):
    ac, bc = a.mean(0), b.mean(0)
    U, singular, Vt = np.linalg.svd((b - bc).T @ (a - ac) / len(a))
    sign = np.ones(3)
    sign[-1] = np.linalg.det(U @ Vt)
    R = (U * sign) @ Vt
    scale = float((singular * sign).sum() / np.mean(np.sum((a - ac)**2, axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Registration produced invalid scale')
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = scale * R, bc - scale * R @ ac
    return T


def _apply(points, T):
    return points @ T[:3, :3].T + T[:3, 3]


def _icp(a, b, initial, iterations=60):
    T = initial.copy()
    tree = cKDTree(b)
    for _ in range(iterations):
        moved = _apply(a, T)
        d, idx = tree.query(moved)
        keep = d <= max(float(np.quantile(d, .9)), 1e-10)
        if keep.sum() < 6:
            break
        update = _similarity(moved[keep], b[idx[keep]])
        T = update @ T
        if np.max(np.abs(update - np.eye(4))) < 1e-10:
            break
    return T


def _features(points, voxel):
    import open3d as o3d
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud = cloud.voxel_down_sample(voxel)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3, max_nn=30))
    features = o3d.pipelines.registration.compute_fpfh_feature(
        cloud, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 7, max_nn=100))
    return cloud, features


def register_similarity(source, target, *, residual_fraction=.02, min_inlier_ratio=.75,
                        ambiguity_degrees=15., seed=17):
    """FPFH+scale RANSAC and multistart similarity ICP, with mutual/symmetry checks.

    Thresholds are fractions of target point-cloud radius, not accuracy claims.
    PCA hypotheses provide deterministic coverage of 24 axis/sign ambiguities;
    FPFH supplies a non-PCA hypothesis for differing partial observations.
    """
    import open3d as o3d
    if not 0 < residual_fraction < .25 or not 0 < min_inlier_ratio <= 1:
        raise ValueError('Invalid registration thresholds')
    a, b = _points(source), _points(target)
    ac, bc = a.mean(0), b.mean(0)
    ar = float(np.sqrt(np.mean(np.sum((a - ac)**2, axis=1))))
    br = float(np.sqrt(np.mean(np.sum((b - bc)**2, axis=1))))
    if min(ar, br) <= 0:
        raise ValueError('Degenerate registration geometry')
    an, bn = (a - ac) / ar, (b - bc) / br
    _, av = np.linalg.eigh(an.T @ an)
    _, bv = np.linalg.eigh(bn.T @ bn)
    candidates = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            R = (bv[:, permutation] * signs) @ av.T
            if np.linalg.det(R) > 0:
                T = np.eye(4)
                T[:3, :3] = R
                candidates.append(T)
    # Avoid a length checker that assumes scale==1. Normalize only for features;
    # RANSAC and subsequent ICP both estimate positive similarity scale.
    o3d.utility.random.seed(seed)
    ca, fa = _features(an, .08)
    cb, fb = _features(bn, .08)
    reg = o3d.pipelines.registration
    ransac = reg.registration_ransac_based_on_feature_matching(
        ca, cb, fa, fb, True, .15, reg.TransformationEstimationPointToPoint(True), 4,
        [], reg.RANSACConvergenceCriteria(3000, .999))
    if ransac.fitness > 0 and np.isfinite(ransac.transformation).all():
        candidates.append(np.asarray(ransac.transformation))
    tree_b = cKDTree(bn)
    scored = []
    for initial in candidates:
        T = _icp(an, bn, initial)
        moved = _apply(an, T)
        forward = tree_b.query(moved)[0]
        reverse = cKDTree(moved).query(bn)[0]
        inlier = min(float(np.mean(forward <= residual_fraction)), float(np.mean(reverse <= residual_fraction)))
        residual = max(float(np.sqrt(np.mean(np.minimum(forward, .25)**2))),
                       float(np.sqrt(np.mean(np.minimum(reverse, .25)**2))))
        scored.append((residual, inlier, T))
    scored.sort(key=lambda x: x[0])
    residual, inlier, best = scored[0]
    if inlier < min_inlier_ratio or residual > residual_fraction:
        raise ValueError(f'Static registration failed mutual consistency: inliers={inlier:.3f}, residual={residual:.6g}')
    best_scale = np.cbrt(np.linalg.det(best[:3, :3]))
    rotation = best[:3, :3] / best_scale
    for other_residual, other_inlier, other in scored[1:]:
        s = np.cbrt(np.linalg.det(other[:3, :3]))
        angle = np.degrees(np.arccos(np.clip((np.trace(rotation.T @ (other[:3, :3] / s)) - 1) / 2, -1, 1)))
        if (other_inlier >= min_inlier_ratio and other_residual <= max(residual * 1.25, residual_fraction * .1)
                and (angle > ambiguity_degrees or np.linalg.norm(other[:3, 3] - best[:3, 3]) > residual_fraction * 2)):
            raise ValueError('Symmetry ambiguity: multiple distinct registrations fit the measured geometry')
    # Independently refit reverse correspondences; do not just invert and claim a test.
    reverse = _icp(bn, an, np.linalg.inv(best))
    cycle = float(np.max(np.linalg.norm(_apply(_apply(an, best), reverse) - an, axis=1)))
    if cycle > 2 * residual_fraction:
        raise ValueError('Static registration failed forward/reverse cycle consistency')
    A, B = np.eye(4), np.eye(4)
    A[:3, :3] /= ar
    A[:3, 3] = -ac / ar
    B[:3, :3] *= br
    B[:3, 3] = bc
    T = B @ best @ A
    return {'transform': T.tolist(), 'scale': float(np.cbrt(np.linalg.det(T[:3, :3]))),
            'checks': {'mutual_inlier_ratio': inlier, 'rms_target_units': residual * br,
                       'cycle_relative': cycle, 'ambiguity': 'no competing tested hypothesis',
                       'hypotheses': len(scored), 'residual_fraction': residual_fraction,
                       'min_inlier_ratio': min_inlier_ratio, 'ransac_fitness': float(ransac.fitness)},
            'method': 'FPFH + RANSAC(with_scaling) + multistart similarity ICP',
            'note': 'Registration consistency is not a surface accuracy or object identity guarantee.'}


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def merge_jobs(handheld_job, static_job, *, fuse_base=False, base_band_m=.003, **registration_config):
    """Return a fresh output set in the static export's metre gauge.

    Static scale-sheet uncertainty is inherited as a spread, not relabelled E3
    calibration. §8 automatic calibrated-metric export remains gated: this output
    is a metric candidate with consistency_only validation unless the static report
    explicitly supplies calibrated status. Optional base fusion requires a static
    evidence sidecar; a static mesh containing unlabelled Poisson faces is refused.
    """
    hh, static = Path(handheld_job).resolve(), Path(static_job).resolve()
    hs, ss = hh / 'output/model.ply', static / 'output/model.ply'
    input_paths = [hs, ss, hh / 'output/evidence.json', static / 'output/report.json', static / 'orient.json']
    if fuse_base:
        input_paths.append(static / 'output/evidence.json')
    input_hashes = {path: sha256(path) for path in input_paths}
    hside, sr = _json(hh / 'output/evidence.json'), _json(static / 'output/report.json')
    scale = sr.get('scale', {})
    uncertainty = scale.get('rel_uncertainty')
    if (not sr.get('scaled') or scale.get('method') != 'aruco' or uncertainty is None
            or not np.isfinite(uncertainty) or uncertainty < 0):
        raise ValueError('Static merge requires metric scale-sheet output with finite measured uncertainty')
    if hside.get('mesh_sha256') != sha256(hs):
        raise ValueError('Handheld measured evidence hash mismatch')
    orient = _json(static / 'orient.json')
    if orient.get('table_offset') is None:
        raise ValueError('Static merge requires a measured table plane')
    M = np.asarray(sr['transform_model_to_output'], float)
    up = np.asarray(orient['up'], float)
    if M.shape != (4, 4) or up.shape != (3,) or not np.isfinite(M).all() or not np.isfinite(up).all() or np.linalg.norm(up) == 0:
        raise ValueError('Invalid static orientation transform')
    # Plane covectors transform by inverse transpose, including translation.
    plane = np.linalg.inv(M).T @ np.r_[up, -float(orient['table_offset'])]
    plane /= np.linalg.norm(plane[:3])
    source, target = load_measured(hs), load_measured(ss)
    hlabels = decode_labels(hside['labels'], len(source.faces))
    if np.any(hlabels == 2):
        source_for_fit = source.submesh([np.flatnonzero(hlabels != 2)], append=True)
    else:
        source_for_fit = source
    fit = register_similarity(source_for_fit, target, **registration_config)
    merged = source.copy()
    merged.apply_transform(np.asarray(fit['transform']))
    provenance = {'handheld_mesh_sha256': input_hashes[hs], 'static_mesh_sha256': input_hashes[ss],
                  'code_sha256': sha256(Path(__file__)),
                  'static_report_sha256': input_hashes[static / 'output/report.json'],
                  'static_orientation_sha256': input_hashes[static / 'orient.json'],
                  'handheld_evidence_sha256': input_hashes[hh / 'output/evidence.json']}
    base_faces = []
    if fuse_base:
        if not np.isfinite(base_band_m) or base_band_m <= 0:
            raise ValueError('Base band must be positive metres')
        static_side = _json(static / 'output/evidence.json')
        if static_side.get('mesh_sha256') != sha256(ss):
            raise ValueError('Static base requires hash-bound measured evidence')
        slabels = decode_labels(static_side['labels'], len(target.faces))
        # Every vertex of a base triangle must lie in the table band.
        height = target.triangles @ plane[:3] + plane[3]
        ids = np.flatnonzero((slabels != 2) & np.all(np.abs(height) <= base_band_m, axis=1))
        if not len(ids):
            raise ValueError('No measured static base faces in the requested table band')
        patch = target.submesh([ids], append=True, repair=False)
        base_faces = list(range(len(merged.faces), len(merged.faces) + len(patch.faces)))
        merged = trimesh.util.concatenate([merged, patch])
        hlabels = np.r_[hlabels, slabels[ids]]
        provenance['static_base_source_face_ids'] = ids.tolist()
        provenance['static_evidence_sha256'] = sha256(static / 'output/evidence.json')
    inherited = float(uncertainty)
    calibrated = scale.get('validation_status') == 'calibrated'
    info = {'scale_source': 'static_merge', 'scale_status': 'metric' if calibrated else 'unscaled',
            'validation_status': 'calibrated' if calibrated else 'consistency_only',
            'meters_per_input_unit': fit['scale'], 'inherited_rel_uncertainty': inherited,
            'uncertainty_kind': 'static scale-sheet relative spread; registration residual reported separately',
            'static_scale': scale, 'candidate_units': 'm',
            'note': 'Static scale-sheet uncertainty is inherited, not proof of handheld surface accuracy.'}
    report = {'mesh_kind': 'static_merge_alternative', 'scale': info, 'registration': fit,
              'orientation': {'up': plane[:3].tolist(), 'table_offset': float(-plane[3]), 'source': 'static_merge'},
              'provenance': provenance, 'base_faces': base_faces, 'output_units': 'm',
              'promoted': False, 'real_size_ar': calibrated, 'scaled': calibrated,
              'note': 'New output set only. The selected handheld measured revision is unchanged. No seam remeshing; base triangles retain static provenance.'}
    parent = hh / 'alternatives/static_merge'
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / uuid.uuid4().hex[:16]
    with tempfile.TemporaryDirectory(prefix='.merge-', dir=parent) as tmp:
        stage = Path(tmp) / 'output'
        stage.mkdir()
        merged.face_attributes['evidence'] = hlabels
        merged.export(stage / 'model.ply', include_attributes=True)
        merged.export(stage / 'model.glb')
        atomic_json(stage / 'evidence.json', {'mesh_sha256': sha256(stage / 'model.ply'),
                    'labels': encode_labels(hlabels), 'provenance': provenance,
                    'static_base_faces': base_faces, 'note': 'Labels transferred with rigid/similarity geometry; no filled seam faces.'})
        atomic_json(stage / 'scale.json', info)
        atomic_json(stage / 'orient.json', report['orientation'])
        report['file_hashes'] = {p.name: sha256(p) for p in stage.iterdir()}
        atomic_json(stage / 'report.json', report)
        if any(sha256(path) != digest for path, digest in input_hashes.items()):
            raise ValueError('Input mesh/evidence/calibration changed while merging; result not published')
        stage.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('handheld_job', type=Path)
    parser.add_argument('static_job', type=Path)
    parser.add_argument('--fuse-base', action='store_true')
    args = parser.parse_args()
    print(merge_jobs(args.handheld_job, args.static_job, fuse_base=args.fuse_base))


if __name__ == '__main__':
    main()
