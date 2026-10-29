"""Phase 2 joins: proposals are similarities B -> A; insufficient evidence abstains.

Runner integration (runner.py intentionally untouched): remove ``join`` and
``join_options`` from the runner config before its existing validation, then after
``run_poses`` publication call ``join_components(job_dir, result,
config=join_options)`` if join is true. Return/expose that candidate revision;
NEVER call write_selected automatically. Existing selected poses remain pinned.

``join_recordings`` publishes in job A; foreign components have geometry and
source references, but no local frame IDs. It is an association for review, not
a dense-ready combined recording. Importing/recalibrating foreign images is a
separate operation. This prevents local frame-ID collisions from corrupting dense.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .contract import (PoseResult, backend_block, canonical_json, read_revision,
                       resolve_selected, revision_path, similarity_problem, write_revision)

DEFAULTS = dict(max_points=2500, ransac_iterations=4000, ransac_runs=2,
                min_inlier_ratio=.55, distance_fraction=.025, uncertainty_fraction=.008,
                sigma_multiplier=3., max_relative_scale_uncertainty=.15,
                mutual_fraction=.025, ambiguity_fraction=.035, ambiguity_cost_ratio=1.5,
                max_free_fraction=.02, min_image_points=30, min_image_frames=2,
                min_image_agreement=.8, seed=7, foundationpose=True)


@dataclass
class Candidate:
    T: np.ndarray
    method: str = 'fpfh_ransac_scale_icp'
    cost: float = float('inf')
    inlier_ratio: float = 0.
    diagnostics: dict = field(default_factory=dict)


def _config(config=None):
    cfg = {**DEFAULTS, **(config or {})}
    unknown = set(cfg) - set(DEFAULTS) - {'geometry', 'foundationpose_config'}
    if unknown:
        raise ValueError(f'unknown join options: {sorted(unknown)}')
    for key, default in DEFAULTS.items():
        if isinstance(default, bool):
            if not isinstance(cfg[key], bool):
                raise ValueError(f'{key} must be boolean')
        elif not isinstance(cfg[key], (int, float)) or not np.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f'invalid join option {key}')
        elif isinstance(default, int) and (isinstance(cfg[key], bool) or int(cfg[key]) != cfg[key]):
            raise ValueError(f'{key} must be an integer')
    if cfg['max_points'] < 30 or cfg['ransac_iterations'] < 1 or cfg['ransac_runs'] < 1:
        raise ValueError('registration budgets must be positive (max_points >=30)')
    for key in ('min_inlier_ratio', 'max_free_fraction', 'min_image_agreement'):
        if not 0 < cfg[key] <= 1:
            raise ValueError(f'{key} must be in (0,1]')
    if cfg['min_image_frames'] < 2 or cfg['min_image_points'] < 3:
        raise ValueError('image checks need at least two frames and three points')
    for key in ('distance_fraction', 'uncertainty_fraction', 'sigma_multiplier', 'mutual_fraction', 'ambiguity_fraction'):
        if cfg[key] <= 0:
            raise ValueError(f'{key} must be positive')
    return cfg


def _points(points, cap=None):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or len(points) < 6:
        raise ValueError('geometry must contain at least six finite Nx3 points')
    if np.linalg.matrix_rank(points - points.mean(0)) < 2:
        raise ValueError('degenerate component geometry')
    if cap and len(points) > cap:
        points = points[np.random.default_rng(0).choice(len(points), cap, replace=False)]
    return points


def apply_transform(points, T):
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


def _extent(points):
    return max(float(np.linalg.norm(np.ptp(points, axis=0))), 1e-12)


def _fit(source, target):
    """Positive Umeyama similarity; correspondences supplied by RANSAC/ICP."""
    a, b = source.mean(0), target.mean(0)
    x, y = source-a, target-b
    U, d, Vt = np.linalg.svd(y.T @ x / len(x))
    sign = np.array([1., 1., np.linalg.det(U @ Vt)])
    R = (U * sign) @ Vt
    scale = float(np.dot(d, sign) / max(np.mean(np.sum(x*x, axis=1)), 1e-30))
    T = np.eye(4)
    T[:3, :3] = scale * R
    T[:3, 3] = b - scale * R @ a
    return T


def _score(source, target, T, threshold):
    moved = apply_transform(source, T)
    d1 = cKDTree(target).query(moved)[0]
    d2 = cKDTree(moved).query(target)[0]
    f = min(float(np.mean(d1 <= threshold)), float(np.mean(d2 <= threshold)))
    distances = np.concatenate([d1[d1 <= threshold], d2[d2 <= threshold]])
    rmse = float(np.sqrt(np.mean(distances**2))) if len(distances) else float('inf')
    return rmse, f


def _icp(source, target, initial, threshold):
    T = initial.copy()
    tree = cKDTree(target)
    for distance in (threshold*4, threshold*2, threshold):
        for _ in range(45):
            moved = apply_transform(source, T)
            d, idx = tree.query(moved)
            good = d < distance
            if good.sum() < 6:
                break
            next_T = _fit(source[good], target[idx[good]])
            if similarity_problem(next_T) or not .05 < np.linalg.norm(next_T[:3, 0]) / np.linalg.norm(initial[:3, 0]) < 20:
                break
            change = np.max(np.abs(next_T-T))
            T = next_T
            if change < 1e-9:
                break
    return T


def geometric_candidates(source, target, *, scale_hint=None, config=None, seed=None):
    """Independently fit source -> target with FPFH/RANSAC + similarity ICP.

    Normalize shape extents before FPFH so neighbourhoods are gauge invariant.
    RANSAC uses with_scaling=True and no rigid edge-length checker. PCA starts
    expose competing symmetric minima instead of hiding all but one winner.
    The scale hint is target-units/source-unit (s_source / s_target).
    """
    import open3d as o3d
    cfg = _config(config)
    source, target = _points(source, cfg['max_points']), _points(target, cfg['max_points'])
    cs, ct = source.mean(0), target.mean(0)
    es, et = _extent(source), _extent(target)
    ns, nt = (source-cs)/es, (target-ct)/et
    registration = o3d.pipelines.registration
    def feature(p):
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.10, max_nn=30))
        cloud.orient_normals_towards_camera_location(np.array([0., 0., 10.]))
        return cloud, registration.compute_fpfh_feature(cloud, o3d.geometry.KDTreeSearchParamHybrid(radius=.23, max_nn=80))
    ps, fs = feature(ns)
    pt, ft = feature(nt)
    initial = []
    for i in range(cfg['ransac_runs']):
        o3d.utility.random.seed((cfg['seed'] if seed is None else seed) + i)
        found = registration.registration_ransac_based_on_feature_matching(
            ps, pt, fs, ft, False, .07,
            registration.TransformationEstimationPointToPoint(with_scaling=True), 4,
            [registration.CorrespondenceCheckerBasedOnDistance(.07)],
            registration.RANSACConvergenceCriteria(cfg['ransac_iterations'], .999))
        T = np.asarray(found.transformation).copy()
        if similarity_problem(T) is None:
            T[:3, 3] = ct + et*T[:3, 3] - (et/es)*T[:3, :3] @ cs
            T[:3, :3] *= et/es
            initial.append((T, 'fpfh_ransac_scale_icp'))
    _, vs = np.linalg.eigh(np.cov(ns.T))
    _, vt = np.linalg.eigh(np.cov(nt.T))
    scales = [et/es]
    if scale_hint is not None:
        if not np.isfinite(scale_hint) or scale_hint <= 0:
            raise ValueError('scale_hint must be positive')
        scales.append(float(scale_hint))
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            R = (vt[:, perm] * signs) @ vs.T
            if np.linalg.det(R) < 0:
                continue
            for scale in scales:
                T = np.eye(4)
                T[:3, :3] = scale * R
                T[:3, 3] = ct - T[:3, :3] @ cs
                initial.append((T, 'pca_multistart_scale_icp'))
    threshold = cfg['distance_fraction'] * et
    candidates = []
    for T, method in initial:
        T = _icp(source, target, T, threshold)
        if similarity_problem(T):
            continue
        cost, inliers = _score(source, target, T, threshold)
        if inliers < cfg['min_inlier_ratio'] or not np.isfinite(cost):
            continue
        if any(np.sqrt(np.mean(np.sum((apply_transform(source, T)-apply_transform(source, c.T))**2, axis=1))) < et*.002 for c in candidates):
            continue
        candidates.append(Candidate(T, method, cost, inliers))
    return sorted(candidates, key=lambda c: (c.cost / max(c.inlier_ratio, 1e-9), -c.inlier_ratio))


def symmetry_ambiguity(candidates, source, target, *, config=None):
    cfg = _config(config)
    if not candidates:
        return {'ambiguous': False, 'alternatives': 0, 'searched': 0}
    best = candidates[0]
    extent = _extent(target)
    # Sampling/noise floor allows exact and near-symmetric solutions to compete.
    cutoff = max(best.cost * cfg['ambiguity_cost_ratio'], extent * .001)
    alternatives = []
    for c in candidates[1:]:
        displacement = float(np.sqrt(np.mean(np.sum((apply_transform(source, c.T)-apply_transform(source, best.T))**2, axis=1))))
        if c.cost <= cutoff and c.inlier_ratio >= best.inlier_ratio-.05 and displacement > cfg['ambiguity_fraction']*extent:
            alternatives.append({'cost': c.cost, 'displacement': displacement, 'T': c.T.reshape(-1).tolist()})
    return {'ambiguous': bool(alternatives), 'alternatives': alternatives, 'searched': len(candidates)}


def _image_check(points, samples, scale, geom_cfg, cfg):
    from ..coarse_model import project, tolerance
    if scale is None or not samples:
        return {'ok': False, 'reason': 'missing scale or trusted frames', 'points': 0, 'frames': 0}
    total = agree = frames = 0
    details = []
    for sample in samples:
        u, v, z, inside = project(points, sample.K, sample.T, sample.depth.shape)
        # Z-buffer the candidate; hidden back surfaces are not evidence against it.
        indices = np.flatnonzero(inside)
        order = indices[np.argsort(z[indices])]
        pixels = v[order]*sample.depth.shape[1]+u[order]
        _, first = np.unique(pixels, return_index=True)
        indices = order[first]
        u, v, z = u[indices], v[indices], z[indices]
        observed = sample.depth[v, u]/scale['meters_per_unit']
        tol = tolerance(sample, scale, 0., geom_cfg)[v, u]
        usable = sample.valid[v, u] & np.isfinite(observed) & (observed > 0)
        if sample.conf is not None:
            usable &= sample.conf[v, u] > 0
        labels = sample.labels[v, u]
        usable &= (labels == 0) | (labels == 1)
        # Target depth closer than the candidate is self-occlusion, hence unknown.
        usable &= ~((labels == 1) & (observed + tol < z))
        good = usable & (labels == 1) & (np.abs(z-observed) <= tol)
        n, a = int(usable.sum()), int(good.sum())
        total += n
        agree += a
        if n >= cfg['min_image_points'] and a/max(n, 1) >= cfg['min_image_agreement']:
            frames += 1
        details.append({'id': sample.id, 'points': n, 'agree': a})
    ratio = agree/max(total, 1)
    return {'ok': total >= cfg['min_image_points'] and frames >= cfg['min_image_frames'] and ratio >= cfg['min_image_agreement'],
            'points': total, 'frames': frames, 'agreement': ratio, 'per_frame': details}


def check_candidate(source, target, candidate, *, reverse=None, candidates=None,
                    source_model=None, target_model=None, source_samples=(), target_samples=(),
                    source_scale=None, target_scale=None, uncertainty=None, config=None):
    """Every required check must pass. Unknown evidence is never converted to true."""
    from ..geomcheck import DEFAULTS as GEOM_DEFAULTS
    cfg = _config(config)
    gc = {**GEOM_DEFAULTS, **cfg.get('geometry', {})}
    source, target = _points(source), _points(target)
    why = similarity_problem(candidate.T)
    if why:
        return {'accepted': False, 'reasons': ['invalid_similarity'], 'invalid_similarity': why}
    T = candidate.T
    extent = _extent(target)
    residual, inlier = _score(source, target, T, extent*cfg['distance_fraction'])
    sigma = cfg['uncertainty_fraction']*extent if uncertainty is None else float(uncertainty)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError('uncertainty must be finite and nonnegative, in target units')
    checks = {'inlier_ratio': {'ok': inlier >= cfg['min_inlier_ratio'], 'value': inlier},
              'residual': {'ok': residual <= cfg['sigma_multiplier']*sigma, 'rmse': residual if np.isfinite(residual) else None, 'sigma_units': sigma}}
    cycle = None
    if reverse is not None and similarity_problem(reverse.T) is None:
        cycle = float(np.sqrt(np.mean(np.sum((apply_transform(target, T @ reverse.T)-target)**2, axis=1))))
    checks['mutual_consistency'] = {'ok': cycle is not None and cycle <= cfg['mutual_fraction']*extent, 'cycle_rmse_units': cycle}
    ambiguity = symmetry_ambiguity(candidates or [candidate], source, target, config=cfg)
    # The caller must supply a searched candidate set, not just a claimed optimum.
    checks['symmetry'] = {'ok': candidates is not None and not ambiguity['ambiguous'], **ambiguity}
    fractions = []
    supported = True
    for model, points in ((target_model, apply_transform(source, T)), (source_model, apply_transform(target, np.linalg.inv(T)))):
        if model is None or len(model.samples) < max(gc['min_views'], gc['min_free_views']):
            supported = False
            continue
        fractions.append(float(np.mean(model.observed_free(points))))
    checks['free_space'] = {'ok': supported and len(fractions) == 2 and max(fractions) <= cfg['max_free_fraction'], 'conflict_fractions': fractions, 'supported': supported}
    checks['image_evidence'] = {'source': _image_check(apply_transform(target, np.linalg.inv(T)), source_samples, source_scale, gc, cfg),
                                'target': _image_check(apply_transform(source, T), target_samples, target_scale, gc, cfg)}
    checks['image_evidence']['ok'] = all(checks['image_evidence'][key]['ok'] for key in ('source', 'target'))
    reasons = [key for key, value in checks.items() if not value['ok']]
    return {**checks, 'reasons': reasons, 'accepted': not reasons}


def _resolve(job, revision):
    if isinstance(revision, PoseResult):
        result = revision
        if not result.revision:
            raise ValueError('join input must be a published revision')
        return read_revision(job/'poses', result.backend['name'], result.revision)
    if revision is None:
        return resolve_selected(job/'poses')
    path = Path(revision)
    if not path.is_file():
        # A bare revision hash is only accepted when it is unambiguous.
        matches = list((job/'poses').glob(f'*/{revision}/poses.json')) if len(str(revision)) == 16 and all(c in '0123456789abcdef' for c in str(revision)) else []
        if len(matches) != 1:
            raise ValueError('pose_revision must be a PoseResult, poses.json path or unique revision hash')
        path = matches[0]
    result = PoseResult.read(path)
    return read_revision(job/'poses', result.backend['name'], result.revision)


def _scale(result, component, cfg):
    value = result.component_scale(component)
    s, sigma = value.get('provisional_meters_per_unit'), value.get('uncertainty')
    if s is None or sigma is None or s <= 0 or sigma/s > cfg['max_relative_scale_uncertainty']:
        return None
    return {'status': 'observable', 'meters_per_unit': s, 'uncertainty': sigma}


def _context(job, result, config):
    from ..coarse_model import CoarseModel
    from ..geomcheck import DEFAULTS as GEOM_DEFAULTS, _load_samples, _read_geometry, scale_for_fold
    gc = {**GEOM_DEFAULTS, **config.get('geometry', {})}
    masks = _mask_directory(job, result)
    samples, _ = _load_samples(job, result, masks, gc) if masks else ([], {})
    output = {}
    for comp in result.components:
        points = _read_geometry(job, result, comp, gc)
        selected = [s for s in samples if s.metadata['component'] == comp.id]
        scale = _scale(result, comp.id, config)
        if scale is None and len(points) and selected:
            fitted = scale_for_fold(selected, points, gc)
            if fitted['status'] == 'observable':
                scale = fitted
        for s in selected:
            if scale:
                s.motion_m_s = max(s.motion_m_s, s.metadata.get('pose_motion_units_s', 0)*scale['meters_per_unit'])
        model = CoarseModel(selected, scale, gc) if selected and scale else None
        if len(points) < 6 and model is not None and model.scene is not None:
            from .foundationpose import mesh_from_tsdf
            try:
                points = np.asarray(mesh_from_tsdf(model).vertices)
            except ValueError:
                pass  # No connected surface: retained as insufficient geometry.
        # Only distinct, timing-qualified rays can corroborate a join.
        output[comp.id] = dict(points=points, samples=model.samples if model else [], scale=scale, model=model,
                               job=job, result=result, component=comp.id)
    return output


def _mask_directory(job, result):
    """Use the pose input's immutable labels, never silently a newer mask run."""
    from ..provenance import mask_directory
    path = revision_path(job/'poses', result.backend['name'], result.revision).parent/'revision.json'
    provenance = json.loads(path.read_text())
    inputs = provenance.get('input_fingerprint', {})
    roots = set()
    if isinstance(inputs, dict):
        for relative in inputs:
            parts = Path(relative).parts
            if len(parts) >= 4 and parts[:2] == ('hh', 'masks') and len(parts[2]) == 16:
                roots.add(job.joinpath(*parts[:3]))
    if len(roots) > 1:
        raise ValueError('pose inputs reference multiple mask revisions')
    if roots:
        selected = roots.pop()
        if not selected.is_dir():
            raise ValueError('the pose input mask revision is no longer available')
        return selected
    # Joined revisions record their complete evidence source in backend config.
    sources = result.backend.get('config', {}).get('sources', [])
    if sources and sources[0].get('mask_revision'):
        selected = job/'hh/masks'/sources[0]['mask_revision']
        if not selected.is_dir():
            raise ValueError('the joined revision mask evidence is no longer available')
        return selected
    return mask_directory(job)


def _source(job, result):
    from ..provenance import sha256
    masks = _mask_directory(job, result)
    paths = [job/'hh/frames.json', job/'hh/camera.json']
    for f in result.frames:
        if f.valid:
            paths += [job/f'hh/depth/f_{f.id:06d}.npz', job/f'images/f_{f.id:06d}.jpg']
            if masks:
                paths.append(masks/f'labels/f_{f.id:06d}.png')
    if masks:
        paths += [masks/'report.json', masks/'events.jsonl']
    hashes = {p.relative_to(job).as_posix(): sha256(p) if p.exists() else None for p in paths}
    return {'job': str(job), 'backend': result.backend['name'], 'revision': result.revision,
            'mask_revision': masks.name if masks else None, 'evidence_sha256': hashes}


def _pair(a, b, cfg, probe):
    """a target, b source. Never obtain the reverse by merely inverting forward."""
    try:
        source, target = _points(b['points'], cfg['max_points']), _points(a['points'], cfg['max_points'])
    except ValueError as exc:
        return dict(T=np.eye(4).reshape(-1).tolist(), method='none', accepted=False,
                    checks={'reasons': ['insufficient_geometry'], 'detail': str(exc), 'foundationpose': probe})
    hint = b['scale']['meters_per_unit']/a['scale']['meters_per_unit'] if a['scale'] and b['scale'] else None
    candidates = geometric_candidates(source, target, scale_hint=hint, config=cfg)
    reverse = geometric_candidates(target, source, scale_hint=1/hint if hint else None, config=cfg, seed=cfg['seed']+100)
    fp_report = dict(probe)
    if probe.get('ok') and hint:
        from .foundationpose import register_component
        try:
            fp = register_component(a, b, config=cfg.get('foundationpose_config'))
            fp_report['registration'] = fp
            if fp['consistency']['ok']:
                T = np.array(fp['T']).reshape(4, 4)
                cost, inliers = _score(source, target, T, cfg['distance_fraction']*_extent(target))
                if np.isfinite(cost):
                    candidates.append(Candidate(T, 'foundationpose', cost, inliers, fp['consistency']))
                    candidates.sort(key=lambda c: c.cost/max(c.inlier_ratio, 1e-9))
        except (RuntimeError, OSError, ValueError) as exc:
            fp_report['registration'] = {'status': 'not evaluated', 'reason': str(exc)}
    if not candidates:
        return dict(T=np.eye(4).reshape(-1).tolist(), method='none', accepted=False,
                    checks={'reasons': ['no_geometric_candidate'], 'foundationpose': fp_report})
    best = candidates[0]
    checks = check_candidate(source, target, best, reverse=reverse[0] if reverse else None,
                             candidates=candidates, source_model=b['model'], target_model=a['model'],
                             source_samples=b['samples'], target_samples=a['samples'],
                             source_scale=b['scale'], target_scale=a['scale'], config=cfg)
    checks['foundationpose'] = fp_report
    return dict(T=best.T.reshape(-1).tolist(), method=best.method, checks=checks, accepted=checks['accepted'])


def _artifacts(job, result, prefix=''):
    base = revision_path(job/'poses', result.backend['name'], result.revision).parent
    return {prefix+p.relative_to(base).as_posix(): p for p in base.rglob('*')
            if p.is_file() and p.name not in ('poses.json', 'revision.json')}


def _publish(job, out, sources, config, artifacts):
    from .. import provenance
    from ..provenance import sha256
    for source in sources:
        for relative, digest in source['evidence_sha256'].items():
            path = Path(source['job'])/relative
            if (sha256(path) if path.exists() else None) != digest:
                raise ValueError('join evidence changed during registration; retry on stable inputs')
    out.backend = backend_block('joined', '1', {'join': config, 'sources': sources})
    out.revision = None
    for c in out.components:
        c.revision = None
    from . import foundationpose
    import open3d as o3d
    digest = hashlib.sha256(canonical_json({'server': provenance.code_version(),
        'scripts': {p.relative_to(foundationpose.SCRIPTS).as_posix(): sha256(p)
                    for p in sorted(foundationpose.SCRIPTS.rglob('*')) if p.is_file()
                    and (p.suffix in ('.py', '.patch', '.ps1', '.sh') or p.name in ('Dockerfile', '.dockerignore'))}}).encode()).hexdigest()
    # Preserve all existing revisions, including the original joined input.
    keep = 1 + len(list((job/'poses/joined').glob('*/poses.json')))
    write_revision(out, job/'poses', input_fingerprint=sources,
                   model_revisions={'open3d': o3d.__version__, 'foundationpose': foundationpose.UPSTREAM_COMMIT},
                   code_version=digest, artifacts=artifacts, keep=keep)
    return out


def join_components(job_dir, pose_revision=None, *, pairs=None, config=None):
    """Publish evaluated component joins in a NEW ``joined`` pose revision.

    ``pairs`` are (from_component, to_component); by default every unordered
    pair is tested once. No original poses, geometries or selection are changed.
    Returns PoseResult; the immutable path is contract.revision_path(...).
    """
    from .foundationpose import probe_environment
    job, cfg = Path(job_dir).resolve(), _config(config)
    result = _resolve(job, pose_revision)
    source = _source(job, result)
    contexts = _context(job, result, cfg)
    pairs = list(pairs) if pairs is not None else [(b, a) for a, b in itertools.combinations(sorted(contexts), 2)]
    for b, a in pairs:
        if b == a or b not in contexts or a not in contexts:
            raise ValueError('join pairs must name two distinct existing components')
    probe = probe_environment(cfg.get('foundationpose_config')) if cfg['foundationpose'] and pairs else {'ok': False, 'status': 'not evaluated — disabled or no pairs'}
    out = copy.deepcopy(result)
    for b, a in pairs:
        out.joins.append({'from': b, 'to': a, **_pair(contexts[a], contexts[b], cfg, probe)})
    return _publish(job, out, [source], cfg, _artifacts(job, result))


def join_recordings(job_a, job_b, pose_revision_a=None, pose_revision_b=None, *, config=None):
    """Associate recordings without rewriting either or aliasing their frame IDs.

    Foreign geometry is copied into A's new joined revision; original source
    revision/component references are retained in diagnostics and checks.
    Foreign components have zero local frames; dense/export must resolve sources.
    """
    from .foundationpose import probe_environment
    ja, jb, cfg = Path(job_a).resolve(), Path(job_b).resolve(), _config(config)
    if ja == jb:
        raise ValueError('use join_components for a single recording')
    a, b = _resolve(ja, pose_revision_a), _resolve(jb, pose_revision_b)
    sources = [_source(ja, a), _source(jb, b)]
    ca, cb = _context(ja, a, cfg), _context(jb, b, cfg)
    out = copy.deepcopy(a)
    artifacts = _artifacts(ja, a)
    prefix = f'external/{b.revision}/'
    artifacts.update(_artifacts(jb, b, prefix))
    remap = {c.id: max([v.id for v in a.components], default=-1)+1+i for i, c in enumerate(b.components)}
    for comp in b.components:
        c = copy.deepcopy(comp)
        c.id, c.frames = remap[comp.id], 0
        c.object_frame = f'external/{b.revision}/{comp.id}'
        c.diagnostics = {'source': {**sources[1], 'component': comp.id}, 'association_only': True}
        if c.geometry:
            c.geometry['file'] = prefix+c.geometry['file']
        out.components.append(c)
    probe = probe_environment(cfg.get('foundationpose_config')) if cfg['foundationpose'] else {'ok': False, 'status': 'not evaluated — disabled'}
    for target, source in itertools.product(sorted(ca), sorted(cb)):
        join = _pair(ca[target], cb[source], cfg, probe)
        join['checks']['source_recordings'] = sources
        out.joins.append({'from': remap[source], 'to': target, **join})
    return _publish(ja, out, sources, cfg, artifacts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--with', dest='other', type=Path)
    parser.add_argument('--revision')
    parser.add_argument('--other-revision')
    parser.add_argument('--config', type=Path, help='join option JSON')
    parser.add_argument('--no-foundationpose', action='store_true')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text()) if args.config else {}
    if args.no_foundationpose:
        cfg['foundationpose'] = False
    try:
        if args.other:
            result = join_recordings(args.job, args.other, args.revision, args.other_revision, config=cfg)
        else:
            result = join_components(args.job, args.revision, config=cfg)
        print(canonical_json({'revision': result.revision, 'path': str(revision_path(args.job/'poses', 'joined', result.revision)),
                              'accepted': sum(j['accepted'] for j in result.joins), 'joins': result.joins}))
        return 0
    except (ValueError, OSError) as exc:
        parser.exit(2, f'join: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
