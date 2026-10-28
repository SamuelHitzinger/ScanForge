"""On-demand Phase 3 validation and single-use acceptance against a frozen map.

CLI: python -m scanforge_server.handheld.consistency JOB [--block-size 8]
API: run_validation(job) -> hh/consistency/<revision>/report.json;
acceptance(job, candidate_estimate_revision, validation_revision=...) evaluates
the frozen TEST split exactly once for this recording. A second attempt needs a
new independently recorded job/rescan. A rescan can run this same protocol on its
own recording; cross-recording alignment is not guessed here.

The runner/API can call these after export, outside the Phase 1 stage list.
Candidate estimates must use the same component coordinate frame. Inferred mesh
acceptance never promotes geometry into the measured layer. Test payloads are not
decoded before acceptance; record.verify_recording still hashes all raw bytes.

Fault scores are explicit, uncalibrated likelihood-style heuristics, not learned
probabilities or causal proof. Missing surfaces, symmetry and coupled faults can
be ambiguous. A failed registration is insufficient evidence, never a made-up pose.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import record
from .provenance import atomic_json, sha256


def freeze_splits(job_dir, *, block_size=8, guard_s=0.):
    """Freeze temporal blocks of tracking-only frames; no image/depth loading.

    Alternating whole blocks go to validation/test. Optional boundary guards drop
    frames rather than sharing nearby observations across sets. One split per job;
    changed selection/config is refused, never silently re-split after evaluation.
    """
    recording = record.verify_recording(job_dir)
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    if not np.isfinite(guard_s) or guard_s < 0:
        raise ValueError('guard_s must be finite and nonnegative')
    job = Path(job_dir)
    table = record.read_json(job / 'hh/frames.json')
    metadata = [dict(id=int(f['id']), t=float(f['t']), track=bool(f['use'].get('track')),
                     pose=bool(f['use'].get('pose'))) for f in table['frames']]
    if len({f['id'] for f in metadata}) != len(metadata) or not all(np.isfinite(f['t']) for f in metadata):
        raise ValueError('Invalid frame table')
    signature = record.digest(metadata)
    # Integrity hashing is not test evaluation. Freeze adapter outputs too: raw
    # recording integrity alone cannot detect a replaced derived depth/image.
    observation_hashes = {folder: record.tree_hashes(job / folder)
                          for folder in ('hh/track', 'hh/depth', 'images')}
    for name in ('hh/camera.json', 'hh/spaces.json'):
        if (job / name).exists():
            observation_hashes[name] = sha256(job / name)
    path = job / 'hh/consistency/splits.json'
    if path.exists():
        split = record.read_json(path)
        expected = record.digest({k: v for k, v in split.items() if k != 'sha256'})
        if (split.get('sha256') != expected or split['frame_table_sha256'] != signature or
                split['recording_sha256'] != recording['sha256'] or split['block_size'] != block_size or
                split['guard_s'] != guard_s or split.get('observation_sha256') != record.digest(observation_hashes)):
            raise ValueError('frozen split changed; use a new independent recording')
        return split
    eligible = sorted((f for f in metadata if f['track'] and not f['pose']), key=lambda f: (f['t'], f['id']))
    blocks = [eligible[i:i + block_size] for i in range(0, len(eligible), block_size)]
    boundaries = [(a[-1]['t'] + b[0]['t']) / 2 for a, b in zip(blocks, blocks[1:])]
    validation, test, excluded = [], [], []
    for i, block in enumerate(blocks):
        for f in block:
            if any(abs(f['t'] - boundary) < guard_s for boundary in boundaries):
                excluded.append(f['id'])
            else:
                (validation if i % 2 == 0 else test).append(f['id'])
    if not validation or not test:
        raise ValueError('Insufficient tracking-only temporal blocks for validation and test')
    split = dict(version=1, validation=validation, test=test, excluded_guard=excluded,
                 blocks=[[f['id'] for f in b] for b in blocks], block_size=block_size, guard_s=guard_s,
                 frame_table_sha256=signature, recording_sha256=recording['sha256'],
                 observation_sha256=record.digest(observation_hashes))
    split['sha256'] = record.digest(split)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents concurrent callers publishing different splits.
    with path.open('x', encoding='utf-8') as stream:
        json.dump(split, stream, sort_keys=True, allow_nan=False)
    return split


def register_pnp(points, pixels, K, *, reprojection_threshold=3., min_inliers=12):
    """Register one held-out camera against immutable 3-D points; no map BA."""
    points, pixels, K = np.asarray(points, float), np.asarray(pixels, float), np.asarray(K, float).reshape(3, 3)
    fail = dict(registered=False, T_CO=None, inliers=0, matches=len(points), reprojection_px=None,
                reason='insufficient spatially spread fixed-map correspondences')
    if len(points) < min_inliers or points.shape != (len(pixels), 3) or pixels.shape != (len(points), 2):
        return fail
    if not np.isfinite(points).all() or not np.isfinite(pixels).all():
        return fail
    ok, rvec, tvec, indices = cv2.solvePnPRansac(points, pixels, K, None, iterationsCount=1000,
                reprojectionError=reprojection_threshold, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or indices is None or len(indices) < min_inliers:
        return fail
    ids = indices.ravel()
    if np.linalg.eigvalsh(np.cov(pixels[ids].T))[0] < 4:
        return fail
    rvec, tvec = cv2.solvePnPRefineLM(points[ids], pixels[ids], K, None, rvec, tvec)
    projected, _ = cv2.projectPoints(points[ids], rvec, tvec, K, None)
    residual = np.linalg.norm(projected.reshape(-1, 2) - pixels[ids], axis=1)
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rvec)[0]; T[:3, 3] = tvec.ravel()
    if np.any((points[ids] @ T[:3, :3].T + T[:3, 3])[:, 2] <= 0):
        return fail
    return dict(registered=True, T_CO=T.tolist(), inliers=len(ids), matches=len(points),
                reprojection_px=float(np.sqrt(np.mean(residual**2))), reason=None)


def frame_residuals(labels, sensor_depth, rendered_depth, tolerance, *,
                    reprojection_px, inliers, matches, valid=None):
    """Residuals on the same pixel grid; depth and tolerance share model units."""
    labels, depth, rendered = np.asarray(labels), np.asarray(sensor_depth), np.asarray(rendered_depth)
    if labels.shape != depth.shape or depth.shape != rendered.shape or depth.ndim != 2:
        raise ValueError('Residual arrays must share a 2-D grid')
    tol = np.broadcast_to(np.asarray(tolerance, float), depth.shape)
    eligible = labels < 2
    target, silhouette = (labels == 1) & eligible, (rendered > 0) & np.isfinite(rendered) & eligible
    union = target | silhouette
    mismatch = target ^ silhouette
    n = int(union.sum())
    mask_error = float(mismatch.sum() / max(1, n))
    boundary = cv2.dilate(silhouette.astype(np.uint8), np.ones((7, 7), np.uint8)) != cv2.erode(
        silhouette.astype(np.uint8), np.ones((7, 7), np.uint8))
    shifted_error, shift_px = mask_error, 0.
    if target.any() and silhouette.any():
        shift, response = cv2.phaseCorrelate(silhouette.astype(np.float32), target.astype(np.float32))
        if response > .1 and np.isfinite(shift).all():
            shifted = cv2.warpAffine(silhouette.astype(np.uint8), np.array([[1., 0, shift[0]], [0, 1., shift[1]]]),
                                    (depth.shape[1], depth.shape[0]), flags=cv2.INTER_NEAREST).astype(bool) & eligible
            shifted_error = float(np.count_nonzero(shifted ^ target) / max(1, np.count_nonzero(shifted | target)))
            shift_px = float(np.linalg.norm(shift))
    good = target & silhouette & np.isfinite(depth) & (depth > 0) & np.isfinite(tol) & (tol > 0)
    if valid is not None:
        good &= np.asarray(valid, bool)
    normalized = (depth[good] - rendered[good]) / tol[good]
    bias = float(np.median(normalized)) if len(normalized) else None
    return dict(evaluable_pixels=n, depth_pixels=int(good.sum()), mask_error=mask_error,
                silhouette_shift_px=shift_px, aligned_mask_error=shifted_error,
                boundary_mismatch_fraction=float((mismatch & boundary).sum() / max(1, mismatch.sum())),
                depth_bad_fraction=float(np.mean(np.abs(normalized) > 1)) if len(normalized) else None,
                depth_bias_sigma=bias,
                depth_noise_sigma=float(1.4826 * np.median(np.abs(normalized - bias))) if len(normalized) else None,
                reprojection_px=float(reprojection_px) if reprojection_px is not None else None,
                registration_inliers=int(inliers), registration_matches=int(matches),
                inlier_fraction=float(inliers / max(1, matches)))


def attribute_fault(residuals, *, ambiguity_margin=.2):
    """Uncalibrated pattern scores. Close plausible explanations stay ambiguous."""
    r = residuals
    result = dict(scores=dict(pose=0., mask=0., depth=0.), calibrated_probabilities=False,
                  fault='insufficient_evidence', hypotheses=[], ambiguity_margin=ambiguity_margin)
    if r.get('evaluable_pixels', 0) < 20 or r.get('registration_inliers', 0) < 6:
        return result
    mask = min(1., r['mask_error'] / .15)
    aligned = min(1., r['aligned_mask_error'] / .10)
    depth = r.get('depth_bad_fraction') or 0.
    reproj = max(min(1., (r.get('reprojection_px') or 0.) / 4.),
                 max(0., 1 - r.get('inlier_fraction', 1.)))
    shift = min(1., r['silhouette_shift_px'] / 4.)
    coherent = shift * max(0., 1 - r['aligned_mask_error'] / max(r['mask_error'], .001))
    scores = dict(pose=max(reproj * max(mask, depth), coherent * (.6 + .4 * depth)),
                  mask=aligned * (1 - .4 * depth),
                  depth=depth * (1 - .75 * coherent) * (1 - .3 * reproj))
    # Shape mismatch left after removing a coherent translation plus independent
    # depth disagreement cannot be uniquely assigned to pose, mask, or depth.
    if aligned > .6 and depth > .5 and reproj > .5:
        scores['depth'] = max(scores['depth'], .85)
        scores['mask'] = max(scores['mask'], .8)
    top = max(scores.values())
    hypotheses = [name for name, score in scores.items() if score >= .35 and top - score <= ambiguity_margin]
    result.update(scores=scores, hypotheses=hypotheses,
                  fault='consistent' if top < .35 else 'ambiguous' if len(hypotheses) >= 2 else max(scores, key=scores.get))
    return result


def acceptance_decision(baseline, candidate, *, min_improvement=.005, degradation_tolerance=1e-6):
    """Paired fixed-support losses: improvement cannot buy observed-region damage."""
    reason = None
    if not baseline or len(baseline) != len(candidate):
        reason = 'insufficient paired test evidence'
    else:
        for a, b in zip(baseline, candidate):
            values = [a.get('loss'), b.get('loss'), a.get('observed_loss'), b.get('observed_loss')]
            if (any(x is None or not np.isfinite(x) for x in values) or
                    a.get('support', 0) < 20 or b.get('support', 0) < a['support']):
                reason = 'insufficient evidence or lost fixed observed support'
                break
            if b['observed_loss'] > a['observed_loss'] + degradation_tolerance:
                reason = 'candidate degrades observed regions'
                break
            if b.get('observed_degraded_pixels', 0) > 0:
                reason = 'candidate degrades individual observed pixels'
                break
        if reason is None and np.mean([a['loss'] - b['loss'] for a, b in zip(baseline, candidate)]) < min_improvement:
            reason = 'candidate does not improve untouched test loss'
    return dict(accepted=reason is None, reason=reason or 'improved without observed-region degradation',
                min_improvement=min_improvement, degradation_tolerance=degradation_tolerance)


class MeshRenderer:
    def __init__(self, mesh):
        import open3d as o3d
        self.o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                                 o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))

    def render(self, K, T, shape):
        y, x = np.indices(shape)
        rays_c = np.stack(((x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones(shape)), axis=-1)
        rays_o = rays_c @ T[:3, :3]
        origin = -T[:3, :3].T @ T[:3, 3]
        rays = np.concatenate((np.broadcast_to(origin, rays_o.shape), rays_o), axis=-1).astype(np.float32)
        hit = self.scene.cast_rays(self.o3d.core.Tensor(rays))
        z = hit['t_hit'].numpy()
        faces = hit['primitive_ids'].numpy().astype(np.int64)
        z[~np.isfinite(z)] = 0
        return z, faces


def candidate_mesh(job_dir, proposal_result):
    """Load a measured estimate or an explicitly typed inferred patch/full mesh.

    ``{inferred_revision: ID, mesh_role: 'patch'|'complete'}`` keeps its own
    provenance and hypothetical status. A patch is combined with its base only
    in memory for evaluation; no measured artifact or face label is published.
    """
    if isinstance(proposal_result, str):
        return record.estimate_mesh(job_dir, proposal_result)[0]
    if 'estimate_revision' in proposal_result:
        return record.estimate_mesh(job_dir, proposal_result['estimate_revision'])[0]
    from .evidence import load_measured
    import trimesh
    manifest = record.read_inferred(job_dir, proposal_result['inferred_revision'])
    role = proposal_result.get('mesh_role')
    if role not in ('patch', 'complete'):
        raise ValueError('Inferred acceptance requires explicit mesh_role patch or complete')
    directory = record.revision_dir(job_dir, 'inferred', manifest['revision'])
    mesh = load_measured(record.inside(directory, manifest['mesh']))
    base, _, report = record.estimate_mesh(job_dir, manifest['measured_revision'])
    if manifest['coordinates'] == 'output':
        mesh.apply_transform(np.linalg.inv(np.asarray(report['transform_model_to_output'])))
    return trimesh.util.concatenate((base, mesh)) if role == 'patch' else mesh


class FrozenMapRegistrar:
    """OpenCV SIFT + PnP against selected COLMAP component points, no BA.

    Re-extracts descriptors on training images so held-out and map descriptors use
    the same implementation. A descriptor is anchored only near an actual COLMAP
    tracked 2-D observation, never near an arbitrary projected occluded point.
    """
    def __init__(self, job_dir, estimate_revision):
        from .poses.contract import PoseResult
        from .labels import load, pose_mask
        from scipy.spatial import cKDTree
        self.job = Path(job_dir)
        manifest = record.inspect_estimate(job_dir, estimate_revision)
        directory = record.revision_dir(job_dir, 'hh/estimates', estimate_revision)
        poses = PoseResult.read(directory / 'poses/poses.json')
        self.K, self.intrinsics = poses.K, poses.intrinsics
        self.sift = cv2.SIFT_create(nfeatures=6000)
        model = directory / 'poses/colmap' / str(manifest['selection']['component'])
        if not (model / 'points3D.txt').exists() or not (model / 'images.txt').exists():
            raise ValueError('Frozen-map registration requires a COLMAP text component; no registration was fabricated')
        points = {}
        for line in (model / 'points3D.txt').read_text().splitlines():
            if line.strip() and not line.startswith('#'):
                fields = line.split(); points[int(fields[0])] = [float(v) for v in fields[1:4]]
        lines = [line for line in (model / 'images.txt').read_text().splitlines() if not line.startswith('#')]
        descriptors, xyz, seen_points = [], [], set()
        valid_ids = {f.id for f in poses.component_frames(manifest['selection']['component'])}
        table = record.read_json(self.job / 'hh/frames.json')
        valid_ids &= {f['id'] for f in table['frames'] if f['use'].get('pose')}
        for header, observations in zip(lines[::2], lines[1::2]):
            fields = header.split()
            if len(fields) < 10:
                continue
            from .poses.contract import parse_frame_name
            name = fields[9]; fid = parse_frame_name(name)
            if fid not in valid_ids:
                continue
            image = cv2.imread(str(self.job / 'images' / name), cv2.IMREAD_GRAYSCALE)
            label_path = directory / 'masks/labels' / f'f_{fid:06d}.png'
            if image is None or not label_path.exists():
                continue
            labels = load(label_path)
            keys, desc = self.sift.detectAndCompute(image, pose_mask(labels, 2).astype(np.uint8) * 255)
            if desc is None:
                continue
            supported_keys = _supported_keys(labels, keys)
            obs = observations.split()
            tracked = [(float(obs[i]) - .5, float(obs[i + 1]) - .5, int(obs[i + 2]))
                       for i in range(0, len(obs), 3) if int(obs[i + 2]) in points]
            if not tracked:
                continue
            distance, index = cKDTree(np.array(tracked)[:, :2]).query(np.array([k.pt for k in keys]))
            for j, key in enumerate(keys):
                point_id = tracked[index[j]][2]
                if point_id not in seen_points and distance[j] <= 1.5 and supported_keys[j]:
                    descriptors.append(desc[j]); xyz.append(points[point_id]); seen_points.add(point_id)
        self.descriptors = np.asarray(descriptors, np.float32).reshape(-1, 128)
        self.points = np.asarray(xyz, float).reshape(-1, 3)

    def register(self, frame_id, labels):
        from .adapter import scaled_K
        image = cv2.imread(str(self.job / 'hh/track' / f'f_{frame_id:06d}.jpg'), cv2.IMREAD_GRAYSCALE)
        fail = dict(registered=False, T_CO=None, inliers=0, matches=0, reprojection_px=None,
                    reason='insufficient fixed-map descriptor matches')
        if image is None or image.shape != labels.shape or len(self.descriptors) < 12:
            return fail
        keys, desc = self.sift.detectAndCompute(image, (labels == 1).astype(np.uint8) * 255)
        if desc is None:
            return fail
        supported_keys = _supported_keys(labels, keys)
        # Multiple training views of one point are collapsed after matching.
        matches = cv2.BFMatcher().knnMatch(desc, self.descriptors, k=2)
        pairs, used = [], set()
        for neighbors in matches:
            if len(neighbors) != 2:
                continue
            a, b = neighbors
            point = tuple(self.points[a.trainIdx])
            if a.distance < .75 * b.distance and point not in used and supported_keys[a.queryIdx]:
                used.add(point); pairs.append((a.queryIdx, a.trainIdx))
        K = scaled_K(self.K, (self.intrinsics['width'], self.intrinsics['height']), image.shape[::-1])
        if not pairs:
            return fail
        return register_pnp(np.array([self.points[j] for _, j in pairs]), np.array([keys[i].pt for i, _ in pairs]), K)


def _supported_keys(labels, keys):
    # OpenCV KeyPoint.size is descriptor scale diameter (sigma = size / 2).
    from .labels import support_ok, SIFT_SUPPORT_PER_SCALE
    # One distance transform per image, not one per descriptor.
    return support_ok(labels, np.asarray([key.pt for key in keys]).reshape(-1, 2),
                      np.asarray([SIFT_SUPPORT_PER_SCALE * key.size / 2 for key in keys]))


def _key_supported(labels, key):
    return bool(_supported_keys(labels, [key])[0])


class EvaluationSession:
    """Freeze registration/labels/support from baseline, then evaluate candidate meshes.

    Candidate maps are registered independently only when their coordinate frame is
    unchanged; currently fixed baseline cameras deliberately isolate mesh revisions.
    Pose/mask proposals must reconstruct/export a candidate in that same gauge.
    """
    def __init__(self, job_dir, baseline_revision, ids):
        from .adapter import load_depth, scaled_K
        from .coarse_model import Sample, tolerance
        from .coverage import estimate_scale
        from .geomcheck import load_config
        from .labels import load, resize_conservative
        from .masks import reconstruction_usable
        self.job, self.baseline_revision = Path(job_dir), baseline_revision
        self.rows = []
        directory = record.revision_dir(job_dir, 'hh/estimates', baseline_revision)
        mesh, self.face_labels, _ = record.estimate_mesh(job_dir, baseline_revision)
        self.baseline_renderer = MeshRenderer(mesh)
        registrar = FrozenMapRegistrar(job_dir, baseline_revision)
        cfg, scale = load_config(), estimate_scale(job_dir, baseline_revision)
        metadata = {f['id']: f for f in record.read_json(directory / 'masks/report.json').get('frames', [])}
        table = {f['id']: f for f in record.read_json(self.job / 'hh/frames.json')['frames']}
        for fid in ids:
            row = dict(id=fid, available=False)
            self.rows.append(row)
            path = directory / 'masks/labels_track' / f'f_{fid:06d}.png'
            if not reconstruction_usable(metadata.get(fid, {})) or not path.exists():
                row['reason'] = 'identity/mask unavailable'; continue
            labels = load(path)
            registered = registrar.register(fid, labels)
            row['registration'] = registered
            if not registered['registered']:
                row['reason'] = registered['reason']; continue
            d = load_depth(job_dir, fid)
            if d is None:
                # Silhouette checks still run; acceptance requires depth support.
                shape = labels.shape
                K = scaled_K(registrar.K, (registrar.intrinsics['width'], registrar.intrinsics['height']), shape[::-1])
                d = dict(depth=np.zeros(shape), valid=np.zeros(shape, bool), K=K, t_unc_ms=0)
            shape = d['depth'].shape
            labels = resize_conservative(labels, shape[::-1])
            T = np.asarray(registered['T_CO'])
            sample = Sample(fid, table[fid]['t'], labels, d['depth'], d['valid'].astype(bool),
                            np.asarray(d['K']).reshape(3, 3), T, conf=d.get('conf'),
                            timing_s=float(d.get('t_unc_ms', abs(float(d.get('dt_ms', 0))))) / 1000,
                            motion_m_s=float(metadata[fid].get('apparent_motion_m_s', 0)),
                            pose_sigma=cfg['pose_sigma_default_units'],
                            rotation_sigma_rad=cfg['pose_rotation_sigma_default_rad'])
            row.update(sample=sample, scale=scale, cfg=cfg, available=True)
        # Estimate apparent motion from independently registered held-out cameras;
        # never assume zero object motion merely because no IMU hint was supplied.
        valid_rows = sorted((r for r in self.rows if r['available']), key=lambda r: r['sample'].t)
        for a, b in zip(valid_rows, valid_rows[1:]):
            s, t = a['sample'], b['sample']
            if t.t <= s.t:
                continue
            angle = np.arccos(np.clip((np.trace(s.T[:3, :3] @ t.T[:3, :3].T) - 1) / 2, -1, 1))
            speed = (np.linalg.norm(s.T[:3, 3] - t.T[:3, 3]) + angle * np.linalg.norm(s.T[:3, 3])) / (t.t - s.t) * scale['meters_per_unit']
            s.motion_m_s = max(s.motion_m_s, speed); t.motion_m_s = max(t.motion_m_s, speed)
        for row in valid_rows:
            sample = row['sample']
            row['tol'] = tolerance(sample, scale, cfg['voxel_m'] / scale['meters_per_unit'], cfg)
            if sample.timing_s * sample.motion_m_s > cfg['max_timing_motion_m']:
                sample.valid[:] = False
                row['depth_reason'] = 'timing motion uncertainty exceeds geomcheck limit'
            if sample.conf is not None:
                sample.valid &= sample.conf > 0
            z, faces = self.baseline_renderer.render(sample.K, sample.T, sample.depth.shape)
            supported = (sample.labels == 1) & sample.valid & (sample.depth > 0) & np.isfinite(sample.depth) & (z > 0)
            observed = np.zeros(z.shape, bool)
            hit = (z > 0) & (faces < len(self.face_labels))
            observed[hit] = self.face_labels[faces[hit]] == 0
            row.update(support=supported, observed=supported & observed)

    def evaluate(self, ids, revision):
        mesh = candidate_mesh(self.job, revision)
        renderer = self.baseline_renderer if revision == self.baseline_revision else MeshRenderer(mesh)
        results = []
        for row in self.rows:
            if row['id'] not in ids:
                continue
            out = dict(id=row['id'], loss=None, observed_loss=None, support=0)
            results.append(out)
            if not row['available']:
                out.update(status='insufficient_evidence', reason=row.get('reason'),
                           registration=row.get('registration')); continue
            s = row['sample']; registered = row['registration']; scale = row['scale']['meters_per_unit']
            rendered, _ = renderer.render(s.K, s.T, s.depth.shape)
            r = frame_residuals(s.labels, s.depth / scale, rendered, row['tol'], valid=s.valid,
                                reprojection_px=registered['reprojection_px'], inliers=registered['inliers'],
                                matches=registered['matches'])
            errors = np.minimum(np.abs(s.depth / scale - rendered) / row['tol'], 10.) / 10.
            errors[rendered <= 0] = 1.
            support, observed = row['support'], row['observed']
            if revision == self.baseline_revision:
                row['baseline_observed_errors'] = errors[observed].copy()
            baseline_errors = row.get('baseline_observed_errors')
            degraded = int(np.count_nonzero(errors[observed] > baseline_errors + 1e-6)) if baseline_errors is not None else 0
            out.update(status='evaluated', residuals=r, registration=registered,
                       support=int(support.sum()), observed_support=int(observed.sum()),
                       observed_degraded_pixels=degraded,
                       loss=float(.5 * r['mask_error'] + .5 * errors[support].mean()) if support.any() else None,
                       observed_loss=float(errors[observed].mean()) if observed.any() else None)
        return results


def _proposals(rows, coverage=None, frame_table=None):
    proposals = []
    for kind in ('pose', 'mask', 'depth'):
        ids = [r['id'] for r in rows if kind in r.get('attribution', {}).get('hypotheses', [])]
        if not ids:
            continue
        if kind == 'pose':
            table = {f['id']: f for f in (frame_table or {}).get('frames', [])}
            training = [f for f in table.values() if f['use'].get('pose')]
            exclude = set()
            for fid in ids:
                if fid not in table:
                    continue
                before = [f for f in training if f['t'] <= table[fid]['t']]
                after = [f for f in training if f['t'] >= table[fid]['t']]
                if before:
                    exclude.add(max(before, key=lambda f: f['t'])['id'])
                if after:
                    exclude.add(min(after, key=lambda f: f['t'])['id'])
            proposals.append(dict(kind='rerun_poses', frames=ids, exclude_pose_frames=sorted(exclude),
                                  action='review and rerun poses excluding these adjacent keyframes as a candidate',
                                  note='These are held-out tracking frames; excluding them alone does not change the training map.'))
        elif kind == 'mask':
            proposals.append(dict(kind='review_masks', frames=ids, action='add object/occluder/background review clicks',
                                  space='native_norm', requires_new_mask_revision=True))
        else:
            proposals.append(dict(kind='depth_handling', frames=ids, action='ignore contact/edge band or recalibrate sensor bias',
                                  calibration_status='pending E0/E3', automatic_change=False))
    for suggestion in (coverage or {}).get('suggestions', []):
        proposals.append(dict(kind='rescan', **suggestion))
    return proposals


def run_validation(job_dir, *, estimate_revision=None, evaluator=None, block_size=8, guard_s=0.):
    """Evaluate validation IDs only. evaluator(ids, revision) supports external backends.

    Injected evaluators are trusted API code, not client-supplied metric JSON. They
    must obey the same frozen observation/support contract as EvaluationSession.
    """
    record.verify_recording(job_dir)
    from .geomcheck import load_config
    split = freeze_splits(job_dir, block_size=block_size, guard_s=guard_s)
    revision = estimate_revision or record.snapshot_estimate(job_dir)['revision']
    record.inspect_estimate(job_dir, revision)
    session = None if evaluator else EvaluationSession(job_dir, revision, split['validation'])
    evaluate = evaluator or session.evaluate
    rows = evaluate(split['validation'], revision)
    if [r['id'] for r in rows] != split['validation']:
        raise ValueError('Evaluator must return every requested validation frame in order')
    for row in rows:
        row['attribution'] = attribute_fault(row.get('residuals', {}))
    coverage_path = Path(job_dir) / 'hh/coverage/report.json'
    coverage = record.read_json(coverage_path) if coverage_path.exists() else None
    if coverage and coverage.get('estimate_revision') != revision:
        coverage = None
    report = dict(version=1, purpose='validation', estimate_revision=revision, split_sha256=split['sha256'],
                  test_evaluated=False, frames=rows,
                  proposals=_proposals(rows, coverage, record.read_json(Path(job_dir) / 'hh/frames.json')),
                  geomcheck_config=load_config(),
                  acceptance_config=dict(min_improvement=.005, degradation_tolerance=1e-6),
                  evaluator='external' if evaluator else 'fixed_map_sift_pnp',
                  code_sha256=sha256(Path(__file__)),
                  note='Scores are heuristic hypotheses; ambiguity is explicit, not causal proof.')
    report['revision'] = record.digest(report)[:16]
    path = record.revision_dir(job_dir, 'hh/consistency', report['revision']) / 'report.json'
    if path.exists() and record.read_json(path) != report:
        raise ValueError('Immutable validation report changed')
    atomic_json(path, report)
    return report


def _observed_geometry_guard(job_dir, baseline_revision, candidate_revision, tolerance_units=1e-6):
    """Conservative sampled guard: original observed vertices/centroids must remain.

    This does not claim a continuous Hausdorff guarantee between sample points;
    held-out observed rays provide the independent second guard.
    """
    base, labels, _ = record.estimate_mesh(job_dir, baseline_revision)
    candidate = candidate_mesh(job_dir, candidate_revision)
    observed_faces = base.faces[labels == 0]
    if not len(observed_faces):
        return dict(passed=False, reason='no observed region evidence', samples=0)
    points = np.concatenate((base.vertices[np.unique(observed_faces)], base.triangles_center[labels == 0]))
    renderer = MeshRenderer(candidate)
    distances = renderer.scene.compute_distance(renderer.o3d.core.Tensor(points.astype(np.float32))).numpy()
    maximum = float(distances.max())
    return dict(passed=maximum <= tolerance_units, max_distance_units=maximum,
                tolerance_units=tolerance_units, samples=len(points), method='observed_vertices_and_centroids')


def acceptance(job_dir, proposal_result, *, validation_revision, evaluator=None):
    """One untouched-test attempt for a snapshotted candidate; never switches selection.

    proposal_result is a measured estimate revision ID, {estimate_revision: ID}, or
    {inferred_revision: ID, mesh_role: 'patch'|'complete'}. Inferred geometry remains
    hypothetical even if accepted; additions are only composed in memory.
    Mark the test consumed *before* any payload is read, including on errors. Repeated
    tuning on the same test is prohibited. Caller must obtain an independent rescan
    for another acceptance attempt. Thresholds here are fixed before test access.
    """
    job = Path(job_dir)
    record.verify_recording(job)
    report = record.read_json(record.revision_dir(job, 'hh/consistency', validation_revision) / 'report.json')
    if record.digest({k: v for k, v in report.items() if k != 'revision'})[:16] != validation_revision:
        raise ValueError('Validation report changed')
    from .geomcheck import load_config
    if report['code_sha256'] != sha256(Path(__file__)) or report['geomcheck_config'] != load_config():
        raise ValueError('Checker code or tolerances changed after validation; validate again before test access')
    existing_split = record.read_json(job / 'hh/consistency/splits.json')
    split = freeze_splits(job, block_size=existing_split['block_size'], guard_s=existing_split['guard_s'])
    if report['split_sha256'] != split['sha256']:
        raise ValueError('Validation split mismatch')
    baseline_revision = report['estimate_revision']
    inferred = isinstance(proposal_result, dict) and 'inferred_revision' in proposal_result
    if inferred:
        layer = record.read_inferred(job, proposal_result['inferred_revision'])
        if layer['measured_revision'] != baseline_revision:
            raise ValueError('Inferred candidate must derive from this validation baseline')
        candidate_revision = dict(proposal_result)
        candidate_estimate_revision = baseline_revision
        candidate_mesh(job, candidate_revision)  # validate role/coordinates before test access
    else:
        candidate_revision = proposal_result if isinstance(proposal_result, str) else proposal_result['estimate_revision']
        candidate_estimate_revision = candidate_revision
    baseline = record.inspect_estimate(job, baseline_revision)
    candidate = record.inspect_estimate(job, candidate_estimate_revision)
    if baseline['object_frame'] != candidate['object_frame'] or baseline['selection']['component'] != candidate['selection']['component']:
        raise ValueError('Candidate must be aligned to the frozen component frame')
    # A frame name alone is not a gauge guarantee. Require unchanged training
    # cameras; transformed candidates need an explicit upstream gauge alignment.
    from .poses.contract import PoseResult
    a = PoseResult.read(record.revision_dir(job, 'hh/estimates', baseline_revision) / 'poses/poses.json')
    b = PoseResult.read(record.revision_dir(job, 'hh/estimates', candidate_estimate_revision) / 'poses/poses.json')
    shared = [(f, b.frame(f.id)) for f in a.component_frames(baseline['selection']['component'])]
    if not any(g is not None and g.valid and np.allclose(f.T_CO, g.T_CO, atol=1e-7, rtol=0) for f, g in shared):
        raise ValueError('Candidate gauge is unverified; align to a frozen camera before acceptance')
    guard = _observed_geometry_guard(job, baseline_revision, candidate_revision)
    claim = job / 'hh/consistency/test_consumed.json'
    try:
        with claim.open('x', encoding='utf-8') as stream:
            json.dump(dict(validation_revision=validation_revision, candidate_revision=candidate_revision,
                           split_sha256=split['sha256']), stream)
    except FileExistsError as exc:
        raise ValueError('Untouched test split already consumed; obtain an independent rescan') from exc
    try:
        session = None if evaluator else EvaluationSession(job, baseline_revision, split['test'])
        evaluate = evaluator or session.evaluate
        before, after = evaluate(split['test'], baseline_revision), evaluate(split['test'], candidate_revision)
        if [r['id'] for r in before] != split['test'] or [r['id'] for r in after] != split['test']:
            raise ValueError('Evaluator must preserve all fixed test frame IDs and order')
        decision = acceptance_decision(before, after, **report['acceptance_config'])
        if not guard['passed']:
            decision.update(accepted=False, reason='candidate degrades observed geometry or lacks observed evidence')
        result = dict(version=1, purpose='acceptance', validation_revision=validation_revision,
                      candidate_revision=candidate_revision, baseline_revision=baseline_revision,
                      split_sha256=split['sha256'], test_consumed=True, observed_geometry=guard,
                      baseline=before, candidate=after, **decision)
        atomic_json(job / 'hh/consistency' / validation_revision / 'acceptance.json', result)
        return result
    except Exception as exc:
        atomic_json(job / 'hh/consistency' / validation_revision / 'acceptance.json',
                    dict(accepted=False, test_consumed=True, reason=str(exc), status='evaluation_failed'))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--estimate-revision')
    parser.add_argument('--block-size', type=int, default=8)
    parser.add_argument('--guard-s', type=float, default=0.)
    parser.add_argument('--accept', metavar='CANDIDATE_REVISION')
    parser.add_argument('--validation-revision')
    args = parser.parse_args()
    if args.accept:
        if not args.validation_revision:
            parser.error('--accept requires --validation-revision')
        report = acceptance(args.job, args.accept, validation_revision=args.validation_revision)
    else:
        report = run_validation(args.job, estimate_revision=args.estimate_revision,
                                block_size=args.block_size, guard_s=args.guard_s)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
