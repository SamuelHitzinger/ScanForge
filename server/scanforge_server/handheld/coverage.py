"""On-demand conservative volumetric coverage; never a Phase 1 default stage.

``run_coverage(job, estimate_revision=None, export_voxels=False)`` writes
hh/coverage/report.json. ``python -m scanforge_server.handheld.coverage JOB``
does the same. Runners/APIs may call it after export. Raw arrays use the Sample
contract: sensor depth in metres, T in component model units. State codes are
0 unknown, 1 free, 2 occupied. Conflicting occupied/free votes stay unknown.

The shell is the component's padded axis-aligned bounding-box shell, a conservative
coverage proxy rather than an invented closed surface. Hidden interiors and holes
remain unknown. Reports name this denominator explicitly. Direction guidance uses
the phone's 4 equal-area latitude bands x 8 azimuth sectors and prompt groups
(ScanForge/Handheld/Live/CoverageMap.swift), plus six cardinal direction counts.
It indicates viewpoints, not measured surface completeness.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .coarse_model import interior, project, tolerance
from .geomcheck import load_config
from .provenance import atomic_json
from . import record


def _scale(scale):
    result = {'meters_per_unit': 1., 'uncertainty': 0.} if scale is None else dict(scale)
    if (not np.isfinite(result['meters_per_unit']) or result['meters_per_unit'] <= 0 or
            not np.isfinite(result['uncertainty']) or result['uncertainty'] < 0):
        raise ValueError('Coverage requires a finite positive scale and uncertainty')
    return result


def directions(up=(0, 1, 0)):
    up = np.asarray(up, float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-12:
        raise ValueError('up must be a finite nonzero vector')
    up = up / np.linalg.norm(up)
    seed = np.array([1., 0, 0]) if abs(up[0]) < .9 else np.array([0., 0, 1])
    right = seed - up * np.dot(seed, up)
    right /= np.linalg.norm(right)
    front = np.cross(right, up)
    return [('top', up), ('bottom', -up), ('right', right), ('left', -right),
            ('front', front), ('back', -front)]


def direction_bin(direction):
    """Phone CoverageMap's equal-area index; direction is in a Y-up object frame."""
    d = np.asarray(direction, float)
    if d.shape != (3,) or not np.isfinite(d).all() or np.linalg.norm(d) < 1e-12:
        raise ValueError('Viewing direction must be finite and nonzero')
    d = d / np.linalg.norm(d)
    column = min(7, max(0, int((np.arctan2(d[0], -d[2]) + np.pi) / (2 * np.pi) * 8)))
    row = min(3, max(0, int((d[1] + 1) * 2)))
    return row * 8 + column


def direction_guidance(counts):
    """Same groups and three-view threshold as the phone; no completeness claim."""
    if len(counts) != 32 or any(n < 0 for n in counts):
        raise ValueError('Expected 32 nonnegative direction counts')
    groups = [('show the bottom', list(range(8))), ('show the top', list(range(24, 32))),
              ('turn it to the left', [8, 9, 16, 17]), ('turn it to the right', [14, 15, 22, 23]),
              ('show the opposite side', [10, 11, 12, 13, 18, 19, 20, 21])]
    result = [dict(prompt=prompt, bins=bins, missing_fraction=sum(counts[i] < 3 for i in bins) / len(bins),
                   reason='undersampled viewing directions; completeness not implied') for prompt, bins in groups]
    return sorted((r for r in result if r['missing_fraction'] > 0), key=lambda r: -r['missing_fraction'])


def build_coverage(samples, bounds, *, voxel_size=.003, scale=None, up=(0, 1, 0),
                   max_resolution=96, cfg=None):
    """Project bounded voxel centres into trusted original rays; return report, grid.

    Only eroded OBJECT pixels with valid, confident, sufficiently synchronous depth
    can vote occupied/free. No filling, ray continuation behind a surface, or carving
    through a hand. ``voxel_size`` and ``bounds`` are in component model units.
    """
    cfg, scale = (load_config() if cfg is None else cfg), _scale(scale)
    samples = list(samples)
    bounds = np.asarray(bounds, float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise ValueError('Coverage needs finite, nondegenerate component bounds')
    if not np.isfinite(voxel_size) or voxel_size <= 0 or not 2 <= max_resolution <= 256:
        raise ValueError('Invalid voxel size or resolution cap')
    voxel = max(float(voxel_size), float(np.max(bounds[1] - bounds[0])) / max_resolution)
    shape = np.maximum(1, np.ceil((bounds[1] - bounds[0]) / voxel).astype(int))
    indices = np.indices(tuple(shape)).reshape(3, -1).T
    centres = bounds[0] + (indices + .5) * voxel
    free, occupied, occluded = (np.zeros(len(centres), bool) for _ in range(3))
    counts = {name: 0 for name, _ in directions(up)}
    bin_counts = [0] * 32
    basis = directions(up)
    to_up_frame = np.stack((basis[2][1], basis[0][1], basis[4][1]))
    used = []
    for sample in samples:
        if sample.timing_s * sample.motion_m_s > cfg['max_timing_motion_m']:
            continue
        mask = interior(sample, cfg['erode_px'])
        if not mask.any():
            # Occluders still annotate unknown voxels; they never cast occupancy votes.
            pass
        else:
            used.append(sample.id)
            camera = -sample.T[:3, :3].T @ sample.T[:3, 3]
            direction = camera - bounds.mean(axis=0)
            name = max(directions(up), key=lambda pair: np.dot(direction, pair[1]))[0]
            counts[name] += 1
            if np.linalg.norm(direction) > 1e-12:
                bin_counts[direction_bin(to_up_frame @ direction)] += 1
        tol = tolerance(sample, scale, voxel, cfg)
        for start in range(0, len(centres), 100000):
            stop = min(start + 100000, len(centres))
            u, v, z, inside = project(centres[start:stop], sample.K, sample.T, sample.depth.shape)
            depth = sample.depth[v, u] / scale['meters_per_unit']
            eps = tol[v, u]
            good = inside & mask[v, u]
            free[start:stop] |= good & (z < depth - eps)
            occupied[start:stop] |= good & (np.abs(z - depth) <= eps)
            occluded[start:stop] |= (inside & (sample.labels[v, u] == 2) & sample.valid[v, u]
                                     & np.isfinite(depth) & (depth > 0) & (depth < z - eps))
    conflict = free & occupied
    state = np.zeros(len(centres), np.uint8)
    state[free & ~occupied] = 1
    state[occupied & ~free] = 2
    shell = np.any((indices == 0) | (indices == shape - 1), axis=1)
    potential_shell = shell & (state != 1)
    unknown = potential_shell & (state == 0)
    suggestions = direction_guidance(bin_counts)
    report = dict(version=1, state_codes={'unknown': 0, 'free': 1, 'occupied': 2},
                  bounds=bounds.tolist(), voxel_size=voxel, shape=shape.tolist(),
                  units='component_model', counts={name: int((state == code).sum()) for name, code in
                                                   [('unknown', 0), ('free', 1), ('occupied', 2)]},
                  conflict_voxels=int(conflict.sum()), occluded_unknown_voxels=int((occluded & (state == 0)).sum()),
                  shell_definition='component_AABB_shell_excluding_proven_free_voxels',
                  shell_voxels=int(potential_shell.sum()),
                  unknown_shell_fraction=float(unknown.sum() / max(1, potential_shell.sum())),
                  direction_counts=counts, direction_bins=bin_counts, suggestions=suggestions, used_frames=used,
                  direction_convention='Y-up, atan2(x,-z), 4 equal-area latitude bands x 8 azimuth sectors',
                  direction_source='camera_centre_relative_to_component_bounds_centre',
                  scale=scale, uncertainty_config=cfg,
                  note='Unknown is not empty. Bounds-shell coverage is a proxy; hidden geometry is hypothetical.')
    grid = dict(state=state.reshape(tuple(shape)), occluded=occluded.reshape(tuple(shape)),
                conflict=conflict.reshape(tuple(shape)), origin=bounds[0], voxel_size=np.asarray(voxel))
    return report, grid


def classify_holes(points, samples, *, scale=None, tolerance_units=.003):
    """Annotate proposed hole locations without creating geometry.

    OCCLUDER proves an obstruction, not specifically a finger; viewer wording keeps
    this distinction. UNCERTAIN, invalid depth and self-occlusion prove neither.
    """
    points, scale = np.asarray(points, float).reshape(-1, 3), _scale(scale)
    visible, occluded = np.zeros(len(points), int), np.zeros(len(points), int)
    for sample in samples:
        if sample.timing_s * sample.motion_m_s > load_config()['max_timing_motion_m']:
            continue
        u, v, z, inside = project(points, sample.K, sample.T, sample.depth.shape)
        depth = sample.depth[v, u] / scale['meters_per_unit']
        good = inside & sample.valid[v, u] & np.isfinite(depth) & (depth > 0)
        if sample.conf is not None:
            good &= sample.conf[v, u] > 0
        occluded += good & (sample.labels[v, u] == 2) & (depth < z - tolerance_units)
        visible += good & (sample.labels[v, u] == 1) & (np.abs(depth - z) <= tolerance_units)
    return [dict(point=p.tolist(), classification='observed' if seen else
                 'covered_by_fingers_or_occluder' if hidden else 'never_shown',
                 observed_views=int(seen), occluder_views=int(hidden))
            for p, seen, hidden in zip(points, visible, occluded)]


def estimate_scale(job_dir, revision):
    directory = record.revision_dir(job_dir, 'hh/estimates', revision)
    report = record.read_json(directory / 'output/report.json')
    from .poses.contract import PoseResult
    poses = PoseResult.read(directory / 'poses/poses.json')
    manifest = record.inspect_estimate(job_dir, revision)
    component_scale = poses.component_scale(manifest['selection']['component'])
    scale = report.get('meters_per_unit') or component_scale.get('provisional_meters_per_unit')
    uncertainty = component_scale.get('uncertainty')
    if scale is None:
        # An uncalibrated sensor fit is usable for internal depth consistency,
        # without promoting the exported geometry to a calibrated metric result.
        fitted = report.get('scale') or {}
        estimate = fitted.get('uncalibrated_estimate')
        if estimate is not None:
            if (fitted.get('component') != manifest['selection']['component'] or
                    fitted.get('pose_revision') != poses.revision or
                    fitted.get('object_frame') != manifest['object_frame']):
                raise ValueError('Internal depth scale belongs to another estimate gauge')
            scale, uncertainty = estimate.get('meters_per_unit'), estimate.get('uncertainty')
    if scale is None:
        raise ValueError('No observable component scale; depth coverage/consistency unavailable')
    if uncertainty is None:
        # Metric coordinates can still have sensor error, covered by tolerance().
        uncertainty = 0. if poses.component_units(manifest['selection']['component']) == 'm' else .15 * scale
    return _scale(dict(meters_per_unit=scale, uncertainty=uncertainty))


def run_coverage(job_dir, *, estimate_revision=None, export_voxels=False):
    from .geomcheck import _load_samples
    from .poses.contract import PoseResult
    record.verify_recording(job_dir)
    revision = estimate_revision or record.snapshot_estimate(job_dir)['revision']
    manifest = record.inspect_estimate(job_dir, revision)
    directory = record.revision_dir(job_dir, 'hh/estimates', revision)
    mesh, _, output = record.estimate_mesh(job_dir, revision)
    poses = PoseResult.read(directory / 'poses/poses.json')
    samples, _ = _load_samples(Path(job_dir), poses, directory / 'masks', load_config())
    training = {f['id'] for f in record.read_json(Path(job_dir) / 'hh/frames.json')['frames'] if f['use'].get('pose')}
    samples = [s for s in samples if s.id in training and s.metadata['component'] == manifest['selection']['component']]
    scale = estimate_scale(job_dir, revision)
    for s in samples:
        s.motion_m_s = max(s.motion_m_s, s.metadata.get('pose_motion_units_s', 0) * scale['meters_per_unit'])
    up = np.linalg.inv(np.asarray(output['transform_model_to_output']))[:3, :3] @ [0., 1., 0.]
    report, grid = build_coverage(samples, mesh.bounds, scale=scale, up=up,
                                  voxel_size=load_config()['voxel_m'] / scale['meters_per_unit'])
    report.update(estimate_revision=revision, recording_sha256=manifest['recording_sha256'],
                  component=manifest['selection']['component'])
    destination = Path(job_dir) / 'hh/coverage'
    destination.mkdir(parents=True, exist_ok=True)
    if export_voxels:
        import os
        import tempfile
        fd, temporary = tempfile.mkstemp(dir=destination, suffix='.npz')
        try:
            with os.fdopen(fd, 'wb') as stream:
                np.savez_compressed(stream, **grid)
            os.replace(temporary, destination / 'voxels.npz')
        finally:
            Path(temporary).unlink(missing_ok=True)
        report['voxels'] = 'voxels.npz'
    atomic_json(destination / 'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--estimate-revision')
    parser.add_argument('--export-voxels', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run_coverage(args.job, estimate_revision=args.estimate_revision,
                                  export_voxels=args.export_voxels), indent=2))


if __name__ == '__main__':
    main()
