"""Opt-in Phase 3 completion. Added faces are hypotheses, never measurements.

The completion contract retains the measured triangle prefix and vertex indices.
This permits a *continuous* Hausdorff upper bound, rather than a sampled test that
could miss a displaced part of a face. All measured vertices are frozen by the
geometric implementation. Closed exports have their own sidecar and report.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import trimesh

from .evidence import COLOURS, decode_labels, encode_labels, load_measured
from .provenance import atomic_json, sha256


class Completer(ABC):
    name = 'abstract'

    @abstractmethod
    def complete(self, measured: trimesh.Trimesh) -> trimesh.Trimesh:
        """Return measured triangles followed by hypothetical triangles."""


def _geometric_topology(mesh):
    """Weld exact seam duplicates without changing the measured face correspondence.

    Keep a separate representative map for caps; the returned/exported mesh retains
    all measured indices, UV seams and triangle order. Near but distinct positions
    are never merged to conceal a real gap.
    """
    vertices = np.asarray(mesh.vertices)
    if not len(vertices) or not len(mesh.faces) or not np.isfinite(vertices).all():
        raise ValueError('Completion requires finite nonempty geometry')
    unique, representatives, inverse = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    faces = inverse[np.asarray(mesh.faces)]
    topology = trimesh.Trimesh(unique, faces, process=False)
    extent = float(np.max(topology.extents))
    if extent <= 0 or np.any(topology.area_faces <= 1e-14 * extent**2):
        raise ValueError('Completion contains degenerate geometric triangles')
    if len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
        raise ValueError('Completion contains duplicate geometric triangles')
    return topology, representatives


def _validate_geometric_closure(mesh):
    topology, _ = _geometric_topology(mesh)
    if not topology.is_watertight or not topology.is_winding_consistent:
        raise ValueError('Closed completion must be geometrically watertight and consistently wound')
    # Check each shell: opposite/flat shells cannot cancel or borrow volume from
    # another component to pass. A doubled planar patch is never a solid.
    for shell in topology.split(only_watertight=False):
        if shell.volume <= 1e-12 * float(np.max(shell.extents))**3:
            raise ValueError('Closed completion must enclose a real positive volume')
    return topology


class GeometricCompleter(Completer):
    """Cap simple convex planar boundary loops. No Poisson remeshing of observations.

    Nonplanar/concave or nonmanifold boundaries are rejected, not silently repaired.
    A planar cap is explicitly hypothetical even when geometrically unambiguous.
    """
    name = 'planar-hole-cap-v1'

    def __init__(self, *, planarity_tolerance=1e-5, max_boundary_edges=4096):
        self.planarity_tolerance = float(planarity_tolerance)
        self.max_boundary_edges = int(max_boundary_edges)

    def complete(self, measured):
        mesh = measured.copy()
        topology, representatives = _geometric_topology(mesh)
        edges = np.asarray(topology.edges)
        _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
        if np.any(counts > 2) or not topology.is_winding_consistent:
            raise ValueError('Completion requires a consistently wound manifold measured mesh')
        boundary = edges[counts[inverse] == 1]
        if not len(boundary):
            _validate_geometric_closure(mesh)
            return mesh
        # Reverse the measured boundary winding for the added patch.
        following = {int(b): int(a) for a, b in boundary}
        if len(following) != len(boundary) or len(set(following.values())) != len(boundary):
            raise ValueError('Nonmanifold boundary cannot be completed safely')
        added = []
        extent = float(np.max(mesh.extents))
        while following:
            start = next(iter(following))
            loop, current = [], start
            while True:
                loop.append(current)
                if current not in following:
                    raise ValueError('Boundary is not a closed simple loop')
                current = following.pop(current)
                if current == start:
                    break
            if len(loop) < 3 or len(loop) > self.max_boundary_edges:
                raise ValueError('Boundary size outside geometric completion limits')
            p = topology.vertices[loop]
            _, _, basis = np.linalg.svd(p - p.mean(0), full_matrices=True)
            if np.max(np.abs((p - p.mean(0)) @ basis[-1])) > self.planarity_tolerance * extent:
                raise ValueError('Nonplanar hole requires a separately evaluated completion method')
            normal = np.cross(p[1] - p[0], p[2] - p[1])
            if np.linalg.norm(normal) < 1e-15 * extent**2:
                raise ValueError('Degenerate hole boundary')
            turns = np.einsum('ij,j->i', np.cross(np.roll(p, -1, axis=0) - p,
                                                 np.roll(p, -2, axis=0) - np.roll(p, -1, axis=0)), normal)
            if np.any(turns < -1e-12 * extent**4):
                raise ValueError('Concave hole requires a separately evaluated completion method')
            # Convexity alone does not exclude self-crossing loops: hull area must
            # equal the polygon's signed area before triangulating it.
            from scipy.spatial import ConvexHull
            uv = (p - p.mean(0)) @ basis[:2].T
            area = abs(np.sum(uv[:, 0] * np.roll(uv[:, 1], -1) - uv[:, 1] * np.roll(uv[:, 0], -1))) / 2
            if not np.isclose(area, ConvexHull(uv).volume, rtol=1e-6, atol=1e-12 * extent**2):
                raise ValueError('Boundary is self-intersecting')
            added.extend(representatives[[loop[0], loop[i], loop[i + 1]]]
                         for i in range(1, len(loop) - 1))
        mesh.faces = np.vstack([mesh.faces, np.asarray(added)])
        _validate_geometric_closure(mesh)
        return mesh


def validate_completion(measured, candidate, labels, *, epsilon=1e-6):
    """Certify an upper bound on symmetric Hausdorff distance of retained faces.

    Matching barycentric coordinates give distance <= max corner displacement on
    each triangle in *both* directions, hence on the union of observed triangles.
    Prefix/topology checks are mandatory; arbitrary learned remeshing cannot pass.
    """
    values = np.asarray(labels)
    if values.shape != (len(measured.faces),) or np.any(~np.isin(values, [0, 1, 2])):
        raise ValueError('Invalid measured evidence labels')
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError('epsilon must be finite and nonnegative')
    n = len(measured.faces)
    if (len(candidate.vertices) < len(measured.vertices) or len(candidate.faces) < n
            or not np.array_equal(candidate.faces[:n], measured.faces)
            or not np.isfinite(candidate.vertices).all()):
        raise ValueError('Completion must preserve the measured triangle prefix and topology')
    displacement = np.linalg.norm(candidate.triangles[:n] - measured.triangles, axis=2)
    observed_bound = float(displacement[values == 0].max(initial=0))
    measured_bound = float(displacement.max(initial=0))
    if measured_bound > epsilon:
        raise ValueError(f'Completion degrades observed/measured faces: Hausdorff bound {measured_bound} > {epsilon}')
    _validate_geometric_closure(candidate)
    return {'observed_hausdorff_upper_bound': observed_bound, 'measured_hausdorff_upper_bound': measured_bound,
            'epsilon': epsilon, 'method': 'matched-triangle continuous Hausdorff upper bound',
            'observed_faces': int((values == 0).sum()), 'added_faces': len(candidate.faces) - n}


def probe_gpus():
    p = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True, check=True, timeout=20)
    return [{'name': row.rsplit(',', 1)[0].strip(), 'memory_mib': int(row.rsplit(',', 1)[1])}
            for row in p.stdout.splitlines() if row.strip()]


def probe_trellis():
    report = {'method': 'TRELLIS.2', 'minimum_vram_gib': 24,
              'requirement_source': 'https://github.com/microsoft/TRELLIS.2',
              'smaller_variant_or_offloading': 'not evaluated; no measured fit claimed'}
    try:
        report['gpus'] = probe_gpus()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {**report, 'ok': False, 'status': 'not run: GPU probe failed: ' + str(exc)}
    if max((g['memory_mib'] for g in report['gpus']), default=0) < 24 * 1024:
        return {**report, 'ok': False, 'status': 'not run: needs >=24 GB VRAM'}
    # Image-to-3D generation is not itself an aligned partial-mesh completion API.
    installed = importlib.util.find_spec('trellis2') is not None
    return {**report, 'ok': False, 'installed': installed,
            'status': 'not run: aligned partial-mesh TRELLIS.2 completion bridge is not validated'}


class TrellisCompleter(Completer):
    name = 'TRELLIS.2'

    def complete(self, measured):
        raise RuntimeError(probe_trellis()['status'])


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _publish_inferred(root, patch, provenance):
    """Publish only the added patch through the model-of-record API."""
    from .record import snapshot_estimate, write_inferred
    estimate = snapshot_estimate(root)
    if sha256(root / 'hh/estimates' / estimate['revision'] / 'output/model.ply') != provenance['source_mesh_sha256']:
        raise ValueError('Measured export changed before inferred-layer snapshot')
    with tempfile.TemporaryDirectory(prefix='.completion-', dir=root) as tmp:
        work = Path(tmp)
        patch.face_attributes['evidence'] = np.full(len(patch.faces), 2, np.uint8)
        patch.export(work / 'mesh.ply', include_attributes=True)
        manifest = write_inferred(root, work / 'mesh.ply', measured_revision=estimate['revision'],
                    coordinates='output', provenance={**provenance,
                    'face_labels': encode_labels(np.full(len(patch.faces), 2, np.uint8))})
    return manifest['revision']


def complete_job(job_dir, *, completer=None, epsilon=1e-6):
    """Write inferred/<rev> plus output/model_closed.*, leave model.* unchanged."""
    root = Path(job_dir).resolve()
    output = root / 'output'
    source = output / 'model.ply'
    side = _read(output / 'evidence.json')
    if side.get('mesh_sha256') != sha256(source):
        raise ValueError('Measured evidence mesh hash mismatch')
    original_hash = sha256(source)
    mesh = load_measured(source)
    values = decode_labels(side['labels'], len(mesh.faces))
    method = completer or GeometricCompleter()
    candidate = method.complete(mesh.copy())
    check = validate_completion(mesh, candidate, values, epsilon=epsilon)
    if not check['added_faces']:
        raise ValueError('Measured mesh is already closed; no inferred completion needed')
    all_values = np.r_[values, np.full(check['added_faces'], 2, np.uint8)]
    patch = trimesh.Trimesh(vertices=candidate.vertices.copy(), faces=candidate.faces[len(mesh.faces):].copy(), process=False)
    patch.remove_unreferenced_vertices()
    base_report = _read(output / 'report.json')
    provenance = {'method': method.name, 'source_mesh_sha256': original_hash, 'source': 'output/model.ply',
                  'source_evidence_sha256': sha256(output / 'evidence.json'), 'guard': check,
                  'code_sha256': sha256(Path(__file__)),
                  'coordinate_frame': 'measured_export', 'units': base_report.get('output_units', 'unknown')}
    revision = _publish_inferred(root, patch, provenance)
    report = {**provenance, 'inferred_revision': revision, 'mesh_kind': 'closed_with_hypothetical_geometry',
              'default_export': 'model.ply', 'note': 'This closed mesh contains hypothetical geometry. Added faces are inferred; the default measured mesh retains open holes.'}
    # Report is published last as the commit marker; each file hash verifies the set.
    with tempfile.TemporaryDirectory(prefix='.closed-', dir=output) as tmp:
        stage = Path(tmp)
        candidate.face_attributes['evidence'] = all_values
        candidate.export(stage / 'model_closed.ply', include_attributes=True)
        colour = trimesh.Trimesh(vertices=candidate.triangles.reshape(-1, 3),
                                 faces=np.arange(3 * len(candidate.faces)).reshape(-1, 3), process=False)
        colour.visual.vertex_colors = np.repeat(COLOURS[all_values], 3, axis=0)
        colour.metadata['note'] = report['note']
        colour.export(stage / 'model_closed.glb')
        stl = candidate.copy()
        M = np.eye(4)
        M[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        if base_report.get('output_units') == 'm':
            M[:3, :3] *= 1000
        stl.apply_transform(M)
        stl.export(stage / 'model_closed.stl')
        atomic_json(stage / 'model_closed.evidence.json', {'labels': encode_labels(all_values),
                    'mesh_sha256': sha256(stage / 'model_closed.ply'), 'source_mesh_sha256': original_hash,
                    'note': report['note'], 'inferred_revision': revision})
        report['file_hashes'] = {p.name: sha256(p) for p in stage.iterdir()}
        report['stl_note'] = 'Geometry only, Z-up; units mm if metric, otherwise normalized. See model_closed.evidence.json.'
        atomic_json(stage / 'model_closed.report.json', report)
        if sha256(source) != original_hash or sha256(output / 'evidence.json') != provenance['source_evidence_sha256']:
            raise ValueError('Measured export changed during completion; closed export not published')
        for name in report['file_hashes']:
            (stage / name).replace(output / name)
        (stage / 'model_closed.report.json').replace(output / 'model_closed.report.json')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', nargs='?', type=Path)
    parser.add_argument('--probe-trellis', action='store_true')
    parser.add_argument('--method', choices=['geometric', 'trellis2'], default='geometric')
    parser.add_argument('--epsilon', type=float, default=1e-6)
    args = parser.parse_args()
    if args.probe_trellis:
        print(json.dumps(probe_trellis(), indent=2))
    elif args.job:
        print(json.dumps(complete_job(args.job, completer=TrellisCompleter() if args.method == 'trellis2' else None,
                                      epsilon=args.epsilon), indent=2))
    else:
        parser.error('job or --probe-trellis required')


if __name__ == '__main__':
    main()
