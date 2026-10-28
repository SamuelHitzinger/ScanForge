"""Phase 3 model of record: immutable observations, estimates, hypotheses.

On-demand API (not a Phase 1 stage): ``snapshot_estimate(job)`` pins the selected
mask/pose revision and exported mesh/evidence before a consistency/completion run.
``write_inferred(job, mesh, measured_revision=..., provenance=...)`` is the only
publication helper needed by a completion backend. It writes ``inferred/<rev>``;
it never changes output/, evidence, poses, or the current mask. All inferred faces
remain hypothetical, including a backend's apparently plausible hidden surfaces.

Snapshots copy revisions because normal stage retention can prune old revisions.
Manifests detect accidental mutation; they are not signatures against a malicious
writer that can replace both a file and its manifest.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from .provenance import atomic_json, sha256


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root) or path == root:
        raise ValueError('Path must stay inside its layer directory')
    return path


def revision_dir(job_dir, layer, revision):
    if not isinstance(revision, str) or not re.fullmatch('[0-9a-f]{16}', revision):
        raise ValueError('revision must be 16 lowercase hex characters')
    return inside(Path(job_dir) / layer, revision)


def tree_hashes(root):
    root = Path(root).resolve()
    result = {}
    for p in sorted(root.rglob('*')):
        if p.is_symlink() or not p.resolve().is_relative_to(root):
            raise ValueError('Links are not allowed in immutable recording or revision trees')
        if p.is_file():
            result[p.relative_to(root).as_posix()] = sha256(p)
    return result


def verify_recording(job_dir):
    """Hash *every* source file, refusing changed, missing, or extra recording data.

    This integrity read includes held-out bytes, but never decodes or evaluates them.
    There is no bypass for consistency, coverage, or completion entry points.
    """
    job = Path(job_dir).resolve()
    manifest = read_json(job / 'hh/ingest.json')
    expected = manifest.get('recording_sha256')
    if not isinstance(expected, dict) or not expected:
        raise ValueError('recording has no ingest hashes')
    root = inside(job, manifest['recording_root'])
    actual = tree_hashes(root)
    if actual != expected:
        changed = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
        raise ValueError('recording changed after ingest: ' + ', '.join(changed[:10]))
    return dict(verified=True, files=len(actual), sha256=digest(actual),
                recording_root=manifest['recording_root'])


def _publish(parent, staging, manifest):
    # Normalize JSON key types before comparing a repeated publication with disk.
    manifest = json.loads(json.dumps(dict(manifest, files=tree_hashes(staging)), allow_nan=False))
    revision = digest(manifest)[:16]
    manifest['revision'] = revision
    atomic_json(staging / 'manifest.json', manifest)
    destination = parent / revision
    if destination.exists():
        existing = _inspect(destination)
        if existing != manifest:
            raise ValueError('Revision collision')
    else:
        os.rename(staging, destination)
    return manifest


def _inspect(directory):
    manifest = read_json(directory / 'manifest.json')
    if manifest.get('revision') != directory.name or digest({k: v for k, v in manifest.items()
                                                           if k != 'revision'})[:16] != directory.name:
        raise ValueError('Revision manifest changed')
    files = tree_hashes(directory)
    files.pop('manifest.json', None)
    if files != manifest.get('files'):
        raise ValueError('Revision files changed')
    return manifest


def snapshot_estimate(job_dir):
    """Pin selected component, mask/pose trees, mesh + evidence and export transform.

    Return a manifest with ``revision``, ``selection``, ``mask_revision``,
    ``recording_sha256`` and job-independent relative ``files`` hashes.
    """
    from .poses.contract import read_selected, resolve_selected, revision_path
    from .provenance import current_mask_revision, mask_directory
    from .evidence import load_measured, decode_labels, geometry_sha256

    job = Path(job_dir).resolve()
    recording = verify_recording(job)
    selected = read_selected(job / 'poses')
    poses = resolve_selected(job / 'poses')
    training = {f['id'] for f in read_json(job / 'hh/frames.json')['frames'] if f['use'].get('pose')}
    if any(f.valid and f.id not in training for f in poses.frames):
        raise ValueError('Estimate poses contain held-out tracking frames; test data cannot train the map')
    mask = current_mask_revision(job)
    masks = mask_directory(job)
    if not selected.get('revision') or masks is None:
        raise ValueError('Phase 3 requires immutable pose and mask revisions')
    source_poses = revision_path(job / 'poses', selected['backend'], selected['revision']).parent
    output = job / 'output'
    report, evidence = read_json(output / 'report.json'), read_json(output / 'evidence.json')
    if set(evidence.get('evaluated_view_ids', [])) - training:
        raise ValueError('Measured evidence uses held-out tracking frames')
    if report.get('pose_revision') != poses.revision or report.get('selected_component') != selected['component']:
        raise ValueError('Export and selected pose revision/component disagree; export first')
    if sha256(output / 'model.ply') != evidence['mesh_sha256']:
        raise ValueError('Measured mesh changed since evidence was generated')
    mesh = load_measured(output / 'model.ply')
    if geometry_sha256(mesh) != evidence['geometry_sha256']:
        raise ValueError('Measured mesh face ordering changed')
    decode_labels(evidence['labels'], len(mesh.faces))
    parent = job / 'hh/estimates'
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.estimate-', dir=parent))
    try:
        # Hash before and after copying to reject a concurrent stage publication.
        originals = {'poses': source_poses, 'masks': masks}
        before = {k: tree_hashes(p) for k, p in originals.items()}
        for name, source in originals.items():
            shutil.copytree(source, staging / name)
            if tree_hashes(staging / name) != before[name] or tree_hashes(source) != before[name]:
                raise ValueError('Source revision changed during snapshot')
        (staging / 'output').mkdir()
        for name in ('model.ply', 'evidence.json', 'report.json'):
            source = output / name
            before_hash = sha256(source)
            shutil.copyfile(source, staging / 'output' / name)
            if before_hash != sha256(source) or before_hash != sha256(staging / 'output' / name):
                raise ValueError('Measured export changed during snapshot')
        if read_json(staging / 'output/evidence.json') != evidence or read_json(staging / 'output/report.json') != report:
            raise ValueError('Measured export changed during snapshot')
        if sha256(staging / 'output/model.ply') != evidence['mesh_sha256']:
            raise ValueError('Measured export changed during snapshot')
        return _publish(parent, staging, dict(version=1, layer='estimate', selection=selected,
                        mask_revision=mask, recording_sha256=recording['sha256'],
                        object_frame=poses.component(selected['component']).object_frame))
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def inspect_estimate(job_dir, revision):
    recording = verify_recording(job_dir)
    manifest = _inspect(revision_dir(job_dir, 'hh/estimates', revision))
    if manifest['recording_sha256'] != recording['sha256']:
        raise ValueError('Estimate belongs to another recording')
    return manifest


def list_estimates(job_dir):
    verify_recording(job_dir)
    return [inspect_estimate(job_dir, p.name) for p in sorted((Path(job_dir) / 'hh/estimates').glob('*'))
            if p.is_dir() and re.fullmatch('[0-9a-f]{16}', p.name)]


def list_revisions(job_dir):
    """Inspect retained stage revisions as well as pinned measured estimates."""
    verify_recording(job_dir)
    job = Path(job_dir)
    return dict(masks=[dict(revision=p.name, files=tree_hashes(p)) for p in sorted((job / 'hh/masks').glob('*'))
                       if p.is_dir() and re.fullmatch('[0-9a-f]{16}', p.name)],
                poses=[dict(backend=p.parent.parent.name, revision=p.parent.name,
                            pose=read_json(p), files=tree_hashes(p.parent))
                       for p in sorted((job / 'poses').glob('*/*/poses.json'))],
                estimates=list_estimates(job))


def estimate_mesh(job_dir, revision):
    """Load measured mesh in its component model coordinates, undoing export scale/up."""
    from .evidence import load_measured, decode_labels
    inspect_estimate(job_dir, revision)
    directory = revision_dir(job_dir, 'hh/estimates', revision) / 'output'
    mesh = load_measured(directory / 'model.ply')
    side = read_json(directory / 'evidence.json')
    report = read_json(directory / 'report.json')
    T = np.asarray(report['transform_model_to_output'], float).reshape(4, 4)
    if not np.isfinite(T).all():
        raise ValueError('Invalid export coordinate transform')
    mesh.apply_transform(np.linalg.inv(T))
    return mesh, decode_labels(side['labels'], len(mesh.faces)), report


def write_inferred(job_dir, mesh_path, *, measured_revision, provenance, coordinates='model'):
    """Publish a separate hypothetical mesh; return its content-addressed manifest.

    Coordinates must explicitly be ``model`` or ``output`` of measured_revision.
    Provenance is a JSON dictionary (method/model/config/seed, as applicable).
    Acceptance is separate and never promotes this mesh to measured evidence.
    """
    from .evidence import load_measured, encode_labels
    estimate = inspect_estimate(job_dir, measured_revision)
    if coordinates not in ('model', 'output') or not isinstance(provenance, dict) or not provenance:
        raise ValueError('Inferred publication requires coordinates and nonempty provenance')
    source = Path(mesh_path)
    mesh = load_measured(source)
    parent = Path(job_dir) / 'inferred'
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.inferred-', dir=parent))
    try:
        inferred_labels = np.full(len(mesh.faces), 2, np.uint8)
        mesh.face_attributes['evidence'] = inferred_labels
        mesh.export(staging / 'mesh.ply', include_attributes=True)
        return _publish(parent, staging, dict(version=1, layer='inferred', hypothetical=True,
                        measured_revision=measured_revision, coordinates=coordinates,
                        object_frame=estimate['object_frame'], provenance=provenance,
                        mesh='mesh.ply', face_labels=encode_labels(inferred_labels),
                        note='All geometry in this layer is hypothetical; no measurement claim.'))
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def read_inferred(job_dir, revision):
    manifest = _inspect(revision_dir(job_dir, 'inferred', revision))
    inspect_estimate(job_dir, manifest['measured_revision'])
    if manifest.get('layer') != 'inferred' or manifest.get('hypothetical') is not True:
        raise ValueError('Inferred layer must stay hypothetical')
    return manifest
