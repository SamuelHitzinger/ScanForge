"""Stage 4 and reusable corrected-mask pose runs.

``run_poses(job_dir, labels_dir, *, pass_number=1, backend='colmap_masked',
config=None, report_path=None, events_path=None, select=None, cancel=None,
progress=None, warnings=None) -> PoseResult``

config contains ``colmap_masked`` and/or ``bundlesdf`` backend option dictionaries.
Mask PNGs must be working-resolution labels. report/events default to siblings of
labels_dir; pass explicit originals for a pass-2 directory containing labels only.
Pass 1 prefers triangulated support, then frame count, unless selection is manual. Pass 2 publishes
an immutable candidate without changing selection by default; geomcheck accepts
it with contract.write_selected or leaves the pass-1 pointer untouched. ``both``
returns/selects COLMAP and publishes BundleSDF independently if its probe succeeds.
Consumers use contract.revision_path / resolve_selected. COLMAP revisions include
colmap/<component>/*.txt, points/<component>.ply, database.db and database_stats.json.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

from ...pipeline.tools import ToolError
from ..provenance import StageProvenance, atomic_json, declare, mask_directory, tracked
from . import colmap_masked, contract


class BackendUnavailable(ToolError):
    pass


class ComponentSelectionRequired(ToolError):
    def __init__(self, result, reason):
        super().__init__(reason)
        self.result = result


def stage_key(fingerprint) -> str:
    """Digest of the pose stage's inputs, config, model revisions and code version."""
    return hashlib.sha256(json.dumps(fingerprint, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _require_component_choice(job_dir, key=None):
    """Raise for a pending component choice. A candidate pinned under other stage inputs (the
    worker stopped before the pose stage committed and inputs, config or the back-end changed
    since) is never reused: the selection it replaced is restored and the poses recomputed.
    Returns True when the recomputed result must ask for a component again."""
    poses = Path(job_dir) / 'poses'
    pending = contract.read_selection_required(poses)
    if not pending:
        return False
    raw = json.loads((poses / 'selection_required.json').read_text(encoding='utf-8'))
    if key is None or raw.get('stage_key') == key:
        raise ComponentSelectionRequired(
            contract.read_revision(poses, pending['backend'], pending['revision']), pending['reason'])
    previous = raw.get('previous_selection')
    restored = False
    if isinstance(previous, dict) and previous.get('revision'):
        try:
            contract.write_selected(poses, previous['backend'], previous['revision'], previous['component'],
                                    pass_number=previous.get('pass', 1), manual=bool(previous.get('manual')))
            restored = True
        except contract.PoseContractError:
            pass
    (poses / 'selection_required.json').unlink(missing_ok=True)
    # Without the earlier choice to remap, never fall through to automatic selection.
    return not restored


def _run_colmap(job_dir, labels_dir, **kwargs):
    return colmap_masked.run_colmap(job_dir, labels_dir, **kwargs)


def _run_bundlesdf(job_dir, labels_dir, *, config=None, pass_number=1,
                   report_path=None, events_path=None, **kwargs):
    try:
        module = importlib.import_module('.bundlesdf', __package__)
    except ModuleNotFoundError as exc:
        if exc.name != __package__ + '.bundlesdf':
            raise
        raise BackendUnavailable('BundleSDF is not installed; not evaluated — environment blocked') from exc
    cfg = dict(config or {})
    probe = module.probe_environment(cfg)
    if not probe.get('ok'):
        raise BackendUnavailable('BundleSDF ' + probe.get('status', 'environment probe failed'))
    # BundleSDF's documented adapter currently consumes the current mask revision.
    # Never silently run pass 1 again while claiming to evaluate corrected labels.
    current = mask_directory(Path(job_dir))
    if current is None or (current / 'labels').resolve() != Path(labels_dir).resolve():
        raise BackendUnavailable('BundleSDF corrected-mask override is not supported by its current adapter')
    if report_path is not None and Path(report_path).resolve() != (current / 'report.json').resolve():
        raise BackendUnavailable('BundleSDF report override is not supported by its current adapter')
    if events_path is not None and Path(events_path).resolve() != (current / 'events.jsonl').resolve():
        raise BackendUnavailable('BundleSDF event override is not supported by its current adapter')
    cfg['pass_number'] = pass_number
    return module.run_bundlesdf(Path(job_dir), cfg)


def _select(job_dir, result, pass_number, key=None, reselect=False):
    poses = Path(job_dir) / 'poses'
    reselect = _require_component_choice(job_dir, key) or reselect
    if reselect:
        reason = 'The inputs changed while a component choice was pending; please select a reconstruction component again.'
        atomic_json(poses / 'selection_required.json', {
            'backend': result.backend['name'], 'revision': result.revision, 'pass': pass_number,
            'reason': reason, 'previous_selection': None, 'stage_key': key})
        (poses / 'selected.json').unlink(missing_ok=True)
        raise ComponentSelectionRequired(result, reason)
    if (poses / 'selected.json').exists():
        selected = contract.read_selected(poses)
        if selected.get('manual'):
            old = contract.resolve_selected(poses)
            def mask_inputs(value):
                path = contract.revision_path(poses, value.backend['name'], value.revision).parent / 'revision.json'
                inputs = json.loads(path.read_text(encoding='utf-8'))['input_fingerprint']
                if isinstance(inputs, list):
                    # Joined revisions preserve sources from multiple recordings;
                    # only this job's source masks govern its local selection.
                    return {source['mask_revision'] for source in inputs if isinstance(source, dict)
                            and source.get('mask_revision') and Path(source.get('job', job_dir)).resolve() == Path(job_dir).resolve()}
                return {Path(p).parts[2] for p in inputs if len(Path(p).parts) >= 4
                        and Path(p).parts[:2] == ('hh', 'masks')}
            before, after = mask_inputs(old), mask_inputs(result)
            current = mask_directory(Path(job_dir))
            masks_current = current is None or before == {current.name}
            if masks_current and ((before and before == after) or old.revision == result.revision):
                return
            old_ids = {f.id for f in old.component_frames(selected['component'])}
            matches = []
            for c in result.components:
                ids = {f.id for f in result.component_frames(c.id)}
                overlap = old_ids & ids
                # A strict majority in BOTH directions prevents silently choosing
                # a split fragment or a merged component containing other tracks.
                if len(ids) >= 2 and len(overlap) > len(old_ids) / 2 and len(overlap) > len(ids) / 2:
                    matches.append((c.id, overlap))
            if len(matches) != 1 or (current is not None and after != {current.name}):
                reason = 'Masks changed; please select a reconstruction component again. The previous component cannot be mapped unambiguously.'
                # Publish the recoverable gate before removing the old pointer.
                # A retry must never treat this as a fresh automatic selection.
                atomic_json(poses / 'selection_required.json', {
                    'backend': result.backend['name'], 'revision': result.revision,
                    'pass': pass_number, 'reason': reason, 'previous_selection': selected, 'stage_key': key})
                (poses / 'selected.json').unlink()
                raise ComponentSelectionRequired(result, reason)
            component, overlap = matches[0]
            contract.write_selected(poses, result.backend['name'], result.revision, component,
                                    pass_number=pass_number, manual=True)
            atomic_json(poses / 'selection_remap.json', {'from': selected,
                'to': contract.read_selected(poses), 'overlap_frames': sorted(overlap),
                'from_mask_revisions': sorted(before), 'to_mask_revisions': sorted(after),
                'reason': 'mask_inputs_changed; mutual_majority_frame_overlap'})
            return
    candidates = [c for c in result.components if c.frames >= 2]
    if not candidates:
        raise ToolError("Couldn't place enough frames of the object to select a reconstruction.")
    # Repeated stationary views can outnumber a useful moving component while
    # contributing almost no structure. Points are already triangulated by the
    # backend; frame count alone is not evidence of reconstruction coverage.
    strongest = min(candidates, key=lambda c: (-c.points, -c.frames, c.id))
    contract.write_selected(poses, result.backend['name'], result.revision, strongest.id, pass_number=pass_number)


def run_poses(job_dir, labels_dir, *, pass_number=1, backend='colmap_masked', config=None,
              report_path=None, events_path=None, select=None, cancel=None, progress=None, warnings=None,
              stage_key=None):
    """Publish a pose revision; pass-2 candidates leave selection untouched by default."""
    if backend not in ('colmap_masked', 'bundlesdf', 'both'):
        raise ValueError(f'Unknown pose backend {backend!r}')
    if pass_number not in (1, 2):
        raise ValueError('pass_number must be 1 or 2')
    should_select = pass_number == 1 if select is None else select
    reselect = _require_component_choice(job_dir, stage_key) if should_select else False
    cfg = dict(config or {})
    if set(cfg) - {'colmap_masked', 'bundlesdf'}:
        raise ValueError('Pose config must contain colmap_masked and/or bundlesdf dictionaries')
    options = dict(pass_number=pass_number, report_path=report_path, events_path=events_path,
                   cancel=cancel, progress=progress, warnings=warnings)
    result, colmap_error = None, None
    if backend in ('colmap_masked', 'both'):
        try:
            result = _run_colmap(job_dir, labels_dir, config=cfg.get('colmap_masked'), **options)
        except ToolError as exc:
            if backend != 'both':
                raise
            colmap_error = exc
    if backend in ('bundlesdf', 'both'):
        try:
            bundle = _run_bundlesdf(job_dir, labels_dir, config=cfg.get('bundlesdf'), **options)
            if backend == 'bundlesdf':
                result = bundle
        except BackendUnavailable as exc:
            if backend == 'bundlesdf':
                raise
            if warnings is not None:
                warnings.append(str(exc))
    if colmap_error is not None:
        raise colmap_error
    if should_select:
        _select(job_dir, result, pass_number, stage_key, reselect)
    return result


def _config(ctx):
    return {'backend': ctx.job.get('pose_backend', 'colmap_masked'),
            'backends': ctx.job.get('pose_config', {}),
            'colmap_defaults': colmap_masked.configuration(ctx.job.get('pose_config', {}).get('colmap_masked'))}


def _inputs(ctx):
    paths = ['images', 'hh/frames.json', 'hh/camera.json', 'hh/masks/current.json']
    directory = mask_directory(ctx.job_dir)
    if directory is not None:
        paths += [str((directory / name).relative_to(ctx.job_dir)) for name in ('labels', 'report.json', 'events.jsonl')]
    if ctx.job.get('pose_backend') in ('bundlesdf', 'both'):
        paths += ['hh/depth']
    return paths


def _models(ctx):
    models = dict(ctx.job.get('model_revisions', {}))
    if ctx.job.get('pose_backend', 'colmap_masked') != 'bundlesdf':
        models['colmap'] = colmap_masked.colmap_version()
    if ctx.job.get('pose_backend') in ('bundlesdf', 'both'):
        try:
            module = importlib.import_module('.bundlesdf', __package__)
            models['bundlesdf'] = module.UPSTREAM_COMMIT
            # Use the publication's full implementation digest before deciding
            # to resume too: the server source alone excludes scripts/bundlesdf.
            models['bundlesdf_implementation'] = module._code_hash()
            models['bundlesdf_environment'] = module.probe_environment(ctx.job.get('pose_config', {}).get('bundlesdf'))
        except ModuleNotFoundError:
            models['bundlesdf'] = 'unavailable'
    return models


# BundleSDF is imported by name (importlib) so a missing backend is reported, not fatal.
@tracked(inputs=_inputs, config=_config, model_revisions=_models,
         code={'modules': ['scanforge_server.handheld.poses.bundlesdf']})
def st_poses(ctx):
    """Worker entry point; also supports direct stage calls in E1/tests."""
    own = not hasattr(ctx, 'provenance') or ctx.provenance.name != 'poses'
    if own:
        StageProvenance(ctx, 'poses', st_poses)
    directory = mask_directory(ctx.job_dir)
    if directory is None:
        raise ToolError('Confirm an object mask revision before placing object frames.')
    pending_error = None
    try:
        result = run_poses(ctx.job_dir, directory / 'labels', backend=ctx.job.get('pose_backend', 'colmap_masked'),
                           config=ctx.job.get('pose_config'), cancel=ctx.cancel, progress=ctx.progress,
                           warnings=ctx.warnings, stage_key=stage_key(ctx.provenance.fingerprint))
    except ComponentSelectionRequired as exc:
        # Pose computation completed; retain its provenance while the user
        # chooses a component. Only downstream stages must wait.
        result, pending_error = exc.result, exc
    declare(ctx, outputs=[str(contract.revision_path(ctx.job_dir / 'poses', result.backend['name'], result.revision)
                              .parent.relative_to(ctx.job_dir))])
    # The optional second backend is also an immutable stage output.
    if ctx.job.get('pose_backend') == 'both':
        pointer = ctx.job_dir / 'poses/bundlesdf/current.json'
        if pointer.exists():
            bundle = contract.read_revision(ctx.job_dir / 'poses', 'bundlesdf')
            declare(ctx, outputs=[str(contract.revision_path(ctx.job_dir / 'poses', 'bundlesdf', bundle.revision)
                                      .parent.relative_to(ctx.job_dir))])
    if own:
        ctx.provenance.publish()
    if pending_error:
        raise pending_error
    return result
