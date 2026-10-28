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

import importlib
from pathlib import Path

from ...pipeline.tools import ToolError
from ..provenance import StageProvenance, declare, mask_directory, tracked
from . import colmap_masked, contract


class BackendUnavailable(ToolError):
    pass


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


def _select(job_dir, result, pass_number):
    poses = Path(job_dir) / 'poses'
    if (poses / 'selected.json').exists() and contract.read_selected(poses).get('manual'):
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
              report_path=None, events_path=None, select=None, cancel=None, progress=None, warnings=None):
    """Publish a pose revision; pass-2 candidates leave selection untouched by default."""
    if backend not in ('colmap_masked', 'bundlesdf', 'both'):
        raise ValueError(f'Unknown pose backend {backend!r}')
    if pass_number not in (1, 2):
        raise ValueError('pass_number must be 1 or 2')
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
    should_select = pass_number == 1 if select is None else select
    if should_select:
        _select(job_dir, result, pass_number)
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
            models['bundlesdf_environment'] = module.probe_environment(ctx.job.get('pose_config', {}).get('bundlesdf'))
        except ModuleNotFoundError:
            models['bundlesdf'] = 'unavailable'
    return models


@tracked(inputs=_inputs, config=_config, model_revisions=_models)
def st_poses(ctx):
    """Worker entry point; also supports direct stage calls in E1/tests."""
    own = not hasattr(ctx, 'provenance') or ctx.provenance.name != 'poses'
    if own:
        StageProvenance(ctx, 'poses', st_poses)
    directory = mask_directory(ctx.job_dir)
    if directory is None:
        raise ToolError('Confirm an object mask revision before placing object frames.')
    result = run_poses(ctx.job_dir, directory / 'labels', backend=ctx.job.get('pose_backend', 'colmap_masked'),
                       config=ctx.job.get('pose_config'), cancel=ctx.cancel, progress=ctx.progress,
                       warnings=ctx.warnings)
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
    return result
