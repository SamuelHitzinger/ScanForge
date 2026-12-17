"""v2 stage 3: reconstruct the chosen segment of the published observation dataset.

Published like the dataset itself: every result is an immutable folder
``reconstruction/<revision>/`` built in a fresh staging folder and moved into place atomically;
``reconstruction/current.json`` selects one and is written last. The revision is a function of
the inputs alone (dataset revision, settings, stage code), so a rerun with nothing changed reuses
the folder instead of spending another half hour on the GPU.

A dataset that cannot be reconstructed (too few connected views, views that disagree) is a
normal outcome, not a failed scan: the job keeps its dataset and records why there is no model.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from ...tools import Cancelled
from ..provenance import atomic_json, declare, sha256, tracked
from .dataset import NoDataset, Observations
from .errors import NotReconstructable

ROOT = "reconstruction"
SEGMENTS = ("focus", "background", "occluder")
# COLMAP workspaces are gigabytes; the solved cameras and the logs are what explain a result.
# The shape prior's folder holds two generated meshes (~100 MB); its photo and its record are what explain it.
WORK_DIRS = ("sfm", "mvs", "prior")
KEEP_WORK = ("sfm.npz", "condition.png", "generate.json")
# A reconstruction that ends without a model leaves these (and the logs) outside the stage's own folder.
DIAGNOSTICS = "diagnostics/reconstruction"
KEEP_DIAGNOSTICS = ("sfm.npz", "diagnosis.json")
_REVISION = re.compile(r"[0-9a-f]{16}")
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


class ModelUnavailable(Exception):
    """The dataset cannot be turned into a model. The job still ends with its dataset; the
    caller commits no completion marker, so a later run tries again."""


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def job_mode(job) -> str:
    """The scan mode of the job's accepted request (``scan_request`` in job.json); Normal object for legacy scans."""
    stored = job.get("scan_request") if isinstance(job.get("scan_request"), dict) else {}
    request = stored.get("request") if stored.get("status") == "accepted" else None
    mode = request.get("mode") if isinstance(request, dict) else None
    return mode if isinstance(mode, str) else "normal_object"


def recon_config(job, segment: str):
    from . import pipeline

    return pipeline.config_for(job_mode(job), segment)


def job_settings(job) -> dict:
    """The job's stored choice; jobs created before the stage existed have none (disabled)."""
    block = job.get("reconstruction") if isinstance(job.get("reconstruction"), dict) else {}
    segment = block.get("segment")
    return {"enabled": bool(block.get("enabled")), "segment": segment if segment in SEGMENTS else "focus"}


def _schema() -> str:
    from .pipeline import SCHEMA  # imports torch/open3d: only where the stage is evaluated

    return SCHEMA


def _dataset_revision(job_dir) -> str | None:
    pointer = _read(Path(job_dir) / "prepared/current.json")
    revision = pointer.get("revision") if isinstance(pointer, dict) else None
    return revision if isinstance(revision, str) and _REVISION.fullmatch(revision) else None


def _inputs(ctx):
    revision = _dataset_revision(ctx.job_dir)
    return ["prepared/current.json", *([f"prepared/{revision}/manifest.json"] if revision else [])]


def _config(ctx):
    from dataclasses import asdict
    from . import pipeline

    segment = job_settings(ctx.job)["segment"]
    mode = job_mode(ctx.job)
    profiled = mode in pipeline.PROFILES and segment == "focus"
    return {"schema": _schema(), "segment": segment,
            "reconstruction": asdict(recon_config(ctx.job, segment)),
            # only modes with their own settings carry the key: Normal and legacy scans keep their stage config
            **({"mode": mode} if profiled else {}),
            # whether the shape prior can run, and with which model, decides the result as much as the config does
            "shape_prior_runtime": pipeline.PR.runtime_identity(),
            "colmap_runtime": pipeline.F.runtime_identity()}


def revision_id(dataset_revision: str, config: dict, code_version: str) -> str:
    return hashlib.sha256(_canonical([dataset_revision, config, code_version])).hexdigest()[:16]


def listed_files(report) -> dict:
    """{name: {"bytes", "sha256"}} of the deliverables the report lists (plain names only)."""
    files = report.get("files") if isinstance(report, dict) else None
    if isinstance(files, dict) and isinstance(files.get("files"), dict):
        files = files["files"]  # export.write_model returns {"files": ..., "checks": ...}
    return {name: record for name, record in (files or {}).items()
            if _NAME.fullmatch(str(name)) and isinstance(record, dict)
            and isinstance(record.get("sha256"), str) and type(record.get("bytes")) is int}


def _seal(directory: Path) -> Path:
    """Where the inventory of a published revision is kept: beside the folder, not in it."""
    return directory.parent / f"{directory.name}.seal.json"


def _inventory(directory: Path) -> dict:
    """{relative path: sha256} of every file in the folder: deliverables, evidence, report, logs."""
    return {path.relative_to(directory).as_posix(): sha256(path)
            for path in sorted(directory.rglob("*")) if path.is_file()}


def _verified(directory: Path) -> dict:
    """The report of a published revision, after checking that the folder is exactly what was
    sealed at publication (no file changed, added or removed) and that the report lists its
    deliverables. A folder without a seal is not a publication of this stage and is refused."""
    report = _read(directory / "report.json")
    if not isinstance(report, dict) or report.get("schema") != _schema():
        raise RuntimeError(f"Reconstruction {directory.name} has no valid report")
    sealed = _read(_seal(directory))
    if not isinstance(sealed, dict) or not isinstance(sealed.get("files"), dict):
        raise RuntimeError(f"Reconstruction {directory.name} was modified or is incomplete (it has no seal)")
    present = _inventory(directory)
    changed = sorted(name for name in set(present) | set(sealed["files"]) if present.get(name) != sealed["files"].get(name))
    if changed:
        raise RuntimeError(f"An immutable reconstruction revision was modified ({changed[0]})")
    listed = listed_files(report)
    if not listed:
        raise RuntimeError(f"Reconstruction {directory.name} lists no files")
    for name, record in listed.items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != record["bytes"] or present[name] != record["sha256"]:
            raise RuntimeError(f"An immutable reconstruction revision was modified ({name})")
    return report


def prune_work(directory: Path) -> None:
    """Delete the COLMAP workspaces except the solved cameras and the logs."""
    for name in WORK_DIRS:
        work = Path(directory) / name
        if not work.is_dir():
            continue
        for path in sorted(work.rglob("*"), reverse=True):  # children before their folders
            if path.is_file() and path.name not in KEEP_WORK and path.suffix != ".log":
                path.unlink()
            elif path.is_dir() and not any(path.iterdir()):
                path.rmdir()


def clear_model(job_dir) -> None:
    """Deselect the current model; revisions stay (they are immutable and cheap to reselect)."""
    (Path(job_dir) / ROOT / "current.json").unlink(missing_ok=True)


def summary(report: dict) -> dict:
    """The few numbers a person checks first; report.json has the rest."""
    def get(*keys):
        value = report
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        return value

    return {
        "extent_mm": get("surface", "extent_mm"),
        "frames_registered": get("registration", "frames_registered"),
        "frames_trusted": get("consensus", "trusted"),
        "scale": {"metres_per_unit": get("scale", "metres_per_unit"),
                  "relative_mad": get("scale", "relative_mad")},
        "stereo_fill": get("stereo", "fill_median"),
        # "used" (shapes the model), "not_checked" (used without the check against the pose solve's points),
        # "refused" (measured off and not used), "unused" (no depth, or the outline guard refused it).
        "stereo_status": ("not_checked" if get("stereo", "not_checked") else "used" if get("stereo", "used")
                          else "refused" if get("stereo", "refused") else "unused"),
        "stereo_check": get("stereo", "check"),
        "support": get("surface", "support_vertex_fraction"),
        "unobserved_fraction": get("surface", "unobserved_area_fraction"),
    }


def model_from_current(job_dir) -> dict | None:
    """The job's ``model`` block for the selected revision, or None when nothing is selected."""
    root = Path(job_dir)
    pointer = _read(root / ROOT / "current.json")
    revision = pointer.get("revision") if isinstance(pointer, dict) else None
    if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
        return None
    if pointer.get("dataset_revision") != _dataset_revision(root):
        return None                                          # a model of a dataset that is no longer current
    report = _read(root / ROOT / revision / "report.json")
    if not isinstance(report, dict):
        return None
    prefix = f"{ROOT}/{revision}"
    return {"status": "ready", "revision": revision, "segment": pointer.get("segment"),
            "report": f"{prefix}/report.json",
            "files": {name: f"{prefix}/{name}" for name in listed_files(report)},
            "summary": summary(report),
            "warnings": [str(w) for w in report.get("warnings") or []]}


def keep_diagnostics(staging: Path, job_dir: Path, *, revision: str, segment: str, reason: str) -> None:
    """What explains a reconstruction that did not end in a model, kept outside the staging folder that
    is about to be deleted: the tool logs, the solved cameras and the pose solve's own diagnosis
    (features per view, connected pairs), under ``diagnostics/reconstruction``. One attempt is kept:
    the latest. Never raises; a failure to keep evidence must not replace the reason for the refusal."""
    try:
        target = Path(job_dir) / DIAGNOSTICS
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        kept = []
        for path in sorted(Path(staging).rglob("*")):
            if path.is_file() and (path.suffix == ".log" or path.name in KEEP_DIAGNOSTICS):
                relative = path.relative_to(staging)
                (target / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target / relative)
                kept.append(relative.as_posix())
        atomic_json(target / "refusal.json", {"revision": revision, "segment": segment, "reason": reason,
                                               "files": kept})
    except OSError:
        pass


def _build(ctx, obs, segment: str, parent: Path, target: Path) -> None:
    from . import pipeline  # torch, open3d, COLMAP: loaded only when a model is computed

    staging = Path(tempfile.mkdtemp(prefix=".building-", dir=parent))
    try:
        try:
            report = pipeline.reconstruct(obs, staging, recon_config(ctx.job, segment),
                                          progress=ctx.progress, cancel=ctx.cancel)
        except Cancelled:
            raise
        except Exception as exc:                             # a refusal or a tool failure: keep what explains it
            keep_diagnostics(staging, parent.parent, revision=target.name, segment=segment,
                             reason=str(exc) or type(exc).__name__)
            raise
        if ctx.cancel.is_set():
            raise Cancelled()
        if not isinstance(report, dict) or report.get("dataset_revision") != obs.revision:
            raise RuntimeError("The reconstruction report names another dataset")
        prune_work(staging)
        # Seal first: a folder can then never be in place without the inventory that protects it.
        atomic_json(_seal(target), {"revision": target.name, "files": _inventory(staging)})
        os.replace(staging, target)
        _verified(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _generator_files():
    from . import prior
    return [prior.generator_script()]          # run in the prior's own environment, not imported


@tracked(inputs=_inputs, config=_config, model_revisions={}, code={"files": _generator_files})
def st_reconstruct(ctx):
    root = Path(ctx.job_dir)
    segment = job_settings(ctx.job)["segment"]
    fingerprint = ctx.provenance.fingerprint
    try:
        try:
            obs = Observations.open(root)
        except NoDataset as exc:                             # nothing published to reconstruct;
            raise NotReconstructable(str(exc)) from exc          # a dataset that cannot be read fails the job
        revision = revision_id(obs.revision, fingerprint["config"], fingerprint["code_version"])
        parent = root / ROOT
        parent.mkdir(exist_ok=True)
        target = parent / revision
        if target.exists():
            _verified(target)
            ctx.progress(1.0, "Model ready (unchanged inputs, reused)")
        else:
            _build(ctx, obs, segment, parent, target)
    except NotReconstructable as exc:                    # about the capture; tool, file and code errors fail the job
        reason = str(exc) or type(exc).__name__
        ctx.warnings.append(f"No 3D model: {reason}")
        ctx.update_job({"model": {"status": "unavailable", "reason": reason}})
        raise ModelUnavailable(reason) from exc
    if _dataset_revision(root) != obs.revision:
        raise RuntimeError("The observation dataset changed during reconstruction")
    atomic_json(parent / "current.json", {"revision": revision, "dataset_revision": obs.revision, "segment": segment})
    declare(ctx, outputs=[f"{ROOT}/{revision}", f"{ROOT}/{revision}.seal.json", f"{ROOT}/current.json"])
    model = model_from_current(root)
    ctx.warnings.extend(f"3D model: {w}" for w in (model or {}).get("warnings", []))
    ctx.update_job({"model": model})
