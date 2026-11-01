"""Handheld stage list (docs/HANDHELD-IMPL.md §7), run by jobs.Worker like the static list.

Stage functions are named "module:function" inside this package and imported only when the
stage runs, so a part that isn't built yet fails its stage with a clear message instead of
breaking the server. RESET_FROM says where each kind of edit restarts processing; `prepare`
is the bundle check that POST /start and the CLI run before a job is queued.

Two routes (job field ``hh_route``, docs/BUNDLESDF-ROUTE.md): "classic" (the tables below;
also every job without the field) and "bundlesdf" (BUNDLESDF_*: BundleSDF tracks the dense
RGB-D stream and its neural SDF yields the textured mesh). Route-dependent callers use
stage_list / stage_funcs / reset_table / pose_stage with the job, never the classic tables."""
from __future__ import annotations

import importlib
import json
import threading
import traceback
import zipfile
import zlib
from pathlib import Path

from ..pipeline.tools import ToolError
from . import bundle as hb

# Stage name, weight for overall progress, user-facing label
HANDHELD_STAGES = [
    ("ingest", 0.04, "Unpacking the recording"),
    ("masks", 0.14, "Following the object in every frame"),
    ("review", 0.0, "Waiting for you to confirm the object"),
    ("poses", 0.16, "Tracking the object's position"),
    ("identity", 0.10, "Checking the outline against the object's shape"),
    ("review2", 0.0, "Waiting for you to confirm the geometry check"),
    ("scale", 0.02, "Measuring scale"),
    ("orient", 0.01, "Finding which way is up"),
    ("dense", 0.30, "Computing depth"),
    ("mesh", 0.15, "Building the surface"),
    ("evidence", 0.04, "Marking measured and missing surfaces"),
    ("export", 0.04, "Exporting the model"),
]
STAGE_NAMES = [s[0] for s in HANDHELD_STAGES]
# Review gates belong to the runner, not stage functions.
STAGE_FUNCS = {
    "ingest": "ingest:st_ingest", "masks": "masks:st_masks", "poses": "poses.runner:st_poses",
    "identity": "geomcheck:st_identity", "scale": "scale:st_scale", "orient": "orient:st_orient",
    "dense": "dense:st_dense", "mesh": "mesh:st_mesh", "evidence": "evidence:st_evidence",
    "export": "export:st_export",
}
# Edit -> first stage that runs again (IMPL §7 "edits reset from"). Keyed by the stage whose input
# or result the user changed; "component" is the component picker (IMPL §8).
RESET_FROM = {
    "ingest": "ingest", "review": "masks", "poses": "poses", "identity": "identity",
    "component": "identity", "scale": "evidence", "review2": "masks", "orient": "export", "dense": "dense",
    "mesh": "mesh", "evidence": "export",
}
CLASSIC, BUNDLESDF = "classic", "bundlesdf"
ROUTES = (CLASSIC, BUNDLESDF)
BUNDLESDF_STAGES = [
    ("ingest", 0.04, "Unpacking the recording"),
    ("masks", 0.20, "Following the object in every frame"),
    ("review", 0.0, "Waiting for you to confirm the object"),
    ("bundlesdf", 0.68, "Tracking the object and building its surface"),
    ("orient", 0.01, "Finding which way is up"),
    ("export", 0.07, "Exporting the textured model"),
]
BUNDLESDF_FUNCS = {
    "ingest": "ingest:st_ingest", "masks": "masks:st_masks", "bundlesdf": "bundlesdf_stage:st_bundlesdf",
    "orient": "orient:st_orient", "export": "export:st_export_textured",
}
# Same edit keys as RESET_FROM (the API names edits, not stages). Stages that do not exist in
# this route map to the route stage that now owns their work: BundleSDF produces poses, the
# component and the surface; the export alone applies manual scale and orientation.
BUNDLESDF_RESET_FROM = {
    "ingest": "ingest", "review": "masks", "poses": "bundlesdf", "identity": "bundlesdf",
    "component": "orient", "scale": "export", "review2": "masks", "orient": "export",
    "dense": "bundlesdf", "mesh": "bundlesdf", "evidence": "export", "bundlesdf": "bundlesdf",
}
# Manual corrections made on an earlier result (POST /scale, /orient). They refer to that
# result's pose frame, so they are dropped when poses are estimated again (poses, identity).
FRAME_OVERRIDES = ("manual_scale", "orient_override")
# Segmentation summary the review gate reads (written by the masks stage)
REVIEW_REPORT = "hh/seg/report.json"
REVIEW2_REPORT = "hh/geomcheck/report.json"
REVIEW_GATES = ("review", "review2")
# Held by callers around "is it still unchecked? -> prepare -> enqueue", so a repeated /start
# (e.g. the phone retrying a lost reply) never unpacks into bundle/ while another one does.
PREPARE_LOCK = threading.Lock()


def route(job: dict | None) -> str:
    """The job's handheld route; a job without the field (stored before routes) is classic."""
    value = (job or {}).get("hh_route") or CLASSIC
    if value not in ROUTES:
        raise ToolError(f"Unknown handheld route {value!r}")
    return value


def stage_list(job: dict | None) -> list[tuple[str, float, str]]:
    return BUNDLESDF_STAGES if route(job) == BUNDLESDF else HANDHELD_STAGES


def stage_names(job: dict | None) -> list[str]:
    return [s[0] for s in stage_list(job)]


def stage_funcs(job: dict | None) -> dict:
    return BUNDLESDF_FUNCS if route(job) == BUNDLESDF else STAGE_FUNCS


def reset_table(job: dict | None) -> dict:
    return BUNDLESDF_RESET_FROM if route(job) == BUNDLESDF else RESET_FROM


def pose_stage(job: dict | None) -> str:
    """The stage that publishes the selected pose revision (and so the object frame)."""
    return "bundlesdf" if route(job) == BUNDLESDF else "poses"


def resolve(name: str, job: dict | None = None):
    """The function for stage `name`, imported now. ToolError if this version doesn't have it."""
    spec = stage_funcs(job)[name]
    module, _, func = spec.partition(":")
    path = f"{__package__}.{module}"
    try:
        mod = importlib.import_module(path)
    except ModuleNotFoundError as e:
        # Only the stage's own module (or its package) missing means "not built"; a missing
        # dependency inside it is a real error and surfaces as such.
        if e.name and (path == e.name or path.startswith(e.name + ".")):
            raise ToolError(f"The handheld '{name}' step ({spec}) is not available in this version.") from e
        raise
    fn = getattr(mod, func, None)
    if not callable(fn):
        raise ToolError(f"The handheld '{name}' step ({spec}) is not available in this version.")
    return fn


def read_json(path: Path):
    """Parsed JSON, or None if the file is missing or unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def review_report(job_dir: Path, gate="review") -> Path:
    """Review uses the immutable selected masks; legacy builders may still use hh/seg."""
    from .provenance import mask_directory
    if gate == "review2":
        return job_dir / REVIEW2_REPORT
    directory = mask_directory(job_dir)
    return directory / "report.json" if directory else job_dir / REVIEW_REPORT


def invalidate(store, job_id: str, edit: str) -> str:
    """Forget the stages an edit makes stale (RESET_FROM) and return the stage that runs next."""
    stage = reset_table(store.get(job_id))[edit]
    store.reset_from(job_id, stage)
    clear_frame_overrides(store, job_id, stage)
    return stage


def clear_frame_overrides(store, job_id: str, stage: str) -> None:
    """A newly computed pose frame invalidates manual measurements, including on resume."""
    job = store.get(job_id)
    names = stage_names(job)
    if names.index(stage) <= names.index(pose_stage(job)):
        # A changed producer invalidates its pending candidate as well. Restore
        # the original manual intent so a new run must remap it or ask again.
        from .poses import contract  # provenance: not stage code (runner bookkeeping)
        poses = store.dir(job_id) / "poses"
        pending = read_json(poses / "selection_required.json")
        if isinstance(pending, dict):
            previous = pending["previous_selection"]
            contract.write_selected(poses, previous["backend"], previous["revision"], previous["component"],
                                    pass_number=previous["pass"], manual=True)
            (poses / "selection_required.json").unlink()
            store.update(job_id, {"review_gate": None})
    # Classic: identity may still replace the pose frame; the route has no later producer.
    last_pose_producer = "identity" if route(job) == CLASSIC else pose_stage(job)
    if names.index(stage) <= names.index(last_pose_producer):
        def drop(job):
            dropped = [k for k in FRAME_OVERRIDES if job.pop(k, None) is not None]
            note = ("Your manual scale or up direction was cleared because the object is tracked again; "
                    "set it again on the new model.")
            if dropped and note not in job.setdefault("warnings", []):
                job["warnings"].append(note)

        store.mutate(job_id, drop)


def _check(b) -> tuple[list[str], list[str]]:
    """(errors, warnings) from Bundle.validate_for_handheld / handheld_warnings, sharing one
    verify() pass (it checksums every file)."""
    if not hasattr(b, "validate_for_handheld"):
        return ["This version of the server can't check handheld recordings."], []
    report = b.verify()
    errors = [str(e) for e in b.validate_for_handheld(report)]
    warnings = [str(w) for w in b.handheld_warnings(report)] if hasattr(b, "handheld_warnings") else []
    return errors, warnings


def prepare(store, job_id: str) -> bool:
    """Unpack the uploaded recording into bundle/ and check it before the job is queued (POST
    /start, retry before the first run, CLI). Errors fail the job with a clear message, warnings
    are kept. True if the job can be queued."""
    d = store.dir(job_id)
    bundle_dir = d / "bundle"
    root = None
    try:
        zips = sorted(p for p in (d / "upload").rglob("*.zip"))
        if len(zips) > 1:
            raise hb.BundleError(f"Expected one recording, got {len(zips)} zip files.")
        if zips:
            root = hb.extract_zip(zips[0], bundle_dir)
            zips[0].unlink(missing_ok=True)  # the unpacked recording is the data from now on
        elif not bundle_dir.exists():
            raise hb.BundleError("No recording was uploaded (expected the recording .zip).")
        else:
            root = hb.find_root(bundle_dir)
        errors, warnings = _check(hb.Bundle.load(root))
    except (hb.BundleError, zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, OSError,
            ValueError, KeyError, TypeError, AttributeError) as e:
        errors, warnings = [str(e) or type(e).__name__], []
    except Exception as e:  # a bug in the check must not leave the job stuck in "uploading"
        traceback.print_exc()
        errors, warnings = [f"The check itself failed ({type(e).__name__}: {e})."], []
    info = {"root": root.relative_to(d).as_posix() if root else None, "errors": errors, "warnings": warnings}
    if errors:
        text = " ".join(e if e.endswith((".", "!", "?")) else e + "." for e in errors[:5])
        if len(errors) > 5:
            text += f" (and {len(errors) - 5} more)"
        store.update(job_id, {"status": "failed", "stage": None, "progress": 0.0, "recording": info,
                              "error": "Couldn't use the recording: " + text, "warnings": warnings})
        return False

    def keep(job):
        job["recording"] = info
        job["error"] = None
        job["warnings"] = list(dict.fromkeys(job.get("warnings", []) + warnings))

    store.mutate(job_id, keep)
    return True
