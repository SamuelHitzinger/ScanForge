"""Handheld v2: ingest -> segmentation. No object-pose or mesh stages."""

from __future__ import annotations
import importlib
import json
import threading
import traceback
import zipfile
import zlib
from pathlib import Path
from scanforge_server.tools import ToolError
from . import bundle as hb, passes as hp

VERSION = 3
ROUTE = "v2"
ROUTES = (ROUTE,)
HANDHELD_STAGES = [
    ("ingest", 0.30, "Preparing calibrated observations"),
    ("segmentation", 0.70, "Segmenting and categorizing scan data"),
]
STAGE_FUNCS = {
    "ingest": "ingest:st_ingest",
    "segmentation": "masks:st_masks",
}
PREPARE_LOCK = threading.Lock()


def is_active(job):
    return (
        job.get("input_type") == "handheld"
        and job.get("pipeline_version") == VERSION
        and job.get("hh_route") == ROUTE
    )


def route(job=None):
    if not is_active(job or {}):
        raise ToolError("Legacy scan is read-only in v2")
    return ROUTE


def stage_list(job=None):
    return HANDHELD_STAGES if is_active(job or {}) else []


def stage_names(job=None):
    return [s[0] for s in stage_list(job)]


def stage_funcs(job=None):
    return STAGE_FUNCS if is_active(job or {}) else {}


def resolve(name, job=None):
    route(job)
    module, func = STAGE_FUNCS[name].split(":")
    return getattr(importlib.import_module(f"{__package__}.{module}"), func)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def segmentation_report(job_dir):
    from .provenance import mask_directory

    directory = mask_directory(job_dir)
    return (directory or Path(job_dir) / "hh/seg") / "report.json"


def invalidate(store, job_id, edit):
    from .observations import clear_selection  # provenance: not stage code (pointer invalidation only)

    stage = {
        "corrections": "segmentation",
        "segmentation": "segmentation",
        "ingest": "ingest",
    }[edit]
    store.reset_from(job_id, stage)
    clear_selection(store.dir(job_id))
    store.update(job_id, {"result": None})
    return stage


def _check(b) -> tuple[list[str], list[str]]:
    """(errors, warnings) from Bundle.validate_for_handheld / handheld_warnings, sharing one
    verify() pass (it checksums every file)."""
    if not hasattr(b, "validate_for_handheld"):
        return ["This version of the server can't check handheld recordings."], []
    report = b.verify()
    errors = [str(e) for e in b.validate_for_handheld(report)]
    warnings = (
        [str(w) for w in b.handheld_warnings(report)]
        if hasattr(b, "handheld_warnings")
        else []
    )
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
            zips[0].unlink(
                missing_ok=True
            )  # the unpacked recording is the data from now on
        elif not bundle_dir.exists():
            raise hb.BundleError(
                "No recording was uploaded (expected the recording .zip)."
            )
        else:
            root = hb.find_root(bundle_dir)
        errors, warnings = _check(hb.Bundle.load(root))
    except (
        hb.BundleError,
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        NotImplementedError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ) as e:
        errors, warnings = [str(e) or type(e).__name__], []
    except (
        Exception
    ) as e:  # a bug in the check must not leave the job stuck in "uploading"
        traceback.print_exc()
        errors, warnings = [f"The check itself failed ({type(e).__name__}: {e})."], []
    info = {
        "root": root.relative_to(d).as_posix() if root else None,
        "errors": errors,
        "warnings": warnings,
    }
    if errors:
        text = " ".join(
            e if e.endswith((".", "!", "?")) else e + "." for e in errors[:5]
        )
        if len(errors) > 5:
            text += f" (and {len(errors) - 5} more)"
        store.update(
            job_id,
            {
                "status": "failed",
                "stage": None,
                "progress": 0.0,
                "recording": info,
                "error": "Couldn't use the recording: " + text,
                "warnings": warnings,
            },
        )
        return False

    # Which object (capture group) and which pass the recording is: the app's project UUID and pass fields
    # (passes.py). Recorded for every job; processing does not read it.
    try:
        capture = hp.capture_identity(json.loads((root / "manifest.json").read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        capture = None

    def keep(job):
        job["recording"] = info
        job["capture"] = capture
        job["error"] = None
        job["warnings"] = list(dict.fromkeys(job.get("warnings", []) + warnings))

    store.mutate(job_id, keep)
    return True
