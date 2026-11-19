"""Handheld-only v2 job store and worker. Legacy jobs are readable, never resumed."""

from __future__ import annotations
import json
import os
import queue
import secrets
import shutil
import threading
import time
import traceback
from pathlib import Path
from contextlib import contextmanager
from .config import settings
from .runtime import Context
from scanforge_server.tools import Cancelled, ToolError
from .handheld import stages as hh_stages, provenance as hp
# Not stage code: the scan request is checked here, before any stage runs, and is kept out of every stage's
# fingerprint (docs/SCAN-MODES.md, milestone 1).
from .handheld import scan_request as hsr


# The model stage is registered here rather than in handheld/stages.py on purpose: stages.py is
# part of every stage's code fingerprint (provenance.py imports it), so editing its table would
# make every stored job rerun ingest and segmentation.
RECONSTRUCTION = ("reconstruction", 0.50, "Reconstructing the 3D model")


def model_enabled(job):
    """New jobs store their choice at creation; stored jobs without it keep two stages."""
    from .handheld.recon.stage import job_settings  # provenance: not stage code (light helpers only)

    return hh_stages.is_active(job) and job_settings(job)["enabled"]


def stages_for(job):
    base = hh_stages.stage_list(job)
    if not model_enabled(job):
        return base
    return [(name, weight * 0.5, label) for name, weight, label in base] + [RECONSTRUCTION]


def stage_names_for(job):
    return [s[0] for s in stages_for(job)]


def stage_func(job, name):
    if name == RECONSTRUCTION[0] and model_enabled(job):
        from .handheld.recon.stage import st_reconstruct  # provenance: not stage code

        return st_reconstruct
    return hh_stages.resolve(name, job)


def operations_for(job):
    """(operation, public stage, function, progress base, weight). CPU dataset publication reports
    under segmentation; the model, when enabled, takes the second half of the progress bar."""
    from .handheld import observations  # provenance: not stage code (CPU orchestration)

    share = 0.5 if model_enabled(job) else 1.0
    operations = [
        ("ingest", "ingest", stage_func(job, "ingest"), 0.0, 0.30 * share),
        ("segmentation", "segmentation", stage_func(job, "segmentation"), 0.30 * share, 0.60 * share),
        ("observations", "segmentation", observations.st_observations, 0.90 * share, 0.10 * share),
    ]
    if model_enabled(job):
        operations.append(("reconstruction", "reconstruction", stage_func(job, "reconstruction"), 0.5, 0.5))
    return operations


def run_operation(store, job_id, ctx, record, operation, fn):
    """Run one stage function and commit its provenance marker. Timings and warnings are kept
    on the job even when the stage fails. False when the stage produced no model on purpose."""
    from .handheld.recon.stage import ModelUnavailable  # provenance: not stage code

    started = time.monotonic()
    try:
        try:
            fn(ctx)
        except ModelUnavailable:
            return False
        if ctx.cancel.is_set():
            raise Cancelled()
        record.publish()
        return True
    finally:
        current = store.get(job_id)
        store.update(
            job_id,
            {
                "timings": {
                    **current.get("timings", {}),
                    operation: round(time.monotonic() - started, 2),
                },
                "warnings": list(
                    dict.fromkeys([*current.get("warnings", []), *ctx.warnings])
                ),
            },
        )


def final_text(job):
    model = job.get("model") or {}
    if model.get("status") == "ready":
        return "3D model and segmented scan data ready"
    if model.get("status") == "unavailable":
        return "Segmented scan data ready; no 3D model"
    return "Segmented scan data ready"


def new_id():
    return time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)


class JobStore:
    def __init__(self, root: Path | None = None):
        self.root = root or settings.jobs_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    @contextmanager
    def transaction(self):
        """Serialize revision checks, file edits and queue transitions with job updates."""
        with self._lock:
            yield

    def dir(self, job_id: str) -> Path:
        if not job_id or any(c in job_id for c in "/\\.:"):
            raise KeyError(job_id)
        return self.root / job_id

    def get(self, job_id: str) -> dict:
        path = self.dir(job_id) / "job.json"
        if not path.exists():
            raise KeyError(job_id)
        with self._lock:
            return json.loads(path.read_text(encoding="utf-8"))

    def save(self, job: dict) -> dict:
        with self._lock:
            existing = self.dir(job["id"]) / "job.json"
            if existing.exists() and not hh_stages.is_active(
                json.loads(existing.read_text())
            ):
                raise ValueError("Legacy scan is read-only in v2")
            job["updated"] = time.time()
            path = self.dir(job["id"]) / "job.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(job, indent=1), encoding="utf-8")
            # Windows readers (including external progress viewers/antivirus) may
            # briefly deny delete sharing. Keep the previous complete JSON intact
            # and retry the atomic rename, never fall back to an in-place write.
            for attempt in range(6):
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError as exc:
                    if (
                        getattr(exc, "winerror", None) not in (5, 32, 33)
                        or attempt == 5
                    ):
                        raise
                    time.sleep(0.02 * 2**attempt)
            return job

    def update(self, job_id: str, changes: dict) -> dict:
        with self._lock:
            job = self.get(job_id)
            job.update(changes)
            return self.save(job)

    def mutate(self, job_id: str, fn) -> dict:
        """Atomic read-modify-write: `fn(job)` edits the job in place under the store lock, so
        concurrent requests (e.g. two parallel uploads) never overwrite each other."""
        with self._lock:
            job = self.get(job_id)
            fn(job)
            return self.save(job)

    def create(
        self,
        name: str,
        input_type: str,
        prompt: str = "",
        quality: str = "high",
        hh_route: str | None = None,
        job_id: str | None = None,
        scan_request: dict | None = None,
    ) -> dict:
        """``scan_request``: a request already parsed by scan_request.parse (the create-job body's); it is checked
        against the recording when the upload is checked (scan_request.admit)."""
        if input_type != "handheld" or hh_route not in (None, hh_stages.ROUTE):
            raise ValueError("v2 accepts handheld recordings only")
        hh_route = hh_stages.ROUTE
        job_id = job_id or new_id()
        d = self.dir(job_id)
        if d.exists():
            raise ValueError("Job identity already exists; original files retained")
        (d / "upload").mkdir(parents=True)
        job = {
            "id": job_id,
            "name": name[:80] or "Scan",
            "created": time.time(),
            "input_type": input_type,
            "prompt": prompt[:200],
            "quality": quality if quality in ("high", "max") else "high",
            "status": "uploading",
            "stage": None,
            "progress": 0.0,
            "stage_text": "",
            "error": None,
            "warnings": [],
            "files": {},
            "cache_dir": str(settings.models_cache),
        }
        if input_type == "handheld":
            job["pipeline_version"] = hh_stages.VERSION
            job["hh_route"] = hh_route
            job["segmenter"] = settings.handheld_segmenter
            job["reconstruction"] = {
                "enabled": bool(settings.hh_reconstruct),
                "segment": settings.hh_reconstruct_segment,
            }
            if scan_request is not None:
                job[hsr.API_KEY] = scan_request
        return self.save(job)

    def list(self) -> list[dict]:
        jobs = []
        for d in self.root.iterdir():
            try:
                jobs.append(self.get(d.name))
            except (KeyError, json.JSONDecodeError):
                continue
        return sorted(jobs, key=lambda j: -j["created"])

    def delete(self, job_id: str) -> None:
        if not hh_stages.is_active(self.get(job_id)):
            raise ValueError("Legacy scan is read-only in v2")
        shutil.rmtree(self.dir(job_id), ignore_errors=True)

    def request_model(self, job_id: str, segment: str | None = None) -> dict:
        """Store the model choice and forget only the model stage, so the next run rebuilds the
        model from the published dataset without rerunning segmentation."""
        from .handheld.recon.stage import SEGMENTS, job_settings  # provenance: not stage code

        if segment is not None and segment not in SEGMENTS:
            raise ValueError("segment must be one of " + ", ".join(SEGMENTS))

        def choose(job):
            if not hh_stages.is_active(job):
                raise ValueError("Legacy scan is read-only in v2")
            hsr.check_model_request(job, segment)       # before anything is changed or forgotten
            job["reconstruction"] = {
                "enabled": True,
                "segment": segment or job_settings(job)["segment"],
            }

        with self._lock:
            self.mutate(job_id, choose)
            self.reset_from(job_id, RECONSTRUCTION[0])
            return self.get(job_id)

    def reset_from(self, job_id: str, stage: str) -> None:
        """Forget `stage` and everything after it in the job's stage list (so they run again).
        The model always depends on the stage being reset, so it is deselected too; resetting
        only the model keeps the dataset and its CPU publication."""
        from .handheld.recon.stage import clear_model  # provenance: not stage code

        job = self.get(job_id)
        if not hh_stages.is_active(job):
            raise ValueError("Legacy scan is read-only in v2")
        d = self.dir(job_id) / "stages"
        names = stage_names_for(job)
        idx = names.index(stage)
        later = [] if stage == RECONSTRUCTION[0] else ["observations", RECONSTRUCTION[0]]
        for name in [*names[idx:], *later]:
            (d / f"{name}.done").unlink(missing_ok=True)
        clear_model(self.dir(job_id))
        if job.get("model") is not None:
            self.update(job_id, {"model": None})


class Worker:
    def __init__(self, store, start=True):
        self.store = store
        self.queue = queue.Queue()
        self.cancel_events = {}
        self.current = None
        self._queued = set()
        self._lock = threading.Lock()
        if start:  # the CLI's single-stage runs drive _process themselves
            threading.Thread(
                target=self._loop, daemon=True, name="scanforge-worker"
            ).start()

    def enqueue(self, job_id):
        with self.store.transaction():
            job = self.store.get(job_id)
            if not hh_stages.is_active(job):
                return False
            with self._lock:
                if job_id in self._queued or (
                    job_id == self.current and job["status"] in ("running", "queued")
                ):
                    return False
                self._queued.add(job_id)
            self.store.update(job_id, {"status": "queued", "error": None})
            self.queue.put(job_id)
            return True

    def cancel(self, job_id):
        job = self.store.get(job_id)
        if not hh_stages.is_active(job):
            raise ValueError("Legacy scan is read-only in v2")
        if job["status"] not in ("queued", "running"):
            return False
        event = self.cancel_events.get(job_id)
        if event:
            event.set()
        self.store.update(job_id, {"status": "cancelled"})
        return True

    def resume_pending(self):
        for job in self.store.list():
            if hh_stages.is_active(job) and job["status"] in ("queued", "running"):
                self.enqueue(job["id"])

    def _loop(self):
        while True:
            job_id = self.queue.get()
            with self._lock:
                self._queued.discard(job_id)
                self.current = job_id
            try:
                self._process(job_id)
            except Exception:
                traceback.print_exc()
            finally:
                with self._lock:
                    self.current = None

    def _process(self, job_id, only=None):
        """Run the job's stages in order, skipping those whose provenance is still valid.
        `only` restricts the run to one operation (CLI `reconstruct`)."""
        job = self.store.get(job_id)
        if not hh_stages.is_active(job) or job["status"] == "cancelled":
            return
        from .handheld import (
            observations,
        )  # provenance: not stage code (CPU orchestration)
        from .handheld.recon import stage as recon  # provenance: not stage code

        root = self.store.dir(job_id)
        refusal = hsr.gate(job, root)   # a stated request this server cannot run: refuse before touching anything
        if refusal is not None:
            hsr.refuse(self.store, job_id, refusal)
            return
        cancel = self.cancel_events[job_id] = threading.Event()
        (root / "stages").mkdir(exist_ok=True)
        running = None
        try:
            for operation, public_stage, fn, base, weight in operations_for(job):
                if only is not None and operation != only:
                    continue
                running = operation
                if cancel.is_set():
                    raise Cancelled()
                ctx = Context(
                    root,
                    self.store.get(job_id),
                    cancel,
                    lambda fraction, text, b=base, w=weight: self.store.update(
                        job_id,
                        {"progress": round(b + w * fraction, 4), "stage_text": text},
                    ),
                    lambda changes: self.store.update(job_id, changes),
                )
                record = hp.StageProvenance(ctx, operation, fn)
                if record.marker.exists() and record.valid():
                    if operation == "observations":
                        self.store.update(
                            job_id, {"result": observations.result_from_current(root)}
                        )
                    elif operation == "reconstruction":
                        self.store.update(
                            job_id, {"model": recon.model_from_current(root)}
                        )
                    continue
                if operation in ("ingest", "segmentation"):
                    self.store.reset_from(job_id, operation)
                else:
                    record.marker.unlink(missing_ok=True)
                if operation == "reconstruction":
                    # The dataset stays published (pointer and `result` kept) while the model is built.
                    recon.clear_model(root)
                    cleared = {"model": None, "stage_text": "Preparing the 3D model"}
                else:
                    # A new dataset is coming: a model of the old one must not stay selected.
                    observations.clear_selection(root)
                    recon.clear_model(root)
                    cleared = {"result": None, "stage_text": "Preparing scan data"}
                    if self.store.get(job_id).get("model") is not None:
                        cleared["model"] = None
                self.store.update(
                    job_id,
                    {
                        "status": "running",
                        "stage": public_stage,
                        "operation": operation,
                        **cleared,
                    },
                )
                run_operation(self.store, job_id, ctx, record, operation, fn)
            self.store.update(
                job_id,
                {
                    "status": "done",
                    "stage": None,
                    "operation": None,
                    "progress": 1.0,
                    "stage_text": final_text(self.store.get(job_id)),
                },
            )
        except Cancelled:
            # The dataset was published before the model stage began; stopping or losing the
            # model must not take the finished dataset away.
            keep = {} if running == "reconstruction" else {"result": None}
            if keep:
                observations.clear_selection(root)
            recon.clear_model(root)
            self.store.update(
                job_id,
                {"status": "cancelled", "stage_text": "Cancelled", "model": None, **keep},
            )
        except Exception as exc:
            keep = {} if running == "reconstruction" else {"result": None}
            if keep:
                observations.clear_selection(root)
            recon.clear_model(root)
            self.store.update(
                job_id,
                {"status": "failed", "error": str(exc), "model": None, **keep},
            )
        finally:
            self.cancel_events.pop(job_id, None)
