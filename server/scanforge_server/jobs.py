"""Job storage (one folder per job with job.json) and the single GPU worker."""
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

from .config import settings
from .pipeline import stages
from .pipeline.tools import Cancelled, ToolError

# Stage name, weight for overall progress, user-facing label
STAGES = [
    ("ingest", 0.03, "Preparing photos"),
    ("sfm", 0.14, "Placing the photos in 3D"),
    ("scale", 0.03, "Measuring scale"),
    ("keyframes", 0.06, "Finding the object"),
    ("review", 0.0, "Waiting for you to confirm the object"),
    ("allmasks", 0.10, "Isolating the object in every photo"),
    ("dense", 0.38, "Computing depth"),
    ("mesh", 0.20, "Building the surface"),
    ("export", 0.06, "Exporting the model"),
]
STAGE_FUNCS = {
    "ingest": stages.st_ingest, "sfm": stages.st_sfm, "scale": stages.st_scale,
    "keyframes": stages.st_keyframes, "allmasks": stages.st_allmasks, "dense": stages.st_dense,
    "mesh": stages.st_mesh, "export": stages.st_export,
}
STAGE_NAMES = [s[0] for s in STAGES]


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)


class JobStore:
    def __init__(self, root: Path | None = None):
        self.root = root or settings.jobs_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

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
            job["updated"] = time.time()
            path = self.dir(job["id"]) / "job.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(job, indent=1), encoding="utf-8")
            os.replace(tmp, path)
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

    def create(self, name: str, input_type: str, prompt: str = "", quality: str = "high",
               auto_confirm: bool = False) -> dict:
        job_id = new_id()
        d = self.dir(job_id)
        (d / "upload").mkdir(parents=True)
        job = {"id": job_id, "name": name[:80] or "Scan", "created": time.time(), "input_type": input_type,
               "prompt": prompt[:200], "quality": quality if quality in ("high", "max") else "high",
               "auto_confirm": bool(auto_confirm), "status": "uploading", "stage": None, "progress": 0.0,
               "stage_text": "", "error": None, "warnings": [], "files": {}, "cache_dir": str(settings.models_cache)}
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
        shutil.rmtree(self.dir(job_id), ignore_errors=True)

    def reset_from(self, job_id: str, stage: str) -> None:
        """Forget `stage` and everything after it (so they run again)."""
        d = self.dir(job_id) / "stages"
        idx = STAGE_NAMES.index(stage)
        for name in STAGE_NAMES[idx:]:
            (d / f"{name}.done").unlink(missing_ok=True)


class Worker:
    """Processes one job at a time (the GPU is the bottleneck)."""

    def __init__(self, store: JobStore):
        self.store = store
        self.queue: queue.Queue[str] = queue.Queue()
        self.cancel_events: dict[str, threading.Event] = {}
        self.current: str | None = None
        self._queued: set[str] = set()
        self._lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True, name="scanforge-worker").start()

    def enqueue(self, job_id: str) -> None:
        try:
            if self.store.get(job_id).get("input_type") == "lab":
                return  # Sensor Lab recordings are stored and checked, never reconstructed
        except KeyError:
            return
        with self._lock:
            if job_id in self._queued or job_id == self.current:
                return
            self._queued.add(job_id)
        self.store.update(job_id, {"status": "queued", "error": None})
        self.queue.put(job_id)

    def cancel(self, job_id: str) -> None:
        ev = self.cancel_events.get(job_id)
        if ev:
            ev.set()
        with self._lock:
            self._queued.discard(job_id)
        try:
            job = self.store.get(job_id)
            if job["status"] in ("queued", "running", "review"):
                self.store.update(job_id, {"status": "cancelled"})
        except KeyError:
            pass

    def resume_pending(self) -> None:
        """After a restart, re-queue jobs that were queued or running."""
        for job in self.store.list():
            if job["status"] in ("queued", "running"):
                self.enqueue(job["id"])

    def _loop(self) -> None:
        while True:
            job_id = self.queue.get()
            with self._lock:
                self._queued.discard(job_id)
                self.current = job_id
            try:
                self._process(job_id)
            except Exception:  # never let the worker die
                traceback.print_exc()
            finally:
                with self._lock:
                    self.current = None

    def _process(self, job_id: str) -> None:
        try:
            job = self.store.get(job_id)
        except KeyError:
            return
        if job["status"] == "cancelled":
            return
        cancel = threading.Event()
        self.cancel_events[job_id] = cancel
        job_dir = self.store.dir(job_id)
        done_dir = job_dir / "stages"
        done_dir.mkdir(exist_ok=True)
        before = 0.0
        try:
            for name, weight, label in STAGES:
                if cancel.is_set():
                    raise Cancelled()
                marker = done_dir / f"{name}.done"
                if marker.exists():
                    before += weight
                    continue
                if name == "review":
                    job = self.store.get(job_id)
                    kf = job_dir / "seg" / "keyframes.json"
                    status = json.loads(kf.read_text(encoding="utf-8")).get("status") if kf.exists() else None
                    if job.get("auto_confirm") and status == "ok":
                        marker.touch()
                        continue
                    self.store.update(job_id, {"status": "review", "stage": "review", "stage_text": label,
                                               "progress": before})
                    return
                job = self.store.update(job_id, {"status": "running", "stage": name, "stage_text": label,
                                                 "progress": before})
                base = before

                def report(fraction: float, text: str, _base=base, _w=weight, _label=label) -> None:
                    self.store.update(job_id, {"progress": round(_base + _w * fraction, 4),
                                               "stage_text": text or _label})

                ctx = stages.Context(job_dir=job_dir, job=job, cancel=cancel, report_progress=report,
                                     update_job=lambda changes: self.store.update(job_id, changes))
                started = time.time()
                STAGE_FUNCS[name](ctx)
                if cancel.is_set():  # a CPU-only stage may finish after the user cancelled
                    raise Cancelled()
                timings = self.store.get(job_id).get("timings", {})
                timings[name] = round(time.time() - started, 1)
                warnings = self.store.get(job_id).get("warnings", [])
                for w in ctx.warnings:
                    if w not in warnings:
                        warnings.append(w)
                self.store.update(job_id, {"timings": timings, "warnings": warnings})
                marker.touch()
                before += weight
            if cancel.is_set():
                raise Cancelled()
            self.store.update(job_id, {"status": "done", "stage": None, "progress": 1.0, "stage_text": "Done"})
        except Cancelled:
            self.store.update(job_id, {"status": "cancelled", "stage_text": "Cancelled"})
        except ToolError as err:
            self.store.update(job_id, {"status": "failed", "error": str(err)})
        except SystemExit as err:
            self.store.update(job_id, {"status": "failed", "error": str(err)})
        except Exception as err:
            traceback.print_exc()
            self.store.update(job_id, {"status": "failed", "error": f"{type(err).__name__}: {err}"})
        finally:
            self.cancel_events.pop(job_id, None)
