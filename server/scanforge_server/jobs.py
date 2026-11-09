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


def stages_for(job):
    return hh_stages.stage_list(job)


def stage_names_for(job):
    return hh_stages.stage_names(job)


def stage_func(job, name):
    return hh_stages.resolve(name, job)


def new_id():
    return time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)


def review_passes(job, job_dir, gate="review"):
    revision = hp.current_mask_revision(job_dir)
    approval = job.get("review_approval") or {}
    return bool(
        gate == "review"
        and revision
        and approval.get("gate") == gate
        and approval.get("mask_revision") == revision
    )


def auto_review_revision(job, job_dir):
    revision = hp.current_mask_revision(job_dir)
    report = hh_stages.read_json(hh_stages.review_report(job_dir)) or {}
    approval = job.get("review_approval") or {}
    if (
        revision
        and report.get("status") == "ok"
        and not job.get("review_reopened")
        and (settings.handheld_auto_review or job.get("auto_confirm"))
        and approval.get("mask_revision") != revision
    ):
        return revision
    return None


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
        auto_confirm: bool = False,
        hh_route: str | None = None,
        job_id: str | None = None,
    ) -> dict:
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
            "auto_confirm": bool(auto_confirm),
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

    def reset_from(self, job_id: str, stage: str) -> None:
        """Forget `stage` and everything after it in the job's stage list (so they run again)."""
        if not hh_stages.is_active(self.get(job_id)):
            raise ValueError("Legacy scan is read-only in v2")
        d = self.dir(job_id) / "stages"
        names = stage_names_for(self.get(job_id))
        idx = names.index(stage)
        for name in names[idx:]:
            (d / f"{name}.done").unlink(missing_ok=True)


class Worker:
    def __init__(self, store):
        self.store = store
        self.queue = queue.Queue()
        self.cancel_events = {}
        self.current = None
        self._queued = set()
        self._lock = threading.Lock()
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

    def _process(self, job_id):
        job = self.store.get(job_id)
        if not hh_stages.is_active(job) or job["status"] == "cancelled":
            return
        cancel = self.cancel_events[job_id] = threading.Event()
        root = self.store.dir(job_id)
        (root / "stages").mkdir(exist_ok=True)
        before = 0.0
        try:
            for name, weight, label in stages_for(job):
                if cancel.is_set():
                    raise Cancelled()
                job = self.store.get(job_id)
                fn = stage_func(job, name)
                ctx = Context(
                    root,
                    job,
                    cancel,
                    lambda fraction, text, b=before, w=weight, l=label: self.store.update(
                        job_id,
                        {
                            "progress": round(b + w * fraction, 4),
                            "stage_text": text or l,
                        },
                    ),
                    lambda changes: self.store.update(job_id, changes),
                )
                if name == "review":
                    if not review_passes(job, root):
                        revision = auto_review_revision(job, root)
                        if revision:
                            job = self.store.update(
                                job_id,
                                {
                                    "review_approval": {
                                        "gate": "review",
                                        "mask_revision": revision,
                                        "auto": True,
                                    }
                                },
                            )
                            ctx.job = job
                        else:
                            self.store.update(
                                job_id,
                                {
                                    "status": "review",
                                    "stage": "review",
                                    "progress": before,
                                    "stage_text": label,
                                },
                            )
                            return
                p = hp.StageProvenance(ctx, name, fn)
                if p.marker.exists() and p.valid():
                    before += weight
                    continue
                self.store.reset_from(job_id, name)
                from .handheld.review import clear_selection

                clear_selection(root)
                self.store.update(
                    job_id,
                    {
                        "status": "running",
                        "stage": name,
                        "stage_text": label,
                        "result": None,
                    },
                )
                started = time.monotonic()
                try:
                    fn(ctx)
                    if cancel.is_set():
                        raise Cancelled()
                    p.publish()
                finally:
                    current = self.store.get(job_id)
                    self.store.update(
                        job_id,
                        {
                            "timings": {
                                **current.get("timings", {}),
                                name: round(time.monotonic() - started, 2),
                            },
                            "warnings": list(
                                dict.fromkeys(
                                    [*current.get("warnings", []), *ctx.warnings]
                                )
                            ),
                        },
                    )
                before += weight
            self.store.update(
                job_id,
                {
                    "status": "done",
                    "stage": None,
                    "progress": 1.0,
                    "stage_text": "Reviewed observations ready",
                },
            )
        except Cancelled:
            self.store.update(
                job_id,
                {"status": "cancelled", "stage_text": "Cancelled", "result": None},
            )
        except Exception as exc:
            self.store.update(
                job_id, {"status": "failed", "error": str(exc), "result": None}
            )
        finally:
            self.cancel_events.pop(job_id, None)
