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
from contextlib import contextmanager

from .config import settings
from .handheld import stages as hh_stages
from .handheld import provenance as hh_provenance
from .handheld.poses import contract as pose_contract
from .handheld.poses.runner import ComponentSelectionRequired
from .pipeline import stages
from .pipeline.tools import Cancelled, ToolError

# Stage name, weight for overall progress, user-facing label (static photo / video / native jobs;
# handheld jobs use handheld.stages.HANDHELD_STAGES, see stages_for)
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


def stages_for(job: dict) -> list[tuple[str, float, str]]:
    """The job's stage list: handheld recordings have their own (per hh_route), everything
    else the static one."""
    return hh_stages.stage_list(job) if job.get("input_type") == "handheld" else STAGES


def stage_names_for(job: dict) -> list[str]:
    return [s[0] for s in stages_for(job)]


def stage_func(job: dict, name: str):
    """Looked up when the stage runs (handheld stage modules are imported lazily)."""
    if job.get("input_type") == "handheld":
        if hh_stages.route(job) == hh_stages.CLASSIC:
            return hh_stages.resolve(name)
        return hh_stages.resolve(name, job)
    return STAGE_FUNCS[name]


def review_passes(job: dict, job_dir: Path, gate: str = "review") -> bool:
    """Review gate: continue without the user only with auto_confirm and a segmentation status of
    "ok" (static: seg/keyframes.json; handheld: hh/seg/report.json, where "needs_review" or a
    missing or unreadable report pauses)."""
    if job.get("input_type") == "handheld":
        report = hh_stages.read_json(hh_stages.review_report(job_dir, gate))
        status = report.get("status") if isinstance(report, dict) else None
        if gate == "review2":
            # This gate is conditional: stage 4b explicitly requests additional review.
            return not (isinstance(report, dict) and
                        (status == "needs_review" or report.get("needs_review") is True))
        if status == "ok" and auto_review_revision(job, job_dir) is not None:
            return True
    else:
        kf = job_dir / "seg" / "keyframes.json"
        status = json.loads(kf.read_text(encoding="utf-8")).get("status") if kf.exists() else None
    return bool(job.get("auto_confirm")) and status == "ok"


def auto_review_revision(job: dict, job_dir: Path) -> str | None:
    """The handheld mask revision the review gate may approve by itself, else None.

    A clean segmentation ("ok") continues without the user (settings.handheld_auto_review) the
    first time its revision reaches the gate, including the rerun after the user's corrections.
    A revision already approved once is not: reopening the review from a finished scan means the
    user wants to look again. The phone always asks for confirmation (auto_confirm false), so
    without this every recording waited for a tap even when nothing needed one."""
    if not settings.handheld_auto_review or job.get("input_type") != "handheld":
        return None
    from .handheld.provenance import current_mask_revision
    revision = current_mask_revision(job_dir)
    approved = job.get("review_approval") or {}
    if revision is None or approved.get("mask_revision") == revision:
        return None
    return revision


def new_id() -> str:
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
                    if getattr(exc, 'winerror', None) not in (5, 32, 33) or attempt == 5:
                        raise
                    time.sleep(.02 * 2**attempt)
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
               auto_confirm: bool = False, hh_route: str | None = None,
               job_id: str | None = None, reference: dict | None = None) -> dict:
        if input_type == "handheld":
            # Only new jobs get a route; stored jobs without the field stay classic.
            hh_route = hh_route or settings.handheld_route
            if hh_route not in hh_stages.ROUTES:
                raise ValueError(f"Unknown handheld route {hh_route!r}")
        job_id = job_id or new_id()
        d = self.dir(job_id)
        (d / "upload").mkdir(parents=True, exist_ok=reference is not None)
        job = {"id": job_id, "name": name[:80] or "Scan", "created": time.time(), "input_type": input_type,
               "prompt": prompt[:200], "quality": quality if quality in ("high", "max") else "high",
               "auto_confirm": bool(auto_confirm), "status": "uploading", "stage": None, "progress": 0.0,
               "stage_text": "", "error": None, "warnings": [], "files": {}, "cache_dir": str(settings.models_cache)}
        if input_type == "handheld":
            job["hh_route"] = hh_route
            job["segmenter"] = settings.handheld_segmenter
        if reference is not None:
            job["reference"] = reference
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
        if self.get(job_id).get("reference"):
            raise ValueError("Reference dataset is retained; manage its archive explicitly")
        shutil.rmtree(self.dir(job_id), ignore_errors=True)

    def reset_from(self, job_id: str, stage: str) -> None:
        """Forget `stage` and everything after it in the job's stage list (so they run again)."""
        d = self.dir(job_id) / "stages"
        names = stage_names_for(self.get(job_id))
        idx = names.index(stage)
        for name in names[idx:]:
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
        with self.store.transaction():
            self._enqueue(job_id)

    def _enqueue(self, job_id: str) -> None:
        try:
            job = self.store.get(job_id)
            if job.get("input_type") == "lab":
                return  # Sensor Lab recordings are stored and checked, never reconstructed
        except KeyError:
            return
        with self._lock:
            if job_id in self._queued or (job_id == self.current and
                    (job.get("input_type") != "handheld" or job["status"] in ("running", "queued"))):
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
        for job in sorted(self.store.list(), key=lambda j: j["created"]):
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
        if job["status"] == "cancelled" or job.get("input_type") == "lab":
            return
        if job.get("reference") and job["status"] not in ("queued", "running"):
            return  # a stale queue entry must not reconstruct an accepted dataset twice
        cancel = threading.Event()
        self.cancel_events[job_id] = cancel
        job_dir = self.store.dir(job_id)
        done_dir = job_dir / "stages"
        done_dir.mkdir(exist_ok=True)
        before = 0.0
        try:
            for name, weight, label in stages_for(job):
                if cancel.is_set():
                    raise Cancelled()
                marker = done_dir / f"{name}.done"
                handheld = job.get("input_type") == "handheld"
                provenance = None
                fn = None
                base = before

                def report(fraction: float, text: str, _base=base, _w=weight, _label=label) -> None:
                    self.store.update(job_id, {"progress": round(_base + _w * fraction, 4),
                                               "stage_text": text or _label})

                job = self.store.get(job_id)
                ctx = stages.Context(job_dir=job_dir, job=job, cancel=cancel, report_progress=report,
                                     update_job=lambda changes: self.store.update(job_id, changes))
                if handheld:
                    # Resolve only after assigning the stage so missing-module errors identify it.
                    self.store.update(job_id, {"status": "running", "stage": name, "stage_text": label})
                    fn = None if name in hh_stages.REVIEW_GATES else stage_func(job, name)
                    provenance = hh_provenance.StageProvenance(ctx, name, fn)
                    if marker.exists() and not provenance.valid():
                        self.store.reset_from(job_id, name)
                        hh_stages.clear_frame_overrides(self.store, job_id, name)
                if marker.exists():
                    if handheld and name == "poses" and pose_contract.read_selection_required(job_dir / "poses"):
                        self.store.update(job_id, {"status": "review", "stage": "poses", "review_gate": "component",
                            "stage_text": "Choose a reconstruction component", "progress": before})
                        return
                    before += weight
                    continue
                if name == "review" or (handheld and name == "review2"):
                    job = self.store.get(job_id)
                    if review_passes(job, job_dir, name):
                        if handheld and name == "review" and not job.get("auto_confirm"):
                            revision = auto_review_revision(job, job_dir)
                            if revision is not None:
                                self.store.update(job_id, {"review_approval": {
                                    "gate": name, "mask_revision": revision, "auto": True}})
                        if provenance:
                            provenance.publish()
                        else:
                            marker.touch()
                        continue
                    self.store.update(job_id, {"status": "review", "stage": name, "stage_text": label,
                                               "progress": before})
                    return
                job = self.store.update(job_id, {"status": "running", "stage": name, "stage_text": label,
                                                 "progress": before})
                ctx.job = job
                started = time.monotonic()
                old_mask = hh_provenance.current_mask_revision(job_dir) if handheld else None
                component_gate = False
                try:
                    if handheld and name == "poses":
                        # A genuine pass-1 rerun consumes pass-1 masks even after
                        # an earlier identity cycle selected corrected masks.
                        revision = hh_provenance.pass1_mask_revision(job_dir)
                        if revision:
                            hh_provenance.atomic_json(job_dir / "hh/masks/current.json", {"revision": revision})
                    (fn or stage_func(job, name))(ctx)
                except ComponentSelectionRequired:
                    if not handheld or name != "poses":
                        raise
                    component_gate = True
                finally:
                    # A failed reconstruction is a measured run too. Preserve
                    # timing and warnings without publishing a completion marker.
                    timings = self.store.get(job_id).get("timings", {})
                    timings[name] = round(time.monotonic() - started, 1)
                    warnings = self.store.get(job_id).get("warnings", [])
                    for w in ctx.warnings:
                        if w not in warnings:
                            warnings.append(w)
                    self.store.update(job_id, {"timings": timings, "warnings": warnings})
                if cancel.is_set():  # a CPU-only stage may finish after the user cancelled
                    raise Cancelled()
                if provenance:
                    with self.store.transaction():
                        if name == "masks":
                            current = hh_provenance.current_mask_revision(job_dir)
                            if not provenance.mask_published and current == old_mask and (job_dir / "hh/seg").exists():
                                provenance.publish_masks(job_dir / "hh/seg", labels=job_dir / "hh/labels")
                            directory = hh_provenance.mask_directory(job_dir)
                            if directory:
                                provenance.declare(outputs=[directory.relative_to(job_dir).as_posix()])
                        # Classic poses/identity and the BundleSDF route stage publish an
                        # immutable pose revision; the selected one is this stage's output.
                        if name in ("poses", "identity", "bundlesdf"):
                            from .handheld.poses import contract
                            selected = job_dir / "poses/selected.json"
                            if selected.exists():
                                selection = contract.read_selected(job_dir / "poses")
                                if selection["revision"]:
                                    path = contract.revision_path(job_dir / "poses", selection["backend"],
                                                                  selection["revision"])
                                    provenance.declare(outputs=[path.parent.relative_to(job_dir).as_posix()])
                        provenance.publish()
                else:
                    marker.touch()
                if component_gate:
                    self.store.update(job_id, {"status": "review", "stage": "poses", "review_gate": "component",
                        "stage_text": "Choose a reconstruction component", "progress": before})
                    return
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
