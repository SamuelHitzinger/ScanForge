"""HTTP API + web app. Run with ``python -m scanforge_server`` (see __main__.py)."""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import shutil
import time
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import settings
from .handheld import bundle as handheld_bundle
from .handheld import stages as hh_stages
from .handheld import provenance as hh_provenance
from .handheld.poses import contract as pose_contract
from functools import wraps
from .jobs import JobStore, Worker, stage_names_for, stages_for
from . import reference

store = JobStore()
INSPECTOR_ONLY = os.environ.get("SCANFORGE_INSPECTOR_ONLY", "").lower() in ("1", "true", "yes")
# A viewer process must neither construct a worker thread nor resume pending jobs.
worker = None if INSPECTOR_ONLY else Worker(store)


@asynccontextmanager
async def lifespan(_app):
    if worker is not None:
        worker.resume_pending()
    yield


app = FastAPI(title="ScanForge", version=__version__, docs_url=None, redoc_url=None, lifespan=lifespan)
app.include_router(__import__("scanforge_server.models_route", fromlist=["router"]).router)
app.include_router(__import__("scanforge_server.inspection", fromlist=["router"]).router)
COOKIE = "sf_token"
OPEN_PATHS = {"/api/pair", "/api/health"}


# ----------------------------------------------------------------------------- auth

def _authorised(request: Request) -> bool:
    token = settings.token()
    supplied = request.cookies.get(COOKIE) or ""
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        supplied = auth[7:].strip()
    return bool(supplied) and hmac.compare_digest(supplied, token)


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/") and path not in OPEN_PATHS and not _authorised(request):
        return JSONResponse({"detail": "Not paired. Open the pairing link from the PC once."}, status_code=401)
    if (INSPECTOR_ONLY and path.startswith("/api/") and request.method not in ("GET", "HEAD", "OPTIONS")
            and not (path == "/api/pair" and request.method == "POST")):
        return JSONResponse({"detail": "This server is an inspector only. Start the normal ScanForge server to upload, review or process scans."}, status_code=409)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.post("/api/pair")
def pair(response: Response, body: dict = Body(...)):
    token = str(body.get("token", ""))
    if not hmac.compare_digest(token, settings.token()):
        time.sleep(1.0)  # slow down guessing
        raise HTTPException(403, "Wrong pairing code")
    response.set_cookie(COOKIE, token, max_age=3600 * 24 * 365, httponly=True, secure=True, samesite="lax")
    return {"ok": True}


@app.get("/api/health")
def health():
    return {"ok": True, "version": __version__, "mode": "inspection" if INSPECTOR_ONLY else "processing"}


@app.get("/api/me")
def me():
    return {"paired": True, "busy": worker is not None and worker.current is not None,
            "inspector_only": INSPECTOR_ONLY}


# ----------------------------------------------------------------------------- jobs

@app.post("/api/reference/captures")
def reserve_reference(body: dict = Body(...)):
    return reference.reserve(store, body)


@app.post("/api/reference/captures/{capture_id}/abandon")
def abandon_reference(capture_id: str):
    job_id = "ref-" + reference.capture_uuid(capture_id)
    with store.transaction():
        job = _job_or_404(job_id)
        if job["status"] == "uploading" and not job.get("files"):
            store.update(job_id, {"status": "cancelled", "stage_text": "Capture cancelled or interrupted; no completed source uploaded"})
    return {"ok": True}


@app.get("/api/reference")
def reference_catalog():
    return reference.catalog(store)


@app.get("/api/reference/captures/{capture_id}/assets/{name:path}")
def reference_asset(capture_id: str, name: str):
    job_id = "ref-" + reference.capture_uuid(capture_id)
    if not _job_or_404(job_id).get("reference"):
        raise HTTPException(404, "No such reference")
    if name.split("/")[0] not in ("upload", "native", "mvs", "output") or name.endswith(".part"):
        raise HTTPException(404, "No such asset")
    return FileResponse(_safe_file(store.dir(job_id), name), filename=Path(name).name)

def _job_or_404(job_id: str) -> dict:
    try:
        return store.get(job_id)
    except KeyError:
        raise HTTPException(404, "No such scan")


def _summary(job: dict) -> dict:
    keys = ("id", "name", "created", "status", "stage", "stage_text", "progress", "error", "input_type",
            "prompt", "image_count", "result")
    out = {k: job.get(k) for k in keys}
    out["thumbnail"] = (store.dir(job["id"]) / "output" / "thumbnail.jpg").exists()
    return out


@app.get("/api/jobs")
def list_jobs():
    return [_summary(j) for j in store.list()]


@app.post("/api/jobs")
def create_job(body: dict = Body(...)):
    kind = body.get("input_type", "photos")
    if kind not in ("photos", "video", "native", "handheld", "lab"):
        raise HTTPException(400, "input_type must be photos, video, native, handheld or lab")
    job = store.create(str(body.get("name") or "Scan"), kind, str(body.get("prompt") or ""),
                       str(body.get("quality") or "high"), bool(body.get("auto_confirm", False)))
    return job


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with store.transaction():
        return _job_detail(job_id)


def _job_detail(job_id: str):
    job = _job_or_404(job_id)
    d = store.dir(job_id)
    extra = {"stages": [{"name": n, "label": label} for n, _, label in stages_for(job)]}
    if job.get("input_type") == "lab":
        extra["stages"] = []
        lab = d / "lab_report.json"
        if lab.exists():
            extra["lab"] = json.loads(lab.read_text(encoding="utf-8"))
    kf = d / "seg" / "keyframes.json"
    if kf.exists():
        extra["keyframes"] = json.loads(kf.read_text(encoding="utf-8"))
    rep = d / "output" / "report.json"
    if rep.exists():
        extra["report"] = json.loads(rep.read_text(encoding="utf-8"))
    thumbs = d / "seg" / "thumbs"
    extra["mask_thumbs"] = sorted(p.name for p in thumbs.glob("*.jpg")) if thumbs.exists() else []
    mr = d / "seg" / "masks_report.json"
    if mr.exists():
        extra["mask_counts"] = json.loads(mr.read_text(encoding="utf-8")).get("counts")
    if _is_handheld(job):
        hh_thumbs = _review_assets(d, "thumbs")
        extra["mask_thumbs"] = sorted(p.name for p in hh_thumbs.glob("*.jpg")) if hh_thumbs.exists() else []
        extra["handheld"] = _handheld_extras(d)
        extra["handheld"]["review_gate"] = (
            "component" if extra["handheld"]["selection_required"] else job.get("stage")
        ) if job.get("status") == "review" else None
    job_public = {k: v for k, v in job.items() if k not in ("cache_dir",)}
    return {**job_public, **extra, "queue_busy": worker is not None and worker.current not in (None, job_id)}


def _is_handheld(job: dict) -> bool:
    return job.get("input_type") == "handheld"


_SCALE_KEYS = ("scale_source", "scale_status", "validation_status", "meters_per_unit", "note")
_FRAME_FILE = re.compile(r"^f_(\d+)\.")


def _review_assets(d: Path, kind: str) -> Path:
    revision = hh_provenance.mask_directory(d)
    if revision and (revision / kind).is_dir():
        return revision / kind
    return d / "hh" / "review" if kind == "review" else d / "hh/seg/thumbs"


def _poses_file(d: Path, sel: dict) -> Path | None:
    """poses.json of the selected back-end and pass (pass 1 may live in <backend>_pass1)."""
    backend = str(sel.get("backend") or "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", backend):
        return None
    revision = sel.get("revision")
    if revision is not None:
        try:
            path = pose_contract.revision_path(d / "poses", backend, revision)
        except pose_contract.PoseContractError:
            return None
        # r2 layout; legacy fallback below is only for selections without a revision.
        return path if path.is_file() else None
    names = [backend + "_pass1", backend] if sel.get("pass") == 1 else [backend, backend + "_pass1"]
    return next((p for p in (d / "poses" / n / "poses.json" for n in names) if p.exists()), None)


def _result_revision(d: Path, report=None) -> str | None:
    """Identify the selected component, exported surface and displayed frame/units."""
    if (d / "poses/selection_required.json").exists():
        return None
    try:
        selection = pose_contract.read_selected(d / "poses")
    except pose_contract.PoseContractError:
        return None
    if not selection.get("revision"):
        return None
    report = hh_stages.read_json(d / "output/report.json") if report is None else report
    report = report if isinstance(report, dict) else {}
    displayed = {key: report.get(key) for key in ("transform_model_to_output", "output_units_per_model_unit",
                                                "output_units", "selected_component", "pose_revision")}
    hashes = report.get("file_hashes") or {}
    evidence = report.get("evidence") or {}
    displayed["mesh_sha256"] = hashes.get("model.ply") or evidence.get("mesh_sha256")
    value = {"selection": {key: selection.get(key) for key in ("backend", "revision", "component", "pass")},
             "displayed": displayed}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _handheld_extras(d: Path) -> dict:
    """GET /api/jobs/{id} "handheld" block (IMPL §8), from whichever stage outputs exist so far."""
    read = hh_stages.read_json
    out: dict = {"frames": None, "selected": None, "components": [], "component": None, "backend": None,
                 "pass": None, "scale": None, "evidence": None, "review": [], "clicks": {}, "seg": None,
                 "mask_revision": hh_provenance.current_mask_revision(d), "pose_revision": None,
                 "result_revision": None,
                 "selection_required": None,
                 "review_gate": None}
    table = read(d / "hh" / "frames.json")
    if isinstance(table, dict) and isinstance(table.get("frames"), list):
        frames = [f for f in table["frames"] if isinstance(f, dict)]
        use = [f.get("use") if isinstance(f.get("use"), dict) else {} for f in frames]
        out["frames"] = len(frames)
        out["selected"] = {"pose": sum(bool(u.get("pose")) for u in use),
                           "dense": sum(bool(u.get("dense")) for u in use)}
    sel = read(d / "poses" / "selected.json")
    if isinstance(sel, dict):
        out["pose_revision"] = sel.get("revision")
        for k in ("component", "backend", "pass"):
            out[k] = sel.get(k)
        poses_path = _poses_file(d, sel)
        poses = read(poses_path) if poses_path else None
        if isinstance(poses, dict) and isinstance(poses.get("components"), list):
            out["components"] = poses["components"]
    pending = pose_contract.read_selection_required(d / "poses")
    if pending:
        out.update({"selection_required": pending, "components": pending["components"],
                    "pose_revision": pending["revision"], "backend": pending["backend"],
                    "component": None, "pass": pending["pass"]})
    report = read(d / "output" / "report.json")
    report = report if isinstance(report, dict) else {}
    out["result_revision"] = _result_revision(d, report)
    scale = report.get("scale") if isinstance(report.get("scale"), dict) else read(d / "scale.json")
    if isinstance(scale, dict):
        out["scale"] = {k: scale[k] for k in _SCALE_KEYS if k in scale}
    evidence = report.get("evidence") if isinstance(report.get("evidence"), dict) else read(d / "evidence" / "evidence.json")
    if isinstance(evidence, dict) and isinstance(evidence.get("counts"), dict):
        out["evidence"] = evidence["counts"]
    files = [name for name in ("model.glb", "model_evidence.glb", "model_obj.zip", "model.stl",
                               "model.ply", "report.json", "evidence.json") if (d / "output" / name).is_file()]
    if files:
        out["files"] = files
    review_dir = _review_assets(d, "review")
    review_index = read(review_dir / "index.json")
    if review_index is None and review_dir != d / "hh/review":
        review_index = read(d / "hh/review/index.json")
    if isinstance(review_index, list):
        for frame in review_index:
            if not isinstance(frame, dict) or type(frame.get("id")) is not int:
                continue
            name = Path(str(frame.get("image", ""))).name
            if not _FRAME_FILE.match(name) or Path(name).suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            if not (review_dir / name).is_file():
                continue
            out["review"].append({**frame, "name": name, "frame": frame["id"]})
    elif review_dir.exists():
        for p in sorted(review_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                m = _FRAME_FILE.match(p.name)
                out["review"].append({"name": p.name, "frame": int(m.group(1)) if m else None})
    clicks = read(d / "hh" / "review_clicks.json")
    if isinstance(clicks, dict) and isinstance(clicks.get("points"), dict):
        out["clicks"] = clicks["points"]
    seg = read(hh_stages.review_report(d))
    if isinstance(seg, dict):
        out["seg"] = {k: v for k, v in seg.items() if k != "frames"}  # per-frame list stays on disk
        # The review index need not duplicate identity metadata from the mask report.
        frame_meta = {f.get("id"): f for f in seg.get("frames", []) if isinstance(f, dict)}
        for frame in out["review"]:
            for key in ("tracklet_id", "identity_status"):
                if key in frame_meta.get(frame.get("frame"), {}):
                    frame.setdefault(key, frame_meta[frame["frame"]][key])
    geomcheck = read(d / "hh/geomcheck/report.json")
    if isinstance(geomcheck, dict):
        out["geomcheck"] = geomcheck
    return out


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    if _job_or_404(job_id).get("reference"):
        raise HTTPException(409, "Reference dataset is retained; archive/manage it explicitly on the PC")
    worker.cancel(job_id)
    store.delete(job_id)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    _job_or_404(job_id)
    worker.cancel(job_id)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: str):
    with store.transaction():
        return _retry_job(job_id)


def _retry_job(job_id: str):
    job = _job_or_404(job_id)
    if job.get("reference") and job["status"] not in ("failed", "cancelled"):
        raise HTTPException(409, "Only failed or cancelled references can be retried; open reviews to confirm")
    if job.get("reference") and (not job.get("files") or not all(f.get("complete") for f in job["files"].values())):
        raise HTTPException(409, "This capture has no completed source archive; capture a new object")
    if job["status"] in ("running", "queued"):
        raise HTTPException(409, "Already running")
    if job.get("input_type") == "lab":
        _store_lab(job_id)
        return {"ok": True}
    stage = job.get("stage")
    if _is_handheld(job) and job["status"] == "failed" and stage is None:
        # The recording failed its check at /start (never queued): check it again
        _check_and_queue(job_id, lambda j: j["status"] == "failed" and j.get("stage") is None)
        return {"ok": True}
    pending_component = (_is_handheld(job) and stage == "poses"
                         and (store.dir(job_id) / "poses/selection_required.json").exists())
    if stage in stage_names_for(job) and stage not in hh_stages.REVIEW_GATES and not pending_component:
        store.reset_from(job_id, stage)
    worker.enqueue(job_id)
    return {"ok": True}


# ----------------------------------------------------------------------------- uploads
# Resumable uploads. Files are identified by a client fingerprint (SHA-256 of the first and last
# MiB plus the size; cheap on a phone even for big videos). Every chunk carries its own SHA-256
# which is verified before it is stored; re-sending a chunk is harmless; the final size is checked
# and the whole-file SHA-256 is recorded. All job.json edits are atomic (store.mutate).

_SHA = re.compile(r"^[0-9a-f]{64}$")
_COMPLETE_LOCK = threading.Lock()  # serialize archive finalization without blocking job metadata/progress


def _files(job: dict) -> dict:
    return job.setdefault("files", {})


@app.post("/api/jobs/{job_id}/files")
def register_file(job_id: str, body: dict = Body(...)):
    _job_or_404(job_id)
    fp = str(body.get("fingerprint", "")).lower()
    try:
        size = int(body.get("size", -1))
    except (TypeError, ValueError):
        size = -1
    name = Path(str(body.get("name", "file"))).name[:120] or "file"
    if not _SHA.match(fp) or size <= 0:
        raise HTTPException(400, "fingerprint and size are required")
    result = {}

    def register(job):
        if job["status"] != "uploading":
            raise HTTPException(409, "This scan is no longer accepting files")
        files = _files(job)
        for fid, f in files.items():
            if f["fingerprint"] == fp:
                if job.get("reference") and (f["size"] != size or f["name"] != name):
                    raise HTTPException(409, "Fingerprint already registered with different file metadata")
                if job.get("reference") and not f["complete"]:
                    part = _part_path(job_id, fid, f)
                    final = part.with_suffix("")
                    source = part if part.exists() else final
                    f["received"] = source.stat().st_size if source.exists() else 0
                result.update(file_id=fid, received=f["received"], complete=f["complete"])
                return
        if job.get("reference") and files:
            raise HTTPException(409, "Reference source archive is immutable; resume the original file")
        if job.get("reference"):
            # Reserve room for this upload and all outstanding declared sources, plus extraction/workspace headroom.
            outstanding = sum(max(0, f["size"] - f["received"]) for j in store.list()
                              for f in j.get("files", {}).values() if not f["complete"])
            if shutil.disk_usage(store.root).free < outstanding + size * 4 + 2 * 1024**3:
                raise HTTPException(507, "Not enough PC storage for source, extraction and reconstruction. Free space, then retry.")
        if sum(f["size"] for f in files.values()) + size > settings.max_upload_bytes:
            raise HTTPException(413, "Upload too large")
        fid = fp if job.get("reference") else fp[:16]
        files[fid] = {"name": name, "size": size, "fingerprint": fp, "received": 0, "complete": False}
        result.update(file_id=fid, received=0, complete=False)

    store.mutate(job_id, register)
    return result


def _part_path(job_id: str, fid: str, f: dict) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", f["name"]) or "file"
    return store.dir(job_id) / "upload" / fid / (safe + ".part")


@app.put("/api/jobs/{job_id}/files/{fid}")
async def upload_chunk(job_id: str, fid: str, request: Request, offset: int):
    job = await run_in_threadpool(_job_or_404, job_id)
    f = _files(job).get(fid)
    if not f:
        raise HTTPException(404, "Unknown file")
    if job["status"] != "uploading" or f["complete"]:
        raise HTTPException(409, "This file is already complete")
    limit = settings.chunk_bytes * 2
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise HTTPException(413, "Chunk too large")
    buf = bytearray()
    async for piece in request.stream():  # bounded read: never buffer more than `limit`
        buf.extend(piece)
        if len(buf) > limit:
            raise HTTPException(413, "Chunk too large")
    data = bytes(buf)
    want = request.headers.get("x-chunk-sha256", "").lower()
    if not _SHA.match(want) or hashlib.sha256(data).hexdigest() != want:
        raise HTTPException(400, "Chunk checksum mismatch, please resend")
    # Disk I/O and the thread lock belong on the threadpool, never the ASGI event loop.
    return await run_in_threadpool(_receive_upload_chunk, job_id, fid, offset, data)


def _receive_upload_chunk(job_id: str, fid: str, offset: int, data: bytes):
    with store.transaction():
        job = _job_or_404(job_id)
        f = _files(job).get(fid)
        if not f or job["status"] != "uploading" or f["complete"]:
            raise HTTPException(409, "This file is already complete or no longer accepting bytes")
        return _write_upload_chunk(job_id, fid, f, offset, data, bool(job.get("reference")))


def _write_upload_chunk(job_id: str, fid: str, f: dict, offset: int, data: bytes, durable: bool):
    part = _part_path(job_id, fid, f)
    part.parent.mkdir(parents=True, exist_ok=True)
    current = part.stat().st_size if part.exists() else 0
    if offset < 0 or offset > current:
        raise HTTPException(409, f"Expected offset {current}")
    if offset + len(data) > f["size"]:
        raise HTTPException(400, "Chunk exceeds file size")
    if offset + len(data) <= current:
        return {"received": current}  # duplicate chunk, already stored
    with open(part, "r+b" if part.exists() else "wb") as fh:
        fh.seek(offset)
        fh.write(data)
        fh.truncate(offset + len(data))
        if durable:
            fh.flush()
            os.fsync(fh.fileno())
    received = offset + len(data)

    def record(j):
        _files(j)[fid]["received"] = received

    store.mutate(job_id, record)
    return {"received": received}


@app.post("/api/jobs/{job_id}/files/{fid}/complete")
def complete_file(job_id: str, fid: str):
    with _COMPLETE_LOCK:
        return _complete_file(job_id, fid)


def _complete_file(job_id: str, fid: str):
    job = _job_or_404(job_id)
    f = _files(job).get(fid)
    if not f:
        raise HTTPException(404, "Unknown file")
    if f["complete"]:
        return {"ok": True}
    part = _part_path(job_id, fid, f)
    final = part.with_suffix("")
    if part.exists() and part.stat().st_size == f["size"]:
        source = part
    elif not part.exists() and final.exists() and final.stat().st_size == f["size"]:
        source = final  # finalised earlier but the server stopped before recording it
    else:
        raise HTTPException(409, "File incomplete")
    sha, fingerprint = _upload_digest(source, f)
    if job.get("reference") and fingerprint != f["fingerprint"]:
        raise HTTPException(409, "Archive fingerprint mismatch; preserve the local capture and inspect the upload")
    with store.transaction():
        if source is part:
            os.replace(part, final)

        def done(j):
            _files(j)[fid].update(complete=True, received=f["size"], sha256=sha)

        store.mutate(job_id, done)
    return {"ok": True}


def _upload_digest(source: Path, f: dict) -> tuple[str, str]:
    # A full-size part is immutable: further writes are rejected or treated as duplicate chunks.
    # Hash outside the store lock so catalog snapshots, uploads and progress remain responsive.
    h = hashlib.sha256()
    with open(source, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    with open(source, "rb") as fh:
        data = fh.read(1 << 20)
        fh.seek(max(0, f["size"] - (1 << 20)))
        data += fh.read(1 << 20)
    return h.hexdigest(), hashlib.sha256(data + f"|{f['size']}".encode()).hexdigest()


@app.post("/api/jobs/{job_id}/start")
def start_job(job_id: str):
    job = _job_or_404(job_id)
    files = _files(job)
    if not files or not all(f["complete"] for f in files.values()):
        raise HTTPException(409, "Upload not finished")
    if job.get("reference"):
        with store.transaction():
            if store.get(job_id)["status"] == "uploading":
                worker.enqueue(job_id)
        return {"ok": True}
    if job.get("input_type") == "lab":
        _store_lab(job_id)
        return {"ok": True}
    if _is_handheld(job):
        # Unpack and check the recording before it is queued; a bad one fails the job here with a
        # clear message (HTTP 200 with the job, like lab). A repeated /start doesn't redo it.
        _check_and_queue(job_id, lambda j: j["status"] not in ("queued", "running", "review", "done"))
        return {"ok": True, "job": _summary(store.get(job_id))}
    worker.enqueue(job_id)
    return {"ok": True}


def _check_and_queue(job_id: str, still_needed) -> None:
    """Handheld: unpack + validate the recording, then queue it, if `still_needed(job)` holds
    under the lock (two /start calls must not unpack into bundle/ at the same time)."""
    with hh_stages.PREPARE_LOCK:
        if still_needed(store.get(job_id)) and hh_stages.prepare(store, job_id):
            worker.enqueue(job_id)


def _reject_lab(job: dict) -> None:
    if job.get("input_type") == "lab":
        raise HTTPException(409, "Sensor Lab recordings are not reconstructed")


def _store_lab(job_id: str) -> None:
    """Sensor Lab recording (handheld Phase 0): unpack and verify it, no reconstruction.
    Analysis runs on demand: python -m scanforge_server.handheld.e0 <job folder>."""
    d = store.dir(job_id)
    bundle_dir = d / "bundle"
    try:
        zips = sorted(p for p in (d / "upload").rglob("*.zip"))
        if zips:
            root = handheld_bundle.extract_zip(zips[0], bundle_dir)
            for z in zips:
                z.unlink(missing_ok=True)  # the unpacked recording is the data from now on
        else:
            root = handheld_bundle.find_root(bundle_dir)
        report = handheld_bundle.Bundle.load(root).verify()
    except (handheld_bundle.BundleError, OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        store.update(job_id, {"status": "failed", "error": f"Couldn't read the recording: {e}", "progress": 0.0})
        return
    (d / "lab_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    text = (f"Stored: {report['frames']} frames, {report['depth_frames']} with depth, "
            f"{report['duration_s'] or 0:.1f} s" + ("" if report["ok"] else " (with errors)"))
    store.update(job_id, {"status": "stored", "stage": None, "progress": 1.0, "stage_text": text, "error": None,
                          "warnings": report["errors"] + report["warnings"]})


# ----------------------------------------------------------------------------- review

@app.post("/api/jobs/{job_id}/review")
def review(job_id: str, body: dict = Body(...)):
    job = _job_or_404(job_id)
    _reject_lab(job)
    if _is_handheld(job):
        return _review_handheld(job_id, body)
    d = store.dir(job_id)
    action = body.get("action")
    if job["status"] in ("running", "queued"):
        raise HTTPException(409, "The scan is busy; wait until it pauses or finishes")
    if action == "reopen":
        # Back to the object check with the existing keyframes (e.g. isolation failed later on),
        # so the user can tap the object; later stages will run again.
        if not (d / "seg" / "keyframes.json").exists():
            raise HTTPException(409, "No keyframes to review yet")
        store.reset_from(job_id, "review")
        store.update(job_id, {"status": "review", "stage": "review", "error": None,
                              "stage_text": "Waiting for you to confirm the object"})
        return {"ok": True}
    prompts_path = d / "seg" / "prompts.json"
    prompts = json.loads(prompts_path.read_text(encoding="utf-8")) if prompts_path.exists() else {}
    if action == "confirm":
        (d / "stages").mkdir(exist_ok=True)
        (d / "stages" / "review.done").touch()
    elif action == "prompt":
        text = str(body.get("prompt", ""))[:200]
        store.update(job_id, {"prompt": text})
        prompts = {"prompt": text}
        store.reset_from(job_id, "keyframes")
    elif action == "points":
        kfs = json.loads((d / "seg" / "keyframes.json").read_text(encoding="utf-8"))["keyframes"]
        by_name = {k["name"]: k for k in kfs}
        from .pipeline.segment import upright_pt_to_raw
        import numpy as np
        out = {}
        for name, pts in (body.get("points") or {}).items():
            k = by_name.get(name)
            if not k or not pts:
                continue
            w, h = k["raw_size"]
            o = k["orientation"]
            up_w, up_h = (h, w) if o in (6, 8) else (w, h)
            raw = []
            for nx, ny, label in pts[:12]:
                p = upright_pt_to_raw(np.array([float(nx) * up_w, float(ny) * up_h]), o, w, h)
                raw.append([float(p[0]), float(p[1]), 1 if label else 0])
            out[name] = {"points": raw}
        if not out:
            raise HTTPException(400, "No points")
        prompts["keyframes"] = out
        store.reset_from(job_id, "keyframes")
    else:
        raise HTTPException(400, "action must be confirm, prompt or points")
    prompts_path.parent.mkdir(parents=True, exist_ok=True)
    prompts_path.write_text(json.dumps(prompts), encoding="utf-8")
    worker.enqueue(job_id)
    return {"ok": True}


# Handheld review (IMPL §8): clicks are normalised coordinates in the native landscape image
# (corner convention), per bundle frame id; they go to hh/review_clicks.json for the masks stage.
CLICK_LABELS = ("object", "occluder", "background")
MAX_CLICK_FRAMES = 50
MAX_CLICKS_PER_FRAME = 20


def _require_idle(job: dict) -> None:
    if job["status"] in ("running", "queued"):
        raise HTTPException(409, "The scan is busy; wait until it pauses or finishes")


def _require_handheld(job: dict, what: str) -> None:
    if not _is_handheld(job):
        raise HTTPException(409, f"Only handheld scans have {what}")


def _write_json(path: Path, data) -> None:
    hh_provenance.atomic_json(path, data)


def _revision_edit(kind):
    """One transaction covers revision/status validation, writes, resets and enqueueing.

    Worker.enqueue takes the same RLock, preventing a queued transition between a paused
    revision check and its edit. Stage publications occur while running (edits rejected).
    """
    def decorate(fn):
        @wraps(fn)
        def edit(job_id: str, body: dict):
            with store.transaction():
                job = _job_or_404(job_id)
                _require_handheld(job, "revision edits")
                _require_idle(job)
                d = store.dir(job_id)
                if kind == "mask":
                    revision = hh_provenance.current_mask_revision(d)
                elif kind == "component" and (pending := pose_contract.read_selection_required(d / "poses")):
                    revision = pending["revision"]
                else:
                    revision = _result_revision(d)
                if not revision or body.get("expected_revision") != revision:
                    raise HTTPException(409, "The shown revision is stale or missing; refresh the scan")
                return fn(job_id, body)
        return edit
    return decorate


def _number(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(v)
    return float(v)


def _parse_clicks(points, frame_ids: set[int]) -> dict[str, list]:
    """Validated {"<frame id>": [[nx, ny, label], ...]}; an empty list clears that frame's clicks."""
    if not isinstance(points, dict) or not points:
        raise HTTPException(400, "No points")
    if len(points) > MAX_CLICK_FRAMES:
        raise HTTPException(400, f"Points on at most {MAX_CLICK_FRAMES} frames at a time")
    out = {}
    for key, pts in points.items():
        try:
            fid = int(str(key))
        except ValueError:
            raise HTTPException(400, f"Unknown frame {key!r}")
        if fid not in frame_ids:
            raise HTTPException(400, f"Unknown frame {key!r}")
        if not isinstance(pts, list) or len(pts) > MAX_CLICKS_PER_FRAME:
            raise HTTPException(400, f"At most {MAX_CLICKS_PER_FRAME} points per frame")
        clean = []
        for p in pts:
            try:
                nx, ny, label = p
                nx, ny = _number(nx), _number(ny)
            except (TypeError, ValueError):
                raise HTTPException(400, "Each point is [x, y, label] with x, y between 0 and 1")
            if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
                raise HTTPException(400, "Each point is [x, y, label] with x, y between 0 and 1")
            if label not in CLICK_LABELS:
                raise HTTPException(400, "Point labels are object, occluder or background")
            clean.append([nx, ny, label])
        out[str(fid)] = clean
    return out


@_revision_edit("mask")
def _review_handheld(job_id: str, body: dict):
    job = store.get(job_id)
    d = store.dir(job_id)
    action = body.get("action")
    open_gate = job.get("stage") if job.get("status") == "review" else None
    gate = body.get("gate", open_gate or "review")
    if gate not in hh_stages.REVIEW_GATES:
        raise HTTPException(400, "gate must be review or review2")
    if open_gate in hh_stages.REVIEW_GATES and gate != open_gate:
        raise HTTPException(409, "A different review gate is open; refresh the scan")
    if action == "confirm":
        required = "identity" if gate == "review2" else "masks"
        if not (d / "stages" / f"{required}.done").exists():
            raise HTTPException(409, "Nothing to confirm yet")
        # Publish gate provenance too, so resumption does not reinterpret approval as stale.
        from types import SimpleNamespace
        ctx = SimpleNamespace(job_dir=d, job=job)
        hh_provenance.StageProvenance(ctx, gate).publish()
        store.update(job_id, {"review_approval": {"gate": gate, "mask_revision": body["expected_revision"]}})
    elif action == "reopen":
        if not hh_stages.review_report(d, gate).is_file():
            raise HTTPException(409, "No masks to review yet")
        (d / "stages" / f"{gate}.done").unlink(missing_ok=True)
        label = next(label for name, _, label in hh_stages.HANDHELD_STAGES if name == gate)
        store.update(job_id, {"status": "review", "stage": gate, "error": None, "stage_text": label})
        return {"ok": True, "gate": gate}
    elif action in ("points", "reject_candidate", "exclude", "seed"):
        table = hh_stages.read_json(d / "hh/frames.json")
        if not isinstance(table, dict) or not isinstance(table.get("frames"), list):
            raise HTTPException(409, "No frames to review yet")
        ids = {f["id"] for f in table["frames"] if isinstance(f, dict) and type(f.get("id")) is int}
        path = d / "hh/review_clicks.json"
        old = hh_stages.read_json(path)
        old = old if isinstance(old, dict) else {}
        corrections = {**old, "version": 2, "revision": int(old.get("revision", 0)) + 1,
                       "space": "native_norm", "image_revision": body["expected_revision"],
                       "coords": "normalised", "image": "native_landscape", "updated": time.time()}
        # An action history retains the image revision each correction was drawn against;
        # aggregate fields below are the current instructions consumed by the masks stage.
        event = {"action": action, "image_revision": body["expected_revision"], "space": "native_norm"}
        if action in ("points", "seed") and body.get("space", "native_norm") != "native_norm":
            raise HTTPException(400, "space must be native_norm")
        if action == "points":
            new = _parse_clicks(body.get("points"), ids)
            merged = dict(old.get("points", {}))
            for fid, pts in new.items():
                if pts:
                    merged[fid] = pts
                else:
                    merged.pop(fid, None)
            corrections["points"] = merged
            event["points"] = new
        elif action == "reject_candidate":
            tracklet = body.get("tracklet_id")
            if not ((type(tracklet) is int and tracklet >= 0) or
                    (isinstance(tracklet, str) and 0 < len(tracklet) <= 128)):
                raise HTTPException(400, "tracklet_id must name a candidate")
            rejected = list(old.get("rejected_candidates", []))
            if tracklet not in rejected:
                rejected.append(tracklet)
            corrections["rejected_candidates"] = rejected
            event["tracklet_id"] = tracklet
        elif action == "exclude":
            first, last = body.get("from_id"), body.get("to_id")
            if type(first) is not int or type(last) is not int or first not in ids or last not in ids or first > last:
                raise HTTPException(400, "from_id and to_id must be an ordered interval of frame ids")
            interval = {"from_id": first, "to_id": last}
            corrections["excluded_intervals"] = [*old.get("excluded_intervals", []), interval]
            event.update(interval)
        else:
            fid = body.get("frame_id")
            if type(fid) is not int or fid not in ids:
                raise HTTPException(400, "frame_id must name a recording frame")
            try:
                nx, ny = _number(body.get("nx")), _number(body.get("ny"))
            except (ValueError, TypeError):
                raise HTTPException(400, "Seed coordinates must be numbers between 0 and 1")
            if not (0 <= nx <= 1 and 0 <= ny <= 1) or body.get("space") != "native_norm":
                raise HTTPException(400, "Seed must use native_norm coordinates between 0 and 1")
            seed = {"frame_id": fid, "nx": nx, "ny": ny, "space": "native_norm"}
            corrections["seed"] = seed
            event.update(seed)
        corrections["history"] = [*old.get("history", []), {"revision": corrections["revision"], **event}]
        _write_json(path, corrections)
        hh_stages.invalidate(store, job_id, "review")
    else:
        raise HTTPException(400, "action must be confirm, reopen, points, reject_candidate, exclude or seed")
    worker.enqueue(job_id)
    return {"ok": True, "gate": gate}


# ----------------------------------------------------------------------------- handheld edits

@app.post("/api/jobs/{job_id}/component")
@_revision_edit("component")
def set_component(job_id: str, body: dict = Body(...)):
    """Pick which registered component of a split handheld recording becomes the model."""
    job = _job_or_404(job_id)
    _require_handheld(job, "components")
    _require_idle(job)
    d = store.dir(job_id)
    k = body.get("component")
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise HTTPException(400, "component must be a component id")
    sel_path = d / "poses" / "selected.json"
    pending = pose_contract.read_selection_required(d / "poses")
    sel = pending or hh_stages.read_json(sel_path)
    if not isinstance(sel, dict):
        raise HTTPException(409, "No registered components yet")
    poses_path = _poses_file(d, sel)
    poses = hh_stages.read_json(poses_path) if poses_path else None
    comps = poses.get("components") if isinstance(poses, dict) else None
    if not isinstance(comps, list):
        raise HTTPException(409, "No registered components yet")
    if k not in {c.get("id") for c in comps if isinstance(c, dict)}:
        raise HTTPException(400, "No such component")
    if not pending and sel.get("component") == k:
        return {"ok": True}
    try:
        pose_contract.write_selected(d / "poses", sel["backend"], sel["revision"], k,
                                     pass_number=sel["pass"], manual=True)
    except pose_contract.PoseContractError as err:
        raise HTTPException(409, str(err))
    (d / "poses/selection_required.json").unlink(missing_ok=True)
    store.update(job_id, {"review_gate": None})
    hh_stages.invalidate(store, job_id, "component")
    worker.enqueue(job_id)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/orient")
@_revision_edit("pose")
def set_orient(job_id: str, body: dict = Body(...)):
    """Manual up direction for a handheld result, given in the output frame the viewer shows."""
    job = _job_or_404(job_id)
    _require_handheld(job, "a manual up direction")
    _require_idle(job)
    import numpy as np
    try:
        up = np.array([_number(v) for v in body.get("up")], dtype=float)
    except (TypeError, ValueError):
        raise HTTPException(400, "up must be three numbers")
    if up.shape != (3,) or np.linalg.norm(up) < 1e-9:
        raise HTTPException(400, "up must be three numbers, not all zero")
    up /= np.linalg.norm(up)
    rep = hh_stages.read_json(store.dir(job_id) / "output" / "report.json")
    if not isinstance(rep, dict):
        raise HTTPException(409, "No model yet")
    override = {"up": up.tolist(), "frame": "output", "up_model": None}
    try:  # the same direction in the model frame, which doesn't change when the export re-runs
        m = np.array(rep["transform_model_to_output"], dtype=float)[:3, :3]
        v = np.linalg.solve(m, up)
        override["up_model"] = (v / np.linalg.norm(v)).tolist()
    except (KeyError, TypeError, ValueError, IndexError, np.linalg.LinAlgError):
        pass
    store.update(job_id, {"orient_override": override})
    hh_stages.invalidate(store, job_id, "orient")
    worker.enqueue(job_id)
    return {"ok": True}


# ----------------------------------------------------------------------------- scale

@app.post("/api/jobs/{job_id}/scale")
def set_scale(job_id: str, body: dict = Body(...)):
    _reject_lab(_job_or_404(job_id))
    """Manual scale from the viewer: a distance measured on the current model (in its output
    units) and the real length in millimetres. Or `sheet_line_mm`: the printed 100 mm line."""
    job = _job_or_404(job_id)
    if job["status"] in ("running", "queued"):
        raise HTTPException(409, "Wait until the scan has finished")
    if _is_handheld(job):
        return _scale_handheld(job_id, body)
    d = store.dir(job_id)
    try:
        if "sheet_line_mm" in body:
            line = float(body["sheet_line_mm"])
            if not 50 <= line <= 150:
                raise HTTPException(400, "The printed line should measure about 100 mm")
            store.update(job_id, {"sheet_factor": line / 100.0})
        else:
            rep_path = d / "output" / "report.json"
            if not rep_path.exists():
                raise HTTPException(409, "No model yet")
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            # distance measured in output units -> model units -> metres
            if "output_units_per_model_unit" in rep:
                out_per_model = float(rep["output_units_per_model_unit"])
            elif rep.get("scaled"):  # older reports: the transform's scale is the factor
                import numpy as np
                out_per_model = float(np.linalg.norm(np.array(rep["transform_model_to_output"])[:3, 0]))
            else:
                store.reset_from(job_id, "export")
                worker.enqueue(job_id)
                raise HTTPException(409, "This model was made by an older version and is being re-exported. "
                                         "Try again in a minute.")
            measured = float(body["model_distance"])
            real_m = float(body["real_mm"]) / 1000.0
            if measured <= 0 or real_m <= 0:
                raise HTTPException(400, "Distances must be positive")
            store.update(job_id, {"manual_scale": {"meters_per_unit": real_m * out_per_model / measured}})
    except (KeyError, TypeError, ValueError):
        raise HTTPException(400, "Invalid measurement")
    store.reset_from(job_id, "export")
    worker.enqueue(job_id)
    return {"ok": True}


MANUAL_SCALE_NOTE = "Scale set from one measured length; that doesn't validate the whole surface."


@_revision_edit("pose")
def _scale_handheld(job_id: str, body: dict):
    """Manual length on a handheld result (plan §8): scale_source "manual", validation_status
    "manual_single_length". Stored on the job; evidence and exports are recomputed."""
    if "sheet_line_mm" in body:
        raise HTTPException(400, "Handheld scans don't use the scale sheet; measure one length on the model")
    rep = hh_stages.read_json(store.dir(job_id) / "output" / "report.json")
    if not isinstance(rep, dict):
        raise HTTPException(409, "No model yet")
    try:
        out_per_model = _number(rep["output_units_per_model_unit"])
    except (KeyError, TypeError, ValueError):
        raise HTTPException(409, "This model has no unit information, so it can't be measured; export it again")
    try:
        measured, real_mm = _number(body["model_distance"]), _number(body["real_mm"])
    except (KeyError, TypeError, ValueError):
        raise HTTPException(400, "Invalid measurement")
    if measured <= 0 or real_mm <= 0 or out_per_model <= 0:
        raise HTTPException(400, "Distances must be positive")
    # distance measured in output units -> model units -> metres (as for static scans)
    store.update(job_id, {"manual_scale": {
        "meters_per_unit": real_mm / 1000.0 * out_per_model / measured, "scale_source": "manual",
        "scale_status": "metric", "validation_status": "manual_single_length", "model_distance": measured,
        "real_mm": real_mm, "note": MANUAL_SCALE_NOTE}})
    hh_stages.invalidate(store, job_id, "scale")
    worker.enqueue(job_id)
    return {"ok": True}


# ----------------------------------------------------------------------------- files

def _safe_file(base: Path, name: str) -> Path:
    p = (base / name).resolve()
    if not p.is_relative_to(base.resolve()) or not p.is_file():
        raise HTTPException(404, "Not found")
    return p


@app.get("/api/jobs/{job_id}/review/{name}")
def review_image(job_id: str, name: str):
    job = _job_or_404(job_id)
    base = store.dir(job_id) / ("hh" if _is_handheld(job) else "seg") / "review"
    if _is_handheld(job):
        base = _review_assets(store.dir(job_id), "review")
    return FileResponse(_safe_file(base, name), headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{job_id}/thumbs/{name}")
def mask_thumb(job_id: str, name: str):
    job = _job_or_404(job_id)
    if _is_handheld(job):
        return FileResponse(_safe_file(_review_assets(store.dir(job_id), "thumbs"), name),
                            headers={"Cache-Control": "no-store"})
    return FileResponse(_safe_file(store.dir(job_id) / "seg/thumbs", name))


@app.get("/api/jobs/{job_id}/output/{name}")
def output_file(job_id: str, name: str, download: int = 0):
    job = _job_or_404(job_id)
    p = _safe_file(store.dir(job_id) / "output", name)
    headers = {"Cache-Control": "no-store"}
    filename = re.sub(r"[^A-Za-z0-9_.-]", "_", job["name"]) + "_" + name if download else None
    return FileResponse(p, headers=headers, filename=filename)


@app.get("/api/jobs/{job_id}/log", response_class=PlainTextResponse)
def job_log(job_id: str):
    _job_or_404(job_id)
    logs = sorted((store.dir(job_id) / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return ""
    text = logs[-1].read_text(encoding="utf-8", errors="replace")
    return f"== {logs[-1].name}\n" + text[-6000:]


@app.get("/api/scale-sheet.pdf")
def scale_sheet():
    return FileResponse(settings.web_dir / "assets" / "scanforge-scale-sheet.pdf", filename="scanforge-scale-sheet.pdf")


# ----------------------------------------------------------------------------- web app

app.mount("/", StaticFiles(directory=settings.web_dir, html=True), name="web")
