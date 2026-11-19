"""Handheld-only v2 API. Stored v1 scans are read-only historical artifacts."""

from __future__ import annotations
import hashlib
import hmac
import json
import math
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from functools import wraps
from pathlib import Path
from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from . import __version__
from .config import settings
from .handheld import stages as hh_stages, provenance as hh_provenance, passes as hh_passes
from .handheld import scan_request as hh_request
from .handheld.recon import stage as hh_recon
from .jobs import JobStore, Worker, stage_names_for, stages_for

store = JobStore()
INSPECTOR_ONLY = os.environ.get("SCANFORGE_INSPECTOR_ONLY", "").lower() in (
    "1",
    "true",
    "yes",
)
worker = None if INSPECTOR_ONLY else Worker(store)


@asynccontextmanager
async def lifespan(_app):
    if worker is not None:
        worker.resume_pending()
    yield


app = FastAPI(
    title="ScanForge v2",
    version=__version__,
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)
app.include_router(
    __import__("scanforge_server.models_route", fromlist=["router"]).router
)
app.include_router(
    __import__("scanforge_server.inspection", fromlist=["router"]).router
)
COOKIE = "sf_token"
OPEN_PATHS = {"/api/pair", "/api/health"}
_SHA = re.compile(r"^[0-9a-f]{64}$")
_FRAME_FILE = re.compile(r"^f_(\d+)")
_COMPLETE_LOCK = threading.Lock()
CLICK_LABELS = ("object", "occluder", "background")
MAX_CLICK_FRAMES = 50
MAX_CLICKS_PER_FRAME = 20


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
        return JSONResponse(
            {"detail": "Not paired. Open the pairing link from the PC once."},
            status_code=401,
        )
    if (
        INSPECTOR_ONLY
        and path.startswith("/api/")
        and request.method not in ("GET", "HEAD", "OPTIONS")
        and not (path == "/api/pair" and request.method == "POST")
    ):
        return JSONResponse(
            {
                "detail": "This server is an inspector only. Start the normal ScanForge server to upload, review or process scans."
            },
            status_code=409,
        )
    if path.startswith("/api/jobs/") and request.method not in (
        "GET",
        "HEAD",
        "OPTIONS",
    ):
        job_id = path.split("/")[3]
        try:
            if not hh_stages.is_active(store.get(job_id)):
                return JSONResponse(
                    {"detail": "Legacy scan is read-only in v2"}, status_code=409
                )
        except KeyError:
            return JSONResponse({"detail": "No such scan"}, status_code=404)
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
    response.set_cookie(
        COOKIE,
        token,
        max_age=3600 * 24 * 365,
        httponly=True,
        secure=True,
        samesite="lax",
    )
    return {"ok": True}


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "version": __version__,
        "mode": "inspection" if INSPECTOR_ONLY else "processing",
    }


@app.get("/api/me")
def me():
    return {
        "paired": True,
        "busy": worker is not None and worker.current is not None,
        "inspector_only": INSPECTOR_ONLY,
    }


def _job_or_404(job_id: str) -> dict:
    try:
        return store.get(job_id)
    except KeyError:
        raise HTTPException(404, "No such scan")


def _summary(job: dict) -> dict:
    keys = (
        "id",
        "name",
        "created",
        "status",
        "stage",
        "stage_text",
        "progress",
        "error",
        "input_type",
        "prompt",
        "image_count",
        "result",
    )
    out = {k: job.get(k) for k in keys}
    out["thumbnail"] = (store.dir(job["id"]) / "output" / "thumbnail.jpg").exists()
    return out


@app.get("/api/jobs")
def list_jobs():
    return [_summary(j) for j in store.list()]


@app.post("/api/jobs")
def create_job(body: dict = Body(...)):
    if (
        body.get("input_type", "handheld") != "handheld"
        or body.get("hh_route", "v2") != "v2"
    ):
        raise HTTPException(400, "v2 accepts handheld recordings only")
    # An optional scan request (docs/SCAN-MODES.md): refused here, before a job exists, when it is malformed (400)
    # or asks for what this server cannot run whatever the recording (422).
    scan_request = None
    if body.get("scan_request") is not None:
        try:
            scan_request = hh_request.parse(body["scan_request"])
            hh_request.check_intent(scan_request)
        except hh_request.RequestError as exc:
            raise HTTPException(exc.status, exc.message)
    return store.create(
        str(body.get("name") or "Scan"),
        "handheld",
        str(body.get("prompt") or ""),
        scan_request=scan_request,
    )


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = _job_or_404(job_id)
    root = store.dir(job_id)
    return {
        **job,
        "read_only": not hh_stages.is_active(job),
        "stages": [{"name": n, "label": l} for n, _, l in stages_for(job)],
        "handheld": _handheld_extras(root),
        "saved_outputs": [p.name for p in (root / "output").glob("*") if p.is_file()],
        "capture": hh_passes.job_capture(job, root),
        "passes": _sibling_passes(job, root),
    }


def _sibling_passes(job, root):
    """The other recordings of the same object (the app's project), each still its own job (handheld/passes.py)."""
    capture = hh_passes.job_capture(job, root)
    group = (capture or {}).get("capture_group_id")
    if not group:
        return []
    return [p for p in hh_passes.passes(store, group)]


@app.get("/api/groups/{group_id}")
def get_group(group_id: str):
    """Every recording of one object (the app's project UUID), in pass order, with where its recording, dataset and
    model are. Each pass is processed on its own; nothing joins them yet."""
    if not hh_passes.valid_group_id(group_id):
        raise HTTPException(400, "A capture group is the project's UUID")
    group = hh_passes.group_summary(store, group_id)
    if not group["passes"]:
        raise HTTPException(404, "No recording of this capture group is on this PC")
    return group


def _is_handheld(job):
    return job.get("input_type") == "handheld"


def _handheld_extras(root):
    d = hh_provenance.mask_directory(root)
    report = hh_stages.read_json(hh_stages.segmentation_report(root)) or {}
    reviews = hh_stages.read_json(root / "hh/review/index.json") or []
    return {
        "mask_revision": hh_provenance.current_mask_revision(root),
        "previews": [
            {**f, "name": Path(f["image"]).name, "frame": f["id"]}
            for f in reviews
            if isinstance(f, dict) and "image" in f and "id" in f
        ],
        "seg": report,
        "clicks": (
            hh_stages.read_json(root / "hh/segmentation_corrections.json")
            or hh_stages.read_json(root / "hh/review_clicks.json")
            or {}
        ).get("points", {}),
    }


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    worker.cancel(job_id)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: str):
    job = _job_or_404(job_id)
    _require_idle(job)
    if not hh_stages.is_active(job):
        raise HTTPException(409, "Legacy scan is read-only in v2")
    _check_and_queue(job_id, lambda j: j["status"] in ("failed", "cancelled"))
    return {"ok": True}


def _review_assets(d: Path, kind: str) -> Path:
    revision = hh_provenance.mask_directory(d)
    if revision and (revision / kind).is_dir():
        return revision / kind
    return d / "hh" / "review" if kind == "review" else d / "hh/seg/thumbs"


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
                result.update(
                    file_id=fid, received=f["received"], complete=f["complete"]
                )
                return
        if sum(f["size"] for f in files.values()) + size > settings.max_upload_bytes:
            raise HTTPException(413, "Upload too large")
        fid = fp[:16]
        files[fid] = {
            "name": name,
            "size": size,
            "fingerprint": fp,
            "received": 0,
            "complete": False,
        }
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
            raise HTTPException(
                409, "This file is already complete or no longer accepting bytes"
            )
        return _write_upload_chunk(job_id, fid, f, offset, data, True)


def _write_upload_chunk(
    job_id: str, fid: str, f: dict, offset: int, data: bytes, durable: bool
):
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
    if not hh_stages.is_active(job):
        raise HTTPException(409, "Legacy scan is read-only in v2")
    files = _files(job)
    if not files or not all(f["complete"] for f in files.values()):
        raise HTTPException(409, "Upload not finished")
    _check_and_queue(
        job_id, lambda j: j["status"] not in ("queued", "running", "review", "done")
    )
    return {"ok": True, "job": _summary(store.get(job_id))}


def _check_and_queue(job_id: str, still_needed) -> None:
    """Handheld: unpack + validate the recording, then queue it, if `still_needed(job)` holds
    under the lock (two /start calls must not unpack into bundle/ at the same time)."""
    with hh_stages.PREPARE_LOCK:
        if still_needed(store.get(job_id)) and hh_request.prepare_and_admit(store, job_id, hh_stages.prepare):
            worker.enqueue(job_id)


def _require_idle(job: dict) -> None:
    if job["status"] in ("running", "queued"):
        raise HTTPException(409, "The scan is busy; wait until it pauses or finishes")


def _require_handheld(job: dict, what: str) -> None:
    if not _is_handheld(job):
        raise HTTPException(409, f"Only handheld scans have {what}")


def _write_json(path: Path, data) -> None:
    hh_provenance.atomic_json(path, data)


def _revision_edit(kind):
    def decorate(fn):
        @wraps(fn)
        def edit(job_id: str, body: dict):
            with store.transaction():
                job = _job_or_404(job_id)
                if not hh_stages.is_active(job):
                    raise HTTPException(409, "Legacy scan is read-only in v2")
                _require_idle(job)
                revision = hh_provenance.current_mask_revision(store.dir(job_id))
                if not revision or body.get("expected_revision") != revision:
                    raise HTTPException(
                        409, "The shown revision is stale or missing; refresh the scan"
                    )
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
        raise HTTPException(
            400, f"Points on at most {MAX_CLICK_FRAMES} frames at a time"
        )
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
                raise HTTPException(
                    400, "Each point is [x, y, label] with x, y between 0 and 1"
                )
            if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
                raise HTTPException(
                    400, "Each point is [x, y, label] with x, y between 0 and 1"
                )
            if label not in CLICK_LABELS:
                raise HTTPException(
                    400, "Point labels are object, occluder or background"
                )
            clean.append([nx, ny, label])
        out[str(fid)] = clean
    return out


@app.post("/api/jobs/{job_id}/segmentation/corrections")
@_revision_edit("mask")
def correct_segmentation(job_id: str, body: dict = Body(...)):
    job = store.get(job_id)
    d = store.dir(job_id)
    action = body.get("action")
    if action in ("points", "reject_candidate", "exclude", "seed"):
        table = hh_stages.read_json(d / "hh/frames.json")
        if not isinstance(table, dict) or not isinstance(table.get("frames"), list):
            raise HTTPException(409, "No frames to review yet")
        ids = {
            f["id"]
            for f in table["frames"]
            if isinstance(f, dict) and type(f.get("id")) is int
        }
        path = d / "hh/segmentation_corrections.json"
        old = hh_stages.read_json(path)
        old = old if isinstance(old, dict) else {}
        corrections = {
            **old,
            "version": 2,
            "revision": int(old.get("revision", 0)) + 1,
            "space": "native_norm",
            "mask_revision": body["expected_revision"],
            "coords": "normalised",
            "image": "native_landscape",
            "updated": time.time(),
        }
        # An action history retains the image revision each correction was drawn against;
        # aggregate fields below are the current instructions consumed by the masks stage.
        event = {
            "action": action,
            "mask_revision": body["expected_revision"],
            "space": "native_norm",
        }
        if (
            action in ("points", "seed")
            and body.get("space", "native_norm") != "native_norm"
        ):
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
            if not (
                (type(tracklet) is int and tracklet >= 0)
                or (isinstance(tracklet, str) and 0 < len(tracklet) <= 128)
            ):
                raise HTTPException(400, "tracklet_id must name a candidate")
            rejected = list(old.get("rejected_candidates", []))
            if tracklet not in rejected:
                rejected.append(tracklet)
            corrections["rejected_candidates"] = rejected
            event["tracklet_id"] = tracklet
        elif action == "exclude":
            first, last = body.get("from_id"), body.get("to_id")
            if (
                type(first) is not int
                or type(last) is not int
                or first not in ids
                or last not in ids
                or first > last
            ):
                raise HTTPException(
                    400, "from_id and to_id must be an ordered interval of frame ids"
                )
            interval = {"from_id": first, "to_id": last}
            corrections["excluded_intervals"] = [
                *old.get("excluded_intervals", []),
                interval,
            ]
            event.update(interval)
        else:
            fid = body.get("frame_id")
            if type(fid) is not int or fid not in ids:
                raise HTTPException(400, "frame_id must name a recording frame")
            try:
                nx, ny = _number(body.get("nx")), _number(body.get("ny"))
            except (ValueError, TypeError):
                raise HTTPException(
                    400, "Seed coordinates must be numbers between 0 and 1"
                )
            if (
                not (0 <= nx <= 1 and 0 <= ny <= 1)
                or body.get("space") != "native_norm"
            ):
                raise HTTPException(
                    400, "Seed must use native_norm coordinates between 0 and 1"
                )
            seed = {"frame_id": fid, "nx": nx, "ny": ny, "space": "native_norm"}
            corrections["seed"] = seed
            event.update(seed)
        corrections["history"] = [
            *old.get("history", []),
            {"revision": corrections["revision"], **event},
        ]
        _write_json(path, corrections)
        store.update(
            job_id, {"segmentation_corrections_revision": corrections["revision"]}
        )
        hh_stages.invalidate(store, job_id, "corrections")
    else:
        raise HTTPException(
            400,
            "action must be points, reject_candidate, exclude or seed",
        )
    worker.enqueue(job_id)
    return {"ok": True, "segmentation": "queued"}


def _safe_file(base: Path, name: str) -> Path:
    p = (base / name).resolve()
    if not p.is_relative_to(base.resolve()) or not p.is_file():
        raise HTTPException(404, "Not found")
    return p


@app.get("/api/jobs/{job_id}/review/{name}")
@app.get("/api/jobs/{job_id}/segmentation/preview/{name}")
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
        return FileResponse(
            _safe_file(_review_assets(store.dir(job_id), "thumbs"), name),
            headers={"Cache-Control": "no-store"},
        )
    return FileResponse(_safe_file(store.dir(job_id) / "seg/thumbs", name))


@app.get("/api/jobs/{job_id}/output/{name}")
def output_file(job_id: str, name: str, download: int = 0):
    job = _job_or_404(job_id)
    p = _safe_file(store.dir(job_id) / "output", name)
    headers = {"Cache-Control": "no-store"}
    filename = (
        re.sub(r"[^A-Za-z0-9_.-]", "_", job["name"]) + "_" + name if download else None
    )
    return FileResponse(p, headers=headers, filename=filename)


@app.get("/api/jobs/{job_id}/log", response_class=PlainTextResponse)
def job_log(job_id: str):
    _job_or_404(job_id)
    logs = sorted(
        (store.dir(job_id) / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime
    )
    if not logs:
        return ""
    text = logs[-1].read_text(encoding="utf-8", errors="replace")
    return f"== {logs[-1].name}\n" + text[-6000:]


def _prepared(job_id):
    job = _job_or_404(job_id)
    root = store.dir(job_id)
    selected = hh_stages.read_json(root / "prepared/current.json") or {}
    revision = selected.get("revision", "")
    if not re.fullmatch("[0-9a-f]{16}", revision):
        raise HTTPException(409, "No segmented dataset ready")
    manifest = hh_stages.read_json(root / "prepared" / revision / "manifest.json")
    approval = job.get("review_approval") or {}
    table = hh_stages.read_json(root / "hh/frames.json") or {}
    if manifest and manifest.get("image_revision") != table.get("image_revision"):
        raise HTTPException(409, "Ingest observations changed")
    # Published and still selected: the model stage running, failing or being cancelled afterwards
    # does not take the dataset away (the worker clears `result` whenever the dataset is invalid).
    result = job.get("result") if isinstance(job.get("result"), dict) else {}
    if (
        (job.get("status") != "done" and result.get("revision") != revision)
        or not manifest
        or manifest.get("mask_revision") != hh_provenance.current_mask_revision(root)
    ):
        raise HTTPException(409, "Segmented observations are stale or not ready")
    if manifest.get("schema") == "scanforge-segmented-observations-v3":
        if manifest.get("publication") != "automatic":
            raise HTTPException(409, "Invalid automatic observation publication")
    elif manifest.get(
        "schema"
    ) != "scanforge-segmented-observations-v2" or approval != manifest.get("approval"):
        # Read-only compatibility for datasets published by the previous v2 contract.
        raise HTTPException(409, "Historical approval does not match this dataset")
    return root, manifest


@app.get("/api/jobs/{job_id}/dataset")
def dataset(job_id: str):
    return _prepared(job_id)[1]


@app.get("/api/jobs/{job_id}/dataset/files/{name:path}")
def dataset_file(job_id: str, name: str):
    return _dataset_artifact(*_prepared(job_id), name)


def _dataset_artifact(root, manifest, name):
    spaces = manifest.get("spaces")
    if not isinstance(spaces, dict) or not spaces.get("path"):
        raise HTTPException(409, "Dataset coordinate-spaces metadata is unavailable")
    allowed = {spaces["path"]: spaces}
    for key in ("source_catalog", "ingest_diagnostics"):
        if isinstance(manifest.get(key), dict):
            allowed[manifest[key]["path"]] = manifest[key]
    for record in manifest.get("source_streams", []):
        allowed[record["path"]] = record
    for record in manifest.get("segmentation_artifacts", []):
        allowed[record["path"]] = record
    for row in manifest["frames"]:
        for key in (
            "rgb_working",
            "rgb_tracking",
            "labels_working",
            "labels_tracking",
            "depth",
            "points",
        ):
            record = row.get(key)
            if isinstance(record, dict) and record.get("path"):
                allowed[record["path"]] = record
    if name not in allowed:
        raise HTTPException(404, "Not a dataset artifact")
    path = _safe_file(root, name)
    record = allowed[name]
    length = record.get("bytes", path.stat().st_size)
    if not isinstance(length, int) or length < 0 or length > path.stat().st_size:
        raise HTTPException(409, "Invalid dataset byte limit")
    stream = path.open("rb")
    try:
        digest = hashlib.sha256()
        remaining = length
        while remaining:
            block = stream.read(min(1024 * 1024, remaining))
            if not block:
                raise HTTPException(409, "Dataset artifact was truncated")
            digest.update(block)
            remaining -= len(block)
        if digest.hexdigest() != record.get("sha256"):
            raise HTTPException(409, "Dataset artifact changed")
        stream.seek(0)
    except BaseException:
        stream.close()
        raise

    def chunks():
        try:
            remaining = length
            while remaining:
                block = stream.read(min(1024 * 1024, remaining))
                if not block:
                    break
                remaining -= len(block)
                yield block
        finally:
            stream.close()

    media = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".json": "application/json",
        ".jsonl": "application/x-ndjson",
        ".mov": "video/quicktime",
    }.get(path.suffix.lower(), "application/octet-stream")
    return StreamingResponse(
        chunks(),
        media_type=media,
        headers={"Content-Length": str(length), "Cache-Control": "no-store"},
    )


@app.get("/api/jobs/{job_id}/datasets")
def datasets(job_id: str):
    _job_or_404(job_id)
    root = store.dir(job_id)
    selected = hh_stages.read_json(root / "prepared/current.json") or {}
    rows = []
    for directory in sorted((root / "prepared").glob("*")):
        if (
            re.fullmatch("[0-9a-f]{16}", directory.name)
            and (directory / "manifest.json").is_file()
        ):
            manifest = (
                hh_stages.read_json(
                    _safe_file(root / "prepared", directory.name + "/manifest.json")
                )
                or {}
            )
            rows.append(
                {
                    "revision": directory.name,
                    "schema": manifest.get("schema"),
                    "mask_revision": manifest.get("mask_revision"),
                    "current": selected.get("revision") == directory.name,
                }
            )
    return rows


@app.get("/api/jobs/{job_id}/datasets/{revision}")
def dataset_revision(job_id: str, revision: str):
    return _historical_dataset(job_id, revision)[1]


def _historical_dataset(job_id, revision):
    _job_or_404(job_id)
    if not re.fullmatch("[0-9a-f]{16}", revision):
        raise HTTPException(404, "No such dataset")
    root = store.dir(job_id)
    manifest = hh_stages.read_json(
        _safe_file(root / "prepared", revision + "/manifest.json")
    )
    if not manifest or manifest.get("schema") not in (
        "scanforge-segmented-observations-v2",
        "scanforge-segmented-observations-v3",
    ):
        raise HTTPException(409, "Unknown historical dataset schema")
    return root, manifest


@app.get("/api/jobs/{job_id}/datasets/{revision}/files/{name:path}")
def historical_dataset_file(job_id: str, revision: str, name: str):
    return _dataset_artifact(*_historical_dataset(job_id, revision), name)


MODEL_MEDIA = {
    ".glb": "model/gltf-binary",
    ".stl": "model/stl",
    ".ply": "application/octet-stream",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".json": "application/json",
}


def _model(job_id):
    """(revision folder, job model block, report) of the selected model, or 404/409."""
    job = _job_or_404(job_id)
    model = job.get("model")
    if not isinstance(model, dict) or model.get("status") != "ready":
        reason = model.get("reason") if isinstance(model, dict) else None
        raise HTTPException(
            404, "No 3D model for this scan" + (f": {reason}" if reason else "")
        )
    root = store.dir(job_id) / hh_recon.ROOT
    pointer = hh_stages.read_json(root / "current.json") or {}
    revision = pointer.get("revision")
    if (
        not isinstance(revision, str)
        or not re.fullmatch("[0-9a-f]{16}", revision)
        or revision != model.get("revision")
    ):
        raise HTTPException(409, "The 3D model is stale or being rebuilt")
    report = hh_stages.read_json(_safe_file(root, revision + "/report.json"))
    if not isinstance(report, dict):
        raise HTTPException(409, "The 3D model report is unreadable")
    return root / revision, model, report


@app.get("/api/jobs/{job_id}/model")
def model(job_id: str):
    _, block, report = _model(job_id)
    return {"model": block, "report": report}


@app.get("/api/jobs/{job_id}/model/files/{name}")
def model_file(job_id: str, name: str, download: int = 0):
    directory, _, report = _model(job_id)
    record = hh_recon.listed_files(report).get(name)
    if record is None:
        raise HTTPException(404, "Not a model file")
    path = _safe_file(directory, name)
    if (
        path.stat().st_size != record["bytes"]
        or hh_provenance.sha256(path) != record["sha256"]
    ):
        raise HTTPException(409, "Model file changed")
    job = store.get(job_id)
    filename = (
        re.sub(r"[^A-Za-z0-9_.-]", "_", job["name"]) + "_" + name if download else None
    )
    return FileResponse(
        path,
        media_type=MODEL_MEDIA.get(path.suffix.lower(), "application/octet-stream"),
        filename=filename,
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/jobs/{job_id}/reconstruct")
def rebuild_model(job_id: str, body: dict | None = Body(None)):
    segment = (body or {}).get("segment")
    if segment is not None and segment not in hh_recon.SEGMENTS:
        raise HTTPException(400, "segment must be focus, background or occluder")
    with store.transaction():
        job = _job_or_404(job_id)
        if not hh_stages.is_active(job):
            raise HTTPException(409, "Legacy scan is read-only in v2")
        _require_idle(job)
        if job["status"] != "done":
            raise HTTPException(409, "The segmented scan data is not ready yet")
        try:
            job = store.request_model(job_id, segment)
        except hh_request.RequestError as exc:
            raise HTTPException(exc.status, exc.message)
    worker.enqueue(job_id)
    return {"ok": True, "model": "queued", "segment": job["reconstruction"]["segment"]}


@app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
def missing_api(path: str):
    raise HTTPException(404, "No such v2 endpoint")


@app.get("/job/{job_id}")
def job_page(job_id: str):
    _job_or_404(job_id)
    return FileResponse(settings.web_dir / "index.html")


app.mount("/", StaticFiles(directory=settings.web_dir, html=True), name="web")
