"""Temporary static-object dataset. job.json files are the durable shared catalog.

One deterministic job per capture makes reservation safe after a lost response.
No second database/index needs to be committed together with a job.
"""
from __future__ import annotations

from pathlib import Path
from uuid import UUID
import hashlib
import shutil
import re

from fastapi import HTTPException

COLLECTION = "reference-v1"
MODE = "static_object_walkaround"


def capture_uuid(value) -> str:
    try:
        return str(UUID(str(value)))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(400, "A UUID capture_id and object_id are required")


def reserve(store, body: dict) -> dict:
    capture_id = capture_uuid(body.get("capture_id"))
    object_id = capture_uuid(body.get("object_id"))
    label = str(body.get("label") or "").strip()[:60]
    job_id = "ref-" + capture_id
    with store.transaction():
        try:
            job = store.get(job_id)
        except KeyError:
            job = None
        if job is not None:
            ref = job.get("reference", {})
            if ref.get("object_id") != object_id or ref.get("label") != label:
                raise HTTPException(409, "Capture ID already reserved with different object metadata")
            return job
        if shutil.disk_usage(store.root).free < 2 * 1024**3:
            raise HTTPException(507, "Free at least 2 GiB on the PC before reserving another capture")
        refs = [j["reference"] for j in store.list() if j.get("reference")]
        if any(r["object_id"] == object_id for r in refs):
            raise HTTPException(409, "Object already has a reference capture; use a new object ID")
        number = max((r["number"] for r in refs), default=0) + 1
        name = f"Object {number:04d}" + (f" · {label}" if label else "")
        identity = {"collection_id": COLLECTION, "capture_id": capture_id, "object_id": object_id,
                    "number": number, "label": label, "capture_mode": MODE, "quality": "max",
                    "source": "ios_object_capture", "schema_version": 1}
        return store.create(name, "native", quality="max", auto_confirm=True,
                            job_id=job_id, reference=identity)


def catalog(store) -> dict:
    captures = []
    with store.transaction():
        jobs = store.list()
    for job in jobs:  # potentially slow filesystem walks do not hold the job store lock
        if not job.get("reference"):
            continue
        d = store.dir(job["id"])
        # Relative locations index the large assets; don't load meshes or duplicate them.
        assets = [p.relative_to(d).as_posix() for folder in ("upload", "mvs", "output")
                  for p in (d / folder).rglob("*") if p.is_file() and p.suffix != ".part"]
        captures.append({**job["reference"], **{k: job.get(k) for k in (
            "id", "name", "created", "status", "stage", "stage_text", "progress", "error", "warnings")},
            "assets": sorted(assets), "storage": f"jobs/{job['id']}"})
        captures[-1]["source_sha256"] = next((f.get("sha256") for fid, f in job.get("files", {}).items()
            if f.get("complete") and (p := d / "upload" / fid / re.sub(r"[^A-Za-z0-9_.-]", "_", f["name"])).is_file()
            and p.stat().st_size == f["size"]), None)
    captures.sort(key=lambda j: j["number"])
    return {"collection_id": COLLECTION, "captures": captures, "free_bytes": shutil.disk_usage(store.root).free,
            "counts": {s: sum(c["status"] == s for c in captures) for s in
                       ("uploading", "queued", "running", "review", "done", "failed", "cancelled")}}


def validate_native_manifest(manifest: dict, root: Path, identity: dict) -> None:
    """References must retain each original, not silently turn into JPEG-only previews."""
    ref = manifest.get("reference") or {}
    if any(str(ref.get(k)) != str(identity[k]) for k in
           ("capture_id", "object_id", "collection_id", "capture_mode", "quality", "number")):
        raise ValueError("Capture manifest does not match the reserved reference identity")
    records = manifest.get("images") or []
    if len(records) < 20:
        raise ValueError("Reference captures require at least 20 completed photos")
    seen = set()
    working = set()
    for record in records:
        original = str(record.get("original") or "")
        if not original or original in seen or Path(original).name != original:
            raise ValueError("Each reference image must identify a unique original")
        seen.add(original)
        name = Path(str(record.get("file", ""))).name
        if name in working:
            raise ValueError("Reference working filenames must be unique across passes")
        working.add(name)
        for rel, sha_key in (("originals/" + original, "originalSHA256"), (record.get("file", ""), "fileSHA256")):
            p = (root / rel).resolve()
            if not p.is_relative_to(root.resolve()) or not p.is_file() or not p.stat().st_size:
                raise ValueError(f"Missing reference image: {rel}")
            with p.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if record.get(sha_key) != digest:
                raise ValueError(f"Reference image checksum mismatch: {rel}")
