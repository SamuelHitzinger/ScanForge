"""Paired-device Core ML delivery. ZIP_STORED is the Foundation client contract.

Only direct .mlpackage children of SCANFORGE_HOME/data/models are exposed. The
application's /api middleware applies the same authentication as every other API.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import stat
import tempfile
import zipfile

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from .config import settings

router = APIRouter(prefix="/api/models", tags=["models"])
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}\.mlpackage\Z")
MAX_BYTES = 2 * 1024**3


def _linked(path: Path) -> bool:
    # Reject Windows junctions/reparse points as well as ordinary Unix symlinks.
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _files(name: str) -> tuple[Path, list[Path]]:
    if not NAME.fullmatch(name):
        raise HTTPException(404, "No such model")
    root = settings.data / "models"
    package = root / name
    if not root.is_dir() or _linked(root) or not package.is_dir() or _linked(package):
        raise HTTPException(404, "No such model")
    paths = []
    total = 0
    for parent, dirs, files in os.walk(package, followlinks=False):
        for child in dirs + files:
            path = Path(parent) / child
            if _linked(path) or not path.resolve().is_relative_to(package.resolve()):
                raise HTTPException(409, "Model contains a link or unsafe path")
        for child in files:
            path = Path(parent) / child
            if not path.is_file() or any(c in path.relative_to(package).as_posix() for c in ("\\", ":")):
                raise HTTPException(409, "Model contains an unsupported file")
            total += path.stat().st_size
            paths.append(path)
    if total > MAX_BYTES or len(paths) > 4096:
        raise HTTPException(413, "Model exceeds delivery limits")
    if not (package / "Manifest.json").is_file():
        raise HTTPException(409, "Incomplete mlpackage: Manifest.json missing")
    # Explicit POSIX-string ordering matches Swift, including Windows case semantics.
    return package, sorted(paths, key=lambda p: p.relative_to(package).as_posix())


@router.get("")
def list_models():
    root = settings.data / "models"
    models = []
    if root.is_dir() and not _linked(root):
        for candidate in sorted(root.iterdir()):
            if not NAME.fullmatch(candidate.name):
                continue
            try:
                package, files = _files(candidate.name)
            except HTTPException:
                continue  # incomplete/unsafe installs are never advertised
            digest = hashlib.sha256()
            size = 0
            for path in files:
                digest.update(path.relative_to(package).as_posix().encode() + b"\0")
                with path.open("rb") as stream:
                    while data := stream.read(1024 * 1024):
                        digest.update(data)
                        size += len(data)
            models.append({"name": package.name, "bytes": size, "revision": digest.hexdigest(),
                           "url": f"/api/models/{package.name}", "zip_method": "stored"})
    return {"models": models}


@router.get("/{name}")
def get_model(name: str):
    package, files = _files(name)
    fd, filename = tempfile.mkstemp(prefix="scanforge-model-", suffix=".zip")
    os.close(fd)
    archive = Path(filename)
    try:
        # A seekable file means CRC/length live in each local header (no descriptors).
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as z:
            for path in files:
                z.write(path, (Path(package.name) / path.relative_to(package)).as_posix())
        return FileResponse(archive, media_type="application/zip", filename=name + ".zip",
                            background=BackgroundTask(archive.unlink, missing_ok=True))
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
