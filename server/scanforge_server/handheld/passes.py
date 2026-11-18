"""Recordings of one object, kept together (2026-11-18; EXISTING-PRODUCTS.md R7, phone side).

The app groups the recordings of one project: every recording carries the project's UUID as
``capture_group_id`` and its own ``pass_id``. Since app build 2026-11-18 a recording also says which pass it is
(``pass_index``, 1-based) and why it was made (``pass_role``: "first", or "flip" after the object was turned over),
names the pass before it (``previous_pass_id``) and, for a retake, the recording it replaces (``replaces_pass_id``;
a retake keeps the replaced pass's index and role).

Each recording is still its own job and is processed on its own, exactly as before: passes share no pose gauge, and
nothing here joins them. This module only records which jobs belong together and where each one's recording and
dataset are, so that a later joint solve can find them (``passes``; ``GET /api/groups/{id}``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROLES = ("first", "flip", "retake")
_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def capture_identity(manifest: dict) -> dict:
    """What a recording's manifest says about its place in a capture group. Missing fields stay None: recordings
    made before 2026-11-18 have a group and a pass id but no pass index or role."""
    manifest = manifest if isinstance(manifest, dict) else {}
    fmt = manifest.get("rgb_format")
    fmt = fmt if isinstance(fmt, dict) else {}

    def text(key):
        value = manifest.get(key)
        return str(value) if isinstance(value, str) and value else None

    index = manifest.get("pass_index")
    role = text("pass_role")
    return {
        "capture_group_id": (text("capture_group_id") or "").lower() or None,
        "pass_id": (text("pass_id") or "").lower() or None,
        "pass_index": int(index) if isinstance(index, int) and not isinstance(index, bool) and index >= 1 else None,
        "pass_role": role if role in ROLES else None,
        "previous_pass_id": (text("previous_pass_id") or "").lower() or None,
        "replaces_pass_id": (text("replaces_pass_id") or "").lower() or None,
        "workflow": text("workflow"),
        "rgb_size": [fmt.get("width"), fmt.get("height")] if fmt.get("width") and fmt.get("height") else None,
        "capture_settings": manifest.get("capture_settings") if isinstance(manifest.get("capture_settings"), dict) else None,
    }


def job_capture(job: dict, job_dir: Path) -> dict | None:
    """A job's capture identity: stored at upload check (``job["capture"]``), else read from its unpacked
    recording (jobs checked before 2026-11-18). None when the job has no readable recording."""
    stored = job.get("capture")
    if isinstance(stored, dict):
        return stored
    root = (job.get("recording") or {}).get("root")
    if not root:
        return None
    try:
        manifest = json.loads((Path(job_dir) / root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return capture_identity(manifest)


def valid_group_id(group_id: str) -> bool:
    return bool(_UUID.match(group_id or ""))


def passes(store, group_id: str) -> list[dict]:
    """Every job whose recording belongs to ``group_id``, in pass order (pass index where recorded, else upload
    time), each with where its recording, dataset and model are. The jobs are not changed."""
    group_id = (group_id or "").lower()
    found = []
    for job in store.list():
        directory = store.dir(job["id"])
        capture = job_capture(job, directory)
        if not capture or capture.get("capture_group_id") != group_id:
            continue
        root = (job.get("recording") or {}).get("root")
        found.append({
            "job_id": job["id"], "name": job.get("name"), "created": job.get("created"), "status": job.get("status"),
            **{k: capture.get(k) for k in ("pass_id", "pass_index", "pass_role", "previous_pass_id", "replaces_pass_id", "workflow",
                                           "rgb_size", "capture_settings")},
            "recording": str(Path(directory) / root) if root else None,
            "dataset_manifest": f"/api/jobs/{job['id']}/dataset",
            "model": f"/api/jobs/{job['id']}/model",
        })
    found.sort(key=lambda p: (p["pass_index"] is None, p["pass_index"] or 0, p["created"] or 0))
    replaced = {p["replaces_pass_id"] for p in found if p.get("replaces_pass_id")}
    for p in found:                                  # a retake supersedes the recording it replaces
        p["superseded"] = p.get("pass_id") in replaced
    return found


def group_summary(store, group_id: str) -> dict:
    """The group as the API serves it, with the rule that nothing joins the passes yet."""
    members = passes(store, group_id)
    return {
        "capture_group_id": group_id.lower(), "passes": members,
        "joint_solve": "not available: each pass is reconstructed on its own (passes share no pose gauge)",
        "flip_pass": any(p.get("pass_role") == "flip" for p in members),
    }
