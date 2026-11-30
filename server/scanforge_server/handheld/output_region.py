"""Output regions of an object scan: a lasso round part of an object (docs/SCAN-MODES.md, milestone 3).

The user's answers (SCAN-MODES.md section 6): a lasso of ``scope: "part"`` selects the whole physical part, its back
and thickness included, not only the visible surface; and automatically found whole-object pixels may track it while
only the part is output. So segmentation is unchanged: the whole object under the seed is followed as for a tap. The
lassos only say what of the reconstructed object is delivered. They travel in the published mask report (key
``output_regions``), which the dataset revision hashes, so a changed lasso is a new dataset and a new model.

Each region is the lasso's outline in the working image of the frame it was drawn on (static_world.region_in_working);
the reconstruction cuts the whole object's model to the lasso's viewing cone from that frame's camera.
"""

from __future__ import annotations

import json
from pathlib import Path

from .provenance import atomic_json

VERSION = "output-region-v1"


def requested(job: dict) -> list[dict] | None:
    """The included output-only lassos (scope part or region) of the job's accepted object request, else None."""
    stored = job.get("scan_request")
    if not isinstance(stored, dict) or stored.get("status") != "accepted":
        return None
    request = stored.get("request") or {}
    if request.get("mode") not in ("small_object", "normal_object", "large_object"):
        return None
    lassos = [s for s in request.get("selections", [])
              if s.get("kind") == "lasso" and s.get("operation") == "include" and s.get("scope") in ("part", "region")
              and "output" in (s.get("roles") or []) and "tracking" not in (s.get("roles") or [])]
    return lassos or None


def config(lassos: list[dict]) -> dict:
    return {"version": VERSION,
            "regions": [{k: s[k] for k in ("id", "frame_id", "geometry", "scope", "image_revision")} for s in lassos]}


def annotate(staging: Path, root: Path, lassos: list[dict]) -> dict:
    """Add the regions (in working pixels) to the segmentation report in ``staging`` before it is published."""
    from .static_world import region_in_working

    spaces = json.loads((Path(root) / "hh/spaces.json").read_text(encoding="utf-8"))
    report_path = Path(staging) / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["output_regions"] = {**config(lassos),
                                "outlines": [{"id": s["id"], "scope": s["scope"], **region_in_working(s, spaces)}
                                             for s in lassos]}
    atomic_json(report_path, report)
    return report
