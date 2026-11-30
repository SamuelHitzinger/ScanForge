"""Segmentation of a static-world scan (Surface, and Scene later): no tapped object (docs/SCAN-MODES.md, milestone 3).

A static-world mode poses the camera from everything that stands still, so the segmentation stage does not follow an
object. It labels every pixel of every segmented frame BACKGROUND (label 0, the "static world"; the reconstruction
reads segment 0) and carries the request's output region into the published mask report, where it enters the
dataset revision (observations.py hashes the report) and with it the reconstruction's cache identity.

The region of a Surface scan is the rectangle the user dragged on one recorded frame, in the native image
(``native_norm``). Its edges are straight in the native image; the reconstruction works in the rectified working
image, where lens distortion bends them slightly, so every edge is sampled densely before it is mapped.

Scene (milestone 7) excludes people and the user's own body: scene_people.py detects them in every segmented frame
(in its own GPU process, like the tracker) and their pixels become OCCLUDER. A Surface scan has no detector: a hand
that enters it is static world for this stage, and the reconstruction's depth checks outvote it.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from . import labels
from .masks import validate_report
from .provenance import atomic_json

VERSION = "static-world-v1"
EDGE_SAMPLES = 32               # points per rectangle edge mapped into the working image


def accepted(job: dict) -> dict | None:
    """The job's accepted scan request when it is a static-world mode (surface, scene), else None. Plain data from
    ``job.json``: stage code does not import the request module (scan_request.py is no stage code)."""
    stored = job.get("scan_request")
    if not isinstance(stored, dict) or stored.get("status") != "accepted":
        return None
    request = stored.get("request") or {}
    return request if request.get("mode") in ("surface", "scene") else None


def config(request: dict) -> dict:
    """What of the request decides this stage's output (it enters the stage fingerprint)."""
    return {"version": VERSION, "mode": request["mode"],
            "region": [{k: s[k] for k in ("id", "kind", "frame_id", "geometry", "image_revision")}
                       for s in request.get("selections", []) if s.get("operation") == "include"]}


def densify(corners: list[list[float]], samples: int = EDGE_SAMPLES) -> np.ndarray:
    """The closed outline of a polygon as ``samples`` points per edge (normalised native units)."""
    c = np.asarray(corners, float)
    out = []
    for a, b in zip(c, np.roll(c, -1, axis=0)):
        t = np.arange(samples)[:, None] / samples
        out.append(a + t * (b - a))
    return np.concatenate(out)


def region_in_working(selection: dict, spaces: dict) -> dict:
    """The selection's outline in the working image of its frame: {frame_id, polygon_px, working_size, clipped}.

    Points the lens remap cannot place (beyond the rectified image) are dropped; the outline stays the drawn
    region's visible part. Refuses a region with less than three placeable points."""
    from .adapter import CoordinateSpaces

    fid = int(selection["frame_id"])
    outline = densify(selection["geometry"]["corners"] if selection["kind"] == "rectangle"
                      else selection["geometry"]["polygon"])
    points = CoordinateSpaces(spaces).convert(np.clip(outline, 0.0, 1.0), "native_norm", "working", fid)
    ok = np.isfinite(points).all(axis=1)
    if ok.sum() < 3:
        raise ValueError(f"The selected region of frame {fid} lies outside the rectified image")
    return {"frame_id": fid, "polygon_px": points[ok].round(3).tolist(),
            "working_size": [int(v) for v in spaces["working"]], "clipped": int((~ok).sum()),
            "convention": "working image pixels, pixel centre (0, 0) at the top-left pixel"}


def detect_people(ctx, root: Path, request: dict, staging: Path, frame_ids: list[int]) -> dict:
    """Run scene_people.py on the frames; returns its report (masks in ``staging/people``)."""
    atomic_json(root / "hh/mask_request.json", {**request, "staging": staging.relative_to(root).as_posix(),
                                                "frames": [int(f) for f in frame_ids]})
    ctx.progress(0.0, "Finding people in the scene")
    ctx.python_stage("masks", "scanforge_server.handheld.scene_people", "masks", str(root))
    return json.loads((staging / "people/report.json").read_text(encoding="utf-8"))


def segment(ctx, root: Path, request: dict, static: dict, staging: Path, *, people=detect_people) -> dict:
    """Publish into ``staging`` the run_tracker layout (labels_track/, thumbs/, review/, report.json, events.jsonl)
    with every pixel static world. ``request`` is the mask stage's request (seed, camera position), ``static`` the
    accepted scan request of the static-world mode."""
    root = Path(root)
    table = json.loads((root / "hh/frames.json").read_text(encoding="utf-8"))
    spaces = json.loads((root / "hh/spaces.json").read_text(encoding="utf-8"))
    frames = [f for f in table["frames"] if f.get("use", {}).get("track")]
    if not frames:
        raise ValueError("No frames were prepared for segmentation")
    size = tuple(int(v) for v in spaces["tracking"])
    for sub in ("labels_track", "thumbs", "review"):
        (staging / sub).mkdir(parents=True, exist_ok=True)
    thumbs = root / "hh/seg/thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    empty = np.full(size[::-1], labels.BACKGROUND, np.uint8)
    people_report = None
    if static["mode"] == "scene" and people is not None:
        people_report = people(ctx, root, request, staging, [int(f["id"]) for f in frames])
    rows = []
    for k, frame in enumerate(frames):
        if ctx.cancel.is_set():
            from ..tools import Cancelled
            raise Cancelled()
        fid = int(frame["id"])
        lab = empty
        mask_path = staging / f"people/f_{fid:06d}.png"
        if people_report is not None and mask_path.is_file():
            import cv2

            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127
            if mask.shape != empty.shape:
                mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
            lab = empty.copy()
            lab[mask] = labels.OCCLUDER
        labels.save(staging / f"labels_track/f_{fid:06d}.png", lab)
        with Image.open(root / f"hh/track/f_{fid:06d}.jpg") as im:
            rgb = np.array(im.convert("RGB"))
        Image.fromarray(labels.overlay(rgb, lab, max_side=256)).save(thumbs / f"f_{fid:06d}.jpg", quality=82)
        (staging / "thumbs" / f"f_{fid:06d}.jpg").write_bytes((thumbs / f"f_{fid:06d}.jpg").read_bytes())
        # "lost" with no unexplained region: confidently no tracked object (there is none to track).
        rows.append({"id": fid, "identity_status": "lost", "tracklet_id": None, "candidate": "static_world",
                     "direction": None, "excluded": False,
                     "scores": {"reason": "static_world", "unexplained": False},
                     "label_counts": labels.label_counts(lab)})
        ctx.progress(0.9 * (k + 1) / len(frames), f"Preparing static-world labels {k + 1}/{len(frames)}")
    regions = [region_in_working(s, spaces) for s in static.get("selections", [])
               if s.get("operation") == "include" and s.get("kind") in ("rectangle", "lasso")]
    atomic_json(root / "hh/review/index.json", [])
    atomic_json(staging / "review/index.json", [])
    report = {"version": 1, "segmenter": "static_world", "status": "ok", "review_reasons": [],
              "identity_config": {"segmenter": "static_world", "version": VERSION},
              "identity_calibration": None, "model_revisions": request.get("model_revisions"),
              "frames": rows, "counts": dict(Counter(r["identity_status"] for r in rows)),
              "warnings": [], "corrections": request.get("corrections"),
              "resources": {"seconds": 0.0},
              "static_world": {**config(static), "seed": request.get("seed"), "regions": regions,
                               "people_excluded": people_report is not None,
                               "people": None if people_report is None else
                               {k: v for k, v in people_report.items() if k != "frames"}}}
    validate_report(report)
    atomic_json(staging / "report.json", report)
    (staging / "events.jsonl").write_text("", encoding="utf-8")
    if (staging / "people").is_dir():                   # the labels hold the masks; the per-frame counts stay
        import shutil

        rows_people = (people_report or {}).get("frames", [])
        shutil.rmtree(staging / "people")
        atomic_json(staging / "people_frames.json", rows_people)
    ctx.progress(1.0, "Static-world labels ready")
    return report
