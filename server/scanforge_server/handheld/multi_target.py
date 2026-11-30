"""Several tapped whole objects as one rigid target (docs/SCAN-MODES.md, milestone 2).

The user taps every object that belongs to the scan; all of them together are one rigid target. The single-object
tracker (``track_video.run_tracker``) keeps its seed guard, which refuses a seed with a second significant region, so
the taps are never fed to it together. Each tap is tracked on its own, in its own staging folder, by the unchanged
tracker; the runs are then fused frame by frame:

- object where exactly one component claims the pixel and no other component marks it uncertain;
- uncertain where two components claim it (double ownership) or another component's run is uncertain there;
- occluder where a run says occluder and no component claims the pixel; background otherwise.

Since 2026-11-22 ``segment`` runs the joint tracker (joint_track.py); the per-tap fusion below is the first design,
kept as ``segment_per_tap`` for comparison.

A frame is usable for the fused target only when every component is either tracked or confidently absent there
(lost, not excluded, with no unexplained object-like blob). Otherwise one component may be present but unlabelled,
and its pixels, labelled background, would carve it away: such a frame keeps its pixels as uncertain, as every
unusable frame does (masks.apply_review_corrections).

Two taps whose seed masks overlap strongly are one object tapped twice: they share one component id, and the report
says so. Next to the fused label maps the revision holds component maps (``instances_track/``, ``instances/``; 0 none,
k the k-th component), which the reconstruction uses to keep and check every selected object. Legacy single-tap
scans never come here and publish exactly what they did before.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from . import labels
from .masks import reconstruction_usable, validate_report, write_review_image
from .provenance import atomic_json

VERSION = "multi-target-v1"
DUPLICATE_IOU = 0.6           # seed masks of two taps overlapping this much are one object
# Two runs of different objects whose masks overlap by more than this share of the smaller one follow the same object:
# at least one tracker swapped identity (measured 2026-11-19 on a synthetic two-box recording: after both lost their
# objects, both re-acquired the first box). Every frame of both tracklets is then unusable, before and after.
CONFLICT_OVERLAP = 0.5


def selections(job: dict) -> list[dict] | None:
    """The included whole-object taps of the job's accepted scan request when there are several, else None.
    Plain data from ``job.json``: this module does not import the request module (it is no stage code)."""
    stored = job.get("scan_request")
    if not isinstance(stored, dict) or stored.get("status") != "accepted":
        return None
    request = stored.get("request") or {}
    taps = [s for s in request.get("selections", []) if s.get("kind") == "tap" and s.get("operation") == "include"]
    if len(taps) < 2:
        return None
    return [{"id": s["id"], "frame_id": int(s["frame_id"]), "point": [float(v) for v in s["geometry"]["point"]]}
            for s in taps]


def seeds(taps: list[dict], seed: dict) -> list[dict]:
    """One tracker seed per tap. The first tap is the recording's own seed (admission checked that they are equal),
    so it keeps the seed's prompt and region of interest; the others are bare taps on the same image."""
    out = [dict(seed)]
    for tap in taps[1:]:
        out.append({"frame_id": tap["frame_id"], "x": tap["point"][0], "y": tap["point"][1],
                    "t": seed.get("t"), "space": "native_norm", "image_revision": seed.get("image_revision"),
                    "prompt": None, "roi": None})
    return out


def fuse_labels(maps: list[np.ndarray], component_of: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """(fused label map, component map) from the label maps of the runs. ``component_of[k]`` is the component id
    (1..) of run k; runs of one component do not count as double ownership."""
    maps = [labels.check(m) for m in maps]
    shape = maps[0].shape
    components = sorted(set(component_of))
    claims = np.zeros((len(components),) + shape, bool)
    for m, c in zip(maps, component_of):
        claims[components.index(c)] |= m == labels.OBJECT
    owners = claims.sum(0)
    owner = np.zeros(shape, np.uint8)
    for i, c in enumerate(components):
        owner[claims[i]] = c
    uncertain_elsewhere = np.zeros(shape, bool)
    for m, c in zip(maps, component_of):
        # another component's run is uncertain where this one claims the object: a contact band between them
        uncertain_elsewhere |= (m == labels.UNCERTAIN) & (owner != c)
    occluder = np.zeros(shape, bool)
    for m in maps:
        occluder |= m == labels.OCCLUDER
    any_uncertain = np.zeros(shape, bool)
    for m in maps:
        any_uncertain |= m == labels.UNCERTAIN
    fused = np.full(shape, labels.BACKGROUND, np.uint8)
    fused[occluder] = labels.OCCLUDER
    fused[any_uncertain & (owners == 0)] = labels.UNCERTAIN
    single = owners == 1
    fused[single] = labels.OBJECT
    fused[(owners > 1) | (single & uncertain_elsewhere)] = labels.UNCERTAIN
    instances = np.where(fused == labels.OBJECT, owner, 0).astype(np.uint8)
    return fused, instances


def _confidently_absent(row: dict) -> bool:
    return (row.get("identity_status") == "lost" and not row.get("excluded")
            and not (row.get("scores") or {}).get("unexplained"))


def fuse_row(rows: list[dict], selection_ids: list[str]) -> dict:
    """The fused report row of one frame: usable when every component is tracked or confidently absent and at least
    one is tracked; otherwise the status of the first component that is neither."""
    tracked = [reconstruction_usable(r) for r in rows]
    fine = all(t or _confidently_absent(r) for t, r in zip(tracked, rows))
    if fine and any(tracked):
        status, tracklet = "tracking", "+".join(str(r.get("tracklet_id")) if t else "-" for r, t in zip(rows, tracked))
    else:
        worst = next((r for t, r in zip(tracked, rows) if not t and not _confidently_absent(r)), rows[0])
        status = worst.get("identity_status") if worst.get("identity_status") != "tracking" else "uncertain"
        if not any(tracked) and fine:
            status = "lost"
        tracklet = None
    return {"id": rows[0]["id"], "identity_status": status, "tracklet_id": tracklet,
            "candidate": "fused", "direction": rows[0].get("direction"),
            "excluded": any(r.get("excluded") for r in rows),
            "scores": {"reason": "multi_target_fusion",
                       "unexplained": any((r.get("scores") or {}).get("unexplained") for r in rows)},
            "components": [{"selection": sid, "identity_status": r.get("identity_status"),
                            "tracklet_id": r.get("tracklet_id"), "excluded": bool(r.get("excluded")),
                            "unexplained": bool((r.get("scores") or {}).get("unexplained"))}
                           for sid, r in zip(selection_ids, rows)]}


def identity_conflicts(object_masks: dict, rows_by_run: list[dict], component_of: list[int]) -> dict:
    """{run: {tracklet ids}} to reject. ``object_masks[fid]`` is the list of each run's object mask in frame ``fid``;
    two runs of different components that both track there and overlap by more than CONFLICT_OVERLAP of the smaller
    mask follow one object, so neither tracklet can be trusted anywhere."""
    rejected: dict[int, set] = {}
    for fid, masks in object_masks.items():
        for a in range(len(masks)):
            for b in range(a + 1, len(masks)):
                if component_of[a] == component_of[b]:
                    continue
                ra, rb = rows_by_run[a].get(fid, {}), rows_by_run[b].get(fid, {})
                if not (reconstruction_usable(ra) and reconstruction_usable(rb)):
                    continue
                small = min(int(masks[a].sum()), int(masks[b].sum()))
                if small and (masks[a] & masks[b]).sum() > CONFLICT_OVERLAP * small:
                    rejected.setdefault(a, set()).add(ra.get("tracklet_id"))
                    rejected.setdefault(b, set()).add(rb.get("tracklet_id"))
    return rejected


def reject_tracklets(rows_by_run: list[dict], rejected: dict) -> int:
    """Mark every frame of the rejected tracklets uncertain (in place); returns how many run frames changed."""
    changed = 0
    for run, tracklets in rejected.items():
        for row in rows_by_run[run].values():
            if reconstruction_usable(row) and row.get("tracklet_id") in tracklets:
                row.update(identity_status="uncertain", tracklet_id=None, identity_conflict=True)
                changed += 1
    return changed


def _seed_mask(stage: Path, seed_frame: int) -> np.ndarray | None:
    path = stage / f"labels_track/f_{seed_frame:06d}.png"
    return labels.load(path) == labels.OBJECT if path.is_file() else None


def components_of(stages: list[Path], seed_frame: int) -> tuple[list[int], list[dict]]:
    """Component id per run (taps on one object share one) and the duplicate pairs found."""
    masks = [_seed_mask(s, seed_frame) for s in stages]
    component_of, duplicates = [], []
    for k, mask in enumerate(masks):
        same = None
        for j in range(k):
            other = masks[j]
            if mask is None or other is None or not mask.any() or not other.any():
                continue
            iou = float((mask & other).sum() / (mask | other).sum())
            if iou >= DUPLICATE_IOU:
                same = component_of[j]
                duplicates.append({"runs": [j, k], "seed_iou": round(iou, 4)})
                break
        component_of.append(same if same is not None else max(component_of, default=0) + 1)
    return component_of, duplicates


def segment(ctx, root: Path, request: dict, taps: list[dict], staging: Path) -> dict:
    """Track every tapped object in ONE joint session (``joint_track``, the milestone 2 redesign) and publish into
    ``staging``: the run_tracker layout plus instances_track/, instances/ and objects/ (per-object raw masks)."""
    root = Path(root)
    atomic_json(root / "hh/mask_request.json", {**request, "taps": taps})
    ctx.progress(0.0, f"Segmenting {len(taps)} selected objects together")
    ctx.python_stage("masks", "scanforge_server.handheld.joint_track", "masks", str(root))
    report = json.loads((staging / "report.json").read_text(encoding="utf-8"))
    validate_report(report)
    return report


def segment_per_tap(ctx, root: Path, request: dict, taps: list[dict], staging: Path) -> dict:
    """The first design (failed validation 2026-11-19, kept as a measured baseline): run the tracker once per tap
    and publish the fused result into ``staging`` (the layout run_tracker writes: labels_track/, labels/, review/,
    thumbs/, report.json, events.jsonl, plus instances_track/ and instances/)."""
    root = Path(root)
    runs, reports, stages = [], [], []
    seed_list = seeds(taps, request["seed"])
    for k, (tap, seed) in enumerate(zip(taps, seed_list)):
        stage = staging / f"selection_{k + 1}"
        stage.mkdir(parents=True)
        run_request = {**request, "seed": seed, "staging": stage.relative_to(root).as_posix()}
        atomic_json(root / "hh/mask_request.json", run_request)
        ctx.progress(0.0, f"Segmenting selected object {k + 1} of {len(taps)}")
        ctx.python_stage("masks", "scanforge_server.handheld.segment_video", "masks", str(root))
        report = json.loads((stage / "report.json").read_text(encoding="utf-8"))
        validate_report(report)
        reports.append(report)
        stages.append(stage)
        runs.append(tap["id"])
    seed_frame = int(request["seed"]["frame_id"])
    component_of, duplicates = components_of(stages, seed_frame)
    frames_json = json.loads((root / "hh/frames.json").read_text(encoding="utf-8"))
    frames_by_id = {f["id"]: f for f in frames_json["frames"]}
    spaces = json.loads((root / "hh/spaces.json").read_text(encoding="utf-8"))
    rows_by_run = [{r["id"]: r for r in rep["frames"]} for rep in reports]
    ids = [r["id"] for r in reports[0]["frames"]]
    if any([r["id"] for r in rep["frames"]] != ids for rep in reports[1:]):
        raise ValueError("The tracker runs of the selected objects cover different frames")
    for sub in ("labels_track", "labels", "instances_track", "instances", "thumbs"):
        (staging / sub).mkdir(exist_ok=True)
    object_masks = {fid: [labels.load(st / f"labels_track/f_{fid:06d}.png") == labels.OBJECT for st in stages]
                    for fid in ids}
    rejected = identity_conflicts(object_masks, rows_by_run, component_of)
    conflict_frames = reject_tracklets(rows_by_run, rejected)
    del object_masks
    fused_rows = []
    for fid in ids:
        row = fuse_row([rows[fid] for rows in rows_by_run], runs)
        fused_track, inst_track = fuse_labels([labels.load(s / f"labels_track/f_{fid:06d}.png") for s in stages],
                                              component_of)
        if not reconstruction_usable(row):                 # as every unusable frame: no usable object pixels
            fused_track[fused_track == labels.OBJECT] = labels.UNCERTAIN
            inst_track[:] = 0
        labels.save(staging / f"labels_track/f_{fid:06d}.png", fused_track)
        labels.save_instances(staging / f"instances_track/f_{fid:06d}.png", inst_track)
        working = [s / f"labels/f_{fid:06d}.png" for s in stages]
        if all(p.is_file() for p in working):
            fused, inst = fuse_labels([labels.load(p) for p in working], component_of)
            if not reconstruction_usable(row):
                fused[fused == labels.OBJECT] = labels.UNCERTAIN
                inst[:] = 0
            labels.save(staging / f"labels/f_{fid:06d}.png", fused)
            labels.save_instances(staging / f"instances/f_{fid:06d}.png", inst)
            row["working_label_counts"] = labels.label_counts(fused)
        row["label_counts"] = labels.label_counts(fused_track)
        row["component_pixels"] = {str(c): int((inst_track == c).sum()) for c in sorted(set(component_of))}
        fused_rows.append(row)

    # Thumbnails and review images show the fused labels (the runs' own ones show one object each).
    review_index, seen = [], set()
    for rep_stage in stages:
        index = json.loads((rep_stage / "review/index.json").read_text(encoding="utf-8")) \
            if (rep_stage / "review/index.json").is_file() else []
        for entry in index:
            fid = int(entry.get("id", entry.get("frame_id", -1)))
            if fid in seen or fid not in frames_by_id:
                continue
            seen.add(fid)
            review_index.append((fid, entry.get("kind", "spread")))
    (root / "hh/review").mkdir(parents=True, exist_ok=True)
    entries = []
    for fid in ids:
        with Image.open(root / f"hh/track/f_{fid:06d}.jpg") as im:
            rgb = np.array(im.convert("RGB"))
        lab = labels.load(staging / f"labels_track/f_{fid:06d}.png")
        thumb = root / f"hh/seg/thumbs/f_{fid:06d}.jpg"
        thumb.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(labels.overlay(rgb, lab, max_side=256)).save(thumb, quality=82)
        shutil.copy2(thumb, staging / "thumbs" / thumb.name)
    for fid, kind in review_index:
        with Image.open(root / f"hh/track/f_{fid:06d}.jpg") as im:
            rgb = np.array(im.convert("RGB"))
        lab = labels.load(staging / f"labels_track/f_{fid:06d}.png")
        entries.append(write_review_image(root, rgb, lab, frames_by_id[fid], spaces, kind,
                                          request.get("camera_position", "back")))
    atomic_json(root / "hh/review/index.json", entries)
    (staging / "review").mkdir(exist_ok=True)
    shutil.copy2(root / "hh/review/index.json", staging / "review/index.json")
    for entry in entries:
        shutil.copy2(root / "hh/review" / entry["image"], staging / "review" / entry["image"])

    review_reasons = [f"selected object {k + 1} ({sid}): {reason}"
                      for k, (sid, rep) in enumerate(zip(runs, reports)) for reason in rep.get("review_reasons", [])]
    warnings = [f"selected object {k + 1} ({sid}): {w}"
                for k, (sid, rep) in enumerate(zip(runs, reports)) for w in rep.get("warnings", [])]
    if rejected:
        warnings.append(f"Two selected objects were followed onto the same object ({conflict_frames} tracked frames of "
                        "the trackers involved are not used): a tracker swapped identity.")
    for pair in duplicates:
        a, b = pair["runs"]
        warnings.append(f"Taps {runs[a]} and {runs[b]} selected the same object (seed masks overlap "
                        f"{pair['seed_iou']:.2f}); it is kept once.")
    resources = {"seconds": sum(float((r.get("resources") or {}).get("seconds", 0.0)) for r in reports),
                 "runs": [r.get("resources") for r in reports]}
    report = {"version": 1, "segmenter": "tracker", "status": "needs_review" if review_reasons else "ok",
              "review_reasons": review_reasons, "identity_config": reports[0]["identity_config"],
              "identity_calibration": reports[0].get("identity_calibration"),
              "model_revisions": reports[0].get("model_revisions"),
              "frames": fused_rows, "counts": dict(Counter(r["identity_status"] for r in fused_rows)),
              "warnings": warnings, "corrections": reports[0].get("corrections"), "resources": resources,
              "multi_target": {
                  "version": VERSION, "duplicate_iou": DUPLICATE_IOU, "seed_frame": seed_frame,
                  "selections": [{"id": sid, "component": c, "seed": seed,
                                  "status": rep.get("status"), "counts": rep.get("counts"),
                                  "tracking_frames": sum(reconstruction_usable(r) for r in rep["frames"])}
                                 for sid, c, seed, rep in zip(runs, component_of, seed_list, reports)],
                  "components": sorted(set(component_of)), "duplicates": duplicates,
                  "conflict_overlap": CONFLICT_OVERLAP,
                  "identity_conflicts": {runs[k]: sorted(map(str, v)) for k, v in rejected.items()},
                  "conflict_frames": conflict_frames}}
    validate_report(report)
    atomic_json(staging / "report.json", report)
    with (staging / "events.jsonl").open("w", encoding="utf-8") as stream:
        for sid, stage in zip(runs, stages):
            path = stage / "events.jsonl"
            if path.is_file():
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        stream.write(json.dumps({**json.loads(line), "selection": sid}, allow_nan=False) + "\n")
    for stage in stages:                                   # the fused tree is what is published
        shutil.rmtree(stage)
    return report
