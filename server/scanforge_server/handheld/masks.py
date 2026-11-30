"""Stage 2 entry point, review corrections, coordinate mapping and mask publication.

Consumers resolve ``provenance.mask_directory(job_dir)`` and read report.json plus
labels/f_XXXXXX.png (working pose frames) or labels_track/ (all tracking frames).
``reconstruction_usable`` is the sole identity gate: appearance is not pose validity.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np
from PIL import Image

from . import labels
from .identity import config_with
from .provenance import atomic_json, declare, mask_directory, tracked

MODEL_REVISIONS = {
    "facebook/sam2.1-hiera-large": "665f8e2ad61cf5f53d65644ff27c8ee525124610",
    "IDEA-Research/grounding-dino-base": "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
    "facebook/dinov2-small": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
}
STATUSES = frozenset(
    ("tracking", "uncertain", "lost", "reacquire_pending", "needs_review")
)
# "identity": segment_video.run_masks (appearance-gated sessions); "tracker": track_video.run_tracker.
SEGMENTERS = ("identity", "tracker")


def reconstruction_usable(report_frame) -> bool:
    return (
        isinstance(report_frame, dict)
        and report_frame.get("identity_status") == "tracking"
        and not report_frame.get("excluded", False)
    )


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def corrections_for(review, previous_report=None):
    """Resolve rejected tracklets against the revision actually shown to the reviewer.

    IDs are frozen before rerunning; a changed segmentation cannot relabel its way past
    a rejection. These frames are blocked BEFORE any video or appearance memory update.
    """
    review = review or {}
    if review.get("space", "native_norm") != "native_norm":
        raise ValueError("Review corrections must name native_norm space")
    rejected = {str(v) for v in review.get("rejected_candidates", [])}
    previous_report = previous_report or {}
    resolved = {
        str(k): list(v)
        for k, v in previous_report.get("corrections", {})
        .get("rejected_tracklets", {})
        .items()
        if str(k) in rejected
    }
    for frame in previous_report.get("frames", []):
        key = str(frame.get("tracklet_id"))
        if key in rejected:
            resolved.setdefault(key, []).append(int(frame["id"]))
    resolved = {key: sorted(set(value)) for key, value in resolved.items()}
    blocked = {fid for value in resolved.values() for fid in value}
    return {
        "points": review.get("points", {}),
        "seed": review.get("seed"),
        "rejected_candidates": list(review.get("rejected_candidates", [])),
        "rejected_frame_ids": sorted(blocked),
        "rejected_tracklets": resolved,
        "excluded_intervals": review.get("excluded_intervals", []),
    }


def excluded(frame_id, corrections):
    return frame_id in corrections.get("rejected_frame_ids", []) or any(
        int(x["from_id"]) <= frame_id <= int(x["to_id"])
        for x in corrections.get("excluded_intervals", [])
    )


def apply_review_corrections(report_frame, label_map, corrections):
    row, lab = dict(report_frame), labels.check(label_map).copy()
    rejected = str(row.get("tracklet_id")) in {
        str(t) for t in corrections.get("rejected_candidates", [])
    }
    if rejected or excluded(row["id"], corrections):
        row.update(
            identity_status="lost",
            tracklet_id=None,
            excluded=True,
            correction="excluded_by_review",
        )
    if not reconstruction_usable(row):
        lab[lab == labels.OBJECT] = labels.UNCERTAIN
    row["label_counts"] = labels.label_counts(lab)
    return row, lab


def native_to_tracking(xy_norm, frame_id, spaces, track_size, *, job_dir=None):
    """Map native normalised pixel centres, never silently approximate a nonlinear warp.

    Accepts a per-frame ``native_to_tracking`` 3x3 matrix (native pixel coordinates),
    or ``forward_map`` NPZ with x/y arrays and optional valid, or an explicit
    ``rectified: true``/``identity: true`` scale-only chain. Adapter implementations
    use the shared ``adapter.CoordinateSpaces.convert`` contract when present.
    Unavailable points are returned as NaN and rejected by the prompt consumer.
    """
    xy = np.asarray(xy_norm, np.float64).reshape(-1, 2)
    if not np.isfinite(xy).all() or ((xy < 0) | (xy > 1)).any():
        raise ValueError("native_norm points must be finite and between 0 and 1")
    if "lens" in spaces and "chain" in spaces:
        from .adapter import CoordinateSpaces

        return CoordinateSpaces(spaces).convert(xy, "native_norm", "tracking", frame_id)
    frame_spaces = spaces.get("frames", {})
    if isinstance(frame_spaces, list):
        entry = next((v for v in frame_spaces if int(v["id"]) == frame_id), {})
    else:
        entry = frame_spaces.get(str(frame_id), {})
    spec = {**spaces, **entry}
    native_spec = spec.get("native", {})
    native = spec.get(
        "native_size",
        native_spec.get("size") if isinstance(native_spec, dict) else native_spec,
    )
    if native is None:
        raise ValueError(
            "hh/spaces.json must declare native_size for review/seed mapping"
        )
    px = xy * np.asarray(native) - 0.5
    matrix = spec.get("native_to_tracking")
    if matrix is not None:
        q = np.c_[px, np.ones(len(px))] @ np.asarray(matrix).reshape(3, 3).T
        out = q[:, :2] / q[:, 2:3]
    elif spec.get("forward_map"):
        path = (Path(job_dir) / spec["forward_map"]).resolve()
        if not path.is_relative_to(Path(job_dir).resolve()):
            raise ValueError("Coordinate maps must stay inside the job")
        with np.load(path) as maps:
            x, y = px[:, 0].astype(np.float32), px[:, 1].astype(np.float32)
            out = np.c_[
                cv2.remap(
                    maps["x"].astype(np.float32),
                    x[:, None],
                    y[:, None],
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=float("nan"),
                ).ravel(),
                cv2.remap(
                    maps["y"].astype(np.float32),
                    x[:, None],
                    y[:, None],
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=float("nan"),
                ).ravel(),
            ]
            if "valid" in maps:
                valid = cv2.remap(
                    maps["valid"].astype(np.uint8),
                    x[:, None],
                    y[:, None],
                    cv2.INTER_NEAREST,
                ).ravel()
                out[~valid.astype(bool)] = np.nan
    elif spec.get("identity") is True or spec.get("rectified") is True:
        out = xy * np.asarray(track_size) - 0.5
    else:
        raise ValueError(
            "Native-to-tracking map is unavailable; cannot safely apply a tap"
        )
    w, h = track_size
    available = (
        np.isfinite(out).all(axis=1)
        & (out[:, 0] >= -0.5)
        & (out[:, 0] <= w - 0.5)
        & (out[:, 1] >= -0.5)
        & (out[:, 1] <= h - 0.5)
    )
    out[~available] = np.nan
    return out


def rotate_cw(frame, camera_position="back"):
    if "rotate_cw" in frame:
        value = int(frame["rotate_cw"])
        if value not in (0, 90, 180, 270):
            raise ValueError("rotate_cw must be a right angle")
        return value
    from .bundle import R_CAM_FROM_DEVICE

    gravity = frame.get("gravity_dev", frame.get("gravity"))
    if gravity is None:
        return 0
    g = np.asarray(R_CAM_FROM_DEVICE[camera_position]) @ np.asarray(gravity)
    # Clockwise display rotation maps native gravity to display +y.
    return min(
        (0, 90, 180, 270),
        key=lambda d: abs(
            np.arctan2(
                np.sin(np.arctan2(g[1], g[0]) + np.deg2rad(d) - np.pi / 2),
                np.cos(np.arctan2(g[1], g[0]) + np.deg2rad(d) - np.pi / 2),
            )
        ),
    )


def write_review_image(
    job_dir,
    image,
    label_map,
    frame,
    spaces,
    kind,
    camera_position="back",
    *,
    output_dir=None,
):
    """Review image is in native coordinates; the UI only needs to undo rotate_cw.

    Pull from rectified tracking data through the forward native map. No inverse LUT
    is guessed. Unavailable native pixels are black and cannot seed a prediction.
    """
    job_dir = Path(job_dir)
    rgb = np.asarray(image, np.uint8)
    h, w = rgb.shape[:2]
    native_spec = spaces.get("native", {})
    native = spaces.get(
        "native_size",
        (
            native_spec.get("size", [w, h])
            if isinstance(native_spec, dict)
            else native_spec
        ),
    )
    scale = min(1.0, 768 / max(native))
    nw, nh = max(1, round(native[0] * scale)), max(1, round(native[1] * scale))
    yy, xx = np.indices((nh, nw))
    norm = np.c_[(xx.ravel() + 0.5) / nw, (yy.ravel() + 0.5) / nh]
    q = (
        native_to_tracking(norm, frame["id"], spaces, (w, h), job_dir=job_dir)
        .reshape(nh, nw, 2)
        .astype(np.float32)
    )
    q[~np.isfinite(q)] = -100
    painted = labels.overlay(rgb, label_map)
    native_rgb = cv2.remap(
        painted, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    directory = Path(output_dir) if output_dir is not None else job_dir / "hh/review"
    path = directory / f"f_{frame['id']:06d}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(native_rgb).save(path, quality=88)
    return {
        "id": frame["id"],
        "image": path.name,
        "rotate_cw": rotate_cw(frame, camera_position),
        "kind": kind,
        "space": "native_norm",
    }


def regenerate_review_assets(job_dir, staging, geometry_frames):
    """Build candidate-only assets from corrected labels, including new geometry flags.

    Never write hh/review or hh/seg: those are pass-1 stage outputs. Map the
    native review pixels through the same forward map as write_review_image.
    """
    root, staging = Path(job_dir), Path(staging)
    spaces = read_json(root / "hh/spaces.json")
    table = {f["id"]: f for f in read_json(root / "hh/frames.json")["frames"]}
    index = {f["id"]: f for f in read_json(staging / "review/index.json", [])}
    for frame in geometry_frames:
        if (
            frame.get("large_change")
            or frame.get("flags")
            or frame.get("changed_fraction", 0) > 0
        ):
            index.setdefault(frame["id"], {"id": frame["id"], "kind": "geometry"})
    camera = read_json(root / "hh/mask_request.json", {}).get("camera_position", "back")
    for folder in ("review", "thumbs"):
        (staging / folder).mkdir(exist_ok=True)
    result = []
    for row in read_json(staging / "report.json")["frames"]:
        fid = row["id"]
        name = f"f_{fid:06d}"
        path = staging / "labels_track" / (name + ".png")
        if not path.exists():
            path = staging / "labels" / (name + ".png")
        lab = labels.load(path)
        with Image.open(root / "hh/track" / (name + ".jpg")) as image:
            rgb = np.array(image.convert("RGB"))
        Image.fromarray(labels.overlay(rgb, lab, max_side=256)).save(
            staging / "thumbs" / (name + ".jpg"), quality=82
        )
        if fid not in index:
            continue
        entry = write_review_image(
            root,
            rgb,
            lab,
            table[fid],
            spaces,
            index[fid].get("kind", "geometry"),
            camera,
            output_dir=staging / "review",
        )
        result.append({**index[fid], **entry})
    missing = set(index) - {f["id"] for f in result}
    if missing:
        raise ValueError(
            f"No corrected review labels for flagged frames: {sorted(missing)}"
        )
    atomic_json(staging / "review/index.json", sorted(result, key=lambda f: f["id"]))


def validate_report(report):
    if report.get("status") not in ("ok", "needs_review") or not isinstance(
        report.get("identity_config"), dict
    ):
        raise ValueError("Invalid mask report header")
    seen = set()
    for frame in report["frames"]:
        if frame["id"] in seen or frame["identity_status"] not in STATUSES:
            raise ValueError("Invalid or duplicate mask frame")
        seen.add(frame["id"])
        if reconstruction_usable(frame) and frame.get("tracklet_id") is None:
            raise ValueError("A tracking frame must have a tracklet_id")
        if not reconstruction_usable(frame) and frame["label_counts"]["object"]:
            raise ValueError("Unassigned frame contains usable OBJECT labels")
    if report["counts"] != dict(
        Counter(f["identity_status"] for f in report["frames"])
    ):
        raise ValueError("Mask report counts disagree with frames")


def stage_config(ctx):
    config = {
        "identity": config_with(ctx.job.get("hh_identity_config")),
        "prompt": ctx.job.get("prompt"),
        "cache_dir": ctx.job.get("cache_dir"),
    }
    # A gates identity-freeze certificate, verified by segmentation against the running
    # config (identity.calibration_status); the config's own label certifies nothing.
    if ctx.job.get("hh_identity_certificate"):
        config["identity_certificate"] = ctx.job["hh_identity_certificate"]
    # Segmenter of the job (docs/SEGMENTATION-TRACKER.md). Only jobs that carry the field get
    # these keys: a stored job without it keeps the identity driver AND its provenance config.
    if ctx.job.get("segmenter"):
        if ctx.job["segmenter"] not in SEGMENTERS:
            raise ValueError(f"Unknown segmenter {ctx.job['segmenter']!r}")
        config["segmenter"] = ctx.job["segmenter"]
        if ctx.job["segmenter"] == "tracker":
            from .track_video import tracker_config

            config["tracker"] = tracker_config(ctx.job.get("hh_tracker_config"))
    # Several tapped objects (docs/SCAN-MODES.md, milestone 2): only such jobs carry the key, so a single-tap job
    # keeps its provenance config.
    from .multi_target import VERSION as MULTI_VERSION, selections

    taps = selections(ctx.job)
    if taps is not None:
        config["selections"] = {"fusion": MULTI_VERSION, "taps": taps}
    # Static-world modes (Surface, Scene; SCAN-MODES.md milestones 3 and 7): only such jobs carry the key.
    from . import static_world

    static = static_world.accepted(ctx.job)
    if static is not None:
        config["static_world"] = static_world.config(static)
    # Output-only lassos round part of the object (milestone 3): tracking is unchanged, the regions are carried.
    from . import output_region

    lassos = output_region.requested(ctx.job)
    if lassos is not None:
        config["output_regions"] = output_region.config(lassos)
    return config


@tracked(
    inputs=[
        "hh/frames.json",
        "hh/camera.json",
        "hh/spaces.json",
        "hh/track",
        "hh/depth",
        "images",
        "hh/segmentation_corrections.json",
        "hh/review_clicks.json",
        "bundle",
    ],
    outputs=["hh/review/index.json", "hh/review", "hh/seg/thumbs"],
    config=stage_config,
    model_revisions=MODEL_REVISIONS,
    # The segmenters run in a `python -m` subprocess (ctx.python_stage below).
    code={
        "modules": [
            "scanforge_server.handheld.segment_video",
            "scanforge_server.handheld.track_video",
            "scanforge_server.handheld.joint_track",
            "scanforge_server.handheld.scene_people",
        ]
    },
)
def st_masks(ctx):
    root = Path(ctx.job_dir)
    review = read_json(
        root / "hh/segmentation_corrections.json",
        read_json(root / "hh/review_clicks.json", {}),
    )
    previous = mask_directory(root)
    # Rejections name the revision the UI showed; resolve its immutable report even if
    # another revision is currently selected after an interrupted rerun.
    shown = review.get("mask_revision", review.get("image_revision"))
    if shown:
        import re

        if not re.fullmatch("[0-9a-f]{16}", shown):
            raise ValueError("Invalid review image revision")
        p = root / "hh/masks" / shown
        if p.is_dir():
            previous = p
    if previous and review.get("rejected_candidates"):
        declare(ctx, inputs=[(previous / "report.json").relative_to(root).as_posix()])
    correction = corrections_for(
        review, read_json(previous / "report.json", {}) if previous else {}
    )
    if any(
        str(key) not in correction["rejected_tracklets"]
        for key in correction["rejected_candidates"]
    ):
        raise ValueError(
            "Rejected candidate revision is unavailable; reopen the current review"
        )
    from .bundle import Bundle, find_root

    bundle = Bundle.load(find_root(root / "bundle"))
    seed = correction["seed"] or bundle.seed
    if not seed:
        raise ValueError("Handheld masks require a recorded seed tap")
    request = {
        **stage_config(ctx),
        "seed": seed,
        "corrections": correction,
        "prompt": ctx.job.get("prompt") or seed.get("prompt") or "",
        "model_revisions": MODEL_REVISIONS,
        "camera_position": bundle.manifest.get("orientation", {}).get(
            "camera_position", "back"
        ),
    }
    from . import multi_target, static_world

    taps = multi_target.selections(ctx.job)
    static = static_world.accepted(ctx.job)
    if static is not None and (correction["seed"] or review.get("points") or review.get("rejected_candidates")
                               or review.get("rejected_frame_ids") or review.get("excluded_intervals")):
        raise ValueError("Review corrections of a static-world scan (surface, scene) are not supported yet")
    if taps is not None and (correction["seed"] or review.get("points") or review.get("rejected_candidates")
                             or review.get("rejected_frame_ids") or review.get("excluded_intervals")):
        raise ValueError("Review corrections of a scan with several tapped objects are not supported yet")
    (root / "hh").mkdir(exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="mask_work_", dir=root / "hh"))
    request["staging"] = staging.relative_to(root).as_posix()
    try:
        if static is not None:
            static_world.segment(ctx, root, request, static, staging)
        elif taps is None:
            atomic_json(root / "hh/mask_request.json", request)
            ctx.python_stage(
                "masks", "scanforge_server.handheld.segment_video", "masks", str(root)
            )
        else:
            multi_target.segment(ctx, root, request, taps, staging)
        from . import output_region

        lassos = output_region.requested(ctx.job)
        if lassos is not None:
            output_region.annotate(staging, root, lassos)
        report = read_json(staging / "report.json")
        validate_report(report)
        ctx.provenance.publish_masks(staging)
        for warning in report.get("warnings", []):
            if warning not in ctx.warnings:
                ctx.warnings.append(warning)
    finally:
        if staging.resolve().parent != (root / "hh").resolve():
            raise ValueError("Refusing to clean a staging directory outside hh")
        shutil.rmtree(staging)
