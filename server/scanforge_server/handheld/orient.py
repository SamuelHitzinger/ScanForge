"""Object-frame up from registered upright evidence, or an explicit manual correction.

``resolve_orientation(job_dir, job)`` is the downstream API: it applies edits even
when the orient stage is skipped (the API resets from export). ``up`` always names
the model frame. Missing evidence requests manual orientation, without inventing
a default up direction from the scene/background.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .adapter import camera, gravity_in_camera, load_frame_table
from .poses.contract import read_selected, resolve_selected
from .provenance import atomic_json, tracked


def _unit(value):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-9:
        raise ValueError("Up must be a finite, nonzero three-vector")
    return vector / np.linalg.norm(vector)


def _read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def resolve_orientation(job_dir, job) -> dict:
    """Return effective orientation, converting output-frame overrides back to model."""
    root = Path(job_dir)
    existing = _read(root / "orient.json", {})
    override = job.get("orient_override")
    if override is None:
        return existing
    if override.get("up_model") is not None:
        up = _unit(override["up_model"])
    elif existing.get("source") == "manual" and existing.get("input_override") == override:
        # Preserve the original model direction after the output transform has changed.
        up = _unit(existing["up"])
    else:
        output_up = _unit(override.get("up"))
        report = _read(root / "output/report.json", {})
        try:
            matrix = np.asarray(report["transform_model_to_output"], dtype=float).reshape(4, 4)
            if not np.isfinite(matrix).all():
                raise ValueError("Non-finite output transform")
            up = _unit(np.linalg.solve(matrix[:3, :3], output_up))
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            raise ValueError("Manual output-frame orientation needs a valid report transform") from exc
    result = {k: existing[k] for k in ("component", "pose_revision", "object_frame") if k in existing}
    result.update(up=up.tolist(), source="manual", frames_used=[], spread_deg=None,
                  status="ok", input_override=override)
    return result


def robust_up(vectors):
    """Median-seeded angular rejection then a unit-vector mean; spread is RMS degrees."""
    vectors = np.asarray(vectors, dtype=float)
    centre = np.median(vectors, axis=0)
    if np.linalg.norm(centre) < .1:
        return None, np.zeros(len(vectors), bool), None
    centre = _unit(centre)
    angles = np.degrees(np.arccos(np.clip(vectors @ centre, -1, 1)))
    med = np.median(angles)
    mad = np.median(np.abs(angles-med))
    keep = angles <= min(30., max(2., med+3*1.4826*mad))
    if keep.sum() <= len(vectors)/2 and len(vectors) > 1:
        return None, keep, None
    up = _unit(vectors[keep].mean(axis=0))
    spread = float(np.sqrt(np.mean(np.degrees(np.arccos(np.clip(vectors[keep] @ up, -1, 1)))**2)))
    return up, keep, spread


@tracked(inputs=["poses", "hh/frames.json", "hh/camera.json"], outputs=["orient.json"],
         # Overrides reset from export; resolve_orientation handles them there.
         config={"algorithm": "upright-gravity-v1"})
def st_orient(ctx):
    root = Path(ctx.job_dir)
    selection = read_selected(root / "poses")
    result = resolve_selected(root / "poses")
    component = selection["component"]
    report = dict(component=component, pose_revision=result.revision,
                  object_frame=result.component(component).object_frame)
    if ctx.job.get("orient_override") is not None:
        report = {**resolve_orientation(root, ctx.job), **report}
        # Persist a model-frame override, so future exports cannot reinterpret a viewer vector.
        ctx.update_job({"orient_override": {**ctx.job["orient_override"], "up_model": report["up"]}})
    else:
        frames = {f["id"]: f for f in load_frame_table(root)["frames"]}
        position = camera(root).get("camera_position")
        vectors, ids = [], []
        candidates = result.component_frames(component)
        if result.component(component).diagnostics.get("route") == "bundlesdf":
            # BundleSDF adds keyframes on motion, so the static upright phase rarely has a
            # globally refined pose. Its online tracking poses (provisional, same gauge) are
            # enough for a gravity direction; they never become valid poses.
            candidates = candidates + [f for f in result.frames if not f.valid and f.component == component
                                       and f.T_CO is not None
                                       and f.diagnostics.get("reason") == "tracking_pose_provisional"]
            report["upright_pose_source"] = "refined_and_provisional_tracking"
        for pose in candidates:
            frame = frames.get(pose.id, {})
            if frame.get("phase") != "upright" or position not in ("front", "back"):
                continue
            gravity = gravity_in_camera(frame, position)
            if gravity is None or not np.isfinite(gravity).all() or np.linalg.norm(gravity) < 1e-9:
                continue
            vectors.append(_unit(pose.R.T @ (-gravity)))
            ids.append(pose.id)
        up, keep, spread = robust_up(vectors) if vectors else (None, [], None)
        report.update(up=None if up is None else up.tolist(), source="none" if up is None else "upright_frames",
                      frames_used=[i for i, valid in zip(ids, keep) if valid] if up is not None else [],
                      spread_deg=spread, status="needs_manual" if up is None else "ok")
        if up is None:
            warning = "The selected component has no reliable registered upright evidence. Please set its orientation manually."
            report["warning"] = warning
            if warning not in ctx.warnings:
                ctx.warnings.append(warning)
    atomic_json(root / "orient.json", report)
    ctx.update_job({"handheld": {**ctx.job.get("handheld", {}), "orientation": report}})
    ctx.progress(1., "Up direction found" if report["status"] == "ok" else "Manual orientation needed")
