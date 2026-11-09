"""Calibrated export scale, separate from back-end/internal provisional scale.

Calibration/withheld ids can be supplied in stage_config.scale as
calibration_frames / withheld_frames (or in frames.json as calibration_frames /
eval_frames). Otherwise a deterministic temporal 70/30 split is recorded. No GT
files are read. Withheld depth measures consistency, never surface accuracy.
``resolve_scale(job_dir, job)`` also applies a later manual edit; evidence/export
must use it because manual edits reset from evidence, not from this stage.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from scanforge_server.tools import Cancelled
from . import adapter, calibration, labels
from .poses.contract import colmap_points, read_selected, resolve_selected
from .provenance import atomic_json, mask_directory, tracked

MANUAL_SCALE_NOTE = "Scale set from one measured length; that doesn't validate the whole surface."


def _read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def manual_scale(value: dict) -> dict:
    factor = value.get("meters_per_unit")
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not np.isfinite(factor) or factor <= 0:
        raise ValueError("Manual meters_per_unit must be finite and positive")
    return dict(scale_source="manual", scale_status="metric", validation_status="manual_single_length",
                meters_per_unit=float(factor), uncalibrated_estimate=None,
                consistency={"status": "not_evaluated", "note": "Manual length is not surface validation."},
                note=MANUAL_SCALE_NOTE)


def resolve_scale(job_dir, job) -> dict:
    """Effective scale for downstream evidence/export, including post-stage manual edits."""
    result = _read(Path(job_dir) / "scale.json", {})
    if job.get("manual_scale") is not None:
        # Never carry automatic uncertainty/calibration claims into a manual measurement.
        result = {k: result[k] for k in ("component", "pose_revision", "object_frame") if k in result}
        result.update(manual_scale(job["manual_scale"]))
    return result


def _config(ctx):
    # Manual edits reset from evidence; including them here would invalidate dense
    # reconstruction on every viewer measurement. Downstream resolve_scale applies them.
    return {"scale": ctx.job.get("stage_config", {}).get("scale", {}),
            "calibration_sha256": calibration.fingerprint(), "algorithm": "depth-ratio-mad-v1"}


def _run_directory(root, selection, result):
    folder = root / "poses" / selection["backend"]
    return folder / result.revision if result.revision else folder


def _points(folder, result, component):
    """Prefer sparse observations, otherwise project the selected component's geometry."""
    for candidate in (folder / "colmap" / str(component), folder / "colmap" / f"component_{component}"):
        if (candidate / "points3D.txt").exists() or (candidate / "points3D.bin").exists():
            pts = colmap_points(candidate)
            return pts.xyz, pts.tracks
    geometry = result.component(component).geometry
    if not geometry:
        return np.empty((0, 3)), None
    if geometry["units"] != result.component_units(component):
        raise ValueError("Selected geometry units disagree with component pose units")
    path = (folder / geometry["file"]).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Component geometry must stay inside its pose run")
    if path.suffix.lower() == ".npy":
        points = np.load(path, allow_pickle=False)
    else:
        import trimesh
        points = trimesh.load(path, process=False).vertices
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    return points[np.isfinite(points).all(axis=1)], None


def _samples(ctx, result, component, points, tracks, *, sensor_only=False):
    """Frame -> Nx2 (model camera z, sensor z metres), masked and boundary-safe."""
    root = Path(ctx.job_dir)
    masks = mask_directory(root)
    mask_root = masks / "labels" if masks else root / "hh/labels"
    seg = _read(masks / "report.json" if masks else root / "hh/seg/report.json", {})
    statuses = {f["id"]: f for f in seg.get("frames", [])}
    cam = adapter.camera(root)
    observations = {}
    if tracks is not None:
        for i, track in enumerate(tracks):
            for fid, _, _ in track:
                observations.setdefault(fid, []).append(i)
    out = {}
    for pose in result.component_frames(component):
        if ctx.cancel.is_set():
            raise Cancelled()
        if "frames" in seg:
            status = statuses.get(pose.id, {})
            if status.get("identity_status") != "tracking" or status.get("excluded", False):
                continue
        depth = adapter.load_depth(root, pose.id)
        label_path = mask_root / f"f_{pose.id:06d}.png"
        if depth is None or not label_path.exists() or (len(points) == 0 and not sensor_only):
            continue
        lab = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
        if lab is None or lab.shape != (cam["height"], cam["width"]):
            continue
        z = np.asarray(depth["depth"], float)
        valid = np.asarray(depth["valid"], bool) & np.isfinite(z) & (z > 0)
        if "conf" in depth:
            valid &= depth["conf"] > 0
        h, w = z.shape
        K = np.asarray(depth["K"], float).reshape(3, 3)
        if sensor_only:
            # Metric back-ends already define metres. Only calibrate their sensor bias;
            # these samples MUST NOT be used as model-versus-depth consistency evidence.
            y, x = np.mgrid[1:h-1:2, 1:w-1:2]
            rays = np.column_stack([x.ravel(), y.ravel(), np.ones(x.size)]) @ np.linalg.inv(K).T
            X = rays * z[y.ravel(), x.ravel(), None]
        else:
            P = points[observations.get(pose.id, [])] if tracks is not None else points
            X = P @ pose.R.T + pose.t
        X = X[np.isfinite(X).all(axis=1) & (X[:, 2] > 1e-9)]
        if not len(X):
            continue
        uv = X @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        pixels = np.floor(uv + .5).astype(int)
        inside = (pixels[:, 0] >= 1) & (pixels[:, 0] < w-1) & (pixels[:, 1] >= 1) & (pixels[:, 1] < h-1)
        X, pixels = X[inside], pixels[inside]
        if not len(X):
            continue
        # One nearest model point per sensor pixel; never sample back-facing layers twice.
        order = np.argsort(X[:, 2], kind="stable")
        _, first = np.unique(pixels[order, 1]*w + pixels[order, 0], return_index=True)
        keep = order[first]
        X, pixels = X[keep], pixels[keep]
        xy = X @ np.asarray(cam["K"], float).reshape(3, 3).T
        xy = xy[:, :2] / xy[:, 2:]
        interior = labels.support_ok(lab, xy, max(2., 2.*cam["width"]/w))
        valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        safe_z = np.where(np.isfinite(z), z, 0).astype(np.float32)
        span = cv2.dilate(safe_z, np.ones((3, 3), np.uint8)) - cv2.erode(safe_z, np.ones((3, 3), np.uint8))
        valid &= span <= np.maximum(.01, .05*z)
        x, y = pixels.T
        good = interior & valid[y, x]
        if good.any():
            out[pose.id] = np.column_stack([X[good, 2], z[y[good], x[good]]])
    return out


def split_frames(ids, table, config):
    ids = sorted(set(ids))
    explicit = ("calibration_frames" in config or "withheld_frames" in config
                or "calibration_frames" in table or "eval_frames" in table)
    if explicit:
        train = config.get("calibration_frames", table.get("calibration_frames"))
        if train is None:
            train = sorted(set(ids)-set(config.get("withheld_frames", table.get("eval_frames", []))))
        test = config.get("withheld_frames", table.get("eval_frames", sorted(set(ids)-set(train))))
        if set(train) & set(test):
            raise ValueError("Calibration and withheld frames must be disjoint")
        return sorted(set(ids) & set(train)), sorted(set(ids) & set(test)), "explicit"
    n = min(len(ids)-1, max(1, int(.7*len(ids)))) if len(ids) > 1 else len(ids)
    return ids[:n], ids[n:], "temporal_70_30"


def fit_depth_scale(samples) -> dict | None:
    """Robust ratio fit. Uncertainty is MAD spread, not falsely independent SEM."""
    samples = np.asarray(samples, float).reshape(-1, 2)
    samples = samples[np.isfinite(samples).all(axis=1) & (samples > 0).all(axis=1)]
    if len(samples) < 6:
        return None
    ratios = samples[:, 1] / samples[:, 0]
    median = float(np.median(ratios))
    mad = float(np.median(np.abs(ratios-median)))
    inliers = np.abs(ratios-median) <= max(3*1.4826*mad, median*1e-6)
    return {"meters_per_unit": float(np.median(ratios[inliers])),
            "uncertainty": 1.4826*mad, "uncertainty_kind": "MAD_spread_meters_per_model_unit",
            "samples": len(samples), "inliers": int(inliers.sum())}


def _recording(ctx):
    ingest = _read(Path(ctx.job_dir) / "hh/ingest.json", {})
    rel = ingest.get("recording_root") or ctx.job.get("recording", {}).get("root")
    if not rel:
        return {}, {}
    root = Path(ctx.job_dir).resolve()
    path = (root / rel / "manifest.json").resolve()
    if not path.is_relative_to(root):
        raise ValueError("Recording must stay inside its job")
    manifest = _read(path, {})
    return manifest.get("device", {}), {**manifest.get("depth_format", {}), "mode": manifest.get("mode")}


def _correct(samples, device, fmt, table):
    """Require calibration coverage of every sample; never extrapolate a distance band."""
    corrected = samples.copy()
    entries, uncertainties = [], np.zeros(len(samples))
    covered = np.zeros(len(samples), bool)
    # Lookup once per band, not once per correlated pixel in a large component.
    for candidate in table["entries"].values():
        lo, hi = candidate["distance_band_m"]
        entry = calibration.lookup(device, fmt, (lo+hi)/2, table=table)
        if entry is not candidate:
            continue
        keep = (samples[:, 1] >= lo) & (samples[:, 1] < hi)
        if keep.any():
            corrected[keep, 1] = entry["bias"]["scale_factor"]*samples[keep, 1] + entry["bias"]["offset_m"]
            uncertainties[keep] = entry["uncertainty_m"]
            covered |= keep
            entries.append(entry)
    if not covered.all() or (corrected[:, 1] <= 0).any():
        return None, [], []
    return corrected, entries, uncertainties


def _stack(samples, ids):
    return np.concatenate([samples[i] for i in ids if i in samples]) if any(i in samples for i in ids) else np.empty((0, 2))


def _consistency(samples, factor, ids, *, corrected=False):
    out = {"status": "unavailable", "frames_used": ids, "samples": len(samples),
           "bias_corrected": corrected, "note": "Withheld-frame depth agreement is a consistency check, never surface accuracy."}
    if len(samples) and factor is not None:
        residual = factor*samples[:, 0] - samples[:, 1]
        out.update(status="evaluated", median_signed_m=float(np.median(residual)),
                   median_abs_m=float(np.median(np.abs(residual))),
                   p95_abs_m=float(np.percentile(np.abs(residual), 95)),
                   rms_m=float(np.sqrt(np.mean(residual**2))),
                   median_relative=float(np.median(np.abs(residual)/samples[:, 1])))
    return out


@tracked(inputs=["poses", "hh/frames.json", "hh/camera.json", "hh/depth", "hh/labels", "hh/seg/report.json",
                 "hh/masks", "hh/ingest.json", "bundle/**/manifest.json"],
         outputs=["scale.json"], config=_config)
def st_scale(ctx):
    root = Path(ctx.job_dir)
    selection = read_selected(root / "poses")
    result = resolve_selected(root / "poses")
    component = selection["component"]
    report = {"component": component, "pose_revision": result.revision,
              "object_frame": result.component(component).object_frame}
    if ctx.job.get("manual_scale") is not None:
        report.update(manual_scale(ctx.job["manual_scale"]))
    else:
        table = adapter.load_frame_table(root)
        points, tracks = _points(_run_directory(root, selection, result), result, component)
        samples = _samples(ctx, result, component, points, tracks)
        train, test, policy = split_frames([f.id for f in result.component_frames(component)], table,
                                         ctx.job.get("stage_config", {}).get("scale", {}))
        a, b = _stack(samples, train), _stack(samples, test)
        train_used, test_used = [i for i in train if i in samples], [i for i in test if i in samples]
        metric = result.component_units(component) == "m" and result.component_scale(component)["status"] == "metric"
        if metric:
            sensor_samples = _samples(ctx, result, component, points, tracks, sensor_only=True)
            a = _stack(sensor_samples, train)
            train_used = [i for i in train if i in sensor_samples]
        fit = fit_depth_scale(a)
        # A back-end's metre gauge is provisional until its sensor has calibration.
        estimate = fit if not metric else {"meters_per_unit": 1., "uncertainty": None, "samples": len(a)}
        device, fmt = _recording(ctx)
        calibration_table = calibration.load()
        calibrated, entries, uncertainty_m = _correct(a, device, fmt, calibration_table) if len(a) else (None, [], [])
        corrected_fit = fit_depth_scale(calibrated) if calibrated is not None else None
        source = "metric_depth" if metric else "similarity_fit" if fit else "none"
        report.update(scale_source=source, scale_status="unscaled",
                      validation_status="consistency_only" if estimate else "none",
                      uncalibrated_estimate=estimate, split={"policy": policy, "calibration_frames": train,
                                                          "withheld_frames": test},
                      calibration_frames_used=train_used,
                      note="No applicable measured device/format/distance calibration; the estimate is not applied.")
        factor = estimate["meters_per_unit"] if estimate else None
        if corrected_fit and estimate:
            factor = corrected_fit["meters_per_unit"]
            spread = corrected_fit["uncertainty"]
            inherited = float(np.median(np.asarray(uncertainty_m)/a[:, 0]))
            report.update(scale_status="metric", validation_status="calibrated", meters_per_unit=factor,
                          uncertainty=float(np.hypot(spread, inherited)), uncertainty_kind=corrected_fit["uncertainty_kind"],
                          uncalibrated_estimate=None, calibration={"entries": entries, "sha256": calibration.fingerprint()},
                          fit=corrected_fit,
                          note="Scale inherits E3 depth calibration. A global scale cannot remove local surface distortion.")
        check = b
        unavailable_reason = None
        if corrected_fit and estimate and len(b):
            check, _, _ = _correct(b, device, fmt, calibration_table)
            if check is None:
                check = np.empty((0, 2))
                unavailable_reason = "Withheld depths fall outside the calibration coverage; no extrapolation was used."
        report["consistency"] = _consistency(check, factor, test_used if len(check) else [],
                                              corrected=bool(corrected_fit and estimate))
        if unavailable_reason:
            report["consistency"]["unavailable_reason"] = unavailable_reason
        if not estimate:
            report["note"] = "Insufficient valid model/depth correspondences to estimate scale."
    atomic_json(root / "scale.json", report)
    ctx.update_job({"handheld": {**ctx.job.get("handheld", {}), "scale": report}})
    ctx.progress(1., "Scale measured" if report["scale_status"] == "metric" else "Scale remains uncalibrated")
