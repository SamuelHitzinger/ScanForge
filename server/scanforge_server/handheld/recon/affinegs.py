"""Masked AffineGS spatial depth rectification for the existing metric mesher.

Adapts equations 1, 3 and 9 of https://arxiv.org/abs/2611.07709, using measured
stereo instead of a Gaussian rendering to estimate the affine fields. This is not
the paper's Gaussian optimizer or its normal/gradient training losses. No upstream
code is vendored. Priors remain learned evidence, never measured stereo.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from ...tools import Cancelled
from .volume import DepthView

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
MODEL_REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
METHOD = "affinegs-masked-stereo-rectification-v1"


class PriorUnavailable(Exception):
    """A missing optional dependency or cached checkpoint, not an inference failure."""


def runtime_identity():
    """Local availability is a revision input: preparing the model permits a fresh run."""
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for package in ("torch", "transformers", "opencv-contrib-python"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    try:
        from huggingface_hub import try_to_load_from_cache

        ready = all(isinstance(try_to_load_from_cache(MODEL, name, revision=MODEL_REVISION), str)
                    for name in ("config.json", "preprocessor_config.json", "model.safetensors"))
    except ImportError:
        ready = False
    import torch

    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"model": MODEL, "revision": MODEL_REVISION, "cached": ready, "packages": versions, "device": device}


@dataclass(frozen=True)
class AffineGSConfig:
    enabled: bool = True
    max_views: int = 36
    radius: int = 24                 # pixels on the stereo crop; never room-scale 600 px
    min_anchors: int = 128
    min_gradients: int = 32
    max_validation_mm: float = 1.0
    consistency_mm: float = 1.0
    min_views: int = 3
    max_carve_m: float = 0.004
    max_outline_loss: float = 0.01
    max_sensor_loss_mm: float = 0.5
    local_files_only: bool = True    # prepare the pinned model explicitly; no downloads in a job

    def __post_init__(self):
        if self.max_views < 3 or self.min_views < 3 or self.radius < 2:
            raise ValueError("AffineGS requires >=3 views and radius >=2")
        if self.min_anchors < 16 or self.min_gradients < 8:
            raise ValueError("AffineGS needs enough independent metric anchors")
        values = (self.max_validation_mm, self.consistency_mm, self.max_carve_m,
                  self.max_outline_loss, self.max_sensor_loss_mm)
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError("AffineGS limits must be finite and positive")


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled()


class DepthAnythingPrior:
    """Lazy, pinned inference. RGB outside the eroded segment is already neutralized."""

    def __init__(self, *, local_files_only=True):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        opts = dict(revision=MODEL_REVISION, local_files_only=local_files_only)
        self.processor = AutoImageProcessor.from_pretrained(MODEL, **opts)
        self.model = AutoModelForDepthEstimation.from_pretrained(MODEL, **opts).eval().to(self.device)

    def __call__(self, rgb):
        torch = self.torch
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            disparity = self.model(**inputs).predicted_depth[:, None]
            disparity = torch.nn.functional.interpolate(disparity, size=rgb.shape[:2], mode="bicubic",
                                                        align_corners=False)[0, 0]
        return disparity.float().cpu().numpy()


def _fit(x, y):
    """Robust positive global depth alignment, fitted only on training anchors."""
    if len(x) < 16 or np.ptp(x) < 1e-9:
        return None
    A = np.column_stack([x, np.ones_like(x)])
    weight = np.ones_like(x)
    for _ in range(4):
        a, b = np.linalg.lstsq(A * np.sqrt(weight[:, None]), y * np.sqrt(weight), rcond=None)[0]
        residual = np.abs(a * x + b - y)
        delta = max(1e-6, 1.5 * float(np.median(residual)))
        weight = np.minimum(1.0, delta / np.maximum(residual, 1e-12))
    return (a, b) if np.isfinite([a, b]).all() and a > 0 else None


def _guided_sparse(guide, values, valid, domain, radius):
    """Normalized guided filter: invalid pixels contribute to no statistic.

    Called separately for each mask component, so hands, background, missing values
    and disconnected object pieces cannot seed either coefficient field.
    """
    def box(a):
        return cv2.boxFilter(np.asarray(a, np.float64), -1, (2 * radius + 1,) * 2,
                             normalize=False, borderType=cv2.BORDER_CONSTANT)

    weight = valid.astype(float)
    n = box(weight)
    denom = np.maximum(n, 1)
    I = np.where(domain, guide, 0)
    p = np.where(valid, values, 0)
    mean_i, mean_p = box(weight * I) / denom, box(p) / denom
    cov = box(I * p) / denom - mean_i * mean_p
    var = np.maximum(0, box(weight * I * I) / denom - mean_i * mean_i)
    a = cov / (var + 1e-4)
    b = mean_p - a * mean_i
    windows = (n >= 8) & domain
    count = np.maximum(box(windows.astype(float)), 1)
    result = box(np.where(windows, a, 0)) / count * I + box(np.where(windows, b, 0)) / count
    distance = ndimage.distance_transform_edt(~valid)
    return result, domain & (n >= 8) & (distance <= radius)


def rectify(disparity, anchor_depth, mask, config: AffineGSConfig):
    """Return metric predicted depth (zero = abstain) and held-out validation.

    Whole twice-radius blocks, not individual adjacent pixels, are reserved before gradients,
    filtering, normalization or realignment. A component without anchors abstains.
    """
    d, z, mask = np.asarray(disparity, float), np.asarray(anchor_depth, float), np.asarray(mask, bool)
    if d.shape != z.shape or mask.shape != z.shape or z.ndim != 2:
        raise ValueError("AffineGS disparity, anchors and mask must share a 2D grid")
    output = np.zeros(z.shape, np.float32)
    rows = []
    components, number = ndimage.label(mask)
    yy, xx = np.indices(z.shape)
    block = max(8, 2 * config.radius)
    holdout = ((xx // block + 3 * (yy // block)) % 5) == 0
    for component in range(1, number + 1):
        domain = (components == component) & np.isfinite(d)
        anchors = domain & np.isfinite(z) & (z > 0)
        train, test = anchors & ~holdout, anchors & holdout
        row = {"component": component, "training": int(train.sum()), "held_out": int(test.sum()), "used": False}
        rows.append(row)
        if train.sum() < config.min_anchors or test.sum() < 32:
            row["reason"] = "insufficient independent stereo anchors"
            continue
        # Normalize using training pixels alone to a positive, metric disparity range.
        low, high = np.percentile(d[train], [1, 99])
        if high - low <= 1e-9:
            row["reason"] = "constant monocular disparity"
            continue
        inv_lo, inv_hi = np.percentile(1 / z[train], [1, 99])
        if inv_hi - inv_lo < 1e-6:
            row["reason"] = "metric anchors have no depth variation"
            continue
        normalized = inv_lo + (np.where(domain, d, low) - low) / (high - low) * (inv_hi - inv_lo)
        domain &= normalized > 1e-6
        normalized = np.maximum(normalized, 1e-6)
        relative = 1 / normalized
        # Eq. 3: central differences only where all four neighbours are training anchors.
        gradient_ok = ndimage.binary_erosion(train, structure=ndimage.generate_binary_structure(2, 1))
        dz = np.gradient(np.where(train, z, 0))
        dd = np.gradient(normalized)
        nz = np.hypot(*dz)
        nd = np.hypot(*dd)
        gradient_ok &= domain & (nz > 1e-7) & (nd > 1e-8)
        row["gradient_anchors"] = int(gradient_ok.sum())
        if gradient_ok.sum() < config.min_gradients:
            row["reason"] = "insufficient contiguous stereo gradients"
            continue
        alpha = nd / np.maximum(normalized ** 2 * nz, 1e-12)
        lo, hi = np.percentile(alpha[gradient_ok], [5, 95])
        alpha = np.clip(alpha, max(lo, 1e-8), max(hi, 1e-8))
        beta = np.where(gradient_ok, relative - alpha * np.where(train, z, 0), 0)
        smooth_a, valid_a = _guided_sparse(normalized, alpha, gradient_ok, domain, config.radius)
        smooth_b, valid_b = _guided_sparse(normalized, beta, gradient_ok, domain, config.radius)
        smooth_a = np.clip(smooth_a, max(lo, 1e-8), max(hi, 1e-8))
        corrected = (relative - smooth_b) / smooth_a       # Eq. 9
        valid = valid_a & valid_b & np.isfinite(corrected) & (corrected > 0)
        fitting = train & valid
        testing = test & valid
        if fitting.sum() < config.min_anchors or testing.sum() < 32:
            row["reason"] = "too few validated predictions near stereo"
            continue
        aligned, global_fit = _fit(corrected[fitting], z[fitting]), _fit(relative[train], z[train])
        if aligned is None:
            row["reason"] = "ill-conditioned metric realignment"
            continue
        predicted = aligned[0] * corrected + aligned[1]
        local_error = float(np.median(np.abs(predicted[testing] - z[testing])) * 1000)
        global_error = (float(np.median(np.abs(global_fit[0] * relative[testing] + global_fit[1] - z[testing])) * 1000)
                        if global_fit is not None else None)
        p90 = float(np.percentile(np.abs(predicted[testing] - z[testing]), 90) * 1000)
        row.update(held_out_evaluated=int(testing.sum()), median_mm=local_error, p90_mm=p90,
                   global_median_mm=global_error)
        if (local_error > config.max_validation_mm or p90 > 2 * config.max_validation_mm
                or (global_error is not None and local_error > global_error * 1.1 + 0.1)):
            row["reason"] = "held-out stereo validation failed"
            continue
        # Certify the distance of interpolation too. A close held-out pixel cannot
        # authorize extrapolation deep into a textureless region. Every successive
        # four-pixel distance band needs enough held-out evidence and must pass.
        distance = ndimage.distance_transform_edt(~gradient_ok)
        distance_limit, bands = 0., []
        for start in range(0, config.radius, 4):
            samples = testing & (distance >= start) & (distance < start + 4)
            if samples.sum() < 32:
                break
            residual = np.abs(predicted[samples] - z[samples]) * 1000
            error, tail = float(np.median(residual)), float(np.percentile(residual, 90))
            global_residual = (np.abs(global_fit[0] * relative[samples] + global_fit[1] - z[samples]) * 1000
                               if global_fit is not None else None)
            passed = (error <= config.max_validation_mm and tail <= 2 * config.max_validation_mm
                      and (global_residual is None or error <= float(np.median(global_residual)) * 1.1 + .1))
            bands.append({"from_px": start, "samples": int(samples.sum()), "median_mm": error,
                          "p90_mm": tail, "passed": bool(passed)})
            if not passed:
                break
            distance_limit = float(distance[samples].max())
        row.update(validation_block_px=block, distance_bands=bands, validated_distance_px=distance_limit)
        if distance_limit <= 0:
            row["reason"] = "insufficient held-out evidence at prediction distances"
            continue
        valid &= distance <= distance_limit
        valid &= (predicted > 0) & np.isfinite(predicted)
        output[valid] = predicted[valid].astype(np.float32)
        row["used"] = True
    return output, {"used": bool((output > 0).any()), "components": rows}


def consistent_views(views: list[DepthView], config: AffineGSConfig, *, cancel=None):
    """Predicted surfaces must agree in >=3 distinct calibrated views; no in-place voting."""
    result = []
    for ref in views:
        check_cancel(cancel)
        y, x = np.indices(ref.depth.shape)
        z = ref.depth.ravel()
        rays = np.stack([x.ravel(), y.ravel(), np.ones(z.size)], axis=1) @ np.linalg.inv(ref.K).T
        points = (rays * z[:, None] - ref.T_CO[:3, 3]) @ ref.T_CO[:3, :3]
        valid = ref.surface.ravel() & np.isfinite(z) & (z > 0)
        votes = valid.astype(np.int16)
        centre = -ref.T_CO[:3, :3].T @ ref.T_CO[:3, 3]
        voting_centres = [centre]
        ids = {ref.id}
        for other in views:
            check_cancel(cancel)
            if other.id in ids:
                continue
            ids.add(other.id)
            other_centre = -other.T_CO[:3, :3].T @ other.T_CO[:3, 3]
            if any(np.linalg.norm(previous - other_centre) < 0.002 for previous in voting_centres):
                continue
            voting_centres.append(other_centre)
            p = points @ other.T_CO[:3, :3].T + other.T_CO[:3, 3]
            uv = p @ other.K.T
            uv = uv[:, :2] / np.maximum(p[:, 2:], 1e-8)
            h, w = other.depth.shape
            ok = valid & np.isfinite(uv).all(1) & (p[:, 2] > 0)
            uv = np.rint(np.where(np.isfinite(uv), uv, 0)).astype(np.int64)
            ok &= (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            u, v = uv[:, 0].clip(0, w - 1), uv[:, 1].clip(0, h - 1)
            measured = other.depth[v, u]
            ok &= other.surface[v, u] & (measured > 0) & np.isfinite(measured)
            ok &= np.abs(measured - p[:, 2]) <= config.consistency_mm / 1000
            votes += ok
        keep = valid.reshape(ref.depth.shape) & (votes.reshape(ref.depth.shape) >= config.min_views)
        result.append(DepthView(ref.id, ref.K, ref.T_CO, np.where(keep, ref.depth, 0), keep))
    return result


def build_priors(obs, stereo_views, config: AffineGSConfig, *, segment=1, centre=None, cancel=None, progress=None, predictor=None):
    """Infer masked crops on exactly each stereo view's calibrated integer-centre grid."""
    from .mvs import select_views

    chosen = set(select_views({v.id: v.T_CO for v in stereo_views}, config.max_views, centre=centre))
    selected = [v for v in stereo_views if v.id in chosen]
    results, rows = [], []
    for n, view in enumerate(selected):
        check_cancel(cancel)
        if progress:
            progress(n / max(1, len(selected)), f"AffineGS depth prior {n + 1}/{len(selected)}")
        # Don't load a network for views that cannot possibly be anchored.
        if ((view.depth > 0) & view.mask).sum() < config.min_anchors:
            rows.append({"id": view.id, "used": False, "reason": "insufficient stereo anchors"})
            continue
        image, K = obs.image(view.id)
        y, x = np.indices(view.depth.shape, dtype=np.float32)
        map_x = (x - view.K[0, 2]) * K[0, 0] / view.K[0, 0] + K[0, 2]
        map_y = (y - view.K[1, 2]) * K[1, 1] / view.K[1, 1] + K[1, 2]
        crop = cv2.remap(image, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR)
        labels = obs.labels(view.id, image.shape[1::-1])
        lab = cv2.remap(labels, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        mask = cv2.erode((view.mask & (lab == segment)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        crop[~mask] = 127
        if predictor is None:
            try:
                predictor = DepthAnythingPrior(local_files_only=config.local_files_only)
            except (ImportError, OSError) as exc:
                raise PriorUnavailable(f"{type(exc).__name__}: {exc}") from exc
        disparity = predictor(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        check_cancel(cancel)
        depth, row = rectify(disparity, view.depth, mask, config)
        rows.append({"id": view.id, **row})
        if row["used"]:
            results.append(DepthView(view.id, view.K, view.T_CO, depth, depth > 0))
    filtered = consistent_views(results, config, cancel=cancel)
    filtered = [v for v in filtered if v.surface.any()]
    return filtered, {"used": bool(filtered), "method": METHOD, "scope": "spatial rectification adapter, not Gaussian training",
                      "model": MODEL, "model_revision": MODEL_REVISION, "views": rows,
                      "consistent_views": len(filtered), "consistent_pixels": sum(int(v.surface.sum()) for v in filtered)}


def carve(prior_volume, baseline, stereo_volume, config: AffineGSConfig, *, stereo_min_views=3, smooth=0.8):
    """Bound learned carving by metric distance and preserve every stereo-constrained cell."""
    from . import volume as V

    candidate, confidence = V.carve_with(prior_volume, baseline, min_views=config.min_views)
    # A positive free-space vote far from a predicted surface cannot remove the hull.
    near = ndimage.maximum_filter(prior_volume.near >= config.min_views,
                                 size=2 * int(np.ceil(config.max_carve_m / prior_volume.voxel)) + 1)
    eligible = near & (confidence > 0)
    if stereo_volume is not None:
        protected = stereo_volume.count >= stereo_min_views
        # Preserve the entire Gaussian meshing filter footprint around stereo.
        radius = max(1, int(np.ceil(4 * smooth)) + 1)
        protected = ndimage.maximum_filter(protected, size=2 * radius + 1)
        eligible &= ~protected
    # Limit removal to a shell this many metres inside the accepted baseline.
    solid_distance = ndimage.distance_transform_edt(baseline < 0) * prior_volume.voxel
    eligible &= solid_distance <= config.max_carve_m
    radius = int(np.ceil(config.max_carve_m / prior_volume.voxel)) + 1
    thickness_bound = ndimage.maximum_filter(solid_distance, size=2 * radius + 1)
    # A slab thinner than twice the carve budget has no safe interior. Do not
    # let opposing learned surfaces remove it, even if its outlines are tiny.
    eligible &= thickness_bound > config.max_carve_m + prior_volume.voxel
    changed = eligible & (candidate > baseline + 1e-6)
    return np.where(changed, candidate, baseline).astype(np.float32), changed


def refine(obs, stereo_views, trusted_views, baseline, stereo_volume, lo, hi, voxel, config: AffineGSConfig,
           *, segment=1, smooth=0.8, stereo_min_views=3, cancel=None, progress=None, predictor=None):
    """Transactional proposal: failed checks return baseline and no learned support."""
    report = {"used": False, "method": METHOD, "scope": "spatial rectification adapter, not Gaussian training",
              "model": MODEL, "model_revision": MODEL_REVISION}
    if not config.enabled:
        return baseline, None, None, {**report, "reason": "disabled"}
    if stereo_volume is None or len(stereo_views) < config.min_views:
        return baseline, None, None, {**report, "reason": "no accepted metric stereo anchors"}
    check_cancel(cancel)
    report["runtime"] = runtime_identity()
    try:
        priors, details = build_priors(obs, stereo_views, config, segment=segment, cancel=cancel,
                                      centre=(np.asarray(lo) + np.asarray(hi)) / 2,
                                      progress=progress, predictor=predictor)
        report.update(details)
    except PriorUnavailable as exc:
        return baseline, None, None, {**report, "reason": f"depth prior unavailable: {type(exc).__name__}: {exc}"}
    return apply_priors(obs, priors, trusted_views, baseline, stereo_volume, lo, hi, voxel, config,
                        segment=segment, smooth=smooth, stereo_min_views=stereo_min_views,
                        cancel=cancel, report=report)


def apply_priors(obs, priors, trusted_views, baseline, stereo_volume, lo, hi, voxel, config: AffineGSConfig,
                 *, segment=1, smooth=0.8, stereo_min_views=3, cancel=None, report=None):
    """Shared production geometry path for validated priors and controlled ablations."""
    from . import verify, volume as V
    from .errors import NotReconstructable
    from .render import MeshRenderer

    report = dict(report or {})
    report["used"] = False
    if len(priors) < config.min_views:
        return baseline, None, None, {**report, "reason": "too few validated, consistent prior views"}
    bv, bf = V.extract_mesh(baseline, lo, voxel, smooth=smooth, keep_largest=False)
    renderer = MeshRenderer(bv, bf)
    bounded = []
    for view in priors:
        check_cancel(cancel)
        bound = renderer.depth(view.K, view.T_CO, view.depth.shape[::-1])
        keep = view.surface & (bound > 0) & (view.depth >= bound - voxel)
        keep &= view.depth <= bound + config.max_carve_m
        bounded.append(DepthView(view.id, view.K, view.T_CO, np.where(keep, view.depth, 0), keep))
    check_cancel(cancel)
    volume = V.integrate(bounded, lo, hi, voxel=voxel, truncation=stereo_volume.truncation,
                         behind=voxel, near_band=max(voxel * 1.5, 0.0008), cancel=cancel)
    candidate, changed = carve(volume, baseline, stereo_volume, config, stereo_min_views=stereo_min_views, smooth=smooth)
    if not changed.any():
        return baseline, None, None, {**report, "reason": "no eligible learned carve beyond stereo"}
    check_cancel(cancel)
    try:
        av, af = V.extract_mesh(candidate, lo, voxel, smooth=smooth, keep_largest=False)
        before_topology, after_topology = topology(bv, bf), topology(av, af)
        report["topology"] = {"before": before_topology, "after": after_topology}
        if before_topology != after_topology:
            return baseline, None, None, {**report, "reason": "learned carve changes surface topology"}
        predicted_surface = learned_vertices(volume, changed, av, smooth=smooth)
        if not predicted_surface.any():
            return baseline, None, None, {**report, "reason": "no supported change to the extracted surface"}
        report["learned_vertices_before_trim"] = int(predicted_surface.sum())
        before = verify.outline_scores(bv, bf, trusted_views, segment)
        after = verify.outline_scores(av, af, trusted_views, segment)
        losses = np.array([s["iou"] - after[i]["iou"] for i, s in before.items()])
        p90 = float(np.percentile(losses, 90)) if len(losses) and np.isfinite(losses).all() else 1.0
        median_loss = float(np.median(losses)) if len(losses) and np.isfinite(losses).all() else 1.0
        report["outline"] = {"median_loss": median_loss, "paired_loss_p90": p90}
        if max(median_loss, p90) > config.max_outline_loss:
            return baseline, None, None, {**report, "reason": "learned carve contradicts outlines"}
        check_cancel(cancel)
        poses = {v.id: v.T_CO for v in trusted_views}
        sensor_before = verify.sensor_agreement(obs, bv, bf, poses, segment)["median_abs_mm"]
        sensor_after = verify.sensor_agreement(obs, av, af, poses, segment)["median_abs_mm"]
        report["sensor"] = {"before_mm": sensor_before, "after_mm": sensor_after}
        if sensor_before is not None and (sensor_after is None or not np.isfinite(sensor_after)
                                                       or sensor_after > sensor_before + config.max_sensor_loss_mm):
            return baseline, None, None, {**report, "reason": "learned carve worsens sensor agreement"}
    except NotReconstructable as exc:
        return baseline, None, None, {**report, "reason": str(exc)}
    check_cancel(cancel)
    return candidate, volume, changed, {**report, "used": True, "changed_voxels": int(changed.sum())}


def topology(vertices, faces):
    """Inspect all components before the production mesher selects its largest."""
    import trimesh

    mesh = trimesh.Trimesh(vertices, faces, process=False)
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(faces))
    return {"components": int(len(np.unique(labels))), "euler": int(mesh.euler_number)}


def learned_vertices(prior_volume, changed, vertices, *, smooth=0.8):
    """Mark every surface possibly influenced by the learned field, including its blur.

    Class 4 denotes inferred geometry, not a proximity measurement. In particular,
    the carve limit or blending must not relabel predicted shape as silhouette.
    """
    index = np.rint((vertices - prior_volume.origin) / prior_volume.voxel).astype(int)
    index = np.clip(index, 0, np.array(changed.shape) - 1)
    changed_band = ndimage.maximum_filter(changed, size=2 * (int(np.ceil(4 * smooth)) + 1) + 1)
    return changed_band[tuple(index.T)]
