"""Metric scale and orientation for a COLMAP reconstruction.

* ArUco scale sheet: detect markers in every registered image, triangulate each marker corner
  from >=3 views, keep corners with low reprojection error, and compare ALL corner-to-corner
  distances (within and across markers, 40-200 mm baselines) to the printed layout.
* ARKit (native app uploads): robust similarity between COLMAP and ARKit camera centres.
* Up direction: the table is the dominant plane in the unmasked sparse cloud.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from .. import scalesheet
from .colmap_model import Model, triangulate


# ----------------------------------------------------------------------------- similarity

def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity dst ~ s * R @ src + t. Returns (s, R, t)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s)
    t = mu_d - s * R @ mu_s
    return s, R, t


def robust_similarity(src: np.ndarray, dst: np.ndarray, iters: int = 400, seed: int = 0):
    """RANSAC + refit. Threshold adapts to the destination spread (5% of its RMS radius)."""
    rng = np.random.default_rng(seed)
    n = len(src)
    if n < 3:
        return None
    radius = np.sqrt(((dst - dst.mean(0)) ** 2).sum(1).mean())
    thresh = 0.05 * radius
    best = None
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        try:
            s, R, t = umeyama(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        err = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
        inl = err < thresh
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 3:
        return None
    s, R, t = umeyama(src[best], dst[best])
    err = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
    return {"scale": s, "R": R, "t": t, "inliers": int(best.sum()), "n": n,
            "rms_m": float(np.sqrt((err[best] ** 2).mean())), "radius_m": float(radius)}


# ----------------------------------------------------------------------------- ArUco

def detect_markers(image_path: Path):
    import cv2
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {}
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, scalesheet.DICTIONARY))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(img)
    out = {}
    if ids is not None:
        for c, i in zip(corners, ids.flatten()):
            if int(i) in scalesheet.MARKER_ORIGINS_MM:
                out[int(i)] = c.reshape(4, 2).astype(float)
    return out


def aruco_scale(model: Model, images_dir: Path, sheet_factor: float = 1.0, progress=None) -> dict | None:
    """Returns {'meters_per_unit', 'rel_uncertainty', ...} or None if the sheet wasn't usable.
    `sheet_factor` = measured length of the printed 100 mm line / 100 (printer scaling)."""
    obs: dict[tuple[int, int], list] = {}
    images = list(model.images.values())
    for k, im in enumerate(images):
        for mid, corners in detect_markers(images_dir / im.name).items():
            for ci in range(4):
                obs.setdefault((mid, ci), []).append((im, model.cameras[im.camera_id], corners[ci]))
        if progress:
            progress((k + 1) / len(images), f"Looking for the scale sheet {k + 1}/{len(images)}")
    corners3d = {}
    for key, views in obs.items():
        if len(views) < 3:
            continue
        X = triangulate(views)
        if X is None:
            continue
        errs = []
        for im, cam, px in views:
            proj, z = model.project(im, X[None])
            if z[0] <= 0:
                errs.append(1e9)
            else:
                errs.append(np.linalg.norm(proj[0] - px))
        if np.median(errs) < 2.0:
            corners3d[key] = (X, len(views))
    layout = scalesheet.layout()
    samples = []
    weights = []
    for (k1, (X1, n1)), (k2, (X2, n2)) in itertools.combinations(corners3d.items(), 2):
        d_model = np.linalg.norm(X1 - X2)
        d_mm = np.linalg.norm(layout[k1[0]][k1[1]] - layout[k2[0]][k2[1]]) * sheet_factor
        if d_model < 1e-9 or d_mm < 30:
            continue
        samples.append(d_mm / 1000.0 / d_model)
        weights.append(d_mm)  # longer baselines are more reliable
    markers = sorted({k[0] for k in corners3d})
    if len(corners3d) < 4 or len(samples) < 6:
        return None
    samples = np.array(samples)
    med = float(np.median(samples))
    mad = float(np.median(np.abs(samples - med)))
    keep = np.abs(samples - med) <= max(3 * 1.4826 * mad, 1e-12)
    w = np.array(weights)[keep]
    value = float(np.sum(samples[keep] * w) / np.sum(w))
    # Pairs share corners, so they are not independent: report the per-pair spread (MAD-based),
    # not spread/sqrt(n). On the synthetic benchmark this gave 0.22 % vs a true error of 0.19 %.
    rel = float(max(1.4826 * mad / med, 0.001))
    return {"method": "aruco", "meters_per_unit": value, "rel_uncertainty": rel, "markers": markers,
            "corners": len(corners3d), "pairs": int(keep.sum()), "sheet_factor": sheet_factor,
            "spread_pct": float(1.4826 * mad / med * 100)}


def arkit_scale(model: Model, arkit_centres: dict[str, list[float]]) -> dict | None:
    names = [im.name for im in model.images.values() if im.name in arkit_centres]
    if len(names) < 5:
        return None
    src = np.array([model.image_by_name(n).center for n in names])
    dst = np.array([arkit_centres[n] for n in names])
    fit = robust_similarity(src, dst)
    if fit is None:
        return None
    rel = fit["rms_m"] / max(fit["radius_m"], 1e-9)
    return {"method": "arkit", "meters_per_unit": fit["scale"], "rel_uncertainty": float(rel),
            "inliers": fit["inliers"], "n": fit["n"], "rms_mm": fit["rms_m"] * 1000}


# ----------------------------------------------------------------------------- orientation

def estimate_table(model: Model) -> tuple[np.ndarray, float | None]:
    """(up, table_offset): `up` is the unit normal of the dominant plane among sparse points (the
    table), oriented towards the cameras; the table is the set {x : up . x = table_offset}.
    Without a clear plane: up = towards the mean camera position, offset None."""
    pts = np.array([p.xyz for p in model.points.values()])
    centres = np.array([im.center for im in model.images.values()])
    rng = np.random.default_rng(1)

    def fallback():
        v = centres.mean(0) - pts.mean(0) if len(pts) else np.array([0, -1.0, 0])
        return v / np.linalg.norm(v), None

    if len(pts) < 50:
        return fallback()
    scale = np.median(np.linalg.norm(pts - np.median(pts, 0), axis=1))
    thresh = 0.01 * scale
    best_n, best_count, best_a = None, 0, None
    for _ in range(500):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        count = int((np.abs((pts - a) @ n) < thresh).sum())
        if count > best_count:
            best_n, best_count, best_a = n, count, a
    if best_n is None or best_count < 0.15 * len(pts):
        return fallback()
    # refine with least squares on inliers
    inl = pts[np.abs((pts - best_a) @ best_n) < thresh]
    _, _, vt = np.linalg.svd(inl - inl.mean(0), full_matrices=False)
    n = vt[-1]
    if np.mean((centres - inl.mean(0)) @ n) < 0:
        n = -n
    n = n / np.linalg.norm(n)
    return n, float(np.median(inl @ n))


def estimate_up(model: Model) -> np.ndarray:
    return estimate_table(model)[0]


def save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
