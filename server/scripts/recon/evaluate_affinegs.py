"""Controlled smooth-concavity ablation with frozen metric poses, masks and stereo.

Uses an analytic, spatially distorted prior, not a neural accuracy claim. Runs the
actual rectifier, calibrated consistency, bounded fusion, mesher and support code.
Compare no prior, one global affine transform and the AffineGS adapter.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scanforge_server.handheld.recon import affinegs as A, hull as H, volume as V
from scanforge_server.handheld.recon.preview import look_at
from scanforge_server.handheld.recon.render import MeshRenderer


def concave_object():
    axis = np.linspace(-.025, .025, 81)
    x, y = np.meshgrid(axis, axis)
    front = -.008 + .0035 * np.exp(-(x * x + y * y) / .000055)
    vertices = np.column_stack([x.ravel(), y.ravel(), front.ravel()])
    faces = []
    for row in range(80):
        for col in range(80):
            a = row * 81 + col
            faces.extend([[a, a + 81, a + 1], [a + 1, a + 81, a + 82]])
    return vertices, np.asarray(faces)


def run(out: Path, *, gap_radius=.005):
    out.mkdir(parents=True, exist_ok=True)
    vertices, faces = concave_object()
    renderer = MeshRenderer(vertices, faces)
    K = np.array([[600., 0, 95.5], [0, 600., 95.5], [0, 0, 1.]])
    size = (192, 192)
    settings = A.AffineGSConfig()
    stereo, local, global_views = [], [], []
    validation, truth = [], []
    for i, eye in enumerate(([-.012, 0, -.2], [0, 0, -.2], [.012, 0, -.2], [0, -.012, -.2], [0, .012, -.2])):
        T = look_at(eye, [0, 0, 0])
        depth = renderer.depth(K, T, size)
        y, x = np.indices(depth.shape)
        mask = cv2.erode((depth > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        # Stereo texture only outside the central smooth basin. The prior's missing
        # area is never used to fit, validate or choose parameters.
        rays = np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(K).T
        points = (rays * depth[..., None] - T[:3, 3]) @ T[:3, :3]
        anchor = np.where(mask & (np.hypot(points[..., 0], points[..., 1]) > gap_radius), depth, 0)
        relative = (1 + .04 * np.sin(x / 100)) * depth + .003 * np.cos(y / 100)
        disparity = 1 / np.maximum(relative, 1e-6)
        predicted, report = A.rectify(disparity, anchor, mask, settings)
        validation.append({"id": i, **report})
        local.append(V.DepthView(i, K, T, predicted, predicted > 0))
        valid = anchor > 0
        global_fit = A._fit(relative[valid], anchor[valid])
        gd = np.where(mask, global_fit[0] * relative + global_fit[1], 0) if global_fit is not None else np.zeros_like(depth)
        global_views.append(V.DepthView(i, K, T, gd, gd > 0))
        stereo.append(V.DepthView(i, K, T, anchor, valid))
        truth.append((depth, T, mask, points))
    lo, hi, voxel, truncation = np.array([-.028, -.028, -.011]), np.array([.028, .028, .011]), .0005, .003
    shape = np.ceil((hi - lo) / voxel).astype(int) + 1
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1) * voxel + lo
    occupied = (np.abs(grid[..., 0]) <= .025) & (np.abs(grid[..., 1]) <= .025) & (np.abs(grid[..., 2]) <= .008)
    hull = V.hull_field(occupied, voxel, truncation)
    sv = V.integrate(stereo, lo, hi, voxel=voxel, truncation=truncation, device="cpu", behind=.001,
                     sampling="inverse_depth")
    baseline, _ = V.carve_with(sv, hull)
    class Obs:
        def __init__(self):
            self.size = size
        def K_for(self, grid):
            assert tuple(grid) == size
            return K
        def labels(self, fid, grid):
            return (truth[fid][0] > 0).astype(np.uint8)
        def depth(self, fid):
            return {"depth": truth[fid][0], "K": K, "conf": None}
    views = [H.HullView(i, K, T, (depth > 0).astype(np.uint8)) for i, (depth, T, _, _) in enumerate(truth)]
    results, proposals = {}, {}
    for mode, priors in (("no_prior", None), ("global_affine", global_views), ("affinegs_local", local)):
        field, pv, changed = baseline, None, None
        if priors is not None:
            priors = A.consistent_views(priors, settings)
            field, pv, changed, proposal = A.apply_priors(Obs(), priors, views, baseline, sv, lo, hi, voxel, settings)
            proposals[mode] = proposal
        mv, mf = V.extract_mesh(field, lo, voxel, smooth=.8)
        trimesh.Trimesh(mv, mf, process=False).export(out / f"{mode}.ply")
        mr = MeshRenderer(mv, mf)
        errors = []
        for depth, T, mask, points in truth:
            rendered = mr.depth(K, T, size)
            basin = mask & (np.hypot(points[..., 0], points[..., 1]) < .004) & (rendered > 0)
            errors.extend(np.abs(rendered[basin] - depth[basin]) * 1000)
        results[mode] = {"basin_median_mm": float(np.median(errors)), "basin_p90_mm": float(np.percentile(errors, 90)),
                         "changed_voxels": int(changed.sum()) if changed is not None else 0,
                         "learned_vertices": int(A.learned_vertices(pv, changed, mv).sum()) if pv is not None else 0}
    report = {"fixture": "smooth 3.5 mm basin; analytic distorted prior; no learned-inference accuracy claim",
              "frozen": "metric poses, intrinsics, masks, stereo, all thresholds", "results": results,
              "validation": validation, "production_guards": proposals, "stereo_gap_radius_mm": gap_radius * 1000}
    (out / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gap-radius-mm", type=float, default=5.)
    args = parser.parse_args()
    run(args.out, gap_radius=args.gap_radius_mm / 1000)
