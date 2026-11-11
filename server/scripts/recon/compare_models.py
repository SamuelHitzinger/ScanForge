"""Compare two models of the same object that live in different frames.

    python server/scripts/recon/compare_models.py MODEL REFERENCE [--out result.json]

Each file is a mesh in metres (PLY, GLB, ...). The two are registered without using any
pose: a feature-based coarse alignment tried from several seeds, then a symmetric
closest-point fit, once rigid (keeps both scales: do the sizes agree?) and once with a free
scale (how much larger is MODEL than REFERENCE?). Distances are symmetric surface distances.

This measures agreement between two reconstructions. If both come from the same phone they
share its calibration, so agreement is not accuracy; a model of known true size makes it one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scanforge_server.handheld.poses.metrics import umeyama  # noqa: E402
from scanforge_server.handheld.recon import gt_eval  # noqa: E402


def _features(points, voxel):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud = cloud.voxel_down_sample(voxel)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2 * voxel, max_nn=30))
    return cloud, o3d.pipelines.registration.compute_fpfh_feature(
        cloud, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=100))


def symmetric_fit(A, B, T, with_scale: bool, *, rounds: int = 40, gate: float = 0.004):
    """Closest points in both directions, closed-form fit, repeated. Both directions keep a free
    scale from collapsing. Returns (4x4, median distance, share within 2 mm)."""
    tree_b = cKDTree(B)
    for _ in range(rounds):
        moved = gt_eval.apply(T, A)
        d1, j = tree_b.query(moved)
        d2, i = cKDTree(moved).query(B)
        if (d1 < gate).sum() + (d2 < gate).sum() < 100:
            break
        sim = umeyama(np.concatenate([A[d1 < gate], A[i[d2 < gate]]]),
                      np.concatenate([B[j[d1 < gate]], B[d2 < gate]]), with_scale)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = sim.s * sim.R, sim.t
    moved = gt_eval.apply(T, A)
    both = np.r_[tree_b.query(moved)[0], cKDTree(moved).query(B)[0]]
    return T, float(np.median(both)), float(np.mean(both < 0.002))


def compare(model, reference, *, samples: int = 30000, seeds: int = 10, voxel: float = 0.003) -> dict:
    A = gt_eval.sample_surface(model.vertices, model.faces, samples)
    B = gt_eval.sample_surface(reference.vertices, reference.faces, samples, 1)
    a, fa = _features(A, voxel)
    b, fb = _features(B, voxel)
    registration = o3d.pipelines.registration
    best = None
    for seed in range(seeds):
        o3d.utility.random.seed(seed)
        coarse = registration.registration_ransac_based_on_feature_matching(
            a, b, fa, fb, True, 2 * voxel, registration.TransformationEstimationPointToPoint(False), 4,
            [registration.CorrespondenceCheckerBasedOnDistance(2 * voxel)],
            registration.RANSACConvergenceCriteria(400000, 0.999))
        candidate = symmetric_fit(A, B, np.asarray(coarse.transformation), False)
        if best is None or candidate[2] > best[2]:
            best = candidate
    rigid = best[0]
    similar, _, _ = symmetric_fit(A, B, rigid, True)
    result = {"model_extent_mm": (np.asarray(model.extents) * 1000).round(2).tolist(),
              "reference_extent_mm": (np.asarray(reference.extents) * 1000).round(2).tolist(),
              "model_size_relative_to_reference": float(1 / np.cbrt(np.linalg.det(similar[:3, :3])))}
    for name, T in (("rigid", rigid), ("similarity", similar)):
        scores = gt_eval.compare(gt_eval.apply(T, model.vertices), model.faces, reference.vertices, reference.faces,
                                 samples=100000)
        result[name] = {"T_reference_model": T.tolist(), "model_to_reference_mm": scores["accuracy"],
                        "reference_to_model_mm": scores["completeness"], "fscore_2mm": scores["fscore_2mm"]}
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", type=Path)
    ap.add_argument("reference", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    result = compare(trimesh.load(a.model, force="mesh", process=False),
                     trimesh.load(a.reference, force="mesh", process=False))
    result["model"], result["reference"] = str(a.model), str(a.reference)
    if a.out:
        a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    r, s = result["rigid"], result["similarity"]
    print(f"size of model relative to reference: {result['model_size_relative_to_reference'] - 1:+.2%}")
    for name, m in (("rigid (both scales kept)", r), ("with free scale", s)):
        print(f"{name}: model->reference median/p90 {m['model_to_reference_mm']['median_mm']:.2f}/"
              f"{m['model_to_reference_mm']['p90_mm']:.2f} mm, reference->model "
              f"{m['reference_to_model_mm']['median_mm']:.2f}/{m['reference_to_model_mm']['p90_mm']:.2f} mm, "
              f"F@2mm {m['fscore_2mm']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
