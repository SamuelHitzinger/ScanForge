"""Scores a finished job against the synthetic ground truth.

    python benchmarks/evaluate.py <job_dir> <synth_dir>

Ground-truth frame: the reconstruction (COLMAP frame) is aligned to the rendered cameras with a
similarity fitted on camera centres (this uses GT poses, so it measures SHAPE accuracy
independent of our scale estimate). The pipeline's own scale estimate is then compared with the
true scale separately.

Metrics (mm): accuracy = distance from reconstructed surface samples to GT surface;
completeness = distance from visible GT surface samples (bottom face excluded) to reconstruction;
F-score at 1 mm and 2 mm.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanforge_server.pipeline.colmap_model import read_model  # noqa: E402
from scanforge_server.pipeline.scale import umeyama  # noqa: E402


def main(job_dir: Path, synth: Path) -> dict:
    model = read_model(job_dir / "colmap" / "txt")
    cams = json.loads((synth / "cameras.json").read_text())
    gt_centres = {c["name"]: np.array(c["camera_to_world"])[:3, 3] for c in cams["cameras"]}
    meta = json.loads((job_dir / "image_meta.json").read_text())
    src, dst = [], []
    for im in model.images.values():
        source = meta[im.name]["source"]
        if source in gt_centres:
            src.append(im.center)
            dst.append(gt_centres[source])
    src, dst = np.array(src), np.array(dst)
    s, R, t = umeyama(src, dst)
    cam_err = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)

    mesh_info = json.loads((job_dir / "mesh.json").read_text())
    rec = trimesh.load(job_dir / mesh_info["textured"], force="mesh", process=False)
    rec.vertices = (s * (R @ np.asarray(rec.vertices).T)).T + t
    gt = trimesh.load(synth / "gt_mug.ply", force="mesh", process=False)

    rec_pts, _ = trimesh.sample.sample_surface_even(rec, 200_000, seed=1)
    gt_pts, _ = trimesh.sample.sample_surface_even(gt, 200_000, seed=1)
    gt_vis = gt_pts[gt_pts[:, 2] > 0.001]          # the bottom face touches the table: unobservable
    d_acc = cKDTree(gt_pts).query(rec_pts)[0] * 1000
    d_comp = cKDTree(rec_pts).query(gt_vis)[0] * 1000

    def fscore(th):
        p = (d_acc < th).mean()
        r = (d_comp < th).mean()
        return float(2 * p * r / max(p + r, 1e-9))

    scale = json.loads((job_dir / "scale.json").read_text())
    est = scale.get("meters_per_unit")
    report = {
        "registered": f"{len(model.images)}/{len(cams['cameras'])}",
        "camera_alignment_rms_mm": float(np.sqrt((cam_err ** 2).mean()) * 1000),
        "accuracy_mm": {"median": float(np.median(d_acc)), "mean": float(d_acc.mean()),
                        "p90": float(np.percentile(d_acc, 90)), "p99": float(np.percentile(d_acc, 99))},
        "completeness_mm": {"median": float(np.median(d_comp)), "mean": float(d_comp.mean()),
                            "p90": float(np.percentile(d_comp, 90))},
        "chamfer_mm": float((d_acc.mean() + d_comp.mean()) / 2),
        "fscore_1mm": fscore(1.0), "fscore_2mm": fscore(2.0),
        "scale_method": scale.get("method"),
        "scale_true_m_per_unit": float(s),
        "scale_estimated_m_per_unit": est,
        "scale_error_pct": float((est / s - 1) * 100) if est else None,
        "faces": int(len(rec.faces)),
    }
    out = job_dir / "benchmark.json"
    out.write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), Path(sys.argv[2])), indent=1))
