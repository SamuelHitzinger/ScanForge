"""Scores of a finished reconstruction.

``against_truth``: synthetic recordings (or any capture with known poses and mesh).
``self_consistency``: real recordings, where the only references are the capture's own
masks and sensor depth. Those numbers show agreement, not physical accuracy: masks and
depth carry their own errors, and the reconstruction was built from the same recording.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import gt_eval
from . import hull as H
from .dataset import Observations, segment_value
from .render import MeshRenderer
from .scale import sample_depth


def load_result(out: Path):
    """(vertices, faces, poses {id: T_CO}, trusted ids, K, size) of a reconstruction folder."""
    import trimesh

    mesh = trimesh.load(Path(out) / "surface_object.ply", process=False)
    with np.load(Path(out) / "registration.npz") as reg:
        poses = {int(i): T for i, T in zip(reg["frame_ids"], reg["T_CO"])}
        trusted = [int(i) for i, ok in zip(reg["frame_ids"], reg["trusted"]) if ok]
        K, size = reg["K"], tuple(int(v) for v in reg["size"])
    return np.asarray(mesh.vertices), np.asarray(mesh.faces), poses, trusted, K, size


def read_truth(gt_dir: Path):
    import trimesh

    gt_dir = Path(gt_dir)
    poses = {int(r["id"]): np.asarray(r["T_CO"], float).reshape(4, 4)
             for r in json.loads((gt_dir / "poses.json").read_text())["frames"]}
    mesh = trimesh.load(gt_dir / "object.ply", process=False)
    return poses, np.asarray(mesh.vertices), np.asarray(mesh.faces)


def against_truth(out: Path, gt_dir: Path, *, samples: int = 200_000, frame_ids=None) -> dict:
    """Pose and surface error against ground truth. The frames are joined by the poses of
    the trusted views (rigid, no scale: the result claims to be metric); ``best_fit`` adds a
    rigid ICP and shows what the shape alone would score.

    ``frame_ids`` (an ablation's frozen frame list) reports pose errors over those frames
    wherever they were registered, trusted or not; the join still uses only trusted views."""
    vertices, faces, poses, trusted, _, _ = load_result(out)
    gt_poses, gt_vertices, gt_faces = read_truth(gt_dir)
    gauge = {i: poses[i] for i in trusted if i in gt_poses}
    T, free_scale, ids = gt_eval.pose_gauge(gauge, gt_poses, with_scale=False, model_points=gt_vertices)
    requested = list(trusted) if frame_ids is None else [int(i) for i in frame_ids]
    est = {i: poses[i] for i in requested if i in poses and i in gt_poses}
    report = {
        "frames_compared": len(ids) if frame_ids is None else len(est), "frames_registered": len(poses), "frames_trusted": len(trusted),
        "frames_truth": len(gt_poses), "scale_error": free_scale - 1.0,   # +: the model is too large
        **({"frames_requested": len(requested), "frames_missing": sorted(set(requested) - set(est))}
           if frame_ids is not None else {}),
        "pose": gt_eval.pose_errors(est, gt_poses, T, gt_vertices),
        "untrusted_pose": gt_eval.pose_errors({i: poses[i] for i in poses if i not in set(trusted) and i in gt_poses},
                                              gt_poses, T, gt_vertices) if len(poses) > len(trusted) else None,
        "surface": gt_eval.compare(vertices, faces, gt_vertices, gt_faces, T, samples=samples),
    }
    fit = gt_eval.icp_rigid(gt_eval.sample_surface(vertices, faces, 20_000), gt_vertices, gt_faces, T)
    report["surface_best_fit"] = gt_eval.compare(vertices, faces, gt_vertices, gt_faces, fit, samples=samples)
    return report


def self_consistency(obs: Observations, out: Path, segment="focus", *, frame_ids=None, width: int = 960) -> dict:
    """Silhouette and sensor-depth agreement of the model in the given (default: trusted) views."""
    segment = segment_value(segment)
    vertices, faces, poses, trusted, _, _ = load_result(out)
    ids = list(frame_ids) if frame_ids is not None else trusted
    renderer = MeshRenderer(vertices, faces)
    w, h = obs.size
    size = (w, h) if w <= width else (width, int(round(width * h / w)))
    K = obs.K_for(size)
    xs, ys = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    pixels = np.stack([xs.ravel(), ys.ravel()], axis=1)
    rows, residuals = [], []
    for fid in ids:
        labels = obs.labels(fid, size)
        z = renderer.depth(K, poses[fid], size)
        row = {"id": fid, **H.silhouette_agreement(z > 0, labels, segment)}
        sensor = obs.depth(fid)
        if sensor is not None:
            both = (z > 0) & (labels == segment)
            d = sample_depth(sensor["depth"], sensor["K"], pixels[both.ravel()], K)
            r = d - z[both]
            r = r[np.isfinite(r)]
            if len(r) >= 50:
                row["depth_signed_median_mm"] = float(np.median(r) * 1000)
                row["depth_abs_median_mm"] = float(np.median(np.abs(r)) * 1000)
                residuals.append(r)
        rows.append(row)
    iou = np.array([r["iou"] for r in rows], float)
    allr = np.concatenate(residuals) if residuals else np.zeros(0)
    return {
        "views": len(rows),
        "silhouette_iou": {"median": float(np.nanmedian(iou)), "p10": float(np.nanpercentile(iou, 10)),
                           "min": float(np.nanmin(iou))},
        "silhouette_excess_median": float(np.median([r["excess"] for r in rows])),
        "silhouette_missing_median": float(np.median([r["missing"] for r in rows])),
        "sensor_depth_minus_model_mm": {
            "median": float(np.median(allr) * 1000), "abs_median": float(np.median(np.abs(allr)) * 1000),
            "p05": float(np.percentile(allr, 5) * 1000), "p95": float(np.percentile(allr, 95) * 1000)}
        if len(allr) else None,
        "frames": rows,
        "note": "agreement with this capture's own masks and sensor depth; not physical accuracy",
    }
