"""Diagnostic inputs for ``evaluate_job.py``: known (oracle) poses and a frozen frame list.

Never imported by the service pipeline. Truth is used here to *replace an input* (the poses) so
that an evaluation can tell how much of a model's error comes from the poses and how much from
the masks and everything after them; it is never used to select or accept anything.

Ported from Astra's isolated motion work (2026-11-12, branch accuracy/motion-surface-astra-20261112).
"""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scanforge_server.handheld.recon import pipeline, sfm as F


def sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_oracle_poses(path, frame_ids, *, units: str) -> dict[int, np.ndarray]:
    """True T_CO (object -> camera, OpenCV, metres) for ``frame_ids`` from a synthetic ``gt/poses.json``."""
    if units != "m":
        raise ValueError("Oracle poses must explicitly use metres and OpenCV T_CO")
    result = {}
    for row in json.loads(Path(path).read_text(encoding="utf-8"))["frames"]:
        fid = int(row["id"])
        if fid in result:
            raise ValueError(f"Duplicate oracle pose ID {fid}")
        T = np.asarray(row["T_CO"], float).reshape(4, 4)
        R = T[:3, :3]
        if not (np.isfinite(T).all() and np.allclose(T[3], [0, 0, 0, 1])
                and np.allclose(R.T @ R, np.eye(3), atol=1e-6) and np.isclose(np.linalg.det(R), 1)):
            raise ValueError(f"Invalid rigid oracle pose {fid}")
        result[fid] = T
    missing = set(frame_ids) - set(result)
    if missing:
        raise ValueError(f"Missing oracle frame IDs: {sorted(missing)}")
    return {i: result[i] for i in frame_ids}


def oracle_solve(template: F.SfmResult, poses: dict, *, max_reprojection_px: float = 2.0,
                 min_ray_angle_deg: float = 1.0) -> F.SfmResult:
    """A pose solve with the oracle poses and the template's own image tracks, retriangulated at those poses.

    The sparse points are what the scale step and the bounds read; they come from real feature pixels
    (the template is an estimated solve of the same recording), never from the true mesh. A track that
    does not fit the oracle poses (reprojection above ``max_reprojection_px``, rays closer than
    ``min_ray_angle_deg``) abstains."""
    tracks: dict[int, dict[int, np.ndarray]] = {}
    for fid in poses:
        xy, ids = template.observations.get(fid, (np.empty((0, 2)), []))
        for pixel, index in zip(xy, ids):
            tracks.setdefault(int(index), {})[fid] = np.asarray(pixel, float)
    cosine = np.cos(np.deg2rad(min_ray_angle_deg))
    points, errors, observations = [], [], {i: ([], []) for i in poses}
    for track in tracks.values():
        if len(track) < 2:
            continue
        rows = []
        for fid, (u, v) in track.items():
            P = template.K @ poses[fid][:3]
            rows.extend((u * P[2] - P[0], v * P[2] - P[1]))
        _, singular, vt = np.linalg.svd(np.asarray(rows), full_matrices=False)
        if abs(vt[-1, 3]) < 1e-10 or singular[-2] < 1e-8:
            continue
        point = vt[-1, :3] / vt[-1, 3]
        residuals, rays = [], []
        for fid, pixel in track.items():
            T = poses[fid]
            camera = T[:3, :3] @ point + T[:3, 3]
            projection = template.K @ camera
            residuals.append(np.linalg.norm(projection[:2] / projection[2] - pixel) if camera[2] > 0 else np.inf)
            ray = point + T[:3, :3].T @ T[:3, 3]                  # point minus camera centre, object frame
            rays.append(ray / max(np.linalg.norm(ray), 1e-12))
        rays = np.asarray(rays)
        if max(residuals) > max_reprojection_px or np.min(np.abs(rays @ rays.T)) > cosine:
            continue
        index = len(points)
        points.append(point)
        errors.append(float(np.mean(residuals)))
        for fid, pixel in track.items():
            observations[fid][0].append(pixel)
            observations[fid][1].append(index)
    if len(points) < 4:
        raise ValueError("Oracle poses have too few compatible observed sparse tracks; no truth points are invented")
    observations = {i: (np.asarray(xy, float).reshape(-1, 2), np.asarray(idx, int))
                    for i, (xy, idx) in observations.items()}
    return F.SfmResult(template.size, template.K.copy(), dict(poses), np.asarray(points), np.asarray(errors),
                       observations,
                       {"frames_selected": len(poses), "frames_used": len(poses), "frames_registered": len(poses),
                        "unregistered": [], "points": len(points), "diagnostic_oracle_poses": True,
                        "sparse_source": "real image tracks of the template solve, retriangulated at the oracle poses"})


@contextmanager
def diagnostic_inputs(frame_ids=None, injected: F.SfmResult | None = None, route: str = "object"):
    """Scoped injection, undone on failure and cancellation.

    ``frame_ids`` freezes the working frames. ``injected`` replaces the pose solve and the depth-sensor scale
    (the oracle is metric). ``route`` is the pose route the pipeline believes it took: "object" for an object
    turned in the hand (the synthetic recordings), "scene" for one that stood still. It decides what follows
    the poses downstream (the second pass, the spread check, the up direction, the retry from the object's own
    pixels), so it must match the estimated run that is compared. The stereo rule no longer depends on it."""
    if route not in ("object", "scene"):
        raise ValueError("route must be 'object' or 'scene'")
    with ExitStack() as stack:
        if frame_ids is not None:
            ids = list(frame_ids)
            if len(ids) < 3 or len(set(ids)) != len(ids):
                raise ValueError("Frame IDs must be distinct, with at least three views")
            stack.enter_context(patch.object(F, "select_frames", return_value=list(ids)))
        if injected is not None:
            record = {"used": route, "oracle_diagnostic": True, "scene": None,
                      "reason": "harness only: known synthetic T_CO in metres replace the pose solve"}
            stack.enter_context(patch.object(pipeline.stationary, "solve_poses",
                                             side_effect=lambda *a, **k: (injected, dict(record))))
            stack.enter_context(patch.object(pipeline.stationary, "object_poses", return_value=injected))
            stack.enter_context(patch.object(pipeline.S, "metric_scale", return_value={
                "metres_per_unit": 1.0, "relative_mad": 0.0, "source": "oracle metres, diagnostic only"}))
        yield


def input_manifest(obs, config, frame_ids, *, oracle_path=None, template_path=None) -> dict:
    """Hashes of the bytes that went in (images, labels, depth, config, pipeline code), so two runs
    of an ablation can be shown to differ only in the factor that was changed."""
    files = {}
    for fid in frame_ids:
        frame = obs.by_id[fid]
        for name in ("rgb_working", "rgb_tracking", "labels_working", "labels_tracking", "depth"):
            path = getattr(frame, name, None)
            if path is not None and Path(path).is_file():
                files[f"{fid}/{name}"] = sha256(path)
    code = Path(pipeline.__file__).parent
    return {"revision": getattr(obs, "revision", None), "frame_ids": list(frame_ids), "config": asdict(config),
            "files_sha256": files, "code_sha256": {p.name: sha256(p) for p in sorted(code.glob("*.py"))},
            "oracle_poses_sha256": sha256(oracle_path) if oracle_path else None,
            "track_template_sha256": sha256(template_path) if template_path else None,
            "truth_use": "diagnostic intervention and evaluation only; never selection or acceptance"}
