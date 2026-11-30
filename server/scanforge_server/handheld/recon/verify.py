"""Which registered views agree with each other? A silhouette consensus over all poses.

Structure from motion can register a view at a wrong pose (smooth or glossy sides offer few
reliable features). Reprojection error does not reveal that; silhouettes do: the tolerant
visual hull of all views projects back into every view, and a view whose pose is wrong sees
that projection miss its own mask. Views below the agreement threshold stop voting, the hull
is rebuilt, and the test repeats until the trusted set is stable.

This check uses the same masks that built the hull, so it measures mutual consistency of
masks and poses, not physical accuracy. It cannot tell a wrong pose from a wrong mask;
either way the view should not shape the surface.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import hull as H
from .errors import NotReconstructable
from .render import MeshRenderer


@dataclass
class Consensus:
    hull: H.Hull
    tolerance: float
    trusted: list[int]
    rejected: list[int]
    scores: dict[int, dict]                 # per view: iou, excess, missing, mask_px
    rounds: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        iou = np.array([self.scores[i]["iou"] for i in self.trusted], float)
        return {"views": len(self.scores), "trusted": len(self.trusted), "rejected": sorted(self.rejected),
                "tolerance": self.tolerance,
                "threshold": self.rounds[-1]["threshold"] if self.rounds else None,
                "trusted_iou": {"median": float(np.nanmedian(iou)), "p10": float(np.nanpercentile(iou, 10)),
                                "min": float(np.nanmin(iou))} if len(iou) else None,
                "rounds": self.rounds}


def object_bounds(points: np.ndarray, *, margin: float = 1.5, quantile: float = 98.0):
    """A cube around the sparse surface points, generous enough for parts without features."""
    centre = np.median(points, axis=0)
    radius = np.percentile(np.linalg.norm(points - centre, axis=1), quantile) * margin
    return centre - radius, centre + radius


def apparent_size(views: list[H.HullView], centre, segment: int = 1, *, limit: int = 40, min_pixels: int = 50):
    """How large the views show the segment to be, in the poses' unit: the diagonal of its outline's box in a
    view, taken to the distance of ``centre`` (a point of the segment) from that view's camera; the median over
    up to ``limit`` views spread over the recording. None when fewer than five views show enough of it."""
    sizes = []
    for view in views[:: max(1, len(views) // limit)]:
        ys, xs = np.nonzero(view.labels == segment)
        z = float((np.asarray(view.T_CO, float) @ np.append(np.asarray(centre, float), 1.0))[2])
        if len(xs) < min_pixels or z <= 0:
            continue
        sizes.append(float(np.hypot(np.ptp(xs) + 1, np.ptp(ys) + 1)) * z / float(view.K[0, 0]))
    return float(np.median(sizes)) if len(sizes) >= 5 else None


def view_coverage(poses: dict, *, cone_deg: float = 30.0, samples: int = 4000) -> dict:
    """How much of the sphere of directions around the segment the views look from: the share
    of directions that have a view within ``cone_deg``, and the widest unseen cone.

    Low coverage means two things. The model is incomplete (sides nobody looked at). And the
    outline consensus is a weaker judge: views from one side can agree with each other while
    all being wrong, because no view from another side contradicts them. It does not by itself
    mean the poses are wrong: on ground truth a printed object seen from 16 % of the directions
    was posed to 0.4 mm."""
    directions = np.array([-(np.asarray(T)[:3, :3].T @ np.asarray(T)[:3, 3]) for T in poses.values()], float)
    centre = np.zeros(3)                                    # directions are taken from the segment frame origin
    directions = directions - centre
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    k = np.arange(samples) + 0.5                            # Fibonacci sphere
    polar, azimuth = np.arccos(1 - 2 * k / samples), np.pi * (1 + 5 ** 0.5) * k
    sphere = np.stack([np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)], axis=1)
    nearest = np.degrees(np.arccos(np.clip(sphere @ directions.T, -1, 1).max(axis=1)))
    return {"views": len(directions), "cone_deg": cone_deg, "sphere_fraction": float((nearest <= cone_deg).mean()),
            "largest_gap_deg": float(nearest.max())}


def _visible_outline(renderer, view, segment):
    if view.free_space_limit is None:
        outline = renderer.silhouette(view.K, view.T_CO, view.labels.shape[::-1])
        return H.silhouette_agreement(outline, view.labels, segment)
    z = renderer.depth(view.K, view.T_CO, view.labels.shape[::-1])
    visible = (z > 0) & ((view.labels != 0) | (z <= view.free_space_limit))
    return H.silhouette_agreement(visible, view.labels, segment)


def outline_scores(vertices, faces, views: list[H.HullView], segment: int = 1, *, max_views: int = 40) -> dict[int, dict]:
    """Per-view outline agreement, sampled deterministically across the supplied view order."""
    sample = [views[i] for i in np.unique(np.linspace(0, len(views) - 1, min(max_views, len(views))).round().astype(int))]
    renderer = MeshRenderer(vertices, faces)
    return {v.id: _visible_outline(renderer, v, segment) for v in sample}


def outline_iou(vertices, faces, views: list[H.HullView], segment: int = 1, *, max_views: int = 40) -> float:
    """Median outline agreement of a mesh with the masks of a spread of the given views."""
    scores = [s["iou"] for s in outline_scores(vertices, faces, views, segment, max_views=max_views).values()]
    return float(np.nanmedian(scores)) if scores else float("nan")


def sensor_agreement(obs, vertices, faces, poses: dict, segment: int = 1, *, max_views: int = 60,
                     width: int = 640) -> dict:
    """How far the depth sensor is from the model, per view (median absolute difference on the
    segment's pixels) and over views. The sensor is too coarse to shape a small object, but a
    model built from wrong poses misses it by more than its own noise: about 5 mm median per
    view on sound models of hand-held objects, 11 mm on the one measured wrong one. A check
    only; the sensor's noise on a given capture is not known in advance."""
    from .render import MeshRenderer
    from .scale import sample_depth

    ids = sorted(poses)
    ids = [ids[i] for i in np.unique(np.linspace(0, len(ids) - 1, min(max_views, len(ids))).round().astype(int))]
    w, h = obs.size
    size = (w, h) if w <= width else (width, int(round(width * h / w)))
    K = obs.K_for(size)
    xs, ys = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    pixels = np.stack([xs.ravel(), ys.ravel()], axis=1)
    renderer = MeshRenderer(vertices, faces)
    per_view, distance = [], []
    for fid in ids:
        sensor = obs.depth(fid)
        if sensor is None:
            continue
        z = renderer.depth(K, poses[fid], size)
        both = (z > 0) & (obs.labels(fid, size) == segment)
        if both.sum() < 20:
            continue
        d = sample_depth(sensor["depth"], sensor["K"], pixels[both.ravel()], K)
        r = d - z[both]
        ok = np.isfinite(r)
        if ok.sum() >= 20:
            per_view.append(float(np.median(np.abs(r[ok]))))
            distance.append(float(np.median(z[both][ok])))
    if len(per_view) < 3:
        return {"views": len(per_view), "median_abs_mm": None, "distance_m": None}
    return {"views": len(per_view), "median_abs_mm": float(np.median(per_view) * 1000),
            "p90_abs_mm": float(np.percentile(per_view, 90) * 1000), "distance_m": float(np.median(distance))}


def score_views(hull: H.Hull, views: list[H.HullView], tolerance: float, segment: int = 1) -> dict[int, dict]:
    vertices, faces = hull.mesh(tolerance)
    renderer = MeshRenderer(vertices, faces)
    return {v.id: _visible_outline(renderer, v, segment) for v in views}


def consensus(views: list[H.HullView], lo, hi, *, voxel: float, segment: int = 1, tolerance: float = 0.1,
              final_tolerance: float = 0.04, min_iou: float = 0.8, floor_iou: float = 0.5,
              max_rounds: int = 4, min_trusted_fraction: float = 0.5, max_final_rounds: int | None = None) -> Consensus:
    """Iteratively keep the views whose silhouettes the common hull reproduces.

    Starts tolerant (many views may be wrong), ends strict (the trusted views should agree
    almost unanimously). The agreement threshold follows the data (weak masks lower every
    view's score) but never drops below ``floor_iou``. Raises NotReconstructable when fewer than
    ``min_trusted_fraction`` of the views agree: then the registration as a whole is not
    trustworthy. Discovery may re-admit views; final strict cleanup only removes them and
    certifies the exact hull voted by the returned trusted set. If that set cannot stabilize
    within an explicitly supplied ``max_final_rounds`` budget, reconstruction fails rather than
    publishing unchecked evidence. By default there is one round per input view: monotonic
    pruning must either stabilize or fall below the support requirement within that bound."""
    if max_rounds < 1 or (max_final_rounds is not None and max_final_rounds < 1):
        raise ValueError("Consensus round budgets must be positive")
    if not 0 <= min_trusted_fraction <= 1:
        raise ValueError("min_trusted_fraction must be between zero and one")
    trusted = [v.id for v in views]
    by_id = {v.id: v for v in views}
    if len(by_id) != len(views):
        raise ValueError("Consensus views must have unique IDs")
    rounds = []

    def require_support(keep):
        if len(keep) < max(3, min_trusted_fraction * len(views)):
            raise NotReconstructable(f"Only {len(keep)} of {len(views)} views agree on the object's outline; "
                                     "the camera poses are not trustworthy")

    def evaluate(t, *, final=False):
        hull = H.carve([by_id[i] for i in trusted], lo, hi, voxel=voxel, segment=segment)
        scores = score_views(hull, views, t, segment)
        valid = [s["iou"] for s in scores.values() if np.isfinite(s["iou"])]
        threshold = max(floor_iou, min(min_iou, float(np.median(valid)) - 0.1)) if valid else min_iou
        candidates = trusted if final else [v.id for v in views]
        keep = [i for i in candidates if np.isfinite(scores[i]["iou"]) and scores[i]["iou"] >= threshold]
        rounds.append({"phase": "final" if final else "discovery", "tolerance": t, "threshold": threshold,
                       "trusted_in": len(trusted), "trusted_out": len(keep),
                       "median_iou": float(np.median(valid)) if valid else None})
        require_support(keep)
        return hull, scores, keep

    def result(hull, scores):
        kept = set(trusted)
        return Consensus(hull, final_tolerance, trusted, [v.id for v in views if v.id not in kept], scores, rounds)

    require_support(trusted)
    for index in range(max_rounds):
        # Tolerance shrinks as outliers leave; discovery may recover previously rejected views.
        t = tolerance if index == 0 else max(final_tolerance, tolerance * 0.5 ** index)
        hull, scores, keep = evaluate(t)
        stable = keep == trusted and t == final_tolerance
        trusted = keep
        if stable:
            return result(hull, scores)
    for _ in range(len(views) if max_final_rounds is None else max_final_rounds):
        hull, scores, keep = evaluate(final_tolerance, final=True)
        if keep == trusted:
            return result(hull, scores)
        trusted = keep
    raise NotReconstructable("The views did not reach a stable strict outline consensus within the final round budget")
