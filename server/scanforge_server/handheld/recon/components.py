"""Several tapped objects reconstructed as one rigid target (docs/SCAN-MODES.md, milestone 2).

Segmentation (handheld/multi_target.py) publishes, next to the fused labels, a component map per frame: 0 none, k the
k-th selected object. Everything here applies only when those maps exist; a single-tap scan never reaches it.

Rigidity has three outcomes, judged after the outline consensus with its trusted views:

- **not enough evidence**: a selected object is seen by too few trusted views, or carries too few points of the pose
  solve, to say how it moved;
- **not rigid**: the common shape of the trusted views does not cover a selected object's own pixels. An object that
  moved against the others is carved down to what its positions have in common, so its pixels stop being covered,
  while the objects that moved together stay covered;
- **rigid** otherwise.

Known blind spot (as for the standing-object check, stationary.py): an object that turns about its own axis of
symmetry, or slides along a featureless direction, keeps its outline and is not noticed. The thresholds below were set
on the synthetic two-object fixtures before any real recording was judged; they are safeguards to re-measure.

The delivered mesh keeps every connected part whose outline lies on the selected objects' pixels in the views that see
it, and each selected object must keep at least one part: a lost object refuses the model, it is never dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .errors import NotReconstructable

MIN_VIEW_FRACTION = 0.002     # a component counts as seen in a view above 0.2 % of the image
MIN_VIEWS = 8                 # trusted views that see a component
MIN_POINTS = 20               # pose-solve points on a component
MIN_COVERAGE = 0.80           # median share of a component's pixels the common shape covers (trusted views)
MAX_LAG = 0.15                # a view where a component's coverage is this far below the best-covered one...
MAX_LAGGING_SHARE = 0.15      # ...in more than this share of the views that see it and another: it moved
# Set 2026-11-19 on the analytic two-object scene before any recording was judged: rigid 0.00 of views lagging,
# independent (120 deg turn, 3 cm slide) 0.30.
MAX_LAG_RUN = 3               # ...or in this many consecutive views (a move and a return is a move)
# Tracks: in one pose solve, the features of an object that moved against the others match only over short stretches.
# Per object: p90 over its points of the span (in registered views) of each point's observations, divided by the
# registered views that show the object; an object below this share of the best object's value moved. Measured on
# the synthetic two-box recordings (2026-11-19): rigid 0.71, independent 0.22. Frozen at 0.4 before more fixtures
# were judged; the outline rules above missed the independent recording (it moves about its own place).
MIN_TRACK_SPAN_RATIO = 0.4
MIN_PART_ON_OBJECT = 0.5      # a mesh part is kept when this share of its outline lies on selected pixels
MIN_KEPT_COVERAGE = 0.7       # the delivered mesh must cover this median share of each object's own pixels
MIN_PART_FACES = 4            # smaller pieces are marching-cube crumbs, dropped without a look
MAX_VIEWS = 400               # rigidity: every registered view up to this many (a brief move must not be skipped)
MAX_PART_VIEWS = 60


@dataclass(frozen=True)
class Policy:
    min_view_fraction: float = MIN_VIEW_FRACTION
    min_views: int = MIN_VIEWS
    min_points: int = MIN_POINTS
    min_coverage: float = MIN_COVERAGE
    max_lag: float = MAX_LAG
    max_lagging_share: float = MAX_LAGGING_SHARE
    max_lag_run: int = MAX_LAG_RUN
    min_track_span_ratio: float = MIN_TRACK_SPAN_RATIO
    min_part_on_object: float = MIN_PART_ON_OBJECT
    min_kept_coverage: float = MIN_KEPT_COVERAGE
    min_part_faces: int = MIN_PART_FACES
    max_views: int = MAX_VIEWS
    max_part_views: int = MAX_PART_VIEWS


def directory(obs) -> Path | None:
    """The mask revision's component maps, or None for a scan with one tapped object."""
    manifest = getattr(obs, "manifest", None)
    revision = manifest.get("mask_revision") if isinstance(manifest, dict) else None
    if not isinstance(revision, str) or getattr(obs, "job_dir", None) is None:
        return None
    root = Path(obs.job_dir) / "hh/masks" / revision
    return root if (root / "instances_track").is_dir() else None


def selections(obs) -> list[dict]:
    """[{id, component}] of the selected objects, from the mask revision's report."""
    import json

    root = directory(obs)
    if root is None:
        return []
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    return [{"id": s["id"], "component": int(s["component"])} for s in report["multi_target"]["selections"]]


def instances(obs, frame_id: int, size) -> np.ndarray | None:
    """Component map of a frame resampled (nearest) to ``size`` (w, h); None when the frame has none."""
    root = directory(obs)
    if root is None:
        return None
    best = None
    for sub in ("instances", "instances_track"):
        path = root / sub / f"f_{frame_id:06d}.png"
        if path.is_file():
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                continue
            if image.shape[1::-1] == tuple(size):
                return image
            best = image if best is None else best
    if best is None:
        return None
    return cv2.resize(best, tuple(size), interpolation=cv2.INTER_NEAREST_EXACT)


def _sample(views, count):
    if len(views) <= count:
        return list(views)
    return [views[i] for i in np.unique(np.linspace(0, len(views) - 1, count).round().astype(int))]


class SharedRegions:
    """Carry seed membership through landmarks in the one shared metric reconstruction.

    Seed depths supply fixed 3-D anchors. Landmark neighbourhoods can connect the
    front and back of a piece without needing a continuously visible 2-D mask.
    Reconstruction never gains foreground pixels from these diagnostic labels.
    """

    def __init__(self, obs, sfm, seed_id, components):
        from scipy.sparse.csgraph import dijkstra
        from scipy.spatial import cKDTree
        from .scale import sample_depth

        self.obs, self.sfm = obs, sfm
        self.maps = {}
        self.owner = np.zeros(len(sfm.points), np.uint8)
        self.trees = {}
        if not sfm.poses:
            return
        fid = min(sfm.poses, key=lambda i: abs(i - seed_id))
        if abs(fid - seed_id) > 3:
            # Taps can precede the scan phase. Check continuous visible support
            # between the tap and the nearest posed frame before using its mask.
            t0, t1 = obs.by_id[seed_id].t, obs.by_id[fid].t
            if t0 is None or t1 is None or abs(t1 - t0) > 1.0:
                return
            frames = [f for f in obs.frames if min(fid, seed_id) <= f.id <= max(fid, seed_id)]
            if any(a.t is None or b.t is None or abs(b.t - a.t) > .2 for a, b in zip(frames, frames[1:])):
                return
            initial = instances(obs, seed_id, sfm.size)
            if initial is None:
                return
            minima = {c: max(20, .4 * (initial == c).sum()) for c in components}
            for frame in frames:
                inst = instances(obs, frame.id, sfm.size)
                if inst is None or any((inst == c).sum() < minima[c] for c in components):
                    return
        seed = instances(obs, fid, sfm.size)
        sensor = obs.depth(fid)
        if seed is None or sensor is None:
            return
        seen = np.zeros(len(sfm.points), int)
        total = np.zeros_like(seen)
        for i, (xy, idx) in sfm.observations.items():
            lab = obs.labels(i, sfm.size)
            u, v = np.clip(np.rint(xy).astype(int), 0, np.array(sfm.size) - 1).T
            np.add.at(total, idx, 1)
            np.add.at(seen, idx, lab[v, u] == 1)
        valid = np.flatnonzero((seen >= 3) & (seen >= .7 * total) & (sfm.point_error_px <= 2))
        if not len(valid):
            return
        points = sfm.points[valid]
        tree = cKDTree(points)
        graph = tree.sparse_distance_matrix(tree, .014, output_type="coo_matrix").tocsr()
        T = sfm.poses[fid]
        distances = []
        for c in components:
            y, x = np.nonzero(seed[::4, ::4] == c)
            xy = 4 * np.column_stack((x, y))
            z = sample_depth(sensor["depth"], sensor["K"], xy, sfm.K)
            rays = np.column_stack((xy, np.ones(len(xy)))) @ np.linalg.inv(sfm.K).T
            anchors = (rays[np.isfinite(z)] * z[np.isfinite(z), None] - T[:3, 3]) @ T[:3, :3]
            if not len(anchors):
                return
            starts = np.flatnonzero(cKDTree(anchors).query(points)[0] < .005)
            if len(starts) < 3:
                return
            distances.append(dijkstra(graph, directed=False, indices=starts, min_only=True))
        costs = np.asarray(distances)
        best = costs.argmin(axis=0)
        ordered = np.sort(costs, axis=0)
        clear = np.isfinite(ordered[0]) & (ordered[0] + .005 < ordered[1])
        self.owner[valid[clear]] = np.asarray(components)[best[clear]]
        for c in components:
            region = sfm.points[self.owner == c]
            if len(region):
                self.trees[c] = cKDTree(region)

    def instances(self, fid, size):
        if fid not in self.maps:
            sensor = self.obs.depth(fid)
            if sensor is None or fid not in self.sfm.poses or not self.trees:
                return None
            depth = sensor["depth"]
            yy, xx = np.indices(depth.shape)
            rays = np.stack((xx, yy, np.ones_like(xx)), axis=-1) @ np.linalg.inv(sensor["K"]).T
            T = self.sfm.poses[fid]
            xyz = (rays * depth[..., None] - T[:3, 3]) @ T[:3, :3]
            candidate = np.zeros(depth.shape, np.uint8)
            closest = np.full(depth.shape, .014)
            for c, tree in self.trees.items():
                d = tree.query(xyz.reshape(-1, 3), distance_upper_bound=.014)[0].reshape(depth.shape)
                keep = (depth > 0) & (d < closest)
                closest[keep], candidate[keep] = d[keep], c
            self.maps[fid] = (candidate, sensor["K"])
        candidate, K = self.maps[fid]
        # Registered depth and RGB can have different crops as well as resolutions.
        H = self.obs.K_for(size) @ np.linalg.inv(K)
        inst = cv2.warpPerspective(candidate, H, tuple(size), flags=cv2.INTER_NEAREST)
        inst[self.obs.labels(fid, size) != 1] = 0
        return inst

    def check_bracketed_window(self, group, c):
        """Project the same landmarks seen before AND after a weak interval.

        A landmark behind a measured foreground surface may be occluded. A
        landmark in front of the measured surface contradicts the hypothesis.
        Require contact with the surface or a nearer, separately seeded piece.
        """
        from .scale import sample_depth

        before, after = (np.zeros(len(self.owner), bool) for _ in range(2))
        for fid, (_, idx) in self.sfm.observations.items():
            if fid < group[0]:
                before[idx] = True
            if fid > group[-1]:
                after[idx] = True
        anchors = self.sfm.points[(self.owner == c) & before & after]
        if len(anchors) < 8:
            return False
        checked = 0
        for fid in group:
            sensor = self.obs.depth(fid)
            if sensor is None or fid not in self.sfm.poses:
                return False
            T = self.sfm.poses[fid]
            camera = anchors @ T[:3, :3].T + T[:3, 3]
            camera = camera[camera[:, 2] > 0]
            xyh = camera @ self.sfm.K.T
            xy = xyh[:, :2] / xyh[:, 2, None]
            uv = np.rint(xy).astype(int)
            inside = (uv >= 0).all(axis=1) & (uv < self.sfm.size).all(axis=1)
            uv, xy, z = uv[inside], xy[inside], camera[inside, 2]
            observed = sample_depth(sensor["depth"], sensor["K"], xy, self.sfm.K)
            valid = np.isfinite(observed)
            if valid.sum() < 8:
                return False
            uv = uv[valid]
            residual = observed[valid] - z[valid]
            inst = self.instances(fid, self.sfm.size)
            owner = inst[uv[:, 1], uv[:, 0]]
            on = (np.abs(residual) <= .005) & (owner == c)
            behind = (residual < -.005) & (owner != 0)
            if ((on | behind).mean() < .8 or
                    (on | (behind & (owner != c))).sum() < 8):
                return False
            checked += 1
        return checked == len(group)


def limit_free_space(obs, views):
    """Align measured axial depths to each silhouette before voting on free space."""
    for view in views:
        sensor = obs.depth(view.id)
        if sensor is None:
            continue
        size = view.labels.shape[::-1]
        depth = cv2.warpPerspective(sensor["depth"], view.K @ np.linalg.inv(sensor["K"]),
                                    size, flags=cv2.INTER_NEAREST)
        # Include the same 5 mm uncertainty allowance as the shared pose check.
        view.free_space_limit = np.where(depth > 0, depth + .005, np.inf).astype(np.float32)


def point_components(obs, sfm, size) -> np.ndarray:
    """Component of each pose-solve point by the majority of its observations (0: none or no majority)."""
    votes: dict[int, list[int]] = {}
    w, h = size
    sx, sy = w / sfm.size[0], h / sfm.size[1]
    for fid, (xy, idx) in sfm.observations.items():
        inst = instances(obs, fid, size)
        if inst is None or not len(idx):
            continue
        x = np.clip(np.round(xy[:, 0] * sx).astype(int), 0, w - 1)
        y = np.clip(np.round(xy[:, 1] * sy).astype(int), 0, h - 1)
        for p, c in zip(idx, inst[y, x]):
            votes.setdefault(int(p), []).append(int(c))
    out = np.zeros(len(sfm.points), np.uint8)
    for p, vs in votes.items():
        counts = np.bincount(vs, minlength=1)
        best = int(np.argmax(counts))
        if best and counts[best] > 0.6 * len(vs):
            out[p] = best
    return out


def rigidity(obs, hull_mesh, views, trusted, sfm, components: list[int], policy: Policy = Policy(), *, regions=None) -> dict:
    """The three-way rigidity verdict of the selected objects (see the module doc).

    ``views`` are ALL registered views, ``trusted`` the ids the outline consensus kept. The consensus may drop exactly
    the views in which one object stood elsewhere, after which the trusted views vouch for it (measured on the
    analytic two-object scene: an object turned by 120 deg and slid by 3 cm kept a median coverage of 0.96 among
    the trusted views, 22 of 30). So each view is judged, trusted or not, against the object covered best in that
    same view: a pose or mask problem of the view lowers every object together, a moved object lags alone."""
    from .render import MeshRenderer

    vertices, faces = hull_mesh
    renderer = MeshRenderer(vertices, faces)
    trusted = set(trusted)
    per = {c: {"trusted_views": 0, "views": 0, "coverage": [], "lag": []} for c in components}
    size = views[0].labels.shape[::-1] if views else (0, 0)
    for view in _sample(sorted(views, key=lambda v: v.id), policy.max_views):
        size_view = view.labels.shape[::-1]
        inst = regions.instances(view.id, size_view) if regions else instances(obs, view.id, size_view)
        if inst is None:
            continue
        silhouette = renderer.silhouette(view.K, view.T_CO, view.labels.shape[::-1])
        seen = {}
        for c in components:
            mine = inst == c
            if mine.sum() >= policy.min_view_fraction * inst.size:
                seen[c] = float((silhouette & mine).sum() / mine.sum())
        best = max(seen.values(), default=None)
        for c, coverage in seen.items():
            per[c]["views"] += 1
            per[c]["trusted_views"] += view.id in trusted
            if view.id in trusted:
                per[c]["coverage"].append(coverage)
            if len(seen) > 1:
                per[c]["lag"].append(best - coverage)       # in time order (view ids are frame ids)
    pts = regions.owner if regions else point_components(obs, sfm, size) if size[0] else np.zeros(len(sfm.points), np.uint8)
    spans = track_spans(sfm)
    span_rate = {}
    for c in components:
        own = spans[pts == c]
        own = own[own >= 0]
        span_rate[c] = (float(np.percentile(own, 90)) / max(per[c]["views"], 1)) if len(own) else None
    # Only objects with enough evidence set the reference (one seen in five views has short spans and few views).
    sound = [c for c in components if span_rate[c] is not None and per[c]["trusted_views"] >= policy.min_views
             and int((pts == c).sum()) >= policy.min_points]
    best_rate = max((span_rate[c] for c in sound), default=None)
    report = {"policy": policy.__dict__, "components": {}}
    lacking, moved = [], []
    for c in components:
        cov, lag = per[c]["coverage"], np.asarray(per[c]["lag"])
        record = {"views": per[c]["views"], "trusted_views": per[c]["trusted_views"], "points": int((pts == c).sum()),
                  "coverage_median": float(np.median(cov)) if cov else None,
                  "coverage_p10": float(np.percentile(cov, 10)) if cov else None,
                  "lag_views": int(len(lag)),
                  "lagging_share": float((lag > policy.max_lag).mean()) if len(lag) else None,
                  "lag_p90": float(np.percentile(lag, 90)) if len(lag) else None,
                  "longest_lag_run": _longest_run(lag > policy.max_lag),
                  "track_span_rate": span_rate[c],
                  "track_span_ratio": (span_rate[c] / best_rate) if c in sound and best_rate else None}
        report["components"][str(c)] = record
        if record["trusted_views"] < policy.min_views or record["points"] < policy.min_points:
            lacking.append(c)
        elif ((record["lagging_share"] is not None and record["lagging_share"] > policy.max_lagging_share)
              or record["longest_lag_run"] >= policy.max_lag_run
              or (record["track_span_ratio"] is not None and record["track_span_ratio"] < policy.min_track_span_ratio)
              or record["coverage_median"] < policy.min_coverage):
            moved.append(c)
    report["verdict"] = "not_rigid" if moved else "not_enough_evidence" if lacking else "rigid"
    report["moved"], report["lacking"] = moved, lacking
    return report


def track_spans(sfm) -> np.ndarray:
    """Per pose-solve point: how many registered views lie between its first and last observation (-1: none)."""
    rank = {fid: i for i, fid in enumerate(sorted(sfm.poses))}
    lo = np.full(len(sfm.points), np.iinfo(np.int64).max)
    hi = np.full(len(sfm.points), -1)
    for fid, (_, idx) in sfm.observations.items():
        if fid not in rank or not len(idx):
            continue
        idx = np.asarray(idx, np.int64)
        np.minimum.at(lo, idx, rank[fid])
        np.maximum.at(hi, idx, rank[fid])
    return np.where(hi >= 0, hi - lo, -1)


def audit_shared_pose(obs, sfm, components, *, regions=None):
    """Check each seed region against the same metric pose, throughout the scan.

    Use long-lived landmarks so a new set fitted after motion cannot by itself
    certify that interval. Depth samples are independent of RGB triangulation.
    """
    from .scale import sample_depth

    scan = [f.id for f in obs.frames if f.phase == "scan"]
    if not scan:
        scan = [f.id for f in obs.frames]
    spans = track_spans(sfm)
    long_track = spans >= max(8, int(.20 * len(sfm.poses)))
    windows = []
    lacking = set()
    if len(scan) < 24:
        lacking.update(components)
    for group in np.array_split(scan, max(1, int(np.ceil(len(scan) / 12)))):
        evidence = {c: [] for c in components}
        for fid in group:
            if fid not in sfm.poses or fid not in sfm.observations:
                continue
            sensor = obs.depth(fid)
            inst = None if regions else instances(obs, fid, sfm.size)
            if sensor is None or (regions is None and inst is None):
                continue
            xy, idx = sfm.observations[fid]
            good = long_track[idx] & (sfm.point_error_px[idx] <= 2.)
            xy, idx = xy[good], idx[good]
            uv = np.rint(xy).astype(int)
            inside = ((uv >= 0).all(axis=1) & (uv < sfm.size).all(axis=1))
            xy, idx, uv = xy[inside], idx[inside], uv[inside]
            z = sample_depth(sensor["depth"], sensor["K"], xy, sfm.K)
            rays = np.column_stack((xy, np.ones(len(xy)))) @ np.linalg.inv(sfm.K).T
            T = sfm.poses[fid]
            predicted = sfm.points[idx] @ T[:3, :3].T + T[:3, 3]
            mm = 1000 * np.linalg.norm(predicted - rays * z[:, None], axis=1)
            region = regions.owner[idx] if regions else inst[uv[:, 1], uv[:, 0]]
            for c in components:
                samples = mm[(region == c) & np.isfinite(mm)]
                if len(samples) >= 8:
                    evidence[c].append(float(np.median(samples)))
        measurements = {}
        for c, values in evidence.items():
            score = float(np.percentile(values, 75)) if len(values) >= 3 else None
            measurements[str(c)] = {"frames": len(values), "surface_error_mm": score}
            bracketed = bool(len(group) and score is None and regions is not None
                             and regions.check_bracketed_window(group, c))
            measurements[str(c)]["bracketed_depth"] = bracketed
            if (score is None and not bracketed) or (score is not None and score > 5):
                lacking.add(c)
            # A mismatch with the shared pose can also be a bad pose or depth.
            # Only the independent relative-motion checks assign "not rigid".
        windows.append({"frames": [int(fid) for fid in group], "selections": measurements})
    return {"windows": windows, "lacking": sorted(lacking)}


def _longest_run(flags) -> int:
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return int(best)


def refuse_if_needed(verdict: dict, names: dict[int, str]) -> None:
    """NotReconstructable for the two outcomes that are not "rigid"."""
    def listed(cs):
        return ", ".join(f"object {c} ({names.get(c, '?')})" for c in cs)

    if verdict["verdict"] == "not_rigid":
        raise NotReconstructable(
            f"The selected objects moved relative to each other ({listed(verdict['moved'])} did not follow the others); "
            "tapped objects are scanned as one rigid object. Keep them fixed together, or select one object")
    if verdict["verdict"] == "not_enough_evidence":
        raise NotReconstructable(
            f"It could not be verified that all selected objects moved together ({listed(verdict['lacking'])} is seen "
            "in too few trusted views or carries too little surface detail). Record more textured, overlapping views "
            "of every selected object")


def select_parts(obs, vertices, faces, trusted_views, segment: int, components: list[int],
                 policy: Policy = Policy(), *, regions=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """(vertices, faces, kept vertex indices, report): every connected part whose outline lies on the selected
    objects' pixels, each assigned to the component it covers most. Raises NotReconstructable when a selected object
    keeps no part."""
    import trimesh

    from .render import MeshRenderer

    mesh = trimesh.Trimesh(vertices, faces, process=False)
    labels_ = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(faces))
    parts = []
    sample = _sample(trusted_views, policy.max_part_views)
    maps = [(v, regions.instances(v.id, v.labels.shape[::-1]) if regions else instances(obs, v.id, v.labels.shape[::-1]))
            for v in sample]
    crumbs = 0
    for k in range(int(labels_.max()) + 1 if len(labels_) else 0):
        f_idx = np.flatnonzero(labels_ == k)
        if len(f_idx) < policy.min_part_faces:
            crumbs += 1
            continue
        used = np.unique(faces[f_idx])
        remap = np.full(len(vertices), -1, np.int64)
        remap[used] = np.arange(len(used))
        renderer = MeshRenderer(vertices[used], remap[faces[f_idx]])
        on, owner = [], np.zeros(max(components) + 1, float)
        for view, inst in maps:
            sil = renderer.silhouette(view.K, view.T_CO, view.labels.shape[::-1])
            if sil.sum() < 10:
                continue
            on.append(float(((view.labels == segment) & sil).sum() / sil.sum()))
            if inst is not None:
                owner += np.bincount(inst[sil].ravel(), minlength=len(owner))[:len(owner)]
        owner[0] = 0
        score = float(np.median(on)) if on else 0.0
        parts.append({"part": k, "faces": int(len(f_idx)), "area": float(mesh.area_faces[f_idx].sum()),
                      "on_selected": score, "component": int(np.argmax(owner)) if owner.any() else 0,
                      "kept": bool(on and score >= policy.min_part_on_object and owner.any())})
    keep_faces = np.isin(labels_, [p["part"] for p in parts if p["kept"]])
    f_keep = np.asarray(faces)[keep_faces]
    used = np.unique(f_keep)
    remap = np.full(len(vertices), -1, np.int64)
    remap[used] = np.arange(len(used))
    kept_v, kept_f = np.asarray(vertices)[used], remap[f_keep]
    # Preservation is judged on each object's own pixels: how much of it the delivered mesh still covers. A crumb
    # inside an object's outline would pass a test on the parts alone (review, 2026-11-19).
    coverage = {c: [] for c in components}
    if len(kept_f):
        renderer = MeshRenderer(kept_v, kept_f)
        for view, inst in maps:
            if inst is None:
                continue
            sil = renderer.silhouette(view.K, view.T_CO, view.labels.shape[::-1])
            for c in components:
                mine = inst == c
                if mine.sum() >= policy.min_view_fraction * inst.size:
                    coverage[c].append(float((sil & mine).sum() / mine.sum()))
    kept_coverage = {str(c): (float(np.median(v)) if v else None) for c, v in coverage.items()}
    lost = [c for c in components if not coverage[c] or np.median(coverage[c]) < policy.min_kept_coverage]
    report = {"parts": parts, "crumbs_dropped": crumbs, "lost": lost, "kept_coverage_median": kept_coverage,
              "area_by_component": {str(c): float(sum(p["area"] for p in parts if p["kept"] and p["component"] == c))
                                    for c in components}}
    if lost:
        raise NotReconstructable(
            f"Selected object(s) {', '.join(map(str, lost))} are largely missing from the model (it covers less than "
            f"{policy.min_kept_coverage:.0%} of their own pixels); the model is not delivered without them. Record every "
            "selected object from more directions")
    return kept_v, kept_f, used, report
