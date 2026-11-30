"""Do two selected objects move together? The verdict from per-object camera poses (docs/SCAN-MODES.md, milestone 2
redesign; decisions in the experiment folder's DECISIONS-AB.md).

Each object was posed on its own pixels (T_A(t), T_B(t): object -> camera, metres from each object's own depth
scale). If B is rigidly attached to A, every point p of B lands at one place in A's frame at every frame:

    Q_t(p) = R_A(t)^T (alpha (R_B(t) p + t_B(t)) - t_A(t))

with alpha one constant correcting the ratio of the two depth scales (bounded by their stated uncertainty, never
time-varying). The test compares where B's surface points land:

- the frames of the scan are cut into consecutive windows; a window is "audited" when enough frames are posed in
  both solves, "exempt" when the two objects are not both visible in enough of its frames (one behind the other,
  out of view), and "missing" when they are visible but not posed - missing windows mean not enough evidence, or,
  with ``missing_policy="gap"``, a gap like an exempt one whose frames the model must not use (``audited_frames``);
- inside an audited window the landing places are summarised point by point (median over its frames);
- inter: the largest displacement between any two audited windows (a quantile over B's points), so a drift, a
  knock or a move-and-return between windows shows at full size; there is no per-window reset;
- intra: the spread of single frames around their window, so a quick move inside one window shows too.

Verdict: "not_rigid" when inter or intra reaches ``moved_mm``; "rigid" when both stay below ``rigid_mm`` AND the
evidence is sufficient (frames, viewing span of each object, every co-visible window audited, exempt runs bracketed
and short); otherwise "not_enough_evidence". The band between the two tolerances is not enough evidence too.

Pure numpy; the caller supplies poses, trusted frames, visibility and B's points. No stage imports it yet."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

RIGID, NOT_RIGID, UNKNOWN = "rigid", "not_rigid", "not_enough_evidence"


@dataclass(frozen=True)
class RigidityConfig:
    rigid_mm: float
    moved_mm: float
    window_frames: int = 12             # scan frames per audit window (0.4 s at 30 fps)
    min_covisible_frames: int = 4       # a window with fewer frames showing both objects is exempt
    min_common_per_window: int = 3      # frames posed (and trusted) in both solves for a window to be audited
    max_exempt_fraction: float = 0.3    # the longest run of exempt windows, as a share of all windows
    # A window where both objects are visible but not posed in both: "refuse" (not enough evidence), or "gap": it
    # counts like an exempt window, and the caller must then keep every selected object's pixels of the frames
    # outside ``audited_frames`` out of the model (they were never checked).
    missing_policy: str = "refuse"
    # Exempt (or gap) windows before the first or after the last audited window are bracketed by nothing: what the
    # second object did there is unchecked. Refused unless allowed (decided on dev data; challenge 2026-11-22).
    allow_edge_gaps: bool = False
    min_common_frames: int = 20
    min_audited_windows: int = 3
    min_span_deg: float = 60.0          # each object must be seen over at least this turn of the camera
    point_quantile: float = 95.0        # over B's points
    frame_quantile: float = 90.0        # intra: over the frames of a window
    max_points: int = 400
    alpha_k: float = 3.0                # alpha may move this many combined standard errors of the two scales ...
    alpha_floor: float = 0.03           # ... but at least this much
    alpha_cap: float = 0.15             # ... and never more
    # Temporal continuity of each object's own poses (a hand-held capture moves smoothly at video rate): a frame
    # whose camera rotation, relative to the object, departs from the median of its neighbours (within
    # smooth_reach frames on either side, same unbroken run) by more than smooth_deg is not used. 0 switches it off.
    smooth_deg: float = 0.0
    smooth_reach: int = 3
    # Frame consistency inside a window: a frame whose landing places lie more than rigid_mm from the window's
    # median is dropped (not audited, so the model must not use it); a window that loses more than this share of
    # its frames is "unsettled" and refuses the scan (never a gap: a short move must not pass by being dropped).
    # None switches it off.
    max_rejected_share: float | None = None


def _angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def view_span_deg(poses: dict, frames) -> float:
    """Largest relative rotation between the camera's views of one object over ``frames`` (gauge free)."""
    R = [np.asarray(poses[f])[:3, :3] for f in frames]
    if len(R) < 2:
        return 0.0
    step = max(1, len(R) // 40)
    sub = R[::step]
    return max(_angle_deg(a.T @ b) for i, a in enumerate(sub) for b in sub[i + 1:])


def smooth_frames(poses: dict, reach: int, max_deg: float) -> set:
    """Frames whose rotation agrees with the chordal median of their neighbours' (within ``reach`` frame ids on
    either side, not across a gap of unposed frames) to ``max_deg``. Frames with no neighbour are kept."""
    ids = sorted(poses)
    keep = set()
    for n, f in enumerate(ids):
        near = [g for g in ids[max(0, n - reach):n + reach + 1] if g != f and abs(g - f) <= reach]
        if not near:
            keep.add(f)
            continue
        M = sum(np.asarray(poses[g])[:3, :3] for g in near)
        U, _, Vt = np.linalg.svd(M)
        mean = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        if _angle_deg(mean.T @ np.asarray(poses[f])[:3, :3]) <= max_deg:
            keep.add(f)
    return keep


# Depth agreement of a per-object pose (measured 2026-11-22 on dev fixtures with truth masks): frames whose pose is
# wrong by 5-180 deg put the object's own points at depths 11-36 % away from the depth sensor's (median per frame),
# correct frames within 1.9 %. Real recordings' per-frame scales spread up to 2.4 % (MAD, scale.py), so the limit is
# 6 %: 2.5 x that, about half the smallest wrong-pose disagreement.
DEPTH_AGREEMENT = 0.06


def depth_agreement(obs, sfm, metres_per_unit: float, *, max_error_px: float = 2.0, min_points: int = 10) -> dict:
    """{frame id: |median(sensor depth / pose depth) - 1|} over the object's own observed points; frames without
    enough depth samples are left out (no evidence either way)."""
    from .scale import sample_depth

    good = sfm.point_error_px <= max_error_px
    out = {}
    for fid, T in sfm.poses.items():
        sensor = obs.depth(fid)
        if sensor is None:
            continue
        xy, index = sfm.observations[fid]
        keep = good[index]
        if keep.sum() < min_points:
            continue
        z = (sfm.points[index[keep]] @ T[:3, :3].T + T[:3, 3])[:, 2] * metres_per_unit
        z_sensor = sample_depth(sensor["depth"], sensor["K"], xy[keep], sfm.K)
        valid = np.isfinite(z_sensor) & (z > 0)
        if valid.sum() < min_points:
            continue
        out[int(fid)] = float(abs(np.median(z_sensor[valid] / z[valid]) - 1))
    return out


def sample_points(points: np.ndarray, max_points: int) -> np.ndarray:
    """B's points without the outer 2.5 % on each axis, thinned evenly (deterministic)."""
    P = np.asarray(points, float)
    if len(P) == 0:
        return P
    lo, hi = np.percentile(P, 2.5, axis=0), np.percentile(P, 97.5, axis=0)
    P = P[np.all((P >= lo) & (P <= hi), axis=1)]
    if len(P) > max_points:
        P = P[np.linspace(0, len(P) - 1, max_points).round().astype(int)]
    return P


def _landing(TA: np.ndarray, TB: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(u, v): Q(p) = alpha * u + v for every point of P."""
    RA, tA = TA[:3, :3], TA[:3, 3]
    u = (P @ TB[:3, :3].T + TB[:3, 3]) @ RA           # R_A^T (R_B p + t_B), row-vector form
    v = -(RA.T @ tA)
    return u, np.broadcast_to(v, u.shape)


def fit_alpha(U: np.ndarray, V: np.ndarray, bound: float, iterations: int = 5) -> float:
    """The constant scale ratio that makes the landing places most constant over frames (robust, bounded).
    U, V: frames x points x 3."""
    weights = np.ones(U.shape[0])
    alpha = 1.0
    for _ in range(iterations):
        w = weights[:, None, None] / weights.sum()
        Uc = U - (w * U).sum(0)
        Vc = V - (w * V).sum(0)
        den = float((w * Uc * Uc).sum())
        alpha = 1.0 if den <= 0 else float(np.clip(-(w * Uc * Vc).sum() / den, 1 - bound, 1 + bound))
        Q = alpha * U + V
        r = np.linalg.norm(Q - (w * Q).sum(0), axis=2).mean(1)          # per frame
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        weights = np.where(r <= np.median(r) + 2.5 * s, 1.0, (np.median(r) + 2.5 * s) / np.maximum(r, 1e-12))
    return alpha


def verdict(scan_frames, covisible, poses_a: dict, poses_b: dict, trusted_a, trusted_b, points_b: np.ndarray,
            config: RigidityConfig, scale_se: tuple[float, float] = (0.0, 0.0)) -> dict:
    """See the module doc. ``scan_frames``: frame ids of the captured scan in time order; ``covisible``: ids where
    both objects are visible; poses: frame id -> 4x4 object->camera in metres; ``points_b``: B's surface points in
    B's frame (metres); ``scale_se``: relative standard errors of the two depth scales."""
    cfg = config
    frames = list(scan_frames)
    covisible = set(covisible)
    if cfg.smooth_deg > 0:
        trusted_a = set(trusted_a) & smooth_frames(poses_a, cfg.smooth_reach, cfg.smooth_deg)
        trusted_b = set(trusted_b) & smooth_frames(poses_b, cfg.smooth_reach, cfg.smooth_deg)
    common = [f for f in frames if f in trusted_a and f in trusted_b and f in poses_a and f in poses_b]
    reasons: list[str] = []
    out = {"config": asdict(cfg), "scan_frames": len(frames), "common_frames": len(common)}

    P = sample_points(points_b, cfg.max_points)
    out["points"] = int(len(P))
    if len(P) < 20:
        return {**out, "verdict": UNKNOWN, "reasons": ["too few surface points on the second object"]}

    # windows and their status
    windows = []
    for k in range(0, len(frames), cfg.window_frames):
        chunk = frames[k:k + cfg.window_frames]
        mine = [f for f in chunk if f in set(common)]
        vis = sum(f in covisible for f in chunk)
        status = ("audited" if len(mine) >= cfg.min_common_per_window else
                  "exempt" if vis < cfg.min_covisible_frames else "missing")
        windows.append({"first": chunk[0], "last": chunk[-1], "covisible": vis, "common": mine, "status": status})
    audited = [w for w in windows if w["status"] == "audited"]
    out["windows"] = [{k: (len(v) if k == "common" else v) for k, v in w.items()} for w in windows]

    # the landing places, with one constant scale ratio
    used = [f for w in audited for f in w["common"]]
    if len(audited) < 2:
        return {**out, "verdict": UNKNOWN, "reasons": ["fewer than two windows posed in both solves"]}
    UV = [_landing(np.asarray(poses_a[f]), np.asarray(poses_b[f]), P) for f in used]
    U, V = np.stack([u for u, _ in UV]), np.stack([v for _, v in UV])
    bound = float(np.clip(cfg.alpha_k * np.hypot(*scale_se), cfg.alpha_floor, cfg.alpha_cap))
    alpha = fit_alpha(U, V, bound)
    Q = dict(zip(used, alpha * U + V))
    out["alpha"], out["alpha_bound"] = alpha, bound

    unsettled = []
    if cfg.max_rejected_share is not None:
        for w in audited:
            stack = np.stack([Q[f] for f in w["common"]])
            centre = np.median(stack, axis=0)
            dev = np.percentile(np.linalg.norm(stack - centre, axis=2), cfg.point_quantile, axis=1) * 1000
            kept = [f for f, d in zip(w["common"], dev) if d <= cfg.rigid_mm]
            w["rejected"] = len(w["common"]) - len(kept)
            if w["rejected"] > cfg.max_rejected_share * len(w["common"]) or len(kept) < cfg.min_common_per_window:
                unsettled.append(w)
            else:
                w["common"] = kept
    out["unsettled_windows"] = [w["first"] for w in unsettled]
    rep, intra = {}, []
    for i, w in enumerate(audited):
        stack = np.stack([Q[f] for f in w["common"]])
        rep[i] = np.median(stack, axis=0)
        per_frame = np.percentile(np.linalg.norm(stack - rep[i], axis=2), cfg.point_quantile, axis=1)
        w["intra_mm"] = float(np.percentile(per_frame, cfg.frame_quantile)) * 1000
        intra.append(w["intra_mm"])
    inter, pair = 0.0, None
    for i in range(len(audited)):
        for j in range(i + 1, len(audited)):
            d = float(np.percentile(np.linalg.norm(rep[i] - rep[j], axis=1), cfg.point_quantile)) * 1000
            if d > inter:
                inter, pair = d, [audited[i]["first"], audited[j]["first"]]
    # scale-free rotation between windows (diagnostic)
    def rotation(f):
        return np.asarray(poses_a[f])[:3, :3].T @ np.asarray(poses_b[f])[:3, :3]
    mean_R = []
    for w in audited:
        M = sum(rotation(f) for f in w["common"])
        Uu, _, Vt = np.linalg.svd(M)
        mean_R.append(Uu @ np.diag([1, 1, np.sign(np.linalg.det(Uu @ Vt))]) @ Vt)
    out["rotation_between_windows_deg"] = max(_angle_deg(a.T @ b) for i, a in enumerate(mean_R) for b in mean_R[i + 1:])
    out["inter_mm"], out["inter_pair"], out["intra_mm"] = inter, pair, max(intra)
    out["windows"] = [{**ow, **({"intra_mm": w["intra_mm"]} if "intra_mm" in w else {})}
                      for ow, w in zip(out["windows"], windows)]

    out["audited_frames"] = sorted(f for w in audited if w not in unsettled for f in w["common"])
    if inter >= cfg.moved_mm or max(intra) >= cfg.moved_mm:
        return {**out, "verdict": NOT_RIGID,
                "reasons": [f"the second object moved {max(inter, max(intra)):.1f} mm relative to the first "
                            f"(at most {cfg.rigid_mm:g} mm is rigid)"]}

    # evidence for "rigid"
    if len(common) < cfg.min_common_frames:
        reasons.append(f"only {len(common)} frames posed for both objects (at least {cfg.min_common_frames})")
    span_a, span_b = view_span_deg(poses_a, common), view_span_deg(poses_b, common)
    out["span_deg"] = [span_a, span_b]
    if min(span_a, span_b) < cfg.min_span_deg:
        reasons.append(f"the objects were seen over {min(span_a, span_b):.0f} deg of turn together "
                       f"(at least {cfg.min_span_deg:g})")
    if len(audited) < cfg.min_audited_windows:
        reasons.append(f"only {len(audited)} parts of the scan show both objects posed")
    missing = [w for w in windows if w["status"] == "missing"]
    out["missing_windows"] = len(missing)
    if unsettled:
        reasons.append(f"{len(unsettled)} parts of the scan do not agree with themselves (more than "
                       f"{100 * cfg.max_rejected_share:.0f} % of their frames place the second object elsewhere)")
    if missing and cfg.missing_policy != "gap":
        reasons.append(f"{len(missing)} parts of the scan show both objects but could not be posed in both "
                       f"(first at frame {missing[0]['first']})")
    status = [w["status"] for w in windows]
    first = status.index("audited")
    last = len(status) - 1 - status[::-1].index("audited")
    runs, run = [], 0
    for k, s in enumerate(status):
        if s == "exempt" or (s == "missing" and cfg.missing_policy == "gap"):
            run += 1
        else:
            if run:
                runs.append((k - run, run))
            run = 0
    if run:
        runs.append((len(status) - run, run))
    longest = max((n for _, n in runs), default=0)
    out["longest_exempt_windows"] = longest
    if longest > cfg.max_exempt_fraction * len(windows):
        reasons.append(f"the objects were not both seen and posed for {longest} of {len(windows)} parts of the scan "
                       f"in a row")
    edge = [n for k, n in runs if k + n - 1 < first or k > last]
    if edge:
        out["unbracketed_exempt_windows"] = sum(edge)
        if not cfg.allow_edge_gaps:
            reasons.append(f"{sum(edge)} parts of the scan at its start or end were not checked with both objects posed")
    if reasons:
        return {**out, "verdict": UNKNOWN, "reasons": reasons}
    if inter < cfg.rigid_mm and max(intra) < cfg.rigid_mm:
        return {**out, "verdict": RIGID, "reasons": []}
    return {**out, "verdict": UNKNOWN,
            "reasons": [f"relative motion of {max(inter, max(intra)):.1f} mm is neither clearly rigid "
                        f"(< {cfg.rigid_mm:g} mm) nor clearly moved (>= {cfg.moved_mm:g} mm)"]}
