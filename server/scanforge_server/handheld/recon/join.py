"""Verified joining of passes (docs/SCAN-MODES.md, milestone 4): a flip pass and the pass before it, one model.

Each pass is its own recording and its own job, reconstructed on its own in its own frame, with its own calibration
(a pass is one calibration group: SCAN-MODES.md section 2, "a focus change starts a new pass"). Joining happens on
the two finished models, never on their raw views, so neither pass's poses or calibration change.

1. **Measured surface only.** Each model contributes the surface its own views measured (support classes stereo,
   depth, outline); prior and unobserved surface never align anything.
2. **Global search.** The object was turned over, so the rotation between the passes is arbitrary. Candidate
   rotations are the 24 axis assignments of the two surfaces' principal axes plus an even spread of rotations; each
   is scored after a short trimmed ICP, and the best few are refined fully (with one scale ratio, bounded: both
   passes are metric through the depth sensor).
3. **Verification.** A join is accepted only when
   - enough of the smaller pass's measured surface lies on the other within ``tolerance`` (overlap),
   - their distance there is small (residual), the scale ratio is near one, and
   - no clearly different alignment (another rotation by more than ``distinct_deg``) fits almost as well. A
     symmetric shape (a plain box, a cylinder) has several such alignments: the join is refused as ambiguous, never
     guessed. Colour could tell them apart; this step does not use it.
4. **Merge.** The first pass is kept whole; the second contributes only measured surface the first did not measure
   (farther than ``tolerance`` from it), so nothing is doubled and nothing is made up.

Units are metres in the first pass's object frame.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .errors import NotReconstructable

MEASURED = (1, 2, 3)                      # export.py support classes: silhouette, stereo, depth


@dataclass(frozen=True)
class JoinConfig:
    samples: int = 6000                   # measured surface points per pass for the search
    tolerance: float = 0.0015             # metres: on the other pass's surface
    min_overlap: float = 0.25             # share of the smaller pass's measured surface that must lie on the other
    max_residual: float = 0.0008          # metres, median distance of the overlapping points
    max_scale_error: float = 0.03
    distinct_deg: float = 15.0            # a solution rotated this much from the best is a different alignment
    ambiguity_ratio: float = 0.85         # a different alignment with this share of the best overlap: ambiguous
    spread: int = 288                     # evenly spread candidate rotations besides the principal-axis ones
    refine: int = 6                       # candidates refined fully
    hull_voxel: float = 0.001             # metres, voxels of the outline shapes for the free-space check
    max_contradiction: float = 0.03       # share of a pass's measured surface allowed outside the other's outline shape


def measured_samples(vertices, faces, vertex_class, count: int, seed: int = 0):
    """(points, normals) sampled on faces whose three vertices were measured."""
    V = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64)
    cls = np.asarray(vertex_class)
    keep = np.isin(cls[F], MEASURED).all(axis=1)
    F = F[keep]
    if not len(F):
        return np.zeros((0, 3)), np.zeros((0, 3))
    tri = V[F]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(F), size=count, p=area / area.sum())
    r1, r2 = rng.random(count), rng.random(count)
    s = np.sqrt(r1)
    points = (1 - s)[:, None] * tri[pick, 0] + (s * (1 - r2))[:, None] * tri[pick, 1] + (s * r2)[:, None] * tri[pick, 2]
    normals = cross[pick] / np.maximum(np.linalg.norm(cross[pick], axis=1, keepdims=True), 1e-18)
    return points, normals


def principal_rotations(a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
    """The 24 proper rotations taking b's principal axes onto a's in every assignment and direction."""
    def axes(p):
        return np.linalg.svd(p - p.mean(0), full_matrices=False)[2]          # rows: principal directions

    A, B = axes(a), axes(b)
    out = []
    import itertools

    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.diag(signs) @ B[list(perm)]                                  # b-frame axes, reordered
            R = A.T @ M
            if np.linalg.det(R) > 0:
                out.append(R)
    return out


def spread_rotations(count: int, seed: int = 7) -> list[np.ndarray]:
    return list(Rotation.random(count, random_state=seed).as_matrix())


def icp(src: np.ndarray, tree: cKDTree, dst: np.ndarray, R: np.ndarray, t: np.ndarray, *, iterations: int,
        trim: float, scale: bool = False, max_scale_error: float = 0.03):
    """Trimmed point-to-point ICP of src onto dst; returns (s, R, t)."""
    s = 1.0
    for _ in range(iterations):
        moved = s * src @ R.T + t
        d, j = tree.query(moved)
        keep = d <= np.quantile(d, trim)
        if keep.sum() < 10:
            break
        p, q = src[keep], dst[j[keep]]
        mp, mq = p.mean(0), q.mean(0)
        P, Q = p - mp, q - mq
        U, S, Vt = np.linalg.svd(Q.T @ P)
        D = np.eye(3)
        D[2, 2] = np.sign(np.linalg.det(U @ Vt))
        R = U @ D @ Vt
        if scale:
            s = float(np.clip(np.trace(np.diag(S) @ D) / (P ** 2).sum(), 1 - max_scale_error, 1 + max_scale_error))
        t = mq - s * R @ mp
    return s, R, t


def icp_plane(src, tree, dst, normals, s, R, t, *, iterations: int, trim: float):
    """Point-to-plane refinement (scale kept): small rotations and a translation, linearised each step."""
    for _ in range(iterations):
        moved = s * src @ R.T + t
        d, j = tree.query(moved)
        keep = d <= np.quantile(d, trim)
        p, q, n = moved[keep], dst[j[keep]], normals[j[keep]]
        A = np.hstack([np.cross(p, n), n])
        b = -((p - q) * n).sum(1)
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        dR = Rotation.from_rotvec(x[:3]).as_matrix()
        R, t = dR @ R, dR @ t + x[3:]
        if np.linalg.norm(x[:3]) < 1e-7 and np.linalg.norm(x[3:]) < 1e-8:
            break
    return s, R, t


def overlap(src, tree, s, R, t, tolerance, dst=None, normals=None):
    """(share of src within ``tolerance`` of dst, median distance there). With dst normals the distance is to the
    surface (point to plane), not to the nearest sample, so it is not limited by the sample spacing."""
    moved = s * src @ R.T + t
    d, j = tree.query(moved)
    on = d <= tolerance
    if not on.any():
        return 0.0, float("inf")
    if normals is not None:
        return float(on.mean()), float(np.median(np.abs(((moved[on] - dst[j[on]]) * normals[j[on]]).sum(1))))
    return float(on.mean()), float(np.median(d[on]))


def angle_deg(R1, R2) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1))))


class Hull:
    """A pass's outline shape (closed; it contains the object: everything outside it was seen empty), as a filled
    voxel grid, dilated by the tolerance."""

    def __init__(self, vertices, faces, voxel: float, tolerance: float):
        import trimesh
        from scipy import ndimage

        grid = trimesh.Trimesh(vertices, faces, process=False).voxelized(voxel).fill()
        self.matrix = ndimage.binary_dilation(grid.matrix, iterations=max(1, int(np.ceil(tolerance / voxel))))
        self.inverse = np.linalg.inv(grid.transform)

    def outside(self, points: np.ndarray) -> np.ndarray:
        ijk = np.rint(points @ self.inverse[:3, :3].T + self.inverse[:3, 3]).astype(int)
        inside = np.all((ijk >= 0) & (ijk < np.array(self.matrix.shape)), axis=1)
        out = np.ones(len(points), bool)
        out[inside] = ~self.matrix[ijk[inside, 0], ijk[inside, 1], ijk[inside, 2]]
        return out


def contradiction(a_pts, b_pts, hull_a, hull_b, s, R, t) -> float:
    """The larger of: share of B's measured points outside A's outline shape, and of A's outside B's (both aligned)."""
    if hull_a is None or hull_b is None:
        return 0.0
    moved_b = s * b_pts @ R.T + t
    back_a = ((a_pts - t) @ R) / s
    return float(max(hull_a.outside(moved_b).mean(), hull_b.outside(back_a).mean()))


def register(a_pts, b_pts, config: JoinConfig, hull_a=None, hull_b=None, a_normals=None):
    """All refined solutions (sorted best first): dicts with s, R, t, overlap, residual."""
    tree = cKDTree(a_pts)
    sub = b_pts[np.random.default_rng(1).choice(len(b_pts), min(800, len(b_pts)), replace=False)]
    coarse = []
    for R in principal_rotations(a_pts, b_pts) + spread_rotations(config.spread):
        t = a_pts.mean(0) - R @ b_pts.mean(0)
        s, R2, t2 = icp(sub, tree, a_pts, R, t, iterations=8, trim=0.7)
        coarse.append((overlap(sub, tree, s, R2, t2, 2 * config.tolerance)[0], R2, t2))
    coarse.sort(key=lambda c: -c[0])
    chosen = []
    for score, R, t in coarse:                       # the best few distinct starts
        if all(angle_deg(R, c[1]) > config.distinct_deg / 2 for c in chosen):
            chosen.append((score, R, t))
        if len(chosen) >= config.refine:
            break
    solutions = []
    for _, R, t in chosen:
        s, R2, t2 = icp(b_pts, tree, a_pts, R, t, iterations=40, trim=0.8, scale=True,
                        max_scale_error=config.max_scale_error)
        s, R2, t2 = icp(b_pts, tree, a_pts, R2, t2, iterations=20, trim=0.6, scale=True,
                        max_scale_error=config.max_scale_error)
        if a_normals is not None:
            s, R2, t2 = icp_plane(b_pts, tree, a_pts, a_normals, s, R2, t2, iterations=30, trim=0.6)
        share, residual = overlap(b_pts, tree, s, R2, t2, config.tolerance, a_pts, a_normals)
        solutions.append({"s": s, "R": R2, "t": t2, "overlap": share, "residual": residual,
                          "contradiction": contradiction(a_pts, b_pts, hull_a, hull_b, s, R2, t2)})
    # Consistent with both outline shapes first (free space is evidence), then the most overlap.
    solutions.sort(key=lambda x: (x["contradiction"] > config.max_contradiction, -x["overlap"], x["residual"]))
    return solutions


def join(first: dict, second: dict, config: JoinConfig | None = None) -> dict:
    """Join two passes. Each is {"vertices", "faces", "vertex_class", optional "hull": {"vertices", "faces"}} in its
    own object frame (metres); "hull" is the pass's closed outline shape (pipeline ``outline_shape.npz``), without
    which the free-space check is skipped and the report says so. Returns
    {"vertices", "faces", "vertex_class", "pass_of_vertex", "T_first_second" (4x4, scale in the rotation block),
    "report"}; NotReconstructable when the join cannot be verified."""
    config = config or JoinConfig()
    a_pts, a_normals = measured_samples(first["vertices"], first["faces"], first["vertex_class"], config.samples,
                                        seed=11)
    b_pts, _ = measured_samples(second["vertices"], second["faces"], second["vertex_class"], config.samples, seed=12)
    if len(a_pts) < 100 or len(b_pts) < 100:
        raise NotReconstructable("A pass has too little measured surface to be joined.")
    hulls = [None, None]
    for k, data in enumerate((first, second)):
        if data.get("hull") is not None:
            hulls[k] = Hull(data["hull"]["vertices"], data["hull"]["faces"], config.hull_voxel, config.tolerance)
    checked = all(h is not None for h in hulls)
    solutions = register(a_pts, b_pts, config, *hulls, a_normals=a_normals)
    best = solutions[0]
    # A rival is a clearly different alignment that is just as consistent with both outline shapes.
    rivals = [s for s in solutions[1:] if angle_deg(s["R"], best["R"]) > config.distinct_deg
              and s["contradiction"] <= config.max_contradiction]
    rival = rivals[0] if rivals else None
    report = {"config": asdict(config), "overlap": best["overlap"], "residual_mm": best["residual"] * 1000,
              "scale_ratio": best["s"], "contradiction": best["contradiction"], "outline_shapes_checked": checked,
              "rival": None if rival is None else {"overlap": rival["overlap"], "residual_mm": rival["residual"] * 1000,
                                                   "angle_deg": angle_deg(rival["R"], best["R"])},
              "solutions": [{"overlap": s["overlap"], "residual_mm": s["residual"] * 1000,
                             "contradiction": s["contradiction"],
                             "angle_from_best_deg": angle_deg(s["R"], best["R"])} for s in solutions]}
    if best["contradiction"] > config.max_contradiction:
        raise NotReconstructable(
            f"The passes could not be joined: every alignment puts {best['contradiction']:.0%} or more of one pass's "
            "measured surface where the other pass saw empty space.")
    if best["overlap"] < config.min_overlap:
        raise NotReconstructable(
            f"The passes could not be joined: at best {best['overlap']:.0%} of the second pass's measured surface lies "
            f"on the first (at least {config.min_overlap:.0%} needed). Both passes must show some of the same sides.",
            ) from None
    if best["residual"] > config.max_residual:
        raise NotReconstructable(f"The passes could not be joined: where they overlap they are a median "
                                 f"{best['residual'] * 1000:.1f} mm apart.")
    if abs(best["s"] - 1) >= config.max_scale_error * 0.999:
        raise NotReconstructable("The passes could not be joined: their scales disagree.")
    if rival is not None and rival["overlap"] >= config.ambiguity_ratio * best["overlap"]:
        raise NotReconstructable(
            f"The passes could not be joined unambiguously: the shape fits the other pass in two ways "
            f"{angle_deg(rival['R'], best['R']):.0f} degrees apart almost equally well ({rival['overlap']:.0%} against "
            f"{best['overlap']:.0%}). A symmetric shape needs a feature that tells its sides apart.")
    T = np.eye(4)
    T[:3, :3] = best["s"] * best["R"]
    T[:3, 3] = best["t"]
    VA, FA, CA = (np.asarray(first[k]) for k in ("vertices", "faces", "vertex_class"))
    VB, FB, CB = (np.asarray(second[k]) for k in ("vertices", "faces", "vertex_class"))
    VB = VB @ T[:3, :3].T + T[:3, 3]
    measured_a = np.isin(CA[FA], MEASURED).all(axis=1)
    tri = VA[FA[measured_a]]
    dense = np.concatenate([tri.mean(1), tri[:, 0], tri[:, 1], tri[:, 2]])
    near = cKDTree(dense).query(VB[FB].mean(1))[0] <= config.tolerance
    add = np.isin(CB[FB], MEASURED).all(axis=1) & ~near
    FB = FB[add]
    # The first pass's unmeasured (or prior-filled) surface where the second measured it gives way.
    replaced = np.zeros(len(FA), bool)
    if len(FB):
        guessed = ~measured_a
        added = VB[FB].mean(1)
        replaced[guessed] = cKDTree(added).query(VA[FA[guessed]].mean(1))[0] <= 3 * config.tolerance
    FA = FA[~replaced]
    used = np.unique(FB)
    remap = np.full(len(VB), -1, np.int64)
    remap[used] = np.arange(len(used)) + len(VA)
    vertices = np.concatenate([VA, VB[used]])
    faces = np.concatenate([FA, remap[FB]])
    vertex_class = np.concatenate([CA, CB[used]])
    pass_of_vertex = np.concatenate([np.zeros(len(VA), np.uint8), np.ones(len(used), np.uint8)])
    report["merge"] = {"first_faces": int(len(FA)), "first_unmeasured_faces_replaced": int(replaced.sum()),
                       "second_faces_added": int(len(FB)),
                       "second_faces_measured": int(np.isin(CB[np.asarray(second["faces"])], MEASURED).all(axis=1).sum())}
    return {"vertices": vertices, "faces": faces, "vertex_class": vertex_class, "pass_of_vertex": pass_of_vertex,
            "second_vertices": used, "T_first_second": T, "report": report}
