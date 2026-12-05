"""Generative shape prior (Hunyuan3D-Omni, point-conditioned): fills and refines what the views could not measure.

Decided in the 2026-11-17 model study (docs/RECONSTRUCTION.md "Three local models tested" and its round two; scripts
and data in ``data/experiments/models-20261117``), added to the pipeline at the user's request ("Omni strict").

What it does, after stereo (pipeline step 5) and before the surface is extracted (step 6):

1. A condition: one photo of the object (the trusted view with the largest, sharpest segment least covered by the
   hand; RGBA, alpha = the segment's label) and 2048 points sampled from the surface the views DID observe (support
   silhouette or stereo), turned upright (up = the display up the pipeline uses: gravity for a standing object, its
   guess for one turned in the hand) with the long horizontal axis along X, as the model's own examples are. Points in
   a camera frame make the model ignore them (measured).
2. Generation in a separate Python environment (``scripts/recon/shape_prior_generate.py``; the model needs its own
   dependency set and 13 GB of weights, ``scripts/recon/install_shape_prior.sh``), 8.6 GB of GPU memory, ~1 min (2026-12-05).
3. The generated shape is mapped back by the inverse of exactly the normalisation of step 1 and refined by a rigid,
   trimmed ICP onto the observed surface (scale fixed: ours is metric).
4. Strict merge of signed distance fields on the reconstruction's grid:
   - measured surface (within 1.5 mm of a stereo-supported vertex, and its inside) keeps the pipeline's field
     EXACTLY, before and after every other step;
   - outline-only surface may be carved by the prior, at most 3 mm deep, never pushed outward;
   - surface no view saw (near the untrimmed model's never-seen faces) is taken from the prior, clipped to the
     outline shape and to the free space that >= 3 stereo views agree on;
   - the outline restore (volume.keep_outline over all trusted views) puts back anything whose removal takes label
     pixels out of a view, and a final outline guard (median agreement drop <= 0.05, paired p90 <= 0.05) falls back
     to the pipeline's own field if the merged shape contradicts the outlines.
5. Vertices that the prior placed (moved > 0.3 mm from the pipeline's own surface, or filled where nothing was seen)
   get support class "prior" (4): never passed off as measured.

Measured against truth (F@1 = share of surface within 1 mm): full turn 0.7647 -> 0.7651; partial turn 0.4463 ->
0.3524 and turn_a 0.6451 -> 0.6101, both from the fill of unseen surface (the prior invents it, a median 11 mm off on
the partial turn); carve-only gave 0.7676 / 0.4534 / 0.6452, and strict intersected with the pipeline's own solid
(``prior_mode="intersect"``, the default: removals kept, additions dropped) 0.7695 / 0.4700 / 0.6557. Real ducks, held-out photo
agreement up (SSIM 0.7144 -> 0.7170 in hand, 0.7121 -> 0.7168 standing). The user judged the strict result the best
looking on the real ducks and chose it, fill included, for every capture.

A missing installation, a failed or timed-out generation, a registration that does not converge or a merge refused by
the outline guard never stop the reconstruction: the model is built without the prior and the report says why.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ...tools import Cancelled
from . import support, verify, volume as V

# Merge modes (pipeline ``prior_mode``): "intersect" = strict, then only what both it and the pipeline's own field hold
# solid (removals kept, additions dropped; the default); "carve" = outline-only carving only; "strict" = carve and fill.
MODES = ("intersect", "carve", "strict")
UPRIGHT = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])     # Z-up (display) -> Y-up (the model's examples)
PRIOR_CLASS = 4


@dataclass(frozen=True)
class PriorConfig:
    points: int = 2048                  # observed-surface points in the condition (the authors' examples use 2048)
    seed: int = 1234
    steps: int = 50
    octree: int = 512
    guidance: float = 4.5
    max_carve_m: float = 0.003          # outline-only surface may be carved at most this deep
    near_m: float = 0.0015              # "near a vertex" for the zones (measured surface frozen within this)
    unseen_reach_m: float = 0.003       # voxels this close to a never-seen face of the untrimmed model are "unseen"
    moved_m: float = 0.0003             # a vertex farther than this from the pipeline's own surface is the prior's
    timeout_s: float = 1200.0


def install_root() -> Path:
    return Path(os.environ.get("SCANFORGE_SHAPE_PRIOR_ROOT",
                               Path.home() / "ScanForgeServer" / "models" / "shape-prior")).expanduser()


def interpreter(root: Path) -> Path:
    win = root / "venv" / "Scripts" / "python.exe"
    return win if win.is_file() else root / "venv" / "bin" / "python"


def availability() -> tuple[bool, str]:
    """(usable, reason). ``SCANFORGE_SHAPE_PRIOR=off`` disables it (the test suite does, unless SCANFORGE_SLOW=1)."""
    if os.environ.get("SCANFORGE_SHAPE_PRIOR", "").lower() in ("0", "off", "false", "no"):
        return False, "disabled by SCANFORGE_SHAPE_PRIOR"
    root = install_root()
    need = [interpreter(root), root / "Hunyuan3D-Omni" / "hy3dshape",
            root / "weights" / "tencent" / "Hunyuan3D-Omni" / "model" / "pytorch_model.bin"]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        return False, "not installed (scripts/recon/install_shape_prior.sh): missing " + ", ".join(missing)
    return True, str(root)


def generator_script() -> Path:
    return Path(__file__).resolve().parents[3] / "scripts" / "recon" / "shape_prior_generate.py"


def runtime_identity() -> dict:
    """What decides whether and with what the prior runs, for the stage's revision: availability, the model code's
    commit and the weights' size (no machine paths)."""
    ok, why = availability()
    if not ok:
        return {"available": False, "reason": "disabled" if why.startswith("disabled") else "not installed"}
    root = install_root()
    head = root / "Hunyuan3D-Omni" / ".git" / "HEAD"
    weights = root / "weights" / "tencent" / "Hunyuan3D-Omni" / "model" / "pytorch_model.bin"
    return {"available": True, "code": head.read_text().strip() if head.is_file() else None,
            "weights_bytes": weights.stat().st_size}


# ----------------------------------------------------------------------------------------------- condition
def pick_frame(obs, ids, segment: int):
    """The view with the largest, sharpest segment that the hand covers least (sampled over at most 60 views)."""
    best, score = None, -1.0
    for fid in ids[:: max(1, len(ids) // 60)]:
        image, _ = obs.image(fid)
        labels = obs.labels(fid, image.shape[1::-1])
        inside = labels == segment
        if inside.sum() < 500:
            continue
        ys, xs = np.nonzero(inside)
        box = labels[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        occluded = float((box == 2).mean())
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(grey, cv2.CV_64F)[inside].var())
        s = inside.sum() * np.sqrt(sharp) * (1 - occluded) ** 4
        if s > score:
            best, score = fid, s
    return best


def condition_photo(obs, fid: int, segment: int) -> np.ndarray:
    """BGRA crop round the segment (15 % margin), alpha = the segment's label eroded by one pixel."""
    image, _ = obs.image(fid)
    inside = cv2.erode((obs.labels(fid, image.shape[1::-1]) == segment).astype(np.uint8), np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(inside)
    m = int(0.15 * max(np.ptp(xs), np.ptp(ys)))
    x0, y0 = max(0, xs.min() - m), max(0, ys.min() - m)
    x1, y1 = min(image.shape[1], xs.max() + m + 1), min(image.shape[0], ys.max() + m + 1)
    return np.dstack([image[y0:y1, x0:x1], inside[y0:y1, x0:x1] * 255]).astype(np.uint8)


def canonical_rotation(points: np.ndarray, up) -> np.ndarray:
    """Rotation object -> the model's frame: ``up`` to +Y, the long horizontal axis to +X."""
    a = np.asarray(up, float) / np.linalg.norm(up)
    z = np.array([0.0, 0.0, 1.0])
    axis, c = np.cross(a, z), float(a @ z)
    s = np.linalg.norm(axis)
    if s < 1e-12:
        Rd = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = axis / s
        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        Rd = np.eye(3) + s * Kx + (1 - c) * Kx @ Kx
    R0 = UPRIGHT @ Rd
    q = points @ R0.T
    xz = q[:, [0, 2]] - q[:, [0, 2]].mean(0)
    _, vec = np.linalg.eigh(xz.T @ xz)
    ang = np.arctan2(vec[1, -1], vec[0, -1])
    Ry = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    return Ry @ R0


def normalisation(P: np.ndarray, scale: float = 0.98):
    """(centre, k): the authors' inference.py normalisation, box centre to 0 and longest side to 2 * scale."""
    lo, hi = P.min(0), P.max(0)
    return (lo + hi) / 2, 2 * scale / float((hi - lo).max())


# ----------------------------------------------------------------------------------------------- generation
def generate(work: Path, cfg: PriorConfig, *, cancel=None) -> Path:
    """Run the generator in the prior's own environment; returns the generated mesh (normalised frame)."""
    root = install_root()
    script = generator_script()
    env = {**os.environ, "HF_HOME": str(root / "hf"), "HF_HUB_OFFLINE": "1", "PYTHONNOUSERSITE": "1"}
    cmd = [str(interpreter(root)), str(script), "--root", str(root), "--work", str(work), "--seed", str(cfg.seed),
           "--steps", str(cfg.steps), "--octree", str(cfg.octree), "--guidance", str(cfg.guidance)]
    # The generator runs on the GPU and need not give the same bytes twice from the same seed, so a result is kept
    # with the identity of its inputs (condition photo, conditioning points, generator script and settings) and reused
    # while they are unchanged (2026-11-18): an unchanged rerun of a scan then gives the same model.
    out = work / "gen_normalised.ply"
    stamp = work / "generate.inputs.sha256"
    # The generator's own code, every weight and configuration file it can load (main model, VAE, conditioning
    # encoder, scheduler, image processor, the HF cache), by path, size and date: an update at the same installation
    # path must not reuse a mesh (Sol's reviews, 2026-11-18).
    def listing(folder, keep=lambda p: True):
        folder = root / folder
        if not folder.is_dir():
            return None
        return [(p.relative_to(folder).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                for p in sorted(folder.rglob("*")) if p.is_file() and ".git" not in p.parts and keep(p)]

    digest = hashlib.sha256(repr(("prior-generate-v3", cmd[0], cmd[6:], str(root), runtime_identity(),
                                  listing("Hunyuan3D-Omni", lambda p: p.suffix in (".py", ".yaml", ".yml", ".json")),
                                  listing("weights"), listing("hf"))).encode())
    for path in (script, work / "condition.png", work / "points.npy"):
        digest.update(path.read_bytes() if path.is_file() else b"<missing>")
    fingerprint = digest.hexdigest()
    if out.is_file() and stamp.is_file() and stamp.read_text(encoding="utf-8") == fingerprint:
        return out
    stamp.unlink(missing_ok=True)
    out.unlink(missing_ok=True)
    log = open(work / "generate.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(work))
    started = time.monotonic()
    try:
        while proc.poll() is None:
            if cancel is not None and cancel.is_set():
                _stop(proc)
                raise Cancelled()
            if time.monotonic() - started > cfg.timeout_s:
                _stop(proc)
                raise RuntimeError(f"generation took longer than {cfg.timeout_s:.0f} s")
            time.sleep(0.5)
    finally:
        log.close()
    if proc.returncode != 0 or not out.is_file():
        tail = (work / "generate.log").read_text(encoding="utf-8", errors="replace")[-600:]
        raise RuntimeError(f"generator exited with {proc.returncode}: {tail}")
    stamp.write_text(fingerprint, encoding="utf-8")
    return out


def _stop(proc) -> None:
    """Kill the generator and wait for it, so its GPU memory is free before the caller goes on."""
    proc.kill()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        pass


def _check(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled()


# ----------------------------------------------------------------------------------------------- merge
def icp(src: np.ndarray, target, iters: int = 40, trim: float = 0.8):
    """Rigid T moving the target mesh onto the src points (trimmed point-to-point)."""
    import trimesh
    from scipy.spatial import cKDTree

    tp = np.asarray(trimesh.sample.sample_surface_even(target, 400_000, seed=0)[0])
    tree = cKDTree(tp)                      # built once: the target moved by T is the source moved back by T^-1
    T = np.eye(4)
    hist = []
    for _ in range(iters):
        d, j = tree.query((src - T[:3, 3]) @ T[:3, :3], workers=-1)
        keep = d <= np.quantile(d, trim)
        a, b = tp[j[keep]] @ T[:3, :3].T + T[:3, 3], src[keep]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = R, cb - R @ ca
        T = step @ T
        hist.append(float(np.median(d)))
        if len(hist) > 3 and abs(hist[-2] - hist[-1]) < 1e-7:
            break
    return T, hist


def mesh_sdf(vertices, faces, points, chunk: int = 4_000_000) -> np.ndarray:
    """Signed distance of points to a mesh (negative inside; ray-parity inside test over three rays)."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)), o3d.core.Tensor(np.asarray(faces, np.uint32)))
    out = np.empty(len(points), np.float32)
    for s in range(0, len(points), chunk):
        q = o3d.core.Tensor(np.asarray(points[s:s + chunk], np.float32))
        out[s:s + chunk] = scene.compute_signed_distance(q, nsamples=3).numpy()
    return out


class GridSdf:
    """``mesh_sdf`` on the voxel grid (point ``i`` at ``i * voxel + lo``), computed exactly only where asked.

    Open3D's value at a point does not depend on the other points queried with it, and its magnitude is the unsigned
    distance, which is 1-Lipschitz. A coarse pass (every ``stride``-th voxel) therefore bounds every voxel's distance
    from below: no voxel is nearer the surface than its nearest coarse node's distance minus ``slack``. ``values``
    starts as that node's value and holds the exact one wherever ``ensure`` has been called; a caller reads only those
    (the merge's 6 mm band and the voxels its zone blend uses), and gets the same numbers as one call over all voxels.
    The full call cost ~60 s on a 31 M voxel grid of a 1 M vertex generated mesh."""

    def __init__(self, vertices, faces, lo, voxel, dims, *, stride: int = 4, chunk: int = 4_000_000):
        import open3d as o3d

        self.o3d, self.chunk = o3d, chunk
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)),
                                 o3d.core.Tensor(np.asarray(faces, np.uint32)))
        self.lo, self.voxel, self.dims = np.asarray(lo, float), voxel, tuple(int(n) for n in dims)
        node = [(np.arange(n) + stride // 2) // stride for n in self.dims]        # nearest coarse node per axis
        coarse_idx = np.stack(np.meshgrid(*[np.arange(k[-1] + 1) * stride for k in node], indexing="ij"), -1)
        coarse = self._query(coarse_idx.reshape(-1, 3)).reshape(coarse_idx.shape[:3])
        self.values = coarse[np.ix_(*node)].ravel()
        # Open3D measures from float32 positions: each rounded point may sit up to half a float32 step per axis off the
        # grid point, and its float32 arithmetic adds a few steps more; 8 steps per axis bound both.
        reach = np.abs(self.lo).max() + (max(self.dims) + stride) * voxel
        rounding = 8 * np.sqrt(3) * float(np.spacing(np.float32(reach)))
        self.lower = np.abs(self.values) - ((stride / 2) * np.sqrt(3) * voxel + rounding)   # no voxel is nearer
        self.exact = np.zeros(self.values.size, bool)
        self.queried = 0

    def _query(self, idx):
        out = np.empty(len(idx), np.float32)
        for s in range(0, len(idx), self.chunk):
            pts = idx[s:s + self.chunk] * self.voxel + self.lo
            out[s:s + self.chunk] = self.scene.compute_signed_distance(
                self.o3d.core.Tensor(np.asarray(pts, np.float32)), nsamples=3).numpy()
        return out

    def near(self, band: float) -> np.ndarray:
        """Flat mask of the voxels that may be nearer the surface than ``band`` (a superset)."""
        return self.lower < band + 1e-6

    def ensure(self, mask) -> np.ndarray:
        """Make the values under the flat ``mask`` exact; returns ``values`` (flat)."""
        todo = np.flatnonzero(np.asarray(mask).ravel() & ~self.exact)
        if len(todo):
            self.values[todo] = self._query(np.stack(np.unravel_index(todo, self.dims), -1))
            self.exact[todo] = True
            self.queried += len(todo)
        return self.values


def merge(field, hull_sdf, fused, lo, voxel, views, segment, gen_vertices, gen_faces, observed, closed_seen,
          *, cfg: PriorConfig, mode: str, min_views: int, smooth: float, cancel=None):
    """The strict merge. ``observed`` = (vertices, faces, vertex_class) of the pipeline's own surface (after its trim);
    ``closed_seen`` = (vertices, faces, face_seen) of the untrimmed surface. Returns (field, info, zone, frozen)."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    ov, of, ocls = observed
    dims = field.shape
    grid = GridSdf(gen_vertices, gen_faces, lo, voxel, dims)
    gsdf = grid.ensure(grid.near(0.006)).reshape(dims)        # exact wherever |gsdf| < 6 mm; farther everywhere else
    _check(cancel)
    active = (np.abs(field) < 0.006) | (np.abs(gsdf) < 0.006)
    ai = np.flatnonzero(active.ravel())
    pts_active = np.stack(np.unravel_index(ai, dims), -1) * voxel + np.asarray(lo, float)
    d, j = cKDTree(ov).query(pts_active, distance_upper_bound=cfg.near_m, workers=-1)
    hit = np.isfinite(d)
    near_class = np.where(hit, ocls[np.minimum(j, len(ocls) - 1)], 0)
    cv_, cf_, seen = closed_seen
    unseen_v = np.ones(len(cv_), bool)
    unseen_v[np.unique(cf_[seen])] = False
    d2, j2 = cKDTree(cv_).query(pts_active, distance_upper_bound=cfg.unseen_reach_m, workers=-1)
    near_unseen = np.isfinite(d2) & unseen_v[np.minimum(j2, len(unseen_v) - 1)]
    zone = np.zeros(field.size, np.uint8)                       # 0 measured / elsewhere, 1 outline-only, 2 unseen
    zone[ai] = np.where(near_unseen, 2, np.where(hit & (near_class == 1), 1, 0))
    zone = zone.reshape(dims)
    zone[~active] = 0
    frozen = np.zeros(field.size, bool)
    if (ocls == 2).any():
        dm, _ = cKDTree(ov[ocls == 2]).query(pts_active, distance_upper_bound=cfg.near_m, workers=-1)
        frozen[ai] = np.isfinite(dm)
    frozen = ndimage.binary_dilation(frozen.reshape(dims), iterations=1)
    sigma = 0.001 / voxel                                      # zone weights blurred over ~1 mm
    w = [ndimage.gaussian_filter((zone == k).astype(np.float32), sigma) for k in (0, 1, 2)]
    total = np.maximum(w[0] + w[1] + w[2], 1e-6)
    w = [x / total for x in w]
    depth = ndimage.distance_transform_edt(field < 0) * voxel
    shallow = depth <= cfg.max_carve_m
    # The blend below reads gsdf only where an outline-only or unseen weight is non-zero (a zero weight times a finite
    # placeholder adds exactly nothing): make those voxels exact too.
    gsdf = grid.ensure(((w[1] > 0) & shallow) | (w[2] > 0)).reshape(dims)
    outline_only = np.where(shallow, np.maximum(field, gsdf), field)
    # Filling surface no view saw is the measured weak spot of the prior: on a partial turn it placed that surface a
    # median 11 mm from truth (F@1 0.446 -> 0.352). The strict field is still built in "intersect" mode, because its
    # rebuild of the never-seen region is what takes outline junk away; the intersection below then drops everything it
    # added. To have the prior fill unseen surface again, use prior_mode="strict".
    if mode not in MODES:
        raise ValueError(f"prior_mode {mode!r} is not one of {MODES}")
    if mode in ("strict", "intersect"):
        unseen = np.maximum(gsdf, hull_sdf - voxel)
        if fused is not None:
            unseen = np.maximum(unseen, np.where(fused.count >= min_views, fused.tsdf, -1.0))
    else:
        unseen = field
    merged = (w[0] * field + w[1] * outline_only + w[2] * unseen).astype(np.float32)
    merged = np.where(frozen | ((merged > field) & ~shallow & (zone != 2)), field, merged).astype(np.float32)
    hv, hf = V.extract_mesh(field, lo, voxel, smooth=smooth)
    before = verify.outline_scores(hv, hf, views, segment)
    _check(cancel)
    merged, kept = V.keep_outline(merged, np.minimum(hull_sdf, merged), lo, voxel, views, segment, cancel=cancel)
    if mode == "intersect":
        merged = np.maximum(merged, field).astype(np.float32)    # solid only where strict AND the pipeline are
    merged = np.where(frozen, field, merged).astype(np.float32)
    mv, mf = V.extract_mesh(merged, lo, voxel, smooth=smooth)
    after = verify.outline_scores(mv, mf, views, segment)
    loss = np.array([before[i]["iou"] - after[i]["iou"] for i in before])
    guard = {"before": float(np.nanmedian([s["iou"] for s in before.values()])),
             "after": float(np.nanmedian([s["iou"] for s in after.values()])),
             "paired_loss_p90": float(np.percentile(loss, 90)) if len(loss) else 0.0}
    guard["passed"] = bool(guard["after"] >= guard["before"] - 0.05 and guard["paired_loss_p90"] <= 0.05)
    info = {"zones_voxels": {k: int((zone == i).sum()) for i, k in enumerate(("measured_or_far", "outline_only", "unseen"))},
            "frozen_voxels": int(frozen.sum()), "outline_restore": kept, "outline_guard": guard, "mode": mode}
    if not guard["passed"]:
        return field, info, zone, frozen
    return merged, info, zone, frozen


def prior_vertices(vertices, own_vertices, cfg: PriorConfig, vertex_class) -> np.ndarray:
    """Vertices the prior placed: farther than ``moved_m`` from the pipeline's own surface (carved or filled). A
    stereo-measured vertex is never relabelled (frozen surface is the pipeline's; the study's script could relabel one
    beside unseen surface, Sol's review)."""
    from scipy.spatial import cKDTree

    d, _ = cKDTree(own_vertices).query(vertices, workers=-1)
    return (d > cfg.moved_m) & (np.asarray(vertex_class) != 2)


# ----------------------------------------------------------------------------------------------- the step
def apply(obs, work: Path, *, field, hull_sdf, fused, lo, voxel, views, trusted: dict, segment: int, up,
          observed, closed_seen, cfg: PriorConfig, mode: str, min_views: int, smooth: float, cancel=None):
    """Condition, generate, register, merge. Returns (field, report). Raises on any failure (the caller falls back)."""
    import trimesh

    started = time.monotonic()
    work.mkdir(parents=True, exist_ok=True)
    ov, of, ocls = observed
    ids = sorted(trusted)
    fid = pick_frame(obs, ids, segment)
    if fid is None:
        raise RuntimeError("no view shows enough of the object for the condition photo")
    cv2.imwrite(str(work / "condition.png"), condition_photo(obs, fid, segment))
    faces_obs = of[(ocls[of] >= 1).all(axis=1)]
    if not len(faces_obs):
        raise RuntimeError("no observed surface to condition on")
    sub = trimesh.Trimesh(ov, faces_obs, process=False)
    pts = np.asarray(trimesh.sample.sample_surface_even(sub, 2 * cfg.points, seed=cfg.seed)[0])[: cfg.points]
    R = canonical_rotation(pts, up)
    P = pts @ R.T
    centre, k = normalisation(P)
    np.save(work / "points.npy", ((P - centre) * k).astype(np.float32))
    try:                                                     # the generator needs the GPU memory this process cached
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    gen_path = generate(work, cfg, cancel=cancel)
    g = trimesh.load(gen_path, process=False)
    gv = (np.asarray(g.vertices) / k + centre) @ R                # inverse of P = pts @ R.T, then (P - centre) * k
    gf = np.asarray(g.faces)
    G = trimesh.Trimesh(gv, gf, process=False)
    _check(cancel)
    src = ov[ocls == 2] if (ocls == 2).sum() > 5000 else ov[ocls >= 1]
    src = src[np.random.default_rng(0).choice(len(src), min(len(src), 60_000), replace=False)]
    T, hist = icp(src, G)
    if not np.isfinite(T).all() or np.linalg.norm(T[:3, 3]) > 0.02:
        raise RuntimeError(f"registration did not settle (moved {np.linalg.norm(T[:3, 3]) * 1000:.0f} mm)")
    gv = gv @ T[:3, :3].T + T[:3, 3]
    G = trimesh.Trimesh(gv, gf, process=False)
    G.export(work / "generated_object.ply")
    merged, info, zone, frozen = merge(field, hull_sdf, fused, lo, voxel, views, segment, gv, gf, observed, closed_seen,
                                       cfg=cfg, mode=mode, min_views=min_views, smooth=smooth,
                                       cancel=cancel)
    angle = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
    meta = json.loads((work / "generate.json").read_text()) if (work / "generate.json").is_file() else {}
    report = {"used": bool(info["outline_guard"]["passed"]), "frame": int(fid), "points": int(len(pts)),
              "registration": {"icp_median_mm": [hist[0] * 1000, hist[-1] * 1000], "rotation_deg": angle,
                               "translation_mm": float(np.linalg.norm(T[:3, 3]) * 1000), "iterations": len(hist)},
              "generator": meta, **info, "seconds": round(time.monotonic() - started, 1)}
    if not report["used"]:
        report["reason"] = "the merged shape contradicted the outlines; the pipeline's own surface is kept"
    return merged, report, zone
