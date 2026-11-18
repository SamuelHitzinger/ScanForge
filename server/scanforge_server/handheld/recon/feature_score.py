"""Per-feature scoring of a scan of a printed benchmark object, in the style of VDI/VDE 2634 Part 2.

A whole-object distance hides small features under a large correct base. This scores each feature of
``manifest.json`` (print_models/v3, composite_v2) on its own, fitted locally from the scan points near the
CAD feature, with the CAD value beside it:

- spheres: diameter (size), form = range of radial residuals (probing error PF), RMS / p90, centre;
  sphere-centre spacings (length, SD), insensitive to a probing size error;
- planes: flatness (range, RMS, p90 of residuals about a least-squares plane on the inner part of the
  face), offset along the normal, angles between planes, plane-to-plane step heights;
- grooves, ridges, holes, counterbores, pads, pockets, engraved / embossed regions, bar groups and the
  ripple: recovered depth / height / modulation / amplitude, measured with rays cast on the scan mesh
  along the feature's opening direction against a plane fitted to the surrounding surface;
- ladders: the hardest member whose recovered size is >= 50 % (and >= 90 %) of nominal.

A feature with too few scan points is ``absent`` (never error zero); a fit from too small a part of the
feature is ``ill_conditioned``; a kind the scorer cannot measure is ``not_supported``.

Registration cannot absorb the errors it should measure: a RIGID fit (never a scale) on the datum surfaces
(planes and the body, without the grip and without the features being scored). Scale is measured
separately from lengths: unidirectional lengths (sphere-centre spacings, same-facing parallel planes) carry
the scale alone; bidirectional ones (opposite faces, diameters) also carry twice the surface offset. The
shape metrics are reported as measured and again after the measured scale is removed.

Everything inside is in millimetres in the manifest frame (+Z up, object on z = 0).
The simulator at the end (CAD + known errors) is what the tests use to prove the scorer.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree

from . import gt_eval

SCHEMA = "scanforge-print-score-v1"
COS_NORMAL = math.cos(math.radians(45))   # a scan point belongs to a face only if its own normal is within 45 deg
COS_RING = math.cos(math.radians(20))     # ... and to the flat reference round an opening within 20 deg


@dataclass(frozen=True)
class Params:
    cad_density: float = 5.0          # CAD samples per mm2
    scan_density: float = 3.0         # scan samples per mm2
    max_scan_samples: int = 300_000
    max_cad_samples: int = 400_000
    margin: float = 1.5               # mm kept from feature edges
    band: float = 2.0                 # mm: scan points within this of the nominal surface belong to a feature
    min_points: int = 25              # fewer scan points on a feature: absent
    min_coverage: float = 0.1         # share of the CAD support with a scan point near it (presence; the fit itself is judged by min_cap_deg / min_span)
    min_valid: float = 0.5            # share of probe stations with a valid hit
    ring: tuple = (1.5, 3.5)          # reference ring outside an opening, mm
    trim: float = 0.9                 # share kept in the rigid fit
    recovered: float = 0.5            # ladder rule
    recovered_strict: float = 0.9
    min_cap_deg: float = 90.0         # sphere fit from a smaller cap: ill-conditioned
    min_span: float = 0.3             # plane fit spanning less of the face: ill-conditioned
    implicit_min_area: float = 50.0   # mm2: unlisted CAD planes at least this large are scored too
    min_length: float = 10.0          # mm: lengths used for the scale
    min_face_mm: float = 2.5          # a plane carries a length only if its usable face is this wide both ways
    length_sigma_mm: float = 0.01     # floor of the uncertainty of one length (plane / sphere fit), for the SE
    anisotropy_pct: float = 0.2       # directions whose scales differ by more (and by > 3 SE): anisotropic
    beyond_max: float = 10.0          # mm: scan points on a face's footprint up to this far off it are checked
    beyond_share: float = 0.02        # > this share of a face's points beyond the band: status deviates
    beyond_cluster_mm2: float = 0.5   # or one connected patch beyond the band larger than this
    min_reference_points: int = 12    # fewer scan points on the surface round an opening: no_reference
    offset_keep: float = 0.5          # a plane offset is observable if the rigid fit keeps >= this share of a uniform offset
    coarse_seeds: int = 6
    seed: int = 0


# ----------------------------------------------------------------------------- small helpers

def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _stats(values, signed=True) -> dict | None:
    """mean (signed bias) and std of the values; p90 and max of their absolute values."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    a = np.abs(v)
    out = {"n": int(len(v)), "mean": float(v.mean()), "std": float(v.std()),
           "p90": float(np.percentile(a, 90)), "max": float(a.max())}
    return out


def _r(x, k=4):
    return None if x is None else float(round(float(x), k))


def sample_with_faces(V, F, count, seed=0):
    """Area-uniform points on a triangle mesh and the face each lies on."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(F), size=int(count), p=area / area.sum())
    u, v = rng.random(len(pick)), rng.random(len(pick))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick]), pick


def _scene(V, F):
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)), o3d.core.Tensor(np.asarray(F, np.uint32)))
    return s


def _face_normals(V, F):
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)


def fit_plane(P):
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    return c, Vt[2]


def fit_sphere(P, iters=20):
    """Least-squares sphere (algebraic start, Gauss-Newton on the geometric residual)."""
    A = np.c_[2 * P, np.ones(len(P))]
    sol = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
    c = sol[:3]
    r = math.sqrt(max(sol[3] + c @ c, 1e-12))
    for _ in range(iters):
        d = P - c
        L = np.linalg.norm(d, axis=1)
        J = np.c_[-d / L[:, None], -np.ones(len(P))]
        step = np.linalg.lstsq(J, -(L - r), rcond=None)[0]
        c, r = c + step[:3], r + step[3]
        if np.abs(step).max() < 1e-9:
            break
    return c, r


def fit_circle(xy):
    A = np.c_[2 * xy, np.ones(len(xy))]
    sol = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)[0]
    c = sol[:2]
    return c, math.sqrt(max(sol[2] + c @ c, 1e-12))


def _rot(axis, deg, about=(0, 0, 0)):
    axis = _unit(axis)
    a = math.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(about, float) - R @ np.asarray(about, float)
    return T


# ----------------------------------------------------------------------------- manifest and CAD

def load_object(manifest_path, name):
    """(manifest without objects, object entry, folder). ``name``: '02_ball_bar', 'ball_bar' or '2'."""
    manifest_path = Path(manifest_path)
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    key = str(name)
    for o in m["objects"]:
        if key in (f"{o['id']:02d}_{o['name']}", o["name"], str(o["id"])):
            return {k: v for k, v in m.items() if k != "objects"}, o, manifest_path.parent
    raise KeyError(f"object {name!r} not in {manifest_path}")


def load_reference_mm(folder, obj):
    mesh = trimesh.load(Path(folder) / obj["reference"], force="mesh", process=False)
    return np.asarray(mesh.vertices, float) * 1000.0, np.asarray(mesh.faces, np.int64)


def _plane_axes(n):
    """The two manifest extent axes of a plane: the axes other than the normal's dominant one, in order."""
    k = int(np.argmax(np.abs(n)))
    return [i for i in range(3) if i != k]


class Cad:
    """The CAD reference sampled densely, with every feature compiled into masks over its samples."""

    def __init__(self, V, F, obj, manifest_meta, params: Params):
        self.V, self.F, self.obj, self.meta, self.p = V, F, obj, manifest_meta, params
        self.fn = _face_normals(V, F)
        area = float(np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum() / 2)
        self.area = area
        count = int(min(params.max_cad_samples, max(20_000, area * params.cad_density)))
        self.density = count / area
        self.tol = 1.0 / math.sqrt(self.density)       # mm: a scan point this close to a support sample is on it
        self.P, fid = sample_with_faces(V, F, count, seed=12345)
        self.N = self.fn[fid]
        self.tree = cKDTree(self.P)
        self.scene = _scene(V, F)
        self.lo, self.hi = V.min(0), V.max(0)
        self.centroid = self.P.mean(0)
        self.grip_boxes = [(np.array(f["lo_mm"]), np.array(f["hi_mm"])) for f in obj["features"]
                           if f.get("type") == "region" and (f.get("exclude_from_scoring") or f.get("role") == "grip")]
        self.grip = self.in_grip(self.P)
        self.specs, self.unsupported = [], []
        self.zone = np.zeros(len(self.P), bool)
        self._compile()
        self.datum = ~self.grip & ~self.zone
        self._self_cache = None

    # -- helpers
    def in_grip(self, X):
        g = np.zeros(len(X), bool)
        for lo, hi in self.grip_boxes:
            g |= np.all((X >= lo) & (X <= hi), axis=1)
        return g

    def away_from_edges(self, member, n, d0, dist):
        """Members farther than ``dist`` from every CAD triangle that is not in the plane (n, d0) (exact)."""
        idx = np.flatnonzero(member)
        if not len(idx):
            return member
        lo, hi = self.P[idx].min(0) - dist - 1, self.P[idx].max(0) + dist + 1
        other = ~((self.fn @ n > math.cos(math.radians(0.5))) & (np.abs(self.V[self.F[:, 0]] @ n - d0) < 0.01))
        other &= np.all((self.V[self.F].max(1) >= lo) & (self.V[self.F].min(1) <= hi), axis=1)
        if not other.any():
            return member
        d = _scene(self.V, self.F[other]).compute_distance(o3d.core.Tensor(self.P[idx].astype(np.float32))).numpy()
        out = np.zeros(len(self.P), bool)
        out[idx[d > dist]] = True
        return out

    def shrink(self, member, margin, n=None, d0=None):
        """Members farther than ``margin`` from the rest of the surface (the inner part of a face).
        With a plane (n, d0) the distance to the faces that are not in that plane is exact (CAD triangles);
        the distance to excluded samples of the same plane (extent, zones, grip) is sample based.
        Returns (mask, margin used): a face narrower than 2.5 margins keeps 40 % of its half width."""
        idx = np.flatnonzero(member)
        if not len(idx):
            return member, margin
        lo, hi = self.P[idx].min(0) - margin - 1, self.P[idx].max(0) + margin + 1
        box = np.all((self.P >= lo) & (self.P <= hi), axis=1) & ~member
        d = np.full(len(idx), np.inf)
        if n is not None:
            C = self.V[self.F].mean(1)
            other = ~((self.fn @ n > math.cos(math.radians(0.5))) & (np.abs(self.V[self.F[:, 0]] @ n - d0) < 0.01))
            other &= np.all((self.V[self.F].max(1) >= lo) & (self.V[self.F].min(1) <= hi), axis=1)
            if other.any():
                d = _scene(self.V, self.F[other]).compute_distance(
                    o3d.core.Tensor(self.P[idx].astype(np.float32))).numpy().astype(float)
            box &= self.coplanar(n, d0)
        if box.any():
            d = np.minimum(d, cKDTree(self.P[box]).query(self.P[idx])[0])
        if not np.isfinite(d).any():
            return member, margin
        d = np.where(np.isfinite(d), d, d[np.isfinite(d)].max())
        m = min(margin, 0.4 * float(d.max()))
        # scan points are matched to the support within self.tol (sample gaps): shrink by that much more, so the
        # effective margin stays m
        out = np.zeros(len(self.P), bool)
        out[idx[d > m + min(self.tol, 0.2 * float(d.max()))]] = True
        return out, m

    def coplanar(self, n, d, tol=0.01, cos_tol=math.cos(math.radians(0.5))):
        return (self.N @ n > cos_tol) & (np.abs(self.P @ n - d) < tol)

    # -- compile manifest features
    def _compile(self):
        p = self.p
        feats = self.obj["features"]
        datums = self.obj.get("datums", {})
        planes = []
        for f in feats:
            t = f.get("type")
            name = f.get("name")
            try:
                if t == "plane":
                    planes.append(self._plane(f))
                elif t == "sphere":
                    self.specs.append(self._sphere(f))
                elif t == "edge":
                    s = self._edge(f, datums)
                    if s is not None:
                        self.specs.append(s)
                elif t in ("hole", "counterbore"):
                    self.specs.append(self._hole(f))
                elif t == "chirp":
                    self.specs.extend(self._chirp(f, datums))
                elif t == "region":
                    if f.get("exclude_from_scoring") or f.get("role") == "grip":
                        continue
                    s = self._region(f)
                    if isinstance(s, str):
                        self.unsupported.append({"id": name, "kind": "region", "reason": s})
                    else:
                        self.specs.append(s)
                else:
                    self.unsupported.append({"id": name, "kind": t, "reason": f"kind {t} not supported"})
            except _NotSupported as e:
                self.unsupported.append({"id": name, "kind": t, "reason": str(e)})
            except (KeyError, TypeError, ValueError) as e:    # a manifest entry without a field the scorer needs
                self.unsupported.append({"id": name, "kind": t, "reason": f"manifest entry lacks {e!r}"})
        # zones of the probe / sphere features: excluded from datums, implicit planes and plane supports
        for s in self.specs:
            self.zone |= s["zone"]
        for s in planes:
            s["member"] &= ~self.zone & ~self.grip
            s["support"], s["margin"] = self.shrink(s["member"], p.margin, s["n"], s["d"])
            self.specs.append(s)
        self.specs.extend(self._implicit_planes([s for s in planes]))
        for s in self.specs:
            if s["kind"] == "plane":
                s["support"] &= ~self.grip
                sup = self.P[s["support"]]
                if len(sup) >= 3:
                    c = sup.mean(0)
                    _, _, Vt = np.linalg.svd(sup - c, full_matrices=False)
                    s["axes"] = Vt[:2]
                    s["span"] = [float(np.ptp((sup - c) @ a)) for a in Vt[:2]]
        # reference rings keep 0.5 mm (+ the matching tolerance) from the edges of their face: a fillet or chamfer
        # beside the ring must not be taken for the reference surface
        for s in self.specs:
            if "ring" in s and s["ring"].any():
                s["ring"] = self.away_from_edges(s["ring"], s["u"], s["base"], 0.5 + self.tol)
        self._derived(datums)

    def _plane(self, f):
        n = _unit(f["normal"])
        d = float(f["offset_mm"])
        member = self.coplanar(n, d)
        if "lo_mm" in f:
            ax = _plane_axes(n)
            lo, hi = np.array(f["lo_mm"]), np.array(f["hi_mm"])
            for k, i in enumerate(ax):
                member &= (self.P[:, i] >= lo[k] - 1e-6) & (self.P[:, i] <= hi[k] + 1e-6)
        return {"id": f["name"], "kind": "plane", "n": n, "d": d, "member": member, "implicit": False,
                "zone": np.zeros(len(self.P), bool), "raw": f}

    def _implicit_planes(self, listed):
        """Planar CAD faces of at least ``implicit_min_area`` that the manifest does not list."""
        V, F, fn = self.V, self.F, self.fn
        area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
        off = np.einsum("ij,ij->i", fn, V[F[:, 0]])
        key = np.c_[np.round(fn, 3), np.round(off, 2)]
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        tot = np.bincount(inv, weights=area)
        out = []
        for g in np.flatnonzero(tot >= self.p.implicit_min_area):
            n = _unit(uniq[g, :3])
            d = float(np.median(off[inv == g]))
            if any(s["n"] @ n > math.cos(math.radians(1)) and abs(s["d"] - d) < 0.05 for s in listed):
                continue
            member = self.coplanar(n, d) & ~self.zone & ~self.grip
            if member.sum() / self.density < self.p.implicit_min_area:
                continue
            ax = "xyz"[int(np.argmax(np.abs(n)))]
            sign = "+" if n[int(np.argmax(np.abs(n)))] > 0 else "-"
            name = f"implicit_{sign}{ax}@{d:g}" if np.abs(n).max() > 0.9999 else f"implicit_n({n[0]:.3f},{n[1]:.3f},{n[2]:.3f})@{d:g}"
            support, m = self.shrink(member, self.p.margin, n, d)
            if m < 0.3 or support.sum() / self.density < 0.4 * self.p.implicit_min_area:
                continue                       # facets of a curved surface, or a sliver: not a plane to score
            out.append({"id": name, "kind": "plane", "n": n, "d": d, "member": member, "support": support, "margin": m,
                        "implicit": True, "zone": np.zeros(len(self.P), bool), "raw": {}})
        return out

    def _sphere(self, f):
        c = np.array(f["centre_mm"], float)
        r = float(f["radius_mm"])
        zmin = float(f.get("usable_above_z_mm", -1e9))
        rad = np.linalg.norm(self.P - c, axis=1)
        support = (np.abs(rad - r) < 0.05) & (self.P[:, 2] > zmin)
        zone = (rad < r + 2.0)
        return {"id": f["name"], "kind": "sphere", "c": c, "r": r, "zmin": zmin, "support": support, "zone": zone}

    def _edge(self, f, datums):
        a, b = np.array(f["from_mm"], float), np.array(f["to_mm"], float)
        L = float(np.linalg.norm(b - a))
        e = (b - a) / L
        rel = self.P - a
        s = rel @ e
        perp = rel - s[:, None] * e
        near = (s > 0) & (s < L) & (np.linalg.norm(perp, axis=1) < 3.0)
        if near.sum() < 10:
            raise _NotSupported("no CAD surface along the edge")
        Nn = self.N[near] - np.outer(self.N[near] @ e, e)
        u0 = _unit(Nn.sum(0))
        w = np.cross(u0, e)
        side = Nn @ w > 0
        if side.any() and (~side).any():      # both flanks weighted equally whatever their sample counts
            u0 = _unit(_unit(Nn[side].mean(0)) + _unit(Nn[~side].mean(0)))
        m_end = min(3.0, 0.2 * L)
        span = (s > m_end) & (s < L - m_end)
        up0 = (self.N @ u0 > math.cos(math.radians(10))) & span & (np.linalg.norm(perp, axis=1) < 40)
        u = _unit(self.N[up0].mean(0)) if up0.any() else u0   # the opening direction is the normal of the surface around
        u = _unit(u - (u @ e) * e)
        v = np.cross(u, e)
        t = rel @ v
        up = (self.N @ u > 0.98) & span & (np.abs(t) < 40)
        if not (up & (t > 0)).any() or not (up & (t < 0)).any():
            raise _NotSupported("no surrounding surface facing the opening on both sides")
        t0p, t0n = float(t[up & (t > 0)].min()), float(-t[up & (t < 0)].max())
        r0, r1 = self.p.ring
        ring = up & (((t >= t0p + r0) & (t <= t0p + r1)) | ((-t >= t0n + r0) & (-t <= t0n + r1)))
        base = float(np.median(self.P[ring] @ u)) if ring.any() else None
        if base is None:
            raise _NotSupported("reference ring empty")
        concave = not f.get("convex", False)
        level_cad = float(a @ u - base)
        name = f["name"]
        nominal = abs(level_cad)
        dat = datums.get(name, {}) if isinstance(datums.get(name), dict) else {}
        if concave and "depth" in dat:
            nominal = float(dat["depth"])
        elif not concave and "height" in dat:
            nominal = float(dat["height"])
        level = -nominal if level_cad < 0 else nominal
        hw = max(t0p, t0n)
        lev = self.P @ u - base
        zone = (s > -1) & (s < L + 1) & (np.abs(t) < hw + 1.0) & (lev > min(level, 0) - 1) & (lev < max(level, 0) + 0.5)
        f_lat = min(1.5, 0.3 * min(t0p, t0n))
        ss = np.arange(m_end, L - m_end + 1e-9, 0.5)
        tt = np.arange(-f_lat, f_lat + 1e-9, 0.02)
        top = max(level, 0) + 3.0
        O = (a + ss[:, None, None] * e + tt[None, :, None] * v + (base - a @ u + top) * u)
        apex = f.get("apex_angle_deg")
        return {"id": name, "kind": "groove" if level < 0 else "ridge", "quantity": "depth_mm" if level < 0 else "height_mm",
                "u": u, "base": base, "level": level, "level_cad": level_cad, "origins": O, "top": top,
                "mode": "min" if level < 0 else "max", "ring": ring, "zone": zone,
                "ladder": (("grooves" if level < 0 else "ridges") + "_apex_angle_deg", apex, "smaller") if apex else None,
                "extra": {"apex_angle_deg": apex, "half_widths_mm": [round(t0n, 3), round(t0p, 3)]}}

    def _hole(self, f):
        u = np.array([0, 0, 1.0])
        cx, cy = f["axis_mm"]
        if "top_z_mm" in f:
            top = float(f["top_z_mm"])
        else:                                       # v3 hole_ladder: the rim level is read off the CAD beside the hole
            r_rim = (f.get("bore_diameter_mm") or f["diameter_mm"]) / 2 + 2.0
            a = np.linspace(0, 2 * math.pi, 8, endpoint=False)
            O = np.c_[cx + r_rim * np.cos(a), cy + r_rim * np.sin(a), np.full(8, self.hi[2] + 5.0)]
            ans = self.scene.cast_rays(o3d.core.Tensor(np.c_[O, np.tile([0, 0, -1.0], (8, 1))].astype(np.float32)))
            t = ans["t_hit"].numpy()
            if not np.isfinite(t).any():
                raise _NotSupported("no rim surface found beside the hole")
            top = float(np.median(O[np.isfinite(t), 2] - t[np.isfinite(t)]))
        rho = np.hypot(self.P[:, 0] - cx, self.P[:, 1] - cy)
        z = self.P[:, 2]
        if f["type"] == "counterbore":
            r_out, depth = f["bore_diameter_mm"] / 2, float(f["bore_depth_mm"])
            r_in = f["hole_diameter_mm"] / 2
            rr = np.arange(r_in + 0.5, r_out - 0.5 + 1e-9, 0.25)
            pts = [(cx + q * math.cos(a), cy + q * math.sin(a)) for q in rr
                   for a in np.linspace(0, 2 * math.pi, max(8, int(2 * math.pi * q / 0.4)), endpoint=False)]
            kind, ladder = "counterbore", None
        else:
            r_out, depth = f["diameter_mm"] / 2, float(f["depth_mm"])
            rp = min(0.25 * 2 * r_out, 1.5)
            g = np.arange(-rp, rp + 1e-9, 0.25)
            pts = [(cx + x, cy + y) for x in g for y in g if x * x + y * y <= rp * rp + 1e-9]
            kind = "hole"
            ladder = ("holes_depth_over_diameter", round(depth / (2 * r_out), 3), "larger")
        r0, r1 = self.p.ring
        ring = (self.N @ u > 0.98) & (np.abs(z - top) < 0.05) & (rho > r_out + r0) & (rho < r_out + r1)
        wm = min(self.p.margin, depth / 4)
        radial_in = -np.c_[self.P[:, 0] - cx, self.P[:, 1] - cy, np.zeros(len(self.P))] / np.maximum(rho, 1e-9)[:, None]
        wall = (np.abs(rho - r_out) < 0.05) & (z > top - depth + wm) & (z < top - wm) & (np.einsum("ij,ij->i", self.N, radial_in) > 0.9)
        zone = (rho < r_out + 1.0) & (z > top - depth - 1.0)
        pts = np.array(pts, float)
        O = np.c_[pts, np.full(len(pts), top + 3.0)][:, None, :]
        return {"id": f["name"], "kind": kind, "quantity": "depth_mm", "u": u, "base": top, "level": -depth, "level_cad": -depth,
                "origins": O, "top": 3.0, "mode": "median", "ring": ring, "zone": zone, "wall": wall, "axis": (cx, cy),
                "r": r_out, "ladder": ladder, "extra": {"diameter_mm": 2 * r_out}}

    def _region(self, f):
        name = f["name"]
        lo, hi = np.array(f["lo_mm"], float), np.array(f["hi_mm"], float)
        ext = hi - lo
        if "text" in f:
            return "kind region/text not supported (letters: no flat floor under a box footprint)"
        if "bar_width_mm" in f:
            return self._bars(f, lo, hi)
        nominal = None
        for k in ("step_mm", "depth_mm", "height_mm"):
            if k in f:
                nominal = abs(float(f[k]))
                break
        if nominal is None:
            return "region without depth or height: not supported"
        ax = int(np.argmin(np.abs(ext - nominal)))
        if abs(ext[ax] - nominal) > 0.05:
            return "region box has no side equal to its depth / height"
        others = [i for i in range(3) if i != ax]
        r0, r1 = self.p.ring
        inner = np.all([(self.P[:, i] > lo[i] - r0) & (self.P[:, i] < hi[i] + r0) for i in others], axis=0)
        outer = np.all([(self.P[:, i] > lo[i] - r1) & (self.P[:, i] < hi[i] + r1) for i in others], axis=0)
        best = None
        for level_face in (lo[ax], hi[ax]):
            for sign in (1.0, -1.0):
                u = np.zeros(3)
                u[ax] = sign
                ring = outer & ~inner & (self.N @ u > 0.98) & (np.abs(self.P[:, ax] - level_face) < 0.05)
                if best is None or ring.sum() > best[0]:
                    best = (int(ring.sum()), u, level_face, ring)
        if best[0] < 5:
            return "no surrounding surface found beside the region"
        _, u, level_face, ring = best
        base = float(u @ np.where(np.arange(3) == ax, level_face, 0))
        box_mid = float(u @ ((lo + hi) / 2))
        level = -nominal if box_mid < base else nominal
        shrink = [min(self.p.margin, 0.25 * ext[i]) for i in others]
        g = [np.arange(lo[i] + sh, hi[i] - sh + 1e-9, max(0.4, (ext[i] - 2 * sh) / 40)) for i, sh in zip(others, shrink)]
        G = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 2)
        O = np.zeros((len(G), 3))
        O[:, others[0]], O[:, others[1]] = G[:, 0], G[:, 1]
        top = max(level, 0) + 3.0
        O[:, ax] = (base + top) * u[ax]
        zone = np.all((self.P > lo - 1.0) & (self.P < hi + 1.0), axis=1)
        prefix = name.split("_")[0]
        if "step_mm" in f:
            lname = "pads_height_mm" if level > 0 else "pockets_depth_mm"
        else:
            lname = f"{prefix}s_{'depth' if level < 0 else 'height'}_mm"
        kind = ("pocket" if level < 0 else "pad") if "step_mm" in f else ("engraved" if level < 0 else "embossed")
        return {"id": name, "kind": kind, "quantity": "depth_mm" if level < 0 else "height_mm",
                "u": u, "base": base, "level": level, "level_cad": level, "origins": O[:, None, :], "top": top,
                "mode": "median", "ring": ring, "zone": zone, "ladder": (lname, nominal, "smaller"), "extra": {}}

    def _bars(self, f, lo, hi):
        w, h = float(f["bar_width_mm"]), float(f["height_mm"])
        u = np.array([0, 0, 1.0])
        base = float(lo[2])
        sh = min(self.p.margin, 0.25 * (hi[1] - lo[1]))
        ys = np.arange(lo[1] + sh, hi[1] - sh + 1e-9, 0.5)
        xs = np.arange(lo[0] - w, hi[0] + w + 1e-9, 0.05)       # a lateral profile across the group
        O = np.zeros((len(xs), len(ys), 3))
        O[..., 0], O[..., 1], O[..., 2] = xs[:, None], ys[None, :], base + h + 3.0
        zone = np.all((self.P > lo - 1.0) & (self.P < hi + 1.0), axis=1)
        return {"id": f["name"], "kind": "bars", "quantity": "modulation", "u": u, "base": base, "level": h, "level_cad": h,
                "origins": O, "xs": xs, "bars": lo[0] + w / 2 + 2 * w * np.arange(3), "gaps": lo[0] + 1.5 * w + 2 * w * np.arange(2),
                "w": w, "top": h + 3.0, "zone": zone, "ring": np.zeros(len(self.P), bool),
                "ladder": ("bars_width_mm", w, "smaller"), "extra": {"bar_width_mm": w}}

    def _chirp(self, f, datums):
        u = _unit(f["outward"])
        x0, span = float(f["x0_mm"]), float(f["span_mm"])
        lam0, lam1, taper, amp = float(f["wavelength_start_mm"]), float(f["wavelength_end_mm"]), float(f["taper_mm"]), float(f["amplitude_mm"])
        mean_level = float(u @ np.array([0, f["mean_plane_y_mm"], 0]))
        height = float(datums.get("height", self.hi[2]))
        zs = np.arange(5.0, height - 5.0 + 1e-9, 2.0)
        xs = np.arange(x0, x0 + span + 1e-9, 0.1)
        O = np.zeros((len(xs), len(zs), 3))
        O[..., 0], O[..., 2] = xs[:, None], zs[None, :]
        O[..., 1] = (mean_level + amp + 3.0) * u[1]
        zone = (self.P @ u > mean_level - amp - 0.5) & (self.P[:, 0] > x0 - 1) & (self.P[:, 0] < x0 + span + 1)
        out = []
        lam = lam0 * 0.8
        windows = []
        while True:
            xk = x0 + span * math.log(lam / lam0) / math.log(lam1 / lam0)
            if xk + lam / 2 > x0 + span:
                break
            windows.append((round(lam, 2), xk))
            lam *= 0.8
        base = {"kind": "ripple", "quantity": "amplitude_mm", "u": u, "base": mean_level, "origins": O, "xs": xs,
                "top": amp + 3.0, "zone": zone, "ring": np.zeros(len(self.P), bool),
                "law": (x0, span, lam0, lam1, taper), "amp": amp}
        for lam, xk in windows:
            out.append({**base, "id": f"{f['name']}@{lam:g}mm", "window": (xk - lam / 2, xk + lam / 2), "lam": lam,
                        "level": amp, "level_cad": amp, "ladder": (f"ripple_{f['name']}_wavelength_mm", lam, "smaller"),
                        "extra": {"wavelength_mm": lam, "x_mm": round(xk, 2)}})
        # the shared zone only once is enough
        for s in out[1:]:
            s["zone"] = np.zeros(len(self.P), bool)
        if out:
            out[0]["zone"] = zone
        else:
            raise _NotSupported("no ripple window fits")
        return out

    def _derived(self, datums):
        byid = {s["id"]: s for s in self.specs}
        planes = {k: s for k, s in byid.items() if s["kind"] == "plane" and not s["implicit"]}
        # steps: tread_i against tread_{i-1}, or against the plane riser_mm above / below
        steps = []
        treads = sorted([k for k in planes if re.fullmatch(r"tread_\d+", k)], key=lambda k: int(k.split("_")[1]))
        for k in treads:
            i = int(k.split("_")[1])
            s = planes[k]
            other = None
            if "riser_mm" in s["raw"]:
                want = float(s["raw"]["riser_mm"])
                for k2, s2 in planes.items():
                    if k2 != k and s2["n"] @ s["n"] > 0.9999 and abs(abs(s2["d"] - s["d"]) - want) < 0.01:
                        other = k2 if (k2 == f"tread_{i - 1}" or other is None) else other
            elif f"tread_{i - 1}" in planes:
                other = f"tread_{i - 1}"
            if other is not None:
                steps.append((k, other))
        for n_, (a, b) in enumerate(steps, 1):
            nominal = abs(planes[a]["d"] - planes[b]["d"])
            self.specs.append({"id": f"step_{n_}:{a}|{b}", "kind": "step", "quantity": "height_mm", "a": a, "b": b,
                               "nominal": nominal, "riser_index": n_, "ladder": ("steps_mm", round(nominal, 3), "smaller")})
        # sphere spacings
        spheres = [s for s in self.specs if s["kind"] == "sphere"]
        for i in range(len(spheres)):
            for j in range(i + 1, len(spheres)):
                a, b = spheres[i], spheres[j]
                key = f"centre_distance_{a['id'][-1]}{b['id'][-1]}"
                nominal = float(datums[key]) if key in datums else float(np.linalg.norm(a["c"] - b["c"]))
                self.specs.append({"id": f"spacing:{a['id']}|{b['id']}", "kind": "spacing", "quantity": "distance_mm",
                                   "a": a["id"], "b": b["id"], "nominal": nominal})
        # angles: dihedral pairs listed in the datums; inclines to the bed (via the top plane if scored)
        for key, val in (datums.get("dihedral_deg") or {}).items():
            a, b = key.split("|")
            if a in planes and b in planes:
                self.specs.append({"id": f"angle:{key}", "kind": "angle", "quantity": "angle_deg", "a": a, "b": b,
                                   "nominal": float(val), "rule": "180 - angle between outward normals"})
        for k, s in planes.items():
            if "incline_deg" in s["raw"]:
                self.specs.append({"id": f"incline:{k}", "kind": "angle", "quantity": "angle_deg", "a": k,
                                   "b": "top" if "top" in planes else None, "nominal": float(s["raw"]["incline_deg"]),
                                   "rule": "angle between the outward normal and the top plane normal (+z)"})


class _NotSupported(Exception):
    pass


# ----------------------------------------------------------------------------- the scan

class Scan:
    """A scan mesh in the CAD frame: samples with normals and a ray caster."""

    def __init__(self, V, F, params: Params, *, seed=0):
        self.V, self.F = np.asarray(V, float), np.asarray(F, np.int64)
        self.fn = _face_normals(self.V, self.F)
        area = float(np.linalg.norm(np.cross(self.V[self.F[:, 1]] - self.V[self.F[:, 0]],
                                             self.V[self.F[:, 2]] - self.V[self.F[:, 0]]), axis=1).sum() / 2)
        count = int(min(params.max_scan_samples, max(10_000, area * params.scan_density)))
        self.P, fid = sample_with_faces(self.V, self.F, count, seed=seed)
        self.N = self.fn[fid]
        self.density = count / area
        self.scene = _scene(self.V, self.F)
        self.check_facing = True

    def transformed(self, T, params, seed=0):
        V = gt_eval.apply(T, self.V)
        s = Scan.__new__(Scan)
        s.V, s.F = V, self.F
        s.fn = _face_normals(V, self.F)
        R = np.asarray(T)[:3, :3]
        s.P = gt_eval.apply(T, self.P)
        s.N = self.N @ R.T
        s.N /= np.linalg.norm(s.N, axis=1, keepdims=True)
        s.scene = _scene(V, self.F)
        s.check_facing = self.check_facing
        s.density = self.density / abs(np.linalg.det(R)) ** (2 / 3)
        return s

    def cast(self, origins, u, tmax):
        """First hit of rays from ``origins`` along -u: (hit points, valid)."""
        O = origins.reshape(-1, 3)
        rays = np.c_[O, np.broadcast_to(-u, O.shape)].astype(np.float32)
        ans = self.scene.cast_rays(o3d.core.Tensor(rays))
        t = ans["t_hit"].numpy().astype(float)
        n = ans["primitive_normals"].numpy().astype(float)
        ok = np.isfinite(t) & (t <= tmax)
        if self.check_facing:
            ok &= n @ u > 0
        hit = O - np.where(np.isfinite(t), t, 0)[:, None] * u
        return hit.reshape(origins.shape), ok.reshape(origins.shape[:-1])


# ----------------------------------------------------------------------------- registration

def _compare_models():
    path = Path(__file__).resolve().parents[3] / "scripts" / "recon" / "compare_models.py"
    spec = importlib.util.spec_from_file_location("_sf_compare_models", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def coarse_align(scan_points, cad: Cad, params: Params):
    """4x4 scan -> CAD (mm). Identity when the scan is already in the manifest frame, else the feature-based
    coarse alignment of compare_models.py (FPFH + RANSAC from several seeds, then its symmetric rigid fit)."""
    rng = np.random.default_rng(params.seed)
    X = scan_points[rng.choice(len(scan_points), min(len(scan_points), 30000), replace=False)]
    d, _ = cad.tree.query(X, distance_upper_bound=10)
    if np.median(d) < 1.0 and np.mean(d < 2.0) > 0.7:
        return np.eye(4), "manifest frame (scan already there)"
    cm = _compare_models()
    A = X / 1000.0
    B = cad.P[rng.choice(len(cad.P), min(len(cad.P), 30000), replace=False)] / 1000.0
    voxel = 0.003
    a, fa = cm._features(A, voxel)
    b, fb = cm._features(B, voxel)
    reg = o3d.pipelines.registration
    best = None
    for seed in range(params.coarse_seeds):
        o3d.utility.random.seed(seed)
        coarse = reg.registration_ransac_based_on_feature_matching(
            a, b, fa, fb, True, 2 * voxel, reg.TransformationEstimationPointToPoint(False), 4,
            [reg.CorrespondenceCheckerBasedOnDistance(2 * voxel)], reg.RANSACConvergenceCriteria(200000, 0.999))
        cand = cm.symmetric_fit(A, B, np.asarray(coarse.transformation), False)
        if best is None or cand[2] > best[2]:
            best = cand
    T = np.array(best[0])
    T[:3, 3] *= 1000.0
    return T, f"compare_models coarse (FPFH RANSAC, {params.coarse_seeds} seeds, symmetric rigid fit)"


def fine_rigid(X, cad: Cad, T0, params: Params, iters=40, mask=None):
    """Trimmed point-to-plane rigid ICP of scan points onto the CAD datum samples. A scan point is used only
    when its nearest CAD sample is a datum sample (so feature points are not pulled onto datum faces)."""
    T = np.asarray(T0, float).copy()
    rng = np.random.default_rng(params.seed)
    if len(X) > 60000:
        X = X[rng.choice(len(X), 60000, replace=False)]
    gate = 5.0
    res = None
    for it in range(iters):
        Y = gt_eval.apply(T, X)
        d, j = cad.tree.query(Y, distance_upper_bound=gate, workers=-1)
        ok = np.isfinite(d)
        j = np.where(ok, j, 0)
        ok &= (cad.datum if mask is None else mask)[j]
        if ok.sum() < 50:
            break
        n = cad.N[j[ok]]
        y = Y[ok]
        r = np.einsum("ij,ij->i", y - cad.P[j[ok]], n)
        # robust trim about the MEDIAN SIGNED residual: a uniform surface offset (every residual +0.3) is kept
        # whole; trimming the largest |r| instead drops one of two opposite faces and walks the fit sideways
        med = float(np.median(r))
        dev = np.abs(r - med)
        thr = max(3 * 1.4826 * float(np.median(dev)), float(np.quantile(dev, params.trim)), 0.1)
        keep = dev <= thr
        kept = float(keep.mean())
        y, n, r = y[keep], n[keep], r[keep]
        res = r
        A = np.c_[np.cross(y, n), n]
        x = np.linalg.lstsq(A, -r, rcond=None)[0]
        w, t = x[:3], x[3:]
        ang = np.linalg.norm(w)
        step = _rot(w if ang > 0 else [0, 0, 1], math.degrees(ang))
        step[:3, 3] = t
        T = step @ T
        gate = max(1.0, min(gate, 4.0 * float(np.median(np.abs(r))) + 0.5))
        if ang < 1e-7 and np.linalg.norm(t) < 1e-6:
            break
    info = {"_normals": None if res is None else n, "points": 0 if res is None else int(len(res)), "kept_share": None if res is None else _r(kept, 3),
            "median_signed_mm": None if res is None else _r(np.median(res)),
            "median_abs_mm": None if res is None else _r(np.median(np.abs(res))),
            "p90_abs_mm": None if res is None else _r(np.percentile(np.abs(res), 90))}
    return T, info


def choose_basin(X, cad: Cad, T0, p: Params, iters=15):
    """The datum surfaces alone can be (nearly) symmetric where the features are not (chirp_wall: a box once the
    two rippled faces are left out, so a half turn about x swaps the 1.5 and 0.75 mm ripples). Try the coarse
    pose and its half turns about the CAD box axes, each refined on ALL surfaces, and keep the one whose scan
    points lie closest to the CAD (median |point-to-plane|). The datum-only fit then refines that pose."""
    rng = np.random.default_rng(p.seed)
    Xs = X[rng.choice(len(X), min(len(X), 15000), replace=False)]
    centre = (cad.lo + cad.hi) / 2
    cands = [("coarse", np.eye(4))] + [(f"half turn about {a}", _rot(v, 180, centre))
                                       for a, v in (("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1]))]
    best = None
    everything = np.ones(len(cad.P), bool)
    for name, R in cands:
        T, _ = fine_rigid(Xs, cad, R @ T0, p, iters=iters, mask=everything)
        Y = gt_eval.apply(T, Xs)
        d, j = cad.tree.query(Y, distance_upper_bound=5.0, workers=-1)
        hit = np.isfinite(d)
        if hit.sum() < 50:
            continue
        r = np.einsum("ij,ij->i", Y[hit] - cad.P[j[hit]], cad.N[j[hit]])
        # spread about the median SIGNED residual (a uniformly fat scan has none) + 1 mm per share of points
        # with no CAD surface within 5 mm; the median |r| would prefer a pose that fits half the surface exactly
        score = float(np.median(np.abs(r - np.median(r)))) + 1.0 * float(1 - hit.mean())
        if best is None or score < best[0] - 1e-3:
            best = (score, name, T)
        if name == "coarse" and score < 0.02:          # already exact: no symmetric doubt worth the time
            break
    if best is None:
        return T0, {"chosen": "coarse (no candidate fitted)", "spread_mm": None}
    return best[2], {"chosen": best[1], "spread_mm": _r(best[0])}


def _turns(obj):
    text = str(obj.get("datums", {}).get("turns_of_the_body_without_key", ""))
    if not text:
        return []
    out = [("identity", np.eye(4))]
    m = re.search(r"multiples of (\d+(?:\.\d+)?) degrees about z", text)
    if m:
        step = float(m.group(1))
        out += [(f"z {k * step:g} deg", _rot([0, 0, 1], k * step)) for k in range(1, int(round(360 / step)))]
    if "half turns about the six horizontal axes" in text:
        h = float(obj["datums"].get("height", 0.0))
        for k in range(6):
            a = math.radians(30 * k)
            out.append((f"half turn about the horizontal axis at {30 * k} deg", _rot([math.cos(a), math.sin(a), 0], 180, (0, 0, h / 2))))
    return out


def _key_box(obj):
    for f in obj["features"]:
        if f.get("type") == "region" and f.get("name") in ("key", "key_box"):
            return np.array(f["lo_mm"], float), np.array(f["hi_mm"], float)
    return None


def choose_turn(scan_V, scan_F, cad: Cad, T):
    """For objects that fit themselves at several turns: keep the turn that fits the key feature."""
    turns, key = _turns(cad.obj), _key_box(cad.obj)
    if not turns or key is None:
        return T, None
    lo, hi = key
    K = cad.P[np.all((cad.P > lo - 0.5) & (cad.P < hi + 0.5), axis=1)]
    if not len(K):
        return T, None
    best = None
    scene = _scene(gt_eval.apply(T, scan_V), scan_F)
    for name, R in turns:
        # scan turned by R about the body: its distance to the key samples = distance(R^-1 K, scan)
        Kq = gt_eval.apply(np.linalg.inv(R), K)
        d = scene.compute_distance(o3d.core.Tensor(Kq.astype(np.float32))).numpy()
        score = float(np.median(d))
        if best is None or score < best[0]:
            best = (score, name, R)
    scores = best[0]
    return best[2] @ T, {"turn": best[1], "key_median_distance_mm": _r(scores), "candidates": len(turns)}


# ----------------------------------------------------------------------------- measurement

def _on_support(cad, s, key, X, n=None, level=None, tol=None):
    """Scan points whose projection onto the feature's nominal plane (n, level) lies on the CAD support:
    robust to an offset or scale error along the normal, which can move a point's nearest CAD sample onto the
    neighbouring face of a narrow strip."""
    trees = s.setdefault("_trees", {})
    if key not in trees:
        mask = s[key][:len(cad._cad.P)] if hasattr(cad, "_cad") else s[key]
        trees[key] = cKDTree(cad.P[:len(mask)][mask]) if mask.any() else None
    if trees[key] is None:
        return np.zeros(len(X), bool)
    Y = X if n is None else X - np.outer(X @ n - level, n)
    tol = tol if tol is not None else cad.tol
    d, _ = trees[key].query(Y, distance_upper_bound=tol, workers=-1)
    return np.isfinite(d)


def _select(scan: Scan, nn, mask, extra):
    sel = mask[nn] & extra
    return np.flatnonzero(sel)


def _coverage(cad: Cad, support, pts, radius=1.0):
    if not len(pts) or not support.any():
        return 0.0
    d, _ = cKDTree(pts).query(cad.P[support], distance_upper_bound=radius)
    return float(np.mean(np.isfinite(d)))


def _status(points, coverage, p: Params):
    if points < p.min_points or coverage < p.min_coverage:
        return "absent"
    return "scored"


def _beyond_band(cad, scan, offaxis, on_footprint, n_inside, p, outward):
    """Scan points that lie on a feature's usable footprint but farther than the band from its nominal surface
    and farther than the band from ANY CAD surface: a defect the band would otherwise hide (a bulge, a dent,
    a fused-on blob). Only points seen from outside along the face normal count (the first scan hit of a ray
    coming in along -normal): closed bubbles or doubled layers inside the scan are not the face.
    Returns (dict, deviates?)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    cand = (np.abs(offaxis) >= p.band) & (np.abs(offaxis) < p.beyond_max) & ~scan.grip
    idx = np.flatnonzero(cand)
    if len(idx):
        idx = idx[on_footprint(idx)]
    if len(idx):
        d_cad = cad.scene.compute_distance(o3d.core.Tensor(scan.P[idx].astype(np.float32))).numpy()
        idx = idx[d_cad > p.band]
    if len(idx):
        u = outward(idx)
        start = scan.P[idx] + u * (p.beyond_max + 5.0)
        ans = scan.scene.cast_rays(o3d.core.Tensor(np.c_[start, -u].astype(np.float32)))
        t = ans["t_hit"].numpy()
        idx = idx[t >= p.beyond_max + 5.0 - 0.05]      # nothing of the scan in front of the point
    info = {"points": int(len(idx)), "share": _r(len(idx) / max(1, len(idx) + n_inside), 4),
            "area_mm2": _r(len(idx) / scan.density, 3), "max_deviation_mm": None, "largest_patch_mm2": 0.0}
    if not len(idx):
        return info, False
    dev = offaxis[idx]
    info["max_deviation_mm"] = _r(float(dev[np.argmax(np.abs(dev))]))
    pairs = cKDTree(scan.P[idx]).query_pairs(max(1.0, 2.0 / math.sqrt(scan.density)), output_type="ndarray")
    if len(pairs):
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(idx), len(idx)))
        _, lab = connected_components(g, directed=False)
        biggest = int(np.bincount(lab).max())
    else:
        biggest = 1
    info["largest_patch_mm2"] = _r(biggest / scan.density, 3)
    flag = (len(idx) / max(1, len(idx) + n_inside) > p.beyond_share) or (biggest >= 3 and biggest / scan.density > p.beyond_cluster_mm2)
    return info, flag


def _measure_plane(s, cad, scan, nn, p):
    q = scan.P
    near = (np.abs(q @ s["n"] - s["d"]) < p.band) & (scan.N @ s["n"] > COS_NORMAL) & ~scan.grip
    near[near] = _on_support(cad, s["_orig"], "support", q[near], s["n"], s["d"])
    idx = np.flatnonzero(near)
    pts = q[idx]
    cov = _coverage(cad, s["support"], pts - np.outer(pts @ s["n"] - s["d"], s["n"]))
    out = {"id": s["id"], "kind": "plane", "quantity": "offset_mm", "nominal": _r(s["d"]), "points": int(len(pts)),
           "coverage": _r(cov, 3), "implicit": s["implicit"], "margin_mm": _r(s["margin"], 3)}
    if not s["support"].any():
        return {**out, "status": "not_supported", "reason": "no CAD surface left after the edge margin"}
    st = _status(len(pts), cov, p)
    if st != "scored":
        return {**out, "status": st}
    c, n = fit_plane(pts)
    if n @ s["n"] < 0:
        n = -n
    if "axes" in s:
        spans = [float(np.ptp((pts - c) @ a)) / max(sp, 1e-9) for a, sp in zip(s["axes"], s["span"])]
        out["span_share"] = [_r(x, 3) for x in spans]
        if min(spans) < p.min_span:
            return {**out, "status": "ill_conditioned", "reason": f"points span < {p.min_span:.0%} of the face"}
    res = (pts - c) @ n
    off = float(c @ n)
    ang = math.degrees(math.acos(float(np.clip(n @ s["n"], -1, 1))))
    out.update({"status": "scored", "measured": _r(off), "error": _r(off - s["d"]),
                "form": {"range": _r(np.ptp(res)), "rms": _r(np.sqrt(np.mean(res ** 2))), "p90": _r(np.percentile(np.abs(res), 90))},
                "normal_error_deg": _r(ang, 4), "_n": n, "_c": c, "_pts": pts})
    off_all = q @ s["n"] - s["d"]
    info, flag = _beyond_band(cad, scan, off_all,
                              lambda i: _on_support(cad, s["_orig"], "support", q[i], s["n"], s["d"]), len(pts), p,
                              lambda i: np.tile(s["n"], (len(i), 1)))
    out["beyond_band"] = info
    if flag:
        out.update(status="deviates", reason=f"{info['points']} scan points ({info['share']:.1%}, largest patch "
                   f"{info['largest_patch_mm2']} mm2) lie on this face's footprint but {p.band:g} to {p.beyond_max:g} mm off it "
                   f"(max {info['max_deviation_mm']} mm): the fit above leaves them out, so its flatness is not the face's")
    return out


def _measure_sphere(s, cad, scan, nn, p):
    q = scan.P
    radial = (q - s["c"]) / np.maximum(np.linalg.norm(q - s["c"], axis=1, keepdims=True), 1e-9)
    near = ((np.abs(np.linalg.norm(q - s["c"], axis=1) - s["r"]) < p.band) & (q[:, 2] > s["zmin"])
            & (np.einsum("ij,ij->i", scan.N, radial) > COS_NORMAL))
    idx = _select(scan, nn, s["support"], near)
    pts = q[idx]
    radial_pts = s["c"] + s["r"] * (pts - s["c"]) / np.maximum(np.linalg.norm(pts - s["c"], axis=1, keepdims=True), 1e-9)
    cov = _coverage(cad, s["support"], radial_pts)
    out = {"id": s["id"], "kind": "sphere", "quantity": "diameter_mm", "nominal": _r(2 * s["r"]), "points": int(len(pts)),
           "coverage": _r(cov, 3)}
    st = _status(len(pts), cov, p)
    if st != "scored":
        return {**out, "status": st}
    c, r = fit_sphere(pts)
    dirs = (pts - c) / np.linalg.norm(pts - c, axis=1, keepdims=True)
    mean_dir = _unit(dirs.mean(0)) if np.linalg.norm(dirs.mean(0)) > 1e-6 else np.array([0, 0, 1.0])
    cap = 2 * math.degrees(math.acos(float(np.clip((dirs @ mean_dir).min(), -1, 1))))
    out["cap_deg"] = _r(cap, 1)
    if cap < p.min_cap_deg:
        return {**out, "status": "ill_conditioned", "reason": f"cap of {cap:.0f} deg < {p.min_cap_deg:g} deg"}
    res = np.linalg.norm(pts - c, axis=1) - r
    out.update({"status": "scored", "measured": _r(2 * r), "error": _r(2 * r - 2 * s["r"]),
                "form": {"range": _r(np.ptp(res)), "rms": _r(np.sqrt(np.mean(res ** 2))), "p90": _r(np.percentile(np.abs(res), 90))},
                "centre_mm": [_r(x) for x in c], "centre_error_mm": _r(np.linalg.norm(c - s["c"])), "_c": c})
    rad_all = np.linalg.norm(q - s["c"], axis=1)

    def on_footprint(i):
        proj = s["c"] + s["r"] * (q[i] - s["c"]) / np.maximum(rad_all[i][:, None], 1e-9)
        return _on_support(cad, s["_orig"], "support", proj) & (q[i, 2] > s["zmin"])
    info, flag = _beyond_band(cad, scan, rad_all - s["r"], on_footprint, len(pts), p,
                              lambda i: (q[i] - s["c"]) / np.maximum(rad_all[i][:, None], 1e-9))
    out["beyond_band"] = info
    if flag:
        out.update(status="deviates", reason=f"{info['points']} scan points ({info['share']:.1%}) lie on this ball's "
                   f"footprint but {p.band:g} to {p.beyond_max:g} mm off it (max {info['max_deviation_mm']} mm)")
    return out


def _reference(s, cad, scan, nn, p):
    """Plane fitted to the scan around the opening; None when the scan has too few points there (no fallback
    to the CAD level: a depth against the registration is not a depth)."""
    q = scan.P
    # the ring is a flat CAD surface facing u: its scan points must face u within 20 deg (a chamfer or a fillet
    # beside the ring at 30-45 deg would otherwise tilt the reference plane)
    near = (np.abs(q @ s["u"] - s["base"]) < p.band) & (scan.N @ s["u"] > COS_RING) & ~scan.grip
    near[near] = _on_support(cad, s["_orig"], "ring", q[near], s["u"], s["base"])
    idx = np.flatnonzero(near)
    if len(idx) >= p.min_reference_points:
        c, n = fit_plane(q[idx])
        if n @ s["u"] < 0:
            n = -n
        return c, n, int(len(idx)), "scan ring"
    return None, None, int(len(idx)), "absent"


def _levels(s, scan, origins, c, n):
    hit, ok = scan.cast(origins, s["u"], s["top"] + abs(s["level"]) + 8.0)
    lev_cad = hit @ s["u"] - s["base"]
    lo_w, hi_w = min(s["level"], 0) - 3.0, max(s["level"], 0) + 3.0
    ok &= (lev_cad > lo_w) & (lev_cad < hi_w)
    lev = (hit - c) @ n
    return lev, ok


def _measure_probe(s, cad, scan, nn, p):
    c, n, ring_pts, ref = _reference(s, cad, scan, nn, p)
    if c is None:
        return {"id": s["id"], "kind": s["kind"], "quantity": s["quantity"], "nominal": _r(abs(s["level"])),
                "points": ring_pts, "reference": ref, "reference_points": ring_pts, "status": "no_reference",
                "reason": f"{ring_pts} scan points on the surface round the opening (< {p.min_reference_points}): "
                          "no depth / height without it", **{k: v for k, v in s.get("extra", {}).items()}}
    lev, ok = _levels(s, scan, s["origins"], c, n)
    st_ok = ok.mean(axis=1) >= 0.5
    vals = []
    for k in np.flatnonzero(st_ok):
        v = lev[k][ok[k]]
        vals.append(v.min() if s["mode"] == "min" else v.max() if s["mode"] == "max" else np.median(v))
    share = float(st_ok.mean())
    nominal = abs(s["level"])
    out = {"id": s["id"], "kind": s["kind"], "quantity": s["quantity"], "nominal": _r(nominal), "points": int(ok.sum()) + ring_pts,
           "probe_rays": int(ok.size), "valid_station_share": _r(share, 3), "reference": ref, "reference_points": ring_pts,
           **{k: v for k, v in s.get("extra", {}).items()}}
    if share < p.min_valid or not vals:
        return {**out, "status": "absent"}
    level = float(np.median(vals))
    measured = -level if s["level"] < 0 else level
    out.update({"status": "scored", "measured": _r(measured), "error": _r(measured - nominal), "ratio": _r(measured / nominal, 4)})
    if "wall" in s:
        out.update(_measure_wall(s, cad, scan, nn, p))
    return out


def _measure_wall(s, cad, scan, nn, p):
    q = scan.P
    cx, cy = s["axis"]
    rho = np.hypot(q[:, 0] - cx, q[:, 1] - cy)
    near = np.abs(rho - s["r"]) < min(p.band, 0.4 * s["r"])
    idx = _select(scan, nn, s["wall"], near)
    out = {"wall_points": int(len(idx))}
    if len(idx) < p.min_points or _coverage(cad, s["wall"], q[idx]) < p.min_coverage:
        out["diameter_status"] = "absent"
        return out
    xy = q[idx, :2]
    ang = np.arctan2(xy[:, 1] - cy, xy[:, 0] - cx)
    if np.ptp(np.sort(np.r_[ang, ang[0] + 2 * np.pi])) < 0 or len(np.unique(np.round(ang, 1))) < 20:
        out["diameter_status"] = "ill_conditioned"
        return out
    cc, r = fit_circle(xy)
    res = np.hypot(xy[:, 0] - cc[0], xy[:, 1] - cc[1]) - r
    out.update({"diameter_status": "scored", "diameter_measured": _r(2 * r), "diameter_error": _r(2 * r - 2 * s["r"]),
                "roundness_range": _r(np.ptp(res))})
    return out


def _measure_bars(s, cad, scan, nn, p):
    """Modulation = median level at the bar centres - at the gap centres (+-w/4 around each), on a lateral profile.
    The comb is slid by up to +-w/2 and the largest modulation kept, so a lateral misplacement of a few tenths of a
    millimetre (scale, pose) does not put the bar probes into the gaps."""
    u = s["u"]
    lev, ok = _levels(s, scan, s["origins"], s["base"] * u, u)
    good = ok.mean(axis=1) >= 0.5
    prof = np.full(len(s["xs"]), np.nan)
    for i in np.flatnonzero(good):
        prof[i] = np.median(lev[i][ok[i]])
    w, xs = s["w"], s["xs"]
    inside = (xs >= s["bars"][0] - w / 2) & (xs <= s["bars"][-1] + w / 2)
    share = float(np.mean(np.isfinite(prof[inside])))
    out = {"id": s["id"], "kind": "bars", "quantity": "modulation_mm", "nominal": _r(s["level"]), "points": int(ok.sum()),
           "valid_station_share": _r(share, 3), **s["extra"]}
    if share < p.min_valid:
        return {**out, "status": "absent"}
    best = None
    for shift in np.arange(-w / 2, w / 2 + 1e-9, 0.05):
        def level(centres):
            sel = np.zeros(len(xs), bool)
            for c in centres + shift:
                sel |= np.abs(xs - c) <= w / 4
            v = prof[sel]
            v = v[np.isfinite(v)]
            return np.median(v) if len(v) else np.nan
        mod = level(s["bars"]) - level(s["gaps"])
        if np.isfinite(mod) and (best is None or mod > best[0]):
            best = (float(mod), float(shift))
    if best is None:
        return {**out, "status": "absent"}
    mod, shift = best
    return {**out, "status": "scored", "measured": _r(mod), "error": _r(mod - s["level"]), "ratio": _r(mod / s["level"], 4),
            "comb_shift_mm": _r(shift, 3)}


def _chirp_phase(x, x0, span, lam0, lam1):
    ratio = lam1 / lam0
    t = np.clip((np.asarray(x, float) - x0) / span, 0, 1)
    return 2 * math.pi * span / lam0 * (1 - ratio ** (-t)) / math.log(ratio)


def _measure_ripple(s, cad, scan, nn, p, cache):
    key = id(s["origins"])
    if key not in cache:
        hit, ok = scan.cast(s["origins"], s["u"], s["top"] + s["amp"] + 8.0)
        disp = hit @ s["u"] - s["base"]
        ok &= np.abs(disp) < s["amp"] + 3.0
        prof = np.full(len(s["xs"]), np.nan)
        good = ok.mean(axis=1) >= 0.5
        for i in np.flatnonzero(good):
            prof[i] = np.median(disp[i][ok[i]])
        cache[key] = prof
    prof = cache[key]
    x0, span, lam0, lam1, taper = s["law"]
    a, b = s["window"]
    sel = (s["xs"] >= a) & (s["xs"] <= b)
    share = float(np.mean(np.isfinite(prof[sel]))) if sel.any() else 0.0
    out = {"id": s["id"], "kind": "ripple", "quantity": "amplitude_mm", "nominal": _r(s["amp"]), "points": int(np.isfinite(prof[sel]).sum()),
           "valid_station_share": _r(share, 3), **s["extra"]}
    if share < 0.7:
        return {**out, "status": "absent"}
    x = s["xs"][sel][np.isfinite(prof[sel])]
    y = prof[sel][np.isfinite(prof[sel])]
    w = np.clip(np.minimum(x - x0, x0 + span - x) / taper, 0, 1)
    w = 0.5 - 0.5 * np.cos(math.pi * w)
    ph = _chirp_phase(x, x0, span, lam0, lam1)
    A = np.c_[w * np.sin(ph), w * np.cos(ph), np.ones_like(x), x - x.mean()]
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    amp = float(math.hypot(sol[0], sol[1]))
    return {**out, "status": "scored", "measured": _r(amp), "error": _r(amp - s["amp"]), "ratio": _r(amp / s["amp"], 4),
            "phase_deg": _r(math.degrees(math.atan2(sol[1], sol[0])), 2)}


def measure(cad: Cad, scan: Scan, p: Params) -> list[dict]:
    """Every feature of the CAD measured on a scan that is already in the CAD frame."""
    d, nn = cad.tree.query(scan.P, distance_upper_bound=p.band + 2.0, workers=-1)
    nn = np.where(np.isfinite(d), nn, 0)
    far = ~np.isfinite(d)
    scan_grip = cad.in_grip(scan.P)
    scan.grip = scan_grip
    base_mask = far | scan_grip
    nn = np.where(base_mask, len(cad.P), nn)            # index past the end: no feature owns it
    # pad every mask with one False at the end so that index is safe
    pad = lambda m: np.r_[m, False]  # noqa: E731
    results, byid, cache = [], {}, {}
    for s in cad.specs:
        k = s["kind"]
        if k in ("step", "spacing", "angle"):
            continue
        s2 = dict(s)
        s2["_orig"] = s
        for key in ("support", "ring", "wall"):
            if key in s2:
                s2[key] = pad(s2[key])
        cad_view = _PaddedCad(cad)
        if k == "plane":
            r = _measure_plane(s2, cad_view, scan, nn, p)
        elif k == "sphere":
            r = _measure_sphere(s2, cad_view, scan, nn, p)
        elif k == "bars":
            r = _measure_bars(s2, cad_view, scan, nn, p)
        elif k == "ripple":
            r = _measure_ripple(s2, cad_view, scan, nn, p, cache)
        else:
            r = _measure_probe(s2, cad_view, scan, nn, p)
        if s.get("ladder"):
            r["ladder"] = s["ladder"][0]
        results.append(r)
        byid[s["id"]] = r
    for s in cad.specs:
        k = s["kind"]
        if k == "step":
            results.append(_step(s, byid))
        elif k == "spacing":
            results.append(_spacing(s, byid))
        elif k == "angle":
            results.append(_angle(s, byid))
        if s.get("ladder") and k == "step":
            results[-1]["ladder"] = s["ladder"][0]
    for u in cad.unsupported:
        results.append({"id": u["id"], "kind": u["kind"], "status": "not_supported", "reason": u["reason"], "points": 0})
    return results


class _PaddedCad:
    """The CAD with one extra (empty) sample, so the 'no owner' index past the end is safe in masks."""

    def __init__(self, cad):
        self._cad = cad
        self.P = np.r_[cad.P, [[1e9, 1e9, 1e9]]]

    def __getattr__(self, k):
        return getattr(self._cad, k)


def mark_observability(results, datum_normals, p: Params, specs):
    """How much of a uniform surface offset a plane's offset keeps after the rigid fit.

    The point-to-plane fit answers a uniform offset d of every datum point with the translation
    t = -d M^-1 m (M = mean n n^T, m = mean n over the datum points it used; rotations left out). A plane with
    normal n then reads d (1 - n^T M^-1 m) = d q. On a closed datum set m = 0 and q = 1; a fat scan without its
    underside gives q ~ 0 for the treads (the fit slides it down). A plane offset with q < offset_keep is flagged
    `offset_observable: false`: the number is kept and left out of the summaries."""
    if datum_normals is None or len(datum_normals) < 10:
        return []
    M = datum_normals.T @ datum_normals / len(datum_normals)
    m = datum_normals.mean(0)
    w = np.linalg.pinv(M) @ m
    byspec = {s["id"]: s for s in specs}
    hidden = []
    for r in results:
        if r["kind"] != "plane" or r.get("measured") is None:
            continue
        q = 1.0 - float(byspec[r["id"]]["n"] @ w)
        r["offset_sensitivity"] = _r(q, 3)
        r["offset_observable"] = q >= p.offset_keep
        if not r["offset_observable"]:
            hidden.append(r["id"])
    return hidden


def _derived_status(*parts):
    for r in parts:
        if r is None or r.get("status") != "scored":
            return "absent" if r is None or r.get("status") in ("absent", None) else r["status"]
    return "scored"


def _pair_distance(a, b):
    """Distance between two (anti)parallel fitted planes along ONE normal fitted to both point sets together
    (pooled covariance about each set's centroid): separate per-plane normals let the noise tilt of a small
    face couple with the lateral offset between the two faces (treads 16.5 mm apart)."""
    A, B = a["_pts"] - a["_c"], b["_pts"] - b["_c"]
    _, _, Vt = np.linalg.svd(np.r_[A, B], full_matrices=False)
    n = Vt[2] if Vt[2] @ a["_n"] > 0 else -Vt[2]
    return abs(float(n @ (b["_c"] - a["_c"])))


def _step(s, byid):
    a, b = byid.get(s["a"]), byid.get(s["b"])
    out = {"id": s["id"], "kind": "step", "quantity": "height_mm", "nominal": _r(s["nominal"]), "riser_index": s["riser_index"],
           "points": int(min(a.get("points", 0), b.get("points", 0))) if a and b else 0}
    st = _derived_status(a, b)
    if st != "scored":
        return {**out, "status": st}
    h = _pair_distance(a, b)
    return {**out, "status": "scored", "measured": _r(h), "error": _r(h - s["nominal"]), "ratio": _r(h / s["nominal"], 4)}


def _spacing(s, byid):
    a, b = byid.get(s["a"]), byid.get(s["b"])
    out = {"id": s["id"], "kind": "spacing", "quantity": "distance_mm", "nominal": _r(s["nominal"]),
           "points": int(min(a.get("points", 0), b.get("points", 0))) if a and b else 0}
    st = _derived_status(a, b)
    if st != "scored":
        return {**out, "status": st}
    dist = float(np.linalg.norm(a["_c"] - b["_c"]))
    return {**out, "status": "scored", "measured": _r(dist), "error": _r(dist - s["nominal"])}


def _angle(s, byid):
    a = byid.get(s["a"])
    b = byid.get(s["b"]) if s["b"] else None
    out = {"id": s["id"], "kind": "angle", "quantity": "angle_deg", "nominal": _r(s["nominal"]), "rule": s["rule"],
           "points": int(a.get("points", 0)) if a else 0}
    st = _derived_status(a) if s["b"] is None else _derived_status(a, b)
    if st != "scored":
        return {**out, "status": st}
    nb = b["_n"] if b is not None else np.array([0, 0, 1.0])
    ang = math.degrees(math.acos(float(np.clip(a["_n"] @ nb, -1, 1))))
    val = 180 - ang if s["id"].startswith("angle:") else ang
    return {**out, "status": "scored", "measured": _r(val, 4), "error": _r(val - s["nominal"], 4)}


# ----------------------------------------------------------------------------- lengths and scale

def lengths(cad: Cad, results, sheet=None) -> list[dict]:
    """Lengths for the scale: unidirectional (sphere spacings, same-facing parallel planes: free of a surface
    offset) and bidirectional (opposite faces with material between, +2 offset; facing each other, -2 offset;
    sphere diameters, +2)."""
    p = cad.p
    byid = {r["id"]: r for r in results}
    out = []
    specs = {s["id"]: s for s in cad.specs}
    for r in results:
        if r["kind"] == "spacing" and r["status"] == "scored":
            sp = specs[r["id"]]
            d = _unit(specs[sp["b"]]["c"] - specs[sp["a"]]["c"])
            out.append({"id": r["id"], "kind": "uni", "offset_coeff": 0, "nominal": r["nominal"], "measured": r["measured"],
                        "direction": [_r(v, 4) for v in d]})
        if r["kind"] == "sphere" and r["status"] == "scored":
            out.append({"id": f"diameter:{r['id']}", "kind": "bi", "offset_coeff": 2, "nominal": r["nominal"], "measured": r["measured"],
                        "direction": None})
    # only planes whose usable face is at least min_face_mm wide carry a length (a 1.5 mm riser strip does not)
    planes = [(s, byid[s["id"]]) for s in cad.specs if s["kind"] == "plane" and byid.get(s["id"], {}).get("status") == "scored"
              and min(s.get("span", [0])) >= p.min_face_mm]
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            (si, ri), (sj, rj) = planes[i], planes[j]
            dot = float(si["n"] @ sj["n"])
            if abs(dot) < math.cos(math.radians(1)):
                continue
            n = si["n"]
            if dot > 0:
                L = abs(sj["d"] - si["d"])
                if L < p.min_length:
                    continue
                m = _pair_distance(ri, rj)
                out.append({"id": f"{si['id']}|{sj['id']}", "kind": "uni", "offset_coeff": 0, "nominal": _r(L), "measured": _r(m),
                            "direction": [_r(v, 4) for v in n]})
            else:
                L = abs(si["d"] + sj["d"])      # antiparallel: n_j = -n_i, planes n.x = d_i and -n.x = d_j
                if L < p.min_length:
                    continue
                away = (si["d"] + sj["d"]) > 0  # outward normals point away from each other: material between
                m = _pair_distance(ri, rj)
                out.append({"id": f"{si['id']}|{sj['id']}", "kind": "bi", "offset_coeff": 2 if away else -2,
                            "nominal": _r(L), "measured": _r(m), "direction": [_r(v, 4) for v in n]})
    return out


def _direction_groups(items, cos_tol=math.cos(math.radians(15))):
    """Cluster lengths by the axis they measure (sign ignored)."""
    groups = []
    for x in items:
        d = np.asarray(x["direction"], float)
        for g in groups:
            if abs(g["axis"] @ d) > cos_tol:
                g["items"].append(x)
                break
        else:
            groups.append({"axis": d, "items": [x]})
    return groups


def _ratio_fit(items, p: Params):
    """LS ratio over lengths with a 3 MAD rejection INSIDE this set; standard error with a floor of
    p.length_sigma_mm per length (a single length still gets an honest uncertainty)."""
    Ln = np.array([x["reference"] for x in items], float)
    m = np.array([x["measured"] for x in items], float)
    ratio = m / Ln
    med = np.median(ratio)
    mad = np.median(np.abs(ratio - med)) * 1.4826
    keep = np.abs(ratio - med) <= 3 * mad + 0.002
    s = float((m[keep] * Ln[keep]).sum() / (Ln[keep] ** 2).sum())
    resid = m[keep] - s * Ln[keep]
    sig = max(float(np.sqrt((resid ** 2).sum() / max(1, keep.sum() - 1))) if keep.sum() > 1 else 0.0, p.length_sigma_mm)
    se = sig / math.sqrt(float((Ln[keep] ** 2).sum()))
    return s, se, keep


def estimate_scale(L: list[dict], p: Params) -> dict:
    """Scale (scan / true) from the unidirectional lengths, per measuring direction.

    The lengths are grouped by the axis they measure. Outliers are rejected inside a group only, never a
    whole direction. When two directions disagree by more than max(anisotropy_pct, 3 combined SE) the scan is
    anisotropic: per-direction scales and a diagonal per-axis model (ratio - 1 = sum_a d_a^2 e_a over all
    lengths, manifest axes) are reported with a warning, and the scale removal divides each axis by its own
    factor. Otherwise one LS ratio over all kept lengths."""
    uni = [x for x in L if x["kind"] == "uni" and x["reference"] >= p.min_length]
    bi = [x for x in L if x["kind"] == "bi" and x["reference"] >= p.min_length]
    out = {"ratio": None, "error_pct": None, "offset_mm": None, "method": None, "per_axis": None, "anisotropy": None,
           "lengths": L}
    if uni:
        groups = _direction_groups(uni)
        kept = []
        for g in groups:
            g["ratio"], g["se"], keep = _ratio_fit(g["items"], p)
            for x, k in zip(g["items"], keep):
                x["used"] = bool(k)
                if k:
                    kept.append(x)
        s_all, se_all, _ = _ratio_fit(kept, p)
        report = [{"axis": [_r(v, 3) for v in g["axis"]], "ratio": _r(g["ratio"], 6), "error_pct": _r(100 * (g["ratio"] - 1), 4),
                   "std_error_pct": _r(100 * g["se"], 4), "lengths": len(g["items"])} for g in groups]
        disagree = []
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                diff = abs(groups[i]["ratio"] - groups[j]["ratio"])
                lim = max(p.anisotropy_pct / 100, 3 * math.hypot(groups[i]["se"], groups[j]["se"]))
                if diff > lim:
                    disagree.append((i, j, diff))
        out.update(ratio=s_all, std_error_pct=100 * se_all, per_direction=report,
                   method=f"unidirectional lengths, {len(groups)} direction(s), LS ratio over {len(kept)} lengths")
        if disagree:
            D = np.array([np.asarray(x["direction"], float) ** 2 for x in kept])
            w = np.array([x["reference"] for x in kept], float)
            y = np.array([x["measured"] / x["reference"] - 1 for x in kept])
            seen = (D * w[:, None] ** 2).sum(0) > 1e-6 * (w ** 2).sum()
            e = np.full(3, np.nan)
            if seen.any():
                e[seen] = np.linalg.lstsq(D[:, seen] * w[:, None], y * w, rcond=None)[0]
            # an axis no length measures gets the mean of the measured axes (flagged measured: false)
            e = np.where(np.isfinite(e), e, float(np.nanmean(e)) if np.isfinite(e).any() else s_all - 1)
            out["per_axis"] = {"xyz"[k]: {"ratio": _r(1 + e[k], 6), "error_pct": _r(100 * e[k], 4), "measured": bool(seen[k])}
                               for k in range(3)}
            i, j, diff = max(disagree, key=lambda t: t[2])
            out["anisotropy"] = {"max_difference_pct": _r(100 * diff, 4),
                                 "rule": f"directions differ by > max({p.anisotropy_pct:g} %, 3 combined SE)",
                                 "pairs": [[report[a]["axis"], report[b]["axis"], _r(100 * d, 4)] for a, b, d in disagree]}
            out["method"] += ("; ANISOTROPIC: ratio = mean of the measured per-axis ratios (one number does not "
                              "describe the scan); per-axis scale (diagonal in the manifest frame) used for the scale removal")
            out["ratio"] = float(np.mean([1 + e[k] for k in range(3) if seen[k]]))
        if bi:
            def predicted(x):
                if out["per_axis"] is None or x["direction"] is None:
                    return s_all
                d2 = np.asarray(x["direction"], float) ** 2
                return 1 + float(d2 @ np.array([out["per_axis"][a]["ratio"] - 1 for a in "xyz"]))
            delta = np.median([(x["measured"] - predicted(x) * x["reference"]) / x["offset_coeff"] for x in bi])
            out["offset_mm"] = float(delta)
            out["offset_method"] = f"median over {len(bi)} bidirectional lengths given the scale"
    elif len(bi) >= 2 and max(x["reference"] for x in bi) - min(x["reference"] for x in bi) >= 2 * p.min_length:
        A = np.array([[x["reference"], x["offset_coeff"]] for x in bi], float)
        m = np.array([x["measured"] for x in bi])
        sol, *_ = np.linalg.lstsq(A, m, rcond=None)
        for x in bi:
            x["used"] = True
        out.update(ratio=float(sol[0]), offset_mm=float(sol[1]),
                   method=f"joint least squares of scale and surface offset over {len(bi)} bidirectional lengths "
                          "(no unidirectional length; anisotropy not testable)")
    elif bi:
        out.update(method="not determinable: only bidirectional lengths of one size, where scale and surface "
                          "offset cannot be told apart",
                   bidirectional_ratio_if_no_offset=_r(float(np.median([x["measured"] / x["reference"] for x in bi])), 6))
    else:
        out.update(method="not determinable: no length of at least min_length between scored features")
    if out["ratio"] is not None:
        out["error_pct"] = _r(100 * (out["ratio"] - 1), 4)
        out["ratio"] = _r(out["ratio"], 6)
        out["offset_mm"] = _r(out["offset_mm"])
        if out.get("std_error_pct") is not None:
            out["std_error_pct"] = _r(out["std_error_pct"], 5)
    return out


# ----------------------------------------------------------------------------- inspection sheet

_SHEET_RULES = [
    (r"overall size along ([xyz])", "size"),
    (r"riser (\d+) height", "riser"),
    (r"ball (\w) diameter", "ball"),
    (r"hole diameter ([\d.]+)", "hole_d"),
    (r"pad height ([\d.]+)", "pad"),
    (r"counterbore diameter", "counterbore_d"),
    (r"key depth", "key_depth"),
]
# Rows whose rule matches several features, resolved by hand: (object, dimension) -> feature id.
# composite_v2 02_mechanical has two 6 mm holes; the sheet's "hole diameter 6" is the 6 x 12 blind hole of the
# depth ladder (the sheet lists the four ladder holes 9 / 7.5 / 6 / 4.5, builder `inspect`), not the 6 x 21 hole
# met by the cross hole. Checked over every object of v3 and composite_v2: this is the only ambiguous row.
SHEET_EXPLICIT = {("02_mechanical", "hole diameter 6"): "hole_6x12"}
SHEET_MAPPING_DOC = {
    "overall size along x|y|z": "distance between the two outermost opposite planes on that axis (bidirectional), when both are CAD planes at the bounding box",
    "riser k height": "step k (plane to plane, tread chain in manifest order)",
    "ball a|b|c diameter": "fitted diameter of sphere_a|b|c",
    "hole diameter D": "fitted wall-circle diameter of the hole with diameter_mm D",
    "pad height H": "recovered height of region pad_+H",
    "counterbore diameter": "fitted bore-wall diameter",
    "key depth": "recovered depth of region key",
}


def read_sheet(path, obj) -> list[dict]:
    tag = f"{obj['id']:02d}_{obj['name']}"
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("object") != tag:
                continue
            m = (row.get("measured_mm") or "").strip()
            rows.append({"dimension": row["dimension"], "nominal_mm": float(row["nominal_mm"]),
                         "measured_mm": float(m) if m else None})
    return rows


def _size_lengths(cad: Cad, results):
    """Overall sizes along x, y, z from the outermost axis planes when they bound the CAD box."""
    byid = {r["id"]: r for r in results}
    out = {}
    for ax in range(3):
        pos = neg = None
        for s in cad.specs:
            if s["kind"] != "plane" or abs(s["n"][ax]) < 0.9999:
                continue
            if s["n"][ax] > 0 and abs(s["d"] - cad.hi[ax]) < 0.05:
                pos = s
            if s["n"][ax] < 0 and abs(-s["d"] - cad.lo[ax]) < 0.05:
                neg = s
        if pos and neg:
            a, b = byid.get(pos["id"]), byid.get(neg["id"])
            val = None
            if a and b and a["status"] == "scored" and b["status"] == "scored" and "_pts" in a and "_pts" in b:
                val = _pair_distance(a, b)               # fitted normals: independent of the rigid pose
            out["xyz"[ax]] = {"planes": [pos["id"], neg["id"]], "nominal": float(cad.hi[ax] - cad.lo[ax]), "measured": val}
    return out


def sheet_candidates(dim, cad: Cad):
    """Feature ids a sheet row could mean, by its text (None: no rule matches)."""
    specs = cad.specs
    for pat, kind in _SHEET_RULES:
        m = re.fullmatch(pat, dim)
        if not m:
            continue
        if kind == "size":
            return [f"size_{m.group(1)}"]
        if kind == "riser":
            return [s["id"] for s in specs if s["kind"] == "step" and s["riser_index"] == int(m.group(1))]
        if kind == "ball":
            return [s["id"] for s in specs if s["id"] == f"sphere_{m.group(1)}"]
        if kind == "hole_d":
            return [s["id"] for s in specs if s["kind"] == "hole" and abs(s["extra"]["diameter_mm"] - float(m.group(1))) < 1e-6]
        if kind == "pad":
            return [s["id"] for s in specs if s["id"] == f"pad_+{float(m.group(1)):g}"]
        if kind == "counterbore_d":
            return [s["id"] for s in specs if s["kind"] == "counterbore"]
        if kind == "key_depth":
            return [s["id"] for s in specs if s["id"] == "key"]
    return None


def map_sheet(rows, cad: Cad, results, explicit=None):
    """Each sheet row -> the feature it measures. A row whose rule matches several features is `ambiguous`
    (candidates listed, not used) unless ``explicit`` (default SHEET_EXPLICIT) names the feature."""
    explicit = SHEET_EXPLICIT if explicit is None else explicit
    tag = f"{cad.obj['id']:02d}_{cad.obj['name']}"
    byid = {r["id"]: r for r in results}
    sizes = _size_lengths(cad, results)
    mapped, unmapped, ambiguous = [], [], []
    for row in rows:
        dim = row["dimension"]
        cands = sheet_candidates(dim, cad)
        if cands and dim.startswith("overall size") and dim[-1] not in sizes:
            cands = []
        if not cands:
            unmapped.append(dim)
            continue
        source = "rule"
        if len(cands) > 1:
            if (tag, dim) in explicit and explicit[(tag, dim)] in cands:
                cands, source = [explicit[(tag, dim)]], "explicit table"
            else:
                ambiguous.append({"dimension": dim, "candidates": cands, "status": "ambiguous",
                                  "note": "several features match; not used (add it to SHEET_EXPLICIT)"})
                continue
        fid = cands[0]
        if fid.startswith("size_"):
            sz = sizes[fid[-1]]
            scan_val, status = sz["measured"], "scored" if sz["measured"] is not None else "absent"
        else:
            r = byid.get(fid, {"status": "absent"})
            if dim.startswith(("hole diameter", "counterbore diameter")):
                scan_val = r.get("diameter_measured") if r["status"] == "scored" else None
                status = r.get("diameter_status", r["status"]) if r["status"] == "scored" else r["status"]
            else:
                scan_val, status = (r.get("measured") if r["status"] == "scored" else None), r["status"]
        entry = {"dimension": dim, "feature": fid, "mapped_by": source, "nominal_mm": row["nominal_mm"],
                 "measured_print_mm": row["measured_mm"], "scan_mm": _r(scan_val), "status": status,
                 "scan_vs_cad_mm": _r(scan_val - row["nominal_mm"]) if scan_val is not None else None,
                 "scan_vs_print_mm": _r(scan_val - row["measured_mm"]) if scan_val is not None and row["measured_mm"] is not None else None,
                 "print_vs_cad_mm": _r(row["measured_mm"] - row["nominal_mm"]) if row["measured_mm"] is not None else None}
        mapped.append(entry)
    return {"mapped": mapped, "unmapped": unmapped, "ambiguous": ambiguous,
            "sizes": {k: {**v, "measured": _r(v["measured"])} for k, v in sizes.items()}}


def _apply_print_references(L, sheet_map, results):
    """Reference of each length: the caliper value of the print when the sheet has it, else the CAD nominal."""
    by_feature = {m["feature"]: m for m in sheet_map["mapped"]} if sheet_map else {}
    steps = sorted([r for r in results if r["kind"] == "step"], key=lambda r: r["riser_index"])
    for x in L:
        x["reference"], x["reference_source"] = x["nominal"], "cad"
        fid = x["id"].split("diameter:")[-1]
        m = by_feature.get(fid)
        if x["id"].startswith("diameter:") and m and m["measured_print_mm"] is not None:
            x["reference"], x["reference_source"] = m["measured_print_mm"], "print (sheet)"
    if not sheet_map:
        return L
    # overall sizes and tread chains measured on the print
    for x in L:
        a, _, b = x["id"].partition("|")
        for ax in "xyz":
            m = by_feature.get(f"size_{ax}")
            sz = sheet_map["sizes"].get(ax)
            if m and sz and set(sz["planes"]) == {a, b} and m["measured_print_mm"] is not None:
                x["reference"], x["reference_source"] = m["measured_print_mm"], "print (sheet)"
        ta, tb = re.fullmatch(r"tread_(\d+)", a), re.fullmatch(r"tread_(\d+)", b)
        if ta and tb and steps:
            lo, hi = sorted((int(ta.group(1)), int(tb.group(1))))
            chain = [s for s in steps if s["id"].split(":")[1] in {f"tread_{k}|tread_{k - 1}" for k in range(lo + 1, hi + 1)}]
            vals = [by_feature.get(s["id"], {}).get("measured_print_mm") for s in chain]
            if len(chain) == hi - lo and all(v is not None for v in vals):
                x["reference"], x["reference_source"] = float(sum(vals)), "print (sheet, sum of risers)"
    # A length the sheet does not measure keeps the CAD nominal times the print's own size ratio along its
    # direction (overall sizes on the sheet), so lengths with and without a caliper value do not disagree and
    # fake an anisotropy when the print itself is off scale.
    k = {}
    for ax in "xyz":
        m = by_feature.get(f"size_{ax}")
        if m and m["measured_print_mm"] is not None:
            k[ax] = m["measured_print_mm"] / m["nominal_mm"]
    if k:
        for x in L:
            if x["reference_source"] != "cad":
                continue
            d = None if x.get("direction") is None else np.abs(np.asarray(x["direction"], float))
            if d is None:
                if len(k) == 3:
                    f = float(np.mean(list(k.values())))
                else:
                    continue
            elif all(d[i] < 1e-3 or "xyz"[i] in k for i in range(3)):
                f = float(math.sqrt(sum(d[i] ** 2 * k["xyz"[i]] ** 2 for i in range(3) if d[i] >= 1e-3)))
            else:
                continue
            x["reference"], x["reference_source"] = x["nominal"] * f, "cad x print size ratio (sheet overall sizes)"
    return L


# ----------------------------------------------------------------------------- summaries and ladders

def summaries(results) -> dict:
    groups = {
        "sphere_diameter_error_mm": [r.get("error") for r in results if r["kind"] == "sphere" and r["status"] == "scored"],
        "sphere_form_range_mm": [r["form"]["range"] for r in results if r["kind"] == "sphere" and r["status"] == "scored"],
        "sphere_spacing_error_mm": [r.get("error") for r in results if r["kind"] == "spacing" and r["status"] == "scored"],
        "plane_flatness_range_mm": [r["form"]["range"] for r in results if r["kind"] == "plane" and r["status"] == "scored"],
        "plane_flatness_rms_mm": [r["form"]["rms"] for r in results if r["kind"] == "plane" and r["status"] == "scored"],
        "plane_offset_error_mm": [r.get("error") for r in results if r["kind"] == "plane" and r["status"] == "scored" and not r["implicit"]
                                  and r.get("offset_observable", True)],
        "angle_error_deg": [r.get("error") for r in results if r["kind"] == "angle" and r["status"] == "scored"],
        "step_height_error_mm": [r.get("error") for r in results if r["kind"] == "step" and r["status"] == "scored"],
        "depth_height_error_mm": [r.get("error") for r in results if r["kind"] in ("groove", "ridge", "hole", "counterbore", "pocket", "pad", "engraved", "embossed", "bars")
                                  and r["status"] == "scored"],
        "recovery_loss": [1 - r["ratio"] for r in results if r.get("ratio") is not None and r["kind"] not in ("step",) and r["status"] == "scored"],
        "hole_diameter_error_mm": [r.get("diameter_error") for r in results if r.get("diameter_status") == "scored"],
        "ripple_amplitude_error_mm": [r.get("error") for r in results if r["kind"] == "ripple" and r["status"] == "scored"],
    }
    out = {k: _stats(v) for k, v in groups.items()}
    out = {k: ({kk: (_r(vv) if isinstance(vv, float) else vv) for kk, vv in v.items()} if v else None) for k, v in out.items()}
    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    out["status_counts"] = counts
    return out


def ladders(cad: Cad, results, p: Params) -> dict:
    byid = {r["id"]: r for r in results}
    groups = {}
    for s in cad.specs:
        if s.get("ladder"):
            name, key, harder = s["ladder"]
            groups.setdefault(name, (harder, []))[1].append((key, byid[s["id"]]))
    out = {}
    for name, (harder, members) in groups.items():
        members.sort(key=lambda m: m[0], reverse=(harder == "smaller"))     # easiest first
        rows = [{"id": r["id"], "key": key, "status": r["status"], "ratio": r.get("ratio")} for key, r in members]

        def hardest(th):
            ok = [m for m in rows if m["status"] == "scored" and m["ratio"] is not None and m["ratio"] >= th]
            return ok[-1]["key"] if ok else None
        flags = [m["status"] == "scored" and (m["ratio"] or 0) >= p.recovered for m in rows]
        non_monotone = any(not a and b for a, b in zip(flags, flags[1:]))
        out[name] = {"harder": harder, "smallest_recovered": hardest(p.recovered), "smallest_recovered_strict": hardest(p.recovered_strict),
                     "absent": [m["id"] for m in rows if m["status"] == "absent"], "non_monotone": non_monotone, "members": rows}
    out["_rule"] = (f"recovered = scored (enough scan points) and measured / nominal >= {p.recovered:g} "
                    f"(strict: >= {p.recovered_strict:g}); absent members never count as recovered")
    return out


# ----------------------------------------------------------------------------- surface deviation

def surface_deviation(cad: Cad, scan: Scan) -> dict:
    keep = ~cad.in_grip(scan.P)
    d = cad.scene.compute_signed_distance(o3d.core.Tensor(scan.P[keep].astype(np.float32))).numpy().astype(float)
    sd = {"n": int(len(d)), "mean": _r(d.mean()), "std": _r(d.std()), "p10": _r(np.percentile(d, 10)),
          "p90": _r(np.percentile(d, 90)), "min": _r(d.min()), "max": _r(d.max())}
    a = np.abs(d)
    ad = {"n": int(len(a)), "mean": _r(a.mean()), "std": _r(a.std()), "p90": _r(np.percentile(a, 90)), "max": _r(a.max())}
    cd, _ = cKDTree(scan.P).query(cad.P[~cad.grip], distance_upper_bound=1.0)
    return {"signed_mm": sd, "abs_mm": ad, "cad_coverage_within_1mm": _r(float(np.mean(np.isfinite(cd))), 4),
            "rule": "scan samples -> CAD surface, positive outside the CAD (scan fat), grip region left out"}


# ----------------------------------------------------------------------------- main entry

_CAD_CACHE: dict = {}


def get_cad(manifest_path, name, params: Params) -> Cad:
    key = (str(Path(manifest_path).resolve()), str(name), params)
    if key not in _CAD_CACHE:
        meta, obj, folder = load_object(manifest_path, name)
        V, F = load_reference_mm(folder, obj)
        _CAD_CACHE[key] = Cad(V, F, obj, meta, params)
    return _CAD_CACHE[key]


def cad_self(cad: Cad) -> dict:
    """The scorer run on the CAD itself: the floor set by the tessellation and the measuring rules."""
    if cad._self_cache is None:
        scan = Scan(cad.V, cad.F, cad.p, seed=777)
        cad._self_cache = {r["id"]: r for r in measure(cad, scan, cad.p)}
    return cad._self_cache


def _orient(scan: Scan, cad: Cad, warnings):
    d, j = cad.tree.query(scan.P, distance_upper_bound=1.0)
    ok = np.isfinite(d)
    if ok.sum() < 100:
        warnings.append("few scan points near the CAD after registration: facing check off")
        scan.check_facing = False
        return
    agree = float(np.mean(np.einsum("ij,ij->i", scan.N[ok], cad.N[j[ok]]) > 0))
    if agree < 0.3:
        scan.F = scan.F[:, ::-1].copy()
        scan.N = -scan.N
        scan.fn = -scan.fn
        scan.scene = _scene(scan.V, scan.F)
        warnings.append("scan faces were inward: flipped")
    elif agree < 0.7:
        scan.check_facing = False
        warnings.append(f"scan face orientation inconsistent ({agree:.0%} agree with the CAD): ray facing check off")


def _clean(results):
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]


def score(scan_V, scan_F, manifest_path, name, *, units="auto", sheet_path=None, params: Params | None = None,
          cad_baseline=True) -> dict:
    """Score one scan mesh (vertices, faces) against one object of a print manifest. See the module doc."""
    p = params or Params()
    cad = get_cad(manifest_path, name, p)
    V = np.asarray(scan_V, float)
    if units == "m" or (units == "auto" and np.ptp(V, axis=0).max() < 2.0):
        V = V * 1000.0
    warnings = []
    scan0 = Scan(V, scan_F, p, seed=p.seed)
    T, coarse = coarse_align(scan0.P, cad, p)
    T, basin = choose_basin(scan0.P, cad, T, p)
    T, fine0 = fine_rigid(scan0.P, cad, T, p)
    T, turn = choose_turn(scan0.V, scan0.F, cad, T)
    if turn is not None:
        T, fine0 = fine_rigid(scan0.P, cad, T, p)
    scan = scan0.transformed(T, p)
    _orient(scan, cad, warnings)
    res_a = measure(cad, scan, p)
    hidden = mark_observability(res_a, fine0.pop("_normals"), p, cad.specs)
    if hidden:
        warnings.append("plane offsets not observable (no datum surface faces against them, so the rigid fit can "
                        "absorb an offset along their normal; kept, left out of the summaries): " + ", ".join(hidden))

    sheet_rows = read_sheet(sheet_path, cad.obj) if sheet_path else []
    sheet_map = map_sheet(sheet_rows, cad, res_a) if sheet_path else None
    L = _apply_print_references(lengths(cad, res_a), sheet_map, res_a)
    scale = estimate_scale(L, p)

    # global similarity for comparison only (compare_models.symmetric_fit with a free scale)
    try:
        cm = _compare_models()
        rng = np.random.default_rng(p.seed)
        A = scan.P[~cad.in_grip(scan.P)]
        A = A[rng.choice(len(A), min(len(A), 20000), replace=False)] / 1000
        B = cad.P[~cad.grip]
        B = B[rng.choice(len(B), min(len(B), 20000), replace=False)] / 1000
        S, _, _ = cm.symmetric_fit(A, B, np.eye(4), True)
        similarity = _r(float(1 / np.cbrt(np.linalg.det(S[:3, :3]))), 6)
    except Exception as e:  # pragma: no cover - comparison only
        similarity = None
        warnings.append(f"similarity fit failed: {e}")

    # second pass with the measured scale removed
    res_b, fine_b = None, None
    if scale["ratio"]:
        k = np.full(3, scale["ratio"]) if scale["per_axis"] is None else np.array([scale["per_axis"][a]["ratio"] for a in "xyz"])
        c = scan.P.mean(0)
        S = np.eye(4)
        S[:3, :3] = np.diag(1 / k)
        S[:3, 3] = c - c / k
        if scale["anisotropy"]:
            warnings.append("anisotropic scale: directions disagree by %.3f %% (per axis %s); the scale removal divides "
                            "each manifest axis by its own factor" % (scale["anisotropy"]["max_difference_pct"],
                                                                    {a: scale["per_axis"][a]["error_pct"] for a in "xyz"}))
        scaled = scan.transformed(S, p)
        Tb, fine_b = fine_rigid(scaled.P, cad, np.eye(4), p)
        scaled = scaled.transformed(Tb, p)
        scaled.check_facing = scan.check_facing
        res_b = measure(cad, scaled, p)
        mark_observability(res_b, fine_b.pop("_normals"), p, cad.specs)
    else:
        warnings.append("no length to measure the scale: shape metrics are reported as measured only")

    base = cad_self(cad) if cad_baseline else {}
    for r in res_a + (res_b or []):
        b = base.get(r["id"])
        if b is not None and b.get("measured") is not None:
            r["cad_self"] = b["measured"]
    if sheet_map:
        by_feature = {m["feature"]: m for m in sheet_map["mapped"]}
        for r in res_a:
            m = by_feature.get(r["id"])
            if m and m["measured_print_mm"] is not None:
                r["measured_print"] = m["measured_print_mm"]
                if r.get("measured") is not None and r["kind"] in ("sphere", "step", "pad", "pocket", "engraved", "embossed"):
                    r["error_vs_print"] = _r(r["measured"] - m["measured_print_mm"])
    dev = surface_deviation(cad, scan)
    absent = [r["id"] for r in res_a if r["status"] == "absent"]
    if absent:
        warnings.append(f"absent features (too few scan points / probe hits): {', '.join(absent)}")
    for st, text in (("deviates", "features with scan surface beyond the band on their footprint (not scored)"),
                     ("no_reference", "depths / heights without a scanned reference surface (not scored)")):
        ids = [r["id"] for r in res_a if r["status"] == st]
        if ids:
            warnings.append(f"{text}: {', '.join(ids)}")
    out = {
        "schema": SCHEMA,
        "object": f"{cad.obj['id']:02d}_{cad.obj['name']}",
        "manifest": {"set": cad.meta.get("set"), "path": str(manifest_path)},
        "params": {k: v for k, v in p.__dict__.items()},
        "registration": {"coarse": coarse, "fine": "robustly trimmed (3 MAD about the median signed residual, at least the %d %% quantile) point-to-plane rigid ICP on datum surfaces "
                         "(planes and body; grip, spheres, grooves, holes, regions and ripple faces left out); no scale"
                         % round(100 * p.trim), "turn": turn, "basin": basin, "residual": fine0, "T_manifest_scan_mm": T.tolist(),
                         "scale_removed_residual": fine_b},
        "scale": {**scale, "similarity_scale_comparison_only": similarity,
                  "note": "ratio = scan / true from lengths; similarity_scale is the free scale of a global similarity "
                          "fit (absorbs a surface offset, so it is not the scale)"},
        "surface_deviation": dev,
        "features": _clean(res_a),
        "features_scale_removed": _clean(res_b) if res_b else None,
        "summaries": {"as_measured": summaries(res_a), "scale_removed": summaries(res_b) if res_b else None},
        "ladders": {"as_measured": ladders(cad, res_a, p), "scale_removed": ladders(cad, res_b, p) if res_b else None},
        "inspection": sheet_map,
        "warnings": warnings,
    }
    return out


# ----------------------------------------------------------------------------- simulated scans

def subdivide(V, F, max_edge, max_faces=1_500_000):
    """Split triangles until every edge is below max_edge; max_edge grows when that would exceed max_faces
    (long thin strips, as on the chirp wall, multiply by 4 per halving)."""
    longest = np.linalg.norm(V[F] - V[F[:, [1, 2, 0]]], axis=2).max(1)
    while (4.0 ** np.ceil(np.log2(np.maximum(longest / max_edge, 1)))).sum() > max_faces:
        max_edge *= 1.5
    V2, F2 = trimesh.remesh.subdivide_to_size(V, F, max_edge, max_iter=12)
    m = trimesh.Trimesh(V2, F2, process=False)
    m.merge_vertices()
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def offset_surface(V, F, d, sharp_deg=20.0):
    """Every vertex moved so the faces move ``d`` along their normals (positive: the scan is fat). Smooth
    vertices move along the normal; at sharp vertices the move is the min-norm x with n_i . x = d for the
    distinct face-normal groups (a miter), so a large flat face moves exactly d."""
    m = trimesh.Trimesh(V, F, process=False)
    vn = np.asarray(m.vertex_normals)
    fn = np.asarray(m.face_normals)
    vf = np.asarray(m.vertex_faces)
    valid = vf >= 0
    dots = np.einsum("vkj,vj->vk", fn[np.where(valid, vf, 0)], vn)
    dots[~valid] = 1
    disp = d * vn
    cos_t = math.cos(math.radians(sharp_deg))
    for v in np.flatnonzero(dots.min(1) < cos_t):
        groups = []
        for nrm in fn[vf[v][valid[v]]]:
            for g in groups:
                if g[0] @ nrm > cos_t:
                    g[1].append(nrm)
                    break
            else:
                groups.append((nrm, [nrm]))
        A = np.array([_unit(np.sum(g[1], axis=0)) for g in groups])
        x = np.linalg.lstsq(A, np.full(len(A), d), rcond=None)[0]
        if np.linalg.norm(x) <= 2 * abs(d):     # slivers / folds: keep the plain normal move
            disp[v] = x
    return V + disp


def round_edges(V, F, r, voxel=0.25):
    """Morphological opening then closing of the solid with a ball of radius r (rounds convex and concave
    edges). Exact signed distances on a voxel grid; opening = dist(x, I) - r with I = {sdf <= -r}, closing =
    r - dist(x, E) with E = {sdf_open >= r}; both distances are exact distances to the marching-cubes surface
    of I and E (a nearest-voxel estimate overshoots at the creases of E and I), then marching cubes at 0."""
    from skimage import measure as skm
    pad = 2 * r + 4 * voxel
    lo = np.floor((V.min(0) - pad) / voxel) * voxel + voxel / 2
    hi = V.max(0) + pad
    axes = [np.arange(a, b + voxel, voxel) for a, b in zip(lo, hi)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).astype(np.float32)
    shape = G.shape[:3]
    G = G.reshape(-1, 3)
    sdf = _scene(V, F).compute_signed_distance(o3d.core.Tensor(G)).numpy().astype(float)
    band = np.abs(sdf) < 2 * r + 3 * voxel

    def iso(values, level):
        v, f, _, _ = skm.marching_cubes(values.reshape(shape), level, spacing=(voxel,) * 3)
        return v + lo, f

    def dist(points, mesh):
        return _scene(*mesh).compute_distance(o3d.core.Tensor(points)).numpy().astype(float)

    sdf_o = sdf.copy()
    sel = band & (sdf > -r)
    if (sdf <= -r).any():
        sdf_o[sel] = dist(G[sel], iso(sdf, -r)) - r
    else:
        sdf_o[sel] = np.maximum(sdf[sel], r)
    # E's tips (the offset surfaces meeting over a concave crease) are where marching cubes cuts most, which
    # would raise a rounded groove floor: add exact points of E, y + r n(y) for y on the CAD that stay r away
    # from the CAD (the opening only shrinks the solid, so they are in E), and take the nearer of the two.
    area = float(np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum() / 2)
    Y, fid = sample_with_faces(V, F, int(min(2_000_000, 30 * area)), seed=99)
    Y = Y + r * _face_normals(V, F)[fid]
    Y = Y[_scene(V, F).compute_distance(o3d.core.Tensor(Y.astype(np.float32))).numpy() >= r - 1e-4]
    sdf_c = sdf_o.copy()
    sel = band & (sdf_o < r)
    d_e = np.minimum(dist(G[sel], iso(sdf_o, r)), cKDTree(Y).query(G[sel], distance_upper_bound=r + 2 * voxel, workers=-1)[0])
    sdf_c[sel] = r - d_e
    verts, faces = iso(sdf_c, 0.0)
    m = trimesh.Trimesh(verts, faces, process=False)
    if m.volume < 0:
        faces = faces[:, ::-1]
    return np.asarray(verts, float), np.asarray(faces, np.int64)


def random_pose(rng, translate=40.0):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, rng.uniform(-translate, translate, 3)
    return T


def feature_faces(V, F, feature, pad=0.3):
    """Faces of the CAD (mm) that belong to one manifest feature (to delete it from a simulated scan)."""
    C = V[F].mean(1)
    t = feature["type"]
    if t == "sphere":
        c = np.array(feature["centre_mm"])
        return (np.linalg.norm(C - c, axis=1) < feature["radius_mm"] + pad) & (C[:, 2] > feature.get("usable_above_z_mm", -1e9) - 1)
    if t == "hole":
        cx, cy = feature["axis_mm"]
        rho = np.hypot(C[:, 0] - cx, C[:, 1] - cy)
        return (rho < feature["diameter_mm"] / 2 + pad) & (C[:, 2] < feature["top_z_mm"] - 0.01)
    if t == "region":
        lo, hi = np.array(feature["lo_mm"]), np.array(feature["hi_mm"])
        return np.all((C > lo - pad) & (C < hi + pad), axis=1)
    raise ValueError(f"cannot delete a {t}")


def simulate(V, F, *, scale=1.0, offset=0.0, round_r=0.0, noise=0.0, holes=0, delete=(), pose=False,
             max_edge=1.0, voxel=0.25, seed=0, obj=None, bulge=(), delete_boxes=()):
    """A simulated scan (mm) of the CAD with known errors: rounding (voxel), offset along normals, uniform
    scale about the CAD centroid, normal noise, random holes, deleted features (names from ``obj``), pose.
    ``scale`` may be one factor or three (per manifest axis: an anisotropic stretch). ``bulge``: (centre,
    radius, height) bumps moved along the vertex normals with a cos^2 profile; ``delete_boxes``: (lo, hi) boxes
    whose faces are removed.
    Returns (V, F, T_applied) with T_applied the rigid pose put on the scan (identity when pose is False)."""
    rng = np.random.default_rng(seed)
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    centre = V.mean(0)
    if round_r > 0:
        V, F = round_edges(V, F, round_r, voxel)
    else:
        V, F = subdivide(V, F, max_edge)
    if delete or delete_boxes:
        drop = np.zeros(len(F), bool)
        feats = {f["name"]: f for f in obj["features"]} if obj else {}
        for nm in delete:
            drop |= feature_faces(V, F, feats[nm])
        C = V[F].mean(1)
        for lo, hi in delete_boxes:
            drop |= np.all((C >= np.asarray(lo)) & (C <= np.asarray(hi)), axis=1)
        F = F[~drop]
        m = trimesh.Trimesh(V, F, process=False)
        m.remove_unreferenced_vertices()
        V, F = np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)
    if offset:
        V = offset_surface(V, F, offset)
    for c, rad, h in bulge:
        vn = np.asarray(trimesh.Trimesh(V, F, process=False).vertex_normals)
        t = np.clip(np.linalg.norm(V - np.asarray(c, float), axis=1) / rad, 0, 1)
        V = V + (h * np.cos(t * math.pi / 2) ** 2)[:, None] * vn
    if np.any(np.asarray(scale, float) != 1.0):
        V = centre + (V - centre) * np.asarray(scale, float)
    if noise:
        vn = np.asarray(trimesh.Trimesh(V, F, process=False).vertex_normals)
        V = V + noise * rng.normal(size=len(V))[:, None] * vn
    if holes:
        P, _ = sample_with_faces(V, F, holes, seed=seed + 1)
        C = V[F].mean(1)
        drop = np.zeros(len(F), bool)
        tree = cKDTree(C)
        for c in P:
            drop[tree.query_ball_point(c, rng.uniform(2.0, 4.0))] = True
        F = F[~drop]
    T = random_pose(rng) if pose else np.eye(4)
    if pose:
        V = gt_eval.apply(T, V)
    return V, F, T


def headline(result) -> dict:
    """The few numbers the simulated-scan table and the tests read."""
    feats = {r["id"]: r for r in result["features"]}
    fsr = {r["id"]: r for r in (result["features_scale_removed"] or [])}
    return {"scale_pct": result["scale"]["error_pct"], "offset_mm": result["scale"]["offset_mm"],
            "similarity": result["scale"]["similarity_scale_comparison_only"], "features": feats, "scale_removed": fsr}


__all__ = ["Params", "score", "simulate", "measure", "Cad", "Scan", "get_cad", "cad_self", "load_object",
           "load_reference_mm", "round_edges", "offset_surface", "SCHEMA", "SHEET_MAPPING_DOC"]
