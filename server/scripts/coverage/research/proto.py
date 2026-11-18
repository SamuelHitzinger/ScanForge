"""Prototype: gyro-aided LiDAR depth odometry + coverage voxels, replayed on a recording and compared
with the PC SfM poses. Feasibility only (scratch)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scanforge_server.handheld.bundle import Bundle  # noqa: E402
from scanforge_server.handheld.recon.attitude import DEVICE_TO_CAMERA, quaternion_matrix  # noqa: E402

C = DEVICE_TO_CAMERA  # v_cam = C v_dev


def points_from_depth(d, K, step=4, zmin=0.12, zmax=3.0, roi=None, band=None):
    fx, fy, cx, cy = K
    h, w = d.shape
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]
    z = d[ys, xs].astype(np.float64)
    ok = np.isfinite(z) & (z > zmin) & (z < zmax)
    if roi is not None:  # normalised x0,y0,x1,y1 in the native landscape image
        u, v = (xs + 0.5) / w, (ys + 0.5) / h
        ok &= (u >= roi[0]) & (u <= roi[2]) & (v >= roi[1]) & (v <= roi[3])
    P = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], -1)
    if band is not None:
        zm = np.median(z[ok]) if ok.any() else 0
        ok &= np.abs(z - zm) < band
    # normals from grid neighbours
    gh, gw = z.shape
    N = np.zeros_like(P)
    okn = np.zeros_like(ok)
    a = P[1:-1, 2:] - P[1:-1, :-2]
    b = P[2:, 1:-1] - P[:-2, 1:-1]
    n = np.cross(a, b)
    nn = np.linalg.norm(n, axis=-1)
    good = ok[1:-1, 1:-1] & ok[1:-1, 2:] & ok[1:-1, :-2] & ok[2:, 1:-1] & ok[:-2, 1:-1] & (nn > 1e-9)
    dz = np.maximum.reduce([np.abs(P[1:-1, 2:, 2] - P[1:-1, 1:-1, 2]), np.abs(P[1:-1, :-2, 2] - P[1:-1, 1:-1, 2]),
                            np.abs(P[2:, 1:-1, 2] - P[1:-1, 1:-1, 2]), np.abs(P[:-2, 1:-1, 2] - P[1:-1, 1:-1, 2])])
    good &= dz < 0.03 * P[1:-1, 1:-1, 2] / 0.3 * step / 4
    n = n / np.maximum(nn, 1e-12)[..., None]
    # orient towards the camera
    flip = (n * P[1:-1, 1:-1]).sum(-1) > 0
    n[flip] *= -1
    N[1:-1, 1:-1] = n
    okn[1:-1, 1:-1] = good
    return P[okn], N[okn]


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + skew(w)
    k = skew(w / th)
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k


class Model:
    """Surfel per voxel: mean point and normal (world frame)."""

    def __init__(self, voxel):
        self.voxel = voxel
        self.keys = {}
        self.ps = np.zeros((0, 3))
        self.ns = np.zeros((0, 3))
        self.cnt = np.zeros(0)
        self.tree = None
        self.dirty = 0

    def integrate(self, Pw, Nw):
        k = np.floor(Pw / self.voxel).astype(np.int64)
        new_p, new_n = [], []
        ps, ns, cnt = self.ps, self.ns, self.cnt
        idx = np.empty(len(k), np.int64)
        for i, kk in enumerate(map(tuple, k)):
            j = self.keys.get(kk)
            if j is None:
                j = len(self.keys)
                self.keys[kk] = j
                new_p.append(Pw[i]); new_n.append(Nw[i])
            idx[i] = j
        if new_p:
            self.ps = np.vstack([ps, np.zeros((len(new_p), 3))])
            self.ns = np.vstack([ns, np.zeros((len(new_p), 3))])
            self.cnt = np.concatenate([cnt, np.zeros(len(new_p))])
        np.add.at(self.ps, idx, 0)  # keep shape
        # running mean (cap weight)
        w = np.minimum(self.cnt[idx], 30)
        for arr, val in ((self.ps, Pw), (self.ns, Nw)):
            sums = np.zeros_like(arr)
            np.add.at(sums, idx, val)
            c = np.bincount(idx, minlength=len(arr)).astype(float)
            m = c > 0
            wm = np.minimum(self.cnt, 30)
            arr[m] = (arr[m] * wm[m, None] + sums[m]) / (wm[m, None] + c[m, None])
        self.cnt += np.bincount(idx, minlength=len(self.cnt))
        nn = np.linalg.norm(self.ns, axis=1)
        self.ns /= np.maximum(nn, 1e-9)[:, None]
        self.dirty += 1
        if self.tree is None or self.dirty >= 5:
            self.tree = cKDTree(self.ps)
            self.dirty = 0
        return idx


def icp(model, Pc, Nc, R0, t0, rot_free, iters=6, max_d=0.03, prior_w=0.0):
    iters = int(os.environ.get("ITERS", iters)); max_d = float(os.environ.get("MAXD", max_d))
    R, t = R0.copy(), t0.copy()
    info = {}
    for it in range(iters):
        Pw = Pc @ R.T + t
        d, j = model.tree.query(Pw, distance_upper_bound=max_d)
        m = np.isfinite(d)
        if m.sum() < int(os.environ.get("MINPTS","50")):
            info.update(ok=False, n=int(m.sum()))
            return R, t, info
        q, n = model.ps[j[m]], model.ns[j[m]]
        p = Pw[m]
        nw = Nc[m] @ R.T
        agree = (nw * n).sum(1) > 0.7
        p, q, n = p[agree], q[agree], n[agree]
        r = ((p - q) * n).sum(1)
        keep = np.abs(r) < max_d * (0.5 if it > 2 else 1)
        p, q, n, r = p[keep], q[keep], n[keep], r[keep]
        if len(r) < int(os.environ.get("MINPTS","50")):
            info.update(ok=False, n=len(r))
            return R, t, info
        hub = np.minimum(1, float(os.environ.get("HUB","0.005")) / np.maximum(np.abs(r), 1e-9))
        if rot_free:
            J = np.hstack([np.cross(p, n), n])
        else:
            J = n
        H = (J * hub[:, None]).T @ J
        b = -(J * hub[:, None]).T @ r
        if prior_w and rot_free:
            H[:3, :3] += prior_w * np.eye(3)
        # degeneracy check
        ev = np.linalg.eigvalsh(H)
        info["cond"] = float(ev[0] / max(ev[-1], 1e-12))
        x = np.linalg.solve(H + 1e-9 * np.eye(len(H)), b)
        if rot_free:
            dR = exp_so3(x[:3])
            R = dR @ R
            t = dR @ t + x[3:]
        else:
            t = t + x
        info.update(ok=True, n=len(r), rms=float(np.sqrt(np.mean(r ** 2))), inl=len(r) / len(Pc))
    return R, t, info


def run(bundle_path, reg_path, mode, every=3, voxel=0.01, out=None, use_gyro=True, limit=None):
    b = Bundle.load(Path(bundle_path))
    frames = b.depth_frames()
    scan = [p for p in b.phases if p.get("name") == "scan"]
    t0s, t1s = (scan[0]["t0"], scan[0]["t1"]) if scan else (-1e18, 1e18)
    frames = [f for f in frames if t0s - 3 <= (f.get("t_rgb") or f.get("t_depth") or 0) <= t1s]
    frames = frames[::every]
    if limit:
        frames = frames[:limit]
    reg = np.load(reg_path)
    sfm = {}
    for i, T, ok in zip(reg["frame_ids"], reg["T_CO"], reg["trusted"]):
        if not ok: continue
        Tc = np.eye(4); Tc[:3, :3] = T[:3, :3].T; Tc[:3, 3] = -T[:3, :3].T @ T[:3, 3]
        sfm[int(i)] = Tc  # camera -> object
    model = Model(voxel)
    R = None
    t = np.zeros(3)
    v = np.zeros(3)
    poses = {}
    stats = []
    lost = 0
    streak = 0
    resets = 0
    tic = time.time()
    prevR = None
    for f in frames:
        d = b.depth(f)
        if d is None:
            continue
        K = b.depth_intrinsics(f, d.shape)
        q = b.frame_attitude(f)
        roi = b.frame_roi(f) if mode == "object" else None
        if mode == "object" and roi is None:
            continue
        if mode == "object" and os.environ.get("ORACLE"):
            pf = Path(os.environ["ORACLE"]) / f"f_{f['id']:06d}.npz"
            if not pf.exists():
                continue
            z = np.load(pf)
            d = np.full(d.shape, np.nan, np.float32)
            sel = z["labels"] == 1
            xy = z["pixel_xy_depth"][sel]
            d[xy[:, 1], xy[:, 0]] = z["depth_z_m"][sel]
            roi = None
        Pc, Nc = points_from_depth(d, K, roi=roi, band=float(__import__("os").environ.get("BAND","0.12")) if mode == "object" else None,
                                   step=2 if mode == "object" else 4)
        if len(Pc) < int(os.environ.get("MINPTS","50")) + 20:
            lost += 1
            continue
        if mode == "world":
            Rg = quaternion_matrix(q) @ C.T  # camera -> reference
            if R is None:
                R = Rg
            elif use_gyro:
                R = Rg @ (prevRg.T @ R) if False else Rg
            prevRg = Rg
        else:
            if R is None:
                R = np.eye(3)
        if not model.keys and len(Pc) < 800 and mode == "object":
            continue
        if not model.keys:
            model.integrate(Pc @ R.T + t, Nc @ R.T)
            poses[f["id"]] = (R.copy(), t.copy())
            continue
        tpred = t + v
        R1, t1, info = icp(model, Pc, Nc, R, tpred, rot_free=(mode == "object" or not use_gyro or True),
                           prior_w=(2000.0 if mode == "world" and use_gyro else 0.0))
        stats.append(info)
        if os.environ.get("DEBUG"): print(f["id"], len(Pc), {k: round(v, 4) if isinstance(v, float) else v for k, v in info.items()})
        if not info.get("ok") or info.get("inl", 0) < float(os.environ.get("MININL","0.3")):
            lost += 1
            streak += 1
            if streak >= 10 and len(poses) < 30 and len(Pc) > 800:  # a young model that never caught on: start again
                model = Model(voxel); poses = {}; v = np.zeros(3); R = np.eye(3) if mode == "object" else R; t = np.zeros(3)
                model.integrate(Pc @ R.T + t, Nc @ R.T); poses[f["id"]] = (R.copy(), t.copy()); streak = 0; resets += 1
            continue
        streak = 0
        v = 0.5 * v + 0.5 * (t1 - t)
        R, t = R1, t1
        poses[f["id"]] = (R.copy(), t.copy())
        model.integrate(Pc @ R.T + t, Nc @ R.T)
    el = time.time() - tic
    # compare with SfM: T_CO maps camera -> object; ours maps camera -> world
    ids = sorted(set(poses) & set(sfm))
    res = {"frames": len(frames), "tracked": len(poses), "lost": lost, "seconds": round(el, 1),
           "voxels": len(model.keys), "matched_sfm": len(ids), "resets": resets}
    if len(ids) >= 5:
        A = np.array([poses[i][1] for i in ids])  # our camera centres
        B = np.array([sfm[i][:3, 3] for i in ids])  # sfm centres in object frame
        # Umeyama with scale
        ma, mb = A.mean(0), B.mean(0)
        U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma))
        Dm = np.eye(3)
        if np.linalg.det(U @ Vt) < 0:
            Dm[2, 2] = -1
        Ral = U @ Dm @ Vt
        s = np.trace(np.diag(S) @ Dm) / ((A - ma) ** 2).sum()
        A2 = (s * (A - ma) @ Ral.T) + mb
        err = np.linalg.norm(A2 - B, axis=1)
        A3 = ((A - ma) @ Ral.T) + mb  # scale 1
        err1 = np.linalg.norm(A3 - B, axis=1)
        # rotation error after alignment
        rerr = []
        for i in ids:
            Rr = Ral @ poses[i][0]
            Rs = sfm[i][:3, :3]
            c = (np.trace(Rr.T @ Rs) - 1) / 2
            rerr.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
        ext = np.linalg.norm(B - mb, axis=1).max()
        res.update(scale=round(float(s), 4), ate_cm=round(float(np.sqrt((err ** 2).mean()) * 100), 2),
                   ate_scale1_cm=round(float(np.sqrt((err1 ** 2).mean()) * 100), 2),
                   p90_cm=round(float(np.percentile(err1, 90) * 100), 2),
                   rot_med_deg=round(float(np.median(rerr)), 2), rot_p90_deg=round(float(np.percentile(rerr, 90)), 2),
                   traj_radius_cm=round(float(ext * 100), 1))
    if stats:
        res["icp_rms_mm_med"] = round(float(np.median([s.get("rms", np.nan) for s in stats if s.get("ok")])) * 1000, 2)
        res["inlier_med"] = round(float(np.median([s.get("inl", 0) for s in stats if s.get("ok")])), 2)
    if os.environ.get("DUMP"):
        np.savez(os.environ["DUMP"], ids=np.array(sorted(poses)), R=np.array([poses[i][0] for i in sorted(poses)]), t=np.array([poses[i][1] for i in sorted(poses)]))
        res["err_by_id"] = {int(i): round(float(e), 3) for i, e in zip(ids, err1)} if len(ids) >= 5 else {}
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    return res, poses, model


if __name__ == "__main__":
    bp, rp, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    import os
    res, _, _ = run(bp, rp, mode, every=int(os.environ.get("EVERY","3")), voxel=float(os.environ.get("VOXEL","0.01")), limit=int(sys.argv[4]) if len(sys.argv) > 4 else None)
    print(json.dumps(res, indent=1))
