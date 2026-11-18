"""In-hand object tracker, version 2: object-frame 3D landmarks (lifted once with LiDAR depth), tracked in 2D with
pyramidal LK, absolute pose by robust (Huber IRLS) reprojection fit started from a constant-velocity guess; new
landmarks added when tracks thin out. Optional point-to-plane refinement on the object depth. Causal."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import proto  # noqa: E402
from proto_obj import decode, W, H  # noqa: E402


def exp_se3(x):
    R = proto.exp_so3(x[:3])
    return R, x[3:]


def pnp_irls(Xo, uv, T_oc, f, c, iters=10, huber=1.5, depth=None):
    """Refine object->camera pose so that project(T_oc Xo) ~ uv (pixels in the W x H image)."""
    R, t = T_oc[:3, :3].copy(), T_oc[:3, 3].copy()
    for _ in range(iters):
        Xc = Xo @ R.T + t
        z = Xc[:, 2]
        ok = z > 0.05
        Xc, uvo, zz = Xc[ok], uv[ok], z[ok]
        if len(zz) < 6:
            return None
        u = f[0] * Xc[:, 0] / zz + c[0]; v = f[1] * Xc[:, 1] / zz + c[1]
        r = np.concatenate([u - uvo[:, 0], v - uvo[:, 1]])
        n = len(zz)
        Ju = np.zeros((n, 6)); Jv = np.zeros((n, 6))
        x, y = Xc[:, 0], Xc[:, 1]
        # d(u)/d(Xc) = [f/z, 0, -f x/z^2]; dXc/d(w,t) = [-[Xc]x, I] for left perturbation
        du = np.stack([f[0] / zz, np.zeros(n), -f[0] * x / zz ** 2], 1)
        dv = np.stack([np.zeros(n), f[1] / zz, -f[1] * y / zz ** 2], 1)
        for J, dd in ((Ju, du), (Jv, dv)):
            J[:, 3:] = dd
            J[:, :3] = np.cross(Xc, dd)  # d/dw of dd.(w x Xc) = Xc x dd
        J = np.vstack([Ju, Jv])
        if depth is not None:
            Jz = np.zeros((n, 6))
            Jz[:,0] = y; Jz[:,1] = -x; Jz[:,5] = 1
            J = np.vstack([J, Jz * 300])
            r = np.concatenate([r, (zz-depth[ok])*300])
        w = np.minimum(1, huber / np.maximum(np.abs(r), 1e-9))
        Hm = (J * w[:, None]).T @ J + 1e-6 * np.eye(6)
        g = -(J * w[:, None]).T @ r
        dx = np.linalg.solve(Hm, g)
        dR, dt = exp_se3(dx)
        R = dR @ R; t = dR @ t + dt
        if np.linalg.norm(dx) < 1e-6:
            break
    Xc = Xo @ R.T + t
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        err = np.hypot(f[0] * Xc[:, 0] / z + c[0] - uv[:, 0], f[1] * Xc[:, 1] / z + c[1] - uv[:, 1])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T, err


def run(bundle_path, reg_path, every=2, band=0.07, use_icp=False, limit=None, min_track=40, verbose=False):
    b = proto.Bundle.load(Path(bundle_path))
    root = Path(bundle_path)
    rows = b.depth_frames()
    scan = [p for p in b.phases if p.get("name") == "scan"]
    t0s, t1s = (scan[0]["t0"], scan[0]["t1"]) if scan else (-1e18, 1e18)
    rows = [r for r in rows if t0s <= (r.get("t_rgb") or 0) <= t1s and "seg" in r]
    oracle = os.environ.get("ORACLE")
    if oracle:
        rows = [r for r in rows if (Path(oracle) / f"f_{r['id']:06d}.npz").exists()]
    rows = rows[::every]
    if limit:
        rows = rows[:limit]
    reg = np.load(reg_path)
    sfm = {}
    for i, T, ok in zip(reg["frame_ids"], reg["T_CO"], reg["trusted"]):
        if ok:
            Tc = np.eye(4); Tc[:3, :3] = T[:3, :3].T; Tc[:3, 3] = -T[:3, :3].T @ T[:3, 3]
            sfm[int(i)] = Tc
    oracle = os.environ.get("ORACLE")
    segs = {}
    T_oc, T_prev = None, None
    lm_uv = np.zeros((0, 2), np.float32); lm_X = np.zeros((0, 3))
    prev_gray = None
    poses, lost, stats = {}, 0, []
    model = proto.Model(0.004)
    tic = time.time()
    for r in rows:
        if r["seg"] not in segs:
            segs.clear(); segs[r["seg"]] = decode(root, r["seg"])
        fr = segs[r["seg"]]
        if r["seg_frame"] >= len(fr):
            continue
        gray = fr[r["seg_frame"]]
        d = b.depth(r)
        roi = b.frame_roi(r)
        if d is None or roi is None:
            lost += 1; prev_gray = None; continue
        K = np.array(r["K"]).reshape(3, 3); ref = r["K_ref"]
        sx, sy = W / ref[0], H / ref[1]
        f = (K[0, 0] * sx, K[1, 1] * sy); c = ((K[0, 2] + 0.5) * sx - 0.5, (K[1, 2] + 0.5) * sy - 0.5)
        Kd = b.depth_intrinsics(r, d.shape)
        dh, dw = d.shape
        x0, y0, x1, y1 = roi
        mx, my = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
        x0, y0, x1, y1 = max(0, x0 - mx), max(0, y0 - my), min(1, x1 + mx), min(1, y1 + my)
        sub = d[int(y0 * dh):int(y1 * dh), int(x0 * dw):int(x1 * dw)]
        zz = sub[np.isfinite(sub) & (sub > 0.1)]
        if zz.size < 50:
            lost += 1; prev_gray = None; continue
        zmed = np.median(zz)
        objmask = np.zeros(d.shape, bool)
        if oracle:
            pf = Path(oracle) / f"f_{r['id']:06d}.npz"
            if pf.exists():
                zf = np.load(pf); xy = zf["pixel_xy_depth"][zf["labels"] == 1]; objmask[xy[:, 1], xy[:, 0]] = True
        else:
            objmask[int(y0 * dh):int(y1 * dh), int(x0 * dw):int(x1 * dw)] = True
            objmask &= np.isfinite(d) & (np.abs(d - zmed) < band)

        def lift(p2):
            rx = (p2[:, 0] - c[0]) / f[0]; ry = (p2[:, 1] - c[1]) / f[1]
            du = np.round(Kd[0] * rx + Kd[2]).astype(int); dv = np.round(Kd[1] * ry + Kd[3]).astype(int)
            ok = (du >= 1) & (du < dw - 1) & (dv >= 1) & (dv < dh - 1)
            z = np.full(len(p2), np.nan)
            okk = np.where(ok)[0]
            if len(okk):
                # reject depth edges: the 3x3 neighbourhood must agree within 1 cm
                patch = np.stack([d[dv[okk] + a, du[okk] + bb] for a in (-1, 0, 1) for bb in (-1, 0, 1)], 1)
                good = np.isfinite(patch).all(1) & (np.nanmax(patch, 1) - np.nanmin(patch, 1) < 0.01) & objmask[dv[okk], du[okk]]
                z[okk[good]] = d[dv[okk[good]], du[okk[good]]]
            return np.stack([rx * z, ry * z, z], 1)

        info = {}
        ok_pose = False
        if T_oc is None:
            T_oc = np.eye(4); T_prev = np.eye(4); ok_pose = True
        elif prev_gray is not None and len(lm_uv) >= 8:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, lm_uv, None, winSize=(21, 21), maxLevel=3)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, winSize=(21, 21), maxLevel=3)
            good = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pb - lm_uv, axis=1) < 1.0)
            lm_uv, lm_X = p1[good], lm_X[good]
            # Reject tracks that leave the current target mask or contradict metric depth.
            observed = lift(lm_uv)
            keep = np.isfinite(observed).all(1)
            depths = observed[keep, 2]
            lm_uv, lm_X = lm_uv[keep], lm_X[keep]
            info["tracks"] = len(lm_uv)
            if len(lm_uv) >= 8:
                guess = T_oc @ np.linalg.inv(T_prev) @ T_oc  # constant velocity
                cameraK = np.array([[f[0],0,c[0]],[0,f[1],c[1]],[0,0,1.]])
                success, rv, tv, ii = cv2.solvePnPRansac(lm_X, lm_uv, cameraK, None, iterationsCount=200, reprojectionError=2.5, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
                if success and ii is not None and len(ii) >= 8:
                    guess = np.eye(4); guess[:3,:3] = cv2.Rodrigues(rv)[0]; guess[:3,3] = tv.ravel()
                    inliers = ii.ravel()
                    fit = pnp_irls(lm_X[inliers], lm_uv[inliers], guess, f, c, depth=depths[inliers])
                    if fit is not None: guess = fit[0]
                out = pnp_irls(lm_X, lm_uv, guess, f, c, iters=0)
                if verbose:
                    initout = pnp_irls(lm_X, lm_uv, T_oc, f, c, iters=0)
                    print('FIT', lm_X.min(0), lm_X.max(0), np.median(initout[1]), None if out is None else np.median(out[1]), flush=True)
                if out is None or np.median(out[1]) > 3:
                    out = pnp_irls(lm_X, lm_uv, T_oc, f, c, depth=depths)
                if out is not None:
                    Tn, err = out
                    inl = err < 2.5
                    info["inl"] = int(inl.sum())
                    if inl.sum() >= 8 and inl.mean() > 0.5:
                        out2 = pnp_irls(lm_X[inl], lm_uv[inl], Tn, f, c, depth=depths[inl])
                        if out2 is not None:
                            Tn = out2[0]
                        T_prev, T_oc = T_oc, Tn
                        ok_pose = True
                        lm_uv, lm_X = lm_uv[inl], lm_X[inl]
        if ok_pose and use_icp and model.keys:
            dobj = np.where(objmask, d, np.nan)
            Pc, Nc = proto.points_from_depth(dobj, Kd, step=2)
            if len(Pc) > 60:
                T_co = np.linalg.inv(T_oc)
                R1, t1, ii = proto.icp(model, Pc, Nc, T_co[:3, :3], T_co[:3, 3], rot_free=True, iters=6, max_d=0.01)
                if ii.get("ok") and ii.get("inl", 0) > 0.5:
                    Tn = np.eye(4); Tn[:3, :3] = R1; Tn[:3, 3] = t1
                    T_oc = np.linalg.inv(Tn)
        if ok_pose:
            T_co = np.linalg.inv(T_oc)
            poses[r["id"]] = T_co.copy()
            if use_icp:
                dobj = np.where(objmask, d, np.nan)
                Pc, Nc = proto.points_from_depth(dobj, Kd, step=2)
                if len(Pc) > 60:
                    model.integrate(Pc @ T_co[:3, :3].T + T_co[:3, 3], Nc @ T_co[:3, :3].T)
            # replenish landmarks inside the object region
            if len(lm_uv) < min_track * 2:
                mask8 = np.zeros((H, W), np.uint8)
                mask8[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = 255
                for p in lm_uv:
                    cv2.circle(mask8, (int(p[0]), int(p[1])), 3, 0, -1)
                pts = cv2.goodFeaturesToTrack(gray, 1000, 0.001, 3, mask=mask8)
                if pts is not None:
                    pts = pts.reshape(-1, 2).astype(np.float32)
                    Pc3 = lift(pts)
                    keep = np.isfinite(Pc3).all(1)
                    Xo = Pc3[keep] @ T_co[:3, :3].T + T_co[:3, 3]
                    lm_uv = np.vstack([lm_uv, pts[keep]]).astype(np.float32); lm_X = np.vstack([lm_X, Xo])
        else:
            lost += 1
            # relocalise crudely: drop landmarks, re-detect next frame from the last pose
            mask8 = np.zeros((H, W), np.uint8)
            mask8[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = 255
        stats.append(info)
        if verbose:
            print(r["id"], ok_pose, info)
        prev_gray = gray
    el = time.time() - tic
    ids = sorted(set(poses) & set(sfm))
    res = {"frames": len(rows), "tracked": len(poses), "lost": lost, "seconds": round(el, 1), "matched_sfm": len(ids)}
    if len(ids) >= 5:
        A = np.array([poses[i][:3, 3] for i in ids]); B = np.array([sfm[i][:3, 3] for i in ids])
        ma, mb = A.mean(0), B.mean(0)
        U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma)); Dm = np.eye(3)
        if np.linalg.det(U @ Vt) < 0:
            Dm[2, 2] = -1
        Ral = U @ Dm @ Vt
        err1 = np.linalg.norm(((A - ma) @ Ral.T) + mb - B, axis=1)
        rerr = [np.degrees(np.arccos(np.clip((np.trace((Ral @ poses[i][:3, :3]).T @ sfm[i][:3, :3]) - 1) / 2, -1, 1))) for i in ids]
        rel = []
        for i, j in zip(ids[:-1], ids[1:]):
            Ro = poses[i][:3, :3].T @ poses[j][:3, :3]; Rs = sfm[i][:3, :3].T @ sfm[j][:3, :3]
            rel.append((np.degrees(np.arccos(np.clip((np.trace(Rs) - 1) / 2, -1, 1))),
                        np.degrees(np.arccos(np.clip((np.trace(Ro.T @ Rs) - 1) / 2, -1, 1)))))
        rel = np.array(rel)
        res.update(ate_cm=round(float(np.sqrt((err1 ** 2).mean()) * 100), 2), p90_cm=round(float(np.percentile(err1, 90) * 100), 2),
                   rot_med_deg=round(float(np.median(rerr)), 2), rot_p90_deg=round(float(np.percentile(rerr, 90)), 2),
                   rel_step_deg=round(float(np.median(rel[:, 0])), 2), rel_err_med=round(float(np.median(rel[:, 1])), 2),
                   rel_err_p90=round(float(np.percentile(rel[:, 1], 90)), 2),
                   err_series=[(int(i), round(float(e) * 100, 1), round(float(q), 0)) for i, e, q in list(zip(ids, err1, rerr))[::max(1, len(ids) // 12)]])
    tr = [s.get("tracks", 0) for s in stats if "tracks" in s]
    res["tracks_med"] = float(np.median(tr)) if tr else 0
    return res


if __name__ == "__main__":
    r = run(sys.argv[1], sys.argv[2], every=int(os.environ.get("EVERY", "2")), use_icp=os.environ.get("ICP") == "1",
            limit=int(sys.argv[3]) if len(sys.argv) > 3 else None, verbose=bool(os.environ.get("DEBUG")))
    print(json.dumps(r))
