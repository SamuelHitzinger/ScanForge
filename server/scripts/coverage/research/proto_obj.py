"""Prototype: in-hand object tracking from colour feature tracks + LiDAR depth (RANSAC rigid motion), refined by
point-to-plane ICP against the object's own surfel model. Causal. Compared with the PC SfM poses (scratch)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import proto  # noqa: E402

W, H = 480, 360


def decode(bundle_root: Path, seg: int):
    path = bundle_root / "video" / f"seg_{seg:04d}.mov"
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def kabsch(A, B):
    """R, t with B ~ R A + t."""
    ma, mb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    return R, mb - R @ ma


def ransac_rigid(A, B, thr=0.006, iters=200, rng=np.random.default_rng(0)):
    n = len(A)
    best = None
    if n < 6:
        return None
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        if np.linalg.matrix_rank(A[idx] - A[idx].mean(0), tol=1e-4) < 2:
            continue
        R, t = kabsch(A[idx], B[idx])
        inl = np.linalg.norm(A @ R.T + t - B, axis=1) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 6:
        return None
    R, t = kabsch(A[best], B[best])
    inl = np.linalg.norm(A @ R.T + t - B, axis=1) < thr
    R, t = kabsch(A[inl], B[inl])
    return R, t, inl


def run(bundle_path, reg_path, every=1, voxel=0.004, band=0.07, limit=None, use_icp=True, verbose=False):
    b = proto.Bundle.load(Path(bundle_path))
    root = Path(bundle_path)
    rows = b.depth_frames()
    scan = [p for p in b.phases if p.get("name") == "scan"]
    t0s, t1s = (scan[0]["t0"], scan[0]["t1"]) if scan else (-1e18, 1e18)
    rows = [f for f in rows if t0s - 3 <= (f.get("t_rgb") or 0) <= t1s and "seg" in f][::every]
    if limit:
        rows = rows[:limit]
    segs = {}
    reg = np.load(reg_path)
    sfm = {}
    for i, T, ok in zip(reg["frame_ids"], reg["T_CO"], reg["trusted"]):
        if ok:
            Tc = np.eye(4); Tc[:3, :3] = T[:3, :3].T; Tc[:3, 3] = -T[:3, :3].T @ T[:3, 3]
            sfm[int(i)] = Tc
    model = proto.Model(voxel)
    T_oc = np.eye(4)  # object -> camera
    prev = None  # (gray, pts2d, pts3d_cam)
    poses, stats, lost = {}, [], 0
    tic = time.time()
    for f in rows:
        if f["seg"] not in segs:
            segs.clear()
            segs[f["seg"]] = decode(root, f["seg"])
        frames = segs[f["seg"]]
        if f["seg_frame"] >= len(frames):
            continue
        gray = frames[f["seg_frame"]]
        d = b.depth(f)
        roi = b.frame_roi(f)
        Krgb = np.array(f["K"]).reshape(3, 3); ref = f["K_ref"]
        if d is None or roi is None:
            prev = None; lost += 1; continue
        Kd = b.depth_intrinsics(f, d.shape)
        sx, sy = ref[0] / W, ref[1] / H
        fx, fy, cx, cy = Krgb[0, 0], Krgb[1, 1], Krgb[0, 2], Krgb[1, 2]
        dh, dw = d.shape
        # depth band around the ROI median
        x0, y0, x1, y1 = roi
        mx, my = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
        x0, y0, x1, y1 = max(0, x0 - mx), max(0, y0 - my), min(1, x1 + mx), min(1, y1 + my)
        dd = d[int(y0 * dh):int(y1 * dh), int(x0 * dw):int(x1 * dw)]
        zz = dd[np.isfinite(dd) & (dd > 0.1)]
        if zz.size < 50:
            prev = None; lost += 1; continue
        zmed = np.median(zz)
        lab = None
        if os.environ.get("ORACLE"):
            pf = Path(os.environ["ORACLE"]) / f"f_{f['id']:06d}.npz"
            if not pf.exists():
                prev = None; lost += 1; continue
            zf = np.load(pf)
            lab = np.zeros(d.shape, bool)
            xy = zf["pixel_xy_depth"][zf["labels"] == 1]
            lab[xy[:, 1], xy[:, 0]] = True

        def lift(p2):
            """2D (W,H image) -> camera-frame 3D via the registered depth; nan if no depth/out of band/roi."""
            u = (p2[:, 0] + 0.5) * sx - 0.5; v = (p2[:, 1] + 0.5) * sy - 0.5
            rx, ry = (u - cx) / fx, (v - cy) / fy
            du = np.round(Kd[0] * rx + Kd[2]).astype(int); dv = np.round(Kd[1] * ry + Kd[3]).astype(int)
            ok = (du >= 0) & (du < dw) & (dv >= 0) & (dv < dh)
            z = np.full(len(p2), np.nan)
            z[ok] = d[dv[ok], du[ok]]
            nu, nv = p2[:, 0] / W, p2[:, 1] / H
            ok &= np.isfinite(z) & (np.abs(z - zmed) < band) & (nu >= x0) & (nu <= x1) & (nv >= y0) & (nv <= y1)
            if lab is not None:
                ok2 = ok.copy(); ok2[ok] = lab[dv[ok], du[ok]]; ok = ok2
            P = np.stack([rx * z, ry * z, z], 1)
            P[~ok] = np.nan
            return P

        # object depth points for ICP / model (ROI + band)
        dmask = np.zeros_like(d, bool)
        dmask[int(y0 * dh):int(y1 * dh), int(x0 * dw):int(x1 * dw)] = True
        dobj = np.where(dmask & (np.abs(d - zmed) < band), d, np.nan)
        if lab is not None:
            dobj = np.where(lab, d, np.nan)
        Pc, Nc = proto.points_from_depth(dobj, Kd, step=2)
        ok_pose = False
        info = {}
        if prev is not None and len(prev[1]):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev[0], gray, prev[1].astype(np.float32), None, winSize=(21, 21), maxLevel=3)
            p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev[0], p1, None, winSize=(21, 21), maxLevel=3)
            good = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p0b - prev[1], axis=1) < 1.0)
            A = prev[2][good]; P1 = lift(p1[good]); m = np.isfinite(A).all(1) & np.isfinite(P1).all(1)
            info["tracks"] = int(m.sum())
            res = ransac_rigid(A[m], P1[m])
            if res is not None:
                R, t, inl = res
                info["inliers"] = int(inl.sum())
                M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t
                if inl.sum() >= 8 and inl.mean() > 0.4:
                    T_oc = M @ T_oc
                    ok_pose = True
        elif prev is None and not model.keys:
            ok_pose = True  # first frame defines the object frame
        if ok_pose and use_icp and model.keys and len(Pc) > 60:
            T_co = np.linalg.inv(T_oc)
            R1, t1, ii = proto.icp(model, Pc, Nc, T_co[:3, :3], T_co[:3, 3], rot_free=True, iters=8, max_d=0.012)
            info["icp"] = ii
            if ii.get("ok") and ii.get("inl", 0) > 0.4:
                T_co = np.eye(4); T_co[:3, :3] = R1; T_co[:3, 3] = t1
                T_oc = np.linalg.inv(T_co)
        if ok_pose:
            T_co = np.linalg.inv(T_oc)
            poses[f["id"]] = T_co.copy()
            if len(Pc) > 60:
                model.integrate(Pc @ T_co[:3, :3].T + T_co[:3, 3], Nc @ T_co[:3, :3].T)
        else:
            lost += 1
        stats.append(info)
        if verbose:
            print(f["id"], ok_pose, info)
        # new features for the next step (in ROI)
        mask8 = np.zeros((H, W), np.uint8)
        mask8[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = 255
        pts = cv2.goodFeaturesToTrack(gray, 300, 0.005, 5, mask=mask8)
        pts = pts.reshape(-1, 2) if pts is not None else np.zeros((0, 2), np.float32)
        P3 = lift(pts)
        keep = np.isfinite(P3).all(1)
        prev = (gray, pts[keep], P3[keep]) if ok_pose else None
        if not ok_pose:
            # keep trying from the last pose: next frame's tracks start here
            prev = (gray, pts[keep], P3[keep])
    el = time.time() - tic
    ids = sorted(set(poses) & set(sfm))
    res = {"frames": len(rows), "tracked": len(poses), "lost": lost, "seconds": round(el, 1),
           "voxels": len(model.keys), "matched_sfm": len(ids)}
    if len(ids) >= 5:
        A = np.array([poses[i][:3, 3] for i in ids]); B = np.array([sfm[i][:3, 3] for i in ids])
        ma, mb = A.mean(0), B.mean(0)
        U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma))
        Dm = np.eye(3)
        if np.linalg.det(U @ Vt) < 0:
            Dm[2, 2] = -1
        Ral = U @ Dm @ Vt
        err1 = np.linalg.norm(((A - ma) @ Ral.T) + mb - B, axis=1)
        s = np.trace(np.diag(S) @ Dm) / ((A - ma) ** 2).sum()
        rerr = [np.degrees(np.arccos(np.clip((np.trace((Ral @ poses[i][:3, :3]).T @ sfm[i][:3, :3]) - 1) / 2, -1, 1))) for i in ids]
        res.update(scale=round(float(s), 3), ate_cm=round(float(np.sqrt((err1 ** 2).mean()) * 100), 2),
                   p90_cm=round(float(np.percentile(err1, 90) * 100), 2), rot_med_deg=round(float(np.median(rerr)), 2),
                   rot_p90_deg=round(float(np.percentile(rerr, 90)), 2),
                   traj_radius_cm=round(float(np.linalg.norm(B - mb, axis=1).max() * 100), 1))
        rel = []
        for i, j in zip(ids[:-1], ids[1:]):
            Ro = poses[i][:3, :3].T @ poses[j][:3, :3]; Rs = sfm[i][:3, :3].T @ sfm[j][:3, :3]
            ang_s = np.degrees(np.arccos(np.clip((np.trace(Rs) - 1) / 2, -1, 1)))
            ang_e = np.degrees(np.arccos(np.clip((np.trace(Ro.T @ Rs) - 1) / 2, -1, 1)))
            rel.append((ang_s, ang_e))
        rel = np.array(rel)
        res["rel_step_deg_sfm_med"] = round(float(np.median(rel[:, 0])), 2)
        res["rel_err_deg_med"] = round(float(np.median(rel[:, 1])), 2)
        res["rel_err_deg_p90"] = round(float(np.percentile(rel[:, 1], 90)), 2)
        # rotation coverage of the object: how far the object turned according to SfM
        res["err_by_id"] = {int(i): [round(float(e) * 100, 2), round(float(r), 1)] for i, e, r in zip(ids, err1, rerr)}
    tr = [s.get("tracks", 0) for s in stats if "tracks" in s]
    res["tracks_med"] = float(np.median(tr)) if tr else 0
    return res


if __name__ == "__main__":
    r = run(sys.argv[1], sys.argv[2], every=int(os.environ.get("EVERY", "1")), limit=int(sys.argv[3]) if len(sys.argv) > 3 else None,
            use_icp=os.environ.get("ICP", "1") == "1", verbose=bool(os.environ.get("DEBUG")))
    e = r.pop("err_by_id", {})
    print(json.dumps(r))
    ks = sorted(e, key=int)
    print("errors cm/deg over time:", [(k, e[k]) for k in ks[::max(1, len(ks) // 12)]])
