"""Verify a make_fixture_scene.py recording against its exact ground truth (server venv, Open3D).

    python benchmarks/verify_fixture_scene.py RAW_OR_OUT [--stride 1] [--sheet OUT.jpg] [--geometry]

RAW_OR_OUT is a raw folder or a packed folder containing raw/. Writes <raw>/verify.json.

Geometry (no renders needed; works on --dry-run output):
  * coverage: a GT face counts in a frame when its centroid is inside the image, faces the
    camera (cos > 0.15) and the first hit of the ray from the camera is that face (neither the
    object nor the hand in front). Reports the area fraction seen in >= 1 and >= 3 frames and
    the uncovered area per region (raw/object_regions.npy).
  * hand occlusion of the object silhouette per frame (ray cast at 480 x 360);
  * camera-to-object-centre / nearest-surface distance, image margins, rotation speed.
Renders (labels + depth present):
  * silhouette IoU of the projected GT mesh vs the labels, excluding hand-labelled pixels,
    and of the first-hit object mask vs the labels (12 frames);
  * clean depth vs ray-cast GT depth and back-projected depth vs the GT surface (object pixels).
  * --sheet: contact sheet of 12 evenly spaced RGB frames with label outlines.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


def read_ply(path):
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode().splitlines()
    nv = int(next(h for h in header if h.startswith("element vertex")).split()[-1])
    nf = int(next(h for h in header if h.startswith("element face")).split()[-1])
    grip = any(h.strip() == "property int grip" for h in header)
    vdt = np.dtype([("xyz", "<f4", 3)] + ([("grip", "<i4")] if grip else []))
    v = np.frombuffer(data, vdt, nv, end)
    f = np.frombuffer(data, np.dtype([("n", "u1"), ("v", "<i4", 3)]), nf, end + nv * vdt.itemsize)
    return v["xyz"].astype(np.float64), f["v"].astype(np.int64), (v["grip"] if grip else None)


def scene_of(v, f):
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    return s


def cast(scene, origins, dirs):
    rays = np.concatenate([np.broadcast_to(origins, dirs.shape), dirs], 1).astype(np.float32)
    r = scene.cast_rays(o3d.core.Tensor(rays))
    return r["t_hit"].numpy(), r["primitive_ids"].numpy()


class Raw:
    def __init__(self, path):
        p = Path(path)
        self.raw = p / "raw" if (p / "raw" / "poses.json").exists() else p
        r = self.raw
        meta = json.loads((r / "meta.json").read_text()) if (r / "meta.json").exists() else None
        plan = json.loads((r / "plan.json").read_text())
        self.meta, self.plan = meta, plan
        self.K = np.array(plan["K"]).reshape(3, 3)
        self.W, self.H = plan["rgb_size"]
        self.w, self.h = plan["depth_size"]
        self.v, self.f, _ = read_ply(r / "object.ply")
        self.hv, self.hf, self.hg = read_ply(r / "hand.ply")
        self.region = np.load(r / "object_regions.npy")
        self.T_CO = [np.array(p["T_CO"]).reshape(4, 4) for p in json.loads((r / "poses.json").read_text())["frames"]]
        hp = json.loads((r / "hand_poses.json").read_text())["frames"]
        self.hand_T = [{h["grip"]: np.array(h["T_OH"]).reshape(4, 4) for h in fr["hands"]} for fr in hp]
        ref = self.hand_T[0]
        self.hand_local = {g: (np.linalg.inv(ref[g]) @ np.c_[self.hv[self.hg == g], np.ones((self.hg == g).sum())].T).T[:, :3]
                           for g in ref}
        idx = np.arange(len(self.hv))
        self.hand_faces = {g: np.searchsorted(idx[self.hg == g], self.hf[np.isin(self.hf[:, 0], idx[self.hg == g])])
                           for g in ref}
        self.obj_scene = scene_of(self.v, self.f)
        self.n = len(self.T_CO)
        start = plan["phases"][2]["t0"]
        self.scan = [i for i in range(self.n) if 1000 + i / 30 >= start]

    def hand_mesh(self, i):
        vs, fs, off = [], [], 0
        for g, T in self.hand_T[i].items():
            loc = self.hand_local[g]
            vs.append(loc @ T[:3, :3].T + T[:3, 3])
            fs.append(self.hand_faces[g] + off)
            off += len(loc)
        return np.concatenate(vs), np.concatenate(fs)

    def cam(self, i):
        T = self.T_CO[i]
        return -T[:3, :3].T @ T[:3, 3], T

    def pixel_rays(self, i, w, h):
        """Object-frame origin and unit directions through pixel centres of a w x h image."""
        s = w / self.W
        K = self.K.copy()
        K[0, 0] *= s
        K[1, 1] *= s
        K[0, 2] = (K[0, 2] + .5) * s - .5
        K[1, 2] = (K[1, 2] + .5) * s - .5
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1).reshape(-1, 3)
        c, T = self.cam(i)
        dz = d.copy()                      # camera-frame direction with z = 1
        d = d @ T[:3, :3]                  # R^T d  (object frame)
        norm = np.linalg.norm(d, axis=1, keepdims=True)
        return c, d / norm, dz[:, 2:] / norm  # z per unit length


def first_hits(raw, i, w, h):
    c, d, zper = raw.pixel_rays(i, w, h)
    to, _ = cast(raw.obj_scene, c, d)
    hs = scene_of(*raw.hand_mesh(i))
    th, _ = cast(hs, c, d)
    return to.reshape(h, w), th.reshape(h, w), zper.reshape(h, w)


def geometry(raw, stride):
    v, f = raw.v, raw.f
    cents = v[f].mean(1)
    nrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(nrm, axis=1) / 2
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
    seen = np.zeros(len(f), np.int32)
    occl, dist_c, dist_near, margin, speed = [], [], [], [], []
    sub = v[:: max(1, len(v) // 20000)]
    frames = list(range(0, raw.n, stride))
    for i in frames:
        c, T = raw.cam(i)
        hv, hf = raw.hand_mesh(i)
        hs = scene_of(hv, hf)
        to = c - cents
        dist = np.linalg.norm(to, axis=1)
        facing = (nrm * to).sum(1) / dist > 0.15
        pc = cents @ T[:3, :3].T + T[:3, 3]
        uv = pc[:, :2] / pc[:, 2:] * [raw.K[0, 0], raw.K[1, 1]] + [raw.K[0, 2], raw.K[1, 2]]
        inside = (pc[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= raw.W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= raw.H - 1)
        cand = np.nonzero(facing & inside)[0]
        d = -to[cand] / dist[cand, None]
        t_o, prim = cast(raw.obj_scene, c, d)
        t_h, _ = cast(hs, c, d)
        ok = ((prim == cand) | (t_o > dist[cand] - 5e-5)) & (t_h > dist[cand])
        seen[cand[ok]] += 1
        # silhouette occlusion by the hand at 480 x 360
        t_obj, t_hand, _ = first_hits(raw, i, 480, 360)
        sil = np.isfinite(t_obj)
        occl.append(float((sil & (t_hand < t_obj)).sum() / max(sil.sum(), 1)))
        dist_c.append(float(np.linalg.norm(T[:3, 3])))
        ps = sub @ T[:3, :3].T + T[:3, 3]
        dist_near.append(float(np.linalg.norm(ps, axis=1).min()))
        uvs = ps[:, :2] / ps[:, 2:] * [raw.K[0, 0], raw.K[1, 1]] + [raw.K[0, 2], raw.K[1, 2]]
        margin.append(float(min(uvs[:, 0].min(), uvs[:, 1].min(), raw.W - 1 - uvs[:, 0].max(), raw.H - 1 - uvs[:, 1].max())))
    for i in range(raw.n - 1):
        R = raw.T_CO[i][:3, :3].T @ raw.T_CO[i + 1][:3, :3]
        speed.append(math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1))) * 30)
    tot = area.sum()
    scan_idx = [k for k, i in enumerate(frames) if i in set(raw.scan)]
    sp = np.array(speed)[raw.scan[0]:]
    moving = sp[sp > 10]
    unc = {}
    for r, name in raw.plan["regions"].items():
        m = raw.region == int(r)
        unc[name] = {"area_fraction_of_region_seen_lt3": float(area[m & (seen < 3)].sum() / max(area[m].sum(), 1e-12)),
                     "area_mm2_seen_lt3": float(area[m & (seen < 3)].sum() * 1e6)}
    oc = np.array(occl)[scan_idx]
    per_hold = {}
    for k, i in enumerate(frames):
        pl = raw.plan["plan"][i]
        key = "regrip" if pl["regrip"] is not None else pl["hold"]
        per_hold.setdefault(key, []).append(occl[k])
    return {"hand_occlusion_by_hold": {k: [round(float(np.median(x)), 3), round(float(np.max(x)), 3)] for k, x in per_hold.items()},
            "frames_checked": len(frames), "stride": stride,
            "coverage": {"area_fraction_seen_ge1": float(area[seen >= 1].sum() / tot),
                         "area_fraction_seen_ge3": float(area[seen >= 3].sum() / tot),
                         "faces_seen_lt3": int((seen < 3).sum()), "faces": len(f),
                         "uncovered_area_fraction_lt3": float(area[seen < 3].sum() / tot),
                         "uncovered_by_region": unc,
                         "note": f"counts are per checked frame (every {stride}th)"},
            "hand_occlusion_scan": {"median": float(np.median(oc)), "p10": float(np.percentile(oc, 10)),
                                    "p90": float(np.percentile(oc, 90)),
                                    "fraction_frames_10_30pct": float(np.mean((oc >= .1) & (oc <= .3))),
                                    "max": float(oc.max())},
            "distance_m": {"centre_min": min(dist_c), "centre_max": max(dist_c), "nearest_surface_min": min(dist_near)},
            "image_margin_px_min": min(margin),
            "rotation_speed_deg_s_scan": {"p10_moving": float(np.percentile(moving, 10)), "median_moving": float(np.median(moving)),
                                          "p90_moving": float(np.percentile(moving, 90)), "max": float(sp.max()),
                                          "fraction_moving_30_90": float(np.mean((moving >= 30) & (moving <= 90))),
                                          "frames_over_150": int((sp > 150).sum()), "frames_over_200": int((sp > 200).sum())},
            "_seen": seen}


def renders(raw, ids):
    out = []
    for i in ids:
        lab = cv2.imread(str(raw.raw / "labels" / f"f_{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        t_obj, t_hand, _ = first_hits(raw, i, raw.W, raw.H)
        sil = np.isfinite(t_obj)
        first_obj = sil & ~(t_hand < t_obj)
        tgt, hand = lab == 1, lab == 2
        a = sil & ~hand
        iou_unocc = float((a & tgt).sum() / max((a | tgt).sum(), 1))
        iou_first = float((first_obj & tgt).sum() / max((first_obj | tgt).sum(), 1))
        disagree = int((first_obj ^ tgt).sum())
        # depth
        z = np.load(raw.raw / "depth" / f"f_{i:06d}.npy")
        to, th, zper = first_hits(raw, i, raw.w, raw.h)
        objpx = np.isfinite(to) & ~(th < to) & (z > 0)
        zgt = to * zper
        dz = np.abs(z - zgt)[objpx]
        c, d, zp = raw.pixel_rays(i, raw.w, raw.h)
        pts = c + d * (z.reshape(-1, 1) / zp)
        pts = pts[objpx.ravel()]
        sd = raw.obj_scene.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy()
        out.append({"id": i, "iou_unoccluded": iou_unocc, "iou_first_hit": iou_first, "pixels_disagree": disagree,
                    "target_px": int(tgt.sum()), "hand_px_on_object": int((sil & hand).sum()),
                    "depth_px": int(objpx.sum()), "depth_abs_err_median_mm": float(np.median(dz) * 1000),
                    "depth_abs_err_p95_mm": float(np.percentile(dz, 95) * 1000),
                    "backproj_surface_dist_median_mm": float(np.median(sd) * 1000),
                    "backproj_surface_dist_p95_mm": float(np.percentile(sd, 95) * 1000)})
        print(json.dumps(out[-1]), flush=True)
    return out


def contact_sheet(raw, path, n=12):
    ids = np.linspace(0, raw.n - 1, n).round().astype(int)
    tiles = []
    for i in ids:
        img = cv2.imread(str(raw.raw / "rgb" / f"f_{i:06d}.png"))
        lab = cv2.imread(str(raw.raw / "labels" / f"f_{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        for val, col in ((1, (0, 255, 0)), (2, (0, 0, 255))):
            cs, _ = cv2.findContours((lab == val).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, col, 4)
        img = cv2.resize(img, (480, 360), interpolation=cv2.INTER_AREA)
        cv2.putText(img, f"f{i}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(img)
    rows = [np.hstack(tiles[k:k + 4]) for k in range(0, n, 4)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--geometry", action="store_true", help="geometry checks only (dry-run output)")
    ap.add_argument("--sheet", type=Path, default=None)
    a = ap.parse_args()
    raw = Raw(a.path)
    res = {"raw": str(raw.raw), "object": raw.plan["object_checks"], "decal_area_fraction": raw.plan["decal_area_fraction"]}
    g = geometry(raw, a.stride)
    np.save(raw.raw / "verify_seen_counts.npy", g.pop("_seen"))
    res["geometry"] = g
    print(json.dumps(g, indent=1), flush=True)
    if not a.geometry:
        ids = np.linspace(0, raw.n - 1, 12).round().astype(int).tolist()
        r = renders(raw, ids)
        res["renders"] = {"frames": r,
                          "iou_unoccluded_min": min(x["iou_unoccluded"] for x in r),
                          "iou_first_hit_min": min(x["iou_first_hit"] for x in r),
                          "depth_abs_err_median_mm": float(np.median([x["depth_abs_err_median_mm"] for x in r])),
                          "backproj_surface_dist_median_mm": float(np.median([x["backproj_surface_dist_median_mm"] for x in r]))}
        print(json.dumps({k: v for k, v in res["renders"].items() if k != "frames"}, indent=1))
    if a.sheet:
        contact_sheet(raw, a.sheet)
    (raw.raw / "verify.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
