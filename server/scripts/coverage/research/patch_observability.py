"""Score an RGB/depth patch observability rule on saved synthetic reconstructions.

Truth selects which rendered measurements describe each sampled surface point
and gives the evaluation gauge. The candidate uses color, sampled depth and
camera calibration/relative views, with no reconstruction inputs during scoring.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.stats import rankdata
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import completeness, project, trusted_registration, visible_samples
from scanforge_server.handheld.capture_calibration import scaled_K
from scanforge_server.handheld.coverage import CoverageConfig, IndependentViews, rigid_pose, view_quality
from scanforge_server.handheld.recon.gt_eval import apply, distance_to_mesh, pose_gauge
from scanforge_server.handheld.recon.mvs import read_colmap_array


PIXEL_NOISE_CODE = 2.0
PIXEL_FLOOR_PX = .45
TEXTURE_WIDTH = 960
PATCH_PIXELS = 7
MIN_PAST_TURN_DEG = 8.0
MAX_PAIR_TURN_DEG = 35.0
MIN_AREA_PIXELS_PER_MM2 = 2.0
PATCH_STD_MM = (1.0, 2.0)
PATCH_HALF_WIDTH_M = .0015
PATCH_MIN_NCC = .85


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def gradients(gray):
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), .60)
    x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=.125)
    y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=.125)

    def box(field):
        return cv2.boxFilter(field, -1, (PATCH_PIXELS, PATCH_PIXELS), normalize=True)

    return np.stack([box(x*x), box(x*y), box(y*y)], axis=-1)


def normals_from_depth(z, K):
    yy, xx = np.indices(z.shape)
    xyz = np.stack([(xx-K[0, 2])*z/K[0, 0], (yy-K[1, 2])*z/K[1, 1], z], axis=-1)
    centre = z[1:-1, 1:-1]
    dz = np.stack([z[1:-1, :-2], z[1:-1, 2:], z[:-2, 1:-1], z[2:, 1:-1]])
    flat = (centre > 0) & (dz > 0).all(axis=0) & (abs(dz-centre) <= np.maximum(.01, .04*centre)).all(axis=0)
    dx = xyz[1:-1, 2:]-xyz[1:-1, :-2]
    dy = xyz[2:, 1:-1]-xyz[:-2, 1:-1]
    n = np.cross(dy, dx)
    length = np.linalg.norm(n, axis=2)
    okay = flat & np.isfinite(length) & (length > 1e-9)
    results = np.full(z.shape+(3,), np.nan)
    results[1:-1, 1:-1][okay] = n[okay]/length[okay, None]
    return results


def tensor_information(tensor, uv, depth, K, rotation):
    n = len(uv)
    xx, xy, yy = tensor.T.astype(float)
    scale, noise = PIXEL_FLOOR_PX**2, PIXEL_NOISE_CODE**2
    hxx, hxy, hyy = noise+scale*xx, scale*xy, noise+scale*yy
    determinant = hxx*hyy-hxy*hxy
    photo = np.empty((n, 2, 2))
    photo[:, 0, 0] = (xx*hyy-xy*hxy)/determinant
    photo[:, 0, 1] = (xy*hxx-xx*hxy)/determinant
    photo[:, 1, 0] = photo[:, 0, 1]
    photo[:, 1, 1] = (yy*hxx-xy*hxy)/determinant
    J = np.zeros((n, 2, 3))
    J[:, 0, 0], J[:, 1, 1] = K[0, 0]/depth, K[1, 1]/depth
    J[:, :, 2] = -(uv-K[:2, 2])/depth[:, None]
    J = J @ rotation
    corner = np.sqrt(np.maximum(0, .5*(xx+yy-np.hypot(xx-yy, 2*xy))))
    return J.transpose(0, 2, 1) @ photo @ J, corner


def normal_uncertainty(info, normal):
    a, b, c = info[:, 0].T
    d, e, f = info[:, 1, 1], info[:, 1, 2], info[:, 2, 2]
    A, B, C = d*f-e*e, c*e-b*f, b*e-c*d
    D, E, F = a*f-c*c, b*c-a*e, a*d-b*b
    determinant = a*A+b*B+c*C
    mean = (a+d+f)/3
    conditioned = (mean > 0) & (determinant > 1e-6*mean**3)
    out = np.full(len(info), np.inf)
    x, y, z = normal.T
    variance = A*x*x+D*y*y+F*z*z+2*(B*x*y+C*x*z+E*y*z)
    out[conditioned] = np.sqrt(np.maximum(0, variance[conditioned]/determinant[conditioned]))*1000
    return out


def photo_patch(gray, uv, depth, depth_image, K, Kd, map_normal, R):
    """Bilinear luma at a fixed-metre tangent patch, measured with local depth."""
    axes = np.eye(3)[np.argmin(abs(map_normal), axis=1)]
    tangent = np.cross(map_normal, axes)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    bitangent = np.cross(map_normal, tangent)
    a, b = np.meshgrid(np.linspace(-PATCH_HALF_WIDTH_M, PATCH_HALF_WIDTH_M, 5),
                       np.linspace(-PATCH_HALF_WIDTH_M, PATCH_HALF_WIDTH_M, 5))
    centre = np.c_[(uv-K[:2, 2])/K[[0, 1], [0, 1]], np.ones(len(uv))]*depth[:, None]
    xyz = centre[:, None] + (tangent @ R.T)[:, None]*a.ravel()[:, None] + (bitangent @ R.T)[:, None]*b.ravel()[:, None]
    luma_uv = (xyz[:, :, :2]/xyz[:, :, 2:])*K[[0, 1], [0, 1]]+K[:2, 2]
    corners = xyz[:, [0, 4, 20, 24], :]
    dep_uv = (corners[:, :, :2]/corners[:, :, 2:])*Kd[[0, 1], [0, 1]]+Kd[:2, 2]
    x, y = np.moveaxis(np.floor(dep_uv+.5).astype(int), -1, 0)
    h, w = depth_image.shape
    in_depth = ((x >= 0) & (x < w) & (y >= 0) & (y < h)).all(axis=1)
    nearest = depth_image[y.clip(0, h-1), x.clip(0, w-1)]
    planar = ((nearest > 0) & (abs(nearest-corners[:, :, 2]) <= .002)).all(axis=1)
    bounds = np.array(gray.shape[::-1])-1
    in_rgb = ((luma_uv >= 0)&(luma_uv < bounds)).all(axis=(1, 2))
    descriptors = np.zeros((len(uv), 25), np.float32)
    keep = np.flatnonzero(in_depth & in_rgb & planar)
    for chunk in np.array_split(keep, max(1, (len(keep)+8191)//8192)):
        if not len(chunk):
            continue
        pixels = cv2.remap(gray, luma_uv[chunk, :, 0].astype(np.float32), luma_uv[chunk, :, 1].astype(np.float32), cv2.INTER_LINEAR)
        values = pixels-pixels.mean(axis=1, keepdims=True)
        length = np.linalg.norm(values, axis=1)
        valid = length >= 10
        descriptors[chunk[valid]] = values[valid]/length[valid, None]
    return descriptors


class PairBank:
    """Six geometrically separated past samples per patch, with bounded history."""

    def __init__(self, points, repeatability):
        self.eye = np.zeros((points, 6, 3), np.float32)
        self.rays = np.zeros_like(self.eye)
        self.info = np.zeros((points, 6, 3, 3), np.float32)
        self.fill = np.zeros(points, np.uint8)
        self.pairs = np.zeros(points, np.int32)
        self.best_mm = np.full(points, np.inf)
        self.best_repeated_mm = np.full(points, np.inf)
        self.best_ncc = np.zeros(points)
        self.repeated_count = np.zeros(points, np.int32)
        self.tested_count = np.zeros(points, np.int32)
        self.last_photo_ray = np.zeros((points, 3), np.float32)
        self.last_photo_eye = np.zeros((points, 3), np.float32)
        self.patches = np.zeros((points, 6, 25), np.float32) if repeatability else None

    def add(self, ids, eye, rays, normals, info, descriptor=None):
        filled = self.fill[ids]
        separate = np.ones(len(ids), bool)
        if self.patches is not None:
            dot = np.einsum("ij,ij->i", rays, self.last_photo_ray[ids])
            move = np.linalg.norm(eye-self.last_photo_eye[ids], axis=1)
            new_photo = (filled == 0) | ((dot <= np.cos(np.deg2rad(MIN_PAST_TURN_DEG))) & (move >= .01))
            self.last_photo_ray[ids[new_photo]] = rays[new_photo]
            self.last_photo_eye[ids[new_photo]] = eye
        for slot in range(self.eye.shape[1]):
            present = filled > slot
            check = np.flatnonzero(present)
            a = ids[check]
            dot = np.einsum("ij,ij->i", rays[check], self.rays[a, slot])
            baseline = np.linalg.norm(eye-self.eye[a, slot], axis=1)
            new_view = (dot <= np.cos(np.deg2rad(MIN_PAST_TURN_DEG))) & (baseline >= .01)
            separate[check[~new_view]] = False
            pair = check[new_view & (dot >= np.cos(np.deg2rad(MAX_PAIR_TURN_DEG)))]
            if len(pair):
                matched = ids[pair]
                total_info = info[pair]+self.info[matched, slot]
                mm = normal_uncertainty(total_info, normals[pair])
                self.best_mm[matched] = np.minimum(self.best_mm[matched], mm)
                self.pairs[matched] += np.isfinite(mm)
                if self.patches is not None:
                    ncc = np.einsum("ij,ij->i", descriptor[pair], self.patches[matched, slot])
                    self.best_ncc[matched] = np.maximum(self.best_ncc[matched], ncc)
                    repeat = ncc >= PATCH_MIN_NCC
                    self.best_repeated_mm[matched[repeat]] = np.minimum(self.best_repeated_mm[matched[repeat]], mm[repeat])
                    independent = new_photo[pair] & np.isfinite(mm)
                    self.tested_count[matched[independent]] += 1
                    self.repeated_count[matched[independent & repeat]] += 1
        use = separate & (filled < self.eye.shape[1])
        p, slot = ids[use], filled[use]
        self.eye[p, slot] = eye
        self.rays[p, slot] = rays[use]
        self.info[p, slot] = info[use]
        if self.patches is not None:
            self.patches[p, slot] = descriptor[use]
        self.fill[p] += 1


def archived_stereo_views(reconstruction):
    work = reconstruction/"mvs"
    intrinsics = {}
    for line in (work/"sparse/cameras.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) != 8 or parts[1] != "PINHOLE":
            continue
        _, _, w, h, fx, fy, cx, cy = parts
        K = np.array([[float(fx), 0, float(cx)-.5], [0, float(fy), float(cy)-.5], [0, 0, 1.]])
        intrinsics[int(parts[0])] = K, (int(w), int(h))
    views = {}
    for line in (work/"sparse/images.txt").read_text().splitlines():
        columns = line.split()
        if len(columns) != 10 or not columns[-1].endswith(".png"):
            continue
        camera, name = columns[-2:]
        K, size = intrinsics[int(camera)]
        path = work/"dense/stereo/depth_maps"/f"{name}.geometric.bin"
        if path.is_file():
            views[int(Path(name).stem.removeprefix("f_"))] = K, size, path
    return views


class StereoAudit:
    """Score-only audit of pre-existing geometric stereo maps, never a predictor input."""

    def __init__(self, count, views):
        self.views = views
        self.in_crop = np.zeros(count, np.int32)
        self.valid = np.zeros(count, np.int32)
        self.close = np.zeros(count, np.int32)
        self.consistent = np.zeros(count, np.int32)
        self.absolute_gap = np.zeros(count)

    def observe(self, fid, ids, points, T):
        if fid not in self.views:
            return
        K, (w, h), path = self.views[fid]
        saved = read_colmap_array(path)
        if saved.shape != (h, w):
            raise ValueError(f"Saved stereo map dimensions differ for {fid}")
        uv, z = project(points[ids], T, K)
        x, y = np.floor(uv.T+.5).astype(int)
        inside = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        use = np.flatnonzero(inside)
        self.in_crop[ids[use]] += 1
        depth = saved[y[use], x[use]]
        valid = np.isfinite(depth) & (depth > 0)
        measured = ids[use[valid]]
        gap = abs(depth[valid]-z[use[valid]])
        self.valid[measured] += 1
        self.close[measured] += gap <= .001
        self.consistent[measured] += gap <= .002
        self.absolute_gap[measured] += gap

    def report(self, use):
        have = use & (self.valid > 0)
        return dict(crop_view_opportunities=int(self.in_crop[use].sum()), valid_z_observations=int(self.valid[use].sum()),
                    share_with_stereo_depth=float(np.mean(have[use])) if use.any() else None,
                    share_with_3_z_within_1mm=float(np.mean(self.close[use] >= 3)) if use.any() else None,
                    share_with_3_z_within_2mm=float(np.mean(self.consistent[use] >= 3)) if use.any() else None,
                    mean_valid_depth_gap_median_mm=float(np.median(self.absolute_gap[have]/self.valid[have])*1000) if have.any() else None)


class MeasuredPoseScatter:
    """Actual sensor returns placed by a supplied pose stream at ideal patch associations."""

    def __init__(self, count):
        self.last_ray = np.zeros((count, 3))
        self.last_eye = np.zeros((count, 3))
        self.first_point = np.zeros((count, 3))
        self.first_normal = np.zeros((count, 3))
        self.count = np.zeros(count, np.int32)
        self.energy = np.zeros(count)

    def observe(self, pose, ids, X, normal):
        R, t = pose[:3, :3], pose[:3, 3]
        eye = -R.T @ t
        world = (X-t) @ R
        ray = (eye-world)/np.linalg.norm(X, axis=1)[:, None]
        first = self.count[ids] == 0
        novel = ((np.einsum("ij,ij->i", ray, self.last_ray[ids]) <= np.cos(np.deg2rad(8)))
                 & (np.linalg.norm(eye-self.last_eye[ids], axis=1) >= .01))
        seed = ids[first]
        self.first_point[seed] = world[first]
        self.first_normal[seed] = normal[first] @ R
        use = first | novel
        stable_ids = ids[use]
        offset = np.einsum("ij,ij->i", world[use]-self.first_point[stable_ids], self.first_normal[stable_ids])
        self.energy[stable_ids] += offset**2
        self.count[stable_ids] += 1
        self.last_ray[stable_ids] = ray[use]
        self.last_eye[stable_ids] = eye

    def rms_mm(self):
        return np.sqrt(np.divide(self.energy, self.count-1, out=np.full(len(self.count), np.inf), where=self.count > 1))*1000


def grade(observed, uncertainty):
    state = (observed > 0).astype(np.uint8)
    state[uncertainty <= PATCH_STD_MM[1]] = 2
    state[uncertainty <= PATCH_STD_MM[0]] = 3
    return state


def evaluate(raw, reconstruction, count, repeatability, stereo_audit):
    begun = time.monotonic()
    meta = read(raw/"meta.json")
    poses = {r["id"]: rigid_pose(r["T_CO"]) for r in read(raw/"poses.json")["frames"]}
    reference = trusted_registration(reconstruction/"registration.npz")
    mesh = trimesh.load(raw/"object.ply", force="mesh", process=False)
    points, face = trimesh.sample.sample_surface(mesh, count, seed=0)
    truth_normals = mesh.face_normals[face]
    transform, scale, matched = pose_gauge(reference, poses, model_points=points[::max(1, count//1000)])
    reconstructed = trimesh.load(reconstruction/"surface_object.ply", force="mesh", process=False)
    distances = distance_to_mesh(points, apply(transform, reconstructed.vertices), reconstructed.faces)
    face_regions = np.load(raw/"object_regions.npy", allow_pickle=False)
    regions = face_regions[face]
    region_labels = read(raw/"plan.json")["regions"]

    K0 = np.asarray(meta["K"]).reshape(3, 3)
    Kd = scaled_K(K0, meta["rgb_size"], meta["depth_size"])
    small = (TEXTURE_WIDTH, round(TEXTURE_WIDTH*meta["rgb_size"][1]/meta["rgb_size"][0]))
    K = scaled_K(K0, meta["rgb_size"], small)
    shutter = meta["render"]["motion_blur_shutter_s"]
    scan = [(p["t0"], p["t1"]) for p in meta["phases"] if p["name"] == "scan"]
    history = IndependentViews(count, CoverageConfig())
    bank = PairBank(count, repeatability)
    depth_agreement = MeasuredPoseScatter(count)
    stereo = StereoAudit(count, archived_stereo_views(reconstruction)) if stereo_audit else None
    patch_normals = np.zeros((count, 3))
    seen_measured = np.zeros(count, dtype=np.int32)
    seen_trusted = np.zeros(count, dtype=np.int32)
    best_texture = np.zeros(count)
    best_area = np.zeros(count)
    normal_sum = np.zeros(count)
    samples = Counter()

    for i, row in enumerate(meta["frames"]):
        t, fid = row["t"], row["id"]
        if not any(a <= t < b for a, b in scan):
            continue
        T = poses[fid]
        previous = meta["frames"][i-1]
        U = poses[previous["id"]]
        d = np.load(raw/"depth"/f"f_{fid:06d}.npy", allow_pickle=False)
        labels = cv2.imread(str(raw/"labels"/f"f_{fid:06d}.png"), cv2.IMREAD_GRAYSCALE)
        ids = visible_samples(points, T, Kd, d, labels, K0)
        uv, _ = project(points[ids], T, K)
        earlier, prev_z = project(points[ids], U, K)
        blur = np.where(prev_z > 0, np.linalg.norm(uv-earlier, axis=1)*shutter/(t-previous["t"])*1920/small[0], np.inf)
        R, translation = T[:3, :3], T[:3, 3]
        eye = -R.T @ translation
        good = view_quality(points[ids], truth_normals[ids], eye, R[2], history.config,
                            sharp_range_m=(0, 3), motion_blur_px_1920=blur)
        history.add(ids[good], points[ids[good]], eye)
        seen_trusted[ids[good]] += int(fid in reference)
        if stereo is not None:
            stereo.observe(fid, ids[good], points, T)

        # Depth, normals, footprint and gradients are observations at the identified pixels.
        dep_uv, _ = project(points[ids], T, Kd)
        dx, dy = np.floor(dep_uv.T+.5).astype(int)
        measured = d[dy, dx]
        camera_n = normals_from_depth(d, Kd)[dy, dx]
        px, py = np.floor(uv.T+.5).astype(int)
        edge = (px >= 4) & (px < small[0]-4) & (py >= 4) & (py < small[1]-4)
        ray = np.c_[(uv-K[:2, 2])/K[[0, 1], [0, 1]], np.ones(len(uv))]
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        incidence = -np.sum(ray*camera_n, axis=1)
        footprint = (K[0, 0]*K[1, 1]/1e6)*incidence/np.maximum(measured, .05)**2
        eligible = (edge & np.isfinite(incidence) & (incidence >= np.cos(np.deg2rad(70)))
                    & (footprint >= MIN_AREA_PIXELS_PER_MM2) & (blur <= 4.8))
        ids, px, py, uv, ray = ids[eligible], px[eligible], py[eligible], uv[eligible], ray[eligible]
        samples["frames"] += 1
        samples["eligible_sample_views"] += len(ids)
        if not len(ids):
            continue
        gray = cv2.imread(str(raw/"rgb"/f"f_{fid:06d}.png"), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        if gray is None:
            raise ValueError(f"Missing RGB image {fid}")
        if gray.shape[::-1] != small:
            gray = cv2.resize(gray, small, interpolation=cv2.INTER_AREA)
        info, corner = tensor_information(gradients(gray)[py, px], uv, measured[eligible], K, R)
        map_n = camera_n[eligible] @ R
        descriptor = None
        if repeatability:
            first = seen_measured[ids] == 0
            patch_normals[ids[first]] = map_n[first]
            descriptor = photo_patch(gray, uv, measured[eligible], d, K, Kd, patch_normals[ids], R)
            descriptor[np.einsum("ij,ij->i", map_n, patch_normals[ids]) < .75] = 0
        if (estimate := reference.get(fid)) is not None:
            X = np.c_[(uv-K[:2, 2])/K[[0, 1], [0, 1]], np.ones(len(uv))]*measured[eligible, None]
            depth_agreement.observe(estimate, ids, X, camera_n[eligible])
        seen_measured[ids] += 1
        normal_sum[ids] += incidence[eligible]
        best_area[ids] = np.maximum(best_area[ids], footprint[eligible])
        best_texture[ids] = np.maximum(best_texture[ids], corner)
        bank.add(ids, eye, -ray @ R, map_n, info, descriptor)

    states = grade(seen_measured, bank.best_mm)
    base, original_quality = completeness(history.state, distances)
    candidate, candidate_quality = completeness(states, distances)
    designs = {
        "original_angle_grade": history.state,
        "best_corner_strength_code_per_px": best_texture,
        "max_projected_pixels_per_mm2": best_area,
        "measured_view_count": seen_measured,
        "pair_normal_information": np.divide(1, bank.best_mm, out=np.zeros(count), where=bank.best_mm > 0),
    }
    repeated_candidate, repeated_quality, reliability_candidate, reliability_order = None, None, None, None
    if repeatability:
        repeated_states = grade(seen_measured, bank.best_repeated_mm)
        repeated_candidate, repeated_quality = completeness(repeated_states, distances)
        designs["best_geometrically_eligible_patch_ncc"] = bank.best_ncc
        designs["repeatable_pair_normal_information"] = np.divide(1, bank.best_repeated_mm, out=np.zeros(count), where=bank.best_repeated_mm > 0)
        # Expected information decreases when only a minority of independent
        # attempted pairs repeat. Start with the symmetric one-hit/one-miss prior.
        probability = (bank.repeated_count+1)/(bank.tested_count+2)
        robust_mm = bank.best_repeated_mm / np.sqrt(probability)
        reliability_candidate, reliability_order = completeness(grade(seen_measured, robust_mm), distances)
        designs["repeatability_rate_conditioned_information"] = 1/robust_mm
    depth_scatter_mm = depth_agreement.rms_mm()
    paired_mm = bank.best_repeated_mm if repeatability else bank.best_mm
    uncertainty_with_scatter = np.hypot(paired_mm, depth_scatter_mm)
    consistency_state = grade(seen_measured, uncertainty_with_scatter)
    consistent, consistent_order = completeness(consistency_state, distances)
    designs["local_geometry_agreement_conditioned_information"] = 1/uncertainty_with_scatter
    report_regions = {str(region_labels[str(i)]): completeness(history.state[regions == i], distances[regions == i])[0]
                      for i in np.unique(regions)}
    stereo_discrimination, stereo_grade_support = None, None
    if stereo is not None:
        evaluated = ((seen_measured > 0) & (stereo.in_crop >= 3))
        targets = (stereo.close >= 3, stereo.consistent >= 3)
        stereo_discrimination = {name: {f"within_{i}mm": auc(values[evaluated], t[evaluated])
                                        for i, t in enumerate(targets, 1)} for name, values in designs.items()}
        graders = {"original": history.state, "feature_conditioned": states, "local_geometry_consistency": consistency_state}
        if repeatability:
            graders["repeatability_conditioned"] = repeated_states
            graders["repeatability_rate_conditioned"] = grade(seen_measured, robust_mm)
        stereo_grade_support = {name: {state: stereo.report((st == i) & evaluated)
                                       for i, state in enumerate(("unknown", "red", "yellow", "green"))}
                                for name, st in graders.items()}
    return dict(status="controlled_offline_observability_stress", scan=raw.parent.name, samples=count, counts=dict(samples),
        reconstruction_alignment=dict(fixed_scale=True, free_scale_diagnostic=scale, matched=len(matched)),
        original=base, original_order=original_quality, feature_conditioned=candidate, feature_order=candidate_quality,
        repeatability_conditioned=repeated_candidate, repeatability_order=repeated_quality,
        repeatability_rate_conditioned=reliability_candidate, repeatability_rate_order=reliability_order,
        geometry_consistency_conditioned=consistent, geometry_consistency_order=consistent_order,
        geometry_consistency_pose_scope="archived_trusted_camera_poses_with_ideal_patch_correspondence",
        original_by_mesh_region=report_regions,
        original_features_by_state={name: diagnose(history.state == s, seen_measured, seen_trusted,
            best_texture, best_area, normal_sum, bank.best_mm) for s, name in enumerate(("unknown", "red", "yellow", "green"))},
        archived_stereo={name: {region_labels[str(k)]: stereo.report((history.state == i) & (regions == k)) for k in np.unique(regions)}
                         for i, name in enumerate(("unknown", "red", "yellow", "green"))} if stereo else None,
        discrimination_archived_stereo_depth=stereo_discrimination, stereo_support_by_candidate_grade=stereo_grade_support,
        discrimination={name: {f"within_{i}mm": auc(values, distances <= i/1000) for i in (1, 2)}
                        for name, values in designs.items()},
        discrimination_visible_only={name: {f"within_{i}mm": auc(values[seen_measured > 0], distances[seen_measured > 0] <= i/1000)
                       for i in (1, 2)} for name, values in designs.items()},
        sensor_assumptions=dict(analysis_width=TEXTURE_WIDTH, patch_pixel_width=PATCH_PIXELS, luma_noise_code=PIXEL_NOISE_CODE,
            pixel_floor_px=PIXEL_FLOOR_PX, min_projected_area_px_per_mm2=MIN_AREA_PIXELS_PER_MM2,
            pair_angle_deg=[MIN_PAST_TURN_DEG, MAX_PAIR_TURN_DEG], baseline_m=.01, normal_uncertainty_mm=list(PATCH_STD_MM),
            repeatability_patch_half_width_m=PATCH_HALF_WIDTH_M if repeatability else None,
            min_patch_ncc=PATCH_MIN_NCC if repeatability else None),
        elapsed_s=round(time.monotonic()-begun, 2))


def auc(score, hits):
    count = int(np.count_nonzero(hits))
    other = len(hits)-count
    if not count or not other:
        return None
    ranks = rankdata(score)
    return float((ranks[hits].sum()-count*(count+1)/2)/(count*other))


def diagnose(use, n, trusted, texture, area, cos_sum, mm):
    median = lambda x: float(np.median(x[use])) if use.any() else None
    finite_mm = use & np.isfinite(mm)
    return dict(measured_views_median=median(n), reference_trusted_views_median=median(trusted),
                best_corner_median=median(texture), projected_area_median=median(area),
                incidence_cos_median=median(cos_sum/np.maximum(1,n)), usable_pair_share=float(np.mean(np.isfinite(mm[use]))) if use.any() else None,
                best_pair_uncertainty_mm_median=float(np.median(mm[finite_mm])) if finite_mm.any() else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("reconstruction", type=Path)
    p.add_argument("--samples", type=int, default=50_000)
    p.add_argument("--repeatability", action="store_true")
    p.add_argument("--stereo-audit", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.samples < 1:
        p.error("samples must be positive")
    cv2.setNumThreads(1)
    report = json.dumps(evaluate(args.raw, args.reconstruction, args.samples, args.repeatability, args.stereo_audit), indent=2, allow_nan=False)+"\n"
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    print(report, end="")
