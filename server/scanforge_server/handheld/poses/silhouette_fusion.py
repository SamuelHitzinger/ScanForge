"""Experimental CPU visual hull / depth completion in the saved object gauge.

Not a production reconstruction or an accuracy claim. Known measured background
carves; hand, unavailable, rejected and missing depth abstain. Foreground labels
can bound completion even where object depth is absent. Votes are pooled within
viewpoint groups, with an additional actual angular-separation check for carving.
Reliable grouped projective depth can refine the hull near observed surfaces.

Every face is exported as either depth-supported (proximity to accepted depth,
NOT ground truth) or inferred. Orange means inferred; cyan means depth-supported.
Unobserved concavities and geometry hidden by the grip cannot be recovered.
Components reaching the finite depth-derived grid boundary are rejected wholesale:
the box never supplies a closing surface. No pose fitting, largest-piece selection,
smoothing, neural generation, CUDA, or source writes.

Optional dependencies: open3d==0.20.0 and scikit-image==0.25.2, in addition to
the server requirements. Marching cubes uses the Lewiner implementation documented
at https://scikit-image.org/docs/0.25.x/api/skimage.measure.html#skimage.measure.marching_cubes
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from . import rgbd_fusion as rgbd


@dataclass(frozen=True)
class HullParams:
    voxel_m: float = .0015
    padding_m: float = .015
    bounds_quantile: float = .001
    max_voxels: int = 8_000_000
    chunk_voxels: int = 180_000
    group_deg: float = 15.
    min_empty_groups: int = 2
    min_foreground_groups: int = 2
    background_boundary_px: int = 4
    foreground_boundary_px: int = 1
    free_margin_m: float = .006
    free_margin_rel: float = .02
    use_depth: bool = True
    truncation_m: float = .005
    min_depth_groups: int = 2
    support_distance_m: float = .003
    completion_gap_m: float = .006
    min_component_voxels: int = 8

    def __post_init__(self):
        for name in ("voxel_m", "padding_m", "free_margin_m", "truncation_m", "support_distance_m", "completion_gap_m", "group_deg"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.group_deg < 180 or self.truncation_m < 2 * self.voxel_m:
            raise ValueError("require 0 < group_deg < 180 and truncation >= 2 voxels")
        if self.completion_gap_m < self.support_distance_m:
            raise ValueError("completion_gap_m must be >= support_distance_m so completion is explicitly inferred")
        if not np.isfinite(self.bounds_quantile) or not 0 <= self.bounds_quantile < .05:
            raise ValueError("bounds_quantile must be in [0, .05)")
        if not np.isfinite(self.free_margin_rel) or self.free_margin_rel < 0:
            raise ValueError("free_margin_rel must be finite and nonnegative")
        for name in ("max_voxels", "chunk_voxels", "min_empty_groups", "min_foreground_groups", "min_depth_groups", "min_component_voxels"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("background_boundary_px", "foreground_boundary_px"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not isinstance(self.use_depth, bool):
            raise ValueError("use_depth must be boolean")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _groups(inputs, ids, centre, deg):
    cameras = np.array([-inputs.poses[f][:3, :3].T @ inputs.poses[f][:3, 3] for f in ids])
    directions = cameras - centre
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths < 1e-8):
        raise ValueError("camera at depth bounds centre")
    directions /= lengths[:, None]
    labels = np.full(len(ids), -1)
    groups = []
    for i in range(len(ids)):
        if labels[i] >= 0:
            continue
        members = np.flatnonzero((labels < 0) & (directions @ directions[i] >= np.cos(np.radians(deg))))
        labels[members] = len(groups)
        groups.append(members.tolist())
    return groups, directions


def _separated_update(first, separated, indices, direction, cos_sep):
    fresh = np.isnan(first[indices, 0])
    old = indices[~fresh]
    separated[old] |= first[old] @ direction <= cos_sep + 1e-7
    first[indices[fresh]] = direction


def _project(points, K, T, shape):
    # Fixed arithmetic order is independent of BLAS kernels/chunk length. Tiny
    # changes at half-pixel ties otherwise change silhouette votes with padding.
    cam = np.column_stack([
        ((points[:, 0]*T[j, 0] + points[:, 1]*T[j, 1])
         + points[:, 2]*T[j, 2]) + T[j, 3] for j in range(3)
    ])
    z = cam[:, 2]
    safe_z = np.where(z > 1e-4, z, 1.)
    u = np.rint(K[0, 0] * cam[:, 0] / safe_z + K[0, 2]).astype(np.int32)
    v = np.rint(K[1, 1] * cam[:, 1] / safe_z + K[1, 2]).astype(np.int32)
    h, w = shape
    i = np.flatnonzero((z > 1e-4) & (u >= 0) & (u < w) & (v >= 0) & (v < h))
    return i, u[i], v[i], z[i]


def _reject_boundary_components(occupied, minimum):
    """Never close a leaking visual hull against an arbitrary finite box."""
    from scipy import ndimage
    labels, n = ndimage.label(occupied, structure=np.ones((3, 3, 3), bool))
    boundary = np.unique(np.concatenate([labels[0].ravel(), labels[-1].ravel(), labels[:, 0].ravel(),
                                         labels[:, -1].ravel(), labels[:, :, 0].ravel(), labels[:, :, -1].ravel()]))
    counts = np.bincount(labels.ravel())
    remove = counts < minimum
    remove[boundary] = True
    remove[0] = True
    report = {"components_before": n, "boundary_components_rejected": int(np.count_nonzero(boundary)),
              "boundary_occupied_voxels_rejected": int(counts[boundary[boundary != 0]].sum()),
              "all_removed_voxels": int(np.count_nonzero(occupied & remove[labels]))}
    return occupied & ~remove[labels], report


def _prepare(inputs, ids, p):
    from dataclasses import replace
    depth_params = rgbd.FusionParams()
    background_params = replace(depth_params, mask_erode_px=p.background_boundary_px)
    frames, clouds, rows = [], [], []
    for fid in ids:
        _, raw, obj, hand, unavailable, rejected = inputs.read_frame(fid)
        accepted, stats = rgbd.prepare_depth(raw, obj, hand, unavailable, rejected, depth_params)
        background, _ = rgbd.prepare_depth(raw, ~obj, hand, unavailable, rejected, background_params)
        # Depth absence does not erase a known foreground silhouette. Conversely,
        # it cannot create a background vote (background contains measured depth only).
        foreground = obj & ~rgbd._dilate(hand, depth_params.occluder_dilate_px) & ~rgbd._dilate(unavailable, 1)
        if p.foreground_boundary_px:
            r = p.foreground_boundary_px
            foreground = cv2.erode(foreground.astype(np.uint8), np.ones((2*r+1, 2*r+1), np.uint8),
                                   borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        frames.append((accepted, background, foreground))
        cloud = rgbd._depth_points(accepted, inputs.K, inputs.poses[fid])
        if len(cloud):
            clouds.append(cloud)
        rows.append({"frame_id": fid, **stats, "background_depth_px": int(np.count_nonzero(background)),
                     "foreground_label_px": int(foreground.sum())})
    if not clouds:
        raise ValueError("no accepted object depth to establish finite bounds")
    return frames, np.concatenate(clouds), rows


def fuse_saved(inputs: rgbd.SavedInputs, frame_ids, params: HullParams | None = None, *, observed_mesh=None):
    """Return (Open3D mesh, per-vertex/face evidence arrays, JSON-safe report).

    IDs are explicit, nonempty, valid-refined, unique; sorted into manifest order.
    Deterministic dense CPU field, bounded memory, no heldout reads unless caller
    explicitly includes them. ``reconstruct`` validates the train/heldout partition.
    Optional observed_mesh must share the saved metre/object gauge. Its supported
    detail is retained, background-contradicted faces removed conservatively, and
    only hull patches entirely > completion_gap_m from accepted depth are added.
    Patches are unstitched; watertightness is not promised. Direct callers own
    observed-mesh provenance; reconstruct verifies a saved TSDF sidecar and hash.
    """
    import open3d as o3d
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    import skimage

    started = time.perf_counter()
    p = params or HullParams()
    ids = list(frame_ids)
    if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(inputs.poses):
        raise ValueError("require nonempty unique IDs with valid refined poses")
    order = {fid: i for i, fid in enumerate(inputs.frame_ids)}
    ids.sort(key=order.__getitem__)
    frames, cloud, rows = _prepare(inputs, ids, p)
    lo, hi = np.quantile(cloud, [p.bounds_quantile, 1-p.bounds_quantile], axis=0)
    origin_index = np.floor((lo-p.padding_m)/p.voxel_m).astype(np.int64)
    origin = origin_index*p.voxel_m
    shape = np.ceil((hi+p.padding_m-origin)/p.voxel_m).astype(np.int64)+1
    count = int(np.prod(shape))
    if count > p.max_voxels or np.any(shape < 3):
        raise ValueError(f"depth bounds require {count} voxels; limit {p.max_voxels}")
    centre = (lo+hi)/2
    groups, directions = _groups(inputs, ids, centre, p.group_deg)
    if len(groups) > np.iinfo(np.uint16).max:
        raise ValueError("too many viewpoint groups")
    counts = {name: np.zeros(count, np.uint16) for name in ("empty", "foreground", "depth", "support")}
    separated_all = np.zeros(count, bool)
    tsdf_all = np.zeros(count, np.float32)
    cos_sep = np.cos(np.radians(p.group_deg))
    for start in range(0, count, p.chunk_voxels):
        stop = min(count, start+p.chunk_voxels)
        # Construct coordinates from absolute integer lattice indices. Computing
        # local*voxel+origin changes rounding at half-pixel projections when only
        # the box padding changes, creating spurious padding-dependent geometry.
        points = (np.column_stack(np.unravel_index(np.arange(start, stop), shape))+origin_index)*p.voxel_m
        size = len(points)
        first = np.full((size, 3), np.nan, np.float32)
        separated = np.zeros(size, bool)
        for members in groups:
            empty, foreground, support = [np.zeros(size, bool) for _ in range(3)]
            total, weight = np.zeros(size, np.float32), np.zeros(size, np.uint16)
            for member in members:
                fid = ids[member]
                accepted, background, fg = frames[member]
                i, u, v, z = _project(points, inputs.K, inputs.poses[fid], accepted.shape)
                d, b = accepted[v, u], background[v, u]
                margin = np.maximum(p.free_margin_m, p.free_margin_rel*z)
                hit = b > z+margin
                if p.use_depth:
                    hit |= (d > 0) & (d > z+margin)
                selected = i[hit]
                empty[selected] = True
                _separated_update(first, separated, selected, directions[member], cos_sep)
                foreground[i] |= fg[v, u]
                residual = d-z
                near = (d > 0) & (np.abs(residual) <= p.truncation_m)
                support[i[(d > 0) & (np.abs(residual) <= p.support_distance_m)]] = True
                if p.use_depth:
                    total[i[near]] += residual[near]/p.truncation_m
                    weight[i[near]] += 1
            sl = slice(start, stop)
            counts["empty"][sl] += empty
            counts["foreground"][sl] += foreground
            counts["support"][sl] += support
            measured = weight > 0
            counts["depth"][sl] += measured
            tsdf_all[sl] += np.divide(total, weight, out=np.zeros(size, np.float32), where=measured)
        separated_all[start:stop] = separated
    # Supporting groups protect noisy surface observations from a tied empty vote.
    contradicted = (counts["empty"] >= p.min_empty_groups) & separated_all & (counts["empty"] > counts["support"])
    occupied = (counts["foreground"] >= p.min_foreground_groups) & ~contradicted
    reliable = counts["depth"] >= p.min_depth_groups
    if p.use_depth:
        occupied &= ~reliable | (tsdf_all <= 0)
    occupied, components = _reject_boundary_components(occupied.reshape(tuple(shape)), p.min_component_voxels)
    if not occupied.any():
        raise ValueError("no bounded occupied component: insufficient/contradictory evidence or hull leaks to grid bounds")
    # Signed distance to occupancy yields subvoxel marching-cubes vertices without
    # smoothing or filling any forbidden/unknown cells. Refine zero crossings only
    # where the grouped depth sign agrees with occupancy, preserving hard carving.
    field = (ndimage.distance_transform_edt(~occupied)-ndimage.distance_transform_edt(occupied)).astype(np.float32)*p.voxel_m
    if p.use_depth:
        flat = field.ravel()
        depth_field = np.divide(tsdf_all, counts["depth"], out=np.zeros(count, np.float32), where=counts["depth"] > 0)*p.truncation_m
        refine = reliable & ((depth_field <= 0) == occupied.ravel())
        flat[refine] = depth_field[refine]
    vertices, faces, _, _ = marching_cubes(field, level=0, spacing=(p.voxel_m,)*3, allow_degenerate=False,
                                          gradient_direction="ascent")
    vertices += origin
    # De-duplicate accepted samples only for proximity queries; no random sampling.
    unique = np.unique(np.floor(cloud/(p.voxel_m/2)).astype(np.int64), axis=0, return_index=True)[1]
    tree = cKDTree(cloud[unique])
    combination = {"enabled": observed_mesh is not None}
    vertex_source = np.ones(len(vertices), np.uint8)
    face_source = np.ones(len(faces), np.uint8)
    if observed_mesh is not None:
        ov = np.asarray(observed_mesh.vertices, np.float64)
        of = np.asarray(observed_mesh.triangles, np.int64)
        if (ov.ndim != 2 or ov.shape[1] != 3 or not np.isfinite(ov).all() or of.ndim != 2
                or of.shape[1] != 3 or not len(of) or of.min() < 0 or of.max() >= len(ov)):
            raise ValueError("invalid observed mesh in object gauge")
        samples = np.concatenate([ov[of], ov[of].mean(axis=1)[:, None]], axis=1)
        grid_index = np.rint((samples-origin)/p.voxel_m).astype(np.int64)
        inside = ((grid_index >= 0) & (grid_index < shape)).all(axis=-1)
        clipped = np.clip(grid_index, 0, shape-1)
        flat_index = np.ravel_multi_index(clipped.reshape(-1, 3).T, shape).reshape(inside.shape)
        remove = (inside & contradicted[flat_index]).all(axis=1)
        # Preserve accepted-depth detail even when several silhouette labels or
        # their poses disagree. Empty-space votes may remove only faces for which
        # ALL samples also lack nearby depth support, not directly measured detail.
        sample_distance = tree.query(samples.reshape(-1, 3))[0].reshape(inside.shape)
        remove &= (sample_distance > p.support_distance_m).all(axis=1)
        hull_distance = tree.query(vertices)[0]
        patch = (hull_distance[faces] > p.completion_gap_m).all(axis=1)
        patch &= tree.query(vertices[faces].mean(axis=1))[0] > p.completion_gap_m
        kept_faces = of[~remove]
        combined_faces = np.concatenate([kept_faces, faces[patch]+len(ov)])
        if not len(combined_faces):
            raise ValueError("no supported observed faces or inferred completion patches remain")
        all_vertices = np.concatenate([ov, vertices])
        used, remap = np.unique(combined_faces, return_inverse=True)
        vertex_source = np.concatenate([np.zeros(len(ov), np.uint8), np.ones(len(vertices), np.uint8)])[used]
        face_source = np.r_[np.zeros(len(kept_faces), np.uint8), np.ones(int(patch.sum()), np.uint8)]
        vertices, faces = all_vertices[used], remap.reshape(-1, 3)
        combination.update(observed_input_faces=len(of), observed_contradicted_faces_removed=int(remove.sum()),
                           observed_retained_faces=len(kept_faces), hull_completion_faces=int(patch.sum()),
                           completion_gap_m=p.completion_gap_m, unstitched_patches=True)
    distance = tree.query(vertices)[0]
    vertex_supported = distance <= p.support_distance_m
    centre_distance = tree.query(vertices[faces].mean(axis=1))[0]
    face_supported = vertex_supported[faces].all(axis=1) & (centre_distance <= p.support_distance_m)
    index = np.clip(np.rint((vertices-origin)/p.voxel_m).astype(np.int64), 0, shape-1)
    flat_index = np.ravel_multi_index(index.T, shape)
    evidence = {"vertex_depth_supported": vertex_supported, "face_depth_supported": face_supported,
                "vertex_source": vertex_source, "face_source": face_source,
                "vertex_nearest_depth_m": distance.astype(np.float32),
                "face_centre_nearest_depth_m": centre_distance.astype(np.float32),
                **{f"vertex_{key}_groups": value[flat_index] for key, value in counts.items()}}
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))
    colors = np.where(vertex_supported[:, None], [0.1, .75, .85], [1., .45, .05])
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    mesh.compute_vertex_normals()
    tri = vertices[faces]
    areas = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)/2
    report = {"format": "scanforge-silhouette-completion-v1", "device": "CPU", "params": asdict(p),
              "runtime": {"numpy": np.__version__, "open3d": o3d.__version__, "scikit_image": skimage.__version__},
              "frame_ids": ids, "per_frame": rows,
              "observed_combination": combination,
              "viewpoint_groups": [[ids[i] for i in members] for members in groups],
              "bounds": {"accepted_depth_quantiles_m": [lo.tolist(), hi.tolist()], "origin_m": origin.tolist(),
                         "shape": shape.tolist(), "voxel_count": count, "padding_is_not_evidence": True},
              "volume": {"occupied_voxels": int(occupied.sum()), "contradicted_voxels": int(contradicted.sum()),
                         "depth_refinement_voxels": int(reliable.sum()) if p.use_depth else 0, **components},
              "mesh": {"vertices": len(vertices), "triangles": len(faces), "area_m2": float(areas.sum()),
                       "bounds_m": [vertices.min(0).tolist(), vertices.max(0).tolist()],
                       "depth_supported_faces": int(face_supported.sum()), "inferred_faces": int((~face_supported).sum()),
                       "inferred_area_fraction": float(areas[~face_supported].sum()/areas.sum()),
                       "watertight": mesh.is_watertight()},
              "evidence_definition": {"depth_supported": "all face vertices and centre within support_distance_m of accepted training depth; proximity, not truth",
                                      "inferred": "not depth-supported; may be retained unsupported TSDF or hull completion; see face_source",
                                      "colors": {"cyan": "depth-supported vertex", "orange": "inferred vertex"},
                                      "authoritative_face_labels": "evidence.npz: face_depth_supported, same face order as model.ply",
                                      "source_labels": "evidence.npz: face_source / vertex_source; 0=retained input TSDF, 1=hull completion",
                                      "voting": "per-direction-group union; carving needs actual separated views and more empty than depth-support groups"},
              "timing_s": {"fusion_total": time.perf_counter()-started}}
    return mesh, evidence, report


def _validate_split(inputs, split):
    train, heldout, evaluation = (list(split[k]) for k in ("train_frame_ids", "heldout_frame_ids", "eval_frame_ids"))
    if (not train or not evaluation or any(len(x) != len(set(x)) for x in (train, heldout, evaluation))
            or set(train) & set(heldout) or set(train) | set(heldout) != set(inputs.poses)
            or not set(evaluation).issubset(heldout)):
        raise ValueError("split must partition valid poses with disjoint train/heldout and unique nonempty evaluation")
    expected = {"manifest_sha256": inputs.provenance["manifest_sha256"],
                "result_sha256": inputs.provenance["native_result_sha256"], "component": 0,
                "input_frame_ids": inputs.frame_ids}
    if any(key in split and split[key] != value for key, value in expected.items()):
        raise ValueError("split provenance/order does not match saved route")
    return train


def load_observed_mesh(path, inputs, split):
    """Require a hashed, exact-train-set TSDF export in the matching saved gauge."""
    import open3d as o3d
    path = Path(path).resolve()
    report = json.loads((path.parent/"report.json").read_text(encoding="utf-8"))
    train = _validate_split(inputs, split)
    _validate_split(inputs, report["split"])
    if (report.get("engine") != "open3d.t.geometry.VoxelBlockGrid"
            or set(report.get("frame_ids", [])) != set(train)
            or len(report.get("frame_ids", [])) != len(train)
            or set(report["split"]["train_frame_ids"]) != set(train)
            or report.get("outputs_sha256", {}).get(path.name) != _sha(path)
            or any(report.get("source", {}).get(k) != inputs.provenance[k]
                   for k in ("manifest_sha256", "native_result_sha256"))):
        raise ValueError("observed TSDF must be hashed, exact train-only, and share saved route gauge")
    return o3d.io.read_triangle_mesh(str(path)), {"mesh_path": str(path), "mesh_sha256": _sha(path),
                                                "report_sha256": _sha(path.parent/"report.json")}


def reconstruct(route_dir: Path, output_dir: Path, *, revision_dir: Path | None = None,
                params: HullParams | None = None, split: dict, observed_mesh_path: Path | None = None):
    """Export a new experiment directory. Source jobs and existing outputs refused."""
    import open3d as o3d
    import trimesh
    started = time.perf_counter()
    inputs = rgbd.load_saved_inputs(route_dir, revision_dir=revision_dir)
    train = _validate_split(inputs, split)
    out = Path(output_dir).resolve()
    protected = [inputs.route_dir, *[a for a in inputs.route_dir.parents if a.parent.name == "jobs"]]
    if revision_dir is not None:
        protected.append(Path(revision_dir).resolve())
    if any(out == source or out.is_relative_to(source) for source in protected):
        raise ValueError("output must be outside immutable source job/route/revision")
    if out.exists():
        raise FileExistsError(f"choose a new experiment directory: {out}")
    observed, observed_source = None, None
    if observed_mesh_path is not None:
        observed, observed_source = load_observed_mesh(observed_mesh_path, inputs, split)
    mesh, evidence, report = fuse_saved(inputs, train, params, observed_mesh=observed)
    if observed_source is not None:
        report["observed_combination"]["source"] = observed_source
    out.mkdir(parents=True, exist_ok=False)
    if not o3d.io.write_triangle_mesh(str(out/"model.ply"), mesh):
        raise OSError("failed to write mesh")
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    exported = trimesh.Trimesh(vertices, faces, vertex_colors=np.rint(np.asarray(mesh.vertex_colors)*255).astype(np.uint8), process=False)
    exported.units = "m"
    exported.export(out/"model.glb")
    for label, select in (("depth_supported", evidence["face_depth_supported"]), ("inferred", ~evidence["face_depth_supported"])):
        part = trimesh.Trimesh(vertices, faces[select], process=False)
        part.remove_unreferenced_vertices()
        part.export(out/f"{label}.ply")
    np.savez_compressed(out/"evidence.npz", **evidence)
    (out/"split.json").write_text(json.dumps(split, indent=2)+"\n", encoding="utf-8")
    report.update(source=inputs.provenance, source_images_sha256=inputs.image_sha256, split=split,
                  implementation_sha256=_sha(__file__), rgbd_implementation_sha256=_sha(rgbd.__file__),
                  created_utc=datetime.now(timezone.utc).isoformat(), output_dir=str(out),
                  limitations=["Experimental completion; no ground truth or geometric accuracy claim.",
                               "Masks, device depth and estimated poses share systematic errors; no alignment fitting.",
                               "Saved poses and historical depth rejection predate the reconstruction holdout.",
                               "Visual hull cannot recover hidden concavities; grip and glossy regions can remain wrong.",
                               "Depth-supported is proximity evidence, not certainty; all other faces explicitly inferred.",
                               "No RGB texture: mesh colors encode evidence only."])
    if observed_source is not None:
        report["limitations"].append("Observed TSDF and hull patches are unstitched; gaps, overlaps and nonmanifold edges may remain.")
    report["outputs_sha256"] = {name: _sha(out/name) for name in
                               ("model.ply", "model.glb", "depth_supported.ply", "inferred.ply", "evidence.npz", "split.json")}
    report["timing_s"]["total"] = time.perf_counter()-started
    (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report
