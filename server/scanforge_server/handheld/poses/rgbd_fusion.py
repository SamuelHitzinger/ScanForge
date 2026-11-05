"""CPU observed-depth TSDF from a saved BundleSDF route; no tracking or pose fitting.

API: ``load_saved_inputs(route_dir)``, ``fuse_saved(inputs, frame_ids, params)`` and
``reconstruct(route_dir, output_dir)``. CLI (from server, or with server on PYTHONPATH)::

    python -m scanforge_server.handheld.poses.rgbd_fusion --route ROUTE --output OUT

Optional measured-background supervision: add ``--free-space
--free-space-boundary-px 4 --free-space-weight .1``. Only object-depth blocks are
activated. All object integrations precede positive-only background updates on that
fixed block set; background can never contribute negative TSDF or activate blocks.
The result is restricted to within 6 mm of accepted object-depth observations.

Only valid, globally refined T_CO are accepted. T_CO maps object -> camera in metres;
it is already the world-to-camera extrinsic Open3D needs (do NOT invert it). Output
stays in that object gauge. Intrinsics come from manifest.intrinsics, which describes
the saved images, rather than the phone's working_intrinsics.

Unknown, hand, unavailable and rejected depth are zeroed, never filled or converted
to background rays. Geometry erosion and a local depth-discontinuity band avoid
mixed LiDAR pixels. RGB is unchanged; color is integrated only with accepted depth.
There is no watertight completion, post-hoc silhouette carving, or largest-piece rule.
Saved temporal rejections can depend on the original run's heldout neighbours; the
split isolates reconstruction, not the preceding pose/depth-estimation pipeline.

Reference: https://www.open3d.org/docs/latest/tutorial/t_reconstruction_system/integration.html
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class FusionParams:
    voxel_m: float = .001
    truncation_m: float = .005
    near_m: float = .1
    far_m: float = 1.
    mask_erode_px: int = 3  # radii, unlike surface_support's kernel width
    occluder_dilate_px: int = 4
    unavailable_dilate_px: int = 1
    depth_boundary_px: int = 2
    depth_jump_m: float = .008
    depth_jump_rel: float = .02
    min_component_triangles: int = 30
    min_weight: float = 1.  # extraction needs > this many TSDF observations per voxel
    integrate_free_space: bool = False
    free_space_boundary_px: int = 4
    free_space_margin_m: float = .01
    free_space_margin_rel: float = .03
    support_distance_m: float = .006
    free_space_weight: float = .1

    def __post_init__(self):
        positive = (self.voxel_m, self.truncation_m, self.near_m, self.far_m,
                    self.depth_jump_m, self.free_space_margin_m, self.support_distance_m)
        if not all(np.isfinite(v) and v > 0 for v in positive):
            raise ValueError("fusion distances must be finite and positive")
        if self.far_m <= self.near_m or self.truncation_m < 2 * self.voxel_m:
            raise ValueError("require far > near and truncation >= 2 voxels")
        for name in ("mask_erode_px", "occluder_dilate_px", "unavailable_dilate_px",
                     "depth_boundary_px", "min_component_triangles", "free_space_boundary_px"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not np.isfinite(self.depth_jump_rel) or self.depth_jump_rel < 0:
            raise ValueError("depth_jump_rel must be finite and nonnegative")
        if not np.isfinite(self.min_weight) or self.min_weight < 0:
            raise ValueError("min_weight must be finite and nonnegative")
        if not np.isfinite(self.free_space_margin_rel) or self.free_space_margin_rel < 0:
            raise ValueError("free_space_margin_rel must be finite and nonnegative")
        if not np.isfinite(self.free_space_weight) or self.free_space_weight < 0:
            raise ValueError("free_space_weight must be finite and nonnegative")
        if self.far_m > 65.535:
            raise ValueError("uint16 millimetre integration requires far_m <= 65.535")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rigid(value):
    T = np.asarray(value, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    if (not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(R), 1., atol=1e-4)):
        raise ValueError("invalid rigid T_CO")
    return T


@dataclass
class SavedInputs:
    route_dir: Path
    sequence: Path
    frame_ids: list[int]
    poses: dict[int, np.ndarray]
    K: np.ndarray
    width: int
    height: int
    rejected: dict[int, np.ndarray]
    provenance: dict
    image_sha256: dict[str, str] = field(default_factory=dict)

    def read_frame(self, fid: int):
        """Return RGB uint8, raw z-depth metres, object, hand, unavailable, rejected.

        Missing exclusion files fail closed. Read originals only; never resize images
        or masks silently. Depth-rejection is separate from object silhouettes.
        """
        if fid not in self.poses:
            raise ValueError(f"frame {fid} has no valid refined T_CO")
        images = {}
        for folder in ("rgb", "depth", "masks", "occluders", "unavailable"):
            path = self.sequence / folder / f"f_{fid:06d}.png"
            data = path.read_bytes()
            digest = _sha(data)
            key = path.relative_to(self.route_dir).as_posix()
            previous = self.image_sha256.setdefault(key, digest)
            if previous != digest:
                raise ValueError(f"source changed during fusion: {path}")
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None or image.shape[:2] != (self.height, self.width):
                raise ValueError(f"missing/invalid image or intrinsics resolution mismatch: {path}")
            images[folder] = image
        rgb, depth = images["rgb"], images["depth"]
        if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
            raise ValueError("saved RGB must be uint8 BGR PNG")
        if depth.ndim != 2 or depth.dtype != np.uint16:
            raise ValueError("saved depth must be uint16 millimetre PNG")
        masks = []
        for name in ("masks", "occluders", "unavailable"):
            if images[name].ndim != 2:
                raise ValueError(f"{name} must be a single-channel label image")
            masks.append(images[name] > 0)
        rejected = self.rejected.get(fid, np.zeros(depth.shape, bool))
        return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), depth.astype(np.float32) / 1000., *masks, rejected


def load_saved_inputs(route_dir: Path, *, revision_dir: Path | None = None) -> SavedInputs:
    """Load immutable ``route-*/input/manifest.json`` + native ``output/result.json``.

    Optional revision_dir verifies native_result.json byte-for-byte. Tracking-only
    poses are deliberately never promoted to valid poses or mixed into this gauge.
    Existing applied temporal rejection masks are mandatory, independently of params.
    """
    route = Path(route_dir).resolve()
    mp, rp = route / "input/manifest.json", route / "output/result.json"
    mb, rb = mp.read_bytes(), rp.read_bytes()
    manifest, native = json.loads(mb), json.loads(rb)
    if native.get("units") != "m" or native.get("route") != "bundlesdf":
        raise ValueError("require metre BundleSDF route output")
    mc, nc = manifest["components"], native["components"]
    if len(mc) != 1 or len(nc) != 1 or mc[0]["id"] != 0 or nc[0]["id"] != 0:
        raise ValueError("fusion requires exactly one saved route component (0)")
    ids = mc[0]["frame_ids"]
    if (not ids or len(ids) != len(set(ids)) or [f["id"] for f in nc[0]["frames"]] != ids):
        raise ValueError("native frame order must exactly match unique manifest component frame IDs")
    poses = {}
    for f in nc[0]["frames"]:
        if f.get("valid") is True:
            if f.get("failed"):
                raise ValueError("a failed frame cannot also have a valid pose")
            poses[f["id"]] = _rigid(f["T_CO"])
    if not poses:
        raise ValueError("no valid globally refined poses")
    intr = manifest["intrinsics"]
    K = np.asarray(intr["K"], np.float64).reshape(3, 3)
    if (not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.allclose(K[2], [0, 0, 1]) or K[0, 1] != 0 or K[1, 0] != 0):
        raise ValueError("require finite pinhole intrinsics without skew")
    h, w = int(intr["height"]), int(intr["width"])
    if min(h, w) <= 0:
        raise ValueError("intrinsics resolution must be positive")
    source = {"route_dir": str(route), "manifest_sha256": _sha(mb), "native_result_sha256": _sha(rb),
              "upstream_commit": native.get("upstream_commit"), "mask_revision": manifest.get("mask_revision"),
              "pose_source": "valid_global_refinement_T_CO_only", "units": "m",
              "intrinsics": intr, "historical_depth_rejection": "absent"}
    if revision_dir is not None:
        revision = Path(revision_dir).resolve()
        if (revision / "native_result.json").read_bytes() != rb:
            raise ValueError("selected revision does not match this saved native result")
        source["revision_dir"] = str(revision)
        source["revision"] = revision.name
    rejected = {}
    dp = route / "output/0/scanforge_depth_filter.json"
    npz = route / "output/0/scanforge_depth_rejected.npz"
    requested = (manifest.get("options") or {}).get("depth_consistency") is not None
    if requested and not dp.is_file():
        raise ValueError("saved route requested depth rejection but its report is missing")
    if dp.exists():
        db = dp.read_bytes()
        report = json.loads(db)
        source["depth_filter_report_sha256"] = _sha(db)
        source["historical_depth_rejection"] = report["status"]
        if report["status"] == "applied":
            nb = npz.read_bytes()
            source["depth_rejected_sha256"] = _sha(nb)
            source["depth_rejection_caveat"] = "Inherited temporal filter may use original heldout neighbours."
            with np.load(npz, allow_pickle=False) as archive:
                if tuple(archive["__shape__"]) != (h, w):
                    raise ValueError("saved rejection mask resolution mismatch")
                for name in archive.files:
                    if name == "__shape__":
                        continue
                    fid = int(name.removeprefix("f_"))
                    bits = archive[name]
                    if fid not in ids or bits.dtype != np.uint8 or bits.size != (h * w + 7) // 8:
                        raise ValueError("invalid packed depth rejection mask")
                    rejected[fid] = np.unpackbits(bits, count=h * w).reshape(h, w).astype(bool)
            if not set(poses).issubset(rejected):
                raise ValueError("applied temporal filter is missing valid-pose rejection masks")
        elif report["status"] != "off":
            raise ValueError(f"unrecognized saved depth filter status: {report['status']}")
    return SavedInputs(route, route / "input/0", list(ids), poses, K, w, h, rejected, source)


def temporal_split(frame_ids, valid_ids, block_size=16, max_eval=48):
    """Even contiguous manifest-index blocks train, odd blocks hold out; THEN filter poses.

    Invalid poses still occupy indices. All heldout IDs are retained separately from
    the uniformly sampled evaluation subset, so none can accidentally enter fusion.
    """
    if block_size < 1 or max_eval < 1:
        raise ValueError("block_size and max_eval must be positive")
    ids, valid = list(frame_ids), set(valid_ids)
    if len(ids) != len(set(ids)) or not valid.issubset(ids):
        raise ValueError("split requires unique ordered IDs containing every valid ID")
    train = [fid for i, fid in enumerate(ids) if (i // block_size) % 2 == 0 and fid in valid]
    heldout = [fid for i, fid in enumerate(ids) if (i // block_size) % 2 == 1 and fid in valid]
    pick = np.linspace(0, len(heldout) - 1, min(max_eval, len(heldout))).round().astype(int)
    return {"rule": "alternating ordered input-index blocks; even=train, odd=heldout; valid T_CO only",
            "block_size": block_size, "max_eval": max_eval, "input_frame_ids": ids,
            "train_frame_ids": train, "heldout_frame_ids": heldout,
            "eval_frame_ids": [heldout[i] for i in pick],
            "invalid_pose_frame_ids": [fid for fid in ids if fid not in valid]}


def _dilate(mask, radius):
    if not radius:
        return mask.copy()
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8)) > 0


def prepare_depth(depth_m, object_mask, occluder, unavailable, rejected=None,
                  params: FusionParams | None = None):
    """Return float32 z-depth with unsafe samples zero, plus auditable removal counts.

    No averaging across boundaries. Invalid-depth neighbours and image edges form
    uncertainty bands. A rejection hole is removed AFTER silhouette erosion, so it
    does not erode the silhouette itself. Occluder labels override object labels.
    """
    p = params or FusionParams()
    depth = np.asarray(depth_m, np.float32)
    labels = [np.asarray(m, bool) for m in (object_mask, occluder, unavailable)]
    if depth.ndim != 2 or any(m.shape != depth.shape for m in labels):
        raise ValueError("depth and labels must have identical HxW shapes")
    obj, hand, unknown = labels
    rejected = np.zeros(depth.shape, bool) if rejected is None else np.asarray(rejected, bool)
    if rejected.shape != depth.shape:
        raise ValueError("rejected depth shape mismatch")
    finite = np.isfinite(depth) & (depth >= p.near_m) & (depth <= p.far_m)
    safe = obj.copy()
    if p.mask_erode_px:
        k = np.ones((2 * p.mask_erode_px + 1,) * 2, np.uint8)
        safe = cv2.erode(safe.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    safe &= ~_dilate(hand, p.occluder_dilate_px)
    safe &= ~_dilate(unknown | ~finite, p.unavailable_dilate_px)
    before_depth = int(safe.sum())
    boundary = np.zeros(depth.shape, bool)
    if p.depth_boundary_px:
        k = np.ones((2 * p.depth_boundary_px + 1,) * 2, np.uint8)
        lo = cv2.erode(np.where(finite, depth, np.float32(1e6)), k)
        hi = cv2.dilate(np.where(finite, depth, np.float32(-1e6)), k)
        boundary = (hi - lo) > np.maximum(p.depth_jump_m, p.depth_jump_rel * depth)
        # No-depth and image-border pixels are unknown, including their uncertainty band.
        boundary |= _dilate(~finite, p.depth_boundary_px)
        r = p.depth_boundary_px
        boundary[:r] = boundary[-r:] = True
        boundary[:, :r] = boundary[:, -r:] = True
    safe &= finite & ~boundary & ~rejected
    result = np.where(safe, depth, 0.).astype(np.float32)
    return result, {"object_px": int(obj.sum()), "object_depth_px": int((obj & finite).sum()),
                    "after_label_boundaries_px": before_depth,
                    "rejected_object_depth_px": int((obj & finite & rejected).sum()),
                    "depth_boundary_object_px": int((obj & finite & boundary).sum()),
                    "integrated_px": int(safe.sum())}


def _background_depth(arrays, p):
    """Measured background only, separated from silhouette and all uncertainty bands."""
    from dataclasses import replace
    depth, obj, hand, unavailable, rejected = arrays
    background, _ = prepare_depth(depth, ~obj, hand, unavailable, rejected,
                                  replace(p, mask_erode_px=p.free_space_boundary_px))
    return background


def positive_background_update(coords, flat_indices, tsdf, weight, background_depth, K, T_CO,
                               *, margin_m=.01, margin_rel=.03, observation_weight=1.):
    """Positive-only measured-free-space update of EXISTING voxels, in-place.

    CPU NumPy views of Open3D attributes. No activation, negative TSDF, color update,
    or inference from missing depth. A background ray only votes when its actual
    depth is clearly behind this particular voxel. Unknown zero-weight voxels may
    gain positive evidence; they cannot generate a zero crossing on their own.
    Called after all object integrations, so geometry colors retain object RGB.
    """
    if observation_weight == 0:
        return 0
    xyz = coords @ T_CO[:3, :3].T + T_CO[:3, 3]
    z = xyz[:, 2]
    front = z > 1e-4
    safe_z = np.where(front, z, 1.)
    u = np.rint(K[0, 0] * xyz[:, 0] / safe_z + K[0, 2]).astype(np.int32)
    v = np.rint(K[1, 1] * xyz[:, 1] / safe_z + K[1, 2]).astype(np.int32)
    h, w = background_depth.shape
    offered = np.flatnonzero(front & (u >= 0) & (u < w) & (v >= 0) & (v < h))
    d = background_depth[v[offered], u[offered]]
    selected = offered[np.isfinite(d) & (d > z[offered] + np.maximum(margin_m, margin_rel * z[offered]))]
    idx = flat_indices[selected]
    old_weight = weight[idx].copy()
    tsdf[idx] = (tsdf[idx] * old_weight + observation_weight) / (old_weight + observation_weight)
    weight[idx] = old_weight + observation_weight
    return int(len(idx))


def _depth_points(depth, K, T):
    v, u = np.nonzero(depth > 0)
    z = depth[v, u]
    cam = np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]
    return (cam - T[:3, 3]) @ T[:3, :3]


def fuse_saved(inputs: SavedInputs, frame_ids, params: FusionParams | None = None):
    """Return (Open3D legacy TriangleMesh, report) from explicit refined frame IDs.

    Standard projective observed-depth TSDF. Only accepted object measurements
    activate blocks. Optional background supervision is positive-only, requires
    measured depth behind each voxel, and adds no background color. Object evidence
    and background evidence accumulate separately over a fixed object-block set.
    In that mode every object view also integrates its measured front free space
    into ALL active blocks at full weight, before the weaker background update.
    CPU only; does not import torch, use CUDA, or alter any saved inputs.
    """
    import open3d as o3d
    p = params or FusionParams()
    ids = list(frame_ids)
    if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(inputs.poses):
        raise ValueError("fusion requires nonempty unique IDs with valid refined poses")
    order = {fid: index for index, fid in enumerate(inputs.frame_ids)}
    ids.sort(key=order.__getitem__)  # stable accumulation independent of caller ordering
    start = time.perf_counter()
    # Tensor CPU path is intentional: the installed Windows Open3D 0.20 legacy
    # scalable integrator activates zero voxels even for an identity-pose plane.
    # Optimized tensor kernels require uint16 depth + uint8 color, per Open3D docs.
    volume = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3d.core.float32,) * 3,
        attr_channels=((1,), (1,), (3,)), voxel_size=p.voxel_m,
        block_resolution=16, block_count=1000, device=o3d.core.Device("CPU:0"))
    K = inputs.K
    intr = o3d.core.Tensor(K, o3d.core.float64)
    multiplier = p.truncation_m / p.voxel_m
    rows, read_s, integrate_s = [], 0., 0.
    cached, support_points = [], []

    def integrate_object(rgb, depth, T, blocks=None):
        depth_image = o3d.t.geometry.Image(o3d.core.Tensor(np.rint(depth * 1000).astype(np.uint16)))
        color_image = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(rgb)))
        extrinsic = o3d.core.Tensor(T, o3d.core.float64)
        if blocks is None:
            blocks = volume.compute_unique_block_coordinates(
                depth_image, intr, extrinsic, 1000., p.far_m, multiplier)
        volume.integrate(blocks, depth_image, color_image, intr, intr, extrinsic,
                         1000., p.far_m, multiplier)

    for fid in ids:
        tick = time.perf_counter()
        rgb, *arrays = inputs.read_frame(fid)
        depth, counts = prepare_depth(*arrays, params=p)
        read_s += time.perf_counter() - tick
        tick = time.perf_counter()
        if counts["integrated_px"]:
            if p.integrate_free_space:
                # Phase 1: activate ONLY blocks touched by accepted object depth.
                di = o3d.t.geometry.Image(o3d.core.Tensor(np.rint(depth * 1000).astype(np.uint16)))
                E = o3d.core.Tensor(inputs.poses[fid], o3d.core.float64)
                blocks = volume.compute_unique_block_coordinates(di, intr, E, 1000., p.far_m, multiplier)
                volume.hashmap().activate(blocks)
                support_points.append(_depth_points(depth, K, inputs.poses[fid]))
            else:
                integrate_object(rgb, depth, inputs.poses[fid])
        if p.integrate_free_space:
            cached.append((fid, rgb, depth, _background_depth(arrays, p)))
        integrate_s += time.perf_counter() - tick
        rows.append({"frame_id": fid, **counts})
    free_report = {"enabled": p.integrate_free_space}
    if p.integrate_free_space and support_points:
        tick = time.perf_counter()
        active = volume.hashmap().active_buf_indices()
        # Explicitly initialize attributes when activating through HashMap rather
        # than VoxelBlockGrid.integrate (which normally handles new-block setup).
        for name in ("tsdf", "weight", "color"):
            volume.attribute(name).numpy()[active.numpy().astype(np.int64)] = 0
        blocks = volume.hashmap().key_tensor()[active.to(o3d.core.int64)]
        coords, indices = volume.voxel_coordinates_and_flattened_indices(active)
        coordinates, indices = coords.numpy(), indices.numpy()
        # Phase 2: all object observations see the same fixed active block set.
        for fid, rgb, depth, _ in cached:
            if np.any(depth):
                integrate_object(rgb, depth, inputs.poses[fid], blocks)
        # Phase 3: positive-only background evidence, summed after object evidence.
        # Weight/TSDF attributes are zero-copy CPU views. Colors stay object-only.
        tsdf = volume.attribute("tsdf").numpy().reshape(-1)
        weight = volume.attribute("weight").numpy().reshape(-1)
        free_rows = []
        for fid, _, _, background in cached:
            updates = positive_background_update(coordinates, indices, tsdf, weight,
                                                  background, K, inputs.poses[fid],
                                                  margin_m=p.free_space_margin_m,
                                                  margin_rel=p.free_space_margin_rel,
                                                  observation_weight=p.free_space_weight)
            free_rows.append({"frame_id": fid, "background_depth_px": int(np.count_nonzero(background)),
                              "positive_voxel_updates": updates})
        free_report.update(active_object_blocks=int(len(active)), active_object_voxels=len(indices),
                           per_frame=free_rows, positive_voxel_updates=sum(r["positive_voxel_updates"] for r in free_rows),
                           two_pass_fixed_activation=True, positive_only=True)
        integrate_s += time.perf_counter() - tick
    tick = time.perf_counter()
    mesh = volume.extract_triangle_mesh(weight_threshold=p.min_weight).to_legacy()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    raw_triangles = len(mesh.triangles)
    if p.integrate_free_space and support_points and raw_triangles:
        from scipy.spatial import cKDTree
        points = np.concatenate(support_points)
        unique = np.unique(np.floor(points / p.voxel_m).astype(np.int64), axis=0, return_index=True)[1]
        distances = cKDTree(points[unique]).query(np.asarray(mesh.vertices))[0]
        unsupported = np.any(distances[np.asarray(mesh.triangles)] > p.support_distance_m, axis=1)
        free_report.update(observed_support_points=len(unique), support_distance_m=p.support_distance_m,
                           unsupported_triangles_removed=int(unsupported.sum()))
        mesh.remove_triangles_by_mask(unsupported)
    component_report = []
    if raw_triangles:
        labels, counts, areas = mesh.cluster_connected_triangles()
        component_report = [{"triangles": int(n), "area_m2": float(a)} for n, a in zip(counts, areas)]
        if p.min_component_triangles:
            mesh.remove_triangles_by_mask(np.asarray(counts)[np.asarray(labels)] < p.min_component_triangles)
    mesh.remove_unreferenced_vertices()
    if not len(mesh.triangles):
        raise ValueError("no observed surface could be extracted; refusing an empty model")
    mesh.compute_vertex_normals()
    extraction_s = time.perf_counter() - tick
    vertices = np.asarray(mesh.vertices)
    report = {"engine": "open3d.t.geometry.VoxelBlockGrid", "device": "CPU:0",
              "open3d_version": o3d.__version__, "params": asdict(p), "frame_ids": ids,
              "per_frame": rows, "integrated_frames": sum(r["integrated_px"] > 0 for r in rows),
              "free_space": free_report,
              "total_integrated_pixels": sum(r["integrated_px"] for r in rows),
              "mesh": {"vertices": len(mesh.vertices), "triangles": len(mesh.triangles),
                       "raw_triangles": raw_triangles, "area_m2": mesh.get_surface_area(),
                       "bounds_m": [vertices.min(0).tolist(), vertices.max(0).tolist()],
                       "extents_m": np.ptp(vertices, axis=0).tolist(),
                       "watertight": mesh.is_watertight(), "components_before_cleanup": component_report,
                       "vertex_color_fraction": len(mesh.vertex_colors) / len(mesh.vertices)},
              "timing_s": {"read_and_mask": read_s, "integration": integrate_s,
                           "extraction": extraction_s, "fusion_total": time.perf_counter() - start}}
    return mesh, report


def reconstruct(route_dir: Path, output_dir: Path, *, revision_dir: Path | None = None,
                params: FusionParams | None = None, split: dict | None = None):
    """Write model.ply, model.glb, split.json, report.json; refuses existing outputs.

    Default split matches the evaluation contract: manifest-index blocks of 16,
    even train, odd heldout, <=48 uniformly sampled heldout views. A supplied split
    must assign every valid pose exactly once to train/heldout, without overlap.
    """
    import open3d as o3d
    import trimesh
    start = time.perf_counter()
    inputs = load_saved_inputs(route_dir, revision_dir=revision_dir)
    split = split or temporal_split(inputs.frame_ids, inputs.poses)
    train, heldout, evaluation = (list(split[k]) for k in
                                ("train_frame_ids", "heldout_frame_ids", "eval_frame_ids"))
    if (len(train) != len(set(train)) or len(heldout) != len(set(heldout))
            or set(train) & set(heldout) or set(train) | set(heldout) != set(inputs.poses)
            or not set(evaluation).issubset(heldout)):
        raise ValueError("split must partition valid poses with disjoint train/heldout IDs")
    expected = {"manifest_sha256": inputs.provenance["manifest_sha256"],
                "result_sha256": inputs.provenance["native_result_sha256"], "component": 0,
                "input_frame_ids": inputs.frame_ids}
    if any(key in split and split[key] != value for key, value in expected.items()):
        raise ValueError("split provenance/order does not match saved route")
    out = Path(output_dir).resolve()
    # A saved job is never an output destination, even with a different filename.
    source_dirs = [inputs.route_dir, *[a for a in inputs.route_dir.parents if a.parent.name == "jobs"]]
    if revision_dir is not None:
        source_dirs.append(Path(revision_dir).resolve())
    if any(out == s or out.is_relative_to(s) for s in source_dirs):
        raise ValueError("output must be outside the immutable source job/route/revision")
    for name in ("model.ply", "model.glb", "split.json", "report.json"):
        if (out / name).exists():
            raise FileExistsError(f"refusing to overwrite existing result: {out / name}")
    mesh, report = fuse_saved(inputs, train, params)
    out.mkdir(parents=True, exist_ok=True)
    tick = time.perf_counter()
    if not o3d.io.write_triangle_mesh(str(out / "model.ply"), mesh, write_vertex_colors=True):
        raise OSError("Open3D failed to write model.ply")
    colors = np.rint(np.clip(np.asarray(mesh.vertex_colors), 0, 1) * 255).astype(np.uint8)
    exported = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles),
                               vertex_normals=np.asarray(mesh.vertex_normals), vertex_colors=colors, process=False)
    exported.units = "m"
    exported.export(out / "model.glb")
    report.update(source=inputs.provenance, source_images_sha256=inputs.image_sha256, split=split,
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  implementation_sha256=_sha(Path(__file__).read_bytes()),
                  output_dir=str(out),
                  limitations=["No pose fitting or retracking; saved pose errors remain.",
                               "Unknown/hand/no-depth regions remain uncompleted and may have holes.",
                               "Optional background evidence trades overshoot for visible coverage; strong weights can open holes.",
                               "Integrated vertex RGB uses geometry depth mask; no texture atlas.",
                               "Reconstruction-only holdout: saved poses/rejections predate the split."])
    report["timing_s"].update(export=time.perf_counter() - tick, total=time.perf_counter() - start)
    report["outputs_sha256"] = {n: _sha((out / n).read_bytes()) for n in ("model.ply", "model.glb")}
    (out / "split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--route", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", type=Path, help="Verify selected revision's native_result.json")
    parser.add_argument("--split", type=Path, help="JSON with train_frame_ids, heldout_frame_ids, eval_frame_ids")
    parser.add_argument("--voxel-mm", type=float, default=1.)
    parser.add_argument("--truncation-mm", type=float, default=5.)
    parser.add_argument("--mask-erode-px", type=int, default=3)
    parser.add_argument("--depth-boundary-px", type=int, default=2)
    parser.add_argument("--free-space", action="store_true", help="Positive-only reliable measured background in object-activated blocks")
    parser.add_argument("--free-space-boundary-px", type=int, default=4)
    parser.add_argument("--free-space-weight", type=float, default=.1)
    args = parser.parse_args(argv)
    p = FusionParams(voxel_m=args.voxel_mm / 1000, truncation_m=args.truncation_mm / 1000,
                     mask_erode_px=args.mask_erode_px, depth_boundary_px=args.depth_boundary_px,
                     integrate_free_space=args.free_space, free_space_boundary_px=args.free_space_boundary_px,
                     free_space_weight=args.free_space_weight)
    split = json.loads(args.split.read_text(encoding="utf-8")) if args.split else None
    report = reconstruct(args.route, args.output, revision_dir=args.revision, params=p, split=split)
    print(json.dumps({"output_dir": report["output_dir"], "integrated_frames": report["integrated_frames"],
                      "mesh": {k: v for k, v in report["mesh"].items() if k != "components_before_cleanup"},
                      "timing_s": report["timing_s"]}, indent=2))


if __name__ == "__main__":
    main()
