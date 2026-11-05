"""CPU mesh diagnostics against saved RGB-D views, without fitting a new gauge.

This is reference consistency, NOT ground-truth accuracy. A temporal holdout is
reconstruction-only when tracking/global pose refinement already used all views.
Silhouettes are filled triangle projections with a perspective-correct z-buffer;
occluder, uncertain/unavailable pixels never become background evidence.

Run ``python -m scanforge_server.handheld.poses.reconstruction_eval --help``.
No production module imports this optional, offline evaluator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np


LIMITATIONS = [
    "No ground truth: agreement with saved masks/depth and fixed estimated poses is not geometric accuracy.",
    "Temporal heldout views are reconstruction-only holdout: original tracking/refinement used all frames.",
    "Raw and production supported baselines were reconstructed/postprocessed with all views, including these heldout views.",
    "Unobserved/occluded surface completeness cannot be measured; completeness here means visible reference coverage.",
    "Mask, depth and pose errors are shared systematic errors; no alignment, scale fitting or pose refinement is performed.",
    "Depth errors use the nearest double-sided mesh hit: holes can expose an incorrect back surface, reducing depth inlier coverage.",
]


def temporal_split(frame_ids, valid_ids=None, block_size=16, max_eval=48):
    """Alternate blocks of ordered INPUT indices, before filtering invalid poses.

    Returns full train and heldout lists, plus a uniformly spaced eval subset.
    Never use ``heldout_frame_ids`` (including unsampled ones) for reconstruction.
    """
    ids = [int(x) for x in frame_ids]
    if block_size < 1 or max_eval < 1 or len(ids) != len(set(ids)) or ids != sorted(ids):
        raise ValueError("unique increasing frame IDs and positive block_size/max_eval required")
    valid = set(ids if valid_ids is None else map(int, valid_ids))
    train = [fid for i, fid in enumerate(ids) if (i // block_size) % 2 == 0 and fid in valid]
    heldout = [fid for i, fid in enumerate(ids) if (i // block_size) % 2 == 1 and fid in valid]
    take = np.linspace(0, len(heldout) - 1, min(max_eval, len(heldout))).round().astype(int)
    return {"rule": "alternating ordered input-index blocks; even=train, odd=heldout; valid T_CO only",
            "block_size": int(block_size), "max_eval": int(max_eval), "input_frame_ids": ids,
            "train_frame_ids": train, "heldout_frame_ids": heldout,
            "eval_frame_ids": [heldout[i] for i in take],
            "invalid_pose_frame_ids": [fid for fid in ids if fid not in valid]}


def _near_clip(triangles, near):
    """Clip crossing triangles to camera z=near; leave in-front triangles intact."""
    front = triangles[:, :, 2] >= near
    result = [triangles[front.all(axis=1)]]
    for tri in triangles[front.any(axis=1) & ~front.all(axis=1)]:
        polygon = []
        for a, b in zip(tri, np.roll(tri, -1, axis=0)):
            ina, inb = a[2] >= near, b[2] >= near
            if ina:
                polygon.append(a)
            if ina != inb:
                polygon.append(a + (b - a) * ((near - a[2]) / (b[2] - a[2])))
        result.append(np.asarray([[polygon[0], polygon[i], polygon[i + 1]]
                                  for i in range(1, len(polygon) - 1)]))
    return np.concatenate(result) if result else np.empty((0, 3, 3))


def rasterize_mesh(vertices, faces, K, T_CO, shape, *, near=1e-4, max_chunk_pixels=400_000):
    """Double-sided triangle rasterization, OpenCV integer pixel centres, depth in metres.

    Perspective-correct reciprocal-z interpolation and nearest-surface z-buffer.
    Empty pixels are +inf. Ragged triangle bounding boxes are processed in bounded
    chunks; even a huge triangle cannot allocate more than max_chunk_pixels.
    """
    h, w = map(int, shape)
    if h < 1 or w < 1 or near <= 0 or max_chunk_pixels < 1:
        raise ValueError("positive image size, near plane and chunk size required")
    vertices = np.asarray(vertices, np.float64).reshape(-1, 3)
    faces = np.asarray(faces, np.int64).reshape(-1, 3)
    K, T = np.asarray(K, float).reshape(3, 3), np.asarray(T_CO, float).reshape(4, 4)
    if not all(np.isfinite(a).all() for a in [vertices, K, T]):
        raise ValueError("nonfinite geometry/intrinsics/pose")
    zbuffer = np.full(h * w, np.inf, np.float64)
    cam = vertices @ T[:3, :3].T + T[:3, 3]
    triangles = _near_clip(cam[faces], near)
    if not len(triangles):
        return zbuffer.reshape(h, w)
    proj = triangles @ K.T
    xy = proj[:, :, :2] / proj[:, :, 2:3]
    lo = np.maximum(np.ceil(xy.min(axis=1)), [0, 0]).astype(np.int64)
    hi = np.minimum(np.floor(xy.max(axis=1)), [w - 1, h - 1]).astype(np.int64)
    delta = hi - lo + 1
    a, b, c = xy[:, 0], xy[:, 1], xy[:, 2]
    denom = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    keep = (delta > 0).all(axis=1) & (np.abs(denom) > 1e-12)
    lo, delta, a, b, c, denom, triangles = [x[keep] for x in (lo, delta, a, b, c, denom, triangles)]
    counts = delta[:, 0] * delta[:, 1]
    ends = np.cumsum(counts)
    starts = ends - counts
    for offset in range(0, int(ends[-1]) if len(ends) else 0, max_chunk_pixels):
        index = np.arange(offset, min(offset + max_chunk_pixels, int(ends[-1])))
        tid = np.searchsorted(ends, index, side="right")
        local = index - starts[tid]
        x = lo[tid, 0] + local % delta[tid, 0]
        y = lo[tid, 1] + local // delta[tid, 0]
        b0 = ((b[tid, 1] - c[tid, 1]) * (x - c[tid, 0]) +
              (c[tid, 0] - b[tid, 0]) * (y - c[tid, 1])) / denom[tid]
        b1 = ((c[tid, 1] - a[tid, 1]) * (x - c[tid, 0]) +
              (a[tid, 0] - c[tid, 0]) * (y - c[tid, 1])) / denom[tid]
        b2 = 1 - b0 - b1
        inside = (b0 >= -1e-9) & (b1 >= -1e-9) & (b2 >= -1e-9)
        tid = tid[inside]
        inverse_z = (b0[inside] / triangles[tid, 0, 2] + b1[inside] / triangles[tid, 1, 2] +
                     b2[inside] / triangles[tid, 2, 2])
        np.minimum.at(zbuffer, y[inside] * w + x[inside], 1 / inverse_z)
    return zbuffer.reshape(h, w)


def _ratio(a, b):
    return float(a / b) if b else None


def score_view(rendered_depth, object_mask, observed_depth, *, occluder=None, unavailable=None,
               unknown=None, erode_px=5, depth_jump_m=.010, depth_tolerance_m=.010,
               near_m=.1, far_m=1.):
    """Score known silhouettes and trustworthy visible interior depth.

    Depth inlier coverage uses ALL trustworthy reference pixels as denominator,
    including mesh holes; overlap-only depth errors must never be used alone.
    """
    z, obs = np.asarray(rendered_depth, float), np.asarray(observed_depth, float)
    obj = np.asarray(object_mask, bool)
    if obj.ndim != 2 or z.shape != obj.shape or obs.shape != obj.shape:
        raise ValueError("depth and mask shapes must match")
    excluded = np.zeros(obj.shape, bool)
    for mask in [occluder, unavailable, unknown]:
        if mask is not None:
            if np.shape(mask) != obj.shape:
                raise ValueError("exclusion mask shape must match")
            excluded |= np.asarray(mask, bool)
    known = ~excluded
    reference = obj & known
    # A hand hides whatever is behind it, but cannot hide a mesh surface well IN
    # FRONT of its measured depth. Count those definite visibility contradictions.
    valid_depth = np.isfinite(obs) & (obs >= near_m) & (obs <= far_m)
    occluder_violation = np.zeros(obj.shape, bool)
    if occluder is not None:
        occluder_violation = (np.asarray(occluder, bool) & valid_depth & np.isfinite(z) & (z > 0) &
                              (z < obs - depth_tolerance_m))
        for mask in (unavailable, unknown):
            if mask is not None:
                occluder_violation &= ~np.asarray(mask, bool)
    known |= occluder_violation
    predicted = np.isfinite(z) & (z > 0) & known
    intersection = predicted & reference
    overshoot = predicted & ~reference
    missing = reference & ~predicted
    interior = reference.astype(np.uint8)
    if erode_px > 1:
        interior = cv2.erode(interior, np.ones((erode_px, erode_px), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
    valid_depth = np.isfinite(obs) & (obs >= near_m) & (obs <= far_m)
    # Ignore discontinuities and the neighbourhood of absent depth, not just mask edges.
    low = cv2.erode(np.where(valid_depth, obs, far_m + 1), np.ones((3, 3), np.uint8))
    high = cv2.dilate(np.where(valid_depth, obs, near_m - 1), np.ones((3, 3), np.uint8))
    neighbours = cv2.erode(valid_depth.astype(np.uint8), np.ones((3, 3), np.uint8),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    trustworthy = (interior > 0) & valid_depth & neighbours & ((high - low) <= depth_jump_m)
    depth_overlap = trustworthy & predicted
    residual = z[depth_overlap] - obs[depth_overlap]
    error_mm = np.abs(residual) * 1000
    depth_inlier = depth_overlap & (np.abs(np.where(depth_overlap, z, 0) - obs) <= depth_tolerance_m)
    counts = {"reference_pixels": int(reference.sum()), "predicted_known_pixels": int(predicted.sum()),
              "intersection_pixels": int(intersection.sum()), "overshoot_pixels": int(overshoot.sum()),
              "missing_pixels": int(missing.sum()), "excluded_pixels": int((~known).sum()),
              "occluder_violation_pixels": int(occluder_violation.sum()),
              "trustworthy_depth_pixels": int(trustworthy.sum()), "depth_overlap_pixels": int(depth_overlap.sum()),
              "depth_inlier_pixels": int(depth_inlier.sum())}
    metrics = summarize_counts(counts)
    metrics.update({"depth_mae_mm": float(error_mm.mean()) if len(error_mm) else None,
                    "depth_p90_mm": float(np.percentile(error_mm, 90)) if len(error_mm) else None,
                    "depth_bias_mm": float(residual.mean() * 1000) if len(residual) else None})
    return {**counts, **metrics}, {"known": known, "reference": reference, "predicted": predicted,
                                  "overshoot": overshoot, "missing": missing, "trustworthy": trustworthy,
                                  "depth_overlap": depth_overlap, "depth_inlier": depth_inlier}


def summarize_counts(c):
    ref, pred, hit = c["reference_pixels"], c["predicted_known_pixels"], c["intersection_pixels"]
    return {"silhouette_iou": _ratio(hit, ref + pred - hit),
            "silhouette_coverage": _ratio(hit, ref),
            "silhouette_precision": _ratio(hit, pred) if pred else 0.,
            "silhouette_overshoot_fraction": _ratio(c["overshoot_pixels"], pred),
            "overshoot_per_reference": _ratio(c["overshoot_pixels"], ref),
            "missing_per_reference": _ratio(c["missing_pixels"], ref),
            "depth_coverage": _ratio(c["depth_overlap_pixels"], c["trustworthy_depth_pixels"]),
            "depth_inlier_coverage": _ratio(c["depth_inlier_pixels"], c["trustworthy_depth_pixels"])}


def mesh_diagnostics(vertices, faces):
    """Area/edge-connected fragmentation after welding OBJ texture seams (1e-8 m)."""
    import trimesh
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=8)
    mesh.remove_unreferenced_vertices()
    area = mesh.area_faces
    components = trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces)))
    areas = sorted([float(area[c].sum()) for c in components], reverse=True)
    edges = np.sort(mesh.edges, axis=1)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[count == 1]
    return {"vertices_welded": len(mesh.vertices), "faces": len(mesh.faces), "surface_area_m2": float(area.sum()),
            "edge_connected_components": len(components), "component_areas_m2": areas,
            "largest_component_area_fraction": _ratio(areas[0], sum(areas)) if areas else 0.,
            "boundary_edges": len(boundary), "nonmanifold_edges": int((count > 2).sum()),
            "boundary_length_m": float(np.linalg.norm(mesh.vertices[boundary[:, 0]] - mesh.vertices[boundary[:, 1]], axis=1).sum()),
            "watertight": bool(mesh.is_watertight),
            "bounds_m": mesh.bounds.tolist() if len(mesh.vertices) else None,
            "interpretation": "Topology is diagnostic only: empty or tiny meshes are not rewarded; use visible reference coverage too."}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_capture(route, component=0):
    route = Path(route)
    manifest, result = _read_json(route / "input/manifest.json"), _read_json(route / "output/result.json")
    comp = next(c for c in result["components"] if c["id"] == component)
    ids = next(c for c in manifest["components"] if c["id"] == component)["frame_ids"]
    poses = {int(f["id"]): np.asarray(f["T_CO"], float).reshape(4, 4) for f in comp["frames"]
             if f.get("valid") is True and f.get("T_CO") is not None}
    for fid, T in poses.items():
        if not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]) or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-4):
            raise ValueError(f"invalid rigid T_CO for frame {fid}")
    if result.get("units") != "m":
        raise ValueError("saved pose/mesh units must be metres")
    return {"route": route, "sequence": route / "input" / str(component), "manifest": manifest,
            "result": result, "frame_ids": ids, "poses": poses,
            "K": np.asarray(manifest["intrinsics"]["K"], float).reshape(3, 3)}


def load_view(capture, fid, max_side=640):
    name, seq = f"f_{int(fid):06d}.png", capture["sequence"]
    images = {}
    # Missing exclusions fail closed: never silently assume absent masks mean known background.
    for key in ["rgb", "depth", "masks", "occluders", "unavailable"]:
        images[key] = cv2.imread(str(seq / key / name), cv2.IMREAD_COLOR if key == "rgb" else cv2.IMREAD_UNCHANGED)
        if images[key] is None:
            raise ValueError(f"missing {key}: {seq / key / name}")
    h, w = images["masks"].shape
    if any(a.shape[:2] != (h, w) for a in images.values()):
        raise ValueError(f"mismatched input grids for frame {fid}")
    scale = min(1., max_side / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    K = capture["K"].copy()
    if size != (w, h):
        sx, sy = size[0] / w, size[1] / h
        K[0] *= sx
        K[1] *= sy
        K[0, 2] += (sx - 1) / 2
        K[1, 2] += (sy - 1) / 2
        images = {k: cv2.resize(a, size, interpolation=cv2.INTER_AREA if k == "rgb" else cv2.INTER_NEAREST_EXACT)
                  for k, a in images.items()}
    return {"rgb": images["rgb"], "observed_depth": images["depth"].astype(float) / 1000,
            "object_mask": images["masks"] > 0, "occluder": images["occluders"] > 0,
            "unavailable": images["unavailable"] > 0, "K": K,
            "T_CO": capture["poses"][fid], "scale": scale}


def diagnostic_tile(view, rendered, regions, metrics, title, tile_width=400):
    image = view["rgb"].copy()
    colors = [(regions["reference"] & regions["predicted"], (70, 200, 70)),
              (regions["overshoot"], (60, 60, 245)), (regions["missing"], (245, 160, 30)),
              (~regions["known"], (140, 80, 140))]
    for mask, color in colors:
        image[mask] = (.45 * image[mask] + .55 * np.asarray(color)).astype(np.uint8)
    contour = cv2.findContours(np.isfinite(rendered).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(image, contour, -1, (255, 255, 255), 1)
    height = round(image.shape[0] * tile_width / image.shape[1])
    image = cv2.resize(image, (tile_width, height), interpolation=cv2.INTER_AREA)
    out = np.zeros((height + 56, tile_width, 3), np.uint8)
    out[56:] = image
    def fmt(key):
        v = metrics.get(key)
        return "n/a" if v is None else f"{v:.3f}"
    cv2.putText(out, title[:52], (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .47, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(out, f"IoU {fmt('silhouette_iou')} cov {fmt('silhouette_coverage')} over {fmt('silhouette_overshoot_fraction')}",
                (8, 43), cv2.FONT_HERSHEY_SIMPLEX, .43, (230, 230, 230), 1, cv2.LINE_AA)
    return out


def _load_mesh(path):
    import trimesh
    mesh = trimesh.load(Path(path), force="mesh", process=False)
    return np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64).reshape(-1, 3)


def evaluate_mesh(capture, mesh_path, frame_ids, *, max_side=640, contact_ids=(), label=None):
    started = time.perf_counter()
    vertices, faces = _load_mesh(mesh_path)
    topology = mesh_diagnostics(vertices, faces)
    rows, tiles, render_s, absolute_errors = [], {}, 0., []
    for fid in frame_ids:
        view = load_view(capture, fid, max_side)
        tick = time.perf_counter()
        rendered = rasterize_mesh(vertices, faces, view["K"], view["T_CO"], view["object_mask"].shape)
        render_s += time.perf_counter() - tick
        metrics, regions = score_view(rendered, view["object_mask"], view["observed_depth"],
                                      occluder=view["occluder"], unavailable=view["unavailable"],
                                      erode_px=max(1, round(5 * view["scale"])))
        rows.append({"frame_id": fid, **metrics})
        overlap = regions["depth_overlap"]
        absolute_errors.append(np.abs(rendered[overlap] - view["observed_depth"][overlap]) * 1000)
        if fid in contact_ids:
            tiles[fid] = diagnostic_tile(view, rendered, regions, metrics, f"{label or Path(mesh_path).stem} / frame {fid}")
    count_keys = [k for k in rows[0] if k.endswith("_pixels")] if rows else []
    counts = {k: sum(row[k] for row in rows) for k in count_keys}
    summary = summarize_counts(counts) if rows else {}
    errors = np.concatenate(absolute_errors) if absolute_errors else np.empty(0)
    summary.update({"depth_mae_mm": float(errors.mean()) if len(errors) else None,
                    "depth_p90_mm": float(np.percentile(errors, 90)) if len(errors) else None})
    for key in ["silhouette_iou", "silhouette_coverage", "silhouette_overshoot_fraction", "depth_inlier_coverage"]:
        values = [r[key] for r in rows if r[key] is not None]
        summary[key + "_view_median"] = float(np.median(values)) if values else None
        summary[key + "_view_p10"] = float(np.percentile(values, 10)) if values else None
    return {"path": str(Path(mesh_path).resolve()), "sha256": _sha(mesh_path), "topology": topology,
            "summary": summary, "counts": counts, "views": rows,
            "timing_s": {"total": time.perf_counter() - started, "triangle_rasterization": render_s},
            "views_evaluated": len(rows)}, tiles


def run_evaluation(route, meshes, output_dir, *, component=0, block_size=16, max_eval=48,
                   max_side=640, split_file=None, revision=None):
    """Evaluate label->mesh paths, writing report.json, split.json and overlays.png.

    Candidate meshes must already be in the saved poses' object frame and metres.
    ``split_file`` permits exact reuse across candidates; invalid IDs are rejected.
    """
    started = time.perf_counter()
    capture = load_capture(route, component)
    if not meshes:
        raise ValueError("at least one mesh is required")
    output = Path(output_dir)
    # Guard source trees: artifacts may not overwrite saved input/production data.
    output_abs = output.resolve()
    for protected in [capture["route"].resolve(), Path(revision).resolve() if revision else None]:
        if protected and (output_abs == protected or protected in output_abs.parents):
            raise ValueError("output directory must be outside source capture/revision")
    output.mkdir(parents=True, exist_ok=True)
    split = _read_json(split_file) if split_file else temporal_split(capture["frame_ids"], capture["poses"], block_size, max_eval)
    frame_ids = split["eval_frame_ids"]
    if not frame_ids or not set(frame_ids) <= set(capture["poses"]):
        raise ValueError("evaluation requires nonempty valid saved pose IDs")
    if set(split["train_frame_ids"]) & set(split["heldout_frame_ids"]) or not set(frame_ids) <= set(split["heldout_frame_ids"]):
        raise ValueError("invalid reconstruction holdout split")
    provenance = {"manifest_sha256": _sha(capture["route"] / "input/manifest.json"),
                  "result_sha256": _sha(capture["route"] / "output/result.json"), "component": component}
    if split_file and any(split.get(k) != v for k, v in provenance.items()):
        raise ValueError("split provenance does not match saved route/poses")
    split.update(provenance)
    (output / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    if revision:
        if _read_json(Path(revision) / "native_result.json") != capture["result"]:
            raise ValueError("selected pose revision does not match route output (gauge provenance)")
    contacts = [frame_ids[i] for i in np.linspace(0, len(frame_ids) - 1, min(8, len(frame_ids))).round().astype(int)]
    all_tiles, results = {}, {}
    for label, path in meshes.items():
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
            raise ValueError("mesh labels may contain letters, digits, dot, dash and underscore")
        results[label], all_tiles[label] = evaluate_mesh(capture, path, frame_ids, max_side=max_side,
                                                        contact_ids=contacts, label=label)
    rows = [np.concatenate([all_tiles[label][fid] for label in meshes], axis=1) for fid in contacts]
    if rows:
        sheet = np.concatenate(rows, axis=0)
        legend = np.zeros((60, sheet.shape[1], 3), np.uint8)
        cv2.putText(legend, "Green: overlap   Red: overshoot   Blue: missing   Purple: excluded   White: mesh contour",
                    (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .43, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(legend, "Reference consistency only; saved estimated poses; no ground truth or fitted alignment.",
                    (8, 47), cv2.FONT_HERSHEY_SIMPLEX, .43, (240, 240, 240), 1, cv2.LINE_AA)
        if not cv2.imwrite(str(output / "overlays.png"), np.concatenate([legend, sheet])):
            raise OSError("failed to write overlays.png")
    report = {"format": "scanforge-reconstruction-evaluation-v1", "route": str(capture["route"].resolve()),
              "evaluator_sha256": _sha(__file__), "output_directory": str(output.resolve()),
              "runtime": {"numpy": np.__version__, "opencv": cv2.__version__, "device": "CPU"},
              "selected_revision": str(Path(revision).resolve()) if revision else None,
              "gauge": "fixed saved T_CO, object-to-OpenCV-camera, metres; no fitted registration",
              "limitations": LIMITATIONS, "reference": "saved automatic segmentation and device depth, not ground truth",
              "split": split, "params": {"max_side": max_side, "depth_tolerance_m": .010,
                                          "interior_erosion_at_640_px": 5, "depth_jump_m": .010,
                                          "depth_range_m": [.1, 1.]},
              "meshes": results, "total_elapsed_s": time.perf_counter() - started,
              "artifacts": {"contact_sheet": "overlays.png", "split": "split.json"}}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", required=True, type=Path)
    parser.add_argument("--mesh", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", type=Path, help="verify route native_result equals selected revision")
    parser.add_argument("--split", type=Path, help="reuse split.json, requiring matching route provenance")
    parser.add_argument("--component", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-eval", type=int, default=48)
    parser.add_argument("--max-side", type=int, default=640)
    args = parser.parse_args(argv)
    meshes = dict(item.split("=", 1) for item in args.mesh)
    if args.max_side < 1:
        parser.error("--max-side must be positive")
    report = run_evaluation(args.route, meshes, args.output, component=args.component,
                            block_size=args.block_size, max_eval=args.max_eval, max_side=args.max_side,
                            split_file=args.split, revision=args.revision)
    print(json.dumps({"output": str(args.output.resolve()), "elapsed_s": report["total_elapsed_s"],
                      "meshes": {label: data["summary"] for label, data in report["meshes"].items()}}, indent=2))


if __name__ == "__main__":
    main()
