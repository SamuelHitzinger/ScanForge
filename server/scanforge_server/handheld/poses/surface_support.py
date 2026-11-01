"""Honest surface for the BundleSDF route: drop mesh surface no observed object depth supports.

The neural SDF closes every region it never saw as free space. Hands and other exclusions are
never free space (by design), so a static grip leaves the hand's visual hull on the object, and
unobserved sides are closed with guessed surface. This post-step keeps only faces whose vertices
lie within a depth-noise-scaled distance of OBJECT-labelled depth points back-projected with the
frames' poses (globally refined poses: they share the mesh's gauge). The texture is untouched:
the OBJ is filtered line by line (faces dropped, v/vt/vn re-indexed), so the MTL and image are
shared with the unclipped mesh, which stays published next to it.

Support radius per observed point at depth z (metres): tau = tau_base_mm + tau_per_m_mm * z
(default 3 mm + 10 mm/m, i.e. 6 mm at 0.3 m; device depth noise grows with range).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SUPPORT_DEFAULTS = {
    "tau_base_mm": 3.0, "tau_per_m_mm": 10.0,
    # Object mask erosion before back-projection: depth is upsampled from a coarser sensor grid,
    # so mask-edge pixels can carry the depth of what lies next to the object (hand, table).
    "erode_px": 5,
    "voxel_mm": 1.0,               # observed points are de-duplicated on this grid
    "near_m": 0.1, "far_m": 1.0,   # upstream's depth range (run_custom.py zfar)
    "min_kept_fraction": 0.25,     # below this the clip is not applied (pose/gauge mismatch?)
}


def observed_object_points(sequence: Path, poses: dict, K, params: dict | None = None,
                           rejected: dict | None = None):
    """OBJECT-labelled depth of ``sequence`` (the upstream video dir: depth/, masks/ as written by
    prepare_route_input) back-projected into the object frame with ``poses`` {frame id: T_CO}.
    ``rejected`` {frame id: (H, W) bool}: depth the refinement's consistency filter dropped; removed
    after the silhouette erosion, so the filter's own holes are not eroded further.
    Returns (points (N, 3) metres, depth z (N,) metres of each point's observation)."""
    p = {**SUPPORT_DEFAULTS, **(params or {})}
    K = np.asarray(K, float).reshape(3, 3)
    voxel = p["voxel_mm"] / 1000
    kernel = np.ones((int(p["erode_px"]),) * 2, np.uint8) if int(p["erode_px"]) > 1 else None
    points, depths = [np.zeros((0, 3))], [np.zeros(0)]
    for fid in sorted(poses):
        name = f"f_{int(fid):06d}.png"
        depth = cv2.imread(str(Path(sequence) / "depth" / name), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(Path(sequence) / "masks" / name), cv2.IMREAD_UNCHANGED)
        if depth is None or mask is None:
            raise ValueError(f"surface support: frame {fid} has no depth/mask in {sequence}")
        mask = (mask if mask.ndim == 2 else mask[..., 0]) > 0
        if kernel is not None:
            mask = cv2.erode(mask.astype(np.uint8), kernel) > 0
        drop = (rejected or {}).get(fid)
        if drop is not None:
            if drop.shape != mask.shape:
                raise ValueError(f"surface support: frame {fid} rejected-depth mask {drop.shape} != {mask.shape}")
            mask &= ~drop
        z = depth.astype(np.float64) / 1000
        v, u = np.nonzero(mask & (z >= p["near_m"]) & (z <= p["far_m"]))
        if len(u) == 0:
            continue
        z = z[v, u]
        cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=1)
        T = np.asarray(poses[fid], float).reshape(4, 4)
        obj = (cam - T[:3, 3]) @ T[:3, :3]
        keep = np.unique(np.floor(obj / voxel).astype(np.int64), axis=0, return_index=True)[1]
        points.append(obj[keep])
        depths.append(z[keep])
    points, depths = np.concatenate(points), np.concatenate(depths)
    if len(points):
        keep = np.unique(np.floor(points / voxel).astype(np.int64), axis=0, return_index=True)[1]
        points, depths = points[keep], depths[keep]
    return points, depths


def vertex_support(vertices, points, depths, params: dict | None = None):
    """(supported bool per vertex, distance in metres to the nearest observed point)."""
    from scipy.spatial import cKDTree
    p = {**SUPPORT_DEFAULTS, **(params or {})}
    vertices = np.asarray(vertices, float).reshape(-1, 3)
    if len(points) == 0:
        return np.zeros(len(vertices), bool), np.full(len(vertices), np.inf)
    dist, nearest = cKDTree(points).query(vertices)
    tau = (p["tau_base_mm"] + p["tau_per_m_mm"] * depths[nearest]) / 1000
    return dist <= tau, dist


def _index(token: str, count: int) -> int:
    i = int(token)
    if i == 0:
        raise ValueError("OBJ indices start at 1")
    return i - 1 if i > 0 else count + i


def read_obj_faces(path: Path):
    """Vertex positions and the position-index triples/polygons of an OBJ (texture-free view)."""
    vertices, faces = [], []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(x) for x in parts[1:4]])
        elif parts[0] == "f":
            faces.append([_index(t.split("/")[0], len(vertices)) for t in parts[1:]])
    return np.asarray(vertices, float).reshape(-1, 3), faces


def filter_obj(source: Path, destination: Path, keep_face) -> dict:
    """Write ``source`` without the faces where keep_face[i] is False; unreferenced v/vt/vn are
    dropped and indices rewritten; every other line (mtllib, usemtl, groups) is kept verbatim."""
    lines = Path(source).read_text(encoding="utf-8", errors="replace").splitlines()
    if sum(1 for line in lines if line.split()[:1] == ["f"]) != len(keep_face):
        raise ValueError("face mask does not match the OBJ")
    counts = {"v": 0, "vt": 0, "vn": 0}
    used = {"v": set(), "vt": set(), "vn": set()}
    faces = []      # (line number, [(v, vt, vn), ...]) of kept faces, absolute 0-based
    n_face = 0
    for number, line in enumerate(lines):
        parts = line.split()
        if not parts:
            continue
        if parts[0] in counts:
            counts[parts[0]] += 1
        elif parts[0] == "f":
            keep = bool(keep_face[n_face])
            n_face += 1
            if not keep:
                continue
            corners = []
            for token in parts[1:]:
                fields = token.split("/") + ["", ""]
                corner = tuple(_index(f, counts[k]) if f else None
                               for f, k in zip(fields[:3], ("v", "vt", "vn")))
                for k, i in zip(("v", "vt", "vn"), corner):
                    if i is not None:
                        used[k].add(i)
                corners.append(corner)
            faces.append((number, corners))
    remap = {k: {old: new for new, old in enumerate(sorted(used[k]))} for k in used}
    kept_faces = dict(faces)
    seen = {"v": 0, "vt": 0, "vn": 0}
    out = []
    for number, line in enumerate(lines):
        parts = line.split()
        if parts and parts[0] in seen:
            index = seen[parts[0]]
            seen[parts[0]] += 1
            if index in remap[parts[0]]:
                out.append(line)
            continue
        if parts and parts[0] == "f":
            if number in kept_faces:
                tokens = []
                for corner in kept_faces[number]:
                    fields = [str(remap[k][i] + 1) if i is not None else ""
                              for k, i in zip(("v", "vt", "vn"), corner)]
                    tokens.append("/".join(fields).rstrip("/") if not fields[2] else "/".join(fields))
                out.append("f " + " ".join(tokens))
            continue
        out.append(line)
    Path(destination).write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    return {"faces": n_face, "faces_kept": len(faces), "vertices": counts["v"], "vertices_kept": len(remap["v"])}


def _face_areas(vertices, faces):
    area = np.zeros(len(faces))
    for i, face in enumerate(faces):
        a = vertices[face[0]]
        for j in range(1, len(face) - 1):
            area[i] += .5 * np.linalg.norm(np.cross(vertices[face[j]] - a, vertices[face[j + 1]] - a))
    return area


def clip_unsupported(obj_path: Path, destination: Path, sequence: Path, poses: dict, K,
                     params: dict | None = None, rejected: dict | None = None, remove_faces=None,
                     max_carved_fraction: float = .6) -> dict:
    """Write the supported part of ``obj_path`` to ``destination`` (same MTL/texture names).

    A face is kept when at least two thirds of its vertices are supported. Returns the report
    block; status "applied", or "insufficient_support" (nothing written) when less than
    min_kept_fraction of the surface area would remain."""
    p = {**SUPPORT_DEFAULTS, **(params or {})}
    vertices, faces = read_obj_faces(obj_path)
    if not faces:
        raise ValueError("surface support: the mesh has no faces")
    points, depths = observed_object_points(sequence, poses, K, p, rejected)
    supported, distance = vertex_support(vertices, points, depths, p)
    keep = np.array([3 * int(supported[f].sum()) >= 2 * len(f) for f in faces])
    area = _face_areas(vertices, faces)
    carve = {"status": "not_requested"}
    if remove_faces is not None:  # silhouette_carve: surface the views saw through
        remove_faces = np.asarray(remove_faces, bool)
        if remove_faces.shape != keep.shape:
            raise ValueError("surface support: carve mask does not match the OBJ faces")
        whole = float(area.sum()) or 1.0
        carved = float(area[keep & remove_faces].sum())
        combined = keep & ~remove_faces
        carve = {"carved_fraction_of_product": round(carved / (float(area[keep].sum()) or 1.0), 4),
                 "carved_area_fraction": round(carved / whole, 4)}
        # Judged against the support-clipped product; a refused carve keeps that product (never
        # the unclipped mesh because of the carve).
        if carve["carved_fraction_of_product"] > max_carved_fraction:
            carve["status"] = "too_much"
        elif not combined.any() or float(area[combined].sum()) / whole < p["min_kept_fraction"]:
            carve["status"] = "below_support_guard"
        else:
            carve["status"], keep = "applied", combined
    total = float(area.sum()) or 1.0
    kept_area = float(area[keep].sum()) / total
    report = {"pose_source": "global_refinement", "frames": len(poses), "observed_points": int(len(points)),
              "depth_rejected_frames": sum(1 for fid in poses if fid in (rejected or {})),
              "params": p, "vertices": int(len(vertices)), "vertices_supported": int(supported.sum()),
              "faces": len(faces), "faces_removed": int((~keep).sum()),
              "removed_face_fraction": float((~keep).mean()), "removed_area_fraction": 1.0 - kept_area,
              "carve": carve,
              "vertex_distance_mm": {q: float(np.percentile(distance, v) * 1000) if np.isfinite(distance).all() else None
                                     for q, v in (("median", 50), ("p90", 90), ("p99", 99))}}
    if kept_area < p["min_kept_fraction"] or not keep.any():
        return {**report, "status": "insufficient_support", "file": None}
    report.update(filter_obj(obj_path, destination, keep))
    return {**report, "status": "applied", "file": Path(destination).name}
