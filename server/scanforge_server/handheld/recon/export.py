"""Exported files of a reconstructed segment: GLB, PLY, STL and a thumbnail.

Frames: the reconstruction lives in the object frame (metres). ``T_display`` is a rigid
object -> display transform (centred, Z up; see ``display_transform``). PLY (metres) and STL
(millimetres, what slicers expect) are written in the display frame; the GLB carries the same
geometry in metres with glTF's Y up, i.e. display (x, y, z) -> glTF (x, z, -y). Nothing is
ever scaled except the STL's unit change.

The GLB is written by hand rather than with trimesh so the per-vertex support class can
travel as a custom attribute with 4-byte aligned elements, which the glTF specification
requires for vertex attributes. Every file is read back with trimesh before returning, and
the bounding boxes must agree across formats.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import cv2
import numpy as np

from .preview import look_at
from .render import MeshRenderer

SUPPORT_CLASSES = {0: "unobserved", 1: "silhouette-bounded", 2: "stereo-supported", 3: "depth-supported",
                   4: "prior-filled"}     # 4: placed by the generative shape prior (recon/prior.py), not measured
SUPPORT_PALETTE = np.array([[205, 60, 60], [235, 175, 45], [65, 125, 220], [60, 175, 95], [150, 90, 200]], np.uint8)
NEUTRAL = (128, 128, 128)
Z_UP_TO_Y_UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)


def display_transform(vertices, up=None) -> np.ndarray:
    """Rigid object -> display transform: ``up`` (object frame) to +Z by the smallest
    rotation, then the bounding box centred at the origin. No scaling."""
    V = np.asarray(vertices, float)
    R = np.eye(3)
    if up is not None:
        a = np.asarray(up, float)
        a = a / np.linalg.norm(a)
        z = np.array([0.0, 0.0, 1.0])
        axis, c = np.cross(a, z), float(a @ z)
        s = np.linalg.norm(axis)
        if s < 1e-12:
            R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])   # half turn about X
        else:
            k = axis / s
            Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            R = np.eye(3) + s * Kx + (1 - c) * Kx @ Kx
    P = V @ R.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -(P.min(0) + P.max(0)) / 2
    return T


def _normals(V, F):
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    out = np.stack([np.bincount(F.ravel(), np.repeat(n[:, c], 3), len(V)) for c in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)


def _write_glb(path: Path, V, F, rgb, support, extras: dict) -> None:
    """Minimal binary glTF 2.0: one mesh, one primitive, one buffer."""
    blob, views, accessors, attributes = bytearray(), [], [], {}

    def add(data: np.ndarray, *, component: int, kind: str, target: int, stride: int | None = None,
            normalized: bool = False, count: int, bounds: bool = False) -> int:
        while len(blob) % 4:
            blob.append(0)
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": data.nbytes, "target": target}
        if stride:
            view["byteStride"] = stride
        blob.extend(data.tobytes())
        views.append(view)
        acc = {"bufferView": len(views) - 1, "componentType": component, "count": count, "type": kind}
        if normalized:
            acc["normalized"] = True
        if bounds:
            acc["min"], acc["max"] = data.min(0).tolist(), data.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    n = len(V)
    attributes["POSITION"] = add(V.astype(np.float32), component=5126, kind="VEC3", target=34962,
                                 count=n, bounds=True)
    attributes["NORMAL"] = add(_normals(V, F).astype(np.float32), component=5126, kind="VEC3",
                               target=34962, count=n)
    rgba = np.full((n, 4), 255, np.uint8)
    rgba[:, :3] = rgb
    attributes["COLOR_0"] = add(rgba, component=5121, kind="VEC4", target=34962, normalized=True, count=n)
    if support is not None:
        padded = np.zeros((n, 4), np.uint8)           # one byte used per 4-byte aligned element
        padded[:, 0] = support
        attributes["_SUPPORT"] = add(padded, component=5121, kind="SCALAR", target=34962, stride=4, count=n)
    indices = add(F.astype(np.uint32).ravel(), component=5125, kind="SCALAR", target=34963, count=F.size)
    while len(blob) % 4:
        blob.append(0)
    gltf = {
        "asset": {"version": "2.0", "generator": "ScanForge recon export"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": path.stem}],
        "meshes": [{"name": path.stem, "extras": extras,
                    "primitives": [{"attributes": attributes, "indices": indices, "material": 0, "mode": 4}]}],
        # Unlit-looking matte material; doubleSided because open scans have holes.
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0,
                                                "roughnessFactor": 1.0}, "doubleSided": True}],
        "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accessors,
    }
    text = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(text), b"JSON") + text)
        fh.write(struct.pack("<I4s", len(blob), b"BIN\x00") + bytes(blob))


def _write_ply(path: Path, V, F, rgb, support, comments: list[str]) -> None:
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if support is not None:
        fields.append(("support", "u1"))
    vert = np.empty(len(V), fields)
    vert["x"], vert["y"], vert["z"] = V.T
    vert["red"], vert["green"], vert["blue"] = rgb.T
    if support is not None:
        vert["support"] = support
    face = np.empty(len(F), [("n", "u1"), ("i", "<i4", (3,))])
    face["n"], face["i"] = 3, F
    header = ["ply", "format binary_little_endian 1.0", *(f"comment {c}" for c in comments),
              f"element vertex {len(V)}", "property float x", "property float y", "property float z",
              "property uchar red", "property uchar green", "property uchar blue",
              *(["property uchar support"] if support is not None else []),
              f"element face {len(F)}", "property list uchar int vertex_indices", "end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(vert.tobytes())
        fh.write(face.tobytes())


def render_thumbnail(V, F, rgb, *, size: int = 640, direction=(1.0, -1.3, 0.8)) -> np.ndarray:
    """Shaded, coloured 3/4 view (BGR) of a Z-up mesh on white. Rendered at twice the size and
    reduced, which anti-aliases the silhouette."""
    big = 2 * size
    centre = (V.min(0) + V.max(0)) / 2
    radius = max(float(np.linalg.norm(V - centre, axis=1).max()), 1e-9)
    f = big * 1.6
    K = np.array([[f, 0, (big - 1) / 2], [0, f, (big - 1) / 2], [0, 0, 1]])
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    eye = centre + d * radius * f / (big * 0.45)
    T = look_at(eye, centre, (0.0, 0.0, 1.0))
    depth, ids = MeshRenderer(V, F).depth(K, T, (big, big), with_ids=True)
    image = np.full((big, big, 3), 255.0, np.float32)
    hit = depth > 0
    if hit.any():
        ys, xs = np.nonzero(hit)
        z = depth[hit].astype(float)
        cam = np.stack([(xs - K[0, 2]) / f * z, (ys - K[1, 2]) / f * z, z], 1)
        P = (cam - T[:3, 3]) @ T[:3, :3]                                     # back to the mesh frame
        face = F[ids[hit]]
        a, b, c = V[face[:, 0]], V[face[:, 1]], V[face[:, 2]]
        # Barycentric weights of the hit point in its triangle.
        v0, v1, v2 = b - a, c - a, P - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.where(np.abs(d00 * d11 - d01 ** 2) > 1e-30, d00 * d11 - d01 ** 2, 1e-30)
        wb = ((d11 * d20 - d01 * d21) / den).clip(0, 1)
        wc = ((d00 * d21 - d01 * d20) / den).clip(0, 1)
        wa = (1 - wb - wc).clip(0, 1)
        colour = (wa[:, None] * rgb[face[:, 0]] + wb[:, None] * rgb[face[:, 1]] + wc[:, None] * rgb[face[:, 2]])
        n = np.cross(v0, v1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
        view = (eye - P) / np.maximum(np.linalg.norm(eye - P, axis=1, keepdims=True), 1e-20)
        key = np.array([0.3, -0.4, 1.0]) / np.linalg.norm([0.3, -0.4, 1.0])
        light = 0.35 + 0.45 * np.abs((n * view).sum(1)) + 0.2 * np.abs(n @ key)
        image[ys, xs] = (colour * light[:, None])[:, ::-1]
    return cv2.resize(image.clip(0, 255).astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA)


def _file_record(path: Path) -> dict:
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _read_back(out: Path, name: str, n_vert: int, n_face: int, rgb, support) -> dict:
    """Load the written files with trimesh and compare units, axes, counts and attributes."""
    import trimesh

    scene = trimesh.load(out / f"{name}.glb", process=False)
    glb = next(iter(scene.geometry.values())) if isinstance(scene, trimesh.Scene) else scene
    ply = trimesh.load(out / f"{name}.ply", process=False)
    stl = trimesh.load(out / f"{name}.stl", process=False)
    box = {"glb": np.asarray(glb.vertices) @ Z_UP_TO_Y_UP,      # glTF Y-up -> display Z-up (inverse = transpose)
           "ply": np.asarray(ply.vertices), "stl": np.asarray(stl.vertices) / 1000.0}
    box = {k: np.stack([v.min(0), v.max(0)]) for k, v in box.items()}
    scale = max(float(np.abs(box["stl"]).max()), 1e-12)
    error = max(float(np.abs(box[k] - box["stl"]).max()) / scale for k in ("glb", "ply"))
    checks = {
        "bbox_m": box["stl"].tolist(),
        "bbox_relative_error": error,
        "glb_vertices": len(glb.vertices), "glb_faces": len(glb.faces),
        "ply_vertices": len(ply.vertices), "ply_faces": len(ply.faces), "stl_faces": len(stl.faces),
    }
    ok = (error <= 1e-6 and checks["glb_vertices"] == checks["ply_vertices"] == n_vert
          and checks["glb_faces"] == checks["ply_faces"] == checks["stl_faces"] == n_face)
    if ok:
        # trimesh files COLOR_0 under the material's visual when a material is present.
        glb_rgb = np.asarray(glb.visual.vertex_attributes["color"])[:, :3]
        checks["colors_roundtrip"] = bool(np.array_equal(glb_rgb, rgb)
                                          and np.array_equal(np.asarray(ply.visual.vertex_colors)[:, :3], rgb))
        ok = checks["colors_roundtrip"]
    if ok and support is not None:
        glb_support = np.asarray(glb.vertex_attributes.get("_SUPPORT", [])).reshape(-1)
        ply_support = np.asarray(ply.metadata["_ply_raw"]["vertex"]["data"]["support"]).reshape(-1)
        checks["support_roundtrip"] = bool(np.array_equal(glb_support, support)
                                           and np.array_equal(ply_support, support))
        ok = ok and checks["support_roundtrip"]
    checks["ok"] = bool(ok)
    if not ok:
        raise ValueError(f"Exported files do not read back consistently: {checks}")
    return checks


def write_model(out_dir, vertices, faces, *, colors=None, color_valid=None, support=None,
                T_display=None, name: str = "model") -> dict:
    """Write ``<name>.glb/.ply/.stl``, ``thumbnail.jpg`` and, with ``support``,
    ``<name>_support.glb``. ``vertices`` are object-frame metres; ``colors`` uint8 RGB [V, 3];
    vertices with ``color_valid`` False are written neutral grey; ``support`` uint8 classes
    (``SUPPORT_CLASSES``). Returns file sizes, SHA-256 and the read-back checks."""
    import trimesh

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    V0 = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64)
    T = np.eye(4) if T_display is None else np.asarray(T_display, float).reshape(4, 4)
    if not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6) or np.linalg.det(T[:3, :3]) < 0:
        raise ValueError("T_display must be a rigid transform")
    V = V0 @ T[:3, :3].T + T[:3, 3]                                          # display frame, Z up
    rgb = np.tile(np.asarray(NEUTRAL, np.uint8), (len(V), 1)) if colors is None else np.array(colors, np.uint8)
    if color_valid is not None:
        rgb[~np.asarray(color_valid, bool)] = NEUTRAL
    if support is not None:
        support = np.asarray(support, np.uint8)
        if support.shape != (len(V),) or support.max(initial=0) > 4:
            raise ValueError("support must hold one class 0..4 per vertex")

    extras = {"units": "m", "axes": "glTF Y-up; display frame Z-up mapped as (x, y, z) -> (x, z, -y)",
              "T_object_to_display": T.tolist(),
              "color_observed_fraction": None if color_valid is None else float(np.mean(color_valid))}
    if support is not None:
        extras["support_attribute"] = "_SUPPORT"
        extras["support_classes"] = {str(k): v for k, v in SUPPORT_CLASSES.items()}
        extras["support_fraction"] = {SUPPORT_CLASSES[k]: float(np.mean(support == k)) for k in SUPPORT_CLASSES}
    V_gltf = V @ Z_UP_TO_Y_UP.T
    _write_glb(out / f"{name}.glb", V_gltf, F, rgb, support, extras)
    names = [f"{name}.glb"]
    if support is not None:
        _write_glb(out / f"{name}_support.glb", V_gltf, F, SUPPORT_PALETTE[support], support,
                   {**extras, "colors": "support class palette " + json.dumps(
                       {SUPPORT_CLASSES[k]: SUPPORT_PALETTE[k].tolist() for k in SUPPORT_CLASSES})})
        names.append(f"{name}_support.glb")
    _write_ply(out / f"{name}.ply", V, F, rgb, support,
               ["units metres", "axes Z-up display frame", "support 0 unobserved 1 silhouette 2 stereo 3 depth"])
    trimesh.Trimesh(V * 1000.0, F, process=False).export(out / f"{name}.stl")
    cv2.imwrite(str(out / "thumbnail.jpg"), render_thumbnail(V, F, rgb), [cv2.IMWRITE_JPEG_QUALITY, 90])
    names += [f"{name}.ply", f"{name}.stl", "thumbnail.jpg"]
    return {"files": {n: _file_record(out / n) for n in names},
            "checks": _read_back(out, name, len(V), len(F), rgb, support),
            "T_display": T.tolist()}
