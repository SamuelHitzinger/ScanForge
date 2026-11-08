"""Deterministic CPU mesh contact sheet; no browser, window, or GPU required."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def render(mesh, size=384, label="", *, centre=None, radius=None, neutral_colour=None):
    import open3d as o3d
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if not len(faces):
        raise ValueError("Cannot render an empty mesh")
    centre = mesh.bounds.mean(axis=0) if centre is None else np.asarray(centre, float)
    radius = float(np.max(mesh.extents)) * .65 if radius is None else float(radius)
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)),
                        o3d.core.Tensor(faces.astype(np.uint32)))
    sheets = []
    a = (np.arange(size) + .5) / size * 2 - 1
    xx, yy = np.meshgrid(a, -a)
    for azimuth in (0, 90, 180, 270):
        az, el = np.radians([azimuth, 15])
        direction = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
        forward = -direction
        right = np.cross(forward, [0., 1., 0.]); right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        origins = centre + direction * radius * 3 + radius * (xx[..., None] * right + yy[..., None] * up)
        rays = np.concatenate([origins, np.broadcast_to(forward, origins.shape)], axis=-1).astype(np.float32)
        result = scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)
        valid = np.isfinite(result["t_hit"].numpy())
        tid = result["primitive_ids"].numpy()[valid].astype(int)
        uv = result["primitive_uvs"].numpy()[valid]
        weights = np.c_[1 - uv.sum(axis=1), uv]
        if neutral_colour is not None:
            colour = np.broadcast_to(np.asarray(neutral_colour, float), (len(tid), 3))
        elif mesh.visual.kind == "texture":
            tex_uv = (np.asarray(mesh.visual.uv)[faces[tid]] * weights[..., None]).sum(axis=1)
            image = np.asarray(mesh.visual.material.image.convert("RGB"))
            u = np.clip(np.rint(tex_uv[:, 0] * (image.shape[1] - 1)).astype(int), 0, image.shape[1] - 1)
            v = np.clip(np.rint((1 - tex_uv[:, 1]) * (image.shape[0] - 1)).astype(int), 0, image.shape[0] - 1)
            colour = image[v, u].astype(float)
        else:
            colour = (np.asarray(mesh.visual.vertex_colors)[faces[tid], :3] * weights[..., None]).sum(axis=1)
        normals = (np.asarray(mesh.vertex_normals)[faces[tid]] * weights[..., None]).sum(axis=1)
        normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-10)
        shade = .6 + .4 * np.abs(normals @ direction)
        canvas = np.full((size, size, 3), [235, 238, 242], np.uint8)
        canvas[valid] = np.clip(colour * shade[:, None], 0, 255).astype(np.uint8)
        tile = Image.fromarray(canvas)
        ImageDraw.Draw(tile).text((10, 10), f"{label}  {azimuth} deg", fill=(20, 25, 35))
        sheets.append(tile)
    sheet = Image.new("RGB", (size * 4, size))
    for i, tile in enumerate(sheets):
        sheet.paste(tile, (i * size, 0))
    return sheet


def main():
    import trimesh
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mesh", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--label", default="")
    p.add_argument("--size", type=int, default=384)
    args = p.parse_args()
    render(trimesh.load(args.mesh, force="mesh", process=False), args.size, args.label).save(args.output)


if __name__ == "__main__":
    main()
