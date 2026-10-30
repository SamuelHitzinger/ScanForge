"""Honest surface of the BundleSDF route (poses/surface_support.py): faces no OBJECT-labelled
depth supports are removed; texture (MTL, image, per-vertex UVs) is untouched."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scanforge_server.handheld.poses import surface_support as ss

K = np.array([[150., 0, 79.5], [0, 150., 59.5], [0, 0, 1]])


def plate_and_blob(folder: Path):
    """A finely tessellated plate at z=0.4 facing the camera (observed) plus a box beside it that
    no depth observes. Textured with per-vertex UVs, written by trimesh as OBJ/MTL/PNG."""
    import trimesh
    plate = trimesh.creation.box(extents=(.16, .12, .002))
    for _ in range(5):
        plate = plate.subdivide()
    plate.apply_translation((0, 0, .401))
    blob = trimesh.creation.box(extents=(.03, .03, .03))
    blob = blob.subdivide().subdivide()
    blob.apply_translation((0, .12, .45))
    mesh = trimesh.util.concatenate([plate, blob])
    uv = np.c_[(mesh.vertices[:, 0] + .1) * 3, (mesh.vertices[:, 1] + .2) * 2]
    texture = np.zeros((8, 8, 3), np.uint8)
    texture[:4] = (200, 30, 30)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(texture))
    folder.mkdir(parents=True, exist_ok=True)
    mesh.export(folder / "textured_mesh.obj")
    return len(plate.faces), len(blob.faces)


def plate_video(sequence: Path, ids=(0, 1)):
    """Depth (uint16 mm) + object mask of the plate's front face, identity camera poses."""
    v, u = np.indices((120, 160))
    x, y = (u - K[0, 2]) * .4 / K[0, 0], (v - K[1, 2]) * .4 / K[1, 1]
    plate = (np.abs(x) <= .08) & (np.abs(y) <= .06)
    for folder in ("depth", "masks"):
        (sequence / folder).mkdir(parents=True, exist_ok=True)
    for i in ids:
        Image.fromarray(np.where(plate, 400, 1500).astype(np.uint16)).save(sequence / f"depth/f_{i:06d}.png")
        Image.fromarray((plate * 255).astype(np.uint8)).save(sequence / f"masks/f_{i:06d}.png")
    return {i: np.eye(4) for i in ids}


def test_unobserved_surface_is_removed_and_texture_kept(tmp_path):
    import trimesh
    n_plate, n_blob = plate_and_blob(tmp_path / "mesh")
    poses = plate_video(tmp_path / "video/0")
    source = tmp_path / "mesh/textured_mesh.obj"
    report = ss.clip_unsupported(source, tmp_path / "mesh/textured_mesh_supported.obj", tmp_path / "video/0", poses, K)
    assert report["status"] == "applied" and report["file"] == "textured_mesh_supported.obj"
    # the blob goes; the plate's observed front stays (its back is 2 mm away: within tau); the
    # mask erosion (mixed edge depth) costs only a thin rim
    assert n_blob <= report["faces_removed"] <= n_blob + .06 * n_plate
    assert 0 < report["removed_area_fraction"] < .2
    before = trimesh.load(source, force="mesh", process=False)
    after = trimesh.load(tmp_path / "mesh/textured_mesh_supported.obj", force="mesh", process=False)
    assert after.visual.kind == "texture" and after.visual.material.image.size == (8, 8)
    assert after.vertices[:, 1].max() < .07                      # nothing of the blob (y >= .105)
    assert np.ptp(after.vertices[:, 0]) > .15 and np.ptp(after.vertices[:, 1]) > .11
    assert len(after.vertices) == report["vertices_kept"] < len(before.vertices)
    # per-vertex UVs travel with their vertices
    lookup = {tuple(np.round(v, 7)): uv for v, uv in zip(before.vertices, before.visual.uv)}
    for v, uv in zip(after.vertices[::50], after.visual.uv[::50]):
        np.testing.assert_allclose(uv, lookup[tuple(np.round(v, 7))], atol=1e-6)
    text = (tmp_path / "mesh/textured_mesh_supported.obj").read_text()
    assert "mtllib material.mtl" in text and "usemtl material_0" in text


def test_support_radius_scales_with_depth_and_needs_object_depth(tmp_path):
    poses = plate_video(tmp_path / "video/0", ids=(0,))
    points, depths = ss.observed_object_points(tmp_path / "video/0", poses, K)
    assert len(points) and np.allclose(points[:, 2], .4) and np.allclose(depths, .4)
    # only OBJECT pixels count: the 1.5 m background (outside the mask) adds nothing
    assert points[:, 2].max() < .41
    probe = np.array([[0, 0, .4 + .0065], [0, 0, .4 + .0075]])    # tau(0.4 m) = 3 + 4 = 7 mm
    supported, distance = ss.vertex_support(probe, points, depths)
    assert supported.tolist() == [True, False]
    far = ss.vertex_support(probe, points, depths, {"tau_per_m_mm": 20})[0]
    assert far.tolist() == [True, True]


def test_insufficient_support_writes_nothing(tmp_path):
    plate_and_blob(tmp_path / "mesh")
    poses = plate_video(tmp_path / "video/0")
    moved = {i: np.array([[1, 0, 0, .5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]]) for i in poses}
    report = ss.clip_unsupported(tmp_path / "mesh/textured_mesh.obj", tmp_path / "mesh/out.obj",
                                 tmp_path / "video/0", moved, K)
    assert report["status"] == "insufficient_support" and report["file"] is None
    assert not (tmp_path / "mesh/out.obj").exists()


def test_filter_obj_reindexes_every_index_form(tmp_path):
    src = tmp_path / "a.obj"
    src.write_text("mtllib m.mtl\no x\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nvt 1 1\n"
                   "vn 0 0 1\nusemtl m\nf 1/1/1 2/2/1 3/3/1\nf 2//1 4//1 3//1\nf -3/-3 -1/-1 -2/-2\nf 4 3 2\n")
    counts = ss.filter_obj(src, tmp_path / "b.obj", [False, True, True, False])
    assert counts == {"faces": 4, "faces_kept": 2, "vertices": 4, "vertices_kept": 3}
    out = (tmp_path / "b.obj").read_text().splitlines()
    assert out[:2] == ["mtllib m.mtl", "o x"] and "usemtl m" in out
    assert [l for l in out if l.startswith("v ")] == ["v 1 0 0", "v 0 1 0", "v 1 1 0"]
    assert [l for l in out if l.startswith("vt ")] == ["vt 1 0", "vt 0 1", "vt 1 1"]
    assert [l for l in out if l.startswith("f ")] == ["f 1//1 3//1 2//1", "f 1/1 3/3 2/2"]
    with pytest.raises(ValueError, match="face mask"):
        ss.filter_obj(src, tmp_path / "c.obj", [True])
