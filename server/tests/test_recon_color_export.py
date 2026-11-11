"""Vertex colouring and model export of the reconstruction stage, on small analytic scenes.

Images are rendered from the mesh itself (flat colour per cube side, no shading), so the
true colour of every interior vertex is known exactly.
"""

from __future__ import annotations

import json
import struct

import cv2
import numpy as np
import pytest
import trimesh

from scanforge_server.handheld.recon.color import ColorConfig, vertex_colors
from scanforge_server.handheld.recon.export import Z_UP_TO_Y_UP, display_transform, write_model
from scanforge_server.handheld.recon.preview import look_at
from scanforge_server.handheld.recon.render import MeshRenderer

HALF, N = 0.05, 12
SIZE = (320, 240)
K = np.array([[400.0, 0, 159.5], [0, 400.0, 119.5], [0, 0, 1]])
BACKGROUND = (90, 90, 90)
# +X, -X, +Y, -Y, +Z, -Z (RGB); +Y is real black, -Z is never seen
SIDE_RGB = np.array([[200, 40, 40], [40, 170, 60], [0, 0, 0], [50, 70, 210], [220, 200, 40], [200, 40, 200]],
                    np.uint8)


def grid_cube():
    """Cube whose six sides are separate N x N grids (vertices not shared across sides), so a
    vertex has one side and one true colour. Returns vertices, faces, side per vertex/face."""
    V, F, vside, fside = [], [], [], []
    s = np.linspace(-HALF, HALF, N + 1)
    for side, (axis, sign) in enumerate([(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]):
        a, b = [i for i in range(3) if i != axis]
        A, B = np.meshgrid(s, s, indexing="ij")
        P = np.zeros(((N + 1) ** 2, 3))
        P[:, axis], P[:, a], P[:, b] = sign * HALF, A.ravel(), B.ravel()
        idx = np.arange((N + 1) ** 2).reshape(N + 1, N + 1) + sum(len(v) for v in V)
        q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        normal = np.zeros(3)
        normal[axis] = sign
        allP = np.concatenate(V + [P]) if V else P
        e = np.cross(allP[tri[:, 1]] - allP[tri[:, 0]], allP[tri[:, 2]] - allP[tri[:, 0]])
        tri = np.where((e @ normal < 0)[:, None], tri[:, ::-1], tri)
        V.append(P)
        F.append(tri)
        vside.append(np.full(len(P), side))
        fside.append(np.full(len(tri), side))
    return np.concatenate(V), np.concatenate(F), np.concatenate(vside), np.concatenate(fside)


def ring_poses(count=8, elevation=30.0, distance=0.35):
    poses = {}
    for i in range(count):
        az = np.radians(360.0 * i / count)
        el = np.radians(elevation)
        eye = distance * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        poses[i] = look_at(eye, np.zeros(3))
    return poses


def project(T, X):
    x = (np.asarray(X, float) @ T[:3, :3].T + T[:3, 3]) @ K.T
    return x[..., :2] / x[..., 2:]


class FakeObs:
    """The two Observations methods the colouring uses."""

    def __init__(self, images, labels):
        self.images, self.label_maps = images, labels

    def image(self, frame_id):
        return self.images[frame_id].copy(), K.copy()

    def labels(self, frame_id, size):
        assert tuple(size) == SIZE
        return self.label_maps[frame_id]


def render_views(V, F, fside, poses, face_rgb=None):
    renderer = MeshRenderer(V, F)
    face_rgb = SIDE_RGB[fside] if face_rgb is None else face_rgb
    images, labels = {}, {}
    for fid, T in poses.items():
        depth, ids = renderer.depth(K, T, SIZE, with_ids=True)
        hit = depth > 0
        rgb = np.empty((SIZE[1], SIZE[0], 3), np.uint8)
        rgb[:] = BACKGROUND
        rgb[hit] = face_rgb[ids[hit]]
        images[fid] = np.ascontiguousarray(rgb[..., ::-1])
        labels[fid] = hit.astype(np.uint8)
    return images, labels


@pytest.fixture(scope="module")
def scene():
    V, F, vside, fside = grid_cube()
    poses = ring_poses()
    images, labels = render_views(V, F, fside, poses)
    in_plane = np.abs(V).copy()
    in_plane[np.arange(len(V)), vside // 2] = 0
    interior = in_plane.max(1) <= HALF - 1.5 * (2 * HALF / N)
    return {"V": V, "F": F, "side": vside, "poses": poses, "images": images, "labels": labels,
            "interior": interior}


def run(scene, images=None, labels=None, **config):
    obs = FakeObs(images or scene["images"], labels or scene["labels"])
    return vertex_colors(obs, scene["V"], scene["F"], scene["poses"], config=ColorConfig(**config))


def test_visible_sides_get_true_colour_and_black_stays_valid(scene):
    result = run(scene)
    side, interior = scene["side"], scene["interior"]
    seen = side != 5
    check = seen & interior
    assert result["valid"][check].all()
    assert np.abs(result["rgb"][check].astype(int) - SIDE_RGB[side[check]]).max() <= 2
    black = check & (side == 2)
    assert black.sum() > 50 and result["valid"][black].all() and result["rgb"][black].max() <= 2
    # The bottom faces every camera's back: unobserved, flagged, neutral grey.
    assert not result["valid"][side == 5].any()
    assert (result["rgb"][side == 5] == 128).all() and (result["views"][side == 5] == 0).all()
    assert result["stats"]["unobserved_fraction"] >= 1 / 6
    assert result["rgb"].dtype == np.uint8 and result["rgb"].shape == (len(scene["V"]), 3)


def test_highlight_in_one_view_does_not_leak(scene):
    images = dict(scene["images"])
    image = images[0].copy()
    centre = project(scene["poses"][0], [HALF, 0.0, 0.0])
    cv2.circle(image, tuple(int(round(c)) for c in centre), 14, (255, 255, 255), -1)
    images[0] = image
    uv = project(scene["poses"][0], scene["V"])
    lit = (scene["side"] == 0) & scene["interior"] & (np.linalg.norm(uv - centre, axis=1) < 12)
    assert lit.sum() >= 5
    naive = run(scene, images=images, trim=0.0)
    assert np.abs(naive["rgb"][lit].astype(int) - SIDE_RGB[0]).max() > 20     # the test can fail
    robust = run(scene, images=images)
    assert robust["valid"][lit].all()
    assert np.abs(robust["rgb"][lit].astype(int) - SIDE_RGB[0]).max() <= 2


def test_occluder_pixels_never_contribute(scene):
    images, labels = dict(scene["images"]), dict(scene["labels"])
    image, label = images[0].copy(), labels[0].copy()
    u, v = project(scene["poses"][0], [HALF, 0.01, 0.0]).round().astype(int)
    box = (u - 15, v - 25, u + 15, v + 25)
    cv2.rectangle(image, box[:2], box[2:], (150, 180, 230), -1)          # skin-coloured hand (BGR)
    cv2.rectangle(label, box[:2], box[2:], 2, -1)
    images[0], labels[0] = image, label
    clean, occluded = run(scene), run(scene, images=images, labels=labels)
    uv = project(scene["poses"][0], scene["V"])
    deep = ((scene["side"] == 0) & scene["interior"] & (uv[:, 0] > box[0] + 3) & (uv[:, 0] < box[2] - 3)
            & (uv[:, 1] > box[1] + 3) & (uv[:, 1] < box[3] - 3))
    assert deep.sum() >= 5
    assert (occluded["views"][deep] == clean["views"][deep] - 1).all()
    assert np.abs(occluded["rgb"][deep].astype(int) - SIDE_RGB[0]).max() <= 2
    skin = np.array([230, 180, 150])
    assert np.abs(occluded["rgb"].astype(int) - skin).sum(1).min() > 60


def test_only_the_first_surface_along_a_ray_is_coloured():
    """A plate floating above a ground plate: the hidden part of the ground gets no colour
    from the plate's pixels even though those pixels carry the segment label."""
    def plate(half, z, n):
        s = np.linspace(-half, half, n + 1)
        X, Y = np.meshgrid(s, s, indexing="ij")
        P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)
        idx = np.arange(P.shape[0]).reshape(n + 1, n + 1)
        q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        return P, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])          # counter-clockwise from +Z

    Pg, Fg = plate(0.05, 0.0, 20)
    Pt, Ft = plate(0.015, 0.03, 6)
    V = np.concatenate([Pg, Pt])
    F = np.concatenate([Fg, Ft + len(Pg)])
    face_rgb = np.where((np.arange(len(F)) < len(Fg))[:, None], [[50, 70, 210]], [[200, 40, 40]]).astype(np.uint8)
    poses = {0: look_at([0, 0, 0.3], [0, 0, 0], up=(0, 1, 0))}
    images, labels = render_views(V, F, None, poses, face_rgb=face_rgb)
    result = vertex_colors(FakeObs(images, labels), V, F, poses)
    ground = np.arange(len(V)) < len(Pg)
    r = np.abs(V[:, :2]).max(1)
    hidden = ground & (r < 0.015 * 0.3 / 0.27 - 0.001)
    open_ground = ground & (r > 0.022) & (r < 0.045)
    top = ~ground & (r < 0.012)
    assert hidden.sum() >= 4 and not result["valid"][hidden].any()
    assert result["valid"][open_ground].all()
    assert np.abs(result["rgb"][open_ground].astype(int) - [50, 70, 210]).max() <= 2
    assert np.abs(result["rgb"][top].astype(int) - [200, 40, 40]).max() <= 2


def test_display_transform_is_rigid_centred_and_up_to_z():
    rng = np.random.default_rng(3)
    V = rng.normal(size=(200, 3)) * [0.03, 0.05, 0.02] + [0.4, -0.2, 0.7]
    for up in (None, [0.2, 0.9, -0.3], [0, 0, -1], [0, 0, 1]):
        T = display_transform(V, up=up)
        R = T[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(R), 1)
        if up is not None:
            assert np.allclose(R @ (np.asarray(up) / np.linalg.norm(up)), [0, 0, 1], atol=1e-12)
        P = V @ R.T + T[:3, 3]
        assert np.allclose(P.min(0) + P.max(0), 0, atol=1e-12)
        assert np.isclose(np.linalg.norm(P[0] - P[1]), np.linalg.norm(V[0] - V[1]))


def _glb_json(path):
    data = path.read_bytes()
    length, kind = struct.unpack_from("<I4s", data, 12)
    assert data[:4] == b"glTF" and kind == b"JSON"
    return json.loads(data[20:20 + length])


def test_export_units_axes_colours_and_support_round_trip(tmp_path, scene):
    V = scene["V"] * [1.0, 1.4, 0.6] + [0.2, -0.1, 0.5]                  # off-centre box, not a cube
    F, side = scene["F"], scene["side"]
    colours = SIDE_RGB[side]
    valid = side != 5
    support = (side % 4).astype(np.uint8)
    up = np.array([0.0, 1.0, 0.0])                                        # the object's +Y is "up"
    T = display_transform(V, up=up)
    report = write_model(tmp_path, V, F, colors=colours, color_valid=valid, support=support, T_display=T)
    D = V @ T[:3, :3].T + T[:3, 3]
    assert report["checks"]["ok"] and report["checks"]["colors_roundtrip"] and report["checks"]["bbox_relative_error"] <= 1e-6
    assert set(report["files"]) == {"model.glb", "model_support.glb", "model.ply", "model.stl", "thumbnail.jpg"}
    assert all(len(r["sha256"]) == 64 and r["bytes"] > 0 for r in report["files"].values())

    glb = next(iter(trimesh.load(tmp_path / "model.glb", process=False).geometry.values()))
    assert np.allclose(glb.vertices, D @ Z_UP_TO_Y_UP.T, atol=1e-6)
    # glTF Y-up: the object's up direction is +Y, and sizes are metres.
    assert np.allclose(np.ptp(glb.vertices, axis=0)[1], np.ptp(V @ up), atol=1e-6)
    expected = np.where(valid[:, None], colours, 128)
    assert np.array_equal(np.asarray(glb.visual.vertex_attributes["color"])[:, :3], expected)
    assert np.array_equal(np.asarray(glb.vertex_attributes["_SUPPORT"]).reshape(-1), support)
    extras = _glb_json(tmp_path / "model.glb")["meshes"][0]["extras"]
    assert extras["units"] == "m" and extras["support_classes"]["3"] == "depth-supported"
    attrs = _glb_json(tmp_path / "model.glb")["meshes"][0]["primitives"][0]["attributes"]
    assert "_SUPPORT" in attrs and "COLOR_0" in attrs

    ply = trimesh.load(tmp_path / "model.ply", process=False)
    assert np.allclose(ply.vertices, D, atol=1e-6)                       # Z-up display frame, metres
    assert np.array_equal(np.asarray(ply.visual.vertex_colors)[:, :3], expected)
    assert np.array_equal(ply.metadata["_ply_raw"]["vertex"]["data"]["support"].reshape(-1), support)
    stl = trimesh.load(tmp_path / "model.stl", process=False)
    assert np.allclose(stl.bounds / 1000.0, [D.min(0), D.max(0)], atol=1e-7)   # millimetres, Z up
    assert np.isclose(stl.bounds[1, 2] - stl.bounds[0, 2], 1000 * np.ptp(V @ up), atol=1e-3)

    thumb = cv2.imread(str(tmp_path / "thumbnail.jpg"))
    assert thumb.shape == (640, 640, 3)
    assert (thumb[:10, :10] > 245).all() and (thumb.reshape(-1, 3).min(1) < 200).mean() > 0.05


def test_export_rejects_scaling_transform(tmp_path, scene):
    with pytest.raises(ValueError):
        write_model(tmp_path, scene["V"], scene["F"], T_display=np.diag([2.0, 2.0, 2.0, 1.0]))
