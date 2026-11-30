"""A lassoed part of an object (docs/SCAN-MODES.md, milestone 3): the whole object's model cut to the lasso's viewing
cone from the camera of the frame it was drawn on. The part keeps its back and thickness (user answer 1)."""

import numpy as np
import pytest
import trimesh

from scanforge_server.handheld.recon import part as P
from scanforge_server.handheld.recon.errors import NotReconstructable
from scanforge_server.handheld.recon.preview import look_at

SIZE = (320, 240)
K = np.array([[300.0, 0, 159.5], [0, 300.0, 119.5], [0, 0, 1]])


def box():
    mesh = trimesh.creation.box(extents=[0.12, 0.06, 0.04])     # x long, y deep, z up
    mesh = mesh.subdivide().subdivide().subdivide()
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def front_camera():
    """Looking at the box from -y (its 12 x 4 cm face), 30 cm away."""
    return look_at(np.array([0.0, -0.3, 0.0]), np.zeros(3), np.array([0, 0, 1.0]))


def project(points, T):
    cam = points @ T[:3, :3].T + T[:3, 3]
    uv = cam @ K.T
    return uv[:, :2] / uv[:, 2:]


def outline(points_xyz, T, frame_id=3):
    return {"id": "s2", "frame_id": frame_id, "working_size": list(SIZE), "polygon_px": project(points_xyz, T).tolist()}


def test_a_lasso_round_the_right_half_keeps_that_half_through_its_whole_depth():
    V, F = box()
    T = front_camera()
    # The lasso on the image round x in [0.01, 0.07] of the front face (wider than the box in z): the right part.
    lasso = np.array([[0.01, -0.03, -0.04], [0.07, -0.03, -0.04], [0.07, -0.03, 0.04], [0.01, -0.03, 0.04]])
    classes = np.full(len(V), 2, np.uint8)
    v, f, a, report = P.cut(V, F, classes, [outline(lasso, T)], {3: T}, lambda size: K)
    assert len(f) and (a == 2).all() and report["faces"] == len(f)
    # Inside the cone: from the camera at y = -0.3 the cone widens with depth, so the cut is not at a constant x.
    # At the front face (y = -0.03) it is at x = 0.01, at the back face (y = 0.03) at 0.01 * 0.33 / 0.27.
    front, back = np.abs(v[:, 1] + 0.03) < 1e-9, np.abs(v[:, 1] - 0.03) < 1e-9
    assert front.any() and back.any()                                   # the back is kept (user answer 1)
    assert v[front, 0].min() == pytest.approx(0.01, abs=1e-9)
    assert v[back, 0].min() == pytest.approx(0.01 * 0.33 / 0.27, abs=1e-9)
    assert v[:, 0].max() == pytest.approx(0.06, abs=1e-9)               # to the box's end
    # Open at the cut (no cap): the part is not closed, and every boundary edge lies on the cut.
    mesh = trimesh.Trimesh(v, f, process=False)
    assert not mesh.is_watertight
    edges = np.sort(mesh.edges, axis=1)
    border = np.unique(edges[trimesh.grouping.group_rows(edges, require_count=1)])
    cam_x = (v[border] @ T[:3, :3].T + T[:3, 3])
    u = cam_x[:, 0] / cam_x[:, 2] * K[0, 0] + K[0, 2]
    assert np.allclose(u, project(lasso[:1], T)[0, 0], atol=1e-6)


def test_a_concave_lasso_is_followed_exactly():
    V, F = box()
    T = front_camera()
    # An L: the right end at full height plus a low strip along the bottom to the middle.
    L = np.array([[-0.0, -0.03, -0.03], [0.07, -0.03, -0.03], [0.07, -0.03, 0.03], [0.04, -0.03, 0.03],
                  [0.04, -0.03, -0.005], [-0.0, -0.03, -0.005]])
    v, f, _, _ = P.cut(V, F, np.zeros(len(V)), [outline(L, T)], {3: T}, lambda size: K)
    front = np.abs(v[:, 1] + 0.03) < 1e-9
    upper_left = front & (v[:, 0] < 0.039) & (v[:, 2] > -0.004)
    assert not upper_left.any()                                         # the notch of the L is not part of it
    assert (front & (v[:, 0] < 0.039) & (v[:, 2] < -0.006)).any()       # the strip is


def test_two_lassos_are_a_union_and_a_missing_frame_is_refused():
    V, F = box()
    T = front_camera()
    left = np.array([[-0.07, -0.03, -0.04], [-0.03, -0.03, -0.04], [-0.03, -0.03, 0.04], [-0.07, -0.03, 0.04]])
    right = left * np.array([-1, 1, 1])
    v, f, _, report = P.cut(V, F, np.zeros(len(V)), [outline(left, T), outline(right, T)], {3: T}, lambda size: K)
    front = np.abs(v[:, 1] + 0.03) < 1e-9
    assert (v[front, 0] < -0.029).any() and (v[front, 0] > 0.029).any() and not (np.abs(v[front, 0]) < 0.029).any()
    assert len(report["outlines"]) == 2
    with pytest.raises(NotReconstructable, match="could not be placed"):
        P.cut(V, F, np.zeros(len(V)), [outline(left, T, frame_id=9)], {3: T}, lambda size: K)
    beside = left + np.array([0.0, 0, 0.2])
    with pytest.raises(NotReconstructable, match="No part"):
        P.cut(V, F, np.zeros(len(V)), [outline(beside, T)], {3: T}, lambda size: K)


def test_ear_clipping():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert len(P.triangulate(square)) == 2 and len(P.triangulate(square[::-1])) == 2
    L = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], float)
    tris = P.triangulate(L)
    area = sum(abs((t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[1, 1] - t[0, 1]) * (t[2, 0] - t[0, 0])) / 2 for t in tris)
    assert len(tris) == 4 and area == pytest.approx(3.0)


class MaskObs:
    """Two frames: the object's mask on the drawing frame (not posed) and on a posed frame, moved and scaled."""

    def __init__(self, scale=1.1, shift=(12, -5), t=(1.0, 2.0)):
        from types import SimpleNamespace
        self.frames = [SimpleNamespace(id=3, t=t[0]), SimpleNamespace(id=20, t=t[1])]
        self.masks = {3: np.zeros((240, 320), np.uint8), 20: np.zeros((240, 320), np.uint8)}
        self.masks[3][100:160, 120:200] = 1
        h, w = int(60 * scale), int(80 * scale)
        y0, x0 = int(130 + shift[1] - h / 2), int(160 + shift[0] - w / 2)
        self.masks[20][y0:y0 + h, x0:x0 + w] = 1

    def labels(self, fid, size=None):
        return self.masks[fid]


def test_a_lasso_on_an_unposed_frame_moves_with_the_object_to_the_nearest_posed_frame():
    obs = MaskObs()
    outline = {"id": "p1", "frame_id": 3, "working_size": [320, 240],
               "polygon_px": [[160, 100], [200, 100], [200, 160], [160, 160]]}
    moved = P.transfer(outline, obs, {20: np.eye(4)})
    assert moved["frame_id"] == 20 and moved["transfer"]["mask_iou"] > 0.9
    corner = np.asarray(moved["polygon_px"])[0]
    assert corner == pytest.approx([160 + 12 + 1.1 * 0, 130 - 5 + 1.1 * (100 - 130)], abs=1.5)
    assert P.transfer(outline, obs, {3: np.eye(4), 20: np.eye(4)})["transfer"] is None     # posed: unchanged
    obs.masks[20][:] = 0
    obs.masks[20][10:40, 10:200] = 1                                                    # a different shape
    with pytest.raises(NotReconstructable, match="could not be carried"):
        P.transfer(outline, obs, {20: np.eye(4)})
