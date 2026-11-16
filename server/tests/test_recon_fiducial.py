"""The fiducial board provider (recon/fiducial.py) against boards rendered at known poses.

A board pose fixes a homography between the printed board and the image. The tests draw the
board image through that homography (``render``: ``cv2.warpPerspective`` at three times the
resolution, averaged down, then blurred and given noise), so every corner's true image
position and the true pose are known exactly. The pixel convention of the renderer does not
rest on OpenCV: ``analytic`` draws the same view with numpy alone, by sampling the board's
module grid at sub-pixel centres, and the two must agree.

CPU only. The accuracy bounds asserted here are about three times the values measured on
2026-11-12, which the comments give.
"""

import hashlib
import importlib.util
import json
import re
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scanforge_server.handheld import synthetic
from scanforge_server.handheld.recon import fiducial as F
from scanforge_server.handheld.recon.reference import ReferenceTrack
from scanforge_server.tools import Cancelled

SIZE = (1920, 1440)
K = np.array([[1415.0, 0, 961.0], [0, 1415.0, 724.0], [0, 0, 1]])
SPEC = F.DEFAULT_BOARD
WIDTH, HEIGHT = SPEC.size_m
CENTRE = np.array([WIDTH / 2, HEIGHT / 2, 0.0])
PAPER, INK, TABLE = 235.0, 25.0, 120.0
SHEET = 0.015                                     # white paper round the board, metres

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "recon" / "make_board.py"
_spec = importlib.util.spec_from_file_location("recon_make_board", SCRIPT)
make_board = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_board)


# ------------------------------------------------------------------ scene
def look_at(distance, tilt_deg, azimuth_deg=0.0, roll_deg=0.0, target=CENTRE) -> np.ndarray:
    """T_CB of a camera ``distance`` from ``target`` on the board, ``tilt_deg`` off the board's
    normal towards ``azimuth_deg``, looking at the target."""
    tilt, azimuth, roll = np.radians([tilt_deg, azimuth_deg, roll_deg])
    centre = np.asarray(target, float) + distance * np.array([np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth),
                                                               np.cos(tilt)])
    z = (np.asarray(target, float) - centre) / distance
    x = np.cross(z, [0.0, 0.0, 1.0] if tilt_deg > 1 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    x, y = np.cos(roll) * x + np.sin(roll) * y, -np.sin(roll) * x + np.cos(roll) * y
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z])
    T[:3, 3] = -T[:3, :3] @ centre
    return T


def project(T, points, K=K) -> np.ndarray:
    cam = points @ T[:3, :3].T + T[:3, 3]
    return cam[:, :2] / cam[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def errors(T, truth) -> tuple[float, float]:
    """(rotation error in degrees, position error of the board's centre in the camera frame in mm)."""
    R = T[:3, :3] @ truth[:3, :3].T
    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    return float(angle), float(1000 * np.linalg.norm((T - truth)[:3] @ np.append(CENTRE, 1.0)))


def motion_kernel(length: float, angle_deg: float) -> np.ndarray:
    """A line of ``length`` pixels: what a point becomes when the image moves during the exposure."""
    n = (int(np.ceil(length)) | 1) + 2
    kernel = np.zeros((n, n), np.float32)
    direction = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
    for s in np.linspace(-length / 2, length / 2, 8 * n):
        x, y = n // 2 + s * direction
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        for dx, dy, weight in ((0, 0, (1 - x + x0) * (1 - y + y0)), (1, 0, (x - x0) * (1 - y + y0)),
                               (0, 1, (1 - x + x0) * (y - y0)), (1, 1, (x - x0) * (y - y0))):
            kernel[y0 + dy, x0 + dx] += weight
    return kernel / kernel.sum()


def box_mask(T, box, K=K, size=SIZE) -> np.ndarray:
    """Pixels of a box (centre x, centre y, half side, height; metres) standing on the board."""
    cx, cy, half, height = box
    corners = np.array([[cx + sx * half, cy + sy * half, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, height)])
    mask = np.zeros(size[::-1], np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(project(T, corners, K)).astype(np.int32)), 1)
    return mask > 0


def render(T, *, K=K, size=SIZE, blur=0.8, noise=2.0, motion=0.0, motion_deg=30.0, box=None, cover=None, visible=None,
           shift=(0.0, 0.0), seed=0, oversample=3) -> np.ndarray:
    """BGR image of the board on a white sheet on a grey table, seen at pose ``T`` (T_CB).

    ``box`` puts a textured box on the board (see ``box_mask``); ``cover`` paints a textured image
    rectangle (u0, v0, u1, v1); ``visible`` (x0, y0, x1, y1 in metres) prints only that part of the
    board; ``shift`` moves the whole picture by that many pixels (a deliberate convention error)."""
    rng = np.random.default_rng(seed)
    width, height = size
    plane = K @ T[:3, [0, 1, 3]]                                 # board (x, y, 1) -> pixel centres
    q = plane @ [WIDTH / 2, HEIGHT / 2, 1.0]
    jacobian = (plane[:2, :2] * q[2] - np.outer(q[:2], plane[2, :2])) / q[2] ** 2
    # Texture resolution: one texel per oversampled pixel in the direction the view squeezes most.
    scale = float(np.clip(oversample * np.linalg.svd(jacobian, compute_uv=False)[-1], 2000.0, 24000.0))
    texture = F.board_image(SPEC, scale * 0.0254).astype(np.float32)
    if visible is not None:
        x0, y0, x1, y1 = visible
        keep = np.zeros(texture.shape, bool)
        keep[int(round((HEIGHT - y1) * scale)):int(round((HEIGHT - y0) * scale)), int(round(x0 * scale)):int(round(x1 * scale))] = True
        texture = np.where(keep, texture, 255.0)
    texture = INK + texture * (PAPER - INK) / 255.0
    m = int(round(SHEET * scale))
    texture = cv2.copyMakeBorder(texture, m, m, m, m, cv2.BORDER_CONSTANT, value=PAPER)
    # Texel centre (c, r) is the board point ((c + 0.5 - m) / scale, HEIGHT - (r + 0.5 - m) / scale);
    # oversampled pixel centre s belongs to the image coordinate (s + 0.5) / oversample - 0.5.
    texel = np.array([[1 / scale, 0, (0.5 - m) / scale], [0, -1 / scale, HEIGHT + (m - 0.5) / scale], [0, 0, 1]])
    fine = np.array([[oversample, 0, (oversample - 1) / 2 + oversample * shift[0]],
                     [0, oversample, (oversample - 1) / 2 + oversample * shift[1]], [0, 0, 1.0]])
    image = cv2.warpPerspective(texture, fine @ plane @ texel, (width * oversample, height * oversample), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=TABLE)
    image = image.reshape(height, oversample, width, oversample).mean(axis=(1, 3))
    clutter = np.clip(cv2.GaussianBlur(rng.uniform(40, 220, (height, width)).astype(np.float32), (0, 0), 3) * 3 - 260, 20, 240)
    if box is not None:
        image = np.where(box_mask(T, box, K, size), clutter, image)
    if cover is not None:
        u0, v0, u1, v1 = cover
        image[v0:v1, u0:u1] = clutter[v0:v1, u0:u1]
    if motion > 0:
        image = cv2.filter2D(image.astype(np.float32), -1, motion_kernel(motion, motion_deg), borderType=cv2.BORDER_REPLICATE)
    if blur > 0:
        image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), blur)
    image = image + rng.normal(0, noise, image.shape)
    return cv2.cvtColor(np.clip(np.rint(image), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def analytic(T, K, size, oversample=4) -> np.ndarray:
    """The view of ``render`` without blur and noise, by numpy alone: every sub-pixel centre is
    carried back to the board and reads the module it falls on. Pixel (column, row) has its
    centre at the integer coordinates (column, row): that is the convention under test."""
    width, height = size
    ink = F.modules(SPEC)
    back = np.linalg.inv(K @ T[:3, [0, 1, 3]])
    offsets = (np.arange(oversample) + 0.5) / oversample - 0.5
    u, v = np.meshgrid((np.arange(width)[:, None] + offsets).ravel(), (np.arange(height)[:, None] + offsets).ravel())
    w = back[2, 0] * u + back[2, 1] * v + back[2, 2]
    x = (back[0, 0] * u + back[0, 1] * v + back[0, 2]) / w
    y = (back[1, 0] * u + back[1, 1] * v + back[1, 2]) / w
    module = SPEC.square_m / SPEC.modules_per_square
    column, row = np.floor(x / module).astype(int), np.floor((HEIGHT - y) / module).astype(int)
    on_board = (column >= 0) & (column < ink.shape[1]) & (row >= 0) & (row < ink.shape[0])
    value = np.where((x > -SHEET) & (x < WIDTH + SHEET) & (y > -SHEET) & (y < HEIGHT + SHEET), PAPER, TABLE)
    value[on_board] = np.where(ink[row[on_board], column[on_board]], INK, PAPER)
    return value.reshape(height, oversample, width, oversample).mean(axis=(1, 3))


class FakeObs:
    """The two things ``track`` asks of a dataset: an image with its K, and a label map."""

    def __init__(self, images: dict, labels: dict | None = None, K=K):
        self.images, self.label_maps, self.K = images, labels or {}, K

    def image(self, frame_id, prefer="working"):
        return self.images[frame_id], self.K

    def labels(self, frame_id, size=None):
        image = self.images[frame_id]
        labels = self.label_maps.get(frame_id, np.zeros(image.shape[:2], np.uint8))
        assert size is None or tuple(size) == labels.shape[1::-1]
        return labels


def gyro(poses: dict, noise_deg=0.2, seed=0) -> dict:
    """Camera -> gyro reference rotations of a phone that looks at a board standing still in the
    room: ``rotation @ R_CB`` is one fixed rotation, up to the sensor's noise."""
    rng = np.random.default_rng(seed)
    held = Rotation.from_euler("xyz", [20, -35, 70], degrees=True).as_matrix()
    return {i: held @ T[:3, :3].T @ Rotation.from_rotvec(np.radians(noise_deg) * rng.normal(size=3)).as_matrix()
            for i, T in poses.items()}


# ------------------------------------------------------------------ the board and its print
def test_spec_is_checked_and_the_layout_is_the_printed_one():
    assert (SPEC.squares_x, SPEC.squares_y, SPEC.square_m, SPEC.marker_m, SPEC.dictionary) == (9, 12, 0.02, 0.015, "DICT_4X4_100")
    assert SPEC.size_m == pytest.approx((0.18, 0.24))
    with pytest.raises(ValueError, match="marker_m must be 6/8"):
        F.BoardSpec(9, 12, 0.02, 0.014, "DICT_4X4_100")
    with pytest.raises(ValueError, match="too few markers"):
        F.BoardSpec(9, 12, 0.02, 0.015, "DICT_4X4_50")
    ink = F.modules(SPEC)
    assert ink.shape == (12 * 8, 9 * 8)
    # The printed pattern is OpenCV's ChArUco layout of this version. A print made today must stay
    # readable: if another OpenCV lays the board out differently, this fails instead of the poses.
    squares = ink.reshape(12, 8, 9, 8).mean(axis=(1, 3))
    assert (squares[::2, ::2] == 1).all() and (squares[1::2, 1::2] == 1).all()          # black squares, top-left first
    assert ((squares[::2, 1::2] > 0.3) & (squares[::2, 1::2] < 0.8)).all()               # white squares carry a marker
    points = F.corner_points(SPEC)
    assert len(points) == 8 * 11 and (points[:, 2] == 0).all()
    assert points[0] == pytest.approx([0.02, 0.22, 0.0], abs=1e-7) and points[-1] == pytest.approx([0.16, 0.02, 0.0], abs=1e-7)
    # Corner 0 touches markers 0 and 4 (top row of the page): the frame is tied to the marker ids.
    printed, touching = F._layout(SPEC)
    assert sorted(touching[0]) == [0, 4]
    assert printed[0].mean(axis=0) == pytest.approx([0.03, 0.23], abs=1e-7)


def test_board_image_has_exact_physical_scale():
    ink = F.modules(SPEC)
    module_mm = 1000 * SPEC.square_m / SPEC.modules_per_square
    whole = F.board_image(SPEC, 4 * 25.4 / module_mm)                       # four pixels per module
    assert whole.dtype == np.uint8 and whole.shape == (ink.shape[0] * 4, ink.shape[1] * 4)
    assert (whole == np.kron(np.where(ink, 0, 255), np.ones((4, 4))).astype(np.uint8)).all()
    for dpi in (72.0, 150.0, 300.0, 431.7):
        image = F.board_image(SPEC, dpi)
        scale = dpi / 25.4                                                  # pixels per mm
        assert image.shape == (int(np.ceil(240 * scale - 1e-9)), int(np.ceil(180 * scale - 1e-9)))
        # Area sampling keeps lengths: the ink along every module row and column, in mm.
        row_ink = (255.0 - image).sum(axis=1) / 255.0 / scale
        assert row_ink.sum() / scale == pytest.approx(ink.sum() * module_mm ** 2, rel=2e-3)
        # An edge between two modules lies where the grey values say it does, to 1 % of a pixel.
        top_row = (255.0 - image[int(2 * scale)]) / 255.0                   # through the first row of squares
        first_square = top_row[:int(30 * scale)].sum() / scale
        assert first_square == pytest.approx(20.0, abs=0.01 / scale + 0.02)


def parse_pdf(path):
    data = path.read_bytes()
    box = [float(v) for v in re.search(rb"/MediaBox \[([^\]]+)\]", data).group(1).split()]
    length = int(re.search(rb"/Length (\d+)", data).group(1))
    start = data.index(b"stream\n") + 7
    lines = data[start:start + length].decode("latin-1").split("\n")
    paths, current = [], []
    for line in lines[1:]:
        if line.endswith(" re"):
            current.append([float(v) for v in line.split()[:4]])
        elif line == "f":
            paths.append(np.array(current))
            current = []
    offsets = [int(row[:10]) for row in re.findall(rb"(\d{10} \d{5} n) ", data)]
    assert all(data[offset:].startswith(b"%d 0 obj" % (k + 1)) for k, offset in enumerate(offsets)) and len(offsets) == 5
    assert int(data[data.rindex(b"startxref") + 9:data.rindex(b"%%EOF")]) == data.index(b"xref\n")
    return box, lines[0].split(), paths, [line for line in lines if line.startswith("BT")]


def test_make_board_writes_an_exact_a4_page(tmp_path, capsys):
    assert make_board.main([str(tmp_path), "--px-per-mm", "8"]) == 0
    assert "print at 100 % (no scaling)" in capsys.readouterr().out
    pdf, png = sorted(tmp_path.iterdir())
    assert (pdf.name, png.name) == ("board_9x12_20mm_DICT_4X4_100.pdf", "board_9x12_20mm_DICT_4X4_100.png")

    box, unit, paths, texts = parse_pdf(pdf)
    to_mm = 25.4 / 72
    assert box[:2] == [0, 0] and np.array(box[2:]) * to_mm == pytest.approx([210.0, 297.0], abs=1e-4)      # A4 to 0.1 um
    assert unit[0] == unit[3] and float(unit[0]) == pytest.approx(72 / 25.4, rel=1e-9) and unit[1:3] == ["0", "0"]
    assert len(paths) == 2
    board, check = paths
    # The board: its rectangles tile exactly the black modules, at true size, at the stated place.
    left, bottom = board[:, 0].min(), board[:, 1].min()
    assert (left, bottom) == pytest.approx((15.0, 297.0 - 15.0 - 240.0), abs=1e-9)
    assert (board[:, 0] + board[:, 2]).max() - left == pytest.approx(180.0, abs=1e-9)
    assert (board[:, 1] + board[:, 3]).max() - bottom == pytest.approx(240.0, abs=1e-9)
    cells = (board - [left, bottom, 0, 0]) / 2.5
    assert np.abs(cells - np.rint(cells)).max() < 1e-9                       # every edge on the 2.5 mm module grid
    ink = F.modules(SPEC)
    drawn = np.zeros(ink.shape, int)
    for column, up, columns, rows in np.rint(cells).astype(int):
        drawn[ink.shape[0] - up - rows:ink.shape[0] - up, column:column + columns] += 1
    assert (drawn == ink).all()                                              # every black module once, no white one
    # The check line: 100 mm between the outer edges of its end ticks.
    assert (check[:, 0] + check[:, 2]).max() - check[:, 0].min() == pytest.approx(100.0, abs=1e-9)
    assert check[:, 1].min() > 10 and (check[:, 1] + check[:, 3]).max() < bottom
    assert len(texts) == 2 and r"print at 100 % \(no scaling\)" in texts[0] and "9 x 12 squares of 20 mm" in texts[1]
    assert all(float(text.split()[5]) >= 10.0 for text in texts)             # baselines clear of the page edge

    from PIL import Image
    with Image.open(png) as stored:
        assert stored.size == (210 * 8, 297 * 8) and stored.info["dpi"] == pytest.approx((203.2, 203.2), abs=0.01)
    page = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    assert (page[15 * 8:(15 + 240) * 8, 15 * 8:(15 + 180) * 8] == F.board_image(SPEC, 203.2)).all()
    bar = np.flatnonzero(page[(15 + 240 + 7) * 8] == 0)
    assert bar[0] == 15 * 8 and bar[-1] + 1 - bar[0] == 100 * 8
    with pytest.raises(ValueError, match="does not fit"):
        make_board.layout(F.BoardSpec(10, 12, 0.02, 0.015, "DICT_4X4_100"))             # 200 mm wide: 5 mm margins


# ------------------------------------------------------------------ one image
def test_renderer_agrees_with_numpy_only_rendering():
    """The convention anchor: the warp renderer equals the numpy-only one, and not when it is half
    a pixel off (measured 0.36 against 5.1 grey levels of mean difference)."""
    size, K_small = (640, 480), np.array([[470.0, 0, 319.3], [0, 470.0, 240.2], [0, 0, 1]])
    T = look_at(0.3, 40, 30, 10)
    truth = analytic(T, K_small, size)
    same = render(T, K=K_small, size=size, blur=0, noise=0, oversample=4)[:, :, 0].astype(float)
    off = render(T, K=K_small, size=size, blur=0, noise=0, oversample=4, shift=(0.5, 0.5))[:, :, 0].astype(float)
    assert np.abs(truth - same).mean() < 1.0
    assert np.abs(truth - off).mean() > 3.0


def test_points_use_integer_pixel_centres():
    """Corners of a board drawn by numpy alone are found where the pose projects them; the same
    board drawn half a pixel off is found half a pixel off, and the pose says so too."""
    size, K_small = (960, 720), np.array([[707.5, 0, 480.2], [0, 707.5, 361.7], [0, 0, 1]])
    T = look_at(0.3, 35, 200, -8)
    image = cv2.GaussianBlur(analytic(T, K_small, size), (0, 0), 0.8)
    seen = F.detect(cv2.cvtColor(np.rint(image).astype(np.uint8), cv2.COLOR_GRAY2BGR), K_small, SPEC)
    truth = project(T, F.corner_points(SPEC)[seen.ids], K_small)
    assert seen.corners >= 60
    assert np.abs((seen.points - truth).mean(axis=0)).max() < 0.02              # measured 0.001 px
    assert np.sqrt(((seen.points - truth) ** 2).sum(axis=1).mean()) < 0.08      # measured 0.03 px rms
    assert errors(seen.T_CB, T)[0] < 0.02

    moved = F.detect(render(T, K=K_small, size=size, noise=0, shift=(0.5, 0.5)), K_small, SPEC)
    offset = (moved.points - project(T, F.corner_points(SPEC)[moved.ids], K_small)).mean(axis=0)
    assert offset == pytest.approx([0.5, 0.5], abs=0.03)
    # Half a pixel is 0.5 / 707.5 of the distance: about 0.2 mm sideways at 0.3 m.
    assert 0.2 < errors(moved.T_CB, T)[1] < 0.4


@pytest.mark.parametrize("distance", [0.2, 0.3, 0.4])
def test_pose_against_truth(distance):
    """Whole board in view (as far as the image holds it), mild blur and noise. Measured over these
    views: rotation at most 0.007 deg, board centre at most 0.023 mm, corners 0.02-0.13 px rms
    against truth, 70 to 88 of the 88 corners (69 to 80 at 0.2 m, where the board exceeds the image)."""
    for tilt, azimuth, roll in ((0, 0, 20), (20, 100, -10), (45, 200, 5), (60, 290, 0), (70, 30, 12)):
        T = look_at(distance, tilt, azimuth, roll)
        seen = F.detect(render(T, seed=tilt), K)
        assert seen is not None and seen.spec == SPEC and seen.corners == len(seen.ids) == len(seen.points)
        assert seen.corners >= (40 if distance > 0.2 else 20)
        rotation, position = errors(seen.T_CB, T)
        assert rotation < 0.04 and position < 0.1, (distance, tilt, rotation, position)
        assert seen.rms_px < 0.2
        residual = seen.points - project(T, F.corner_points(SPEC)[seen.ids])
        assert np.sqrt((residual ** 2).sum(axis=1).mean()) < 0.2
        assert seen.T_CB[:3, 2] @ seen.T_CB[:3, 3] < 0                      # the printed side faces the camera


def test_object_on_the_board_and_ignore_mask():
    """An 80 mm box stands on the middle of the board. Its pixels are ignored; the corners round
    it still give the pose (measured 0.001 deg, 0.001 mm with 35 corners)."""
    box = (WIDTH / 2, HEIGHT / 2, 0.04, 0.08)
    T = look_at(0.3, 50, 140, 5, target=[WIDTH / 2, HEIGHT / 2, 0.04])
    image, mask = render(T, box=box, seed=3), box_mask(T, box)
    seen = F.detect(image, K, ignore=mask)
    assert 25 <= seen.corners < 88
    assert errors(seen.T_CB, T)[0] < 0.03 and errors(seen.T_CB, T)[1] < 0.1
    near = cv2.dilate(mask.astype(np.uint8), np.ones((2 * F.WINDOW_PX[1] + 1,) * 2, np.uint8)) > 0
    u, v = np.rint(seen.points).astype(int).T
    assert not near[v, u].any()
    # Without the mask the markers under the box are simply not found; the pose is the same.
    unmasked = F.detect(image, K)
    assert unmasked.corners >= seen.corners and errors(unmasked.T_CB, T)[0] < 0.03
    # A mask that hides the whole image leaves no board.
    assert F.detect(image, K, ignore=np.ones(mask.shape, bool)) is None


def test_too_few_corners_give_no_pose():
    T = look_at(0.3, 30, 60, 0)
    assert F.detect(np.full((1440, 1920, 3), 128, np.uint8), K) is None                         # no board at all
    # One marker and its square: no chessboard corner lies between two markers.
    assert F.detect(render(T, visible=(0.02, 0.20, 0.04, 0.22)), K) is None
    # A strip two squares wide shows one line of corners: any number of them leaves the tilt open.
    assert F.detect(render(T, visible=(0.0, 0.10, 0.18, 0.14)), K) is None
    # Three squares wide: two lines of corners, a pose.
    strip = F.detect(render(T, visible=(0.0, 0.10, 0.18, 0.16)), K)
    assert strip is not None and 12 <= strip.corners <= 16 and errors(strip.T_CB, T)[0] < 0.1       # measured 15, 0.02 deg


def test_heavy_occlusion():
    """Most of the image covered by something else: what is left of the board still gives a pose,
    with the corner count to judge it by; ``track`` drops it below ``min_corners``."""
    T = look_at(0.3, 30, 60, 0)
    image = render(T, cover=(0, 0, 1920, 1000), seed=4)
    seen = F.detect(image, K)
    assert seen is not None and 4 <= seen.corners <= 30
    assert errors(seen.T_CB, T)[0] < 0.2                                     # measured 0.05 deg, 0.08 mm with 8 corners
    hidden = F.detect(render(T, cover=(0, 0, 1920, 1300), seed=4), K)
    assert hidden is None or hidden.corners < 12


@pytest.mark.parametrize("blur, rotation_deg, position_mm", [(3, 0.05, 0.1), (6, 0.1, 0.2), (10, 0.3, 0.6)])
def test_motion_blur(blur, rotation_deg, position_mm):
    """A straight blur of 3, 6 and 10 px at 0.3 m, 45 deg off the normal. Measured: rotation 0.001,
    0.001 and 0.005 deg, centre 0.001, 0.001 and 0.002 mm, corners 86, 86 and 44 of 88. At 15 px
    no marker is read any more and there is no pose (see test_motion_blur_limit)."""
    T = look_at(0.3, 45, 250, 4)
    seen = F.detect(render(T, motion=blur, motion_deg=70, seed=blur), K)
    assert seen is not None and seen.corners >= 30
    rotation, position = errors(seen.T_CB, T)
    assert rotation < rotation_deg and position < position_mm


def test_motion_blur_limit():
    """Where it ends, same view: 11 and 12 px still give 24 to 45 corners and a pose good to 0.02 deg,
    13 px 12 to 26 corners, at 14 and 15 px markers are read only here and there. What is then
    returned can be a pose of a handful of corners that fits nothing (measured: 5 corners, 50 px
    rms); ``detect`` reports it as it is, and the corner and rms limits of ``track`` drop it."""
    T = look_at(0.3, 45, 250, 4)
    assert F.detect(render(T, motion=15, motion_deg=70, seed=15), K) is None
    for blur, direction in ((14, 135), (15, 0), (15, 135)):
        seen = F.detect(render(T, motion=blur, motion_deg=direction, seed=blur), K)
        assert seen is None or seen.corners < 12 or seen.rms_px > 1.0


# ------------------------------------------------------------------ planar ambiguity
def far_patch(seed, tilt=4.0, distance=0.9):
    """A view in which the two planar solutions both fit: 80 mm of board, 0.9 m away, nearly
    frontal. (pose, noisy image points, their board points)"""
    rng = np.random.default_rng(seed)
    points = F.corner_points(SPEC).reshape(11, 8, 3)[4:7, 2:5].reshape(-1, 3)
    T = look_at(distance, tilt, rng.uniform(0, 360), rng.uniform(-20, 20), target=points.mean(axis=0))
    return T, project(T, points) + rng.normal(0, 0.15, (len(points), 2)), points


def test_planar_solutions_and_when_rms_cannot_decide():
    """Close and oblique there is one solution (the second refinement ends in the first). Small,
    far and frontal there are two, and the smaller rms is the wrong one in a good part of them
    (17 of these 60), which is why ``detect`` hands both on."""
    T = look_at(0.3, 40, 20, 0)
    points = F.corner_points(SPEC)
    near = F.planar_poses(points, project(T, points), K)
    assert len(near) == 1 or near[1][1] > 20 * max(near[0][1], 1e-3)
    assert errors(near[0][0], T)[0] < 1e-4 and near[0][1] < 1e-6
    wrong = flagged = 0
    for seed in range(60):
        T, image_points, points = far_patch(seed)
        poses = F.planar_poses(points, image_points, K)
        assert len(poses) == 2 and poses[0][1] <= poses[1][1]
        better = min(poses, key=lambda pose: errors(pose[0], T)[0])
        assert errors(better[0], T)[0] < 6.0                                 # one of the two is the pose (to the patch's noise)
        wrong += better is not poses[0]
        flagged += poses[1][1] < F.AMBIGUOUS_RMS_RATIO * poses[0][1]
        assert better is poses[0] or poses[1][1] < F.AMBIGUOUS_RMS_RATIO * poses[0][1]      # never wrong and unflagged
    assert wrong >= 10 and flagged >= 55


def simulated(T, points, noise=0.15, seed=0):
    """A ``Detection`` from noisy image points, without an image."""
    rng = np.random.default_rng(seed)
    image_points = project(T, points) + rng.normal(0, noise, (len(points), 2))
    poses = F.planar_poses(points, image_points, K)
    other = poses[1] if len(poses) > 1 and poses[1][1] < F.AMBIGUOUS_RMS_RATIO * poses[0][1] else (None, None)
    return F.Detection(SPEC, np.arange(len(points)), image_points, poses[0][0], poses[0][1], len(points), 4, *other)


def ambiguous_sequence():
    """A camera that moves a degree or two per frame round a board that is seen whole in every
    third frame (one solution) and as a small far patch in the others (two)."""
    whole = F.corner_points(SPEC)
    patch = whole.reshape(11, 8, 3)[4:7, 2:5].reshape(-1, 3)
    truth, found = {}, {}
    for k in range(30):
        full = k % 3 == 0
        truth[k] = look_at(0.3 if full else 0.9, 5.0, 3.0 * k, 0.0, target=patch.mean(axis=0))
        found[k] = simulated(truth[k], whole if full else patch, seed=k)
    return truth, found


def test_ambiguous_frames_are_decided_by_their_neighbours():
    truth, found = ambiguous_sequence()
    ambiguous = [k for k, seen in found.items() if seen.alt_T_CB is not None]
    misled = [k for k in ambiguous if errors(found[k].T_CB, truth[k])[0] > errors(found[k].alt_T_CB, truth[k])[0]]
    assert len(ambiguous) >= 15 and len(misled) >= 3                       # rms alone would keep these wrong poses
    assert all(found[k].alt_T_CB is None for k in range(0, 30, 3))

    for rotations, by in ((gyro(truth), "gyro"), ({}, "continuity")):
        poses, records = F._resolve(found, rotations)
        assert [r["frame"] for r in records] == ambiguous
        resolved = [r["frame"] for r in records if r["resolved"]]
        assert all(r["by"] == by for r in records)
        assert len(resolved) >= len(ambiguous) - 2 and set(poses) == set(range(0, 30, 3)) | set(resolved)
        assert all(errors(poses[k], truth[k])[0] < 4.0 for k in poses)       # the far patch itself is good to a few deg
        assert all(k in poses and poses[k] is found[k].alt_T_CB for k in misled if k in resolved)
        assert any(r["chosen"] == "higher_rms" for r in records) and any(r["chosen"] == "lower_rms" for r in records)
        assert all(r["other_deg"] >= 2 * r["chosen_deg"] for r in records if r["resolved"])


def test_gyro_is_not_used_when_the_board_moves_against_it():
    """The same sequence with a gyro that tells another story (the board is turned in the hand):
    the decided frames show it, and the ambiguous ones are settled by continuity instead."""
    truth, found = ambiguous_sequence()
    turning = {k: Rotation.from_euler("z", 9.0 * k, degrees=True).as_matrix() @ R for k, R in gyro(truth).items()}
    anchors = {k: found[k].T_CB for k in range(0, 30, 3)}
    assert F.board_static(anchors, gyro(truth))["static"] and F.board_static(anchors, gyro(truth))["p90_deg"] < 1.0
    assert not F.board_static(anchors, turning)["static"] and F.board_static(anchors, turning)["median_deg"] > 20
    assert F.board_static({k: anchors[k] for k in (0, 3, 6)}, turning) is None           # too few frames to say
    poses, records = F._resolve(found, turning)
    assert all(r["by"] == "continuity" for r in records)
    assert all(errors(poses[k], truth[k])[0] < 4.0 for k in poses)


def test_an_ambiguous_frame_without_a_near_neighbour_gets_no_pose():
    """Continuity cannot bridge a camera that turned more than the two solutions differ; the gyro can."""
    whole = F.corner_points(SPEC)
    truth = {k: look_at(0.3, 45, 40.0 * k, 0) for k in range(10)}
    found = {k: simulated(truth[k], whole, seed=k) for k in truth}
    for seed in range(60):                                                  # a far patch with two solutions
        T, image_points, points = far_patch(seed)
        poses = F.planar_poses(points, image_points, K)
        if poses[1][1] < F.AMBIGUOUS_RMS_RATIO * poses[0][1]:
            break
    truth[4.5] = T
    found[4.5] = F.Detection(SPEC, np.arange(len(points)), image_points, poses[0][0], poses[0][1], len(points), 4, *poses[1])
    poses, records = F._resolve(found, {})
    assert 4.5 not in poses and records == [{**records[0], "frame": 4.5, "by": "continuity", "resolved": False}]
    poses, records = F._resolve(found, gyro(truth))
    assert records[0]["by"] == "gyro" and records[0]["resolved"] and errors(poses[4.5], truth[4.5])[0] < 4.0
    # Nothing decided at all: nothing to go by.
    poses, records = F._resolve({4.5: found[4.5]}, gyro(truth))
    assert poses == {} and records == [{"frame": 4.5, "by": None, "resolved": False}]


# ------------------------------------------------------------------ a track
@pytest.fixture(scope="module")
def orbit():
    """Twelve views round an 80 mm box on the board (labelled focus), 0.3 m away, plus one in which
    only a far, small part of the board is printed (id 12, two planar solutions) and one of the
    bare table (id 13)."""
    box = (WIDTH / 2, HEIGHT / 2, 0.04, 0.08)
    truth = {k: look_at(0.3, 50, 30.0 * k, 4.0, target=[WIDTH / 2, HEIGHT / 2, 0.04]) for k in range(12)}
    images = {k: render(T, box=box, seed=k) for k, T in truth.items()}
    labels = {k: box_mask(T, box).astype(np.uint8) for k, T in truth.items()}
    truth[12] = look_at(1.1, 4, 85, 5, target=[0.08, 0.12, 0.0])
    images[12] = render(truth[12], visible=(0.02, 0.06, 0.14, 0.18), noise=5.0, seed=0)
    images[13] = np.full((1440, 1920, 3), 120, np.uint8)
    return truth, FakeObs(images, labels)


def test_track_returns_the_reference_track(orbit):
    truth, obs = orbit
    ticks = []
    track = F.track(obs, range(14), rotations=gyro(truth), progress=lambda fraction, text: ticks.append((fraction, text)))
    assert isinstance(track, ReferenceTrack) and track.source == "board" and track.metric is True
    assert sorted(track.poses) == list(range(13))
    assert [round(f, 4) for f, _ in ticks] == [round((n + 1) / 14, 4) for n in range(14)] and "board" in ticks[0][1]
    for k in range(12):
        seen = F.detect(obs.image(k)[0], K, ignore=obs.labels(k) == 1)
        assert (track.poses[k] == seen.T_CB).all()                           # T_CR is T_CB
        assert errors(track.poses[k], truth[k])[0] < 0.03 and errors(track.poses[k], truth[k])[1] < 0.1
        assert track.quality[k] == {"rms_px": seen.rms_px, "points": seen.corners, "markers": seen.markers, "decided_by": "rms"}
    assert errors(track.poses[12], truth[12])[0] < 3.0 and track.quality[12]["decided_by"] == "gyro"
    centre = track.centres()[0]
    assert np.linalg.norm(centre - [WIDTH / 2, HEIGHT / 2, 0.04]) == pytest.approx(0.3, abs=2e-4)   # metres, board frame

    stats = track.stats
    assert stats["spec"] == {"squares_x": 9, "squares_y": 12, "square_m": 0.02, "marker_m": 0.015, "dictionary": "DICT_4X4_100"}
    assert stats["frames"] == {"tried": 14, "detected": 13, "kept": 13}
    assert stats["dropped"] == {"no_board": 1, "few_corners": 0, "rms": 0, "ambiguous": 0}
    assert stats["limits"] == {"min_corners": 12, "max_rms_px": 1.0, "min_frames": 10, "ignore_labels": [1, 2]}
    assert 0 < stats["rms_px"]["median"] <= stats["rms_px"]["p90"] <= stats["rms_px"]["max"] < 0.3
    assert stats["corners"]["min"] >= 12 and stats["corners"]["median"] >= 30
    assert stats["ambiguous"]["frames"] == 1 and stats["ambiguous"]["by_gyro"] == 1 and stats["ambiguous"]["unresolved"] == 0
    assert stats["ambiguous"]["detail"][0]["frame"] == 12
    assert stats["static"]["static"] and stats["static"]["frames"] == 13 and stats["static"]["p90_deg"] < 3.0
    assert stats["gyro"]["step_deg"]["median"] < 1.0
    assert stats["seconds"] > 0
    assert json.loads(json.dumps(stats))["frames"]["kept"] == 13             # goes into a report as it is


def test_track_without_gyro_and_with_a_board_that_moves(orbit):
    truth, obs = orbit
    # No attitude: the far frame cannot be tied to its neighbours (they look from 50 deg) and is dropped.
    track = F.track(obs, range(14))
    assert sorted(track.poses) == list(range(12))
    assert track.stats["static"] is None and track.stats["gyro"] is None
    assert track.stats["dropped"]["ambiguous"] == 1 and track.stats["ambiguous"]["detail"][0]["resolved"] is False
    # A phone that did not turn while the board's pose went round: not static, and said so.
    still = {k: np.eye(3) for k in range(14)}
    track = F.track(obs, range(14), rotations=still)
    assert track.stats["static"]["static"] is False and track.stats["static"]["median_deg"] > 30
    assert sorted(track.poses) == list(range(12)) and track.stats["ambiguous"]["by_gyro"] == 0


def test_track_limits_and_too_few_frames(orbit):
    truth, obs = orbit
    assert F.track(obs, range(9)) is None                                    # nine poses, ten asked for
    assert sorted(F.track(obs, range(9), min_frames=9).poses) == list(range(9))
    assert F.track(obs, range(12), min_corners=80) is None                   # the box hides too much for 80 corners
    assert F.track(obs, range(12), max_rms_px=0.001) is None
    assert F.track(obs, [0, 1, 2, 13], min_frames=0, min_corners=200) is None       # no pose at all is never a track
    # Labels: with the focus label not ignored the same frames still give poses (the box hides its markers).
    plain = F.track(obs, range(12), ignore_labels=())
    assert sorted(plain.poses) == list(range(12)) and plain.stats["limits"]["ignore_labels"] == []


def test_track_can_be_cancelled(orbit):
    truth, obs = orbit
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        F.track(obs, range(12), cancel=cancel)
    cancel, done = threading.Event(), []

    def progress(fraction, text):
        done.append(fraction)
        if len(done) == 3:
            cancel.set()

    with pytest.raises(Cancelled):
        F.track(obs, range(12), cancel=cancel, progress=progress)
    assert len(done) == 3                                                    # checked before every frame


# ------------------------------------------------------------------ the board in the synthetic generator
def raw_digest(raw: Path) -> str:
    digest = hashlib.sha256()
    for folder in ("rgb", "labels", "depth"):
        for path in sorted((raw / folder).iterdir()):
            data = np.load(path) if path.suffix == ".npy" else cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            digest.update(np.ascontiguousarray(data).tobytes())
    digest.update((raw / "poses.json").read_bytes())
    digest.update((raw / "meta.json").read_bytes())
    return digest.hexdigest()


@pytest.mark.parametrize("scenario, expected", [
    ("camera_orbit", "89c947b3d8210642335b0167b328d74984e28d10200e23f2b4b602bcc1bbb85d"),
    ("turntable_hand", "5c60c33b901d6dbf9474491cd2e3deaa79ef7d26b40f7856cbb323929b3bd7b2"),
    ("setdown", "f1416656a02058a7b40f89724ae7e3bdac94b899299c556c7a7770801f4ddc5f")])
def test_synthetic_scenes_without_board_are_unchanged(tmp_path, scenario, expected):
    """Pixels, labels, depth, poses and meta of a scene without the board, hashed. The expected
    values were taken from the generator as it was before the board option existed (2026-11-12,
    this machine's numpy); they pin the default output, not a property worth having by itself."""
    spec = synthetic.SceneSpec(scenario=scenario, fps=5.0, settle_s=0.2, upright_s=0.2, scan_s=0.6, rgb_size=(160, 120),
                               depth_size=(32, 24))
    assert spec.board is False
    raw = synthetic.render_raw(tmp_path / "raw", spec)
    assert raw_digest(raw) == expected and not (raw / "board.json").exists()


def test_synthetic_board_is_where_its_ground_truth_says(tmp_path):
    """The ray caster draws the board from its own geometry (rays through pixel centres, the module
    grid looked up in board coordinates), so this checks the board frame and the pixel convention
    end to end against a second, independent renderer. Measured: 23 to 44 corners per view at
    640 x 480, at most 0.022 deg and 0.05 mm."""
    spec = synthetic.SceneSpec(scenario="camera_orbit", fps=2.0, settle_s=0.5, upright_s=0.0, scan_s=2.0, rgb_size=(640, 480),
                               hfov_deg=40.0, distance_m=0.4, board=True)
    raw = synthetic.render_raw(tmp_path / "raw", spec)
    truth = json.loads((raw / "board.json").read_text(encoding="utf-8"))
    assert F.BoardSpec(**truth["spec"]) == SPEC
    T_WB = np.array(truth["T_WB"]).reshape(4, 4)
    assert T_WB[:3, 2] == pytest.approx([0, 0, 1]) and T_WB @ np.append(CENTRE, 1) == pytest.approx([0, 0, 0.0002, 1])
    K_scene = np.array(json.loads((raw / "meta.json").read_text(encoding="utf-8"))["K"]).reshape(3, 3)
    frames = json.loads((raw / "poses.json").read_text(encoding="utf-8"))["frames"]
    assert len(frames) == 5
    for frame in frames:
        T_CB = np.linalg.inv(np.array(frame["T_WC"]).reshape(4, 4)) @ T_WB
        image = cv2.imread(str(raw / "rgb" / f"f_{frame['id']:06d}.png"))
        labels = cv2.imread(str(raw / "labels" / f"f_{frame['id']:06d}.png"), cv2.IMREAD_GRAYSCALE)
        seen = F.detect(image, K_scene, ignore=labels == 1)
        assert seen.corners >= 15
        assert (labels[np.rint(seen.points[:, 1]).astype(int), np.rint(seen.points[:, 0]).astype(int)] == 5).all()   # table
        rotation, position = errors(seen.T_CB, T_CB)
        assert rotation < 0.07 and position < 0.15, (frame["id"], rotation, position)


def test_synthetic_command_line_writes_the_board_pose(tmp_path, capsys):
    assert synthetic.main(["make", str(tmp_path), "--scenario", "camera_orbit", "--board", "--fps", "5", "--scan-s", "0.6",
                           "--settle-s", "0.2", "--upright-s", "0.2", "--size", "160", "120", "--depth-size", "32", "24"]) == 0
    capsys.readouterr()
    truth = json.loads((tmp_path / "gt" / "board.json").read_text(encoding="utf-8"))
    assert F.BoardSpec(**truth["spec"]) == SPEC and len(truth["T_WB"]) == 16
    assert not (tmp_path / "recording" / "board.json").exists()              # ground truth never enters the recording
