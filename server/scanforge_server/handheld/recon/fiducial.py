"""A printed fiducial board as the static reference: where the camera was, from the board alone.

A ChArUco board (a chessboard whose white squares carry ArUco markers) lies under or behind
the object, or is a plate the object is fixed to. Every frame that shows enough of it gives
the camera pose relative to the board: metric from the printed size, independent of the
object's texture and of the depth sensor. The markers say which chessboard corners are in
view, so the board may be cut by the image border, by the object standing on it and by the
hand; the chessboard corners (saddle points, found to a few hundredths of a pixel) carry the
pose.

Conventions
-----------
Board frame ``B``: the origin is the outer corner of the board that is bottom-left when the
printed page is held upright (portrait, text readable); x runs to the right along the short
side, y up the page along the long side, z out of the printed side towards the reader. All
printed points have z = 0; metres. (OpenCV's own ChArUco frame starts at the top-left corner
with y down the page and z into the paper; ``corner_points`` converts, and nothing else here
uses OpenCV's frame.) On the default board the origin's corner square carries marker id 49
and the corner square at the far end of the x axis id 53; the two corner squares at the top of
the page are black.

``T_CB`` maps board coordinates to camera coordinates (OpenCV camera axes: x right, y down,
z forward), like ``T_CO`` of the object solve. A printed board is seen from its printed side,
so the board's z axis points towards the camera.

Image points use integer pixel centres: (0, 0) is the centre of the first pixel, as
everywhere in this code base. ``cv2.cornerSubPix``, ``cv2.warpPerspective`` and the marker
corners of ``cv2.aruco.ArucoDetector`` use the same convention, so nothing is shifted here.
``cv2.aruco.CharucoDetector`` of OpenCV 4.12 does not: it reports chessboard corners half a
pixel to the right and down (measured against corners rendered through the exact homography
of a pose, by a renderer that uses no OpenCV call: +0.500, +0.500 px, where ``cornerSubPix``
on the same image is at 0.00). It is not used; see ``_corners``.

The images are rectified pinhole images; no lens distortion is modelled. The board must lie
flat: its pose is that of a plane.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from functools import lru_cache

import cv2
import numpy as np

from ...tools import Cancelled
from . import attitude as A
from .reference import ReferenceTrack


@lru_cache(maxsize=None)
def _dictionary(name: str):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


@dataclass(frozen=True)
class BoardSpec:
    """Geometry of one printed board. Part of every result, so that poses of a different board
    cannot be taken for this one's.

    ``marker_m`` must be ``(bits + 2) / (bits + 4)`` of ``square_m`` (bits: the dictionary's
    marker size, 4 for ``DICT_4X4_*``): the marker with its black border is ``bits + 2`` modules
    wide and keeps one white module to each side, so every printed edge lies on one module grid
    and the board is drawn exactly at any resolution."""

    squares_x: int = 9                    # along x (the short side of the page)
    squares_y: int = 12                   # along y (the long side)
    square_m: float = 0.020
    marker_m: float = 0.015
    dictionary: str = "DICT_4X4_100"      # name of a predefined cv2.aruco dictionary

    def __post_init__(self):
        bits = _dictionary(self.dictionary).markerSize
        if abs(self.marker_m * (bits + 4) - self.square_m * (bits + 2)) > 1e-9:
            raise ValueError(f"marker_m must be {bits + 2}/{bits + 4} of square_m for {self.dictionary}")
        if self.squares_x * self.squares_y // 2 > len(_dictionary(self.dictionary).bytesList):
            raise ValueError(f"{self.dictionary} has too few markers for {self.squares_x} x {self.squares_y} squares")

    @property
    def size_m(self) -> tuple[float, float]:
        """(width along x, height along y) of the printed board."""
        return self.squares_x * self.square_m, self.squares_y * self.square_m

    @property
    def modules_per_square(self) -> int:
        return _dictionary(self.dictionary).markerSize + 4


# The default board: 9 x 12 squares of 20 mm with 15 mm markers, 180 x 240 mm, 88 chessboard
# corners and 54 markers (hence the dictionary of 100). It prints on A4 with 15 mm at the sides
# and room for the check line (scripts/recon/make_board.py).
#
# What decided the square size, measured on renders (1920 x 1440, fx 1415 px) of an 80 mm box
# standing on the middle of the board, seen from 0.2, 0.3 and 0.4 m at 20 to 70 deg off the
# board's normal from six sides, sharp and with 6 and 10 px of motion blur:
# - 20 mm squares (this board) gave a pose with at least 8 corners in every sharp and every
#   6 px view, with 21 to 42 corners (median per distance and angle), at most 0.016 deg and
#   0.04 mm off sharp;
# - 25 mm squares (7 x 10) lost 6 of the 24 sharp views at 0.2 m and kept 10 to 24 corners;
# - 30 mm squares (6 x 8) kept at most 10 corners, lost a third of the views at 0.3 and 0.4 m
#   and all at 0.2 m; 35 mm squares (5 x 7) gave no pose at all: a corner needs the two markers
#   that touch it, and the box and the image border leave few such pairs.
# A 5 x 5 dictionary on the 25 mm board was no better than the 4 x 4 one (same corners, fewer
# under blur), so the smaller code with its larger modules stays. The price of the small squares
# shows at the far, steep, blurred end: at 0.4 m, 70 deg and 10 px blur this board was up to
# 0.76 deg and 1.5 mm off where the 25 mm board was 0.11 deg and 0.4 mm (4 of 6 views found
# either way).
# At 0.3 m a module (2.5 mm) is 12 px wide and a marker 71 px; at 0.4 m and 70 deg off the
# normal the module is still 3 px in its short direction (2 is the least the corner refinement
# takes).
DEFAULT_BOARD = BoardSpec()


@lru_cache(maxsize=None)
def _cv_board(spec: BoardSpec):
    return cv2.aruco.CharucoBoard((spec.squares_x, spec.squares_y), spec.square_m, spec.marker_m,
                                  _dictionary(spec.dictionary))


@lru_cache(maxsize=None)
def _detector(spec: BoardSpec):
    return cv2.aruco.ArucoDetector(_dictionary(spec.dictionary), cv2.aruco.DetectorParameters())


def corner_points(spec: BoardSpec) -> np.ndarray:
    """[n, 3] chessboard corners in the board frame, metres; the row is the corner id. Ids count
    along x from the top row of the page downwards (OpenCV's numbering), so id 0 is the corner
    one square in from the top-left of the page: (square, height - square, 0)."""
    xyz = np.asarray(_cv_board(spec).getChessboardCorners(), float).reshape(-1, 3)
    return np.column_stack([xyz[:, 0], spec.size_m[1] - xyz[:, 1], np.zeros(len(xyz))])


def modules(spec: BoardSpec) -> np.ndarray:
    """The board as a grid of modules, True = black; row 0 is the top row of the page (largest
    y), column 0 the left one (x = 0). One module is ``square_m / modules_per_square``."""
    n = spec.modules_per_square
    image = _cv_board(spec).generateImage((spec.squares_x * n, spec.squares_y * n), marginSize=0, borderBits=1)
    return image < 128


def _coverage(cells: int, cell_px: float) -> np.ndarray:
    """[pixels, cells]: the share of each pixel that each of ``cells`` cells of ``cell_px`` pixels
    covers, pixel i being the interval [i, i + 1)."""
    pixels = int(np.ceil(cells * cell_px - 1e-9))
    lo = np.arange(pixels)[:, None]
    start = np.arange(cells)[None, :] * cell_px
    return np.clip(np.minimum(lo + 1, start + cell_px) - np.maximum(lo, start), 0.0, 1.0)


def board_image(spec: BoardSpec, dpi: float) -> np.ndarray:
    """The board at ``dpi`` pixels per inch as a uint8 image (0 ink, 255 paper), at exact physical
    scale: pixel (column c, row r) is the mean over the square [c, c + 1) x [r, r + 1) pixels of
    the page, the top-left corner of the image being the board's top-left outer corner (board
    x = 0, y = height). A pixel that an edge crosses is grey by the covered share, and so is the
    last row or column where the board does not end on a pixel (the rest counts as paper). The
    board point (x, y) therefore lies at pixel-centre coordinates
    ``(x * s - 0.5, (height - y) * s - 0.5)`` with ``s = dpi / 0.0254`` pixels per metre."""
    ink = modules(spec).astype(float)
    cell_px = spec.square_m / spec.modules_per_square * dpi / 0.0254
    rows, cols = _coverage(ink.shape[0], cell_px), _coverage(ink.shape[1], cell_px)
    return np.rint(255.0 * (1.0 - rows @ ink @ cols.T)).astype(np.uint8)


@dataclass
class Detection:
    """The board in one image."""

    spec: BoardSpec
    ids: np.ndarray                       # [n] chessboard corner ids (rows of ``corner_points``)
    points: np.ndarray                    # [n, 2] image points, integer pixel centres
    T_CB: np.ndarray                      # 4x4 board -> camera, metres
    rms_px: float                         # reprojection rms of ``T_CB`` over the n corners
    corners: int                          # n
    markers: int                          # markers that identified the corners
    alt_T_CB: np.ndarray | None = None    # the other planar solution, when it is not clearly worse
    alt_rms_px: float | None = None


# The second planar solution is "not clearly worse" below this many times the rms of the first.
# Measured on 60,000 simulated views (patches of 4 to 54 corners of a 25 mm board, 0.2 to 0.6 m,
# 0 to 70 deg off the normal, corner noise 0.05 to 0.3 px): with at least 8 corners the solution
# with the smaller rms was the wrong one in 47 views with a ratio below 2, in 2 between 2 and 3
# (5.5 deg off) and in none of the 50,025 above 3; with only 4 to 7 corners in 7 views above 3.
# 4 leaves a margin over that and calls 1.8 % of the views ambiguous, nearly all of them less than
# 10 deg off the normal, where the two solutions lie close together.
AMBIGUOUS_RMS_RATIO = 4.0

# Two refined solutions less than this apart are one: in the same simulation refinements that
# ended in the same pose agreed to 0.0001 deg, and all but 4 of the others differed by more than
# 0.1 deg.
SAME_POSE_DEG = 0.01

# Marker corners must lie within this of where one homography of the board plane puts them. The
# image is rectified and the board flat, so true markers fit as well as their corners are found
# (0.8 px rms on sharp renders, no sub-pixel step is spent on them); a marker code read off some
# other texture lies anywhere. Not tuned: a stated bound of five times that rms.
MARKER_FIT_PX = 4.0

# Half window of the corner refinement, pixels: (smallest that is used, largest). Measured as
# corner rms against truth on renders at 0.2 to 0.4 m, 0 to 70 deg off the normal, sharp and with
# 6 and 10 px of motion blur (a 7 x 10 board of 25 mm squares, whose clear window is a quarter
# larger than the default board's):
# - largest: 12 gives 0.023 to 0.034 px where 8 gives 0.028 to 0.047 and 5 gives 0.033 to 0.118
#   (frontal to 20 deg; steeper views are bounded by the markers, not by this);
# - the clear window shrunk by 1 px, to keep blurred marker edges out, made corners worse under
#   blur (0.4 m, 60 deg, 6 px: 0.34 instead of 0.12 px); grown by 1 or 2 px it was erratic
#   (0.3 m, 70 deg, sharp: 0.26 and 0.48 instead of 0.07 px). So it is exactly the clear one;
# - smallest: 2 is the least with enough pixels to refine in (5 x 5). Asking for 3 on the default
#   board at 0.3 m and 70 deg keeps 54 instead of 86 corners and gives 0.002 instead of 0.003 deg
#   (median rotation error): nothing gained for the pose, and corners are what an object on the
#   board leaves few of.
WINDOW_PX = (2, 12)

# A corner is dropped when it misses the pose by more than this many times the median miss.
# Refined corners of a sharp view scatter like measurement noise (3 times the median is passed
# by 2 in 1000 of them); a steep or blurred view also holds single corners that the refinement
# put 1 to 3 px off. Measured on renders of the default board at 0.2 to 0.4 m, 60 and 70 deg off
# the normal, 48 views each: dropping them takes the rotation error from 0.0020 to 0.0018 deg
# (median) sharp and from 0.010 to 0.005 deg (median), 0.064 to 0.040 deg (90th percentile)
# under 6 px of motion blur; at 20 and 45 deg nothing changes. 4 instead of 3 gains less.
OUTLIER_RATIO = 3.0

# The board counts as static in the room when nine in ten frames keep its orientation in the
# gyro's frame to this. Not measured on a board recording (there is none yet). The bound comes
# from what sound poses of a static scene show against the same gyro (``attitude.agreement``:
# 1.5 and 2.3 deg median in tilt on two recordings, most of it one fixed rotation between the
# camera's and the motion sensor's axes, plus a heading that drifts slowly); a board turned in
# the hand differs by tens of degrees.
STATIC_MAX_DEG = 5.0


def _project(T: np.ndarray, K: np.ndarray, points: np.ndarray) -> np.ndarray:
    cam = points @ T[:3, :3].T + T[:3, 3]
    return cam[:, :2] / cam[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def _rms(T: np.ndarray, K: np.ndarray, points: np.ndarray, image_points: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((_project(T, K, points) - image_points) ** 2, axis=1))))


def planar_poses(points: np.ndarray, image_points: np.ndarray, K: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """[(T_CB, rms px), ...], best first: the planar solutions of the pose of coplanar ``points``
    (z = 0 in their frame) seen at ``image_points``.

    A plane seen under weak perspective has two poses that explain its image almost equally
    well (the normal mirrored about the line of sight). IPPE gives both in closed form; each is
    then refined by Levenberg-Marquardt on the reprojection error, which keeps it in its own
    basin where it has one: under strong perspective the second basin does not exist and both
    refinements end in the same pose, which is then returned once (``SAME_POSE_DEG``). Solutions
    that put the plane behind the camera or show its back are dropped."""
    object_points = np.ascontiguousarray(points, np.float64).reshape(-1, 1, 3)
    image = np.ascontiguousarray(image_points, np.float64).reshape(-1, 1, 2)
    K = np.asarray(K, np.float64)
    count, rvecs, tvecs, _ = cv2.solvePnPGeneric(object_points, image, K, None, flags=cv2.SOLVEPNP_IPPE)
    out = []
    for rvec, tvec in zip(rvecs[:count], tvecs[:count]):
        rvec, tvec = cv2.solvePnPRefineLM(object_points, image, K, None, rvec, tvec)
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(rvec)[0]
        T[:3, 3] = np.ravel(tvec)
        centre = T[:3, :3] @ np.mean(points, axis=0) + T[:3, 3]
        same = any(A.angle_deg(T[:3, :3] @ other[:3, :3].T) < SAME_POSE_DEG for other, _ in out)
        if centre[2] > 0 and T[:3, 2] @ centre < 0 and not same:        # in front, printed side towards the camera
            out.append((T, _rms(T, K, points, image_points)))
    return sorted(out, key=lambda pose: pose[1])


def detect(image_bgr: np.ndarray, K: np.ndarray, spec: BoardSpec = DEFAULT_BOARD, *,
           ignore: np.ndarray | None = None) -> Detection | None:
    """The board in one rectified image, or None when too little of it is seen for a pose.

    Markers are detected at full resolution; those that fit one homography of the board plane
    say where the chessboard corners are; a corner between two such markers is refined to
    sub-pixel accuracy (``_corners``); the pose is the planar solution with the smaller
    reprojection error (``planar_poses``). The other solution is returned as ``alt_T_CB`` when
    its rms is below ``AMBIGUOUS_RMS_RATIO`` times the first's, for the caller to decide with
    more than this frame.

    ``ignore``: boolean [h, w], pixels that are not board (object, hand). A marker with a corner
    on such a pixel is not used, nor a chessboard corner whose refinement window may hold one.

    Corners that miss the pose by more than ``OUTLIER_RATIO`` times the median miss are dropped
    once and the pose is solved again without them.

    None with fewer than four corners or with corners on one line (no pose). What is returned is
    not judged here: ``corners`` and ``rms_px`` are for the caller. A handful of corners read
    through heavy motion blur can come back with an rms of tens of pixels."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    quads, marker_ids, _ = _detector(spec).detectMarkers(gray)
    if marker_ids is None:
        return None
    marker_ids, plane = _board_markers(spec, quads, marker_ids.ravel(), ignore)
    if plane is None:
        return None
    ids, found = _corners(spec, gray, marker_ids, plane, ignore)
    poses = _poses(spec, ids, found, K)
    if not poses:
        return None
    miss = np.linalg.norm(_project(poses[0][0], K, corner_points(spec)[ids]) - found, axis=1)
    fits = miss <= OUTLIER_RATIO * np.median(miss)
    again = [] if fits.all() else _poses(spec, ids[fits], found[fits], K)
    if again:
        ids, found, poses = ids[fits], found[fits], again
    (T, rms), other = poses[0], poses[1] if len(poses) > 1 else None
    ambiguous = other is not None and other[1] < AMBIGUOUS_RMS_RATIO * rms
    return Detection(spec, ids, found, T, rms, len(ids), len(marker_ids),
                     other[0] if ambiguous else None, other[1] if ambiguous else None)


def _poses(spec: BoardSpec, ids: np.ndarray, found: np.ndarray, K: np.ndarray) -> list:
    """``planar_poses`` of the corners ``ids`` seen at ``found``; empty when they give no pose
    (fewer than four, or all on one line of the board)."""
    if len(ids) < 4 or cv2.aruco.testCharucoCornersCollinear(_cv_board(spec), ids.reshape(-1, 1)):
        return []
    return planar_poses(corner_points(spec)[ids], found, K)


@lru_cache(maxsize=None)
def _layout(spec: BoardSpec) -> tuple[dict, np.ndarray]:
    """({marker id: [4, 2] its corners in the board frame, in OpenCV's order}, [n, 2] the ids of
    the two markers that touch each chessboard corner)."""
    board, height = _cv_board(spec), spec.size_m[1]
    printed = {int(i): np.column_stack([np.asarray(c, float)[:, 0], height - np.asarray(c, float)[:, 1]])
               for i, c in zip(board.getIds().ravel(), board.getObjPoints())}
    marker_ids = np.array(sorted(printed))
    centres = np.stack([printed[i].mean(axis=0) for i in marker_ids])
    apart = np.linalg.norm(corner_points(spec)[:, None, :2] - centres[None], axis=2)
    # The four squares round a corner have their centres 0.71 squares from it and two of them
    # carry a marker; the next squares are 1.58 away.
    return printed, marker_ids[np.argsort(apart, axis=1)[:, :2]]


def _board_markers(spec: BoardSpec, quads, marker_ids: np.ndarray, ignore) -> tuple[np.ndarray, np.ndarray | None]:
    """(ids of the detected markers that belong to the board, homography board plane (x, y) ->
    image | None). A marker belongs when the board has its id, it was seen once, none of its
    corners lies on an ignored pixel, and all four are where one homography of the board plane
    puts them, to ``MARKER_FIT_PX``. No homography with fewer than two such markers: one alone
    has nothing to disagree with, and no chessboard corner lies between fewer."""
    printed, _ = _layout(spec)
    seen = np.bincount(marker_ids, minlength=1)
    keep = []
    for k, (quad, marker) in enumerate(zip(quads, marker_ids)):
        if marker not in printed or seen[marker] != 1:
            continue
        if ignore is not None:
            u = np.clip(np.rint(quad[0][:, 0]).astype(int), 0, ignore.shape[1] - 1)
            v = np.clip(np.rint(quad[0][:, 1]).astype(int), 0, ignore.shape[0] - 1)
            if ignore[v, u].any():
                continue
        keep.append(k)
    if len(keep) < 2:
        return marker_ids[:0], None
    source = np.concatenate([printed[int(marker_ids[k])] for k in keep])
    target = np.concatenate([quads[k][0] for k in keep]).astype(float)
    plane, inlier = cv2.findHomography(source, target, cv2.RANSAC, MARKER_FIT_PX)
    fits = np.zeros(len(keep), bool) if plane is None else inlier.reshape(-1, 4).all(axis=1)
    if fits.sum() < 2:
        return marker_ids[:0], None
    return marker_ids[keep][fits], plane


def _corners(spec: BoardSpec, gray: np.ndarray, marker_ids: np.ndarray, plane: np.ndarray, ignore):
    """(ids, [n, 2] image points) of the chessboard corners between two detected markers, refined
    with ``cv2.cornerSubPix`` from where the markers' homography puts them.

    The refinement assumes that the window round the corner holds nothing but the two edges that
    cross in it. The nearest other edges are the markers' borders, one module away in the two
    white squares. The half window is therefore the largest image square round the corner that
    stays inside the board square of one module to each side, at most ``WINDOW_PX[1]``; a corner
    that leaves less than ``WINDOW_PX[0]`` is not used, nor one whose window reaches outside the
    image or may hold an ignored pixel, nor one that the refinement moves out of its window
    (something else was there).

    The start is the homography's prediction, not OpenCV's own ChArUco corner: besides the half
    pixel (module docstring), OpenCV sizes its window by the distance to the nearest marker
    corner, which under a steep view lets marker borders in. Measured on renders at 0.2 m and a
    view 60 deg off the board's normal: OpenCV's corners 0.34 px rms from truth with single
    corners 2.7 px off, these 0.03 px."""
    _, touching = _layout(spec)
    ids = np.flatnonzero(np.isin(touching, marker_ids).all(axis=1))
    xy1 = np.column_stack([corner_points(spec)[ids, :2], np.ones(len(ids))])
    q = xy1 @ plane.T
    guess = q[:, :2] / q[:, 2:3]
    # Image offset per board offset at each corner, and from it the clear half window.
    J = (plane[None, :2, :2] * q[:, 2, None, None] - q[:, :2, None] * plane[None, None, 2, :2]) / q[:, 2, None, None] ** 2
    module = spec.square_m / spec.modules_per_square
    clear = module / np.abs(np.linalg.inv(J)).sum(axis=2).max(axis=1)
    half = np.minimum(np.floor(clear), WINDOW_PX[1]).astype(int)
    height, width = gray.shape
    inside = ((half >= WINDOW_PX[0]) & (guess[:, 0] - half >= 0) & (guess[:, 0] + half <= width - 1)
              & (guess[:, 1] - half >= 0) & (guess[:, 1] + half <= height - 1))
    if ignore is not None:
        near = cv2.dilate(ignore.astype(np.uint8), np.ones((2 * WINDOW_PX[1] + 1,) * 2, np.uint8))
        u, v = np.rint(guess[inside]).astype(int).T
        inside[inside] = near[v, u] == 0
    ids, guess, half = ids[inside], guess[inside], half[inside]
    found = guess.copy()
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.005)
    for size in np.unique(half):
        same = half == size
        start = np.ascontiguousarray(guess[same], np.float32).reshape(-1, 1, 2)
        found[same] = cv2.cornerSubPix(gray, start, (int(size), int(size)), (-1, -1), criteria).reshape(-1, 2)
    stayed = np.abs(found - guess).max(axis=1) <= half
    return ids[stayed], found[stayed]


def board_static(poses: dict, rotations: dict, *, min_frames: int = 10) -> dict | None:
    """Did the board stand still in the room, as far as the phone's gyro can tell?

    With the board fixed in the room, ``rotations[i] @ poses[i][:3, :3]`` (board -> gyro
    reference) is the same rotation in every frame. Reported: the angle of each frame's from
    their mean (median, 90th percentile) and ``static``, true when nine in ten frames stay within
    ``STATIC_MAX_DEG``. About rotation only: a board that is pushed without being turned looks
    static. None with fewer than ``min_frames`` posed frames that carry an attitude (the minimum
    ``attitude.phone_turn`` asks for)."""
    ids = [i for i in sorted(poses) if i in rotations]
    if len(ids) < min_frames:
        return None
    held = np.stack([rotations[i] @ np.asarray(poses[i], float)[:3, :3] for i in ids])
    away = A.angle_deg(A.mean_rotation(held).T @ held)
    return {"frames": len(ids), "median_deg": float(np.median(away)), "p90_deg": float(np.percentile(away, 90)),
            "static": bool(np.percentile(away, 90) <= STATIC_MAX_DEG)}


def _resolve(found: dict, rotations: dict) -> tuple[dict, list[dict]]:
    """(frame id -> T_CB, one record per ambiguous frame): which planar solution each frame gets.

    Frames whose second solution is clearly worse are decided by their own corners. An ambiguous
    frame is decided by the nearest decided frames before and after it, nearest frames first so
    that a run of ambiguous frames is settled from its ends inwards:

    - when the decided frames show the board static against the gyro (``board_static``), by where
      the gyro's rotation between the two frames puts the board, seen from the neighbour's pose;
    - otherwise by the neighbour's pose itself (the camera turns little against the board between
      frames that follow each other).

    Either way the solution nearer to that expectation is taken only when the other one is at
    least twice as far from it; a frame that cannot be decided so gets no pose. Twice is a stated
    margin, not a tuned one. On the simulated sequence of the tests (a patch 0.9 m away whose own
    pose is good to 1 to 4 deg, its two solutions 5 to 17 deg apart, the smaller rms wrong in 5 of
    20 frames) it decides 18 of the 20 frames, by gyro as by continuity, all of them rightly."""
    order = sorted(found)
    place = {fid: k for k, fid in enumerate(order)}
    poses = {i: found[i].T_CB for i in order if found[i].alt_T_CB is None}
    anchors = board_static(poses, rotations)
    by_gyro = anchors is not None and anchors["static"]
    pending = [i for i in order if i not in poses]
    records = []
    while pending and poses:
        decided = np.array(sorted(place[i] for i in poses))
        gap = [np.abs(decided - place[i]).min() for i in pending]
        fid = pending.pop(int(np.argmin(gap)))
        at = int(np.searchsorted(decided, place[fid]))
        near = [order[decided[k]] for k in (at - 1, at) if 0 <= k < len(decided)]
        gyro = by_gyro and fid in rotations and all(n in rotations for n in near)
        candidates = (found[fid].T_CB, found[fid].alt_T_CB)
        cost = []
        for T in candidates:
            expected = [(rotations[fid].T @ rotations[n] if gyro else np.eye(3)) @ poses[n][:3, :3] for n in near]
            cost.append(float(np.mean(A.angle_deg(np.stack(expected) @ T[:3, :3].T))))
        apart = float(A.angle_deg(candidates[0][:3, :3] @ candidates[1][:3, :3].T))
        best = int(np.argmin(cost))
        record = {"frame": fid, "by": "gyro" if gyro else "continuity", "neighbours": near, "apart_deg": apart,
                  "chosen_deg": cost[best], "other_deg": cost[1 - best], "chosen": ("lower_rms", "higher_rms")[best],
                  "resolved": bool(cost[1 - best] >= 2 * cost[best])}
        if record["resolved"]:
            poses[fid] = candidates[best]
        records.append(record)
    records += [{"frame": fid, "by": None, "resolved": False} for fid in pending]       # no decided frame at all
    return poses, sorted(records, key=lambda r: r["frame"])


def track(obs, frame_ids, spec: BoardSpec | None = None, *, rotations: dict | None = None, min_corners: int = 12,
          max_rms_px: float = 1.0, min_frames: int = 10, ignore_labels: tuple[int, ...] = (1, 2), progress=None,
          cancel=None) -> ReferenceTrack | None:
    """The board's reference track over ``frame_ids``: ``T_CR = T_CB`` for every frame in which
    the board gives a pose that passes the checks, or None when fewer than ``min_frames`` do.

    ``obs`` is a ``dataset.Observations`` (``image`` and ``labels`` are used); ``rotations`` the
    gyro attitude per frame of ``attitude.camera_rotations`` (camera -> gyro reference), optional.
    Pixels labelled ``ignore_labels`` (focus object and occluder) are kept out of the detection;
    a carrier plate that the segmentation labels together with the object needs ``(2,)``.

    A frame's pose is kept with at least ``min_corners`` corners and a reprojection rms of at
    most ``max_rms_px``. Where the two planar solutions both fit, ``_resolve`` decides or drops
    the frame. The gyro is used for that only where the board itself is seen to stand still
    against it; whether it did is in ``stats["static"]``, measured over the kept poses, and is
    not assumed anywhere.

    ``min_corners``: in the simulation behind ``AMBIGUOUS_RMS_RATIO`` (compact patches of corners,
    0.15 px corner noise) the rotation error was 0.27 deg median and 1.6 deg at the 95th
    percentile with 4 or 5 corners, 0.13 and 0.74 with 8 to 11, 0.08 and 0.35 with 12 to 19, 0.03
    and 0.14 with 20 or more. An 80 mm box on the default board leaves 21 to 42 corners at 0.2 to
    0.4 m (median per distance and angle). ``max_rms_px``: renders give 0.02 to 0.13 px sharp and
    up to 0.5 px under 6 to 10 px of motion blur at steep views; what a real print on a real table
    gives is not measured yet, and a board that is bent or wrongly identified is off by several
    pixels. ``min_frames``: the least that the gyro comparison works with
    (``attitude.agreement``).

    ``stats``: the board spec; frames tried, detected and kept, and why the others were not; rms
    and corner counts of the kept frames; every ambiguous frame with how it was decided;
    ``static`` (``board_static``) and ``gyro`` (``attitude.agreement``: rotation between
    consecutive frames against the gyro's, and tilt) when attitudes are given; seconds taken."""
    spec = DEFAULT_BOARD if spec is None else spec
    rotations = rotations or {}
    started = time.time()
    frame_ids = list(frame_ids)
    found, dropped = {}, {"no_board": [], "few_corners": [], "rms": []}
    for n, fid in enumerate(frame_ids):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        image, K = obs.image(fid)
        ignore = np.isin(obs.labels(fid, image.shape[1::-1]), ignore_labels) if ignore_labels else None
        seen = detect(image, K, spec, ignore=ignore)
        if seen is None:
            dropped["no_board"].append(fid)
        elif seen.corners < min_corners:
            dropped["few_corners"].append(fid)
        elif seen.rms_px > max_rms_px:
            dropped["rms"].append(fid)
        else:
            found[fid] = seen
        if progress:
            progress((n + 1) / len(frame_ids), f"Finding the board ({n + 1} of {len(frame_ids)} frames)")
    poses, ambiguous = _resolve(found, rotations)
    if not poses or len(poses) < min_frames:
        return None
    quality = {}
    decided = {r["frame"]: r["by"] for r in ambiguous}
    for i in sorted(poses):
        second = poses[i] is found[i].alt_T_CB
        quality[i] = {"rms_px": found[i].alt_rms_px if second else found[i].rms_px, "points": found[i].corners,
                      "markers": found[i].markers, "decided_by": decided.get(i, "rms")}
    rms = np.array([quality[i]["rms_px"] for i in sorted(poses)])
    corners = np.array([quality[i]["points"] for i in sorted(poses)])
    stats = {
        "spec": asdict(spec),
        "frames": {"tried": len(frame_ids), "detected": len(frame_ids) - len(dropped["no_board"]), "kept": len(poses)},
        "dropped": {**{k: len(v) for k, v in dropped.items()}, "ambiguous": sum(not r["resolved"] for r in ambiguous)},
        "limits": {"min_corners": min_corners, "max_rms_px": max_rms_px, "min_frames": min_frames,
                   "ignore_labels": list(ignore_labels)},
        "rms_px": {"median": float(np.median(rms)), "p90": float(np.percentile(rms, 90)), "max": float(rms.max())},
        "corners": {"median": float(np.median(corners)), "p10": float(np.percentile(corners, 10)), "min": int(corners.min())},
        "ambiguous": {"frames": len(ambiguous), "by_gyro": sum(r["resolved"] and r["by"] == "gyro" for r in ambiguous),
                      "by_continuity": sum(r["resolved"] and r["by"] == "continuity" for r in ambiguous),
                      "unresolved": sum(not r["resolved"] for r in ambiguous), "detail": ambiguous},
        "static": board_static(poses, rotations),
        "gyro": A.agreement(poses, rotations) if rotations else None,
        "seconds": round(time.time() - started, 2),
    }
    return ReferenceTrack("board", poses, True, quality, stats)
