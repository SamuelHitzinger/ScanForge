"""Minimal reader for COLMAP TXT models (cameras.txt, images.txt, points3D.txt) plus the
camera maths we need: projection with distortion, undistortion of pixels, camera centres.

Convention (COLMAP): x_cam = R @ X_world + t, camera looks along +Z, image y points down,
pixel centres at +0.5 (COLMAP uses (0,0) as the corner of the first pixel).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    # --- intrinsics helpers -------------------------------------------------
    def _f_c(self) -> tuple[float, float, float, float]:
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
            return p[0], p[0], p[1], p[2]
        if self.model in ("PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"):
            return p[0], p[1], p[2], p[3]
        raise ValueError(f"unsupported camera model {self.model}")

    def _distort(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "PINHOLE"):
            return u, v
        r2 = u * u + v * v
        if self.model == "SIMPLE_RADIAL":
            k = p[3] * r2
            return u + u * k, v + v * k
        if self.model == "RADIAL":
            k = p[3] * r2 + p[4] * r2 * r2
            return u + u * k, v + v * k
        if self.model == "OPENCV":
            k1, k2, p1, p2 = p[4:8]
            radial = k1 * r2 + k2 * r2 * r2
            du = u * radial + 2 * p1 * u * v + p2 * (r2 + 2 * u * u)
            dv = v * radial + 2 * p2 * u * v + p1 * (r2 + 2 * v * v)
            return u + du, v + dv
        raise ValueError(f"unsupported camera model {self.model}")

    def world_to_image(self, xy_norm: np.ndarray) -> np.ndarray:
        """Normalised camera coords (N,2) -> pixel coords (N,2), with distortion."""
        fx, fy, cx, cy = self._f_c()
        u, v = self._distort(xy_norm[:, 0], xy_norm[:, 1])
        return np.stack([fx * u + cx, fy * v + cy], axis=1)

    def image_to_normalized(self, px: np.ndarray, iterations: int = 20) -> np.ndarray:
        """Pixel coords (N,2) -> undistorted normalised coords (N,2) (fixed-point iteration)."""
        fx, fy, cx, cy = self._f_c()
        ud = (px[:, 0] - cx) / fx
        vd = (px[:, 1] - cy) / fy
        u, v = ud.copy(), vd.copy()
        for _ in range(iterations):
            du, dv = self._distort(u, v)
            u = u - (du - ud)
            v = v - (dv - vd)
        return np.stack([u, v], axis=1)


@dataclass
class Image:
    id: int
    qvec: np.ndarray       # w, x, y, z
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    point3D_ids: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))

    @property
    def R(self) -> np.ndarray:
        return qvec_to_rotmat(self.qvec)

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.tvec

    @property
    def viewing_direction(self) -> np.ndarray:
        return self.R.T @ np.array([0.0, 0.0, 1.0])


@dataclass
class Point3D:
    id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    image_ids: np.ndarray
    point2D_idxs: np.ndarray


@dataclass
class Model:
    cameras: dict[int, Camera]
    images: dict[int, Image]
    points: dict[int, Point3D]

    def image_by_name(self, name: str) -> Image | None:
        for im in self.images.values():
            if im.name == name:
                return im
        return None

    def project(self, image: Image, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N,3) -> pixels (N,2) and depth (N,). Depth <= 0 means behind."""
        cam = self.cameras[image.camera_id]
        pc = (image.R @ xyz.T).T + image.tvec
        z = pc[:, 2]
        safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
        px = cam.world_to_image(pc[:, :2] / safe[:, None])
        return px, z


def qvec_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def _data_lines(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                yield line


def read_model(folder: Path) -> Model:
    folder = Path(folder)
    cameras: dict[int, Camera] = {}
    for line in _data_lines(folder / "cameras.txt"):
        e = line.split()
        cameras[int(e[0])] = Camera(int(e[0]), e[1], int(e[2]), int(e[3]), np.array(e[4:], dtype=float))

    images: dict[int, Image] = {}
    # images.txt: exactly two lines per image (header, observations); the second may be empty.
    with open(folder / "images.txt", encoding="utf-8") as f:
        raw = [ln.rstrip("\r\n") for ln in f if not ln.startswith("#")]
    for i in range(0, len(raw) - 1, 2):
        e = raw[i].split()
        if not e:
            continue
        image = Image(int(e[0]), np.array(e[1:5], dtype=float), np.array(e[5:8], dtype=float), int(e[8]), " ".join(e[9:]))
        obs = raw[i + 1].split()
        if obs:
            arr = np.array(obs, dtype=float).reshape(-1, 3)
            image.xys = arr[:, :2]
            image.point3D_ids = arr[:, 2].astype(np.int64)
        images[image.id] = image

    points: dict[int, Point3D] = {}
    for line in _data_lines(folder / "points3D.txt"):
        e = line.split()
        track = np.array(e[8:], dtype=np.int64).reshape(-1, 2)
        points[int(e[0])] = Point3D(int(e[0]), np.array(e[1:4], dtype=float), np.array(e[4:7], dtype=int),
                                   float(e[7]), track[:, 0], track[:, 1])
    return Model(cameras, images, points)


def triangulate(observations: list[tuple[Image, Camera, np.ndarray]]) -> np.ndarray | None:
    """Linear (DLT) triangulation of one point from >=2 (image, camera, pixel) observations,
    using undistorted normalised coordinates."""
    if len(observations) < 2:
        return None
    rows = []
    for image, camera, px in observations:
        xn = camera.image_to_normalized(np.asarray(px, dtype=float).reshape(1, 2))[0]
        P = np.hstack([image.R, image.tvec.reshape(3, 1)])
        rows.append(xn[0] * P[2] - P[0])
        rows.append(xn[1] * P[2] - P[1])
    A = np.array(rows)
    _, _, vt = np.linalg.svd(A)
    X = vt[-1]
    if abs(X[3]) < 1e-12:
        return None
    return X[:3] / X[3]
