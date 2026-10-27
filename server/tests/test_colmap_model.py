"""Checks the COLMAP TXT reader and camera maths against synthetic data, and (if present)
against the monstree smoke-test model."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from scanforge_server.pipeline.colmap_model import Camera, Image, read_model, triangulate


def _random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return q


def test_undistort_roundtrip_simple_radial():
    cam = Camera(1, "SIMPLE_RADIAL", 4032, 3024, np.array([3000.0, 2016.0, 1512.0, -0.05]))
    px = np.array([[10.0, 20.0], [2016.0, 1512.0], [4000.0, 3000.0], [1000.0, 2500.0]])
    back = cam.world_to_image(cam.image_to_normalized(px))
    assert np.abs(back - px).max() < 1e-3


def test_triangulation_recovers_point():
    rng = np.random.default_rng(0)
    cam = Camera(1, "SIMPLE_RADIAL", 4032, 3024, np.array([3000.0, 2016.0, 1512.0, 0.02]))
    X = np.array([0.1, -0.05, 0.02])
    obs = []
    for k in range(5):
        angle = k * 0.4
        C = np.array([np.cos(angle), np.sin(angle), 0.3]) * 0.6
        # look at origin
        z = -C / np.linalg.norm(C)
        x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])
        t = -R @ C
        from scipy.spatial.transform import Rotation
        q = Rotation.from_matrix(R).as_quat()  # x y z w
        im = Image(k, np.array([q[3], q[0], q[1], q[2]]), t, 1, f"{k}.jpg")
        pc = R @ X + t
        px = cam.world_to_image((pc[:2] / pc[2]).reshape(1, 2))[0]
        obs.append((im, cam, px))
    Xh = triangulate(obs)
    assert np.linalg.norm(Xh - X) < 1e-6


SMOKE = Path(os.environ.get("SCANFORGE_HOME", Path.home() / "ScanForgeServer")) / "testdata" / "smoke" / "txt"


@pytest.mark.skipif(not (SMOKE / "images.txt").exists(), reason="smoke model not available")
def test_real_model_reprojection():
    m = read_model(SMOKE)
    assert len(m.images) == 41 and len(m.points) > 1000
    errs = []
    for p in list(m.points.values())[:2000]:
        for iid, idx in zip(p.image_ids, p.point2D_idxs):
            im = m.images[iid]
            px, z = m.project(im, p.xyz[None])
            assert z[0] > 0
            errs.append(np.linalg.norm(px[0] - im.xys[idx]))
    # COLMAP reported 1.39 px mean reprojection error for this model
    assert np.median(errs) < 2.0
