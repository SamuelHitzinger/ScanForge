"""The cropped dense model must project every 3D point to the same image content as before:
pixel_cropped = pixel_full - (x0, y0)."""
from pathlib import Path

import numpy as np

from scanforge_server.pipeline.colmap_model import read_model
from scanforge_server.pipeline.dense_crop import _write_txt_model


def test_txt_writer_roundtrip(tmp_path: Path):
    (tmp_path / "pts").mkdir()
    pts = tmp_path / "pts" / "points3D.txt"
    pts.write_text("# none\n1 0.1 0.2 1.5 255 0 0 0.5 7 0\n")
    q = np.array([0.9, 0.1, -0.2, 0.3])
    q = q / np.linalg.norm(q)
    t = np.array([0.01, -0.02, 0.5])
    _write_txt_model(tmp_path / "m", [(7, np.int64(400), 300, np.float64(1000.5), 1000.5, 180.25, 140.0)],
                     [(7, q, t, 7, "g0/a.jpg", np.array([[10.5, 20.25]]), np.array([1]))], pts)
    text = (tmp_path / "m" / "cameras.txt").read_text()
    assert "np." not in text and "np." not in (tmp_path / "m" / "images.txt").read_text()
    m = read_model(tmp_path / "m")
    cam = m.cameras[7]
    assert (cam.width, cam.height) == (400, 300) and np.allclose(cam.params, [1000.5, 1000.5, 180.25, 140.0])
    im = m.images[7]
    assert im.name == "g0/a.jpg" and np.allclose(im.xys, [[10.5, 20.25]]) and np.allclose(im.qvec, q)
    # projection with the shifted principal point equals the full-frame projection minus the offset
    X = np.array([[0.05, -0.03, 1.2]])
    px, _ = m.project(im, X)
    full_cam = m.cameras[7].__class__(7, "PINHOLE", 600, 500, np.array([1000.5, 1000.5, 180.25 + 50, 140.0 + 30]))
    m.cameras[8] = full_cam
    im.camera_id = 8
    px_full, _ = m.project(im, X)
    assert np.allclose(px_full - px, [[50, 30]])
