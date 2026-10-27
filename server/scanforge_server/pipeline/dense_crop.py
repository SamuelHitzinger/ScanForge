"""Crop the undistorted dense workspace to the object.

PatchMatch stereo computes a depth for every pixel, but only object pixels survive the masked
fusion. The object usually covers 5-25 % of a photo, so cropping each undistorted image (and its
mask) to the mask's bounding box plus a margin, with the principal point shifted accordingly
(one PINHOLE camera per image), cuts dense time several-fold at identical resolution, which in
turn lets us afford higher resolution.

Images whose mask is empty keep their full frame (they still serve as source views).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .colmap_model import read_model


def _f(v) -> str:
    """Plain float text (numpy 2 repr would print 'np.float64(...)', which COLMAP can't parse)."""
    return repr(float(v))


def _write_txt_model(folder: Path, cameras: list[tuple], images: list[tuple], points_txt: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "cameras.txt", "w", encoding="utf-8") as f:
        f.write("# Camera list with one line of data per camera:\n")
        for cid, w, h, fx, fy, cx, cy in cameras:
            f.write(f"{cid} PINHOLE {int(w)} {int(h)} {_f(fx)} {_f(fy)} {_f(cx)} {_f(cy)}\n")
    with open(folder / "images.txt", "w", encoding="utf-8") as f:
        f.write("# Image list with two lines of data per image:\n")
        for iid, q, t, cid, name, xys, pids in images:
            f.write(f"{iid} {' '.join(_f(v) for v in q)} {' '.join(_f(v) for v in t)} {cid} {name}\n")
            f.write(" ".join(f"{_f(x)} {_f(y)} {int(p)}" for (x, y), p in zip(xys, pids)) + "\n")
    (folder / "points3D.txt").write_bytes(points_txt.read_bytes())


def crop_workspace(dense: Path, colmap_convert, margin: float = 0.08, min_pad: int = 24) -> dict:
    """`colmap_convert(input, output, type)` runs COLMAP's model_converter.
    Returns stats: pixel fraction kept, cropped image count."""
    txt = dense / "sparse_txt"
    colmap_convert(dense / "sparse", txt, "TXT")
    model = read_model(txt)
    cameras, images = [], []
    kept_px = total_px = 0
    cropped = 0
    for im in sorted(model.images.values(), key=lambda i: i.id):
        cam = model.cameras[im.camera_id]
        if cam.model != "PINHOLE":
            raise RuntimeError(f"expected undistorted PINHOLE cameras, got {cam.model}")
        fx, fy, cx, cy = cam.params[:4]
        img_path = dense / "images" / im.name
        mask_path = dense / "masks" / (im.name + ".png")
        W, H = cam.width, cam.height
        x0 = y0 = 0
        w, h = W, H
        if mask_path.exists():
            mask = np.asarray(Image.open(mask_path).convert("L")) > 127
            if mask.shape != (H, W):
                mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((W, H), Image.Resampling.NEAREST)) > 127
            ys, xs = np.nonzero(mask)
            if len(xs):
                bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
                pad = int(max(min_pad, margin * max(bw, bh)))
                x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
                x1, y1 = min(W, int(xs.max()) + 1 + pad), min(H, int(ys.max()) + 1 + pad)
                w, h = x1 - x0, y1 - y0
                if w * h < 0.95 * W * H:
                    with Image.open(img_path) as src:
                        src.crop((x0, y0, x1, y1)).save(img_path, quality=100, subsampling=0)
                    Image.fromarray(mask[y0:y1, x0:x1].astype(np.uint8) * 255).save(mask_path)
                    cropped += 1
                else:
                    x0 = y0 = 0
                    w, h = W, H
        kept_px += w * h
        total_px += W * H
        cameras.append((im.id, w, h, fx, fy, cx - x0, cy - y0))
        xys = im.xys - np.array([x0, y0]) if len(im.xys) else im.xys
        images.append((im.id, im.qvec, im.tvec, im.id, im.name, xys, im.point3D_ids))
    out_txt = dense / "sparse_cropped_txt"
    _write_txt_model(out_txt, cameras, images, txt / "points3D.txt")
    colmap_convert(out_txt, dense / "sparse", "BIN")
    return {"cropped_images": cropped, "pixel_fraction": kept_px / max(total_px, 1)}
