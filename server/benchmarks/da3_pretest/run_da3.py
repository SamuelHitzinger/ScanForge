"""Depth Anything 3 camera poses for the frames of one existing COLMAP solve (pre-test, no pipeline use).

Runs in the separate DA3 environment (~/ScanForgeServer/tools/da3/venv), not in the server's:

    tools/da3/venv/Scripts/python.exe run_da3.py --sfm <result>/sfm --mode masked --out da3.npz

``--sfm`` is a solve's work folder: ``images/f_<id>.<ext>`` and ``masks/<image name>.png`` are the
exact frames and object masks COLMAP used. ``masked`` blacks out everything but the object (the
whole frame and its intrinsics are kept, no crop); ``raw`` gives the full frame. The output npz holds
frame ids, world-to-camera extrinsics (OpenCV, 4x4), intrinsics at the original image size, per-view
confidence, and the time and peak GPU memory of the pass. compare_poses.py (server venv) scores it.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch

NAME = re.compile(r"f_(\d+)\.[A-Za-z0-9]+$")


def frames(sfm: Path, views: int | None):
    images = sorted(p for p in (sfm / "images").iterdir() if NAME.search(p.name))
    if views and len(images) > views:
        pick = np.unique(np.linspace(0, len(images) - 1, views).round().astype(int))
        images = [images[i] for i in pick]
    return images


def load(image: Path, sfm: Path, mode: str, fill: int) -> np.ndarray:
    bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"unreadable image {image}")
    if mode == "masked":
        mask = cv2.imread(str(sfm / "masks" / f"{image.name}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != bgr.shape[:2]:
            raise SystemExit(f"missing or mismatched mask for {image.name}")
        bgr = np.where(mask[..., None] > 127, bgr, np.uint8(fill))
    return np.ascontiguousarray(bgr[..., ::-1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sfm", type=Path, required=True, help="a solve's work folder with images/ and masks/")
    ap.add_argument("--mode", choices=("raw", "masked"), required=True)
    ap.add_argument("--model", default="depth-anything/DA3-GIANT-1.1")
    ap.add_argument("--views", type=int, help="evenly thin the frames to this many (default: all)")
    ap.add_argument("--process-res", type=int, default=504)
    ap.add_argument("--ref", default="middle", help="ref_view_strategy (the docs advise 'middle' for video)")
    ap.add_argument("--ray-pose", action="store_true", help="poses from the ray head instead of the camera decoder")
    ap.add_argument("--fill", type=int, default=0, help="grey value behind the object in masked mode")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    from depth_anything_3.api import DepthAnything3

    paths = frames(a.sfm, a.views)
    ids = np.array([int(NAME.search(p.name).group(1)) for p in paths])
    images = [load(p, a.sfm, a.mode, a.fill) for p in paths]
    h, w = images[0].shape[:2]

    t0 = time.perf_counter()
    model = DepthAnything3.from_pretrained(a.model).to("cuda").eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    with torch.inference_mode():
        pred = model.inference(images, process_res=a.process_res, ref_view_strategy=a.ref, use_ray_pose=a.ray_pose)
    torch.cuda.synchronize()
    infer_s = time.perf_counter() - t1
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    ext = np.asarray(pred.extrinsics, dtype=np.float64)
    if ext.shape[-2:] == (3, 4):
        ext = np.concatenate([ext, np.tile([[[0, 0, 0, 1.0]]], (len(ext), 1, 1))], axis=1)
    K = np.asarray(pred.intrinsics, dtype=np.float64).copy()
    ph, pw = np.asarray(pred.depth).shape[-2:]
    K[:, 0, :] *= w / pw                              # upper_bound_resize scales without cropping
    K[:, 1, :] *= h / ph
    conf = np.asarray(pred.conf, dtype=np.float32) if getattr(pred, "conf", None) is not None else None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(model=a.model, mode=a.mode, views=len(ids), process_res=a.process_res, processed_hw=[int(ph), int(pw)],
                image_hw=[h, w], ref=a.ref, ray_pose=a.ray_pose, load_s=round(load_s, 2), infer_s=round(infer_s, 2),
                peak_gpu_gb=round(peak_gb, 2), sfm=str(a.sfm))
    np.savez_compressed(a.out, frame_ids=ids, w2c=ext, K=K,
                        conf_median=np.median(conf.reshape(len(ids), -1), axis=1) if conf is not None else np.zeros(0),
                        depth_small=np.asarray(pred.depth, dtype=np.float16), meta=json.dumps(meta))
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
