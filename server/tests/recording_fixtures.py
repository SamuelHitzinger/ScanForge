import json, hashlib, struct, zlib, math
from pathlib import Path
import numpy as np

W, H, FX = 64, 48, 50.0


def make_bundle(
    root: Path,
    frames: int = 60,
    distance: float = 0.40,
    tilt_deg: float = 0.0,
    noise: float = 0.001,
    status: str = "complete",
    per_chunk: int = 30,
    conf: bool = False,
) -> Path:
    root.mkdir(parents=True)
    (root / "depth").mkdir()
    (root / "conf").mkdir()
    (root / "video").mkdir()
    rng = np.random.default_rng(1)
    a = math.radians(tilt_deg)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    cx, cy = (W - 1) / 2, (H - 1) / 2
    xr = (xs - cx) / FX
    plane = (
        distance * math.cos(a) / (math.sin(a) * xr + math.cos(a))
    )  # plane through (0,0,D), normal tilted about y
    lines, chunks = [], []
    t0 = 1000.0
    for c0 in range(0, frames, per_chunk):
        n = min(per_chunk, frames - c0)
        depth = np.stack(
            [plane + rng.normal(0, noise, plane.shape) for _ in range(n)]
        ).astype("<f4")
        depth[:, 0, 0] = 0.0  # one invalid pixel per frame
        idx = len(chunks)
        (root / f"depth/chunk_{idx:04d}.bin").write_bytes(deflate(depth.tobytes()))
        entry = {
            "index": idx,
            "file": f"depth/chunk_{idx:04d}.bin",
            "frames": n,
            "first_frame_id": c0,
            "width": W,
            "height": H,
            "bytes_raw": depth.nbytes,
            "conf_file": None,
        }
        if conf:
            (root / f"conf/chunk_{idx:04d}.bin").write_bytes(
                deflate(np.full((n, H, W), 2, np.uint8).tobytes())
            )
            entry["conf_file"] = f"conf/chunk_{idx:04d}.bin"
        chunks.append(entry)
        for k in range(n):
            i = c0 + k
            t = t0 + i / 30
            lines.append(
                {
                    "id": i,
                    "t_rgb": t,
                    "seg": 0,
                    "seg_frame": i,
                    "t_depth": t + 0.001,
                    "chunk": idx,
                    "chunk_frame": k,
                    "K": [500.0, 0, 319.5, 0, 500.0, 239.5, 0, 0, 1],
                    "K_ref": [640, 480],
                    "exposure_s": 0.01,
                    "iso": 100,
                    "thermal": 0,
                }
            )
    (root / "video/seg_0000.mov").write_bytes(b"not a real movie")
    (root / "frames.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8"
    )
    (root / "motion.jsonl").write_text(
        "".join(
            json.dumps({"t": t0 + i / 100, "q": [0, 0, 0, 1], "gravity": [0, -1, 0]})
            + "\n"
            for i in range(frames * 3)
        ),
        encoding="utf-8",
    )
    manifest = {
        "format": "scanforge-rgbd",
        "version": 1,
        "status": status,
        "mode": "avf-lidar",
        "tags": {
            "target": "flat target",
            "distance_cm": round(distance * 100),
            "angle_deg": tilt_deg,
        },
        "depth_chunks": chunks,
        "video_segments": [
            {
                "index": 0,
                "file": "video/seg_0000.mov",
                "frames": frames,
                "width": 640,
                "height": 480,
                "complete": True,
            }
        ],
        "stats": {"frames": frames, "duration_s": (frames - 1) / 30},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def deflate(raw: bytes) -> bytes:
    c = zlib.compressobj(wbits=-15)
    return c.compress(raw) + c.flush()
