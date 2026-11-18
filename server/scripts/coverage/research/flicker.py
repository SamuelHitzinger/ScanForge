"""Look for mains-flicker banding: rolling-shutter bands move between consecutive frames, so the ratio of
consecutive frames' row-mean luma oscillates along the rows (native landscape rows = readout order)."""
import subprocess
import sys

import numpy as np


def frames(path, n=90, w=480):
    h = w * 3 // 4
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-frames:v", str(n), "-vf", f"scale={w}:{h}", "-f", "rawvideo",
           "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float64)


def score(stack):
    rows = stack.mean(2)  # (n, h)
    ratios = np.log(np.maximum(rows[1:], 1) / np.maximum(rows[:-1], 1))
    ratios -= ratios.mean(1, keepdims=True)
    # remove slow trend (motion) with a wide moving average
    k = 61
    ker = np.ones(k) / k
    trend = np.array([np.convolve(r, ker, mode="same") for r in ratios])
    hp = (ratios - trend)[:, k:-k]
    spec = np.abs(np.fft.rfft(hp * np.hanning(hp.shape[1]), axis=1))
    mean = spec.mean(0)
    freqs = np.fft.rfftfreq(hp.shape[1])
    band = (freqs > 1 / 200) & (freqs < 1 / 8)
    peak = freqs[band][np.argmax(mean[band])]
    return {"amp_rms_pct": float(hp.std() * 100), "peak_cycles_per_row": float(peak),
            "peak_to_median": float(mean[band].max() / np.median(mean[band]))}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, score(frames(p)))
