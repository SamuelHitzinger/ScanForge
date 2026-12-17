"""Frame scoring and colour transforms. All distances use the calibrated working grid."""

from __future__ import annotations

import cv2
import numpy as np


def inverse_log(values):
    # Apple Log Profile, inverse transfer function (Apple, 2023).
    x = np.maximum(values, 0)
    return np.where(x < 47.28711236 * (0.01 + 0.05641088)**2,
                    np.sqrt(x / 47.28711236) - 0.05641088,
                    np.exp2((x - 0.69336945) / 0.08550479) - 0.00964052)


_LOG = np.maximum(0, inverse_log(np.arange(65536, dtype=np.float32) / 65535))
_LINEAR = np.arange(65536, dtype=np.float32) / 65535
_DISPLAY = np.rint(255 * np.where(_LINEAR <= 0.0031308, _LINEAR * 12.92,
                                  1.055 * _LINEAR**(1/2.4) - 0.055)).astype(np.uint8)
_TO_BGR = np.array([[1.11873, -0.10058, -0.01815],
                    [-0.00835, 1.13290, -0.12455],
                    [-0.07285, -0.58764, 1.66049]], np.float32)


def log_to_display(bgr16):
    """BT.2020 Log -> fixed shoulder -> sRGB. No frame-dependent histogram stretching."""
    out = np.empty(bgr16.shape, np.uint8)
    for y in range(0, len(out), 128):
        linear = cv2.transform(_LOG[bgr16[y:y+128]], _TO_BGR)
        np.maximum(linear, 0, out=linear)
        linear /= linear + 0.8
        codes = np.minimum(65535, linear * (65535 * (1 + 0.8 / _LOG[-1])))
        out[y:y+128] = _DISPLAY[np.rint(codes).astype(np.uint16)]
    return out


def remap(image, mx, my):
    """Low-pass before shrinking. Pixel centres follow the same calibrated mapping."""
    scale = max(image.shape[:2]) / max(mx.shape)
    if scale >= 1.5:
        # Pre-reduce by area and adjust the sampling grid to the new centres.
        h, w = image.shape[:2]
        size = (round(w / scale), round(h / scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        invalid = (mx < -0.5) | (my < -0.5)
        mx = (mx + 0.5) * (size[0] / w) - 0.5
        my = (my + 0.5) * (size[1] / h) - 0.5
        mx[invalid] = my[invalid] = -2
    return cv2.remap(image, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


def motion(frame):
    """Approximate smear at 1920 px. Both camera and subject can move."""
    def number(key, fallback=0.):
        v = frame.get(key)
        return v if type(v) in (int, float) and 0 <= v < 1e8 else fallback

    dt = max(1/240, number("source_interval_s") or 1/30)
    t = min(0.1, number("exposure_s") or 1/120)
    flow = number("flow_object_px", number("flow_px")) * 12 / dt
    return t * max(flow, number("gyro_rad_s") * 1420)


def choose(previous, candidates, scores, frames):
    """Keep time coverage and cap extra smear. Never score the background as the object."""
    available = [i for i in candidates if scores.get(i) and not frames[i].get("focus_transition")]
    if not available:
        return previous
    best = min(motion(frames[i]) for i in available)
    near = [i for i in available if motion(frames[i]) <= best + min(0.6, 0.15 + best * 0.1)]
    areas = [scores[i]["area"] for i in available]
    threshold = np.median(areas) * 0.65
    comparable = all(scores[i]["detail"] is not None for i in near)

    def rank(i):
        q = scores[i]
        return (q["area"] >= threshold, q["clipped"] < 0.1,
                (q["detail"] if comparable else 1.) / (1 + 0.2 * motion(frames[i])) * (1 - q["clipped"]),
                -motion(frames[i]), -i)
    alternative = max(near, key=rank)
    if previous in near:
        a, b = rank(previous), rank(alternative)
        if a[:2] == b[:2] and b[2] <= a[2] * 1.25:
            return previous
    return alternative


def merge_burst(reference, neighbours, inside):
    """Denoise only flat, aligned, mutually consistent interiors. Preserve original edges."""
    if not neighbours:
        return reference, 0
    gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    small = cv2.GaussianBlur(gray, (5, 5), 1.2)
    texture = cv2.dilate(small, None) - cv2.erode(small, None)
    valid = (texture < 9) & inside & (gray > 8) & (gray < 245)
    if valid.sum() < 128:
        return reference, 0
    total = (reference.astype(np.float32) / 255)**2.2
    count = np.ones(gray.shape, np.float32)
    used = 0
    scale = max(1, int(np.ceil(max(gray.shape) / 768)))
    # Area reduction preserves pixel centres. Map the fitted transform back
    # to the original centre convention, including its small rotation offset.
    size = tuple(max(1, n // scale) for n in gray.shape[::-1])
    def reduced(a):
        return cv2.resize(a, size, interpolation=cv2.INTER_AREA) if scale > 1 else a
    target = reduced(small)
    roi = reduced(inside.astype(np.uint8))
    for image, mask in neighbours:
        other = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Align a small time window. Reject rotation, occlusion and parallax
        # locally by comparing both low-pass and original colour differences.
        transform = np.eye(2, 3, dtype=np.float32)
        try:
            score, warp = cv2.findTransformECC(target, reduced(cv2.GaussianBlur(other, (5, 5), 1.2)), transform,
                cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 12, 0.001),
                roi)
        except cv2.error:
            continue
        if scale > 1:
            ratio = np.array(gray.shape[::-1]) / size
            offset = (ratio - 1) / 2
            warp[:, :2] *= ratio[:, None] / ratio[None, :]
            warp[:, 2] = ratio * warp[:, 2] + offset - warp[:, :2] @ offset
        if (not np.isfinite(score) or score < 0.92 or not np.isfinite(warp).all()
                or warp[0, 0] < 0.99 or abs(warp[0, 1]) > 0.02 or abs(warp[:, 2]).max() > 24):
            continue
        full_size = gray.shape[::-1]
        aligned = cv2.warpAffine(image, warp, full_size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        agree = cv2.warpAffine(mask.astype(np.uint8), warp, full_size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        blur = cv2.GaussianBlur(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
        keep = valid & (agree > 0) & (cv2.absdiff(blur, small) <= 6)
        keep &= cv2.absdiff(reference, aligned).max(axis=2) < 24
        if keep.sum() < 128:
            continue
        total[keep] += (aligned[keep].astype(np.float32) / 255)**2.2
        count[keep] += 1
        used += 1
    merged = reference.copy()
    keep = count > 1
    merged[keep] = np.rint(255 * (total[keep] / count[keep, None])**(1/2.2)).clip(0, 255).astype(np.uint8)
    return merged, used
