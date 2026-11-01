"""Cheap per-frame cues for the tracker (docs/PIPELINE-ROBUSTNESS-PLAN.md §3.2, §5).

Everything here runs on a small working grid (long side ``work_side`` px), never on the full
tracking image. Final masks stay at full resolution in track_video.py.

- observability: is there anything to segment at all (a lens-covered, black or textureless
  frame is *unobservable*, which is different from "the object is absent");
- location prior: the last accepted mask carried to the current frame by dense optical flow
  (DIS, Kroeger et al. ECCV 2016), composed across rejected frames and dropped after a gap or
  when the flow is incoherent (forward-backward check) - MaskTrack's previous-mask guidance;
- hand evidence: unexplained foreground (skin-like novel colour, LiDAR foreground, motion
  against the scene) that reaches in from the border or touches the target. It decides WHEN
  the hand detector is asked, as MediaPipe Hands runs its palm detector only when tracking has
  no confident hand; it never vetoes a detection.
"""
from __future__ import annotations

import cv2
import numpy as np


def work_size(shape, side):
    """(w, h) of the working grid for an image of ``shape`` (h, w, ...)."""
    h, w = shape[:2]
    s = min(1., side / max(h, w))
    return max(1, round(w * s)), max(1, round(h * s))


def shrink(image, size):
    """Image -> working grid (area averaging); a boolean mask stays boolean (majority)."""
    if image.dtype == bool:
        return cv2.resize(image.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) >= 128
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def grow(mask, shape):
    """Small boolean mask -> full resolution (h, w)."""
    return cv2.resize(mask.astype(np.uint8) * 255, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR) >= 128


def observability(gray, config):
    """('ok' | 'dark' | 'blank', stats) for a small grey frame.

    Dark: almost nothing above black (p95 luma below ``dark_p95_luma``). Blank: a near-uniform
    frame without structure (a finger or a cap over the lens gives a flat brown field even at
    medium brightness; measured luma std ~2 vs >= 15 for every real scene frame)."""
    g = gray.astype(np.float32)
    p95 = float(np.percentile(g, 95))
    std = float(g.std())
    edges = float(np.abs(cv2.Laplacian(g, cv2.CV_32F)).mean())
    stats = {'luma_mean': round(float(g.mean()), 1), 'luma_p95': round(p95, 1), 'luma_std': round(std, 2),
             'edge_energy': round(edges, 2)}
    if p95 < config['dark_p95_luma']:
        return 'dark', stats
    if std < config['blank_std_luma'] and edges < config['blank_edge_energy']:
        return 'blank', stats
    return 'ok', stats


class Flow:
    """Dense flow on the working grid (DIS, fast preset) with a forward-backward check."""

    def __init__(self):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def between(self, previous, current):
        """(flow current->previous, forward-backward error map) for two small grey frames."""
        back = self.dis.calc(current, previous, None)      # where each current pixel came from
        fwd = self.dis.calc(previous, current, None)
        h, w = current.shape
        xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mx, my = xx + back[..., 0], yy + back[..., 1]
        fwd_at = cv2.remap(fwd, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        error = np.hypot(back[..., 0] + fwd_at[..., 0], back[..., 1] + fwd_at[..., 1])
        return back, error


def warp(mask, flow):
    """Carry a small mask from the previous frame to the current one (flow current->previous)."""
    h, w = mask.shape
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = cv2.remap(mask.astype(np.float32), xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out >= .5


class LocationPrior:
    """Where the target should be in the current frame, from the last accepted mask.

    ``advance`` is called once per observable frame with the flow from the previous observable
    frame; an accepted mask resets the carried mask, a rejected frame only carries it on. The
    prior is ``None`` (no claim) after more than ``prior_max_gap`` frames without an accepted
    mask, after an unobservable stretch, or when the flow over the carried mask is incoherent."""

    def __init__(self, config):
        self.cfg = config
        self.mask, self.gap = None, 0

    def reset(self):
        self.mask, self.gap = None, 0

    def advance(self, flow, error):
        if self.mask is None:
            return None
        self.gap += 1
        if self.gap > self.cfg['prior_max_gap']:
            self.reset()
            return None
        region = self.mask
        if region.any() and float(np.median(error[region])) > self.cfg['prior_fb_px']:
            self.reset()
            return None
        moved = warp(region, flow)
        if moved.sum() < .5 * region.sum():                # carried mostly out of view or collapsed
            self.mask = moved if moved.any() else None
            return None
        self.mask = moved
        return moved

    def accept(self, small_mask):
        self.mask, self.gap = (small_mask.copy() if small_mask.any() else None), 0


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.


def skin(ycrcb, config):
    """Generic skin-likelihood rule in YCrCb (Chai & Ngan 1999): high recall, low precision."""
    y, cr, cb = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
    (cr0, cr1), (cb0, cb1) = config['skin_cr'], config['skin_cb']
    # Dark pixels are excluded: their chroma is mostly noise (on a real capture dark sleeves and
    # black clutter fell inside the chroma ranges).
    return (y >= config['skin_min_luma']) & (cr >= cr0) & (cr <= cr1) & (cb >= cb0) & (cb <= cb1)


def _dilate(mask, px):
    px = int(round(px))
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)).astype(bool) if px > 0 else mask


def plane_residual(depth, mask):
    """Depth minus a robust plane fitted to ``depth[mask]`` (two least-squares passes, the second
    on the inner 80 % of residuals); None if too few samples. A tilted sheet or table is ~0
    everywhere; something lying on or held above it is negative."""
    h, w = depth.shape
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return None
    A = np.c_[xs, ys, np.ones(len(xs))].astype(np.float64)
    z = depth[ys, xs].astype(np.float64)
    coef = np.linalg.lstsq(A, z, rcond=None)[0]
    r = z - A @ coef
    keep = np.abs(r) <= np.percentile(np.abs(r), 80)
    if keep.sum() >= 30:
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
    yy, xx = np.mgrid[0:h, 0:w]
    return depth - (coef[0] * xx + coef[1] * yy + coef[2])


def hand_evidence(small_rgb, novelty, target, hand, depth, valid, motion, config):
    """The largest unexplained-foreground component that could be a hand, or None.

    A pixel is evidence when it is outside the (dilated) target and tracked hand, skin-like
    (bright enough for its chroma to mean something), and either at least
    ``hand_depth_margin_m`` in front of the robust plane through the rest of the scene's depth,
    or of a colour new to the scene's adaptive background model and moving against the scene.
    Measured on four real slices (fast tier): skin alone matched a warm-grey sheet, depth against
    the median flagged a tilted sheet, flow noise moved the sheet, and novelty alone missed a hand
    whose colours the sheet shares in 16-bin Lab; skin AND in front of the plane fired on 105 of
    114 frames with a hand reaching in or holding the object and on none of 151 hand-free frames
    once dark pixels were excluded. A hand resting flat on the sheet is no occluder and does not
    fire. The component must cover ``hand_evidence_min_fraction`` of the frame and reach the
    image border or the target (hands enter from outside and hold the object). Returns (mask on
    the working grid, {cue: pixel count}) or None.

    Hands that are not skin-coloured (gloves) count when they stand ``hand_far_margin_m`` in front
    of the plane AND move against the scene, or show a new colour and move; without depth,
    skin-like and moving counts too."""
    h, w = target.shape
    free = ~_dilate(target, 2)
    if hand is not None and hand.any():
        free &= ~_dilate(hand, 3)
    sk = skin(cv2.cvtColor(small_rgb, cv2.COLOR_RGB2YCrCb), config) & free
    moving = motion & free if motion is not None else None
    cues = {}
    if depth is not None:
        d = cv2.resize(np.where(valid, depth, 0).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        good = d > 0
        residual = plane_residual(d, good & free & ~sk)
        if residual is not None:
            cues['near'] = sk & good & (residual < -config['hand_depth_margin_m'])
            if moving is not None:
                # Not skin-coloured (a glove, a sleeve) but well in front of the scene and moving
                # against it; clutter on the bed stood 5-6 cm proud and did not move.
                cues['far_moving'] = good & moving & (residual < -config['hand_far_margin_m'])
    if moving is not None:
        cues['novel_moving'] = novelty & moving
        if depth is None:
            cues['skin_moving'] = sk & moving   # without depth (with depth, flow noise on a skin-like sheet)
    evidence = np.zeros_like(target)
    for v in cues.values():
        evidence |= v
    evidence = cv2.morphologyEx(evidence.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    count, comp, stats, _ = cv2.connectedComponentsWithStats(evidence.astype(np.uint8), connectivity=8)
    border = np.zeros_like(target)
    border[:2], border[-2:], border[:, :2], border[:, -2:] = True, True, True, True
    anchor = border | (_dilate(target, 4) & ~target)
    best, best_area = None, config['hand_evidence_min_fraction'] * h * w
    for j in range(1, count):
        area = stats[j, cv2.CC_STAT_AREA]
        if area >= best_area:
            part = comp == j
            if (part & anchor).any():
                best, best_area = part, area
    if best is None:
        return None
    return best, {k: int((v & best).sum()) for k, v in cues.items()}


def same_region(a, b):
    """Whether evidence component ``a`` is ``b`` seen again: their boxes, grown by half their size,
    overlap (camera motion moves it) and ``a`` has not more than doubled (a hand reaching in grows
    quickly; a shadow or a fold changes size as the view changes but stays put)."""
    def box(m):
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        gy, gx = .5 * (y1 - y0 + 1), .5 * (x1 - x0 + 1)
        return y0 - gy, y1 + gy, x0 - gx, x1 + gx
    (ay0, ay1, ax0, ax1), (by0, by1, bx0, bx1) = box(a), box(b)
    overlap = ay0 <= by1 and by0 <= ay1 and ax0 <= bx1 and bx0 <= ax1
    return bool(overlap and a.sum() <= 2 * b.sum())


def scene_motion(flow, target, config):
    """Pixels moving against the scene: flow differs from the median (camera) flow by more than
    ``hand_motion_px`` on the working grid. None when the target covers most of the frame."""
    free = ~target
    if free.sum() < .2 * free.size:
        return None
    med = np.median(flow[free], axis=0)
    return np.hypot(flow[..., 0] - med[0], flow[..., 1] - med[1]) > config['hand_motion_px']
