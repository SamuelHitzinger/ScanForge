"""Full-resolution refinement of the tracked object mask on the working frames.

The tracker (track_video) segments 1024 px tracking frames; the working labels that reconstruction
reads are a nearest-neighbour upsample of those masks. SAM decodes every mask on a 256 x 256 grid
whatever its input, so on a whole 1920 x 1440 frame one cell of that grid is 7.5 x 5.6 working
pixels. Here the working image is cropped to the tracked object, so the same grid covers only the
object and its surroundings: a crop of side s is decoded at s / 256 px per cell.

The tracker stays the authority on WHICH pixels are the object. SAM's image head is prompted on
the crop with the tracked mask's box; its mask is taken only if it is the same object (``judge``)
and only within a narrow band about the tracked outline (``confine``): farther inside, the tracked
mask stays object, farther outside nothing becomes object. Otherwise the upsampled mask is kept
and the info says why. The hand mask and every other label are never changed.

Measured 2026-11-12 on synthetic recordings with true label maps (tables: build-masks.md in the
notes of the experiment anyobject-20261112): away from the hand the upsampled tracked outline is
already 0.5-0.7 tracking pixels from truth on average, and the refined one is not consistently
nearer (recordings not used for the settings below: 1.25 -> 1.33 working px at 1920 x 1440,
0.69 -> 0.59 at 1280 x 960). The tracker's switch ``refine_working_masks`` therefore stays off.

Coordinates: masks and prompts use pixel centres at integers (labels.py); a tracking mask is
brought to the working size with labels.resize_nearest. Images are BGR at the public entry points
(cv2) and RGB at the model, as in track_video.
"""
from __future__ import annotations

import copy
import time

import cv2
import numpy as np

from . import labels
from .track_video import TRACKER_CONFIG, regions


REFINE_CONFIG = {
    'version': 'refine-v1',
    # Crop: a square (SAM's processor resamples every input to a square, so a square keeps the
    # object's proportions) around the tracked mask's box, with this share of the box's longer
    # side added on each side and never less than two band widths, so that the band stays clear
    # of the crop's edge. The square is shifted, not clipped, to stay inside the image. Measured
    # on two recordings (fixture_b at 1920 x 1440 and a suite scene at 1280 x 960, 40 frames each;
    # mean distance between the confined outline and truth away from the hand, working px):
    # 0.25 gives 1.15 and 0.62, 0.10 gives 1.14 and 0.70.
    'margin_ratio': .25,
    # The gain is image side / crop side (cells of SAM's mask grid per pixel). Below this gain on
    # the image's shorter side the crop is not refined: a single-image mask of little more than the
    # tracking resolution is no reason to replace a temporally tracked one. Stated, not measured.
    'min_gain': 1.5,
    # Prompt points besides the box: positives from the deep interior of the tracked mask,
    # negatives from the deep interior of the hand; a point after the first counts as deep at
    # point_depth_ratio of the deepest one's distance to the outline. Both are off because they
    # made the outline worse on both recordings: with 3 positives and 2 negatives the confined mask
    # was nearer to truth than the upsampled one in 3 of 36 and 0 of 35 frames (mean error 1.59 and
    # 0.92 px), with negatives alone in 12 of 36 and 1 of 35 (1.33 and 0.78), with the box alone in
    # 18 of 36 and 14 of 35 (1.15 and 0.62; the upsampled mask 1.10 and 0.57).
    'positive_points': 0, 'negative_points': 0, 'point_depth_ratio': .5,
    # The band, in TRACKING pixels like the tracker's bands. Measured: away from the hand, 99 % of
    # the upsampled tracked outline lies within 4.3 and 1.6 tracking px of truth, and a wider band
    # only lets more of SAM's errors through (mean error with a band of 2 / 3 / 4 / 6 px:
    # 1.13 / 1.15 / 1.19 / 1.29 and 0.60 / 0.62 / 0.65 / 0.76 working px).
    'band_px': 3.,
    # Same object: SAM's mask before confinement must overlap the tracked one by min_iou, and at
    # most max_beyond_band of the tracked area may lie beyond the band on either side. Measured on
    # the same two recordings: on the suite scene SAM's mask either dropped a part of the object
    # (13 of 35: 6.6 % or more of the area beyond the band, IoU 0.92 or less) or matched it (under
    # 0.02 %, IoU 0.99 or more); on the fixture the shares beyond the band leave a gap between
    # 0.36 % and 0.68 %, and the masks below it have an IoU of 0.946 or more.
    'min_iou': .93, 'max_beyond_band': .005,
    # One significant region, counted as the tracker's guard counts it (pieces joined through the
    # hand count once).
    **{key: TRACKER_CONFIG[key] for key in ('min_visible_fraction', 'fragment_rel_area', 'fragment_gap_ratio',
                                            'contact_band_px')},
}


def refine_config(overrides=None):
    cfg = copy.deepcopy(REFINE_CONFIG)
    if overrides:
        unknown = set(overrides) - set(cfg)
        if unknown:
            raise ValueError(f'Unknown refinement settings: {sorted(unknown)}')
        cfg.update(copy.deepcopy(overrides))
    if (cfg['margin_ratio'] < 0 or cfg['min_gain'] < 1 or cfg['positive_points'] < 0 or cfg['negative_points'] < 0
            or cfg['band_px'] <= 0 or not 0 < cfg['min_iou'] <= 1 or cfg['max_beyond_band'] < 0):
        raise ValueError('Invalid refinement settings')
    return cfg


def crop_window(mask, cfg, band):
    """(x0, y0, x1, y1), ends exclusive: the square crop around ``mask``, or None when the object is
    too large for a crop to gain resolution. ``band``: the acceptance band in pixels of ``mask``."""
    height, width = mask.shape
    x, y, box_w, box_h = cv2.boundingRect(mask.astype(np.uint8))
    longer = max(box_w, box_h)
    side = int(np.ceil(longer + 2 * max(cfg['margin_ratio'] * longer, 2 * band)))
    if side * cfg['min_gain'] > min(width, height):
        return None
    x0 = int(np.clip(round(x + box_w / 2 - side / 2), 0, width - side))
    y0 = int(np.clip(round(y + box_h / 2 - side / 2), 0, height - side))
    return x0, y0, x0 + side, y0 + side


def interior_points(mask, count, ratio, min_depth=0.):
    """Up to ``count`` points [x, y] deep inside ``mask``: the deepest pixel first (if at least
    ``min_depth`` from the outline), then, among the pixels at least ``ratio`` as deep, the one
    farthest from the points already chosen while it is farther from them than the deepest pixel
    is from the outline (a second point on a compact blob would say nothing new; on a long or
    branched one it marks another part)."""
    if count < 1 or not mask.any():
        return []
    depth = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    deepest = float(depth.max())
    if deepest < min_depth:
        return []
    ys, xs = np.nonzero(depth >= max(ratio * deepest, min_depth))
    first = int(depth[ys, xs].argmax())
    points = [[float(xs[first]), float(ys[first])]]
    apart = np.hypot(xs - xs[first], ys - ys[first])
    while len(points) < count:
        best = int(apart.argmax())
        if apart[best] <= deepest:
            break
        points.append([float(xs[best]), float(ys[best])])
        apart = np.minimum(apart, np.hypot(xs - xs[best], ys - ys[best]))
    return points


def prompts(tracked, hand, cfg, band):
    """(points, point labels, box) for SAM's image head, in the coordinates of the crop that
    ``tracked`` and ``hand`` are cut to. A hand point must lie at least ``band`` inside the hand
    mask: nearer to its outline it may sit on the object."""
    positives = interior_points(tracked, cfg['positive_points'], cfg['point_depth_ratio'])
    negatives = interior_points(hand, cfg['negative_points'], cfg['point_depth_ratio'], band)
    x, y, box_w, box_h = cv2.boundingRect(tracked.astype(np.uint8))
    box = [float(x), float(y), float(x + box_w - 1), float(y + box_h - 1)]
    return positives + negatives, [1] * len(positives) + [0] * len(negatives), box


def confine(candidate, tracked, band):
    """(mask, grown, lost): ``candidate`` where it lies within ``band`` of the tracked outline and
    the tracked mask elsewhere; and the shares of the tracked area that ``candidate`` adds farther
    than ``band`` outside it and drops deeper than ``band`` inside it. Distances are between pixel
    centres as in labels, and outside the image is not background: an object cut by the image
    border has no outline there."""
    far = cv2.distanceTransform((~tracked).astype(np.uint8), cv2.DIST_L2, 5) > band
    core = cv2.distanceTransform(tracked.astype(np.uint8), cv2.DIST_L2, 5) > band
    area = max(int(tracked.sum()), 1)
    return (candidate & ~far) | core, float((candidate & far).sum() / area), float((core & ~candidate).sum() / area)


def judge(candidate, tracked, hand, cfg, band, frame_shape):
    """(reason, scores, mask): 'accepted' when ``candidate`` is the tracked object with another
    outline; ``mask`` is the candidate confined to the band, without hand pixels.

    All three masks are on the same grid (the crop). ``band``: the band in its pixels;
    ``frame_shape``: (height, width) of the whole working image, which the region rule refers to.
    """
    union = int((candidate | tracked).sum())
    iou = float((candidate & tracked).sum() / union) if union else 0.
    confined, grown, lost = confine(candidate, tracked, band)
    confined &= ~hand
    scores = {'iou': round(iou, 4), 'grown': round(grown, 5), 'lost': round(lost, 5)}
    if not candidate.any():
        return 'no_mask', scores, confined
    if iou < cfg['min_iou']:
        return 'iou', scores, confined
    if grown > cfg['max_beyond_band']:
        return 'grown', scores, confined
    if lost > cfg['max_beyond_band']:
        return 'lost', scores, confined
    scale = band / cfg['band_px']
    count = regions(confined, cfg['min_visible_fraction'] * frame_shape[0] * frame_shape[1], hand,
                    (cfg['contact_band_px'] + 2) * scale, rel_area=cfg['fragment_rel_area'],
                    gap_px=cfg['fragment_gap_ratio'] * float(np.hypot(*frame_shape)))
    scores['regions'] = int(count)
    return ('accepted' if count == 1 else 'fragmented'), scores, confined


def refine(image_bgr_full, object_mask_low, hand_mask_low, models, cfg):
    """(object mask at the size of ``image_bgr_full``, info) for one working frame.

    ``object_mask_low`` / ``hand_mask_low``: the tracker's masks at tracking size (hand may be
    None). ``models.image_mask(image_rgb, points=, point_labels=, box=)`` is SAM's image head
    (TrackerModels). With info['accepted'] the returned mask is SAM's within the band about the
    tracked outline and the tracked mask elsewhere, without hand pixels; otherwise it is the
    nearest-neighbour upsample of the tracked mask and info['reason'] says why.
    """
    began = time.perf_counter()
    height, width = image_bgr_full.shape[:2]
    low = np.asarray(object_mask_low, bool)
    tracked = labels.resize_nearest(low, (width, height))
    hand = (labels.resize_nearest(np.asarray(hand_mask_low, bool), (width, height)) if hand_mask_low is not None
            else np.zeros_like(tracked))
    info = {'accepted': False}

    def kept(reason):
        info.update(reason=reason, seconds=round(time.perf_counter() - began, 4))
        return tracked, info

    if not tracked.any():
        return kept('empty')
    band = cfg['band_px'] * width / low.shape[1]
    window = crop_window(tracked, cfg, band)
    if window is None:
        return kept('too_large')
    x0, y0, x1, y1 = window
    view = (slice(y0, y1), slice(x0, x1))
    points, point_labels, box = prompts(tracked[view], hand[view], cfg, band)
    crop_rgb = np.ascontiguousarray(image_bgr_full[y0:y1, x0:x1, ::-1])
    candidate, quality = models.image_mask(crop_rgb, points=points, point_labels=point_labels, box=box)
    candidate = np.asarray(candidate, bool) & ~hand[view]
    reason, scores, confined = judge(candidate, tracked[view], hand[view], cfg, band, (height, width))
    info.update(scores, crop=[x0, y0, x1, y1], quality=round(float(quality), 3))
    if reason != 'accepted':
        return kept(reason)
    refined = np.zeros_like(tracked)
    refined[view] = confined
    info.update(accepted=True, reason=reason, seconds=round(time.perf_counter() - began, 4))
    return refined, info


def working_labels(image_bgr_full, object_mask_low, hand_mask_low, contested_low, models, tracker_cfg, cfg=None):
    """(working-resolution label map or None, info) for a frame reconstruction may use.

    With an accepted refinement the labels are composed at working resolution exactly as the
    tracker composes them at tracking resolution: the refined object, the upsampled hand and
    contested pixels, and the tracker's uncertain bands scaled to working pixels (the same width
    in the image). None when the refinement was not accepted: the caller keeps its upsampled
    tracking labels unchanged.
    """
    refined, info = refine(image_bgr_full, object_mask_low, hand_mask_low, models, cfg or refine_config())
    if not info['accepted']:
        return None, info
    size = (refined.shape[1], refined.shape[0])
    scale = size[0] / np.shape(object_mask_low)[1]
    hand = (labels.resize_nearest(np.asarray(hand_mask_low, bool), size) if hand_mask_low is not None
            else np.zeros_like(refined))
    contested = None if contested_low is None else labels.resize_nearest(np.asarray(contested_low, bool), size)
    lab = labels.compose(refined, hand, contact_band_px=tracker_cfg['contact_band_px'] * scale, disagreement=contested)
    if not hand.any():
        lab = labels.widen_uncertain(lab, tracker_cfg['no_hand_band_px'] * scale)
    return lab, info
