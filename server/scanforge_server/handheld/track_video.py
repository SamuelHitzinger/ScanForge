"""Tracker-first handheld segmentation: ``segmenter='tracker'`` (docs/SEGMENTATION-TRACKER.md).

One SAM 2.1 video session per direction from the seed tap carries the target; the hand is
a second tracked object. The session is never ended on an appearance score. Instead, what
the target looks like as a WHOLE is fed back into SAM's memory:

- an online colour model (seed object colours against an adaptive background) finds
  object-coloured regions connected to the propagated mask that SAM dropped (the part
  of the object a partial memory forgets);
- SAM's image head, on the video frame's own embeddings, verifies the grown extent with a
  box prompt; a verified whole-object mask replaces the prediction and becomes a
  conditioning frame, so later frames attend to the whole object again;
- hand proposals that overlap the tracked target or look like it are the target, not a hand.

Cheap guards (SAM's object-presence logit, colour agreement, area and depth jumps,
fragmentation) decide each frame's identity_status. A failed guard marks the frame
uncertain or lost but never writes it into memory. Review taps re-prompt their frame.
The report contract, labels and review assets are those of segment_video.run_masks.

Tracker v2 (docs/PIPELINE-ROBUSTNESS-PLAN.md) adds, all from cheap cues on a small working
grid (cues.py):

- an observability gate: a black or textureless (lens-covered) frame is ``lost`` /
  ``unobservable`` and never reaches SAM, the colour model or the guards; SAM gets compact
  frame indices so its temporal memory is not broken by skipped frames;
- a location prior: the last accepted mask carried by optical flow. When SAM's mask
  disagrees with it, or SAM's presence dips while the predicted place is object-coloured,
  the image head re-segments from the prior's box and object-coloured points on the cached
  embeddings, and the better-scoring mask (prior agreement x colour) wins and becomes memory;
- presence with hysteresis: coming back from absence needs stronger colour agreement than
  staying present, so SAM's small hallucinated masks on empty frames stay absent; an object
  that is visibly there (an object-coloured blob of its size) but not tracked for a long
  stretch is an unexplained loss that asks for review;
- the hand detector runs only on evidence (unexplained foreground reaching in from the border
  or touching the target, or a target that suddenly shrinks), with back-off, not on a cadence.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image

from . import cues, labels
from .identity import IDENTITY_CONFIG, config_with, depth_statistics
from .masks import (MODEL_REVISIONS, apply_review_corrections, excluded, read_json, reconstruction_usable,
                    validate_report, write_review_image)
from .provenance import atomic_json
from ..tools import ordered_map
from .segment_video import GDINO_ID, SAM_ID, Models, _borders, _points, seed_problem


TRACKER_CONFIG = {
    'version': 'tracker-v2',
    # Cues run on a working grid with this long side (px); final masks stay at full resolution.
    'work_side': 320,
    # Observability: p95 luma below this is dark; luma std AND edge energy below these is blank
    # (a covered lens or an empty, texture-free sheet: nothing to find). Measured: covered lens std 2.3 /
    # edge 0.5, plain sheet std 3-6 / edge 0.9-1.1, frames with the object std >= 10 / edge >= 1.7.
    'dark_p95_luma': 40., 'blank_std_luma': 6., 'blank_edge_energy': 1.5,
    # Location prior (flow-carried last accepted mask): dropped after this many frames without an
    # accepted mask or when the median forward-backward flow error over it exceeds prior_fb_px
    # (working-grid px). Re-prompt when SAM's mask agrees with it below prior_iou, or when SAM's
    # presence dips while this share of the prior is object-coloured. A re-prompt replaces SAM's
    # mask only if its score (prior_weight x IoU with prior + rest x colour agreement x coverage)
    # is higher by prior_margin.
    'prior_max_gap': 8, 'prior_fb_px': 1.5, 'prior_iou': .6, 'prior_colour_rescue': .5,
    'prior_weight': .5, 'prior_margin': .05,
    # Presence hysteresis: a target coming back from absence (no location prior) needs this colour
    # agreement and SAM object logit (staying present needs guard_object_colour and logit > 0); an observable absent stretch longer than review_max_absent_s
    # with an object-coloured blob of at least unexplained_blob_fraction of the usual object area is
    # an unexplained loss (asks for review).
    # Continuity: a confident SAM mask (logit >= enter_logit) that matches the flow-carried prior with
    # IoU >= continuity_iou is the same object even if its colours are new (a side the seed never
    # showed); those colours join the object model with weight colour_learn_weight per frame.
    'continuity_iou': .8, 'colour_learn_weight': .5,
    # Track-before-confirm after absence (M-of-N confirmation): a re-entry without colour evidence is
    # accepted after confirm_frames consecutive SAM detections of the usual size whose shapes overlap
    # by confirm_iou; the waiting frames are relabelled once it is confirmed.
    'confirm_frames': 3, 'confirm_iou': .5,
    # Last-seen re-seed: while the target is lost (observable frames, at most reseed_max_frames after
    # it was last accepted) SAM's image head is prompted with the last accepted mask's box grown by
    # reseed_grow on each side. The candidate joins the same confirmation as a re-entry if SAM rates it
    # >= reseed_min_quality, it has the usual size, it is mostly not skin-like (<= reseed_max_skin: the
    # hand that held the object stays there), it stands >= reseed_min_depth_contrast in front of its
    # surroundings (an object, not a patch of sheet) and every guard but colour holds.
    'reseed_max_frames': 150, 'reseed_grow': .5, 'reseed_min_quality': .85, 'reseed_max_skin': .5,
    'reseed_min_depth_contrast': .015,
    # A re-seed candidate that fails only the quality bar but is >= reseed_weak_quality keeps a pending
    # confirmation alive without counting towards it (M-of-N: confirm_frames strong candidates, at most
    # max_weak_run weak ones in a row); once confirmed, the weak frames are relabelled too.
    'reseed_weak_quality': .5, 'max_weak_run': 2,
    'enter_colour_agreement': .5, 'enter_logit': 3.5, 'review_max_absent_s': 3., 'unexplained_blob_fraction': .5,
    # Fragmentation: a second region counts only if it holds fragment_rel_area of the main region
    # AND lies farther than fragment_gap_ratio x image diagonal from it (thin parts SAM separates
    # by a few pixels are the object, not a second object).
    'fragment_rel_area': .1, 'fragment_gap_ratio': .02,
    # Colour model: Lab histogram bins per channel, object log-likelihood-ratio threshold,
    # background adaptation rate per accepted frame and the margin kept clear of the target.
    'colour_bins': 16, 'colour_tau': 1.0, 'colour_background_rate': .1, 'colour_margin_px': 15,
    'colour_smoothing': .05,
    # Completion: grown pixels beyond the mask (fraction of its area) that trigger a check, the
    # search window (fraction of the mask's bbox on each side), and the verification limits.
    'complete_min_fraction': .03, 'complete_window_ratio': .5, 'complete_part_fraction': .01,
    'complete_keep_mask': .85, 'complete_cover_grown': .5, 'complete_max_outside': .1,
    'max_conditioning_frames': 4, 'memory_history_frames': 16,
    # Hand: detection runs on evidence (cues.hand_evidence): an unexplained-foreground component
    # of at least hand_evidence_min_fraction of the frame, made of skin-like novel colour, LiDAR
    # foreground hand_depth_margin_m in front of the background, or skin moving against the scene
    # by hand_motion_px; or a target that shrank by hand_occlusion_drop against its prior. A
    # component already asked about is not asked again for hand_backoff_frames unless it moves away or
    # more than doubles (a hand reaching in grows; a fold or shadow stays put).
    # hand_detect_every > 0 adds a fixed cadence (experiments only; 0 = evidence only).
    'hand_detect_every': 0, 'hand_evidence_min_fraction': .004, 'hand_depth_margin_m': .05, 'hand_far_margin_m': .10,
    'hand_motion_px': 1.5, 'hand_occlusion_drop': .3, 'hand_backoff_frames': 150,
    'skin_cr': [133, 173], 'skin_cb': [77, 127], 'skin_min_luma': 70, 'novelty_ratio': .1,
    'hand_object_overlap': .2, 'hand_object_colour': .5,
    # A detected hand is an occluder IN FRONT of what surrounds it (measured on the first real
    # capture: real hands 0.10-0.15 m nearer than their surroundings, 51 of 58 >= 0.05 m;
    # false 'hands' on an empty sheet 0-0.04 m or behind). Without depth there is no veto.
    'hand_min_depth_contrast': .05,
    # Nor is a detected 'hand' that is part of the scene: one detection that covers hand_scene_fraction of
    # the frame, or reaches hand_scene_borders of its four borders while covering hand_scene_border_fraction.
    # Measured 2026-11-14: a rendered wooden table (skin-coloured) was taken as the hand in every frame of a
    # standing-object recording (52 % of the frame in the median, up to 71 %, at 2 to 3 borders), stood in
    # front of the dark room behind it and so passed the depth test; as an occluder it could neither carve
    # the outline shape nor serve as background, and the model was refused 53 mm from the depth sensor.
    # Real hands in three recordings: 9 to 11 % in the median, at most 15 %, at one border (two in 35 of
    # 1200 frames, never three).
    'hand_scene_fraction': .35, 'hand_scene_borders': 3, 'hand_scene_border_fraction': .2,
    # A hand that the seed tap's own mask swallowed (hand_inside_seed). The overlap test above rejects such a hand
    # as "the target", and then nothing ever takes it out again: measured 2026-11-16 on two rendered recordings
    # (both, clutter) the tap's mask held 95 % of the hand, the detector found the hand (IoU 0.96 with truth) and
    # was rejected in every frame, and 12-16 % of the object's label over the recording was hand. At the seed
    # only, such a candidate is taken as the hand when it does not hold an object tap, is at most
    # hand_inside_seed_max_share of the tap's mask, its colours are unlike the rest of the mask (Bhattacharyya
    # coefficient of 16-bin Lab histograms at most hand_inside_seed_max_colour), the depth sensor measures it at
    # least hand_min_depth_contrast in front of its surroundings, at least hand_inside_seed_min_skin of its pixels
    # are skin-like (cues.skin), and the object resolved again without it keeps its taps and
    # hand_inside_seed_min_kept of the mask (pixels of the mask kept, not area). Measured at the seed frames: the
    # swallowed hands 0.26 of the mask, colour 0.00, 0.20 m in front; the detector's 'hand' on a real standing duck
    # 0.11, colour 0.58, 0.008 m, 0 % skin; on a real toy (bedsheet) the whole mask, 5 % skin; the real hand of the
    # in-hand duck (outside the mask there) 52 % skin and colour 0.42 against the duck, so a real hand swallowed by
    # a yellow duck's mask would score about that: the colour limit lies between 0.42 and 0.58, on one
    # measurement each. A separation always asks for review (run_tracker), so a wrong one is put to the user.
    # Colour and depth only say "a distinct part that stands out of the scene": a two-coloured object with a
    # protruding part passes both, and a hand gripping from below lies at the object's own depth (rendered: 0.31
    # against 0.30 m), so depth cannot separate the two; it only rules out what lies flat in the scene. Skin is
    # the strongest sign of a hand (a black hat part is too dark to count as skin), not proof of one. The rendered hands
    # of the ground-truth suite are magenta (0 % skin): their tests switch the skin test off (0). The limits lie
    # between the measurements; a choice, not a fit.
    'hand_inside_seed_max_share': .5, 'hand_inside_seed_max_colour': .5, 'hand_inside_seed_min_kept': .5,
    'hand_inside_seed_min_skin': .3,
    'detector_threshold': .3, 'detector_text_threshold': .25,
    # Seed and review-tap resolution (Models.seed_mask) reuses these identity settings.
    'proposal_max_fraction': .8, 'proposal_min_quality': .65, 'seed_extent_ratio': 1.5,
    'depth_min_samples': 16, 'depth_max_spread_m': .25,
    # A tap that selects the scene beside an object (identity.py has the measurement).
    'seed_scene_fraction': .6, 'seed_scene_borders': 3, 'seed_max_raggedness': 40., 'seed_max_outlines': 50,
    'seed_near_miss': .025, 'seed_near_max_fraction': .35, 'seed_near_min_step_m': .01,
    # Guards. Presence uses SAM's object-score logit; the others mark a frame uncertain.
    # Colour agreement: correct masks of a newly seen, differently lit side scored 0.45-0.60 on a
    # real capture (seed colours only); the empty sheet, an unseen hand or another object ~0.
    'presence_logit': 0., 'min_visible_fraction': .002, 'guard_object_colour': .3,
    'area_window': 10, 'area_jump': 2.5,
    'depth_slack_m': .06, 'depth_max_speed_m_s': 1., 'depth_spread_multiplier': 3.,
    'contact_band_px': 3., 'no_hand_band_px': 8., 'review_spread_count': 12,
    # The report asks for the user only when the result needs it: fewer usable frames than this
    # share of those showing the object, or an uncertain stretch longer than this. A few
    # uncertain frames are simply left out of reconstruction (jobs.auto_review_revision).
    'review_min_usable_fraction': .9, 'review_max_uncertain_s': 2.,
    # Working labels of usable frames from SAM on a full-resolution crop of the object
    # (refine_masks.py) instead of the upsampled tracking mask. Off: measured on synthetic
    # recordings with true masks, the refined outline is not consistently nearer to truth
    # (1.25 -> 1.33 working px at 1920 x 1440, 0.69 -> 0.59 at 1280 x 960).
    'refine_working_masks': False,
}


def tracker_config(overrides=None):
    cfg = copy.deepcopy(TRACKER_CONFIG)
    if overrides:
        unknown = set(overrides) - set(cfg)
        if unknown:
            raise ValueError(f'Unknown tracker settings: {sorted(unknown)}')
        cfg.update(copy.deepcopy(overrides))
    if cfg['colour_bins'] not in (8, 16, 32) or not 0 < cfg['colour_background_rate'] <= 1:
        raise ValueError('Invalid colour model settings')
    if (cfg['area_jump'] <= 1 or cfg['max_conditioning_frames'] < 1 or cfg['hand_detect_every'] < 0
            or cfg['work_side'] < 64 or cfg['prior_max_gap'] < 0):
        raise ValueError('Invalid tracker settings')
    return cfg


def identity_settings(config):
    """The identity config that Models.seed_mask and depth_statistics expect, with the
    settings both share taken from the tracker config."""
    return config_with({k: v for k, v in config.items() if k in IDENTITY_CONFIG and k != 'version'})


def progress(fraction, text):
    print(f'@@progress {fraction:.4f} {text}', flush=True)


def _dilate(mask, px):
    px = int(px)
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)).astype(bool) if px > 0 else mask


def interior_point(mask):
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(distance.argmax(), mask.shape)
    return [float(x), float(y)]


class ColourModel:
    """Discriminative Lab colour model. The object histogram is fixed by trusted masks (seed,
    review taps); the background adapts to every accepted frame, so a hand that appears
    later is learnt as background from its pixels away from the target."""

    def __init__(self, rgb, mask, config, scale=1.):
        # ``scale``: working-grid px per full-resolution px (the margin is a full-resolution width).
        self.cfg, self.bins = config, config['colour_bins']
        self.margin = max(1, round(config['colour_margin_px'] * scale))
        q = self._quantise(rgb)
        self.object = self._hist(q, mask)
        self.background = self._hist(q, ~_dilate(mask, self.margin))

    def _quantise(self, rgb):
        q = (cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2LAB) // (256 // self.bins)).astype(np.int64)
        return (q[..., 0] * self.bins + q[..., 1]) * self.bins + q[..., 2]

    def _hist(self, q, mask):
        return np.bincount(q[mask], minlength=self.bins ** 3).astype(float)

    def add_object(self, rgb, mask, weight=1.):
        self.object += weight * self._hist(self._quantise(rgb), mask)

    def update(self, rgb, mask):
        h = self._hist(self._quantise(rgb), ~_dilate(mask, self.margin))
        if h.sum():
            rate = self.cfg['colour_background_rate']
            self.background = (1 - rate) * self.background + rate * h * self.background.sum() / h.sum()

    def _probability(self, hist):
        # Smoothing in proportion to each histogram's own mass: a colour neither histogram
        # has seen gets the same probability under both, i.e. NO object evidence. Equal
        # absolute pseudocounts would favour the smaller (object) histogram's unseen bins.
        total, eps = max(hist.sum(), 1.), self.cfg['colour_smoothing']
        return (hist + eps * total / hist.size) / (total * (1 + eps))

    def log_ratio(self, rgb):
        """Per-pixel log P(colour | object) - log P(colour | background); 0 for unseen colours."""
        return self.evaluate(rgb)[0]

    def evaluate(self, rgb):
        """(log ratio, novelty) from one quantisation. Novelty: colours the background model gives
        less than ``novelty_ratio`` of the uniform probability and that are not object-coloured
        (something new entered the view, e.g. a hand)."""
        q = self._quantise(rgb)
        background = self._probability(self.background)
        table = np.log(self._probability(self.object)) - np.log(background)
        ratio = table[q]
        novel = (background * background.size < self.cfg['novelty_ratio'])[q] & (ratio <= self.cfg['colour_tau'])
        return ratio, novel


def completion_candidate(mask, log_ratio, config, hand=None):
    """Object-coloured pixels connected to ``mask`` that it leaves out, or None.

    Only pixels within ``complete_window_ratio`` of the mask's bbox count, never the hand.
    Returns (grown, points, box): the grown pixels beyond a 2 px rim of the mask, positive
    points for the mask and each significant grown part, and the box of their union.
    """
    if not mask.any():
        return None
    coloured = log_ratio > config['colour_tau']
    coloured = cv2.morphologyEx(coloured.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    if hand is not None and hand.any():
        coloured &= ~_dilate(hand, 3)
    ys, xs = np.nonzero(mask)
    pad_y, pad_x = int((np.ptp(ys) + 1) * config['complete_window_ratio']), int((np.ptp(xs) + 1) * config['complete_window_ratio'])
    window = np.zeros_like(mask)
    window[max(0, ys.min() - pad_y):ys.max() + pad_y + 1, max(0, xs.min() - pad_x):xs.max() + pad_x + 1] = True
    count, components = cv2.connectedComponents(((coloured & window) | mask).astype(np.uint8), connectivity=8)
    touching = np.unique(components[mask])
    grown = np.isin(components, touching[touching > 0]) & ~_dilate(mask, 2)
    area = mask.sum()
    if grown.sum() < config['complete_min_fraction'] * area:
        return None
    points = [interior_point(mask)]
    count, parts, stats, _ = cv2.connectedComponentsWithStats(grown.astype(np.uint8))
    for j in range(1, count):
        if stats[j, cv2.CC_STAT_AREA] >= config['complete_part_fraction'] * area:
            points.append(interior_point(parts == j))
    yy, xx = np.nonzero(mask | grown)
    box = [float(xx.min()) - 4, float(yy.min()) - 4, float(xx.max()) + 4, float(yy.max()) + 4]
    return grown, points, box


def verify_completion(result, mask, grown, config):
    """A completion keeps the tracked mask, covers the grown part and does not spill beyond them."""
    keep = (result & mask).sum() / max(mask.sum(), 1)
    cover = (result & grown).sum() / max(grown.sum(), 1)
    outside = (result & ~_dilate(mask | grown, 4)).sum() / max(result.sum(), 1)
    ok = keep >= config['complete_keep_mask'] and cover >= config['complete_cover_grown'] and outside <= config['complete_max_outside']
    return bool(ok), {'keep': round(float(keep), 3), 'cover': round(float(cover), 3), 'outside': round(float(outside), 3),
                      'grown_px': int(grown.sum())}


def hand_is_target(hand, target, log_ratio, config):
    """A detector 'hand' that overlaps the tracked target or mostly looks like it IS the target
    (e.g. a dark glossy part); it must never become the occluder object."""
    if not hand.any():
        return True
    if target is not None and target.any() and (hand & _dilate(target, 4)).sum() > config['hand_object_overlap'] * hand.sum():
        return True
    return log_ratio is not None and float((log_ratio[hand] > config['colour_tau']).mean()) > config['hand_object_colour']


def _lab_histogram(rgb, mask, bins):
    lab = (cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[mask] // (256 // bins)).astype(np.int64)
    counts = np.bincount((lab[:, 0] * bins + lab[:, 1]) * bins + lab[:, 2], minlength=bins ** 3).astype(float)
    return counts / max(1., counts.sum())


def hand_inside_seed(hand, seed, taps, rgb, depth, valid, config):
    """A detector 'hand' that the seed tap's mask swallowed, rather than a part of the target: see
    hand_inside_seed_max_share. ``taps`` are the object taps (x, y) in ``rgb`` pixels. Without a depth
    measurement there is no override."""
    if not hand.any() or not seed.any() or hand_is_scene(hand, config):
        return False
    h, w = hand.shape
    near = _dilate(hand, 3)
    if any(near[min(h - 1, max(0, int(round(y)))), min(w - 1, max(0, int(round(x))))] for x, y in taps):
        return False
    if (hand & seed).sum() > config['hand_inside_seed_max_share'] * seed.sum():
        return False
    rest = seed & ~_dilate(hand, 3)
    if not rest.any():
        return False
    bins = config['colour_bins']
    if float(np.sqrt(_lab_histogram(rgb, hand, bins) * _lab_histogram(rgb, rest, bins)).sum()) > config['hand_inside_seed_max_colour']:
        return False
    if config['hand_inside_seed_min_skin'] > 0 and             float(cues.skin(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[hand], config).mean()) < config['hand_inside_seed_min_skin']:
        return False
    contrast = depth_contrast(hand, depth, valid)
    return contrast is not None and contrast >= config['hand_min_depth_contrast']


def depth_contrast(mask, depth, valid=None):
    """Median depth of the ring around ``mask`` minus the median inside it (m; positive when the
    region stands in front of its surroundings), on the depth map's grid. None if unmeasured."""
    if depth is None or not mask.any():
        return None
    depth = np.asarray(depth)
    small = labels.resize_nearest(mask, (depth.shape[1], depth.shape[0]))
    good = np.isfinite(depth) & (depth > 0)
    if valid is not None:
        good &= np.asarray(valid, bool)
    inside = cv2.erode(small.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & good
    ring = _dilate(small, 6) & ~_dilate(small, 2) & good
    if inside.sum() < 8 or ring.sum() < 8:
        return None
    return float(np.median(depth[ring]) - np.median(depth[inside]))


def hand_is_scene(hand, config):
    """A detected 'hand' as large as a part of the scene (a table, a wall, a sheet): see hand_scene_fraction."""
    share = float(hand.mean())
    return share >= config['hand_scene_fraction'] or (
        share >= config['hand_scene_border_fraction'] and _borders(hand) >= config['hand_scene_borders'])


def hand_is_occluder(hand, depth, valid, config):
    """Depth evidence that a detected 'hand' stands in front of the scene (no depth: no veto)."""
    contrast = depth_contrast(hand, depth, valid)
    return contrast is None or contrast >= config['hand_min_depth_contrast']


def regions(mask, min_px, occluder=None, bridge_px=0., *, rel_area=0., gap_px=0.):
    """Significant connected regions; pieces split by fingers are joined through the occluder.

    With ``rel_area``/``gap_px`` a piece other than the largest counts only if it holds at least
    ``rel_area`` of the largest AND lies farther than ``gap_px`` from it: a thin part that SAM
    separates by a few pixels (a strand, a hat brim) is still the object."""
    joined = mask.copy()
    if occluder is not None and occluder.any():
        joined |= cv2.distanceTransform((~occluder).astype(np.uint8), cv2.DIST_L2, 5) <= bridge_px
    count, components = cv2.connectedComponents(joined.astype(np.uint8), connectivity=8)
    sizes = np.bincount(components[mask], minlength=count)
    significant = [j for j in range(1, count) if sizes[j] >= min_px]
    if len(significant) <= 1 or (rel_area <= 0 and gap_px <= 0):
        return len(significant)
    main = max(significant, key=lambda j: sizes[j])
    distance = cv2.distanceTransform((components != main).astype(np.uint8), cv2.DIST_L2, 5)
    far = [j for j in significant if j != main and sizes[j] >= rel_area * sizes[main]
           and float(distance[components == j].min()) > gap_px]
    return 1 + len(far)


class Guard:
    """Per-direction frame status from cheap, independent evidence. Only accepted frames
    move the area window and the depth reference."""

    def __init__(self, config, scale=1.):
        # ``scale``: working-grid px per full-resolution px; masks given to judge are on that grid.
        self.cfg, self.scale = config, scale
        self.identity = identity_settings({**config, 'contact_band_px': config['contact_band_px'] * scale})
        self.areas = deque(maxlen=config['area_window'])
        self.depth = None   # (t, median, spread, timing uncertainty)

    def judge(self, mask, logit, log_ratio, hand, t, depth=None, valid=None, timing_uncertainty_s=0., *,
              prior=None, entering=False, ignore_colour=False, commit=True):
        """``prior``: the flow-carried expected mask (area reference when present). ``entering``:
        the target was absent on the previous frame, so presence needs stronger colour evidence;
        a weak entry is absence, not an uncertain object. ``ignore_colour``: judge everything but
        colour (a re-entry candidate showing a side never seen). ``commit=False``: do not move the
        area window and depth reference (``accept(self.pending)`` does it later)."""
        cfg = self.cfg
        area = float(mask.mean())
        scores = {'object_logit': None if logit is None else round(float(logit), 3), 'area': area}
        self.pending = None
        if (logit is not None and logit <= cfg['presence_logit']) or area < cfg['min_visible_fraction']:
            return 'lost', 'absent', scores
        agreement = float((log_ratio[mask] > 0).mean())
        scores['colour_agreement'] = round(agreement, 3)
        if entering and not ignore_colour and (agreement < cfg['enter_colour_agreement']
                                               or (logit is not None and logit < cfg['enter_logit'])):
            return 'lost', 'weak_entry', scores
        median = float(np.median(self.areas)) if self.areas else area
        reference = float(prior.mean()) if prior is not None and prior.any() else median
        scores['area_median'] = median
        z = spread = None
        if depth is not None:
            z, spread = depth_statistics(mask, depth, valid, self.identity)
        scores.update(depth=z, depth_spread=spread)
        gap = cfg['fragment_gap_ratio'] * float(np.hypot(*mask.shape))
        continuity = cues.iou(mask, prior) if prior is not None and prior.any() else None
        if continuity is not None:
            scores['continuity'] = round(continuity, 3)
        colour_ok = agreement >= cfg['guard_object_colour'] or ignore_colour
        if (not colour_ok and continuity is not None and continuity >= cfg['continuity_iou']
                and (logit is None or logit >= cfg['enter_logit'])):
            # Same place, same shape, SAM sure: a newly seen side, not another object. Only the
            # colour check is waived; every other guard still applies.
            scores['by_continuity'] = colour_ok = True
        reason = 'accepted'
        if not colour_ok:
            reason = 'colour'
        elif not 1 / cfg['area_jump'] <= area / max(reference, 1e-12) <= cfg['area_jump']:
            reason = 'area_jump'
        elif regions(mask, cfg['min_visible_fraction'] * mask.size, hand, (cfg['contact_band_px'] + 2) * self.scale,
                     rel_area=cfg['fragment_rel_area'], gap_px=gap) > 1:
            reason = 'fragmented'
        elif spread is not None and spread > cfg['depth_max_spread_m']:
            reason = 'depth_spread'
        elif z is not None and self.depth is not None:
            t0, z0, s0, u0 = self.depth
            bound = (cfg['depth_slack_m'] + cfg['depth_max_speed_m_s'] * (abs(t - t0) + timing_uncertainty_s + u0)
                     + cfg['depth_spread_multiplier'] * ((spread or 0) + (s0 or 0)))
            if abs(z - z0) > bound:
                reason = 'depth_jump'
        if reason != 'accepted':
            return 'uncertain', reason, scores
        self.pending = (area, t, z, spread, timing_uncertainty_s)
        if commit:
            self.accept(self.pending)
        return 'tracking', reason, scores

    def accept(self, pending):
        """Move the references to an accepted frame's (area, t, depth, spread, timing uncertainty)."""
        area, t, z, spread, timing = pending
        self.areas.append(area)
        if z is not None:
            self.depth = (t, z, spread, timing)


class TrackerModels:
    """SAM 2.1 video + image head (sharing the video frame's embeddings) and GroundingDINO.

    The driver below also accepts deterministic fake adapters with the same methods.
    """

    def __init__(self, cache_dir, config):
        load_started = time.perf_counter()
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor,
                                  Sam2VideoModel, Sam2VideoProcessor)
        # self.config is identity-shaped for the shared seed resolution; memory bounds come from tracker.
        self.torch, self.tracker, self.config = torch, config, identity_settings(config)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.dtype = torch.bfloat16 if self.device == 'cuda' else torch.float32
        def kw(model_id):
            return dict(cache_dir=cache_dir, revision=MODEL_REVISIONS[model_id])
        self.vproc = Sam2VideoProcessor.from_pretrained(SAM_ID, **kw(SAM_ID))
        self.video = Sam2VideoModel.from_pretrained(SAM_ID, **kw(SAM_ID), dtype=self.dtype).to(self.device).eval()
        self.iproc = Sam2Processor.from_pretrained(SAM_ID, **kw(SAM_ID))
        self.sam = Sam2Model.from_pretrained(SAM_ID, **kw(SAM_ID), dtype=self.dtype).to(self.device).eval()
        # The image model is a subset of the video checkpoint: every one of its weights is also in the video
        # model, with the same values. Share those tensors (its own forward code stays) instead of holding a
        # second copy on the GPU; a weight that differed in any way would keep its own copy.
        shared = dict(self.video.named_parameters())
        with torch.no_grad():
            for name, weight in self.sam.named_parameters():
                twin = shared.get(name)
                if (twin is not None and twin.shape == weight.shape and twin.dtype == weight.dtype
                        and torch.equal(twin, weight)):
                    weight.data = twin.data
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        self.gproc = AutoProcessor.from_pretrained(GDINO_ID, **kw(GDINO_ID))
        # GDINO's deformable attention remains float32.
        self.gdino = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID, **kw(GDINO_ID)).to(self.device).eval()
        if self.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        self.started = time.perf_counter()
        self.load_seconds = self.started - load_started

    # Seed and review taps resolve their object exactly as the identity driver does.
    detect = Models.detect
    seed_mask = Models.seed_mask
    _near_miss = Models._near_miss

    def image_mask(self, image, *, points=None, point_labels=None, box=None, return_alternatives=False,
                   embeddings=None):
        args = {}
        if points:
            args.update(input_points=[[points]], input_labels=[[point_labels]])
        if box is not None:
            args['input_boxes'] = [[box]]
        inputs = self.iproc(images=Image.fromarray(image), return_tensors='pt', **args).to(self.device)
        if embeddings is not None:
            inputs.pop('pixel_values')
            args = {'image_embeddings': embeddings}
        else:
            inputs['pixel_values'] = inputs['pixel_values'].to(self.dtype)
            args = {}
        with self.torch.inference_mode():
            out = self.sam(**inputs, **args, multimask_output=box is None)
        scores = out.iou_scores[0, 0].float().cpu()
        best = int(scores.argmax())
        masks = self.iproc.post_process_masks(out.pred_masks.float().cpu(), inputs.original_sizes)[0][0].numpy().astype(bool)
        if not return_alternatives:
            return masks[best], float(scores[best])
        return masks[best], float(scores[best]), [(m, float(s)) for m, s in zip(masks, scores)]

    def hands(self, image):
        """Hand candidates: GroundingDINO 'hand' boxes refined by SAM's box head."""
        return [self.image_mask(image, box=box)[0] for box in self.detect(image, 'hand')]

    def start(self, image_size, *, reverse=False):
        session = self.vproc.init_video_session(inference_device=self.device, inference_state_device=self.device,
                                                video_storage_device=self.device, processing_device=self.device,
                                                dtype=self.dtype)
        session.video_height, session.video_width = image_size
        session._hh_reverse = reverse
        return session

    def prompt(self, session, index, masks, image_size):
        """Mask prompts for this frame. All objects with new inputs go in ONE call: the processor
        assigns (rather than extends) the objects with new inputs."""
        ids = sorted(masks)
        self.vproc.add_inputs_to_inference_session(session, frame_idx=index, obj_ids=ids,
                                                  input_masks=[masks[k] for k in ids], original_size=image_size)

    def prepare(self, image):
        """A frame's model input and image-encoder features, computed ahead of its turn (call it from the
        prefetch thread). The encoder output depends on the pixels alone, so it can run while the driver is
        still judging the previous frame; it runs on its own CUDA stream with the same batch-1 kernels as
        inside the video model, so the features, and every mask after them, are bit-identical. Returns
        (frame, features, event); ``propagate`` waits for the event on the GPU, not on the CPU."""
        torch = self.torch
        if self.device != 'cuda':
            return None
        stream = getattr(self, '_side_stream', None)
        if stream is None:
            stream = self._side_stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())   # the weights were loaded on the default stream
        with torch.inference_mode(), torch.cuda.stream(stream):
            frame = self.vproc(images=Image.fromarray(image), device=self.device, return_tensors='pt').pixel_values[0]
            frame = frame.to(self.device, self.dtype)
            features = self.video.get_image_features(frame.unsqueeze(0), return_dict=True)
            features = {'vision_feats': features.fpn_hidden_states, 'vision_pos_embeds': features.fpn_position_encoding}
            event = torch.cuda.Event()
            event.record(stream)
        return frame, features, event

    def propagate(self, session, image, index, prepared=None):
        """(object mask, hand mask or None, object-presence logit) for the next frame. The hand is
        None unless SAM still finds it present: a hand that left the view is no occluder.
        ``prepared``: this frame's ``prepare`` result (features computed ahead), or None."""
        if prepared is not None:
            frame, features, event = prepared
            current = self.torch.cuda.current_stream()
            current.wait_event(event)
            # Made on the side stream, used on this one: the allocator must not reuse them early.
            frame.record_stream(current)
            for tensors in features.values():
                for tensor in tensors:
                    tensor.record_stream(current)
            # The session keeps only this frame's features (as its own cache of size 1 does); the
            # image head's embeddings() reads them from here.
            session.cache._vision_features = {index: features}
        else:
            frame = self.vproc(images=Image.fromarray(image), device=self.device, return_tensors='pt').pixel_values[0]
            frame = frame.to(self.device, self.dtype)
        with self.torch.inference_mode():
            out = self.video(inference_session=session, frame_idx=index, frame=frame,
                             reverse=session._hh_reverse)
        session._hh_frame = (index, frame)
        masks = self.vproc.post_process_masks([out.pred_masks.float()], original_sizes=[image.shape[:2]])[0]
        ids = list(out.object_ids)
        obj = masks[ids.index(1), 0].cpu().numpy().astype(bool) if 1 in ids else np.zeros(image.shape[:2], bool)
        hand = masks[ids.index(2), 0].cpu().numpy().astype(bool) if 2 in ids else None
        logits = out.object_score_logits.float().reshape(-1).cpu().numpy() if out.object_score_logits is not None else None
        logit = float(logits[ids.index(1)]) if logits is not None and 1 in ids else None
        if hand is not None and logits is not None and float(logits[ids.index(2)]) <= self.tracker['presence_logit']:
            hand = None
        self._prune(session, index)
        return obj, hand, logit

    def embeddings(self, session, index):
        """The image head's embeddings from the video session's cached backbone features."""
        cached = session.cache.get_vision_features(index)
        if cached is None:
            return None
        maps = list(cached['vision_feats'])
        maps[-1] = maps[-1] + self.sam.no_memory_embedding
        return [f.permute(1, 2, 0).view(1, -1, *size) for f, size in zip(maps, self.sam.backbone_feature_sizes)]

    def box_mask(self, session, index, image, points, box, negatives=()):
        return self.image_mask(image, points=list(points) + list(negatives),
                               point_labels=[1] * len(points) + [0] * len(negatives), box=box,
                               embeddings=self.embeddings(session, index))[0]

    def condition(self, session, index, image, mask):
        """Make a verified whole-object mask this frame's CONDITIONING memory, replacing the
        propagated prediction (discarded rather than kept as a second memory).

        HF Sam2Video stores a prompted frame as conditioning only if the object has not been
        tracked on it yet (``frames_tracked_per_obj``); this frame just was, so that record
        is cleared for the target first, else the mask would land in the expiring
        non-conditioning memory again."""
        target = session.obj_id_to_idx(1)
        for outputs in session.output_dict_per_obj.values():
            outputs['non_cond_frame_outputs'].pop(index, None)
        session.frames_tracked_per_obj[target].pop(index, None)
        self.prompt(session, index, {1: mask}, image.shape[:2])
        _, frame = session._hh_frame
        with self.torch.inference_mode():
            self.video(inference_session=session, frame_idx=index, frame=frame.to(self.device, self.dtype),
                       reverse=session._hh_reverse)
        self._prune(session, index)
        return index in session.output_dict_per_obj[target]['cond_frame_outputs']

    def forget(self, session, index):
        """Drop this frame from SAM memory (it was not accepted): every object's prediction,
        and a rejected prompt's conditioning output for the target."""
        for outputs in session.output_dict_per_obj.values():
            outputs['non_cond_frame_outputs'].pop(index, None)
        target = session.obj_id_to_idx(1)
        session.output_dict_per_obj[target]['cond_frame_outputs'].pop(index, None)
        session.mask_inputs_per_obj[target].pop(index, None)
        session.point_inputs_per_obj[target].pop(index, None)

    def _prune(self, session, index):
        """Bound memory: the current frame's pixels, recent non-conditioning outputs, and the
        first (seed) plus the most recent conditioning frames."""
        cfg, reverse = self.tracker, session._hh_reverse
        session.processed_frames = {index: session.processed_frames[index]} if index in session.processed_frames else {}
        for outputs in session.output_dict_per_obj.values():
            history = outputs['non_cond_frame_outputs']
            keep = set(sorted(history, reverse=not reverse)[:max(cfg['memory_history_frames'], self.video.num_maskmem * 2)])
            for key in [k for k in history if k not in keep]:
                del history[key]
            conditioning = outputs['cond_frame_outputs']
            keys = sorted(conditioning, reverse=reverse)
            keep = set(keys[:1] + keys[1:][-cfg['max_conditioning_frames']:])
            for key in [k for k in keys if k not in keep]:
                del conditioning[key]
        # Prompt tensors (a dense mask per prompted frame) are consumed when their frame runs; keep
        # only those of retained conditioning frames and the current frame, or they accumulate.
        for obj_idx, outputs in session.output_dict_per_obj.items():
            retained = set(outputs['cond_frame_outputs']) | {index}
            for store in (session.mask_inputs_per_obj.get(obj_idx, {}), session.point_inputs_per_obj.get(obj_idx, {})):
                for key in [k for k in store if k not in retained]:
                    del store[key]

    def resources(self):
        return {'peak_vram_bytes': int(self.torch.cuda.max_memory_allocated()) if self.device == 'cuda' else 0,
                'peak_vram_reserved_bytes': int(self.torch.cuda.max_memory_reserved()) if self.device == 'cuda' else 0,
                'device': self.device, 'dtype': str(self.dtype), 'model_seconds': time.perf_counter() - self.started,
                'model_load_seconds': self.load_seconds}

    def close(self):
        side = getattr(self, '_side_stream', None)
        if side is not None:
            side.synchronize()   # work prepared ahead still reads the weights
            self._side_stream = None
        for name in ('video', 'sam', 'gdino'):
            setattr(self, name, None)
        gc.collect()
        if self.device == 'cuda':
            self.torch.cuda.empty_cache()


def review_needs(rows, frames, config):
    """Why the result needs the user, [] when it does not. Confidently absent frames (out of view,
    lens covered) and excluded frames never count; uncertain frames are left out of
    reconstruction, so only many of them or a long stretch is worth the user's time. An absent
    stretch while an object-coloured blob of the object's size is in view (an unexplained loss)
    does count: a falsely absent object must not look like a clean result."""
    usable = sum(reconstruction_usable(r) for r in rows)
    if not usable:
        return ['no usable frame']
    present = sum(r['identity_status'] in ('tracking', 'uncertain') and not r.get('excluded') for r in rows)
    reasons = []
    if usable / max(present, 1) < config['review_min_usable_fraction']:
        reasons.append(f'only {usable} of {present} frames showing the object are usable')
    longest, start = 0., None
    lost_longest, lost_start = 0., None
    for row, frame in zip(rows, frames):
        if row['identity_status'] == 'uncertain' and not row.get('excluded'):
            start = frame['t'] if start is None else start
            longest = max(longest, frame['t'] - start)
        else:
            start = None
        if row['identity_status'] == 'lost' and row.get('scores', {}).get('unexplained'):
            lost_start = frame['t'] if lost_start is None else lost_start
            lost_longest = max(lost_longest, frame['t'] - lost_start)
        else:
            lost_start = None
    if longest > config['review_max_uncertain_s']:
        reasons.append(f'an uncertain stretch of {longest:.1f} s')
    if lost_longest > config['review_max_absent_s']:
        reasons.append(f'the object looks visible but was not followed for {lost_longest:.1f} s')
    return reasons


def proposal_score(mask, prior, coloured, config):
    """How well a candidate mask fits the location prior and the object colours: prior_weight x
    IoU(mask, prior) + (1 - prior_weight) x colour agreement x coverage of the object-coloured
    pixels near the prior (all on the working grid)."""
    if not mask.any():
        return 0.
    window = _dilate(prior, max(2, round(.25 * np.sqrt(prior.sum())))) if prior.any() else np.ones_like(mask)
    near = coloured & window
    agreement = float(coloured[mask].mean())
    coverage = float((mask & near).sum() / max(near.sum(), 1))
    w = config['prior_weight']
    return w * cues.iou(mask, prior) + (1 - w) * agreement * coverage


def prior_prompt(prior, coloured, hand, shape):
    """(positive points, box, negative points) in full-resolution pixels from the small prior:
    the prior's box (+10 %), its interior point and the interior of its object-coloured part,
    and the tracked hand's interior as a negative."""
    h, w = prior.shape
    sx, sy = shape[1] / w, shape[0] / h
    ys, xs = np.nonzero(prior)
    pad_x, pad_y = .1 * (np.ptp(xs) + 1), .1 * (np.ptp(ys) + 1)
    box = [max(0., (xs.min() - pad_x) * sx), max(0., (ys.min() - pad_y) * sy),
           min(shape[1] - 1., (xs.max() + 1 + pad_x) * sx), min(shape[0] - 1., (ys.max() + 1 + pad_y) * sy)]

    def scaled(p):
        return [(p[0] + .5) * sx - .5, (p[1] + .5) * sy - .5]
    points = [scaled(interior_point(prior))]
    core = prior & coloured
    if core.sum() >= .2 * prior.sum():
        points.append(scaled(interior_point(core)))
    negatives = [scaled(interior_point(hand))] if hand is not None and hand.sum() >= 4 else []
    return points, box, negatives


def last_seen_box(mask, grow, shape):
    """Full-resolution box of a small mask, grown by ``grow`` of its size on each side."""
    h, w = mask.shape
    sx, sy = shape[1] / w, shape[0] / h
    ys, xs = np.nonzero(mask)
    gx, gy = grow * (np.ptp(xs) + 1), grow * (np.ptp(ys) + 1)
    return [max(0., (xs.min() - gx) * sx), max(0., (ys.min() - gy) * sy),
            min(shape[1] - 1., (xs.max() + 1 + gx) * sx), min(shape[0] - 1., (ys.max() + 1 + gy) * sy)]


def object_blob(coloured, expected_area):
    """True when the largest object-coloured blob (after opening) covers ``expected_area`` px."""
    if expected_area <= 0:
        return False
    opened = cv2.morphologyEx(coloured.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    return count > 1 and int(stats[1:, cv2.CC_STAT_AREA].max()) >= expected_area


def run_tracker(job_dir, request, models):
    """Tracker-first counterpart of segment_video.run_masks with the same outputs."""
    root = Path(job_dir)
    cfg = tracker_config(request.get('tracker'))
    frames = [f for f in read_json(root / 'hh/frames.json')['frames'] if f.get('use', {}).get('track', False)]
    frames.sort(key=lambda f: (f['t'], f['id']))
    if not frames:
        raise ValueError('No tracking frames')
    ids = [f['id'] for f in frames]
    seed = request['seed']
    if int(seed['frame_id']) not in ids:
        raise ValueError('Seed frame is absent from the tracking sequence')
    corrections, spaces = request.get('corrections', {}), read_json(root / 'hh/spaces.json')
    stage = (root / request['staging']).resolve()
    if not stage.is_relative_to(root.resolve() / 'hh') or stage.is_relative_to(root.resolve() / 'hh/masks'):
        raise ValueError('Use a job-local staging directory outside immutable masks')
    stage.mkdir(parents=True, exist_ok=True)
    seed_index = ids.index(int(seed['frame_id']))
    prompt_text = request.get('prompt', '')

    def image(i):
        with Image.open(root / f'hh/track/f_{ids[i]:06d}.jpg') as im:
            return np.array(im.convert('RGB'))

    def depth_of(i):
        path = root / f'hh/depth/f_{ids[i]:06d}.npz'
        if not path.exists():
            return {}
        with np.load(path, allow_pickle=False) as d:
            return {'depth': d['depth'], 'valid': d['valid'],
                    'timing_uncertainty_s': float(d['t_unc_ms']) / 1000 if 't_unc_ms' in d else 0.}

    prepare = getattr(models, 'prepare', None)

    def load(i, ahead=False):
        rgb = image(i)
        # The next frame's encoder features are computed here, in the prefetch thread, while the
        # driver is still on the current frame (TrackerModels.prepare: bit-identical results). Frames
        # the driver will not give SAM (excluded, or unobservable and untapped) are not encoded.
        prepared = None
        if ahead and prepare is not None and not excluded(ids[i], corrections):
            tapped = i == start_index or str(ids[i]) in corrections.get('points', {})
            view, _ = cues.observability(cv2.cvtColor(cues.shrink(rgb, size), cv2.COLOR_RGB2GRAY), cfg)
            if view == 'ok' or tapped:
                prepared = prepare(rgb)
        return rgb, depth_of(i), prepared

    detector = {'calls': 0, 'by_trigger': Counter(), 'frames': []}

    def detect_hands(rgb, target, colour_ratio, depth, *, fid, trigger, as_target=None):
        """Gated hand detections: a 'hand' that is the target, or that does not stand in front of
        its surroundings (e.g. a fold of an empty sheet), never becomes the occluder. Candidates
        rejected as the target are appended to ``as_target`` when it is given."""
        detector['calls'] += 1
        detector['by_trigger'][trigger] += 1
        detector['frames'].append([fid, trigger])
        hand = np.zeros(rgb.shape[:2], bool)
        rejected = 0
        for candidate in models.hands(rgb):
            if hand_is_scene(candidate, cfg):
                events.append({'event': 'hand_rejected_as_scene', 'id': fid, 'fraction': round(float(candidate.mean()), 3),
                               'borders': _borders(candidate)})
            elif hand_is_target(candidate, target, colour_ratio, cfg):
                rejected += 1
                if as_target is not None:
                    as_target.append(candidate)
            elif not hand_is_occluder(candidate, depth.get('depth'), depth.get('valid'), cfg):
                rejected += 1
            else:
                hand |= candidate
        return (hand & ~target if target is not None else hand), rejected

    def occluder_taps(rgb, prompts):
        """The hand/occluder that review taps mark (the other taps are its negatives), or None."""
        if not any(p[2] == 'occluder' for p in prompts):
            return None
        return models.image_mask(rgb, points=[p[:2] for p in prompts],
                                 point_labels=[int(p[2] == 'occluder') for p in prompts])[0]

    def object_taps(i):
        if i != seed_index and str(ids[i]) not in corrections.get('points', {}):
            return False
        return any(p[2] == 'object' for p in _points(ids[i], corrections, seed, spaces, (1, 1), root))

    def resolve_taps(i, rgb, depth, target, colour):
        """(object, hand) for a frame with at least one OBJECT tap.

        The taps resolve their object first, so the hand detector is gated against it
        (a dark part of the target is not a hand); the object is then resolved again with
        the gated hand removed, as the identity driver's seed does."""
        prompts = _points(ids[i], corrections, seed, spaces, rgb.shape[:2], root)
        xy, signs = [p[:2] for p in prompts], [int(p[2] == 'object') for p in prompts]
        none = np.zeros(rgb.shape[:2], bool)

        note = {}

        def tap_object(hand):
            note.clear()
            obj, _ = models.seed_mask(rgb, points=xy, point_labels=signs, hand_mask=hand, prompt=prompt_text,
                                      depth=depth.get('depth'), valid=depth.get('valid'), diagnostics=note)
            return obj & ~hand
        base = tap_object(none)
        first = dict(note)          # an unresolved tap may still resolve once the hand beside it is known
        reference = base if base.any() else target
        ratio = None
        if base.any():
            ratio = (colour if colour is not None else ColourModel(rgb, base, cfg)).log_ratio(rgb)
        as_target = []
        hand, rejected = detect_hands(rgb, reference, ratio, depth, fid=ids[i], trigger='tap', as_target=as_target)
        if rejected:
            events.append({'event': 'hand_rejected_as_target', 'id': ids[i], 'count': rejected})
        marked = occluder_taps(rgb, prompts)
        if marked is not None:
            hand |= marked
        obj = tap_object(hand) if hand.any() else base
        if i == start_index and base.any() and as_target:
            # A hand that the tap's own mask swallowed (hand_inside_seed_max_share). Only at the seed: there
            # the sessions, the colour model and the guards are made from the result; later the target's memory
            # already holds whatever the seed held.
            taps = [p[:2] for p in prompts if p[2] == 'object']
            inside = [c for c in as_target if hand_inside_seed(c, base, taps, rgb, depth.get('depth'),
                                                               depth.get('valid'), cfg)]
            if inside:
                separated = hand | np.logical_or.reduce(inside)
                again = tap_object(separated)
                kept = float((again & base).sum()) / float(base.sum())     # of the tap's own mask, not area
                if again.any() and all(again[int(round(y)), int(round(x))] for x, y in taps if
                                       0 <= int(round(y)) < again.shape[0] and 0 <= int(round(x)) < again.shape[1])                         and kept >= cfg['hand_inside_seed_min_kept']:
                    hand, obj = separated, again
                    events.append({'event': 'hand_inside_seed', 'id': ids[i], 'count': len(inside),
                                   'hand_fraction': round(float(np.logical_or.reduce(inside).mean()), 4),
                                   'object_kept': round(kept, 3)})
                    warnings.append(f'On the seed frame {ids[i]} the tapped region also held a hand; it was separated '
                                    'from the object. Check the object and the hand in review.')
        if not obj.any():
            obj = base & ~hand
        problem = seed_problem(note if hand.any() else first)
        if problem and not obj.any():
            raise ValueError(problem)
        if obj.any() and note.get('resolved') == 'near_miss':
            events.append({'event': 'seed_near_miss', 'id': ids[i], 'distance_px': round(note['distance_px'], 1),
                           'tapped_region_fraction': round(note['region_fraction'], 3),
                           'object_fraction': round(note['fraction'], 3)})
            warnings.append(f"The tap on frame {ids[i]} landed {note['distance_px']:.0f} px beside an object, on its "
                            f"surroundings ({100 * note['region_fraction']:.0f} % of the image); the object beside "
                            'the tap was taken. Check it in review.')
        elif obj.any() and (obj.mean() >= cfg['seed_scene_fraction'] or _borders(obj) >= cfg['seed_scene_borders']):
            events.append({'event': 'seed_scene_like', 'id': ids[i], 'fraction': round(float(obj.mean()), 3),
                           'borders': _borders(obj)})
            warnings.append(f'The region selected by the tap on frame {ids[i]} covers {100 * obj.mean():.0f} % of the '
                            'image and looks like the surroundings rather than an object. If that is not what you '
                            'meant, tap farther inside the object in review.')
        return (obj if obj.any() else None), hand & ~obj

    rows, raw, events, timings, warnings = {}, {}, [], [], []
    hand_found = False
    start = time.perf_counter()
    # The sessions start at the seed tap. If review excluded the seed frame, the nearest
    # allowed frame with an object tap anchors them instead; with none, nothing can.
    start_index = seed_index
    if excluded(ids[seed_index], corrections):
        allowed = [i for i in range(len(ids)) if i != seed_index and not excluded(ids[i], corrections) and object_taps(i)]
        if not allowed:
            raise ValueError('Review excluded the seed frame and no other frame has an object tap; '
                             'tap the object on another frame')
        start_index = min(allowed, key=lambda i: (abs(i - seed_index), i))
        warnings.append(f'The seed frame was excluded; frame {ids[start_index]} anchors the target instead.')
    seed_rgb, seed_depth, _ = load(start_index)
    full_shape = seed_rgb.shape[:2]
    size = cues.work_size(full_shape, cfg['work_side'])
    scale = size[0] / full_shape[1]
    sx, sy = full_shape[1] / size[0], full_shape[0] / size[1]

    def small(mask):
        return cues.shrink(mask, size)

    seed_view, _ = cues.observability(cv2.cvtColor(cues.shrink(seed_rgb, size), cv2.COLOR_RGB2GRAY), cfg)
    if seed_view != 'ok':
        warnings.append(f'The seed frame looks {seed_view}; the tap is trusted, but check it in review.')
    seed_obj, seed_hand = resolve_taps(start_index, seed_rgb, seed_depth, None, None)
    if seed_obj is None:
        raise ValueError('The seed tap does not resolve to an object; tap the object again')
    seed_small = small(seed_obj)
    index_of = {fid: i for i, fid in enumerate(ids)}
    spread = set(np.linspace(0, len(frames) - 1, min(cfg['review_spread_count'], len(frames)), dtype=int))
    def publish(item):
        """Labels, thumbnail and review image of one tracked frame; uses no model unless masks are refined."""
        i, (frame, row) = item
        review = None
        fid = frame['id']
        obj, hand, contested = raw[fid]
        lab = labels.compose(obj, hand, contact_band_px=cfg['contact_band_px'], disagreement=contested)
        if not hand.any():
            lab = labels.widen_uncertain(lab, cfg['no_hand_band_px'])
        row, lab = apply_review_corrections(row, lab, corrections)
        row['bidirectional_checked'] = False
        row['disagreement_px'] = None
        labels.save(stage / f'labels_track/f_{fid:06d}.png', lab)
        if frame.get('use', {}).get('pose'):
            with Image.open(root / f'images/f_{fid:06d}.jpg') as im:
                working = labels.resize_nearest(lab, im.size)
                if cfg['refine_working_masks'] and reconstruction_usable(row):
                    from . import refine_masks  # it imports this module
                    refined, row['refine'] = refine_masks.working_labels(
                        np.asarray(im.convert('RGB'))[..., ::-1], obj, hand, contested, models, cfg)
                    working = working if refined is None else refined
            labels.save(stage / f'labels/f_{fid:06d}.png', working)
            row['working_label_counts'] = labels.label_counts(working)
        rgb = image(i)
        # Into the staging directory: the job's live thumbs/ and review/ change only once tracking succeeded.
        thumb = stage / f'thumbs/f_{fid:06d}.jpg'
        thumb.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(labels.overlay(rgb, lab, max_side=256)).save(thumb, quality=82)
        # Confidently absent or unobservable frames need no look; an unexplained loss does.
        confident_absence = (row['identity_status'] == 'lost' and not row.get('excluded')
                             and not row.get('scores', {}).get('unexplained'))
        kind = ('seed' if fid == int(seed['frame_id']) else 'anchor' if str(fid) in corrections.get('points', {}) else
                'reacquire' if any(e['event'] == 'reacquired' and e['id'] == fid for e in events) else
                'uncertain' if not reconstruction_usable(row) and not confident_absence else 'spread')
        if (i in spread and not confident_absence) or kind != 'spread':
            review = write_review_image(root, rgb, lab, frame, spaces, kind, request.get('camera_position', 'back'),
                                        output_dir=stage / 'review')
        return row, review

    # Labels, thumbnails and review images are written while the GPU tracks later frames: a frame is handed
    # to the publisher once its row can no longer change (it is not waiting in an entry confirmation, which
    # relabels the waiting frames). The files and rows are those of publishing everything at the end. With
    # refined working masks the models run in publish, so it stays after tracking, on this thread.
    import queue
    import threading
    ready, done, published = queue.Queue(), deque(), {}
    publisher_error = []

    ended = threading.Event()   # the publisher has read the end marker
    abandon = threading.Event()  # tracking failed: publish nothing more

    def items():
        while (item := ready.get()) is not None:
            yield item
        ended.set()

    def publisher():
        try:
            for i, row, review in ordered_map(lambda item: (item[0], *publish(item)), items(), cancel=abandon):
                published[i] = (row, review)
        except BaseException as exc:   # re-raised on the tracking thread
            publisher_error.append(exc)
            # Drain up to the end marker so the tracking thread's join returns; ordered_map may already
            # have read it (a failure among the last frames in flight), and then nothing is left to read.
            while not ended.is_set() and ready.get() is not None:
                pass
    overlap = not cfg['refine_working_masks']
    publisher_thread = threading.Thread(target=publisher, name='publish-labels', daemon=True) if overlap else None
    if publisher_thread is not None:
        publisher_thread.start()

    def release(waiting=()):
        """Hand every finished frame, except those still waiting for an entry confirmation, to the publisher."""
        if publisher_error:
            raise publisher_error[0]   # a frame could not be published: stop tracking now
        held = {e['fid'] for e in waiting}
        while overlap and done and done[0] not in held:
            fid = done.popleft()
            ready.put((index_of[fid], (frames[index_of[fid]], rows[fid])))

    step_count = 0
    accepted_areas = []
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        for reverse in (False, True):
            # Two independent directional sessions start at the anchor; the backward one never
            # inherits a forward prediction, colour update, prior or guard state.
            order = list(range(start_index, len(ids)) if not reverse else range(start_index, -1, -1))
            session = models.start(full_shape, reverse=reverse)
            colour = ColourModel(cues.shrink(seed_rgb, size), seed_small, cfg, scale)
            guard = Guard(cfg, scale)
            prior, flow = cues.LocationPrior(cfg), cues.Flow()
            target, target_small, tracklet, previous = seed_obj, seed_small, None, None
            hand_small_prev, previous_gray, sam_step = None, None, 0
            backoff, occlusion_suspect = None, False
            tentative = []   # consecutive weak entries awaiting M-of-N confirmation
            last_seen = None  # the last accepted mask (small) and its position in this direction
            pending = pool.submit(load, order[0], True)
            for position, i in enumerate(order):
                began = time.perf_counter()
                release(tentative)
                fid, frame = ids[i], frames[i]
                rgb, depth, prepared = pending.result()
                pending = pool.submit(load, order[position + 1], True) if position + 1 < len(order) else None
                if excluded(fid, corrections):
                    # Excluded or rejected frames never reach SAM memory, the colour model or the guards.
                    rows[fid] = {'id': fid, 'identity_status': 'lost', 'tracklet_id': None, 'candidate': None,
                                 'excluded': True, 'scores': {'reason': 'excluded_by_review'}}
                    raw[fid] = (np.zeros(full_shape, bool), np.zeros(full_shape, bool), None)
                    done.append(fid)
                    previous, tentative = 'lost', []
                    continue
                small_rgb = cues.shrink(rgb, size)
                gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
                view, view_stats = cues.observability(gray, cfg)
                tapped = i == start_index or str(fid) in corrections.get('points', {})
                if view != 'ok' and not tapped:
                    # Nothing to segment: no SAM call, no memory, no colour or guard update; the
                    # location prior does not survive the blackout.
                    prior.reset()
                    previous_gray, hand_small_prev, previous, tentative = None, None, 'lost', []
                    raw[fid] = (np.zeros(full_shape, bool), np.zeros(full_shape, bool), None)
                    rows[fid] = {'id': fid, 'identity_status': 'lost', 'tracklet_id': None, 'candidate': None,
                                 'scores': {'reason': 'unobservable', 'view': view, **view_stats},
                                 'direction': 'backward' if reverse else 'forward'}
                    done.append(fid)
                    timings.append(time.perf_counter() - began)
                    step_count += 1
                    progress(.9 * step_count / len(ids), f'Following target {step_count}/{len(ids)}: {view}')
                    continue
                # Compact SAM index: consecutive for observable frames, in the session's direction.
                index = start_index - sam_step if reverse else start_index + sam_step
                sam_step += 1
                motion, expected = None, None
                if previous_gray is not None:
                    back, error = flow.between(previous_gray, gray)
                    expected = prior.advance(back, error)
                    motion = cues.scene_motion(back, expected if expected is not None else target_small, cfg)
                else:
                    prior.reset()
                previous_gray = gray
                ratio, novelty = colour.evaluate(small_rgb)
                inputs, hand_prompt, anchor, background_taps = {}, None, False, []
                evidence_info = None
                if i == start_index:
                    inputs, hand_prompt, anchor = {1: seed_obj}, seed_hand, True
                elif object_taps(i):
                    obj, hand_prompt = resolve_taps(i, rgb, depth, target, colour)
                    events.append({'event': 'review_anchor', 'id': fid, 'resolved': obj is not None})
                    if obj is not None:
                        inputs, anchor = {1: obj}, True
                        colour.add_object(small_rgb, small(obj))
                        ratio, novelty = colour.evaluate(small_rgb)
                elif str(fid) in corrections.get('points', {}):
                    # Taps without an object tap correct the tracked target, never replace it:
                    # occluder taps prompt the hand, background taps trim the propagated mask.
                    prompts = _points(fid, corrections, seed, spaces, rgb.shape[:2], root)
                    hand_prompt = occluder_taps(rgb, prompts)
                    background_taps = [p[:2] for p in prompts if p[2] not in ('object', 'occluder')]
                    events.append({'event': 'review_correction', 'id': fid, 'occluder': hand_prompt is not None,
                                   'background_taps': len(background_taps)})
                else:
                    # Hand detection on evidence only (no cadence unless configured).
                    where = expected if expected is not None else target_small
                    found = cues.hand_evidence(small_rgb, novelty, where, hand_small_prev, depth.get('depth'),
                                               depth.get('valid'), motion, cfg)
                    trigger = None
                    if found is not None and hand_small_prev is not None and found[0].sum() < .5 * hand_small_prev.sum():
                        found = None  # the tracked hand explains the scene; a sliver of forearm is no new hand
                    if found is not None:
                        component, evidence_info = found
                        # Back-off: evidence that already produced no hand is not asked about
                        # again (wherever camera motion moves it) until it changes or times out.
                        if (backoff is None or position - backoff[1] > cfg['hand_backoff_frames']
                                or not cues.same_region(component, backoff[0])):
                            trigger = 'evidence'
                    if trigger is None and occlusion_suspect:
                        trigger = 'occlusion'
                    if trigger is None and cfg['hand_detect_every'] and abs(i - start_index) % cfg['hand_detect_every'] == 0:
                        trigger = 'cadence'
                    if trigger is not None:
                        full_ratio = cv2.resize(ratio.astype(np.float32), (full_shape[1], full_shape[0]),
                                                interpolation=cv2.INTER_NEAREST)
                        hand_prompt, rejected = detect_hands(rgb, target, full_ratio, depth, fid=fid, trigger=trigger)
                        if rejected:
                            events.append({'event': 'hand_rejected_as_target', 'id': fid, 'count': rejected})
                        if trigger == 'evidence':
                            # Asked once: the same evidence is not asked about again (a found hand
                            # is tracked by SAM from here; a rejected one is learnt as background).
                            backoff = (found[0], position)
                if hand_prompt is not None and hand_prompt.any():
                    inputs[2] = hand_prompt
                if inputs:
                    models.prompt(session, index, inputs, full_shape)
                obj, hand, logit = (models.propagate(session, rgb, index, prepared) if prepared is not None
                                    else models.propagate(session, rgb, index))
                hand_absent = hand is None
                hand = hand if hand is not None else np.zeros_like(obj)
                # Pixels both objects claim are neither target nor hand: UNCERTAIN in the labels.
                contested = obj & hand
                obj = obj & ~hand
                if background_taps and obj.any():
                    refined, _ = models.image_mask(rgb, points=[interior_point(obj)] + background_taps,
                                                   point_labels=[1] + [0] * len(background_taps))
                    obj = obj & refined
                hand_small = np.zeros((size[1], size[0]), bool) if hand_absent else small(hand)
                coloured = ratio > cfg['colour_tau']
                obj_small = small(obj)
                presence_logit, reprompted, prompt_info = logit, False, None
                # Location prior: a near-identical next frame must not suddenly fail.
                if not anchor and not background_taps and expected is not None and expected.any():
                    agree = cues.iou(obj_small, expected)
                    prior_colour = float(coloured[expected].mean())
                    dip = logit is not None and logit <= cfg['presence_logit']
                    rescue = prior_colour >= cfg['prior_colour_rescue']
                    if (agree < cfg['prior_iou'] and (obj_small.any() or rescue)) or (dip and rescue):
                        points, box, negatives = prior_prompt(expected, coloured, hand_small, full_shape)
                        kwargs = {'negatives': negatives} if negatives else {}
                        result = models.box_mask(session, index, rgb, points, box, **kwargs) & ~hand
                        result_small = small(result)
                        old = 0. if dip else proposal_score(obj_small, expected, coloured, cfg)
                        new = proposal_score(result_small, expected, coloured, cfg)
                        prompt_info = {'prior_iou': round(agree, 3), 'prior_colour': round(prior_colour, 3),
                                       'dip': bool(dip), 'score_sam': round(old, 3), 'score_prior': round(new, 3)}
                        if new > old + cfg['prior_margin']:
                            obj, obj_small, reprompted, presence_logit = result, result_small, True, None
                        prompt_info['accepted'] = reprompted
                completion, completed = None, False
                # Completion never overrides a review: tapped frames keep what the taps say.
                if not anchor and not background_taps and obj_small.any():
                    candidate = completion_candidate(obj_small, ratio, cfg, hand_small)
                    if candidate is not None:
                        grown, points, box = candidate
                        points = [[(x + .5) * sx - .5, (y + .5) * sy - .5] for x, y in points]
                        box = [box[0] * sx, box[1] * sy, (box[2] + 1) * sx, (box[3] + 1) * sy]
                        result = models.box_mask(session, index, rgb, points, box) & ~hand
                        completed, completion = verify_completion(small(result), obj_small, grown, cfg)
                        if completed:
                            obj, obj_small = result, small(result)
                # A tap says WHICH object; its mask still faces the same guards (presence aside).
                # Coming back with no recent accepted mask (no location prior) needs stronger
                # evidence than staying present: SAM's hallucinated masks on empty views scored
                # logits 1.4-2.3 on a real capture, tracked frames 5-10.
                entering = previous != 'tracking' and expected is None and not anchor
                status, reason, scores = guard.judge(obj_small, None if anchor else presence_logit, ratio, hand_small,
                                                     frame['t'], **depth, prior=expected, entering=entering)
                # Re-entry without colour evidence (a side never seen yet): track-before-confirm. A
                # candidate SAM keeps finding for confirm_frames consecutive frames, of the usual
                # object size and stable in shape, is the object; the waiting frames are then
                # relabelled (fixed-lag decision). Hallucinated masks are small or unstable.
                typical = float(np.median(accepted_areas[-30:])) if accepted_areas else float(seed_small.sum())
                plausible = (status == 'lost' and reason == 'weak_entry' and logit is not None
                             and logit >= cfg['enter_logit'] and typical > 0
                             and 1 / cfg['area_jump'] <= obj_small.sum() / typical <= cfg['area_jump'])
                if plausible:
                    # Every guard but colour must hold (not committed until confirmed).
                    check, check_reason, _ = guard.judge(obj_small, logit, ratio, hand_small, frame['t'], **depth,
                                                         ignore_colour=True, commit=False)
                    plausible = check == 'tracking'
                    scores['entry_check'] = check_reason
                reseeded = False
                if (not plausible and status == 'lost' and reason in ('absent', 'weak_entry') and not anchor
                        and last_seen is not None and position - last_seen['position'] <= cfg['reseed_max_frames']):
                    # The object was here a moment ago: ask SAM what is at its last place now. It may
                    # come back showing a side SAM's memory and the colour model have never seen.
                    box = last_seen_box(last_seen['small'], cfg['reseed_grow'], full_shape)
                    embeddings = models.embeddings(session, index) if hasattr(models, 'embeddings') else None
                    candidate, quality = models.image_mask(rgb, box=box, **({'embeddings': embeddings} if embeddings is not None else {}))
                    candidate = candidate & ~hand
                    candidate_small = small(candidate)
                    info = {'quality': round(float(quality), 3)}
                    sized = typical > 0 and 1 / cfg['area_jump'] <= candidate_small.sum() / typical <= cfg['area_jump']
                    ok = quality >= cfg['reseed_weak_quality'] and sized
                    if ok:
                        skin_share = float(cues.skin(cv2.cvtColor(small_rgb, cv2.COLOR_RGB2YCrCb), cfg)[candidate_small].mean())
                        contrast = depth_contrast(candidate, depth.get('depth'), depth.get('valid'))
                        info.update(skin=round(skin_share, 3), depth_contrast=None if contrast is None else round(contrast, 3))
                        ok = skin_share <= cfg['reseed_max_skin'] and (contrast is None or contrast >= cfg['reseed_min_depth_contrast'])
                    if ok:
                        check, check_reason, _ = guard.judge(candidate_small, None, ratio, hand_small, frame['t'], **depth,
                                                             ignore_colour=True, commit=False)
                        info['check'] = check_reason
                        ok = check == 'tracking'
                    strong = bool(ok and quality >= cfg['reseed_min_quality'])
                    info['accepted'] = 'strong' if strong else 'weak' if ok else False
                    scores['reseed'] = info
                    if ok:
                        obj, obj_small, plausible, reseeded = candidate, candidate_small, True, True
                if plausible:
                    is_strong = strong if reseeded else True
                    entry = {'fid': fid, 'obj': obj, 'hand': hand, 'contested': contested, 'small': obj_small,
                             'rgb': small_rgb, 'hand_small': hand_small, 'position': position, 'pending': guard.pending,
                             'strong': is_strong}
                    adjacent = (tentative and tentative[-1]['position'] == position - 1
                                and cues.iou(obj_small, tentative[-1]['small']) >= cfg['confirm_iou'])
                    tentative = tentative + [entry] if adjacent else [entry]
                    weak_run = 0
                    for e in reversed(tentative):
                        if e['strong']:
                            break
                        weak_run += 1
                    if weak_run > cfg['max_weak_run'] or not tentative[0]['strong']:
                        # Too many weak frames in a row, or a chain that would start weak: start over.
                        tentative = [e for e in tentative[-1:] if e['strong']]
                    if is_strong and sum(e['strong'] for e in tentative) >= cfg['confirm_frames']:
                        status, reason = 'tracking', 'confirmed_entry'
                        scores['confirmed_entry'] = [e['fid'] for e in tentative]
                        for e in tentative:
                            guard.accept(e['pending'])
                        # A re-seeded object is not in SAM's memory yet: condition on it.
                        reprompted = reprompted or reseeded
                    else:
                        scores['entry_candidate'] = True
                else:
                    tentative = []
                scores['view'] = view_stats
                if prompt_info is not None:
                    scores['prior_prompt'] = prompt_info
                if evidence_info is not None:
                    scores['hand_evidence'] = evidence_info
                if completion is not None:
                    scores['completion'] = {**completion, 'accepted': completed}
                if status == 'tracking':
                    if scores.get('by_continuity'):
                        # Learn the newly seen side (never the hand or its contact band).
                        colour.add_object(small_rgb, obj_small & ~_dilate(hand_small, 2), cfg['colour_learn_weight'])
                    colour.update(small_rgb, obj_small)
                    target, target_small = obj, obj_small
                    prior.accept(obj_small)
                    accepted_areas.append(int(obj_small.sum()))
                    last_seen = {'small': obj_small, 'position': position}
                    if completed or reprompted:
                        # The verified whole object becomes memory: later frames attend to all of it.
                        scores['conditioned'] = bool(models.condition(session, index, rgb, obj))
                    if previous != 'tracking' or tracklet is None:
                        first = tentative[0]['fid'] if reason == 'confirmed_entry' else fid
                        if previous is not None and not anchor:
                            events.append({'event': 'reacquired', 'id': first, 'direction': 'backward' if reverse else 'forward'})
                        tracklet = f't{first}'
                    if reason == 'confirmed_entry':
                        for e in tentative[:-1]:
                            colour.add_object(e['rgb'], e['small'] & ~_dilate(e['hand_small'], 2), cfg['colour_learn_weight'])
                            raw[e['fid']] = (e['obj'], e['hand'], e['contested'] if e['contested'].any() else None)
                            rows[e['fid']].update(identity_status='tracking', tracklet_id=tracklet)
                            rows[e['fid']]['scores']['reason'] = 'confirmed_entry'
                        colour.add_object(small_rgb, obj_small & ~_dilate(hand_small, 2), cfg['colour_learn_weight'])
                        tentative = []
                elif anchor and i == start_index:
                    # The seed is the only identity reference: it stays memory, flagged for review.
                    if not reverse:
                        warnings.append(f'The seed mask failed the {reason} guard; check the seed frame in review.')
                else:
                    # Acceptance and memory admission are separate: a doubtful prediction (or a
                    # rejected review anchor, whose conditioning output goes too) is not SAM memory.
                    # Absent frames stay, so SAM keeps modelling the disappearance.
                    if status == 'uncertain':
                        models.forget(session, index)
                    if status == 'lost':
                        obj = np.zeros_like(obj)
                        typical = float(np.median(accepted_areas[-30:])) if accepted_areas else float(seed_small.sum())
                        # Unexplained: the object looks visible (a blob of its colours and size), or
                        # SAM keeps finding a plausible candidate that is not confirmed yet. Absence of
                        # known colours alone is no proof of absence (a side never seen).
                        scores['unexplained'] = bool(scores.get('entry_candidate') or object_blob(
                            coloured & ~hand_small, cfg['unexplained_blob_fraction'] * typical))
                # A target that suddenly shrank against its prior may be covered by an unseen hand.
                occlusion_suspect = bool(expected is not None and status != 'lost' and not hand_small.any()
                                         and obj_small.sum() < (1 - cfg['hand_occlusion_drop']) * expected.sum())
                hand_small_prev = hand_small if hand_small.any() else None
                previous = status
                if reverse and i == start_index:
                    continue  # the forward pass wrote the seed row; this only primed the backward session
                hand_found |= bool(hand.any())
                raw[fid] = (obj, hand, contested if contested.any() else None)
                rows[fid] = {'id': fid, 'identity_status': status, 'tracklet_id': tracklet if status == 'tracking' else None,
                             'candidate': 'anchor' if anchor else 'prior' if reprompted else 'propagation',
                             'scores': {**scores, 'reason': 'trusted_anchor' if anchor and status == 'tracking' else reason},
                             'direction': 'backward' if reverse else 'forward', 'sam_index': index}
                done.append(fid)
                timings.append(time.perf_counter() - began)
                step_count += 1
                progress(.9 * step_count / len(ids), f'Following target {step_count}/{len(ids)}: {status}')
            release()   # this direction is over: an unconfirmed entry stays as it is
    finally:
        pool.shutdown(wait=True)
        side = getattr(models, '_side_stream', None)
        if side is not None:
            side.synchronize()   # an encoder pass prepared ahead must end before the models can be released
        if publisher_thread is not None:
            if sys.exc_info()[0] is not None:
                abandon.set()
            ready.put(None)
            publisher_thread.join()
    if publisher_error:
        raise publisher_error[0]
    rows_list = [rows[fid] for fid in ids]
    if not hand_found:
        warnings.append('No hand was found. Object boundaries use a wider uncertain band; review hand/occluder pixels.')
    review_index = []
    if not overlap:
        # With refinement the models run in publish, which stay on this thread.
        published = dict(enumerate(ordered_map(publish, enumerate(zip(frames, rows_list)), workers=1)))
    for i in range(len(frames)):
        row, review = published[i]
        rows_list[i] = row
        if review is not None:
            review_index.append(review)
    (stage / 'review').mkdir(exist_ok=True)
    (root / 'hh/review').mkdir(parents=True, exist_ok=True)
    for entry in review_index:
        shutil.copy2(stage / 'review' / entry['image'], root / 'hh/review' / entry['image'])
    atomic_json(root / 'hh/review/index.json', review_index)
    shutil.copy2(root / 'hh/review/index.json', stage / 'review/index.json')
    (stage / 'thumbs').mkdir(exist_ok=True)
    (root / 'hh/seg/thumbs').mkdir(parents=True, exist_ok=True)
    for frame in frames:
        name = f'f_{frame["id"]:06d}.jpg'
        shutil.copy2(stage / 'thumbs' / name, root / 'hh/seg/thumbs' / name)
    review_reasons = review_needs(rows_list, frames, cfg)
    if any(e['event'] == 'hand_inside_seed' for e in events):
        # Colour, depth and skin say "a distinct, skin-like part that stands out", not "a hand": a skin-coloured
        # part of the object would pass too. The separation is therefore always put to the user.
        review_reasons.append('a hand was separated from the tapped object on the seed frame')
    needs_review = bool(review_reasons)
    counts = dict(Counter(row['identity_status'] for row in rows_list))
    elapsed = time.perf_counter() - start
    resources = models.resources()
    resources.update(seconds=elapsed, seconds_per_frame=elapsed / len(frames), frame_seconds=timings)
    report = {'version': 1, 'segmenter': 'tracker', 'status': 'needs_review' if needs_review else 'ok',
              'review_reasons': review_reasons,
              'identity_config': cfg, 'identity_calibration': 'provisional', 'model_revisions': MODEL_REVISIONS,
              'frames': rows_list, 'counts': counts, 'warnings': warnings, 'corrections': corrections,
              'resources': resources,
              'detector': {'calls': detector['calls'], 'by_trigger': dict(detector['by_trigger']),
                           'frames': detector['frames']}}
    validate_report(report)
    atomic_json(stage / 'report.json', report)
    with (stage / 'events.jsonl').open('w', encoding='utf-8') as stream:
        for event in events:
            stream.write(json.dumps(event, allow_nan=False) + '\n')
    progress(1., f'Masks complete: {counts}; {resources["seconds_per_frame"]:.3f} s/frame')
    return report
