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
"""
from __future__ import annotations

from collections import Counter, deque
import copy
import gc
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image

from . import labels
from .identity import IDENTITY_CONFIG, config_with, depth_statistics
from .masks import (MODEL_REVISIONS, apply_review_corrections, excluded, read_json, reconstruction_usable,
                    validate_report, write_review_image)
from .provenance import atomic_json
from .segment_video import GDINO_ID, SAM_ID, Models, _points


TRACKER_CONFIG = {
    'version': 'tracker-v1',
    # Colour model: Lab histogram bins per channel, object log-likelihood-ratio threshold,
    # background adaptation rate per accepted frame and the margin kept clear of the target.
    'colour_bins': 16, 'colour_tau': 1.0, 'colour_background_rate': .1, 'colour_margin_px': 15,
    'colour_smoothing': .05,
    # Completion: grown pixels beyond the mask (fraction of its area) that trigger a check, the
    # search window (fraction of the mask's bbox on each side), and the verification limits.
    'complete_min_fraction': .03, 'complete_window_ratio': .5, 'complete_part_fraction': .01,
    'complete_keep_mask': .85, 'complete_cover_grown': .5, 'complete_max_outside': .1,
    'max_conditioning_frames': 4, 'memory_history_frames': 16,
    # Hand: detection cadence and the gates that keep a 'hand' box off the target.
    'hand_detect_every': 15, 'hand_object_overlap': .2, 'hand_object_colour': .5,
    # A detected hand is an occluder IN FRONT of what surrounds it (measured on the first real
    # capture: real hands 0.10-0.15 m nearer than their surroundings, 51 of 58 >= 0.05 m;
    # false 'hands' on an empty sheet 0-0.04 m or behind). Without depth there is no veto.
    'hand_min_depth_contrast': .05,
    'detector_threshold': .3, 'detector_text_threshold': .25,
    # Seed and review-tap resolution (Models.seed_mask) reuses these identity settings.
    'proposal_max_fraction': .8, 'proposal_min_quality': .65, 'seed_extent_ratio': 1.5,
    'depth_min_samples': 16, 'depth_max_spread_m': .25,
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
    if cfg['area_jump'] <= 1 or cfg['max_conditioning_frames'] < 1 or cfg['hand_detect_every'] < 1:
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

    def __init__(self, rgb, mask, config):
        self.cfg, self.bins = config, config['colour_bins']
        q = self._quantise(rgb)
        self.object = self._hist(q, mask)
        self.background = self._hist(q, ~_dilate(mask, config['colour_margin_px']))

    def _quantise(self, rgb):
        q = (cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2LAB) // (256 // self.bins)).astype(np.int64)
        return (q[..., 0] * self.bins + q[..., 1]) * self.bins + q[..., 2]

    def _hist(self, q, mask):
        return np.bincount(q[mask], minlength=self.bins ** 3).astype(float)

    def add_object(self, rgb, mask):
        self.object += self._hist(self._quantise(rgb), mask)

    def update(self, rgb, mask):
        h = self._hist(self._quantise(rgb), ~_dilate(mask, self.cfg['colour_margin_px']))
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
        table = np.log(self._probability(self.object)) - np.log(self._probability(self.background))
        return table[self._quantise(rgb)]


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


def hand_is_occluder(hand, depth, valid, config):
    """Depth evidence that a detected 'hand' stands in front of the scene (no depth: no veto)."""
    contrast = depth_contrast(hand, depth, valid)
    return contrast is None or contrast >= config['hand_min_depth_contrast']


def regions(mask, min_px, occluder=None, bridge_px=0.):
    """Significant connected regions; pieces split by fingers are joined through the occluder."""
    joined = mask.copy()
    if occluder is not None and occluder.any():
        joined |= cv2.distanceTransform((~occluder).astype(np.uint8), cv2.DIST_L2, 5) <= bridge_px
    count, components = cv2.connectedComponents(joined.astype(np.uint8), connectivity=8)
    sizes = np.bincount(components[mask], minlength=count)
    return int((sizes[1:] >= min_px).sum())


class Guard:
    """Per-direction frame status from cheap, independent evidence. Only accepted frames
    move the area window and the depth reference."""

    def __init__(self, config):
        self.cfg, self.identity = config, identity_settings(config)
        self.areas = deque(maxlen=config['area_window'])
        self.depth = None   # (t, median, spread, timing uncertainty)

    def judge(self, mask, logit, log_ratio, hand, t, depth=None, valid=None, timing_uncertainty_s=0.):
        cfg = self.cfg
        area = float(mask.mean())
        scores = {'object_logit': None if logit is None else round(float(logit), 3), 'area': area}
        if (logit is not None and logit <= cfg['presence_logit']) or area < cfg['min_visible_fraction']:
            return 'lost', 'absent', scores
        agreement = float((log_ratio[mask] > 0).mean())
        scores['colour_agreement'] = round(agreement, 3)
        median = float(np.median(self.areas)) if self.areas else area
        scores['area_median'] = median
        z = spread = None
        if depth is not None:
            z, spread = depth_statistics(mask, depth, valid, self.identity)
        scores.update(depth=z, depth_spread=spread)
        reason = 'accepted'
        if agreement < cfg['guard_object_colour']:
            reason = 'colour'
        elif not 1 / cfg['area_jump'] <= area / max(median, 1e-12) <= cfg['area_jump']:
            reason = 'area_jump'
        elif regions(mask, cfg['min_visible_fraction'] * mask.size, hand, cfg['contact_band_px'] + 2) > 1:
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
        self.areas.append(area)
        if z is not None:
            self.depth = (t, z, spread, timing_uncertainty_s)
        return 'tracking', reason, scores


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

    def propagate(self, session, image, index):
        """(object mask, hand mask or None, object-presence logit) for the next frame. The hand is
        None unless SAM still finds it present: a hand that left the view is no occluder."""
        frame = self.vproc(images=Image.fromarray(image), device=self.device, return_tensors='pt').pixel_values[0]
        with self.torch.inference_mode():
            out = self.video(inference_session=session, frame_idx=index, frame=frame.to(self.device, self.dtype),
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

    def box_mask(self, session, index, image, points, box):
        return self.image_mask(image, points=points, point_labels=[1] * len(points), box=box,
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

    def resources(self):
        return {'peak_vram_bytes': int(self.torch.cuda.max_memory_allocated()) if self.device == 'cuda' else 0,
                'peak_vram_reserved_bytes': int(self.torch.cuda.max_memory_reserved()) if self.device == 'cuda' else 0,
                'device': self.device, 'dtype': str(self.dtype), 'model_seconds': time.perf_counter() - self.started,
                'model_load_seconds': self.load_seconds}

    def close(self):
        for name in ('video', 'sam', 'gdino'):
            setattr(self, name, None)
        gc.collect()
        if self.device == 'cuda':
            self.torch.cuda.empty_cache()


def review_needs(rows, frames, config):
    """Why the result needs the user, [] when it does not. Confidently absent frames (out of view,
    lens covered) and excluded frames never count; uncertain frames are left out of
    reconstruction, so only many of them or a long stretch is worth the user's time."""
    usable = sum(reconstruction_usable(r) for r in rows)
    if not usable:
        return ['no usable frame']
    present = sum(r['identity_status'] in ('tracking', 'uncertain') and not r.get('excluded') for r in rows)
    reasons = []
    if usable / max(present, 1) < config['review_min_usable_fraction']:
        reasons.append(f'only {usable} of {present} frames showing the object are usable')
    longest, start = 0., None
    for row, frame in zip(rows, frames):
        if row['identity_status'] == 'uncertain' and not row.get('excluded'):
            start = frame['t'] if start is None else start
            longest = max(longest, frame['t'] - start)
        else:
            start = None
    if longest > config['review_max_uncertain_s']:
        reasons.append(f'an uncertain stretch of {longest:.1f} s')
    return reasons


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

    def detect_hands(rgb, target, colour_ratio, depth):
        """Gated hand detections: a 'hand' that is the target, or that does not stand in front of
        its surroundings (e.g. a fold of an empty sheet), never becomes the occluder."""
        hand = np.zeros(rgb.shape[:2], bool)
        rejected = 0
        for candidate in models.hands(rgb):
            if (hand_is_target(candidate, target, colour_ratio, cfg)
                    or not hand_is_occluder(candidate, depth.get('depth'), depth.get('valid'), cfg)):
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

        def tap_object(hand):
            obj, _ = models.seed_mask(rgb, points=xy, point_labels=signs, hand_mask=hand, prompt=prompt_text,
                                      depth=depth.get('depth'), valid=depth.get('valid'))
            return obj & ~hand
        base = tap_object(none)
        reference = base if base.any() else target
        ratio = None
        if base.any():
            ratio = (colour if colour is not None else ColourModel(rgb, base, cfg)).log_ratio(rgb)
        hand, rejected = detect_hands(rgb, reference, ratio, depth)
        if rejected:
            events.append({'event': 'hand_rejected_as_target', 'id': ids[i], 'count': rejected})
        marked = occluder_taps(rgb, prompts)
        if marked is not None:
            hand |= marked
        obj = tap_object(hand) if hand.any() else base
        if not obj.any():
            obj = base & ~hand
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
    seed_rgb, seed_depth = image(start_index), depth_of(start_index)
    seed_obj, seed_hand = resolve_taps(start_index, seed_rgb, seed_depth, None, None)
    if seed_obj is None:
        raise ValueError('The seed tap does not resolve to an object; tap the object again')
    step_count = 0
    for reverse in (False, True):
        # Two independent directional sessions start at the anchor; the backward one never
        # inherits a forward prediction, colour update or guard state.
        order = range(start_index, len(ids)) if not reverse else range(start_index, -1, -1)
        session = models.start(seed_rgb.shape[:2], reverse=reverse)
        colour, guard = ColourModel(seed_rgb, seed_obj, cfg), Guard(cfg)
        target, tracklet, previous = seed_obj, None, None
        for i in order:
            began = time.perf_counter()
            fid, frame = ids[i], frames[i]
            if excluded(fid, corrections):
                # Excluded or rejected frames never reach SAM memory, the colour model or the guards.
                rows[fid] = {'id': fid, 'identity_status': 'lost', 'tracklet_id': None, 'candidate': None,
                             'excluded': True, 'scores': {'reason': 'excluded_by_review'}}
                raw[fid] = (np.zeros(seed_rgb.shape[:2], bool), np.zeros(seed_rgb.shape[:2], bool), None)
                previous = 'lost'
                continue
            rgb, depth = (seed_rgb, seed_depth) if i == start_index else (image(i), depth_of(i))
            ratio = colour.log_ratio(rgb)
            inputs, hand_prompt, anchor, background_taps = {}, None, False, []
            if i == start_index:
                inputs, hand_prompt, anchor = {1: seed_obj}, seed_hand, True
            elif object_taps(i):
                obj, hand_prompt = resolve_taps(i, rgb, depth, target, colour)
                events.append({'event': 'review_anchor', 'id': fid, 'resolved': obj is not None})
                if obj is not None:
                    inputs, anchor = {1: obj}, True
                    colour.add_object(rgb, obj)
                    ratio = colour.log_ratio(rgb)
            elif str(fid) in corrections.get('points', {}):
                # Taps without an object tap correct the tracked target, never replace it:
                # occluder taps prompt the hand, background taps trim the propagated mask.
                prompts = _points(fid, corrections, seed, spaces, rgb.shape[:2], root)
                hand_prompt = occluder_taps(rgb, prompts)
                background_taps = [p[:2] for p in prompts if p[2] not in ('object', 'occluder')]
                events.append({'event': 'review_correction', 'id': fid, 'occluder': hand_prompt is not None,
                               'background_taps': len(background_taps)})
            elif abs(i - start_index) % cfg['hand_detect_every'] == 0:
                hand_prompt, rejected = detect_hands(rgb, target, ratio, depth)
                if rejected:
                    events.append({'event': 'hand_rejected_as_target', 'id': fid, 'count': rejected})
            if hand_prompt is not None and hand_prompt.any():
                inputs[2] = hand_prompt
            if inputs:
                models.prompt(session, i, inputs, rgb.shape[:2])
            obj, hand, logit = models.propagate(session, rgb, i)
            hand = hand if hand is not None else np.zeros_like(obj)
            # Pixels both objects claim are neither target nor hand: UNCERTAIN in the labels.
            contested = obj & hand
            obj = obj & ~hand
            if background_taps and obj.any():
                refined, _ = models.image_mask(rgb, points=[interior_point(obj)] + background_taps,
                                               point_labels=[1] + [0] * len(background_taps))
                obj = obj & refined
            completion, completed = None, False
            # Completion never overrides a review: tapped frames keep what the taps say.
            if not anchor and not background_taps and obj.any():
                candidate = completion_candidate(obj, ratio, cfg, hand)
                if candidate is not None:
                    grown, points, box = candidate
                    result = models.box_mask(session, i, rgb, points, box) & ~hand
                    completed, completion = verify_completion(result, obj, grown, cfg)
                    if completed:
                        obj = result
            # A tap says WHICH object; its mask still faces the same guards (presence aside).
            status, reason, scores = guard.judge(obj, None if anchor else logit, ratio, hand, frame['t'], **depth)
            if completion is not None:
                scores['completion'] = {**completion, 'accepted': completed}
            if status == 'tracking':
                colour.update(rgb, obj)
                target = obj
                if completed:
                    # The verified whole object becomes memory: later frames attend to all of it.
                    scores['conditioned'] = bool(models.condition(session, i, rgb, obj))
                if previous != 'tracking' or tracklet is None:
                    if previous is not None and not anchor:
                        events.append({'event': 'reacquired', 'id': fid, 'direction': 'backward' if reverse else 'forward'})
                    tracklet = f't{fid}'
            elif anchor and i == start_index:
                # The seed is the only identity reference: it stays memory, flagged for review.
                if not reverse:
                    warnings.append(f'The seed mask failed the {reason} guard; check the seed frame in review.')
            else:
                # Acceptance and memory admission are separate: a doubtful prediction (or a
                # rejected review anchor, whose conditioning output goes too) is not SAM memory.
                # Absent frames stay, so SAM keeps modelling the disappearance.
                if status == 'uncertain':
                    models.forget(session, i)
                if status == 'lost':
                    obj = np.zeros_like(obj)
            previous = status
            if reverse and i == start_index:
                continue  # the forward pass wrote the seed row; this only primed the backward session
            hand_found |= bool(hand.any())
            raw[fid] = (obj, hand, contested if contested.any() else None)
            rows[fid] = {'id': fid, 'identity_status': status, 'tracklet_id': tracklet if status == 'tracking' else None,
                         'candidate': 'anchor' if anchor else 'propagation',
                         'scores': {**scores, 'reason': 'trusted_anchor' if anchor and status == 'tracking' else reason},
                         'direction': 'backward' if reverse else 'forward'}
            timings.append(time.perf_counter() - began)
            step_count += 1
            progress(.9 * step_count / len(ids), f'Following target {step_count}/{len(ids)}: {status}')
    rows_list = [rows[fid] for fid in ids]
    if not hand_found:
        warnings.append('No hand was found. Object boundaries use a wider uncertain band; review hand/occluder pixels.')
    review_index = []
    spread = set(np.linspace(0, len(frames) - 1, min(cfg['review_spread_count'], len(frames)), dtype=int))
    for i, (frame, row) in enumerate(zip(frames, rows_list)):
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
            labels.save(stage / f'labels/f_{fid:06d}.png', working)
            row['working_label_counts'] = labels.label_counts(working)
        rgb = image(i)
        thumb = root / f'hh/seg/thumbs/f_{fid:06d}.jpg'
        thumb.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(labels.overlay(rgb, lab, max_side=256)).save(thumb, quality=82)
        kind = ('seed' if fid == int(seed['frame_id']) else 'anchor' if str(fid) in corrections.get('points', {}) else
                'reacquire' if any(e['event'] == 'reacquired' and e['id'] == fid for e in events) else
                'uncertain' if not reconstruction_usable(row) else 'spread')
        if i in spread or kind != 'spread':
            review_index.append(write_review_image(root, rgb, lab, frame, spaces, kind, request.get('camera_position', 'back')))
        rows_list[i] = row
    atomic_json(root / 'hh/review/index.json', review_index)
    (stage / 'review').mkdir(exist_ok=True)
    shutil.copy2(root / 'hh/review/index.json', stage / 'review/index.json')
    for entry in review_index:
        shutil.copy2(root / 'hh/review' / entry['image'], stage / 'review' / entry['image'])
    (stage / 'thumbs').mkdir(exist_ok=True)
    for frame in frames:
        name = f'f_{frame["id"]:06d}.jpg'
        shutil.copy2(root / 'hh/seg/thumbs' / name, stage / 'thumbs' / name)
    review_reasons = review_needs(rows_list, frames, cfg)
    needs_review = bool(review_reasons)
    counts = dict(Counter(row['identity_status'] for row in rows_list))
    elapsed = time.perf_counter() - start
    resources = models.resources()
    resources.update(seconds=elapsed, seconds_per_frame=elapsed / len(frames), frame_seconds=timings)
    report = {'version': 1, 'segmenter': 'tracker', 'status': 'needs_review' if needs_review else 'ok',
              'review_reasons': review_reasons,
              'identity_config': cfg, 'identity_calibration': 'provisional', 'model_revisions': MODEL_REVISIONS,
              'frames': rows_list, 'counts': counts, 'warnings': warnings, 'corrections': corrections,
              'resources': resources}
    validate_report(report)
    atomic_json(stage / 'report.json', report)
    with (stage / 'events.jsonl').open('w', encoding='utf-8') as stream:
        for event in events:
            stream.write(json.dumps(event, allow_nan=False) + '\n')
    progress(1., f'Masks complete: {counts}; {resources["seconds_per_frame"]:.3f} s/frame')
    return report
