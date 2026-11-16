"""SAM 2.1 video subprocess: ``python -m ...segment_video masks <job_dir>``.

Every prediction is made in an isolated trial session. A session is committed ONLY
after identity accepts the frame. On failure both trial and committed sessions are
discarded. Pending proposals use independent image sessions, then confirmation starts
a fresh video session on that frame. Rejected intervals are never replayed.
"""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import replace
import gc
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image

from . import labels
from .identity import (Candidate, IdentityTracker, calibration_status, config_with, depth_statistics,
                       exemplar_extent, exemplar_target_points, extract_observation, gallery_corroboration,
                       previous_extent, target_support, verified_target_points)
from .masks import (MODEL_REVISIONS, apply_review_corrections, excluded, native_to_tracking,
                    read_json, reconstruction_usable, validate_report, write_review_image)
from .provenance import atomic_json

SAM_ID, GDINO_ID, DINO_ID = tuple(MODEL_REVISIONS)


def progress(fraction, text):
    print(f'@@progress {fraction:.4f} {text}', flush=True)


class Models:
    """Real model adapter; the driver below also accepts deterministic fake adapters."""
    def __init__(self, cache_dir, config):
        load_started = time.perf_counter()
        import torch
        from transformers import (AutoProcessor, AutoModelForZeroShotObjectDetection, AutoImageProcessor,
                                  Dinov2Model, Sam2Model, Sam2Processor, Sam2VideoModel, Sam2VideoProcessor)
        self.torch, self.config = torch, config
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.dtype = torch.bfloat16 if self.device == 'cuda' else torch.float32
        def kw(model_id):
            return dict(cache_dir=cache_dir, revision=MODEL_REVISIONS[model_id])
        self.vproc = Sam2VideoProcessor.from_pretrained(SAM_ID, **kw(SAM_ID))
        self.video = Sam2VideoModel.from_pretrained(SAM_ID, **kw(SAM_ID), dtype=self.dtype).to(self.device).eval()
        self.iproc = Sam2Processor.from_pretrained(SAM_ID, **kw(SAM_ID))
        self.sam = Sam2Model.from_pretrained(SAM_ID, **kw(SAM_ID), dtype=self.dtype).to(self.device).eval()
        self.gproc = AutoProcessor.from_pretrained(GDINO_ID, **kw(GDINO_ID))
        # GDINO's deformable attention remains float32; half precision is safe for SAM/DINO.
        self.gdino = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID, **kw(GDINO_ID)).to(self.device).eval()
        self.dproc = AutoImageProcessor.from_pretrained(DINO_ID, **kw(DINO_ID))
        self.dino = Dinov2Model.from_pretrained(DINO_ID, **kw(DINO_ID), dtype=self.dtype).to(self.device).eval()
        if self.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        self.started = time.perf_counter()
        self.load_seconds = self.started - load_started

    def detect(self, image, prompt):
        inp = self.gproc(images=Image.fromarray(image), text=prompt.strip().lower().rstrip('.') + '.', return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            out = self.gdino(**inp)
        det = self.gproc.post_process_grounded_object_detection(out, inp.input_ids,
                  threshold=self.config['detector_threshold'], text_threshold=self.config['detector_text_threshold'],
                  target_sizes=[image.shape[:2]])[0]
        return [box.tolist() for box in det['boxes'].cpu()]

    def image_mask(self, image, *, points=None, point_labels=None, box=None, return_alternatives=False):
        args = {}
        if points:
            args.update(input_points=[[points]], input_labels=[[point_labels]])
        if box is not None:
            args['input_boxes'] = [[box]]
        inputs = self.iproc(images=Image.fromarray(image), return_tensors='pt', **args).to(self.device)
        inputs['pixel_values'] = inputs['pixel_values'].to(self.dtype)
        with self.torch.inference_mode():
            out = self.sam(**inputs, multimask_output=box is None)
        scores = out.iou_scores[0, 0].float().cpu()
        best = int(scores.argmax())
        masks = self.iproc.post_process_masks(out.pred_masks.float().cpu(), inputs.original_sizes)[0][0].numpy().astype(bool)
        mask = masks[best]
        if not return_alternatives:
            return mask, float(scores[best])
        return mask, float(scores[best]), [(m, float(s)) for m, s in zip(masks, scores)]

    def memory_quality(self, image, mask, occluder=None, *, observation=None, trusted=(), previous=None,
                       diagnostics=None):
        """Gallery-admission evidence for DAM4SAM's safeguards; a None ratio blocks admission.

        Point-only multimask scores can confidently select a textured PART again. Keep
        their real alternative boxes for the distractor-ratio safeguard, and measure object
        IoU with a box-conditioned head at the propagated visible extent. That box comes
        from the candidate itself, so its agreement cannot reject a merged target+neighbour
        mask: admission also needs one of SAM's point-only hypotheses at the same interior
        point (blind to the candidate's extent) to reproduce the mask, and the mask must be
        a single significant region (pieces joined through the occluder count once).
        If ONLY the candidate-box head disagrees, independent local geometry,
        measured depth plausibility and bidirectional whole-silhouette continuity
        may corroborate it instead. Point-head reproduction, region checks and
        the alternative-box ratio remain mandatory, including on this route.
        """
        cfg = self.config
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(distance.argmax(), mask.shape)
        points = [[float(x), float(y)]]
        _, _, alternatives = self.image_mask(image, points=points, point_labels=[1], return_alternatives=True)
        best = int(np.argmax([score for _, score in alternatives]))
        areas = [int(np.prod(_bbox_sides(m))) for i, (m, _) in enumerate(alternatives) if i != best and m.any()]
        alternative_area = max(areas, default=None)
        yy, xx = np.where(mask)
        box = [float(xx.min()), float(yy.min()), float(xx.max()+1), float(yy.max()+1)]
        predicted, quality = self.image_mask(image, points=points, point_labels=[1], box=box)
        agreement = cfg['memory_prediction_agreement']
        box_iou = _iou(predicted, mask)
        independent = max((_iou(m, mask) for m, _ in alternatives), default=0.)
        regions = _regions(mask, cfg['min_visible_fraction'] * mask.size, occluder, cfg['contact_band_px'] + 2)
        if diagnostics is not None:
            diagnostics.update(box_iou=box_iou, point_iou=independent, regions=regions, route='blocked')
        if independent < agreement or regions > 1:
            return quality, None
        if box_iou < agreement:
            geometry = gallery_corroboration(observation, previous, trusted, cfg)
            if diagnostics is not None:
                diagnostics['geometry'] = geometry
            if not geometry['ok']:
                return quality, None
        if diagnostics is not None:
            diagnostics['route'] = 'geometry' if box_iou < agreement else 'box_and_point'
        return quality, float(mask.sum() / alternative_area) if alternative_area else None

    def _near_miss(self, image, xy, signs, positives, hand_mask, boxes, fallback, depth, valid):
        """(mask, quality, record) for a tap that landed on the scene beside an object, else None.

        Entered only when what the tap itself selects is scene-like (most of the image, a
        region reaching three image borders, or a ragged lattice no object has) or nothing: a
        tap inside an ordinary object is never moved. Candidates are detector objects whose box-conditioned mask is compact, of
        proposal quality, one significant region, depth-plausible, and within the near-miss
        distance of every tap (a tap in a notch of the outline is nearer still). One candidate
        is the object; a candidate inside another is its part, and the whole is kept. Several
        separate candidates leave the target's identity unresolved, and so does a ragged
        lattice with no object beside the tap: record['unresolved'] ('several' / 'ragged').
        """
        cfg = self.config
        h, w = image.shape[:2]
        record = {'region_fraction': float(fallback.mean()), 'borders': _borders(fallback),
                  'raggedness': _raggedness(fallback)}
        ragged = _lattice(fallback, cfg)
        scene_like = (not fallback.any() or not all(_at(fallback, positives)) or ragged
                      or record['region_fraction'] >= cfg['seed_scene_fraction']
                      or record['borders'] >= cfg['seed_scene_borders'])
        if not scene_like:
            return None
        record['scene_like'] = True
        reach = cfg['seed_near_miss'] * w
        found = []
        for box in sorted(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1])):
            if not all(box[0]-reach <= x <= box[2]+reach and box[1]-reach <= y <= box[3]+reach for x, y in positives):
                continue
            mask, quality = self.image_mask(image, points=xy, point_labels=signs, box=box)
            mask = mask & ~hand_mask
            if not (cfg['min_visible_fraction'] <= mask.mean() <= cfg['seed_near_max_fraction']
                    and quality >= cfg['proposal_min_quality'] and not _lattice(mask, cfg)):
                continue
            mask, distance = _near_region(mask, positives, reach, cfg['min_visible_fraction'] * h * w,
                                          hand_mask, cfg['contact_band_px'] + 2)
            if mask is None:
                continue
            if depth is not None:
                near, spread = depth_statistics(mask, depth, valid, cfg)
                if spread is not None and spread > cfg['depth_max_spread_m']:
                    continue
                # Figure and ground: the object meant by a tap on its surroundings stands in front of
                # them. A neighbour level with (or behind) what was tapped is another object beside a
                # large one, and the tap stays where it is. Without depth on both there is no veto.
                width = int(round(max(2 * reach, 4 * cfg['contact_band_px'])))
                around = cv2.dilate(mask.astype(np.uint8), np.ones((2 * width + 1,) * 2, np.uint8)).astype(bool)
                behind, _ = depth_statistics(around & fallback & ~mask, depth, valid, cfg)
                if near is not None and behind is not None:
                    record.setdefault('depth_steps_m', []).append(round(behind - near, 4))
                    if behind - near < cfg['seed_near_min_step_m']:
                        continue
            found.append((mask, float(quality), distance))
        # The same object from two boxes, or a part of it, is one candidate: keep the larger.
        kept = []
        for mask, quality, distance in sorted(found, key=lambda c: -int(c[0].sum())):
            if not any((mask & other).sum() >= .8 * mask.sum() for other, _, _ in kept):
                kept.append((mask, quality, distance))
        record['candidates'] = len(kept)
        if len(kept) != 1 and (kept or ragged):
            record['unresolved'] = 'several' if kept else 'ragged'
            return np.zeros((h, w), bool), 0., record
        if not kept:
            return None, 0., record
        mask, quality, distance = kept[0]
        record.update(resolved='near_miss', distance_px=distance, fraction=float(mask.mean()))
        return mask, quality, record

    def seed_mask(self, image, *, points, point_labels, hand_mask, prompt='', depth=None, valid=None,
                  diagnostics=None):
        """Resolve the tap at object level, rather than SAM's most confident part.

        Always condition on the tap and explicit negatives, including the detected hand's
        deepest interior; hand pixels are removed even if SAM ignores the negative prompt.
        SAM's broadest plausible tap-connected point-only hypothesis fixes the object's
        extent. Insignificant disconnected islands are removed before measuring it;
        hypotheses with another significant region or implausible depth cannot set it.
        Detector boxes (prompt, then 'object') containing every tap are tried TIGHTEST
        first. The seed is the first box-conditioned mask that keeps every tap, reaches the
        proposal quality and area limits, is one significant connected region (pieces split
        by the detected hand's fingers count once, as for the gallery), keeps each
        bbox side within ``seed_extent_ratio`` of that extent (with no detected hand to
        remove, never beyond it), and passes the depth-spread veto. Otherwise the point-only
        mask is the conservative fallback, only if it still contains every tap; else no
        seed is returned and the frame needs review. No unverified region is grown.

        A tap that selects the scene instead of an object (``_near_miss``) is resolved to the
        single compact detector object beside it, or left unresolved when several qualify;
        ``diagnostics`` (a dict) then says what was done, so that the caller can tell the user.
        """
        cfg = self.config
        hand_mask = np.asarray(hand_mask, bool)
        xy, signs = list(points), list(point_labels)
        if hand_mask.any():
            distance = cv2.distanceTransform(hand_mask.astype(np.uint8), cv2.DIST_L2, 5)
            y, x = np.unravel_index(distance.argmax(), hand_mask.shape)
            xy.append([float(x), float(y)])
            signs.append(0)
        positives = [p for p, sign in zip(points, point_labels) if sign]
        h, w = image.shape[:2]
        point, point_quality, alternatives = self.image_mask(image, points=xy, point_labels=signs,
                                                             return_alternatives=True)
        point = point & ~hand_mask
        hypotheses = []
        for candidate, _ in alternatives:
            candidate = candidate & ~hand_mask
            if not candidate.any() or not all(_at(candidate, positives)):
                continue
            # Prune insignificant islands BEFORE bridging through an occluder. A
            # false hand detection on the table can otherwise attach those islands
            # to the target and still inflate the reference's bounding box.
            count, components = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=8)
            sizes = np.bincount(components[candidate], minlength=count)
            keep = sizes >= cfg['min_visible_fraction'] * h * w
            keep[0] = False
            for x, y in positives:
                keep[components[int(np.clip(round(y), 0, h-1)), int(np.clip(round(x), 0, w-1))]] = True
            candidate &= keep[components]
            candidate = _tap_region(candidate, positives, cfg['min_visible_fraction'] * h * w,
                                    hand_mask, cfg['contact_band_px'] + 2)
            if candidate is None:
                continue
            if depth is not None:
                _, spread = depth_statistics(candidate, depth, valid, cfg)
                if spread is not None and spread > cfg['depth_max_spread_m']:
                    continue
            hypotheses.append(candidate)
        extent = _bbox_sides(max(hypotheses, key=lambda m: m.sum())) if hypotheses else None
        boxes = []
        for text in dict.fromkeys([prompt, 'object']):
            if text:
                boxes += [box for box in self.detect(image, text) if box not in boxes]
        boxes = [box for box in boxes if (box[2]-box[0])*(box[3]-box[1])/(w*h) <= cfg['proposal_max_fraction']]
        detected = boxes
        boxes = [box for box in boxes if all(box[0] <= x <= box[2] and box[1] <= y <= box[3] for x, y in positives)]
        # Without a point hypothesis holding every tap no box mask can be checked: point fallback.
        for box in sorted(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1])) if extent is not None else ():
            mask, quality = self.image_mask(image, points=xy, point_labels=signs, box=box)
            mask = mask & ~hand_mask
            if not (cfg['min_visible_fraction'] <= mask.mean() <= cfg['proposal_max_fraction']
                    and quality >= cfg['proposal_min_quality'] and all(_at(mask, positives))):
                continue
            mask = _tap_region(mask, positives, cfg['min_visible_fraction'] * h * w,
                               hand_mask, cfg['contact_band_px'] + 2)
            if mask is None or _lattice(mask, cfg):
                continue
            sides = _bbox_sides(mask)
            # With no detected hand nothing removes hand pixels: never beyond the tap's object.
            upper = extent * cfg['seed_extent_ratio'] if hand_mask.any() else extent + 2 * cfg['contact_band_px']
            if np.any(sides < extent / cfg['seed_extent_ratio']) or np.any(sides > upper):
                continue
            if depth is not None:
                _, spread = depth_statistics(mask, depth, valid, cfg)
                if spread is not None and spread > cfg['depth_max_spread_m']:
                    continue
            return mask, quality
        near = self._near_miss(image, xy, signs, positives, hand_mask, detected, point, depth, valid) if positives else None
        if near is not None:
            mask, quality, record = near
            if diagnostics is not None:
                diagnostics.update(record)
            if record.get('unresolved') or record.get('resolved'):
                return mask, quality
        if not point.any() or not all(_at(point, positives)):
            return np.zeros((h, w), bool), 0.
        return point, point_quality

    def patch(self, image, mask):
        yy, xx = np.where(mask)
        if not len(xx):
            return None
        # Tight object crop; tokens outside the eroded target are never pooled. A CLS
        # token is deliberately not used as an instance embedding.
        x0, x1, y0, y1 = xx.min(), xx.max() + 1, yy.min(), yy.max() + 1
        crop, crop_mask = image[y0:y1, x0:x1], mask[y0:y1, x0:x1]
        inp = self.dproc(images=Image.fromarray(crop), do_center_crop=False, return_tensors='pt').to(self.device)
        inp['pixel_values'] = inp['pixel_values'].to(self.dtype)
        with self.torch.inference_mode():
            tokens = self.dino(**inp).last_hidden_state[0, 1:].float().cpu().numpy()
        ph, pw = inp.pixel_values.shape[-2] // self.dino.config.patch_size, inp.pixel_values.shape[-1] // self.dino.config.patch_size
        coverage = cv2.resize(crop_mask.astype(np.float32), (pw, ph), interpolation=cv2.INTER_AREA).ravel()
        keep = coverage >= self.config['patch_min_coverage']
        if not keep.any():
            return None
        pooled = tokens[keep].mean(0)
        return pooled / max(np.linalg.norm(pooled), 1e-12)

    def proposals(self, image, prompt):
        cfg, proposals = self.config, []
        if prompt:
            for box in self.detect(image, prompt):
                mask, quality = self.image_mask(image, box=box)
                proposals.append((mask, quality, 'grounding_dino'))
        h, w = image.shape[:2]
        # Class-agnostic proposals are independent of whether a name was supplied.
        for y in (np.arange(cfg['proposal_grid_side']) + .5) * h / cfg['proposal_grid_side']:
            for x in (np.arange(cfg['proposal_grid_side']) + .5) * w / cfg['proposal_grid_side']:
                mask, quality = self.image_mask(image, points=[[float(x), float(y)]], point_labels=[1])
                proposals.append((mask, quality, 'sam_grid'))
        out = []
        for mask, quality, source in sorted(proposals, key=lambda p: -p[1]):
            if not cfg['min_visible_fraction'] <= mask.mean() <= cfg['proposal_max_fraction'] or quality < cfg['proposal_min_quality']:
                continue
            if any(_iou(mask, old[0]) >= cfg['proposal_duplicate_iou'] for old in out):
                continue
            out.append((mask, quality, source))
        return out

    def new_session(self, image, object_mask, hand_mask, frame_id, *, reverse=False, start_index=0):
        # Streaming keeps only a few processed CPU frames, avoiding 900*1024² FP32 RAM.
        session = self.vproc.init_video_session(inference_device=self.device, inference_state_device='cpu',
                    video_storage_device='cpu', processing_device='cpu', dtype=self.dtype)
        session.video_height, session.video_width = image.shape[:2]
        session._hh_next_index = start_index + (-1 if reverse else 1)
        object_ids, masks = [1], [object_mask]
        if hand_mask is not None and hand_mask.any():
            object_ids.append(2)
            masks.append(hand_mask)
        # Processor assigns (rather than extends) obj_with_new_inputs. Add BOTH in
        # one call: two separate calls silently drop target's initial conditioning.
        self.vproc.add_inputs_to_inference_session(session, frame_idx=start_index, obj_ids=object_ids,
                                                  input_masks=masks, original_size=image.shape[:2])
        self._forward(session, image, start_index, reverse=reverse)
        return session

    def _forward(self, session, image, frame_id, *, reverse=False):
        inp = self.vproc(images=Image.fromarray(image), return_tensors='pt')
        with self.torch.inference_mode():
            out = self.video(inference_session=session, frame_idx=frame_id,
                             frame=inp.pixel_values[0], reverse=reverse)
        masks = self.vproc.post_process_masks([out.pred_masks.float().cpu()], original_sizes=[image.shape[:2]])[0]
        result = {obj: masks[i, 0].numpy().astype(bool) for i, obj in enumerate(out.object_ids)}
        # Only the current frame is needed for streaming; memory outputs retain temporal
        # context. Bound history while retaining conditioning anchors.
        session.processed_frames = {frame_id: session.processed_frames[frame_id]}
        for obj in session.output_dict_per_obj:
            history = session.output_dict_per_obj[obj]['non_cond_frame_outputs']
            keep = sorted(history, reverse=not reverse)[:max(self.config['video_history_frames'], self.video.num_maskmem * 2)]
            for key in list(history):
                if key not in keep:
                    del history[key]
            conditioning = session.output_dict_per_obj[obj]['cond_frame_outputs']
            keys = sorted(conditioning)
            keep_cond = set(keys[:1] + keys[-self.config['video_conditioning_frames']:])
            for key in keys:
                if key not in keep_cond:
                    del conditioning[key]
        return result.get(1, np.zeros(image.shape[:2], bool)), result.get(2, np.zeros(image.shape[:2], bool))

    def trial(self, committed, image, frame_id, *, hand_mask=None, reverse=False):
        # Deepcopy includes ALL mutable maps and cached outputs. No rejected tensors
        # can survive via a cache reference in the accepted session.
        session = copy.deepcopy(committed)
        # Bundle ids are stable but sparse. SAM memory addresses temporal neighbours
        # by contiguous session index, never by the original recording frame id.
        frame_idx = session._hh_next_index
        session._hh_next_index += -1 if reverse else 1
        if hand_mask is not None and hand_mask.any():
            self.vproc.add_inputs_to_inference_session(session, frame_idx=frame_idx, obj_ids=2,
                                      input_masks=hand_mask, original_size=image.shape[:2])
        obj, hand = self._forward(session, image, frame_idx, reverse=reverse)
        return session, obj, hand

    def backward(self, images, anchor_object, anchor_hand, *, accept=None):
        """Native reverse from the LAST image, verified on installed transformers by the slow test."""
        yield from self._corroborate(images, anchor_object, anchor_hand, reverse=True, accept=accept)

    def forward(self, images, anchor_object, anchor_hand, *, accept=None):
        """Forward from the FIRST image, for spans whose primary pass ran in reverse."""
        yield from self._corroborate(images, anchor_object, anchor_hand, reverse=False, accept=accept)

    def _corroborate(self, images, anchor_object, anchor_hand, *, reverse, accept):
        """Separate streaming session between trusted anchors; no output is promoted into
        the main session or gallery. Only wholly accepted spans reach this method. The
        stream stops right after the first frame ``accept`` rejects (never replayed).
        """
        first = len(images) - 1 if reverse else 0
        session = self.new_session(images[first], anchor_object, anchor_hand, first, reverse=reverse,
                                   start_index=first)
        yield first, anchor_object, anchor_hand
        for index in (range(first - 1, -1, -1) if reverse else range(1, len(images))):
            trial, obj, hand = self.trial(session, images[index], index, reverse=reverse)
            accepted = accept(index, obj, hand) if accept is not None else True
            yield index, obj, hand
            if not accepted:
                break
            session = trial

    def resources(self):
        return {'peak_vram_bytes': int(self.torch.cuda.max_memory_allocated()) if self.device == 'cuda' else 0,
                'peak_vram_reserved_bytes': int(self.torch.cuda.max_memory_reserved()) if self.device == 'cuda' else 0,
                'device': self.device, 'dtype': str(self.dtype), 'model_seconds': time.perf_counter() - self.started,
                'model_load_seconds': self.load_seconds,
                'backward_mode': 'separate_native_reverse_session'}

    def close(self):
        for name in ('video', 'sam', 'gdino', 'dino'):
            setattr(self, name, None)
        gc.collect()
        if self.device == 'cuda':
            self.torch.cuda.empty_cache()


def _iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def _at(mask, points):
    h, w = mask.shape
    return [bool(mask[int(np.clip(round(y), 0, h-1)), int(np.clip(round(x), 0, w-1))]) for x, y in points]


def _bbox_sides(mask):
    yy, xx = np.nonzero(mask)
    return np.array([np.ptp(xx) + 1, np.ptp(yy) + 1], float)


def _tap_region(mask, points, min_px, occluder=None, bridge_px=0.):
    """The connected region holding every tap; None if taps split or another region is significant.

    As in _regions, pieces of the held object split by fingers across it are joined through
    the detected hand (dilated past the contact band); hand pixels never enter the result.
    """
    joined = mask.copy()
    if occluder is not None and occluder.any():
        joined |= cv2.distanceTransform((~occluder).astype(np.uint8), cv2.DIST_L2, 5) <= bridge_px
    count, components = cv2.connectedComponents(joined.astype(np.uint8), connectivity=8)
    h, w = mask.shape
    ids = {int(components[int(np.clip(round(y), 0, h-1)), int(np.clip(round(x), 0, w-1))]) for x, y in points}
    if len(ids) != 1 or 0 in ids:
        return None
    keep = ids.pop()
    sizes = np.bincount(components[mask], minlength=count)
    if any(sizes[k] >= min_px for k in range(1, count) if k != keep):
        return None
    return mask & (components == keep)


def _raggedness(mask):
    """Outline length over the square root of the area, holes included: 3.5 for a disc, about 4 to 15
    for solid objects, hundreds for the speckled lattice SAM sometimes returns for a box it cannot
    resolve (measured on a real seed frame: the toy 6, a lattice over the bedsheet 150)."""
    area = float(mask.sum())
    if not area:
        return 0.
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return float(sum(cv2.arcLength(c, True) for c in contours) / np.sqrt(area))


def _lattice(mask, cfg):
    """A speckled lattice instead of a shape: more ragged than an object and made of more separate
    outlines (pieces and holes) than one object has. Both together, so that a comb, a branch or a
    wire frame, which are ragged but one piece, stay objects."""
    if _raggedness(mask) <= cfg['seed_max_raggedness']:
        return False
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return len(contours) > cfg['seed_max_outlines']


def seed_problem(note):
    """The error text for a tap whose target could not be identified (``seed_mask`` diagnostics), or None."""
    if not note or not note.get('unresolved'):
        return None
    why = (f"the tap landed on the surroundings and {note['candidates']} objects lie beside it"
           if note['unresolved'] == 'several' else 'the tapped region is not one solid shape')
    return (f"Couldn't identify the selected object: {why}. Tap farther inside the object, or correct the "
            'highlighted region in review')


def _borders(mask):
    """How many of the four image borders the mask reaches."""
    return int(mask[0].any()) + int(mask[-1].any()) + int(mask[:, 0].any()) + int(mask[:, -1].any())


def _near_region(mask, points, reach, min_px, occluder=None, bridge_px=0.):
    """(the connected region within ``reach`` pixels of every tap, largest distance) or (None, None).

    The near-miss counterpart of ``_tap_region``: the taps need not lie inside the region, only
    beside it, and all of them beside the same one; another significant region still rejects
    the mask, and pieces split by the detected hand are joined through it in the same way.
    """
    joined = mask.copy()
    if occluder is not None and occluder.any():
        joined |= cv2.distanceTransform((~occluder).astype(np.uint8), cv2.DIST_L2, 5) <= bridge_px
    count, components = cv2.connectedComponents(joined.astype(np.uint8), connectivity=8)
    if count < 2 or not len(points):
        return None, None
    h, w = mask.shape
    ids, worst = set(), 0.
    for x, y in points:
        best = None
        for k in range(1, count):
            distance = cv2.distanceTransform((components != k).astype(np.uint8), cv2.DIST_L2, 5)
            d = float(distance[int(np.clip(round(y), 0, h-1)), int(np.clip(round(x), 0, w-1))])
            if d <= reach and (best is None or d < best[1]):
                best = (k, d)
        if best is None:
            return None, None
        ids.add(best[0])
        worst = max(worst, best[1])
    if len(ids) != 1:
        return None, None
    keep = ids.pop()
    sizes = np.bincount(components[mask], minlength=count)
    if any(sizes[k] >= min_px for k in range(1, count) if k != keep):
        return None, None
    region = mask & (components == keep)
    return (region, worst) if region.any() else (None, None)


def _verified_hull(points, shape):
    """Filled convex hull of verified target correspondences (image pixels)."""
    hull = np.zeros(shape, np.uint8)
    if len(points) >= 3:
        cv2.fillConvexPoly(hull, cv2.convexHull(np.round(np.asarray(points, np.float32)).astype(np.int32)), 1)
    return hull.astype(bool)


def _regions(mask, min_px, occluder=None, bridge_px=0.):
    """Significant connected regions of a mask. Pieces of one visible object split by fingers
    across it are joined through the occluder (dilated past the contact band)."""
    joined = mask.copy()
    if occluder is not None and occluder.any():
        joined |= cv2.distanceTransform((~occluder).astype(np.uint8), cv2.DIST_L2, 5) <= bridge_px
    count, components = cv2.connectedComponents(joined.astype(np.uint8), connectivity=8)
    sizes = np.bincount(components[mask], minlength=count)
    return int((sizes[1:] >= min_px).sum())


def _points(frame_id, review, seed, spaces, shape, root):
    h, w = shape
    points = list(review.get('points', {}).get(str(frame_id), []))
    if int(seed['frame_id']) == frame_id:
        points.insert(0, [seed.get('nx', seed.get('x')), seed.get('ny', seed.get('y')), 'object'])
    if not points:
        return []
    xy = native_to_tracking([p[:2] for p in points], frame_id, spaces, (w, h), job_dir=root)
    if not np.isfinite(xy).all():
        raise ValueError(f'Frame {frame_id}: a seed/review point has no valid tracking-image mapping')
    return [[float(x), float(y), p[2]] for (x, y), p in zip(xy, points)]


def run_masks(job_dir, request, models, *, proposal_observer=None):
    """Testable orchestration. proposal_observer is evaluation-only; never affects selection."""
    root = Path(job_dir)
    cfg = config_with(request.get('identity'))
    frames = [f for f in read_json(root / 'hh/frames.json')['frames'] if f.get('use', {}).get('track', False)]
    frames.sort(key=lambda f: (f['t'], f['id']))
    if not frames:
        raise ValueError('No tracking frames')
    ids = {f['id'] for f in frames}
    seed = request['seed']
    if int(seed['frame_id']) not in ids:
        raise ValueError('Seed frame is absent from the tracking sequence')
    corrections, spaces = request.get('corrections', {}), read_json(root / 'hh/spaces.json')
    stage = (root / request['staging']).resolve()
    if not stage.is_relative_to(root.resolve() / 'hh') or stage.is_relative_to(root.resolve() / 'hh/masks'):
        raise ValueError('Use a job-local staging directory outside immutable masks')
    stage.mkdir(parents=True, exist_ok=True)
    tracker, committed = IdentityTracker(cfg), None
    raw_masks, rows_by_id, anchors, warnings, events, timings = {}, {}, [], [], [], []
    conflicts = {}  # pixels removed from a hand proposal: maybe fingers, so UNCERTAIN labels
    unresolved_by_id = {}  # of those, pixels no verified target region covers (diagnostics)
    identity_events = []
    seed_index = next(i for i, f in enumerate(frames) if f['id'] == int(seed['frame_id']))
    seed_tracker = None
    hand_found = False
    start = time.perf_counter()
    # Two independent directional sessions start at the immutable tap. The reverse
    # branch inherits seed evidence only, never a future forward prediction.
    order = [(i, False) for i in range(seed_index, len(frames))]
    order += [(i, True) for i in range(seed_index - 1, -1, -1)]
    for step, (i, reverse) in enumerate(order):
        frame = frames[i]
        if reverse and i == seed_index - 1:
            tracker.finish()
            identity_events.extend(tracker.events)
            tracker = copy.deepcopy(seed_tracker)
            tracker.events, tracker.rows = [], []
            sfid = frames[seed_index]['id']
            with Image.open(root / f'hh/track/f_{sfid:06d}.jpg') as im:
                seed_rgb = np.array(im.convert('RGB'))
            seed_obj, seed_hand, _ = raw_masks[sfid]
            committed = (models.new_session(seed_rgb, seed_obj, seed_hand, sfid,
                                           reverse=True, start_index=seed_index)
                         if reconstruction_usable(rows_by_id[sfid]) else None)
        began = time.perf_counter()
        fid = frame['id']
        with Image.open(root / f'hh/track/f_{fid:06d}.jpg') as im:
            rgb = np.array(im.convert('RGB'))
        empty = np.zeros(rgb.shape[:2], bool)
        obj, hand, quality, trial = empty.copy(), empty.copy(), None, None
        unresolved = empty
        prompts = _points(fid, corrections, seed, spaces, rgb.shape[:2], root)
        object_points = [p for p in prompts if p[2] == 'object']
        anchor = bool(object_points)
        depth_path = root / f'hh/depth/f_{fid:06d}.npz'
        depth_args = {}
        if depth_path.exists():
            with np.load(depth_path, allow_pickle=False) as depth:
                depth_args = {'depth': depth['depth'], 'valid': depth['valid'],
                              'timing_uncertainty_s': float(depth['t_unc_ms']) / 1000 if 't_unc_ms' in depth else 0.}

        def observe(mask, q=None, box_ratio=None):
            obs = extract_observation(fid, frame['t'], rgb, mask, models.patch(rgb, mask),
                                      quality=q, config=cfg, **depth_args)
            return replace(obs, box_ratio=box_ratio)

        def refine_negatives(mask):
            negative = [p for p in prompts if p[2] != 'object']
            if not negative or not mask.any():
                return mask
            distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
            y, x = np.unravel_index(distance.argmax(), mask.shape)
            refined, _ = models.image_mask(rgb, points=[[float(x), float(y)]] + [p[:2] for p in negative],
                                          point_labels=[1] + [0] * len(negative))
            return mask & refined

        def protect_target(hm, box, target_points, support, extent=None):
            """A fresh hand proposal never keeps verified target pixels as hand.

            Verified target correspondences are negatives for a refinement. Only pixels
            within the target's support may leave the hand: its last accepted extent widened
            by the continuity band while tracking, else (re-acquisition) the verified target
            region below widened by the same band. A degenerate refinement (low quality,
            mostly off the target, or still claiming a verified point) cannot tell fingers
            from target, so the whole support leaves the hand. Keeping it erased the target:
            the video tracker gave those pixels to the hand object. The hand beyond the
            support always stays hand.

            Released pixels are claimed by the hand detector, so they may be fingers. Only
            those in the verified target region are resolved as target: the hull of the
            verified correspondences and ``extent`` (a trusted exemplar's own silhouette
            carried here by those correspondences). While tracking, the caller also resolves
            the last accepted silhouette moved onto the propagated mask. The rest stay
            UNRESOLVED and never enter identity features, gallery evidence, the negative bank,
            a seed or session object mask, or an OBJECT label. Every released pixel is
            UNCERTAIN in this frame's labels. Returns (kept hand, released, unresolved, event).
            """
            refined, q = models.image_mask(rgb, box=box, points=target_points,
                                          point_labels=[0] * len(target_points))
            verified = _verified_hull(target_points, hm.shape)
            if extent is not None:
                verified |= extent
            if support is not None:
                dropped = hm & ~refined
                inside = dropped & support
                outside = dropped & ~inside
                reliable = q >= cfg['proposal_min_quality'] and outside.sum() <= inside.sum()
                released = inside if reliable else hm & support
                info = {'mode': 'tracking', 'reliable': bool(reliable), 'kept_off_target_px': int(outside.sum())}
            else:
                ys, xs = np.nonzero(verified)
                band = cfg['continuity_band_ratio'] * max(np.ptp(xs) + 1, np.ptp(ys) + 1) if len(xs) else 0.
                support = cv2.distanceTransform((~verified).astype(np.uint8), cv2.DIST_L2, 5) <= band if len(xs) else verified
                resolved = q >= cfg['proposal_min_quality'] and not any(_at(refined, target_points))
                released = (hm & ~refined if resolved else hm) & support
                info = {'mode': 'reacquisition', 'resolved': bool(resolved), 'exemplar_extent': extent is not None}
            unresolved = released & ~verified
            return hm & ~released, released, unresolved, {
                'verified_target_points': len(target_points), 'removed_hand_px': int(released.sum()),
                'unresolved_px': int(unresolved.sum()), 'kept_hand_px': int((hm & ~released).sum()), **info}

        def resolve_tracking(open_, mask):
            """While tracking, released pixels within the last accepted (hand-free) target
            silhouette, moved onto this frame's target mask, are resolved as target."""
            moved = previous_extent(tracker.last, mask, cfg)
            resolved = open_ & moved if moved is not None else empty
            events.append({'event': 'hand_target_resolution', 'id': fid, 'by': 'previous_extent',
                           'measured': moved is not None, 'resolved_px': int(resolved.sum()),
                           'unresolved_px': int((open_ & ~resolved).sum())})
            return open_ & ~resolved

        is_excluded = excluded(fid, corrections)
        if is_excluded:
            row = tracker.step([], frame_id=fid)
            row['excluded'] = is_excluded
            row['scores']['reason'] = 'excluded_by_review'
            committed = None
        else:
            hand_points = [p for p in prompts if p[2] == 'occluder']
            taps = [p[:2] for p in object_points]
            # conflict: every pixel released from a hand proposal (UNCERTAIN in this frame);
            # unresolved: the released pixels no verified target support covers. Those are
            # excluded like the hand from every identity, memory and session input below.
            conflict, unresolved = empty.copy(), empty.copy()
            nonseparable = False  # a re-acquisition hand mask the refinement could not split
            # Fresh hand detections during early frames, periodically, at anchors, and on
            # every frame without a committed session: a re-acquisition never starts a
            # session without its hand track. Review occluder clicks always reseed it.
            if hand_points:
                hand, _ = models.image_mask(rgb, points=[p[:2] for p in prompts],
                                            point_labels=[int(p[2] == 'occluder') for p in prompts])
            elif (i < cfg['hand_detect_early_frames'] or i % cfg['hand_detect_every'] == 0 or anchor
                  or committed is None):
                for box in models.detect(rgb, 'hand'):
                    hm, _ = models.image_mask(rgb, box=box)
                    if taps and any(_at(hm, taps)):
                        # A tap is direct target evidence, so an unverified hand proposal over
                        # it is refined with the taps as negatives, or dropped if it still
                        # claims a tap: it never deletes the tapped object from the seed. A tap
                        # says WHICH object, not which pixels under the hand are object, so a
                        # dropped proposal's pixels are UNRESOLVED (UNCERTAIN, and never in the
                        # seed or session object) unless the tracked silhouette resolves them.
                        refined, q = models.image_mask(rgb, box=box, points=taps, point_labels=[0] * len(taps))
                        resolved = q >= cfg['proposal_min_quality'] and not any(_at(refined, taps))
                        events.append({'event': 'hand_tap_conflict', 'id': fid, 'resolved': bool(resolved),
                                       'removed_hand_px': int((hm & ~refined).sum() if resolved else hm.sum())})
                        if not resolved:
                            conflict |= hm
                            unresolved |= hm
                        hm = hm & refined if resolved else np.zeros_like(hm)
                    elif tracker.status == 'tracking' and tracker.last is not None and hm.any():
                        target_points = verified_target_points(observe(hm), tracker.last, cfg)
                        if target_points:
                            # Refine, never simply suppress a hand by overlap or model
                            # confidence; nothing outside the last accepted target extent
                            # leaves the hand (protect_target).
                            hm, released, open_, info = protect_target(hm, box, target_points,
                                                                       target_support(tracker.last, hm.shape, cfg))
                            events.append({'event': 'hand_target_conflict', 'id': fid, **info})
                            conflict |= released
                            unresolved |= open_
                    elif committed is None and hm.any() and (tracker.seeds or tracker.gallery):
                        # Re-acquisition: every candidate excludes the hand, so a hand box
                        # that also covers the held target would block it forever. The
                        # trusted exemplars are the target evidence here.
                        match = exemplar_target_points(observe(hm), (*tracker.seeds, *tracker.gallery), cfg,
                                                       with_match=True)
                        target_points = match['points']
                        if target_points:
                            hm, released, open_, info = protect_target(hm, box, target_points, None,
                                                                       exemplar_extent(match, hm.shape, cfg))
                            events.append({'event': 'hand_target_conflict', 'id': fid, **info})
                            conflict |= released
                            unresolved |= open_
                            nonseparable |= not info['resolved']
                    hand |= hm
            hand_found |= bool(hand.any())
            if conflict.any():
                conflicts[fid] = conflict
            # Hand pixels and unresolved conflicts are excluded from ALL identity features.
            occluded = hand | unresolved
            # A frame whose hand proposal conflicted with the target is no whole-object
            # view: it never enters the gallery, whichever branch accepts it.
            blocked = {'route': 'blocked', 'reason': 'hand_target_conflict'} if conflict.any() else None
            if anchor:
                note = {}
                obj, quality = models.seed_mask(rgb, points=[p[:2] for p in prompts],
                                                point_labels=[int(p[2] == 'object') for p in prompts],
                                                hand_mask=hand, prompt=request.get('prompt', ''),
                                                depth=depth_args.get('depth'), valid=depth_args.get('valid'),
                                                diagnostics=note)
                if seed_problem(note) and fid == int(seed['frame_id']):
                    raise ValueError(seed_problem(note))
                if note.get('resolved') == 'near_miss':
                    events.append({'event': 'seed_near_miss', 'id': fid, 'distance_px': round(note['distance_px'], 1)})
                    warnings.append(f"The tap on frame {fid} landed {note['distance_px']:.0f} px beside an object, on "
                                    'its surroundings; the object beside the tap was taken. Check it in review.')
                if unresolved.any() and tracker.status == 'tracking':
                    unresolved = resolve_tracking(unresolved, obj)
                    occluded = hand | unresolved
                obj = obj & ~unresolved  # a tap resolves its object, not the released hand pixels
                obs_mask = labels.compose(obj, occluded, contact_band_px=cfg['contact_band_px']) == labels.OBJECT
                if any(_at(unresolved, taps)):
                    # A large residual mask elsewhere cannot stand in for a tap whose
                    # hand/target conflict is still unresolved. Refuse the whole anchor.
                    row = tracker.step([], frame_id=fid, ambiguous=True)
                    row['scores']['reason'] = 'unresolved_tap_conflict'
                else:
                    row = tracker.anchor(observe(obs_mask, quality), seed=(fid == int(seed['frame_id'])),
                                         remember=blocked is None)
                if reconstruction_usable(row):
                    # Unresolved pixels enter the session as hand, so they stay excluded later.
                    committed = models.new_session(rgb, obj, hand | unresolved, fid, reverse=reverse,
                                                   start_index=i if reverse else 0)
                    anchors.append(i)
                    # Build a negative crop bank from spatially disjoint proposals, never
                    # from uncertain/pending target predictions or released hand pixels.
                    proposals = models.proposals(rgb, request.get('prompt', ''))
                    events.append({'event': 'proposals', 'id': fid, 'count': len(proposals), 'purpose': 'negative_bank'})
                    for mask, q, source in proposals:
                        if not (mask & (obj | conflict)).any() and mask.any():
                            tracker.add_negative(observe(mask, q))
                else:
                    committed = None
            elif committed is not None:
                trial, obj, propagated_hand = models.trial(committed, rgb, fid, hand_mask=hand if hand.any() else None,
                                                          reverse=reverse)
                hand |= propagated_hand
                if unresolved.any():
                    unresolved = resolve_tracking(unresolved, obj)
                occluded = hand | unresolved
                obj = refine_negatives(obj)
                # Video object_score_logits are NOT predicted IoU. Obtain an actual
                # image-head IoU on the sparse memory-update cadence instead.
                # The trial was not prompted with unresolved pixels as hand (they may be the
                # target), so whatever it predicts there is excluded here instead, and its
                # prediction never becomes memory (below).
                obs_mask = labels.compose(obj, occluded, contact_band_px=cfg['contact_band_px']) == labels.OBJECT
                box_ratio = None
                obs = observe(obs_mask)
                admission = {}
                if obs_mask.any() and i % cfg['memory_every'] == 0:
                    if blocked:
                        admission = dict(blocked)  # unmeasured quality: never admitted
                    else:
                        quality, box_ratio = models.memory_quality(
                            rgb, obs_mask, occluder=hand, observation=obs, previous=tracker.last,
                            trusted=(*tracker.seeds, *tracker.gallery), diagnostics=admission)
                obs = replace(obs, quality=quality, box_ratio=box_ratio)
                row = tracker.step([Candidate('propagation', obs)] if obj.any() else [], frame_id=fid, ambiguous=True)
                if admission:
                    row['scores']['memory_admission'] = admission
                if reconstruction_usable(row):
                    if prompts:
                        committed = models.new_session(rgb, obj & ~unresolved, hand | unresolved, fid,
                                                       reverse=reverse, start_index=i if reverse else 0)
                    elif not conflict.any():
                        committed = trial
                    # Otherwise the trial's prediction may hold released fingers: a conflict
                    # frame never becomes SAM memory, and the next frame propagates from the
                    # last frame without one (session indices stay contiguous).
                else:
                    # End at the last accepted frame. Neither cached outputs nor memory
                    # from the failed frame are ever reused in a subsequent session.
                    committed, trial = None, None
                    events.append({'event': 'session_end', 'id': fid, 'reason': row['scores']['reason']})
            else:
                if nonseparable:
                    # The refinement could not tell the hand from the target here, so even the
                    # verified region may hold fingers: no candidate (or session) starts in this
                    # frame. A later frame with a separable or absent hand re-acquires.
                    proposed = []
                    events.append({'event': 'reacquisition_deferred', 'id': fid,
                                   'reason': 'hand_target_not_separable'})
                else:
                    proposed = models.proposals(rgb, request.get('prompt', ''))
                candidates, masks, obs_masks = [], {}, {}
                for j, (mask, q, source) in enumerate(proposed):
                    # The hand and unresolved conflicts are never part of a candidate, its
                    # features or a new session (a hand+target proposal keeps only the target).
                    mask = refine_negatives(mask) & ~occluded
                    key = f'{fid}:{j}'
                    obs_mask = labels.compose(mask, occluded, contact_band_px=cfg['contact_band_px']) == labels.OBJECT
                    candidates.append(Candidate(key, observe(obs_mask, q), source))
                    masks[key] = mask
                    obs_masks[key] = obs_mask
                proposal_record = {'event': 'proposals', 'id': fid, 'count': len(proposed),
                                   'sources': dict(Counter(p[2] for p in proposed)), 'recall': None,
                                   'recall_note': 'requires ground truth/reference annotations'}
                if proposal_observer:
                    best_iou = proposal_observer(fid, [p[0] for p in proposed])
                    proposal_record['best_target_iou'] = best_iou
                    proposal_record['recall'] = (bool(best_iou >= cfg['proposal_recall_iou']) if best_iou is not None else None)
                    proposal_record['recall_note'] = 'target proposal at the configured IoU; absent targets are unscored'
                events.append(proposal_record)
                # Evidence context BEFORE this frame's decision: the last tracking observation
                # (whole-object continuity reference) and the trusted exemplars only.
                previous, trusted = tracker.last, (*tracker.seeds, *tracker.gallery)

                def measure(candidate):
                    """Gallery-admission evidence for the candidate that confirmed (lazy)."""
                    if blocked:
                        return replace(candidate.observation, box_ratio=None), dict(blocked)
                    admission = {}
                    q, ratio = models.memory_quality(rgb, obs_masks[candidate.key], occluder=hand,
                                                     observation=candidate.observation, previous=previous,
                                                     trusted=trusted, diagnostics=admission)
                    return replace(candidate.observation, quality=q, box_ratio=ratio), admission
                row = tracker.step(candidates, frame_id=fid, ambiguous=True, measure=measure)
                obj = masks.get(row.get('candidate'), empty)
                if reconstruction_usable(row):
                    committed = models.new_session(rgb, obj, hand | unresolved, fid, reverse=reverse,
                                                   start_index=i if reverse else 0)
                    anchors.append(i)
                    events.append({'event': 'session_start', 'id': fid, 'reason': 'confirmed_reacquisition'})
        raw_masks[fid] = (obj & ~unresolved, hand.copy(), bool(hand.any()))
        if unresolved.any():
            unresolved_by_id[fid] = int(unresolved.sum())
        rows_by_id[fid] = row
        row['direction'] = 'backward' if reverse else 'forward'
        if i == seed_index:
            seed_tracker = copy.deepcopy(tracker)
        timings.append(time.perf_counter() - began)
        progress(.8 * (step + 1) / len(frames), f'Following target {step + 1}/{len(frames)}: {row["identity_status"]}')
    tracker.finish()
    identity_events.extend(tracker.events)
    rows = [rows_by_id[f['id']] for f in frames]
    anchors = sorted(set(anchors))
    # Check only contiguous accepted spans between trusted anchors. Never replay a
    # failed/pending interval, even in the corroboration pass.
    disagreement = {}
    for left, right in zip(anchors, anchors[1:]):
        if not all(reconstruction_usable(r) for r in rows[left:right + 1]):
            events.append({'event': 'bidirectional_skip', 'from_id': frames[left]['id'], 'to_id': frames[right]['id'],
                           'reason': 'unassigned_interval'})
            continue
        images = []
        for f in frames[left:right + 1]:
            with Image.open(root / f'hh/track/f_{f["id"]:06d}.jpg') as im:
                images.append(np.array(im.convert('RGB')))
        # Corroborate from the OTHER trusted anchor: post-seed spans were propagated forward
        # from `left`, pre-seed spans backward from `right` (the seed or a later anchor).
        forward = right <= seed_index
        first = 0 if forward else right - left
        start_obj, start_hand, _ = raw_masks[frames[left + first]['id']]
        verifier = IdentityTracker(cfg)
        def check_observe(offset, obj, hand):
            f = frames[left + offset]
            mask = labels.compose(obj, hand, contact_band_px=cfg['contact_band_px']) == labels.OBJECT
            depth_args = {}
            path = root / f'hh/depth/f_{f["id"]:06d}.npz'
            if path.exists():
                with np.load(path, allow_pickle=False) as d:
                    depth_args = {'depth': d['depth'], 'valid': d['valid'],
                                  'timing_uncertainty_s': float(d['t_unc_ms'])/1000 if 't_unc_ms' in d else 0.}
            return extract_observation(f['id'], f['t'], images[offset], mask, models.patch(images[offset], mask),
                                       quality=None, config=cfg, **depth_args)
        verifier.anchor(check_observe(first, start_obj, start_hand))
        check_failed, reached = set(), []
        def accept_check(offset, obj, hand):
            fid = frames[left + offset]['id']
            check = verifier.step([Candidate('forward' if forward else 'reverse', check_observe(offset, obj, hand),
                                             'corroboration')], frame_id=fid)
            if not reconstruction_usable(check):
                check_failed.add(fid)
            return reconstruction_usable(check)
        stream = (models.forward if forward else models.backward)(images, start_obj, start_hand, accept=accept_check)
        for offset, chk_obj, chk_hand in stream:
            fid = frames[left + offset]['id']
            obj, hand, _ = raw_masks[fid]
            reached.append(fid)
            disagreement[fid] = ((obj | chk_obj | hand | chk_hand) if fid in check_failed else
                                 (obj ^ chk_obj) | (hand ^ chk_hand))
        span = [frames[left]['id'], frames[right]['id']]
        # The verifier's rows corroborate; they are never this run's identity decisions.
        identity_events.extend({**e, 'source': 'bidirectional_verifier', 'span': span,
                                **({'memory_change': 'verifier_anchor'} if e.get('event') == 'anchor' else {})}
                               for e in verifier.events)
        stopped = next((fid for fid in reached if fid in check_failed), None)
        events.append({'event': 'bidirectional_check', 'from_id': span[0], 'to_id': span[1],
                       'direction': 'forward' if forward else 'backward',
                       'mode': f'separate_native_{"forward" if forward else "reverse"}_session',
                       'checked_frames': len(reached), 'reached_id': reached[-1] if reached else None,
                       'stopped_id': stopped, 'complete': len(reached) == right - left + 1 and stopped is None})
    if not hand_found:
        warnings.append('No hand seed was found. Object boundaries use a wider uncertain band; review hand/occluder pixels.')
    # Certified only by a verified identity-freeze certificate, never by the config's own label.
    calibration = calibration_status(cfg, request.get('identity_certificate'))
    if calibration != 'frozen':
        warnings.append('Identity thresholds are provisional; synthetic retention and false-acceptance gates are not certified.')
    review_index = []
    spread = set(np.linspace(0, len(frames) - 1, min(cfg['review_spread_count'], len(frames)), dtype=int))
    for i, (frame, row) in enumerate(zip(frames, rows)):
        fid = frame['id']
        obj, hand, had_hand = raw_masks[fid]
        uncertain = disagreement.get(fid)
        if fid in conflicts:
            uncertain = conflicts[fid] if uncertain is None else uncertain | conflicts[fid]
        lab = labels.compose(obj, hand, contact_band_px=cfg['contact_band_px'], disagreement=uncertain)
        if not had_hand:
            lab = labels.widen_uncertain(lab, cfg['no_hand_band_px'])
        row, lab = apply_review_corrections(row, lab, corrections)
        # Unchecked frames are unmeasured (null), never reported as checked agreement.
        row['bidirectional_checked'] = fid in disagreement
        row['disagreement_px'] = int(disagreement[fid].sum()) if fid in disagreement else None
        row['hand_conflict_px'] = int(conflicts[fid].sum()) if fid in conflicts else 0
        row['hand_conflict_unresolved_px'] = int(unresolved_by_id.get(fid, 0))
        labels.save(stage / f'labels_track/f_{fid:06d}.png', lab)
        if frame.get('use', {}).get('pose'):
            with Image.open(root / f'images/f_{fid:06d}.jpg') as im:
                working = labels.resize_nearest(lab, im.size)
            labels.save(stage / f'labels/f_{fid:06d}.png', working)
            row['working_label_counts'] = labels.label_counts(working)
        with Image.open(root / f'hh/track/f_{fid:06d}.jpg') as im:
            rgb = np.array(im.convert('RGB'))
        thumb = root / f'hh/seg/thumbs/f_{fid:06d}.jpg'
        thumb.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(labels.overlay(rgb, lab, max_side=256)).save(thumb, quality=82)
        kind = ('seed' if fid == int(seed['frame_id']) else 'anchor' if str(fid) in corrections.get('points', {}) else
                'reacquire' if i in anchors else 'uncertain' if not reconstruction_usable(row) else 'spread')
        if i in spread or kind != 'spread':
            review_index.append(write_review_image(root, rgb, lab, frame, spaces, kind, request.get('camera_position', 'back')))
        rows[i] = row
    atomic_json(root / 'hh/review/index.json', review_index)
    # Keep the UI's pixels with the immutable revision too. The API prefers these
    # assets, so a running correction cannot change an older review underneath it.
    (stage / 'review').mkdir(exist_ok=True)
    shutil.copy2(root / 'hh/review/index.json', stage / 'review/index.json')
    for entry in review_index:
        shutil.copy2(root / 'hh/review' / entry['image'], stage / 'review' / entry['image'])
    (stage / 'thumbs').mkdir(exist_ok=True)
    for frame in frames:
        name = f'f_{frame["id"]:06d}.jpg'
        shutil.copy2(root / 'hh/seg/thumbs' / name, stage / 'thumbs' / name)
    needs_review = any(not reconstruction_usable(r) and not r.get('excluded') for r in rows)
    needs_review |= not any(reconstruction_usable(r) for r in rows)
    counts = dict(Counter(row['identity_status'] for row in rows))
    resources = models.resources()
    resources.update(seconds=time.perf_counter() - start, seconds_per_frame=(time.perf_counter() - start) / len(frames),
                     forward_frame_seconds=timings)
    proposal_rows = [e for e in events if e['event'] == 'proposals' and e.get('purpose') != 'negative_bank']
    scored_recall = [e['recall'] for e in proposal_rows if e.get('recall') is not None]
    report = {'version': 1, 'status': 'needs_review' if needs_review else 'ok', 'identity_config': cfg,
              'identity_calibration': calibration,
              'model_revisions': MODEL_REVISIONS, 'frames': rows, 'counts': counts, 'warnings': warnings,
              'corrections': corrections,
              'resources': resources, 'candidate_recall': {'measured': proposal_observer is not None,
                  'iou_threshold': cfg['proposal_recall_iou'], 'visible_proposal_frames': len(scored_recall),
                  'recall': sum(scored_recall) / len(scored_recall) if scored_recall else None, 'frames': proposal_rows}}
    validate_report(report)
    atomic_json(stage / 'report.json', report)
    with (stage / 'events.jsonl').open('w', encoding='utf-8') as stream:
        for event in [*identity_events, *events]:
            stream.write(json.dumps(event, allow_nan=False) + '\n')
    progress(1., f'Masks complete: {counts}; {resources["seconds_per_frame"]:.3f} s/frame')
    return report


def stage_masks(job_dir):
    request = read_json(Path(job_dir) / 'hh/mask_request.json')
    if not request:
        raise ValueError('Run st_masks first to prepare hh/mask_request.json')
    cache = request.get('cache_dir')
    if not cache:
        from ..config import settings
        cache = str(settings.models_cache)
    tracker = request.get('segmenter') == 'tracker'
    for attempt in range(2):
        models = None
        try:
            if tracker:
                from .track_video import TrackerModels, run_tracker, tracker_config
                models = TrackerModels(cache, tracker_config(request.get('tracker')))
                return run_tracker(job_dir, request, models)
            models = Models(cache, config_with(request.get('identity')))
            return run_masks(job_dir, request, models)
        except Exception as exc:
            import torch
            if not isinstance(exc, torch.cuda.OutOfMemoryError) or attempt:
                raise
            progress(0., 'GPU memory was busy; releasing this run and retrying once')
        finally:
            if models is not None:
                models.close()
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != 'masks':
        raise SystemExit('usage: python -m scanforge_server.handheld.segment_video masks <job_dir>')
    stage_masks(Path(sys.argv[2]))
