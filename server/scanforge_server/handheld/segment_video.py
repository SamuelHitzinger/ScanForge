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
from .identity import Candidate, IdentityTracker, config_with, extract_observation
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

    def image_mask(self, image, *, points=None, point_labels=None, box=None, return_evidence=False):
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
        if not return_evidence:
            return mask, float(scores[best])
        areas = []
        for i, alternative in enumerate(masks):
            if i == best or not alternative.any():
                continue
            y, x = np.where(alternative)
            areas.append(int((np.ptp(x) + 1) * (np.ptp(y) + 1)))
        return mask, float(scores[best]), max(areas, default=None)

    def memory_quality(self, image, mask):
        """Actual multimask alternatives for DAM4SAM's anchor ratio, not own bbox fill."""
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(distance.argmax(), mask.shape)
        predicted, quality, alternative_area = self.image_mask(image, points=[[float(x), float(y)]],
                                                  point_labels=[1], return_evidence=True)
        if _iou(predicted, mask) < self.config['memory_prediction_agreement']:
            return 0., None
        return quality, float(mask.sum() / alternative_area) if alternative_area else None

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

    def new_session(self, image, object_mask, hand_mask, frame_id):
        # Streaming keeps only a few processed CPU frames, avoiding 900*1024² FP32 RAM.
        session = self.vproc.init_video_session(inference_device=self.device, inference_state_device='cpu',
                    video_storage_device='cpu', processing_device='cpu', dtype=self.dtype)
        session.video_height, session.video_width = image.shape[:2]
        session._hh_next_index = 1
        object_ids, masks = [1], [object_mask]
        if hand_mask is not None and hand_mask.any():
            object_ids.append(2)
            masks.append(hand_mask)
        # Processor assigns (rather than extends) obj_with_new_inputs. Add BOTH in
        # one call: two separate calls silently drop target's initial conditioning.
        self.vproc.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=object_ids,
                                                  input_masks=masks, original_size=image.shape[:2])
        self._forward(session, image, 0)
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
        session._hh_next_index += 1
        if hand_mask is not None and hand_mask.any():
            self.vproc.add_inputs_to_inference_session(session, frame_idx=frame_idx, obj_ids=2,
                                      input_masks=hand_mask, original_size=image.shape[:2])
        obj, hand = self._forward(session, image, frame_idx, reverse=reverse)
        return session, obj, hand

    def backward(self, images, anchor_object, anchor_hand):
        """Native reverse, verified on installed transformers by the slow test.

        Separate streaming session between trusted anchors; no output is promoted into
        the main session or gallery. Only wholly accepted spans reach this method.
        """
        session = self.vproc.init_video_session(inference_device=self.device, inference_state_device='cpu',
                    processing_device='cpu', video_storage_device='cpu', dtype=self.dtype)
        session.video_height, session.video_width = images[0].shape[:2]
        ids, masks = [1], [anchor_object]
        if anchor_hand is not None and anchor_hand.any():
            ids.append(2)
            masks.append(anchor_hand)
        last = len(images) - 1
        self.vproc.add_inputs_to_inference_session(session, frame_idx=last, obj_ids=ids, input_masks=masks)
        for index in range(last, -1, -1):
            obj, hand = self._forward(session, images[index], index, reverse=True)
            yield index, obj, hand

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
    raw_masks, rows, anchors, warnings, events, timings = {}, [], [], [], [], []
    hand_found = False
    start = time.perf_counter()
    for i, frame in enumerate(frames):
        began = time.perf_counter()
        fid = frame['id']
        with Image.open(root / f'hh/track/f_{fid:06d}.jpg') as im:
            rgb = np.array(im.convert('RGB'))
        empty = np.zeros(rgb.shape[:2], bool)
        obj, hand, quality, trial = empty.copy(), empty.copy(), 0., None
        prompts = _points(fid, corrections, seed, spaces, rgb.shape[:2], root)
        object_points = [p for p in prompts if p[2] == 'object']
        anchor = bool(object_points)
        depth_path = root / f'hh/depth/f_{fid:06d}.npz'
        depth_args = {}
        if depth_path.exists():
            with np.load(depth_path, allow_pickle=False) as depth:
                depth_args = {'depth': depth['depth'], 'valid': depth['valid'],
                              'timing_uncertainty_s': float(depth['t_unc_ms']) / 1000 if 't_unc_ms' in depth else 0.}

        def observe(mask, q=0., box_ratio=None):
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

        is_excluded = excluded(fid, corrections)
        if is_excluded or fid < int(seed['frame_id']):
            row = tracker.step([], frame_id=fid)
            row['excluded'] = is_excluded
            row['scores']['reason'] = 'excluded_by_review' if is_excluded else 'before_seed'
            committed = None
        else:
            hand_points = [p for p in prompts if p[2] == 'occluder']
            # Fresh hand detections during early frames and periodically thereafter;
            # review occluder clicks always reseed the independent second object.
            if hand_points:
                hand, _ = models.image_mask(rgb, points=[p[:2] for p in prompts],
                                            point_labels=[int(p[2] == 'occluder') for p in prompts])
            elif i < cfg['hand_detect_early_frames'] or i % cfg['hand_detect_every'] == 0 or anchor:
                for box in models.detect(rgb, 'hand'):
                    hm, _ = models.image_mask(rgb, box=box)
                    hand |= hm
            hand_found |= bool(hand.any())
            if anchor:
                obj, quality = models.image_mask(rgb, points=[p[:2] for p in prompts],
                                                point_labels=[int(p[2] == 'object') for p in prompts])
                # Hand pixels and conflicts are excluded from ALL identity features.
                obs_mask = labels.compose(obj, hand, contact_band_px=cfg['contact_band_px']) == labels.OBJECT
                row = tracker.anchor(observe(obs_mask, quality), seed=(fid == int(seed['frame_id'])))
                if reconstruction_usable(row):
                    committed = models.new_session(rgb, obj, hand, fid)
                    anchors.append(i)
                    # Build a negative crop bank from spatially disjoint proposals, never
                    # from uncertain/pending target predictions.
                    proposals = models.proposals(rgb, request.get('prompt', ''))
                    events.append({'event': 'proposals', 'id': fid, 'count': len(proposals), 'purpose': 'negative_bank'})
                    for mask, q, source in proposals:
                        if not (mask & obj).any() and mask.any():
                            tracker.add_negative(observe(mask, q))
                else:
                    committed = None
            elif committed is not None:
                trial, obj, propagated_hand = models.trial(committed, rgb, fid, hand_mask=hand if hand.any() else None)
                hand |= propagated_hand
                obj = refine_negatives(obj)
                # Video object_score_logits are NOT predicted IoU. Obtain an actual
                # image-head IoU on the sparse memory-update cadence instead.
                box_ratio = None
                if obj.any() and i % cfg['memory_every'] == 0:
                    quality, box_ratio = models.memory_quality(rgb, obj)
                obs_mask = labels.compose(obj, hand, contact_band_px=cfg['contact_band_px']) == labels.OBJECT
                row = tracker.step([Candidate('propagation', observe(obs_mask, quality, box_ratio))] if obj.any() else [], frame_id=fid, ambiguous=True)
                if reconstruction_usable(row):
                    committed = models.new_session(rgb, obj, hand, fid) if prompts else trial
                else:
                    # End at the last accepted frame. Neither cached outputs nor memory
                    # from the failed frame are ever reused in a subsequent session.
                    committed, trial = None, None
                    events.append({'event': 'session_end', 'id': fid, 'reason': row['scores']['reason']})
            else:
                proposed = models.proposals(rgb, request.get('prompt', ''))
                candidates, masks = [], {}
                for j, (mask, q, source) in enumerate(proposed):
                    mask = refine_negatives(mask)
                    key = f'{fid}:{j}'
                    obs_mask = labels.compose(mask, hand, contact_band_px=cfg['contact_band_px']) == labels.OBJECT
                    candidates.append(Candidate(key, observe(obs_mask, q), source))
                    masks[key] = mask
                proposal_record = {'event': 'proposals', 'id': fid, 'count': len(proposed),
                                   'sources': dict(Counter(p[2] for p in proposed)), 'recall': None,
                                   'recall_note': 'requires ground truth/reference annotations'}
                if proposal_observer:
                    best_iou = proposal_observer(fid, [p[0] for p in proposed])
                    proposal_record['best_target_iou'] = best_iou
                    proposal_record['recall'] = (bool(best_iou >= cfg['proposal_recall_iou']) if best_iou is not None else None)
                    proposal_record['recall_note'] = 'target proposal at the configured IoU; absent targets are unscored'
                events.append(proposal_record)
                row = tracker.step(candidates, frame_id=fid, ambiguous=True)
                obj = masks.get(row.get('candidate'), empty)
                if reconstruction_usable(row):
                    committed = models.new_session(rgb, obj, hand, fid)
                    anchors.append(i)
                    events.append({'event': 'session_start', 'id': fid, 'reason': 'confirmed_reacquisition'})
        raw_masks[fid] = (obj.copy(), hand.copy(), bool(hand.any()))
        rows.append(row)
        timings.append(time.perf_counter() - began)
        progress(.8 * (i + 1) / len(frames), f'Following target {i + 1}/{len(frames)}: {row["identity_status"]}')
    tracker.finish()
    # Check only contiguous accepted spans between trusted anchors. Never replay a
    # failed/pending interval, even in the reverse corroboration pass.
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
        end_obj, end_hand, _ = raw_masks[frames[right]['id']]
        for offset, rev_obj, rev_hand in models.backward(images, end_obj, end_hand):
            fid = frames[left + offset]['id']
            obj, hand, _ = raw_masks[fid]
            disagreement[fid] = (obj ^ rev_obj) | (hand ^ rev_hand)
        events.append({'event': 'bidirectional_check', 'from_id': frames[left]['id'], 'to_id': frames[right]['id'],
                       'mode': 'separate_native_reverse_session'})
    if not hand_found:
        warnings.append('No hand seed was found. Object boundaries use a wider uncertain band; review hand/occluder pixels.')
    if cfg['calibration'] != 'frozen':
        warnings.append('Identity thresholds are provisional; synthetic retention and false-acceptance gates are not certified.')
    review_index = []
    spread = set(np.linspace(0, len(frames) - 1, min(cfg['review_spread_count'], len(frames)), dtype=int))
    for i, (frame, row) in enumerate(zip(frames, rows)):
        fid = frame['id']
        obj, hand, had_hand = raw_masks[fid]
        lab = labels.compose(obj, hand, contact_band_px=cfg['contact_band_px'], disagreement=disagreement.get(fid))
        if not had_hand:
            lab = labels.widen_uncertain(lab, cfg['no_hand_band_px'])
        row, lab = apply_review_corrections(row, lab, corrections)
        row['disagreement_px'] = int(disagreement[fid].sum()) if fid in disagreement else 0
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
              'model_revisions': MODEL_REVISIONS, 'frames': rows, 'counts': counts, 'warnings': warnings,
              'corrections': corrections,
              'resources': resources, 'candidate_recall': {'measured': proposal_observer is not None,
                  'iou_threshold': cfg['proposal_recall_iou'], 'visible_proposal_frames': len(scored_recall),
                  'recall': sum(scored_recall) / len(scored_recall) if scored_recall else None, 'frames': proposal_rows}}
    validate_report(report)
    atomic_json(stage / 'report.json', report)
    with (stage / 'events.jsonl').open('w', encoding='utf-8') as stream:
        for event in [*tracker.events, *events]:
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
    for attempt in range(2):
        models = None
        try:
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
