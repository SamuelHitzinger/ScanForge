"""Several tapped objects tracked in ONE SAM 2.1 session per direction (docs/SCAN-MODES.md, milestone 2 redesign;
the design and its challenge are recorded in the experiment folder's DECISIONS-C.md).

Single-tap scans never come here: they run ``track_video.run_tracker`` unchanged. This module imports that
tracker's helpers (colour model, guards, location prior, hand gating, seed resolution) and adds what several
objects need:

- object-scoped SAM operations (``JointTrackerModels``): each object is decoded on its own with its own time
  direction (Transformers' forward resets the direction for every later object once one object is initialised),
  and its memory is encoded only after the joint decision, per object (forward binarises every object's memory
  when one is prompted), from the mask the decision admits;
- pre-memory exclusivity: pixels another accepted object claims never enter an object's memory, so a slow bleed
  onto a neighbour is not learnt;
- a joint identity decision every frame: each accepted mask must sit on its own object's flow-carried prior or
  last-seen place clearly better than on any other object's; two accepted masks that overlap (an identity
  conflict) quarantine the object that departed from its own prior (both when neither clearly owns the region),
  and a quarantined object's recent memory is rewound to the last frame without overlap;
- helpers isolated from neighbours: completion, prior rescue and re-seeding exclude the other objects and use
  their interiors as negative prompts; last-seen re-seeding only after a short gap;
- statuses kept apart: tracking / uncertain (own guard) / conflict / lost (confidently absent or unexplained);
- everything kept for diagnosis: ``objects/<k>/f_<id>.png`` per object and frame (0 nothing, 1 accepted and
  exclusive, 2 proposed but not accepted, 3 contested), per-object rows in the report, events.

Outputs (staging, as run_tracker plus): labels_track/, labels/ (union of the selected objects, 1 where exactly one
owns the pixel), instances_track/ and instances/ (k = selection k), objects/, report.json with per-object rows.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
from PIL import Image

from . import cues, labels
from .masks import MODEL_REVISIONS, read_json, reconstruction_usable, validate_report, write_review_image
from .provenance import atomic_json
from .segment_video import _at, _borders, _points, seed_problem
from .track_video import (ColourModel, Guard, TrackerModels, _dilate, completion_candidate, depth_contrast,
                          hand_is_occluder, hand_is_scene, hand_is_target, interior_point, last_seen_box,
                          object_blob, prior_prompt, progress, proposal_score, tracker_config, verify_completion)

VERSION = "joint-track-v1"
HAND = 99                      # the hand's SAM object id (selections are 1..K)
DISPUTED = 98                  # combined mode: a rejected seed region, kept out of free-space carving
JOINT_CONFIG = {
    # Two accepted masks overlapping by more than this share of the smaller one follow one object.
    "conflict_overlap": 0.5,
    # Blame: an object keeps a conflicted frame only if its mask fits its own prior this much better than the other.
    "blame_margin": 0.15,
    # Identity: an accepted mask must fit its own reference (prior or last seen) this much better than any other
    # object's reference, else it is ambiguous (uncertain, not memory).
    "assign_margin": 0.1,
    # An entering object (no own reference) must not sit on another object's reference more than this.
    "entry_max_other": 0.1,
    # Rewind a quarantined object's memory back to the last frame where its mask overlapped another object's by
    # less than this share of its own area, at most rewind_max_frames frames.
    "rewind_overlap": 0.05, "rewind_max_frames": 8,
    # Re-seeding at the last-seen place only within this many frames (twins after a long occlusion stay lost).
    "reseed_max_frames": 8,
    # Pixels of one object within this many full-resolution px of another selected object are uncertain.
    "seam_px": 2.0,
    # Two taps whose seed masks overlap this much are one object tapped twice.
    "duplicate_iou": 0.6,
}


def joint_config(overrides=None):
    cfg = dict(JOINT_CONFIG)
    if overrides:
        unknown = set(overrides) - set(cfg)
        if unknown:
            raise ValueError(f"Unknown joint tracker settings: {sorted(unknown)}")
        cfg.update(overrides)
    return cfg


# ============================================================================ SAM adapter

class JointTrackerModels(TrackerModels):
    """TrackerModels with object-scoped steps: ``step`` decodes every object (memory not yet encoded), ``commit``
    stores and encodes the memory of the objects the joint decision admits, ``condition_object`` replaces one object's
    frame with a verified mask, ``rewind`` drops one object's recent memory."""

    def step(self, session, image, index):
        """{object id: (mask, presence logit)} for this frame; nothing is stored in memory yet."""
        torch = self.torch
        frame = self.vproc(images=Image.fromarray(image), device=self.device, return_tensors="pt").pixel_values[0]
        pending, pred, logits = {}, [], []
        with torch.inference_mode():
            index = session.add_new_frame(frame.to(self.device, self.dtype), index)
            for obj_idx in range(session.get_obj_num()):
                obj_id = session.obj_idx_to_id(obj_idx)
                has_new = obj_id in session.obj_with_new_inputs
                mask_inputs = session.mask_inputs_per_obj[obj_idx].get(index) if has_new else None
                is_init = bool(has_new and index not in session.frames_tracked_per_obj[obj_idx])
                if mask_inputs is not None:
                    session.obj_with_new_inputs.remove(obj_id)
                direction = False if is_init else bool(session._hh_reverse)     # local: never leaks to others
                out = self.video._run_single_frame_inference(
                    inference_session=session, obj_idx=obj_idx, frame_idx=index, batch_size=1,
                    is_init_cond_frame=is_init, point_inputs=None, mask_inputs=mask_inputs, reverse=direction,
                    streaming=True)
                pending[obj_id] = {"out": out, "is_init": is_init, "prompted": mask_inputs is not None,
                                   "reverse": direction, "obj_idx": obj_idx}
                pred.append(out["pred_masks"])
                logits.append(out["object_score_logits"].reshape(-1))
        session._hh_frame = (index, frame)
        session._hh_pending = (index, pending)
        masks = self.vproc.post_process_masks([torch.cat(pred, 0).float()], original_sizes=[image.shape[:2]])[0]
        values = torch.cat(logits).float().cpu().numpy()
        return {obj_id: (masks[p["obj_idx"], 0].cpu().numpy().astype(bool), float(values[p["obj_idx"]]))
                for obj_id, p in pending.items()}

    def _encode(self, session, index, obj_idx, out, prompted):
        feats, _ = self.video._prepare_vision_features(session, index, batch_size=1)
        memory, position = self.video._encode_new_memory(
            current_vision_feats=feats[-1], pred_masks_high_res=out["high_res_masks"],
            object_score_logits=out["object_score_logits"], is_mask_from_pts=prompted)
        store = session.output_dict_per_obj[obj_idx]
        key = "cond_frame_outputs" if index in store["cond_frame_outputs"] else "non_cond_frame_outputs"
        if index in store[key]:
            store[key][index]["maskmem_features"] = memory
            store[key][index]["maskmem_pos_enc"] = position

    def commit(self, session, index, decisions):
        """``decisions``: {object id: None (not memory) | True (as predicted) | bool mask (only these pixels)}."""
        torch = self.torch
        stamp, pending = session._hh_pending
        if stamp != index:
            raise ValueError("commit for another frame than the last step")
        with torch.inference_mode():
            for obj_id, keep in decisions.items():
                if keep is None or keep is False or obj_id not in pending:
                    continue
                p = pending[obj_id]
                out = dict(p["out"])
                if isinstance(keep, np.ndarray):
                    high = out["high_res_masks"]
                    drop = labels.resize_nearest(~keep, (high.shape[-1], high.shape[-2]))
                    drop = torch.from_numpy(drop).to(high.device)
                    high = high.clone()
                    high[..., drop] = torch.minimum(high[..., drop], torch.tensor(-10.0, device=high.device, dtype=high.dtype))
                    out["high_res_masks"] = high
                session.store_output(p["obj_idx"], index, output_value=out, is_conditioning_frame=p["is_init"])
                if not p["is_init"]:
                    session.frames_tracked_per_obj[p["obj_idx"]][index] = {"reverse": p["reverse"]}
                self._encode(session, index, p["obj_idx"], out, p["prompted"])
        self._prune(session, index)

    def condition_object(self, session, index, image, obj_id, mask):
        """Make a verified mask this frame's conditioning memory for ONE object (the others are untouched)."""
        torch = self.torch
        obj_idx = session.obj_id_to_idx(obj_id)
        store = session.output_dict_per_obj[obj_idx]
        store["non_cond_frame_outputs"].pop(index, None)
        session.frames_tracked_per_obj[obj_idx].pop(index, None)
        self.prompt(session, index, {obj_id: mask}, image.shape[:2])
        mask_inputs = session.mask_inputs_per_obj[obj_idx].get(index)
        if obj_id in session.obj_with_new_inputs:
            session.obj_with_new_inputs.remove(obj_id)
        with torch.inference_mode():
            out = self.video._run_single_frame_inference(
                inference_session=session, obj_idx=obj_idx, frame_idx=index, batch_size=1, is_init_cond_frame=True,
                point_inputs=None, mask_inputs=mask_inputs, reverse=False, streaming=True)
            session.store_output(obj_idx, index, output_value=out, is_conditioning_frame=True)
            self._encode(session, index, obj_idx, out, True)
        self._prune(session, index)
        return index in store["cond_frame_outputs"]

    def rewind(self, session, obj_id, indices):
        """Drop these frames from one object's non-conditioning memory (its seed and anchors stay)."""
        obj_idx = session.obj_id_to_idx(obj_id)
        for index in indices:
            session.output_dict_per_obj[obj_idx]["non_cond_frame_outputs"].pop(index, None)
            session.frames_tracked_per_obj[obj_idx].pop(index, None)


# ============================================================================ per-object state

class ObjectTrack:
    """One selected object's state in one direction (as run_tracker keeps for its single target)."""

    def __init__(self, k, selection, seed_full, seed_small, seed_rgb_small, cfg, scale):
        self.k, self.selection = k, selection
        self.colour = ColourModel(seed_rgb_small, seed_small, cfg, scale)
        self.guard = Guard(cfg, scale)
        self.prior = cues.LocationPrior(cfg)
        self.target, self.target_small = seed_full, seed_small
        self.seed_small = seed_small
        self.tracklet, self.previous = None, None
        self.tentative, self.last_seen, self.accepted_areas = [], None, []
        self.history = []          # [(sam index, overlap share with others)] of admitted frames, newest last

    def typical(self):
        return float(np.median(self.accepted_areas[-30:])) if self.accepted_areas else float(self.seed_small.sum())

    def reference(self, expected):
        """Where this object should be: the flow-carried prior, else the last-seen mask while recent."""
        if expected is not None and expected.any():
            return expected
        return None


def _overlap(a, b):
    small = min(int(a.sum()), int(b.sum()))
    return float((a & b).sum()) / small if small else 0.0


def neighbour_negative(mask, sx, sy):
    if mask.sum() < 4:
        return []
    x, y = interior_point(mask)
    return [[(x + .5) * sx - .5, (y + .5) * sy - .5]]


def _share(mask, other):
    return float((mask & other).sum()) / max(int(mask.sum()), 1)


# ============================================================================ driver

def resolve_seeds(rgb, depth, taps_px, prompt_text, models, cfg, hand=None, *, check_negatives=False):
    """One seed mask per tap; the other taps are negative points, so touching objects are split. Returns
    (masks, notes). A tap that resolves to nothing raises (the user must tap again)."""
    none = np.zeros(rgb.shape[:2], bool)
    hand = none if hand is None else hand
    masks, notes = [], []
    for k, (x, y) in enumerate(taps_px):
        others = [p for j, p in enumerate(taps_px) if j != k]
        note = {}
        obj, _ = models.seed_mask(rgb, points=[[x, y]] + [list(p) for p in others],
                                  point_labels=[1] + [0] * len(others), hand_mask=hand,
                                  prompt=prompt_text if k == 0 else "", depth=depth.get("depth"),
                                  valid=depth.get("valid"), diagnostics=note)
        obj = obj & ~hand
        if not obj.any():
            raise ValueError(seed_problem(note) or f"Tap {k + 1} does not resolve to an object; tap it again")
        masks.append(obj)
        notes.append(note)
    if check_negatives:
        # A decoder can cut a tiny hole at a negative click yet swallow nearly
        # the entire neighbouring selection. Validate the regions, too.
        resolved = list(masks)
        for k, obj in enumerate(masks):
            others = [p for j, p in enumerate(taps_px) if j != k]
            peers = [m for j, m in enumerate(masks) if j != k and m.sum() < obj.sum()
                     and (m & obj).sum() > .5 * m.sum()]
            if not peers and not any(_at(obj, others)):
                continue
            point = taps_px[k]
            _, _, alternatives = models.image_mask(
                rgb, points=[list(point)] + [list(p) for p in others],
                point_labels=[1] + [0] * len(others), return_alternatives=True)
            valid = []
            for score_mask, score in alternatives:
                candidate = score_mask & ~hand
                if (all(_at(candidate, [point])) and not any(_at(candidate, others))
                        and candidate.mean() >= cfg["min_visible_fraction"]
                        and all((candidate & peer).sum() <= .1 * peer.sum() for peer in peers)):
                    valid.append((score, candidate))
            if valid:
                resolved[k] = max(valid, key=lambda item: item[0])[1]
                notes[k]["disputed_mask"] = obj & ~resolved[k]
        masks = resolved
    return masks, notes


def duplicates_of(masks, threshold):
    """Component id per tap: taps whose seed masks overlap at least ``threshold`` (IoU) are one object."""
    component, pairs = [], []
    for k, mask in enumerate(masks):
        same = None
        for j in range(k):
            iou = float((mask & masks[j]).sum() / max((mask | masks[j]).sum(), 1))
            if iou >= threshold:
                same = component[j]
                pairs.append({"taps": [j, k], "seed_iou": round(iou, 4)})
                break
        component.append(same if same is not None else max(component, default=0) + 1)
    return component, pairs


def run_joint(job_dir, request, models, *, combined=False):
    """Track every selected object of ``request['taps']`` (the scan request's included whole-object taps) and
    publish into ``request['staging']`` (see the module doc)."""
    root = Path(job_dir)
    cfg = tracker_config(request.get("tracker"))
    jcfg = joint_config(request.get("joint"))
    frames = [f for f in read_json(root / "hh/frames.json")["frames"] if f.get("use", {}).get("track", False)]
    frames.sort(key=lambda f: (f["t"], f["id"]))
    if not frames:
        raise ValueError("No tracking frames")
    ids = [f["id"] for f in frames]
    seed = request["seed"]
    taps = request["taps"]
    if len(taps) < 2:
        raise ValueError("The joint tracker needs at least two taps")
    if int(seed["frame_id"]) not in ids or any(int(t["frame_id"]) != int(seed["frame_id"]) for t in taps):
        raise ValueError("Every tap must lie on the seed frame of the tracking sequence")
    spaces = read_json(root / "hh/spaces.json")
    stage = (root / request["staging"]).resolve()
    if not stage.is_relative_to(root.resolve() / "hh") or stage.is_relative_to(root.resolve() / "hh/masks"):
        raise ValueError("Use a job-local staging directory outside immutable masks")
    stage.mkdir(parents=True, exist_ok=True)
    start_index = ids.index(int(seed["frame_id"]))
    prompt_text = request.get("prompt", "")
    events, warnings, timings = [], [], []
    started = time.perf_counter()

    def image(i):
        with Image.open(root / f"hh/track/f_{ids[i]:06d}.jpg") as im:
            return np.array(im.convert("RGB"))

    def depth_of(i):
        path = root / f"hh/depth/f_{ids[i]:06d}.npz"
        if not path.exists():
            return {}
        with np.load(path, allow_pickle=False) as d:
            return {"depth": d["depth"], "valid": d["valid"],
                    "timing_uncertainty_s": float(d["t_unc_ms"]) / 1000 if "t_unc_ms" in d else 0.}

    def detect_hands(rgb, union, ratio_max, depth, fid, trigger):
        """Hand candidates gated against the UNION of the selected objects."""
        hand, rejected = np.zeros(rgb.shape[:2], bool), 0
        for candidate in models.hands(rgb):
            if hand_is_scene(candidate, cfg):
                events.append({"event": "hand_rejected_as_scene", "id": fid})
            elif hand_is_target(candidate, union, ratio_max, cfg) or not hand_is_occluder(
                    candidate, depth.get("depth"), depth.get("valid"), cfg):
                rejected += 1
            else:
                hand |= candidate
        if rejected:
            events.append({"event": "hand_rejected_as_target", "id": fid, "count": rejected, "trigger": trigger})
        return hand & ~union

    # ---------------------------------------------------------------- seeds
    seed_rgb, seed_depth = image(start_index), depth_of(start_index)
    full_shape = seed_rgb.shape[:2]
    taps_px = []
    for t in taps:
        point = _points(int(seed["frame_id"]), {}, {**seed, "x": t["point"][0], "y": t["point"][1],
                                                     "nx": t["point"][0], "ny": t["point"][1]}, spaces,
                        full_shape, root)
        taps_px.append(point[0][:2])
    masks0, notes = resolve_seeds(seed_rgb, seed_depth, taps_px, prompt_text, models, cfg, check_negatives=combined)
    union0 = np.logical_or.reduce(masks0)
    seed_hand = detect_hands(seed_rgb, union0, None, seed_depth, ids[start_index], "seed")
    if seed_hand.any():
        masks0, notes = resolve_seeds(seed_rgb, seed_depth, taps_px, prompt_text, models, cfg, hand=seed_hand,
                                      check_negatives=combined)
    component, duplicate_pairs = duplicates_of(masks0, jcfg["duplicate_iou"])
    if combined:
        # Seed proposals may overlap (including two taps on the same connected piece).
        # Keep the whole union, and retain evidence near every tap even if SAM gives two
        # identical proposals. No seed may certify another one's motion or coverage.
        objects = [(k, tap["id"], mask) for k, (tap, mask) in enumerate(zip(taps, masks0), 1)]
        component = list(range(1, len(objects) + 1))
        union = np.logical_or.reduce(masks0)
        disputed = np.zeros_like(union)
        for note in notes:
            if "disputed_mask" in note:
                disputed |= note["disputed_mask"]
        disputed &= ~_dilate(union | seed_hand, 3)
        if disputed.mean() < cfg["min_visible_fraction"]:
            disputed.fill(False)
        raw, rows, timings, hand_found = track_combined(
            ids, start_index, image, objects, seed_hand, models, cfg, taps_px, disputed)
        return _publish(root, stage, request, cfg, jcfg, frames, ids, objects, raw, rows,
                        events, warnings, duplicate_pairs, taps, component, hand_found,
                        timings, started, models, spaces, seed, image)
    keep = sorted({component.index(c) for c in set(component)})
    for pair in duplicate_pairs:
        a, b = pair["taps"]
        warnings.append(f"Taps {taps[a]['id']} and {taps[b]['id']} selected the same object (seed masks overlap "
                        f"{pair['seed_iou']:.2f}); it is kept once.")
    objects = [(n + 1, taps[k]["id"], masks0[k]) for n, k in enumerate(keep)]
    # exclusive seeds: a pixel two seeds claim belongs to neither
    claimed = np.sum([m for _, _, m in objects], axis=0)
    objects = [(k, sid, m & (claimed == 1)) for k, sid, m in objects]
    size = cues.work_size(full_shape, cfg["work_side"])
    scale = size[0] / full_shape[1]
    sx, sy = full_shape[1] / size[0], full_shape[0] / size[1]

    def small(mask):
        return cues.shrink(mask, size)

    seam = max(1, int(round(jcfg["seam_px"])))
    raw = {}         # fid -> {"objects": {k: (accepted exclusive, proposed)}, "hand": mask, "contested": mask}
    rows = {}        # fid -> {k: row}
    hand_found = False
    for reverse in (False, True):
        order = list(range(start_index, len(ids))) if not reverse else list(range(start_index, -1, -1))
        session = models.start(full_shape, reverse=reverse)
        seed_small_rgb = cues.shrink(seed_rgb, size)
        tracks = {k: ObjectTrack(k, sid, m, small(m), seed_small_rgb, cfg, scale) for k, sid, m in objects}
        flow = cues.Flow()
        previous_gray, sam_step, hand_prev = None, 0, None
        for position, i in enumerate(order):
            began = time.perf_counter()
            fid = ids[i]
            rgb, depth = (seed_rgb, seed_depth) if i == start_index else (image(i), depth_of(i))
            small_rgb = cues.shrink(rgb, size)
            gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
            view, view_stats = cues.observability(gray, cfg)
            anchor = i == start_index
            if view != "ok" and not anchor:
                for tr in tracks.values():
                    tr.prior.reset()
                    tr.previous, tr.tentative = "lost", []
                previous_gray, hand_prev = None, None
                if not (reverse and anchor):
                    raw[fid] = {"objects": {k: (np.zeros(full_shape, bool), np.zeros(full_shape, bool),
                                                np.zeros(full_shape, bool)) for k in tracks},
                                "hand": np.zeros(full_shape, bool), "contested": np.zeros(full_shape, bool)}
                    rows[fid] = {k: {"identity_status": "lost", "reason": "unobservable", "unexplained": False,
                                     "direction": "backward" if reverse else "forward"} for k in tracks}
                continue
            index = start_index - sam_step if reverse else start_index + sam_step
            sam_step += 1
            expected = {k: None for k in tracks}
            if previous_gray is not None:
                back, error = flow.between(previous_gray, gray)
                for k, tr in tracks.items():
                    expected[k] = tr.prior.advance(back, error)
            else:
                for tr in tracks.values():
                    tr.prior.reset()
            previous_gray = gray
            evaluated = {k: tr.colour.evaluate(small_rgb) for k, tr in tracks.items()}
            ratio = {k: e[0] for k, e in evaluated.items()}
            inputs = {}
            if anchor:
                inputs = {k: m for k, _, m in objects}
                if seed_hand.any():
                    inputs[HAND] = seed_hand
            else:
                union_small = np.logical_or.reduce([expected[k] if expected[k] is not None else tracks[k].target_small
                                                    for k in tracks])
                novelty = np.logical_and.reduce([e[1] for e in evaluated.values()])
                found = cues.hand_evidence(small_rgb, novelty, union_small, hand_prev, depth.get("depth"),
                                           depth.get("valid"), None, cfg)
                if found is not None and (hand_prev is None or found[0].sum() >= .5 * hand_prev.sum()):
                    union_full = np.logical_or.reduce([tr.target for tr in tracks.values()])
                    ratio_max = np.max(np.stack(list(ratio.values())), axis=0)
                    ratio_full = cv2.resize(ratio_max.astype(np.float32), (full_shape[1], full_shape[0]),
                                            interpolation=cv2.INTER_NEAREST)
                    hand_new = detect_hands(rgb, union_full, ratio_full, depth, fid, "evidence")
                    if hand_new.any():
                        inputs[HAND] = hand_new
            if inputs:
                models.prompt(session, index, inputs, full_shape)
            proposals = models.step(session, rgb, index)
            hand = proposals.get(HAND, (None, None))
            hand = hand[0] if hand[0] is not None and (hand[1] is None or hand[1] > cfg["presence_logit"]) else None
            hand = hand if hand is not None else np.zeros(full_shape, bool)
            hand_small = small(hand)

            # ------------------------------------------------ each object on its own (nothing committed)
            proposal = {}
            for k, tr in tracks.items():
                mask, logit = proposals.get(k, (np.zeros(full_shape, bool), None))
                # the other objects where they were last accepted (a lost object blocks nothing)
                others_full = np.logical_or.reduce([tracks[j].target if tracks[j].previous in (None, "tracking")
                                                    else np.zeros(full_shape, bool) for j in tracks if j != k]) if len(tracks) > 1 else np.zeros(full_shape, bool)
                others_small = np.logical_or.reduce([expected[j] if expected[j] is not None else tracks[j].target_small
                                                     for j in tracks if j != k]) if len(tracks) > 1 else np.zeros_like(tr.target_small)
                obj = mask & ~hand
                contested_hand = mask & hand
                obj_small = small(obj)
                coloured = ratio[k] > cfg["colour_tau"]
                exp = expected[k]
                info = {"logit": None if logit is None else round(float(logit), 3), "source": "propagation"}
                presence_logit, reprompted, completed = logit, False, False
                if not anchor and exp is not None and exp.any():
                    agree = cues.iou(obj_small, exp)
                    dip = logit is not None and logit <= cfg["presence_logit"]
                    rescue = float(coloured[exp].mean()) >= cfg["prior_colour_rescue"]
                    if (agree < cfg["prior_iou"] and (obj_small.any() or rescue)) or (dip and rescue):
                        points, box, negatives = prior_prompt(exp, coloured & ~others_small, hand_small, full_shape)
                        negatives = negatives + neighbour_negative(others_small, sx, sy)
                        result = models.box_mask(session, index, rgb, points, box, negatives=negatives) & ~hand & ~others_full
                        old = 0. if dip else proposal_score(obj_small, exp, coloured, cfg)
                        new = proposal_score(small(result), exp, coloured, cfg)
                        if new > old + cfg["prior_margin"]:
                            obj, obj_small, reprompted, presence_logit = result, small(result), True, None
                            info["source"] = "prior"
                if not anchor and obj_small.any():
                    candidate = completion_candidate(obj_small, ratio[k], cfg, hand_small | others_small)
                    if candidate is not None:
                        grown, points, box = candidate
                        points = [[(x + .5) * sx - .5, (y + .5) * sy - .5] for x, y in points]
                        box = [box[0] * sx, box[1] * sy, (box[2] + 1) * sx, (box[3] + 1) * sy]
                        negatives = neighbour_negative(others_small, sx, sy)
                        result = models.box_mask(session, index, rgb, points, box, negatives=negatives) & ~hand & ~others_full
                        completed, _ = verify_completion(small(result), obj_small, grown, cfg)
                        if completed:
                            obj, obj_small = result, small(result)
                            info["source"] = "completion"
                entering = tr.previous != "tracking" and exp is None and not anchor
                status, reason, scores = tr.guard.judge(obj_small, None if anchor else presence_logit, ratio[k],
                                                        hand_small, frames[i]["t"], **depth, prior=exp,
                                                        entering=entering, commit=False)
                pending = tr.guard.pending
                # re-entry: track-before-confirm, and a re-seed at the last-seen place after a SHORT gap only
                typical = tr.typical()
                plausible = (status == "lost" and reason == "weak_entry" and logit is not None
                             and logit >= cfg["enter_logit"] and typical > 0
                             and 1 / cfg["area_jump"] <= obj_small.sum() / typical <= cfg["area_jump"])
                if plausible:
                    check, _, _ = tr.guard.judge(obj_small, logit, ratio[k], hand_small, frames[i]["t"], **depth,
                                                 ignore_colour=True, commit=False)
                    plausible, pending = check == "tracking", tr.guard.pending
                reseeded = False
                if (not plausible and status == "lost" and reason in ("absent", "weak_entry") and not anchor
                        and tr.last_seen is not None and position - tr.last_seen["position"] <= jcfg["reseed_max_frames"]):
                    box = last_seen_box(tr.last_seen["small"], cfg["reseed_grow"], full_shape)
                    negatives = neighbour_negative(others_small, sx, sy)
                    candidate = models.box_mask(session, index, rgb, [], box, negatives=negatives) & ~hand & ~others_full
                    cs = small(candidate)
                    if typical > 0 and 1 / cfg["area_jump"] <= cs.sum() / typical <= cfg["area_jump"]:
                        check, _, _ = tr.guard.judge(cs, None, ratio[k], hand_small, frames[i]["t"], **depth,
                                                     ignore_colour=True, commit=False)
                        if check == "tracking":
                            obj, obj_small, plausible, reseeded, pending = candidate, cs, True, True, tr.guard.pending
                            info["source"] = "reseed"
                if plausible:
                    entry = {"fid": fid, "obj": obj, "small": obj_small, "position": position, "pending": pending,
                             "rgb": small_rgb, "hand_small": hand_small}
                    adjacent = (tr.tentative and tr.tentative[-1]["position"] == position - 1
                                and cues.iou(obj_small, tr.tentative[-1]["small"]) >= cfg["confirm_iou"])
                    chain = tr.tentative + [entry] if adjacent else [entry]
                    if len(chain) >= cfg["confirm_frames"]:
                        status, reason = "tracking", "confirmed_entry"
                        info["confirmed_entry"] = [e["fid"] for e in chain]
                    else:
                        info["entry_candidate"] = True
                    info["chain"] = chain
                proposal[k] = {"status": status, "reason": reason, "mask": obj, "small": obj_small, "raw": mask,
                               "pending": pending, "contested_hand": contested_hand, "scores": scores, "info": info,
                               "condition": completed or reprompted or reseeded, "logit": logit, "expected": exp}

            # ------------------------------------------------ joint decision
            accepted = {k for k, p in proposal.items() if p["status"] == "tracking"}
            refs = {k: (expected[k] if expected[k] is not None and expected[k].any() else
                        tracks[k].last_seen["small"] if tracks[k].last_seen is not None
                        and position - tracks[k].last_seen["position"] <= cfg["prior_max_gap"] else None)
                    for k in tracks}
            for k in sorted(accepted):
                if anchor:
                    continue
                p = proposal[k]
                own = cues.iou(p["small"], refs[k]) if refs[k] is not None else None
                other = max((cues.iou(p["small"], refs[j]) for j in tracks if j != k and refs[j] is not None), default=0.)
                p["info"]["assign"] = {"own": None if own is None else round(own, 3), "other": round(other, 3)}
                if (own is not None and own < other + jcfg["assign_margin"]) or (own is None and other > jcfg["entry_max_other"]):
                    p.update(status="uncertain", reason="identity_ambiguous")
                    accepted.discard(k)
            quarantined = set()
            ordered = sorted(accepted)
            for a_i, a in enumerate(ordered):
                for b in ordered[a_i + 1:]:
                    if a in quarantined or b in quarantined:
                        continue
                    if _overlap(proposal[a]["mask"], proposal[b]["mask"]) <= jcfg["conflict_overlap"]:
                        continue
                    if anchor:
                        continue
                    fit = {k: (cues.iou(proposal[k]["small"], refs[k]) if refs[k] is not None else 0.) for k in (a, b)}
                    if fit[a] >= fit[b] + jcfg["blame_margin"]:
                        blamed = [b]
                    elif fit[b] >= fit[a] + jcfg["blame_margin"]:
                        blamed = [a]
                    else:
                        blamed = [a, b]
                    for k in blamed:
                        quarantined.add(k)
                        proposal[k].update(status="uncertain", reason="identity_conflict")
                    events.append({"event": "identity_conflict", "id": fid, "objects": [a, b], "blamed": blamed,
                                   "fit": {str(k): round(v, 3) for k, v in fit.items()}})
            accepted -= quarantined
            claims = np.sum([proposal[k]["mask"] for k in accepted], axis=0) if accepted else np.zeros(full_shape, int)
            contested = claims > 1
            if seam > 0 and len(accepted) > 1:
                for k in accepted:
                    near_other = _dilate(np.logical_or.reduce([proposal[j]["mask"] for j in accepted if j != k]), seam)
                    contested |= proposal[k]["mask"] & near_other
            for k in quarantined:
                tr = tracks[k]
                drop = []
                for idx, share in reversed(tr.history):
                    if share < jcfg["rewind_overlap"] or len(drop) >= jcfg["rewind_max_frames"]:
                        break
                    drop.append(idx)
                if drop:
                    models.rewind(session, k, drop)
                    tr.history = [h for h in tr.history if h[0] not in drop]
                proposal[k]["info"]["rewound"] = drop

            # ------------------------------------------------ commit
            decisions = {HAND: True}
            for k, p in proposal.items():
                others = np.logical_or.reduce([proposal[j]["mask"] for j in accepted if j != k]) \
                    if len(accepted - {k}) else np.zeros(full_shape, bool)
                if anchor:
                    # The seed is the only identity reference: it is always memory (SAM needs one conditioning
                    # frame per object), even when a guard doubts it; that doubt is put to the user.
                    decisions[k] = True
                    if p["status"] != "tracking" and not reverse:
                        warnings.append(f"The seed mask of selected object {k} failed the {p['reason']} guard; "
                                        "check the seed frame in review.")
                elif p["status"] == "tracking":
                    decisions[k] = p["mask"] & ~others & ~contested
                elif p["status"] == "lost":
                    decisions[k] = True            # SAM keeps modelling the disappearance
                else:
                    decisions[k] = None            # uncertain, ambiguous, conflict: never memory
                p["memory"] = decisions[k] is not None
            models.commit(session, index, decisions)
            for k, p in proposal.items():
                tr = tracks[k]
                exclusive = p["mask"] & ~contested if p["status"] == "tracking" else np.zeros(full_shape, bool)
                if p["status"] == "tracking":
                    others_small = small(np.logical_or.reduce([proposal[j]["mask"] for j in accepted if j != k])) \
                        if len(accepted - {k}) else np.zeros_like(p["small"])
                    for e in p["info"].get("chain", [])[:-1]:
                        tr.guard.accept(e["pending"])
                    if p["pending"] is not None:
                        tr.guard.accept(p["pending"])
                    learn = p["small"] & ~_dilate(hand_small, 2) & ~_dilate(others_small, 2)
                    if p["scores"].get("by_continuity") or p["reason"] == "confirmed_entry":
                        tr.colour.add_object(small_rgb, learn, cfg["colour_learn_weight"])
                    tr.colour.update(small_rgb, p["small"] | others_small)
                    tr.target, tr.target_small = p["mask"], p["small"]
                    tr.prior.accept(p["small"])
                    tr.accepted_areas.append(int(p["small"].sum()))
                    tr.last_seen = {"small": p["small"], "position": position}
                    others_raw = np.logical_or.reduce([proposal[j]["raw"] for j in tracks if j != k]) if len(tracks) > 1 else np.zeros(full_shape, bool)
                    tr.history.append((index, _share(p["mask"], others_raw)))
                    if p["condition"] and not anchor:
                        p["info"]["conditioned"] = bool(models.condition_object(session, index, rgb, k, exclusive))
                    if tr.previous != "tracking" or tr.tracklet is None:
                        first = p["info"]["confirmed_entry"][0] if p["reason"] == "confirmed_entry" else fid
                        if tr.previous is not None and not anchor:
                            events.append({"event": "reacquired", "id": first, "object": k,
                                           "direction": "backward" if reverse else "forward"})
                        tr.tracklet = f"o{k}t{first}"
                    if p["reason"] == "confirmed_entry":
                        for e in p["info"].get("chain", [])[:-1]:
                            if e["fid"] in rows and not (reverse and e["fid"] == ids[start_index]):
                                prev = raw[e["fid"]]["objects"][k]
                                raw[e["fid"]]["objects"][k] = (e["obj"] & ~raw[e["fid"]]["contested"], prev[1], prev[2])
                                rows[e["fid"]][k].update(identity_status="tracking", tracklet_id=tr.tracklet,
                                                         reason="confirmed_entry")
                    tr.tentative = []
                else:
                    tr.tentative = p["info"].get("chain", []) if p["info"].get("entry_candidate") else []
                tr.previous = p["status"]
                p["exclusive"] = exclusive
            hand_prev = hand_small if hand_small.any() else None
            if reverse and anchor:
                continue           # the forward pass wrote the seed frame
            hand_found |= bool(hand.any())
            contested_all = contested.copy()
            for p in proposal.values():
                contested_all |= p["contested_hand"]
            def full(m):
                return cv2.resize(m.astype(np.uint8), (full_shape[1], full_shape[0]),
                                  interpolation=cv2.INTER_NEAREST).astype(bool) if m is not None else np.zeros(full_shape, bool)
            raw[fid] = {"objects": {k: (p["exclusive"], p["raw"], full(refs[k])) for k, p in proposal.items()},
                        "hand": hand, "contested": contested_all}
            rows[fid] = {}
            for k, p in proposal.items():
                typical = tracks[k].typical()
                coloured = ratio[k] > cfg["colour_tau"]
                unexplained = p["status"] == "lost" and bool(p["info"].get("entry_candidate") or object_blob(
                    coloured & ~hand_small, cfg["unexplained_blob_fraction"] * typical))
                info = {key: v for key, v in p["info"].items() if key != "chain"}
                rows[fid][k] = {"identity_status": p["status"], "reason": "trusted_anchor" if anchor else p["reason"],
                                "tracklet_id": tracks[k].tracklet if p["status"] == "tracking" else None,
                                "unexplained": unexplained, "memory": p["memory"], "sam_index": index,
                                "direction": "backward" if reverse else "forward",
                                "pixels": int(p["exclusive"].sum()), "proposed_pixels": int(p["raw"].sum()),
                                "scores": {key: v for key, v in p["scores"].items() if not isinstance(v, np.ndarray)},
                                **info}
            timings.append(time.perf_counter() - began)
            progress(.9 * len(timings) / len(ids), f"Following {len(tracks)} selected objects {len(timings)}/{len(ids)}")
    return _publish(root, stage, request, cfg, jcfg, frames, ids, objects, raw, rows, events, warnings,
                    duplicate_pairs, taps, component, hand_found, timings, started, models, spaces, seed, image)


def carry_support(target, carried):
    """Attribute evidence for reconstruction without changing the foreground or SAM memory.

    A disconnected region with one substantial flow overlap inherits that seed label.
    When pieces touch, retain only the pixels supported unambiguously by optical flow.
    """
    count, regions = cv2.connectedComponents(target.astype(np.uint8))
    out = np.zeros(target.shape, np.uint8)
    votes = np.sum(list(carried.values()), axis=0)
    for number in range(1, count):
        region = regions == number
        candidates = [k for k, mask in carried.items() if (mask & region).sum() >= 4]
        if len(candidates) == 1 and carried[candidates[0]][region].mean() >= .25:
            out[region] = candidates[0]
        else:
            for k in candidates:
                out[region & carried[k] & (votes == 1)] = k
    return out


def track_combined(ids, seed_index, image, objects, seed_hand, models, cfg, taps_px, seed_disputed):
    """One SAM foreground id and one memory for the target in each direction."""
    union = np.logical_or.reduce([mask for _, _, mask in objects])
    shape = union.shape
    size = cues.work_size(shape, cfg["work_side"])
    empty = np.zeros(shape, bool)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    distances = [np.where(mask, (xx - x)**2 + (yy - y)**2, np.inf)
                 for (_, _, mask), (x, y) in zip(objects, taps_px)]
    closest = np.argmin(distances, axis=0) + 1
    seeds = {k: cues.shrink(mask & (closest == k), size) for k, _, mask in objects}
    rows, raw, timings = {}, {}, []
    hand_found = False
    for reverse in (False, True):
        session = models.start(shape, reverse=reverse)
        flow = cues.Flow()
        prior_gray = None
        carried = seeds.copy()
        order = range(seed_index, -1, -1) if reverse else range(seed_index, len(ids))
        for index in order:
            began = time.perf_counter()
            rgb = image(index)
            gray = cv2.cvtColor(cues.shrink(rgb, size), cv2.COLOR_RGB2GRAY)
            seed_frame = index == seed_index
            if seed_frame:
                prompts = {1: union}
                if seed_hand.any():
                    prompts[HAND] = seed_hand
                if seed_disputed.any():
                    prompts[DISPUTED] = seed_disputed
                models.prompt(session, index, prompts, shape)
            prediction = models.step(session, rgb, index)
            target, score = prediction[1]
            hand, hand_score = prediction.get(HAND, (empty, None))
            if hand_score is not None and hand_score <= cfg["presence_logit"]:
                hand = empty
            if seed_frame:
                target, hand = union, seed_hand
            elif abs(index - seed_index) % (cfg["hand_detect_every"] or 8) == 0:
                # Hands can enter after the taps. Exclude scene-sized detections.
                for mask in models.hands(rgb):
                    if not hand_is_scene(mask, cfg):
                        hand = hand | mask
            target = target & ~hand
            disputed, disputed_score = prediction.get(DISPUTED, (empty, None))
            if seed_frame:
                disputed = seed_disputed
            elif disputed_score is not None and disputed_score <= cfg["presence_logit"]:
                disputed = empty
            disputed = disputed & ~target & ~hand
            view, _ = cues.observability(gray, cfg)
            usable = bool(target.any() and (seed_frame or (
                view == "ok" and (score is None or score > cfg["presence_logit"]))))
            decisions = {1: True if seed_frame else target if usable else None, HAND: True}
            if DISPUTED in prediction:
                decisions[DISPUTED] = True if seed_frame else disputed
            models.commit(session, index, decisions)
            small_target = cues.shrink(target, size)
            if prior_gray is not None:
                back, err = flow.between(prior_gray, gray)
                carried = {k: cues.warp(mask, back) & (err <= cfg["prior_fb_px"]) for k, mask in carried.items()}
            support = carry_support(small_target, carried)
            carried = {k: support == k for k in carried}
            prior_gray = gray
            if reverse and seed_frame:
                continue
            fid = ids[index]
            inst = labels.resize_nearest(support, shape[::-1])
            inst[~target] = 0
            status = "tracking" if usable else "uncertain"
            rows[fid] = {k: {"identity_status": status if (inst == k).any() else "uncertain",
                             "tracklet_id": "target" if usable else None,
                             "direction": "backward" if reverse else "forward"} for k in carried}
            raw[fid] = {"target": target, "support": inst, "hand": hand, "contested": disputed,
                        "status": status, "objects": {k: (inst == k, inst == k, empty) for k in carried}}
            hand_found |= bool(hand.any())
            timings.append(time.perf_counter() - began)
            progress(.9 * len(rows) / len(ids), f"Following combined target {len(rows)}/{len(ids)}")
    return raw, rows, timings, hand_found


def _object_status(row):
    return row["identity_status"]


def _confidently_absent(row):
    return row["identity_status"] == "lost" and not row.get("unexplained")


def fuse_frame(objects_raw, hand, contested, object_rows, cfg, shape):
    """(label map, instance map, status) for one frame. ``objects_raw[k]``: (exclusive accepted mask, proposed
    mask, reference = where the object was expected).

    Object pixels: the exclusive accepted masks. An object that is neither usable nor confidently absent marks its
    proposal and its expected place uncertain (not the pixels a usable object owns: a refused claim loses to an
    accepted one); with neither known, the frame is not usable for the union (that object's pixels would otherwise
    read as background and carve it away)."""
    union = np.zeros(shape, bool)
    instances = np.zeros(shape, np.uint8)
    unknown = contested.copy()
    blocked = False
    for k, (exclusive, _, _) in objects_raw.items():
        if object_rows[k]["identity_status"] == "tracking":
            union |= exclusive
            instances[exclusive] = k
    for k, (exclusive, proposed, reference) in objects_raw.items():
        row = object_rows[k]
        if row["identity_status"] != "tracking" and not _confidently_absent(row):
            region = (proposed | reference) & ~union
            if region.any():
                unknown |= _dilate(region, 3) & ~union
            else:
                blocked = True
    lab = labels.compose(union & ~unknown, hand, contact_band_px=cfg["contact_band_px"], disagreement=unknown & ~hand)
    if not hand.any():
        lab = labels.widen_uncertain(lab, cfg["no_hand_band_px"])
    instances[lab != labels.OBJECT] = 0
    tracked = any(r["identity_status"] == "tracking" for r in object_rows.values())
    if tracked and not blocked:
        status = "tracking"
    elif tracked or any(not _confidently_absent(r) for r in object_rows.values()):
        status = "uncertain"
    else:
        status = "lost"
    if status != "tracking":
        lab[lab == labels.OBJECT] = labels.UNCERTAIN
        instances.fill(0)
    return lab, instances, status


def _publish(root, stage, request, cfg, jcfg, frames, ids, objects, raw, rows, events, warnings, duplicate_pairs,
             taps, component, hand_found, timings, started, models, spaces, seed, image):
    for sub in ("labels_track", "labels", "instances_track", "instances", "thumbs", "review"):
        (stage / sub).mkdir(parents=True, exist_ok=True)
    for k, _, _ in objects:
        (stage / "objects" / str(k)).mkdir(parents=True, exist_ok=True)
    review_index, fused_rows = [], []
    spread = set(np.linspace(0, len(frames) - 1, min(cfg["review_spread_count"], len(frames)), dtype=int))
    for i, frame in enumerate(frames):
        fid = frame["id"]
        r = raw[fid]
        shape = r["hand"].shape
        for k, (exclusive, proposed, _) in r["objects"].items():
            code = np.zeros(shape, np.uint8)
            code[proposed] = 2
            code[r["contested"] & proposed] = 3
            code[exclusive & ~r["contested"]] = 1
            labels.save_instances(stage / "objects" / str(k) / f"f_{fid:06d}.png", code)
        if "target" in r:
            status = r["status"]
            lab = labels.compose(r["target"], r["hand"], contact_band_px=cfg["contact_band_px"],
                                 disagreement=r["contested"])
            if not r["hand"].any():
                lab = labels.widen_uncertain(lab, cfg["no_hand_band_px"])
            if status != "tracking":
                lab[lab == labels.OBJECT] = labels.UNCERTAIN
            inst = r["support"].copy()
            inst[lab != labels.OBJECT] = 0
        else:
            lab, inst, status = fuse_frame(r["objects"], r["hand"], r["contested"], rows[fid], cfg, shape)
        labels.save(stage / f"labels_track/f_{fid:06d}.png", lab)
        labels.save_instances(stage / f"instances_track/f_{fid:06d}.png", inst)
        row = {"id": fid, "identity_status": status,
               "tracklet_id": ("target" if "target" in r else "+".join(
                   str(rows[fid][k].get("tracklet_id")) for k in sorted(rows[fid]))) if status == "tracking" else None,
               "candidate": "joint", "direction": next(iter(rows[fid].values())).get("direction"),
               "excluded": False,
               "scores": {"reason": "joint_track", "unexplained": any(x.get("unexplained") for x in rows[fid].values())},
               "objects": [{"object": k, "selection": sid, **rows[fid][k]} for k, sid, _ in objects],
               "label_counts": labels.label_counts(lab),
               "component_pixels": {str(k): int((inst == k).sum()) for k, _, _ in objects}}
        if frame.get("use", {}).get("pose"):
            with Image.open(root / f"images/f_{fid:06d}.jpg") as im:
                working = labels.resize_nearest(lab, im.size)
                labels.save(stage / f"labels/f_{fid:06d}.png", working)
                labels.save_instances(stage / f"instances/f_{fid:06d}.png", labels.resize_nearest(inst, im.size))
                row["working_label_counts"] = labels.label_counts(working)
        rgb = image(i)
        thumb = root / f"hh/seg/thumbs/f_{fid:06d}.jpg"
        thumb.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(labels.overlay(rgb, lab, max_side=256)).save(thumb, quality=82)
        shutil.copy2(thumb, stage / "thumbs" / thumb.name)
        absent = status == "lost" and not row["scores"]["unexplained"]
        kind = "seed" if fid == int(seed["frame_id"]) else "uncertain" if not reconstruction_usable(row) and not absent else "spread"
        if (i in spread and not absent) or kind != "spread":
            review_index.append(write_review_image(root, rgb, lab, frame, spaces, kind, request.get("camera_position", "back")))
        fused_rows.append(row)
    atomic_json(root / "hh/review/index.json", review_index)
    shutil.copy2(root / "hh/review/index.json", stage / "review/index.json")
    for entry in review_index:
        shutil.copy2(root / "hh/review" / entry["image"], stage / "review" / entry["image"])
    usable = sum(reconstruction_usable(r) for r in fused_rows)
    review_reasons = [] if usable else ["no usable frame"]
    if not hand_found:
        warnings.append("No hand was found. Object boundaries use a wider uncertain band; review hand/occluder pixels.")
    per_object = {}
    for k, sid, _ in objects:
        statuses = Counter(r["objects"][k - 1]["identity_status"] for r in fused_rows)
        per_object[str(k)] = {"selection": sid, "counts": dict(statuses)}
    elapsed = time.perf_counter() - started
    resources = models.resources()
    resources.update(seconds=elapsed, seconds_per_frame=elapsed / len(frames), frame_seconds=timings)
    report = {"version": 1, "segmenter": "tracker", "status": "needs_review" if review_reasons else "ok",
              "review_reasons": review_reasons, "identity_config": cfg, "identity_calibration": "provisional",
              "model_revisions": MODEL_REVISIONS, "frames": fused_rows,
              "counts": dict(Counter(r["identity_status"] for r in fused_rows)), "warnings": warnings,
              "corrections": {}, "resources": resources,
              "multi_target": {"version": VERSION, "combined_target": "target" in raw[ids[0]],
                               "disputed_seed": bool("target" in raw[ids[0]] and raw[int(seed["frame_id"])]["contested"].any()),
                               "joint_config": jcfg, "seed_frame": int(seed["frame_id"]),
                               # component = the object number (taps on one object share it): recon/components
                               "selections": [{"id": t["id"], "point": t["point"], "component": c}
                                              for t, c in zip(taps, component)],
                               "objects": [{"object": k, "selection": sid} for k, sid, _ in objects],
                               "duplicates": duplicate_pairs, "per_object": per_object}}
    validate_report(report)
    atomic_json(stage / "report.json", report)
    with (stage / "events.jsonl").open("w", encoding="utf-8") as stream:
        for event in events:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
    progress(1., f"Masks complete: {report['counts']}")
    return report


def stage_masks(job_dir):
    request = read_json(Path(job_dir) / "hh/mask_request.json")
    cache = request.get("cache_dir")
    if not cache:
        from ..config import settings
        cache = str(settings.models_cache)
    models = JointTrackerModels(cache, tracker_config(request.get("tracker")))
    try:
        return run_joint(job_dir, request, models, combined=True)
    finally:
        models.close()


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "masks":
        raise SystemExit("usage: python -m scanforge_server.handheld.joint_track masks <job_dir>")
    stage_masks(Path(sys.argv[2]))
