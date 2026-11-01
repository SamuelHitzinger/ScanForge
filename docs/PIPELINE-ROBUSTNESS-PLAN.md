# Pipeline robustness: a fast test tier, presence-aware segmentation, per-stage provenance (plan, 2026-11-01)

Context: docs/HANDOFF-PIPELINE-2026-11-01.md (what has been measured), docs/SEGMENTATION-TRACKER.md
(tracker v1), docs/BUNDLESDF-ROUTE.md (route). Progress and checkpoints:
docs/PIPELINE-ROBUSTNESS-PROGRESS.md.

## 1. Problems (measured)

P1. **Late discovery.** A real job takes 1.5-2 h (ingest ~8 min, masks ~5 min, BundleSDF ~45 min per
attempt, 2 attempts + a lighter retry). The failures that cost reruns:
- GPU out-of-memory hangs (a silent worker death at ~180-250 keyframes; there is now a watchdog);
- bad first frames (an underexposed, border-cut frame 0 became BundleSDF's anchor);
- false hand detections (GroundingDINO "hand" on the black hat and on sheet folds);
- review loops (taps cause a full re-segmentation; earlier, false flags sent the user tapping);
- registration breaks at the put-down / pick-up and at border-cut entries;
- provenance that reruns ingest and masks after any code change.

None of these was visible before the long run. There is no test between the CPU unit tests (fake
models) and a full real job.

P2. **Provenance.** `provenance.code_version()` hashes every .py file in scanforge_server, so a fix in
the BundleSDF code reruns ingest (~8 min) and masks (~5 min) for every job.

P3. **Segmentation behaviour the user sees** (tracker v1, which scores 0.924 mean IoU on 40 GT frames):
- *Frame-to-frame failures.* A frame is right and the next one, with the object nearly unmoved,
  fails. Evidence:
  - seed-only runs: 9 (duck) and 3 (second recording) isolated non-tracking frames between
    tracking neighbours, all `fragmented`;
  - earlier, 19 `colour` flags (since fixed: guard 0.6 → 0.3);
  - the user tapped clusters of neighbouring frames on the second recording (877-888,
    1275-1278, 1574-1595, 847-875, 601).

  The tracker v1 has no explicit location prior. It uses SAM's memory, the colour model (only for
  completion and a guard) and an area median over 10 frames. SAM 2 picks 1 of 3 multimask candidates
  per frame by its own predicted IoU (`_single_frame_forward`, `argmax(iou_scores)`), and that pick is
  where the part-vs-whole drift (hat dropped) enters memory.
- *Hand on a fixed cadence.* GroundingDINO is queried every 15 frames, on the seed and on tapped
  frames, whether or not a hand could be there. It fires on the hat and on sheet folds. Gates reject
  these afterwards, but the query itself is wasteful and a risk.
- *No notion of "nothing to see".* Lens-covered or dark frames are fed to SAM and enter its memory.
  On empty frames SAM hallucinates small masks, which the guards then catch. The guard only
  thresholds SAM's presence logit per frame, with no temporal evidence.
- *Speed.* 0.21-0.29 s/frame, while plain SAM 2.1-L propagation is 0.084 s/frame. Most of the
  difference is Python-side full-resolution work (Lab conversion, morphology, connected components,
  distance transforms, dilations with 31 px kernels), plus GDINO and extra video passes for
  conditioning.

## 2. Evidence from the literature this plan leans on

- **SAMURAI** (Yang et al., arXiv 2411.11922): zero-shot SAM 2 tracking.
  - It chooses among SAM 2's multimask candidates by a weighted sum of the decoder's affinity
    (predicted IoU) and a Kalman-filter motion score (IoU of the candidate's box with the predicted
    box).
  - It admits memory by a hybrid of mask affinity, object score and motion score.
  - It reports large gains on LaSOT-ext and GOT-10k without training.
- **DAM4SAM** (Videnovic et al., CVPR 2025, arXiv 2411.17576): distractor-aware memory for SAM 2.
  Memory admission should be selective and should prefer frames that resolve ambiguity.
- **SAM2Long** (Ding et al., arXiv 2410.16268): keeps several candidate hypotheses across frames
  from the multimask outputs; error accumulation comes from committing to a wrong candidate.
- **MaskTrack** (Perazzi et al., CVPR 2017): the previous frame's mask, warped or as a coarse
  guide, is a strong location prior for the next frame.
- **DIS optical flow** (Kroeger et al., ECCV 2016; `cv2.DISOpticalFlow`): dense flow at hundreds of
  fps at low resolution, good enough to warp a mask one frame.
- **MediaPipe Hands** (Zhang et al., arXiv 2006.10214): the palm detector runs only when tracking
  has no confident hand (first frame or tracking lost). Otherwise the hand is tracked, with a
  presence score that decides when to re-detect. This is detection on evidence, not on a cadence.
- **Skin colour models** (Jones & Rehg, IJCV 2002; Chai & Ngan 1999, YCrCb ranges): cheap,
  high-recall skin evidence. They are reliable as a trigger, not as a decision.
- **Bayesian filtering of presence** (a 2-state HMM forward filter with sticky transitions): fuses
  noisy per-frame evidence over time, with hysteresis, so a single noisy frame cannot flip the state.
- **Log-linear (product-of-experts) fusion** of independent cues (appearance, location, colour) in
  log-odds space.

## 3. Plan

### 3.1 Per-stage code fingerprints (P2)

`provenance.stage_code_version(stage, job)`: a sha256 over the stage function module's
**static import closure** inside `scanforge_server`.
- An AST walk collects every `import` / `from ... import` statement in the module, including lazy
  imports inside functions, and resolves relative imports and packages (`__init__.py`).
- For the BundleSDF stage the digest also covers `server/scripts/bundlesdf/*`, as `_code_hash()`
  does today.
- `StageProvenance` uses this instead of the global digest. `bundlesdf.py`, `bundlesdf_route.py`,
  `feedforward.py` and `join.py` use the closure of their stage module.
- Tests:
  - ingest's closure excludes the segmenters and every BundleSDF/pose module;
  - masks' closure excludes BundleSDF, export and orient;
  - an edited BundleSDF module leaves ingest and masks valid on a real stage record (tmp job);
  - a lazily imported module counts.
- Stored jobs: their records carry the global digest, so they rerun once after the switch. This is
  documented and unavoidable without trusting stale code.
- A `fast_tier stale <job>` command prints which stages of a job a code change would rerun, before
  the server is restarted.

### 3.2 Segmentation tracker v2 (P3)

The contract stays the same (report.json, labels, review assets, statuses). The changes are inside
`track_video.py`, plus a small `presence.py` for the evidence models.

1. **Observability gate.** Before any model call: frame luma, p95 luma and depth validity.
   - A dark or blank frame (lens covered, underexposed ramp below a floor) is `lost` /
     `unobservable`.
   - It is never fed to SAM, the colour model, the guards or the hand evidence. SAM gets compact
     frame indices, so skipped frames do not break its temporal memory positions.
2. **Location prior.**
   - The last accepted mask is warped to the current frame by DIS optical flow, computed at a
     ~256 px working grid between consecutive observable frames.
   - The prior is used only when the flow is coherent: forward-backward check, and the warped area
     within bounds.
   - A constant-velocity box predictor is the fallback after gaps.
3. **Motion- and colour-aware candidate selection** (SAMURAI-style, in the decoder).
   - For the target object on tracking frames, each of SAM's 3 multimask candidates is scored:
     `s = (1-a-b)·iou_pred + a·IoU(candidate, warped prior) + b·colour_score(candidate)`.
   - `colour_score` is the share of the candidate's pixels with object-colour LLR > 0, times its
     coverage of object-coloured pixels in the prior's neighbourhood.
   - The argmax is what SAM writes into its memory, so a whole-object pick propagates.
   - Implemented by an instance-level wrapper around `Sam2VideoModel.mask_decoder`, plus a
     current-object marker set by wrapping `_run_single_frame_inference`. It is guarded by the
     installed transformers version and a unit test on the selection hook.
   - When there is no trustworthy prior (after a gap, at the seed), it falls back to SAM's own
     argmax.
4. **Consistency re-prompt.**
   - Trigger: the selected mask disagrees with a trustworthy prior (IoU < ~0.6) or SAM's presence
     logit dips while colour evidence at the predicted location is strong.
   - SAM's image head re-segments on the cached embeddings (0.023 s) from the prior's box plus
     positive points at prior ∩ object colour, and negative points on the hand.
   - The proposals are SAM's mask, this re-prompt and the colour completion (v1). All are scored
     by the same function.
   - A replaced prediction must pass the guards and becomes conditioning memory, as completion does
     now.
5. **Object presence filter.** A per-direction 2-state forward filter (present / absent) with sticky
   transitions. Its evidence:
   - SAM's object logit (as a likelihood);
   - object-colour mass near the predicted location, relative to the expected area;
   - agreement with the location prior.

   States:
   - `lost` / `absent` is declared when the posterior falls below 0.5;
   - SAM's small hallucinated masks without colour evidence on absent frames stay absent;
   - a one-frame dip with strong colour and location evidence stays present and is re-prompted
     (item 4) instead of dropped.
6. **Hand on evidence.** A cheap per-frame evidence map on the working grid marks unexplained
   foreground: pixels that
   - are outside the dilated target and the tracked hand;
   - are skin-like under a generic YCrCb prior, or under a learnt hand colour model once a hand is
     confirmed, and poorly explained by the adaptive background model;
   - or stand ≥ 3 cm in front of their local surroundings by LiDAR;
   - form a component of minimum area that touches the image border or the target (hands reach in
     from outside the view and hold the object).

   GroundingDINO + SAM box runs only when such a component exists and is not covered by the tracked
   hand, with back-off (a component that produced only rejected proposals is not re-queried for k
   frames unless it grows). The existing gates (not the target, in front of its surroundings) stay.
   A tracked hand is dropped when SAM's hand logit is ≤ 0 (v1). Counters go into the report:
   detector calls, calls on hand-free frames, rejected proposals.
7. **Guards relative to the prior.**
   - The area jump is checked against the warped prior's area, not a 10-frame median.
   - Fragments inside the dilated prior count as one region (the `fragmented` drops were the main
     remaining frame-to-frame failure).
   - The colour and depth guards stay.
8. **Speed.**
   - All Python-side per-frame work moves to the working grid (~256-384 px): colour LLR, flow,
     evidence, completion candidate, guards. Full resolution is used only for the final mask
     upsampling and labels.
   - A background thread prefetches JPEG + depth.
   - Hand masks are post-processed only when present; GDINO runs only on evidence.
   - SAM 2.1 base-plus vs large is measured on GT and adopted only if accuracy holds.

### 3.3 Fast test tier (P1): `server/scripts/fast_tier/`

It lives outside `scanforge_server`, so editing it never invalidates a stage.

**Cases** (deterministic and cached; each frame carries expected per-frame presence of the object
and the hand):

*Real slices* are hardlinked from the two recordings' ingest outputs (no re-ingest), 60-150 tracking
frames each. Object and hand presence come from the hand-checked GT where available and from the
reviewed (37-tap) revision otherwise. The slices:
1. Duck start: lens-covered dark frames, no object at the start, the object entering cut by the
   border, the seed later.
2. Second recording start: underexposed frame 0, lying on the sheet, no hand.
3. Second recording pick-up: hand enters, hand plus object.
4. Second recording tapped clusters: the frame-to-frame failure spots.
5. Duck in-hand with the black hat: the false-hand trigger.
6. Background only: a real empty-sheet / covered stretch, if one exists; otherwise synthetic.

*Synthetic scenes* (`handheld/synthetic.py`, CPU ray caster with exact GT labels) are packed into
phone bundles and ingested by the real ingest, so ingest is covered too. New scenario options:
- target hidden during intervals (no object at the start; leaves and returns);
- hand only;
- background only;
- object cut by the border;
- an exposure ramp and dip (dark frames).

Existing scenarios cover no hand (`camera_orbit`) and hand + object (`turntable_hand`).

**Tier `quick`** (segmentation only, target ≤ 5 min including model load). The real masks code
runs on every case, in one process with models loaded once. Assertions per case:
- 0 accepted object pixels on object-absent frames;
- 0 occluder pixels and 0 detector calls on hand-free frames;
- hand found on hand frames;
- IoU ≥ threshold on GT frames;
- no isolated drops on frames where the object is plainly visible;
- s/frame and peak VRAM within budget;
- the report validates.

**Tier `full`** (target ≤ 15 min) runs `quick` plus a short end-to-end job through the real
`jobs.Worker`: synthetic bundle → ingest → masks → auto review → BundleSDF at low settings (short
refine, few training images, low texture) → orient → export. It has:
- a per-stage hang timeout;
- nvidia-smi memory sampling against a budget;
- assertions:
  - export present;
  - registration check present and consistent;
  - BundleSDF frame 0 whole and well exposed;
  - review auto-passed once;
  - no stage ran twice (review-loop detector);
  - a simulated late-stage code edit leaves ingest/masks valid;
- a **worker-death injection** (env var read by the bind-mounted `runner.py`: kill the online SDF
  worker after N keyframes). It asserts the watchdog stops the attempt within ~90 s and the lighter
  retry runs.

**Gate.** A passing run writes a stamp keyed by the stage code fingerprints. Before a real job's
first GPU stage, the worker checks for a stamp matching the current fingerprints:
- if none exists, it runs the `quick` tier first, once per code version;
- on failure, the job stops at once with the report, instead of after 2 h.

The `full` tier is run by hand (or by the agent) after BundleSDF-side changes. A cross-process GPU
file lock is shared by the server's GPU stages and the fast tier, so two GPU jobs cannot overlap
by accident.

**Bad first frame.** `_lead_start` also requires the frame's brightness ≥ 0.7 × the median of
usable frames (the second recording's frame 0 was 85 vs ~140).

### 3.4 Measurement (before vs after)

- Duck GT: `%TEMP%\sf-seg\evaluate.py` (mean IoU, IoU ≥ 0.8, wrong accepts).
- Both recordings, GT-free:
  - isolated drops;
  - flow-consistency breaks (IoU of mask t vs warped mask t-1 < 0.7 on accepted pairs);
  - user-tap hit rate (second recording, 37 taps);
  - GDINO calls in total and on hand-free frames;
  - s/frame;
  - peak VRAM.
- Synthetic cases: exact IoU, false object/hand pixels on absent frames.
- Second-recording GT: ~30 frames around the tapped clusters, made like the duck GT (SAM image
  head with hand-placed prompts, inspected by eye).
- Baseline: tracker v1 seed-only on both recordings, same machine, idle GPU.

## 4. Out of scope / later
- Incremental re-segmentation after taps (only from the affected frames). With faster masks a full
  rerun costs ~2 min.
- BundleSDF non-determinism itself; the fast tier gives an early signal, not a certificate.

## 5. Revisions after Sol's critique (2026-11-01). These override section 3 where they differ.

1. **No decoder surgery first.** HF replaces every candidate with NO_OBJ_SCORE when presence is negative,
   ties the object pointer to the selection, and mask prompts bypass the decoder. Location and colour
   priors therefore act through external re-prompts on cached embeddings, written back through the
   existing, tested conditioning path. Candidate selection inside the decoder is only reconsidered if
   measurements show it is needed.
2. **Three presence states:** present / absent / unobservable.
   - Entry and exit use separate thresholds.
   - False absence is measured.
   - Reacquisition is evidence-triggered, also away from the old location.
   - A prolonged unexplained loss while the scene is observable counts toward `review_needs`. Today
     `lost` frames are excluded from its denominator, so a false absence could hide a failure.
3. **Hand evidence is a trigger, never a veto of a real hand.** The triggers:
   - skin-like novelty;
   - depth foreground;
   - unexplained motion outside the target;
   - target tracking uncertainty (shrinking or occluded target).

   Back-off resets when the evidence changes. Hand recall is measured next to detector cost.
4. **Frame bookkeeping.** An explicit source-id / timestamp / SAM-index map. Skipped (unobservable)
   frames get no SAM index. Flow is composed across rejected frames or the prior is reset. After a gap
   longer than a bound, the motion prior is dropped (reacquire from memory and colour).
5. **Provenance from explicit declarations.** Each stage declares its code roots: its module, plus
   subprocess / importlib modules and external script files. The digest is the static import closure
   of those roots. An AST audit test fails when a string-imported module or a `python_stage` module is
   not declared. Stage configs are narrowed to the settings they consume. Tests check both the
   required invalidations and the forbidden early reruns.
6. **Memory safety is stated honestly.** The fast tier keeps deterministic worker-death injection and
   adds a no-progress stall watchdog test. It does NOT certify long-run memory. A separate, optional
   keyframe-growth stress run does that.
7. **Gate:** the fast tier is run explicitly. It writes a validation report keyed by stage code
   fingerprints, model revisions and the fixture version. The worker warns, and does not run tests
   itself, when a long job starts without a passing report for the current fingerprints.
8. **Measurement.**
   - The second recording's GT is held out from tuning (tuning uses the duck).
   - Masks are corrected independently, not accepted from SAM.
   - Reported: precision and recall, false absence, reacquisition latency.
   - Flow consistency is a diagnostic only.
9. **Reconstruction oracle on synthetic data:** gauge-aligned pose error and coverage next to the
   registration check. `unmeasured` is not success.
10. **Anchor selection.** The BundleSDF frame 0 must satisfy exposure, object extent, usable depth and
    identity together. When none qualifies, the stage fails or asks for review instead of silently not
    trimming.
11. **Seedless fixtures.**
    - Background-only and hand-only are stretches inside clips that have the object elsewhere.
    - A wholly seedless clip must fail cleanly with a clear message.
    - Review tests cover approve / reopen / correct / retry / restart separately; there is no blanket
      "no stage twice" rule.
    - Final SAM masks stay at full resolution; only the cues run on the working grid.

Build order:
1. fixtures and metrics;
2. explicit provenance;
3. fault and review tests;
4. anchor and observability;
5. presence and reacquisition;
6. motion and colour re-prompts and hand evidence;
7. profiled speed changes.
