# Tracker-first handheld segmentation (`segmenter = "tracker"`)

Status: default for NEW handheld jobs since 2026-10-31 (`settings.handheld_segmenter`,
env `SCANFORGE_HH_SEGMENTER`). Stored jobs without a `segmenter` field keep the identity
driver (`segment_video.run_masks`) and its provenance. Code: `server/scanforge_server/handheld/track_video.py`,
tests: `server/tests/test_hh_tracker.py`.

## Why

The first real iPhone capture (job `20261031-012757-6ba849`, a purple rubber duck with a
large black witch hat, first on a white bedsheet, then turned in the hand) gave usable
masks for about a fifth of the frames, at 1.68 s/frame. The measured causes:

1. **The identity layer vetoed correct tracking.** Every propagated frame was re-scored
   against seed/gallery exemplars (DINOv2 patch cosine, HSV histogram, SIFT + fundamental
   matrix RANSAC, depth, silhouette continuity). Below `tau_hi` the SAM session was ended
   and re-acquisition needed a 4x4 SAM point grid + GroundingDINO proposals and three
   confirmed frames. A smooth glossy toy turning to unseen sides rarely passes those
   gates (reasons on the rerun: uncertain_band 237, negative_margin 102,
   insufficient_local_evidence 45), so long correct intervals were discarded. The same
   machinery (per-frame session deepcopy, DINO + SIFT per frame, 16 encoder passes per
   lost frame, a second bidirectional pass) is where the time went.
2. **SAM 2's real failure on this object is part-vs-whole drift.** Plain SAM 2.1-L
   propagation from the seed keeps the duck, but at some views drops the black hat cone
   (or the hat top). Its memory (the seed as the only conditioning frame plus the last
   ~7 predicted masks) then stores the partial mask, and later frames copy it.
3. Nothing told the segmenter what the object looks like *as a whole*. The identity
   gallery only accepted/rejected frames; it never steered the mask.

## Design

- **One SAM 2.1-L video session per direction** from the seed tap; the hand is object 2
  in the same session. Sessions are never ended on an appearance score.
- **Whole-object feedback.** A discriminative Lab colour model (object histogram from the
  seed and review taps; background histogram adapted on every accepted frame, so a hand
  appearing later is learnt as background) marks object-coloured pixels. Object-coloured
  regions connected to the propagated mask (within half its bbox on each side, never the
  hand) that the mask leaves out are a *completion candidate*. SAM's image head, run on the
  video frame's own cached embeddings (no second encoder pass), re-segments with a box over
  mask + candidate and positive points in both. A result that keeps >= 85 % of the mask,
  covers >= 50 % of the candidate and spills <= 10 % beyond them replaces the prediction
  and is written into SAM memory as a **conditioning frame** (seed + 4 most recent kept).
- **Hand gating.** GroundingDINO's "hand" fires on the dark glossy hat and on folds of an empty
  sheet. A hand proposal that overlaps the tracked target (> 20 % within 4 px) or is mostly
  object-coloured is the target; one that does not stand >= 5 cm in front of its surroundings
  (LiDAR ring minus inside median) is no occluder. Both are rejected. A tracked hand is
  dropped as soon as SAM's presence logit for it is <= 0, so a hand that left the view leaves
  no occluder label behind. Hand detection runs on the seed frame, every 15 frames and on
  review-tap frames.
- **Guards decide `identity_status`; they never end the session.** `lost`: SAM's
  object-presence logit <= 0 or a tiny mask (labels empty). `uncertain`: colour agreement
  < 0.6, area jump > 2.5x of the recent median, more than one significant region (pieces
  split by fingers count once), depth spread or depth jump beyond the identity driver's
  motion bound. Acceptance and memory admission are separate: an `uncertain` prediction is
  removed from SAM memory; an absent one stays so SAM keeps modelling the disappearance.
  Pixels that both the target and the hand claim are UNCERTAIN.
- **Review corrections:** tap frames re-resolve the object with the identity driver's
  `seed_mask` (taps first, then the gated hand) and re-prompt the session; their colours
  join the object model. Excluded / rejected frames never reach SAM, the colour model or
  the guards. A new tracklet starts after every non-tracking run.
- **Empty views.** With neither the target nor a hand in view every frame is `lost` with no
  object or occluder pixel. Confidently absent frames do not on their own make the report
  `needs_review` (uncertain frames, or no usable frame, still do); they never reach
  reconstruction either way.
- Unchanged contract: `report.json` (+ `segmenter: "tracker"`), `labels_track/`,
  `labels/`, review assets, `reconstruction_usable`, `apply_review_corrections`.
  `bidirectional_checked` is false and `disagreement_px` null (no second pass).

## Evidence (job 20261031-012757-6ba849, 1200 tracking frames)

Ground truth: 40 evenly spaced frames (`%TEMP%/sf-seg/gt`): 39 object masks made with SAM
2.1's image head from hand-placed box + point prompts and inspected by eye frame by frame
(three corrected), plus one empty frame; one lens-covered frame ignored. Caveat: SAM-made
GT can favour SAM-based methods at the boundary; it is not a pixel-accurate manual tracing.
Scores are on the published OBJECT labels (what reconstruction receives), which include the
contact band and the 8 px "no hand in frame" uncertain band for every method.

| Run | mean IoU | IoU >= 0.8 | accepted but wrong (IoU < 0.5) | frames `tracking` | s/frame |
|---|---|---|---|---|---|
| Identity driver, seed only (= the user's first run, same counts) | 0.234 | 10/40 | 0 | 271 | 1.68 (original job) |
| Identity driver + the user's 27 review taps | 0.601 | 25/40 | 0 | 745 | ~1.0 (wall) |
| **Tracker driver, seed only** | **0.924** | **39/40** | **0** | **1141** | **0.21-0.26** (median 0.17-0.22, p95 0.35-0.45) † |
| Tracker driver + the same 27 taps | 0.931 | 39/40 | 0 | 1141 | 0.29 (CPU shared) |

Candidate study (`bench.py`, raw masks, seed mask from the old seed, no labels bands):

| Candidate | mean IoU | IoU >= 0.8 | wrong | s/frame |
|---|---|---|---|---|
| SAM 2.1-L plain propagation | 0.873 | 32/40 | 3 | 0.084 |
| + the 27 taps as point prompts | 0.910 | 36/40 | 3 | 0.111 |
| + colour completion fed back as memory | 0.956 | 40/40 | 0 | 0.255* |
| + hand as object 2 (ungated GDINO) | 0.893 | 35/40 | 4 | 0.324* |
| + hand gating | 0.963 | 40/40 | 0 | 0.311* |

\* GPU shared with another run; the completion check then still ran a second image encoder.

Other measurements:
- **Out of view.** Two 40-frame stretches replaced by an empty sheet: SAM 2 re-found the duck
  on the first frame back in both cases (memory of the seed and conditioning frames), with
  and without completion; plain propagation hallucinated a mask on 2 blank frames. With the
  real driver (blank RGB and depth): 0 of the 80 blank frames accepted as `tracking`, and
  `tracking` again on the first frame after each stretch.
- **Text grounding.** GroundingDINO's top box covers the whole duck (box IoU >= 0.7) on all
  39 GT frames for "purple rubber duck with a black witch hat", "rubber duck", "toy" and
  even "object", and also fires on the empty frame. A VLM-produced name therefore adds
  nothing measurable on this scene and text detection cannot serve as a presence check.
- **More specific prompts** (`promptprobe.py`, GDINO threshold 0.2, 20 frames with the target
  out of view): every phrase finds the whole duck on 39/39 GT frames, but descriptive
  phrases score HIGHER on frames without the duck ('purple rubber duck' up to 0.75, 'rubber
  duck' 0.63) than generic ones ('object' <= 0.39, 'toy' <= 0.43 against >= 0.61 with it).
  For hands, 'hand' gives the fewest false detections on 37 hand-free frames (24, nearly all on
  the duck itself) and finds the hand on all 28 sampled hand frames; 'human hand', "a person's
  hand", 'fingers', 'hand holding a toy' and 'skin-coloured human hand and fingers' fire on
  36-37 of 37. So the prompts stay 'hand' and the job's own prompt (else 'object'); a typed
  or VLM-made description is not adopted. Text grounding scores categories, not instances.
- **LiDAR depth.** At ~0.2 m the duck is only 4-5 cm nearer than the sheet next to it
  (median object 0.16-0.24 m vs ring 0.22-0.43 m): a soft guard, not a cutter.
- **Colour.** The seed colour model covers 92-100 % of GT object pixels in every frame and
  only 3-7 % of the sheet around the duck; with the seed-only background, 30-70 % around
  the hand (skin), hence the adaptive background and the hand gating.
- **Embedding reuse.** The image head on the video session's cached backbone features gives
  the same mask (IoU 0.994) as a full image-model pass, in 0.023 s instead of 0.111 s.

### Empty views (neither target nor hand)

Blank RGB + depth (an empty-sheet frame) substituted into job copies:

| Test | object px | occluder px | target / hand tracked again after |
|---|---|---|---|
| 2 x 40 frames, before the hand fixes | 0 | 1 259 256 (a GDINO 'hand' on the sheet, then tracked) | 0 / 0 frames |
| 2 x 40 frames | 0 | 0 (76 `lost`, 4 `uncertain` on a small object-coloured spot) | 0 / 0 frames |
| 150 frames in the hand phase | 0 | 0 (all 150 `lost`) | 0 / 0 frames |

GDINO 'hand' detections on this job (`handprobe.py`): real hands stand 0.10-0.15 m in front of
their surroundings (51 of 58 >= 0.05 m); the false one on the empty sheet is 0.03 m BEHIND
them. On the unmodified clip the fixes change nothing measurable (0.924 mean IoU, 1141
tracking, hand labelled on every hand frame, no false occluder on the sheet).

## Considered, not adopted (and why)

- **SAM 3 / 3.1 tracker** (SA-V test 84.4 vs 78.4 J&F for SAM 2.1-L, LVOSv2 88.5 vs 79.6,
  MOSEv2 60.3 vs 47.9; arXiv 2511.16719): gated on Hugging Face; the user chose ungated
  models. `Sam3TrackerVideoModel` is in the installed transformers, so it would slot into
  `TrackerModels` if access is granted later.
- **EdgeTAM** (CVPR 2025, SA-V val 72.3 vs SAM 2.1-L ~78): speed-oriented, needs `timm`;
  SAM 2.1-L already runs at 0.08 s/frame here.
- **DAM4SAM / SAMURAI / SAM2Long** (memory-management variants of SAM 2): the completion
  feedback is a targeted memory policy for this failure; their gains are on distractor and
  long-occlusion benchmarks, which this capture does not exercise. Worth measuring on a
  cluttered capture.
- **VLM verification / naming** (Qwen3-VL, OWLv2): no measured need on this capture (see
  text grounding). Sol's review notes a VLM should abstain rather than certify identity, and
  text matches a category, not an instance.
- Smaller SAM 2.1 checkpoints: not needed for speed at present.

Limits: one capture, one object, one scene; 40 GT frames rank designs but cannot establish
rare identity-switch safety. A cluttered scene with a same-coloured distractor is the
obvious next test; the colour guard is weakest there.

† 0.205 s/frame with the machine otherwise idle (before the review fixes below); 0.257 after
them, measured while the test suite ran on the CPU.

Review fixes after Sol's code review of 942ef62 (re-measured above): colour smoothing in
proportion to each histogram, so an unseen colour is no object evidence; completed masks
really become conditioning memory (HF stores a prompt as conditioning only on an untracked
frame); a rejected review anchor's conditioning output is forgotten; an excluded seed hands
the anchor to the nearest object tap; taps without an object tap correct (hand prompt,
background trim) instead of replacing the target, and completion never overrides them.
With the fixes 12 more frames are `uncertain` (mostly `fragmented`), the conservative side.

Resources of the tracker run (RTX 5080, bf16): 3.0 GB peak VRAM, 6.9 s model load; ~40 lost
frames are the lens-covered pre-roll before the duck enters the view. The one GT frame
below 0.8 (0.74) is frame 82, where only the hat tip is in view at the image edge and the
8 px no-hand band removes a large share of it.

## Review without wasted rounds (2026-11-01)

The second real recording (job 20261101-012908-c52ec0) needed two rounds of taps, each a full
re-segmentation of all 1200 frames (~5 min), before it was approved. The 19 frames the review
showed as uncertain (601, 847-875) were already correctly segmented: the colour guard had flagged
a newly seen side of the toy in shadow (agreement 0.45-0.60 against the 0.6 cutoff; accepted
frames median 0.95; the failures the guard exists for, empty sheet / unseen hand / another
object, score ~0). The phone always creates jobs with auto_confirm off, so every recording also
waited for a tap even when nothing needed one.

- `guard_object_colour` 0.6 -> 0.3.
- The report is `needs_review` only when the result needs the user (`review_needs`): fewer than
  90 % of the frames showing the object usable, an uncertain stretch longer than 2 s, or no
  usable frame. Scattered uncertain frames are left out of reconstruction as before.
- Historical v1 behavior, removed from the active two-stage v2 pipeline:
  `settings.handheld_auto_review` (then default on, env `SCANFORGE_HH_AUTO_REVIEW=0` to disable): a
  clean ("ok") mask revision passes the object review by itself the first time it reaches the
  gate, also the rerun after the user's corrections, and is recorded as
  `review_approval.auto`. A revision already approved once waits for the user (reopening the
  review from a finished scan means "let me look again").
- Applied to the reports of both real recordings: neither would have stopped (the new
  recording's 19 colour flags all clear; the duck job's uncertain frames are scattered).

## Tracker v2: presence, location prior, evidence-driven hands (2026-11-01)

Plan, Sol critique and revisions: archived PIPELINE-ROBUSTNESS-PLAN.md and -PROGRESS.md.
Code: `track_video.py` (`tracker-v2`), `cues.py`; tests `tests/test_hh_tracker_v2.py`; fast test tier
`server/scripts/fast_tier/` (archived).

What changed, and the evidence that drove each change. Each change was measured on the fast tier and
caught there when it was wrong.
- **Observability gate.** A covered lens (luma std 2.3, edge energy 0.5), a black frame, or a featureless
  empty sheet is `lost` / `unobservable`. It is never fed to SAM, the colour model or the guards. SAM
  gets compact frame indices (`sam_index` per row), so skipped frames do not break its memory.
- **Location prior.**
  - The last accepted mask is carried by DIS optical flow on a 320 px grid, with a forward-backward
    check. It is composed across rejected frames and dropped after 8 frames.
  - When SAM's mask disagrees with the prior (IoU < 0.6), or SAM's presence dips while the predicted
    place is object-coloured, the image head re-segments from the prior's box and object-coloured
    points, using the cached embeddings.
  - The better of the two masks wins (prior agreement x colour agreement x coverage) and becomes
    conditioning memory.
- **Presence hysteresis.** Coming back without a prior needs SAM logit >= 3.5 and colour agreement
  >= 0.5. On the real capture SAM's hallucinated masks on the empty sheet scored 1.4-2.3 and tracked
  frames 5-10.
- **Continuity.** A confident mask matching the prior (IoU >= 0.8) is the same object even with
  colours never seen. This waives only the colour check, and those colours are learnt. Synthetic
  boxes with differently coloured faces were otherwise lost when they turned.
- **Track-before-confirm.** A re-entry without colour evidence (a side never seen) is confirmed after
  3 consecutive confident detections of the usual size that pass the other guards and overlap. The
  waiting frames are then relabelled. An unconfirmed plausible candidate counts as an unexplained
  loss, so long stretches of it ask for review.
- **Hands on evidence, not a 15-frame cadence.** The evidence is:
  - skin-like (luma >= 70) AND >= 5 cm in front of a robust plane through the scene depth; or
  - >= 10 cm in front AND moving against the scene (gloves); or
  - a novel colour AND moving; or
  - without depth: skin AND moving.

  It must reach the border or the target, or the target must suddenly shrink. A region already asked
  about is not asked again until it moves or doubles (back-off 150 frames). Each alternative failed
  measurably on the real slices:
  - skin, depth or motion alone gave 41-44 false calls per slice (a warm-grey sheet is skin-like, a
    tilted sheet is "near" the median, flow noise);
  - novelty alone missed the rec2 pick-up.
- **Fragmentation.** A second region counts only if it holds >= 10 % of the main one AND lies more than
  2 % of the image diagonal away. Every isolated `fragmented` drop of v1 on the duck was a thin strand
  SAM separates by a few pixels.
- **Speed.** Cues run on the working grid, frames are prefetched, and hand masks are post-processed only
  when present. Two further savings outside SAM:
  - an exact lens-map cache (adapter.py): a review image recomputed the LUT bisection for ~590k pixels,
    0.3 s each;
  - no review images for confident absences.

  A profile of a 161-frame slice showed review images at 24 s of 48 s.

### Before / after (seed tap only, RTX 5080, idle machine; v1 = commit 25a0858)

| | duck v1 | duck v2 | rec2 v1 | rec2 v2 |
|---|---|---|---|---|
| GT mean IoU (40 frames, published OBJECT) | 0.924 | **0.927** | - | - |
| GT IoU >= 0.8 / wrong accepts | 39/40 / 0 | 39/40 / 0 | - | - |
| frames tracking / uncertain / lost | 1141 / 20 / 39 | 1156 / 1 / 43 | 1200 / 0 / 0 | 1200 / 0 / 0 |
| isolated drops (non-tracking between tracking) | 9 | **0** | 0 | 0 |
| hand detector calls | ~81 (cadence) | **15** | ~81 | **10** (none before the hand enters) |
| user taps inside the mask | 28/29 | 27/29 (the extra miss is an UNCERTAIN band pixel at the hand contact) | 40/40 | 40/40 |
| s/frame | 0.200 | **0.139** | 0.181 | **0.149** |
| peak VRAM | 3.26 GB | 3.17 GB | 3.31 GB | 3.18 GB |

Fast tier `masks` (5 real slices + 8 synthetic edge cases, 1,375 frames, ~3.3 min including model load):
v2 passes all 13 cases. On the real slices v1 fails: duck_start has 8 hand-free detector calls,
3 frames with a false occluder and 9 isolated drops; rec2_start has 7 hand-free calls.

Last-seen re-seed (the former known limit, `synthetic_hand_only`). An object that returns after being
hidden, showing a side neither SAM's memory nor the colour model has seen (turned ~200 deg while hidden),
gave SAM negative object scores on every returning frame: 19 visible frames lost, never re-identified.

Now, while the target is lost (observable frames, up to 150 frames after it was last accepted), SAM's
image head is prompted on the cached embeddings with the last accepted mask's box, grown by half its size.
A candidate joins the re-entry confirmation when all of these hold:
- SAM rates it >= 0.85;
- it has the usual size;
- it is at most half skin-like (the hand that held the object stays at that place);
- it stands >= 1.5 cm in front of its surroundings (an object, not a patch of sheet);
- every guard but colour holds.

Confirmation is M-of-N: 3 strong candidates, while a candidate failing only the quality bar (>= 0.5)
bridges at most 2 frames. Once confirmed, the new side is written into SAM's memory and propagation
takes over (logit 4.4 two frames later).

Measured:
- `synthetic_hand_only`: 0 false absence (was 19 frames), IoU 1.0, no object accepted during the hand-only
  stretch.
- All 13 fast-tier cases still pass, with 0 false presence anywhere.
- Full duck recording unchanged: 0.927 mean IoU, 39/40, 0 wrong, the same 43 lost frames.
- Second recording: the path never ran (the object is never lost); 0.154 s/frame.

Bound: it looks for at most 150 frames (~5-9 s) after the loss; longer absences need a review tap.

## A tap beside the object (2026-11-12)

The first real v2 scan (job 20261111-232015-9632bf) ended with "too few views connect (33 of
292)". The object was never reconstructed: the focus label lay on the bedsheet it rested on (a
median 81 % of the image) and the toy carried the background label in every frame. Reproduced
with the job's own request:

- The tap fell 5 px (1024 px image; 9 px at 1920) beside the toy, in a notch of its outline,
  on a seed frame blurred by the moving phone. The same image coordinate had been on the toy
  until 0.3 s earlier.
- SAM's point hypotheses at the tap were a 0.16 % speck (score 0.004) and the sheet twice
  (78.5 % at 0.89, 79.2 % at 0.34). The detector's "object" box held the toy and its box mask
  was the toy (5.7 %, quality 0.99), but it did not contain the tap pixel and was discarded;
  it would also have failed the extent rule, whose reference was the sheet.
- The point fallback returned the sheet. No limit applied to it, the tracker's guard has a
  minimum area and no maximum, and the report was `ok` with 1174 of 1200 frames tracking.

Nothing was wrong with the toy: with the labels corrected the unchanged pose solve registers
275 of 277 views, and its mask area, size in pixels, brightness and sharpness equal those of the
duck that reconstructs.

Now `Models.seed_mask` has a separate near-miss path (`_near_miss`), entered only when what the
tap itself selects is scene-like (60 % of the image or more, or reaching three image borders), a
lattice, or nothing. A tap inside an ordinary object is never moved, and the existing rules are
unchanged. In that path a detector object takes the seed when its box-conditioned mask is

- compact (at most 35 % of the image), of proposal quality, one significant region and
  depth-plausible, as for any box mask;
- within 2.5 % of the image width of every tap (3 to 4 mm under the finger on the phone's
  screen; the tap need not lie inside it);
- where the depth sensor covers both, at least 1 cm in front of the tapped region around it
  (the toy: 69 mm in front of the sheet). A neighbour level with or behind a large tapped object
  is another object, and the tap stays where it was. Without depth there is no veto.

A candidate inside another is its part, and the whole is kept. Several separate candidates leave
the target unresolved and the stage stops with "Couldn't identify the selected object ... Tap
farther inside the object, or correct the highlighted region in review" (for the tracker after
the hand beside the tap has been detected and removed, which may leave one candidate). A
resolved near miss is recorded as event `seed_near_miss` with a warning naming the distance; a
seed that stays scene-like is accepted, since a table or a very large object can be meant, with
event `seed_scene_like` and a warning.

A lattice is never a seed, from the point head or from a box. A tap 9 px farther out on the
same frame gave SAM's best hypothesis as a speckled grid over 39 % of the image (score 0.94). It
is told from an object by two measures that must both hold: outline length over the square root
of the area above 40 (the tapped objects of six captures 4 to 12, that grid 172) and more than
50 separate outlines (the toy 1, the grid 6,874). A comb or a branch is ragged but one outline
and stays an object.

Measured with the real models on the seed frame (`forensics/seed_check.json` in the experiment
folder `anyobject-20261112`): the recorded tap and the tap 9 px farther out both give the toy
(5.7 %, quality 0.99); taps on the toy are unchanged; taps far out on the sheet give the sheet
with the scene-like warning. The rerun of the recording carries the warning "The tap on frame
309 landed 5 px beside an object, on its surroundings (78 % of the image); the object beside the
tap was taken."

Bounds: one frame of one recording set the constants. A tap farther than 2.5 % of the width from
the object still selects the surroundings (with the warning). A flat object level with its
support, tapped beside, is not taken when depth is available. The app's on-device instance
mask, which also found nothing at this tap, is not used as a witness; telling the user at once
that the tap missed is an app change that has not been made.

## A table is not a hand (2026-11-14)

On a rendered recording of an object standing on a wooden table (suite case `camera_orbit`) the hand
detector returned the whole table in every frame: 52 % of the frame in the median, up to 71 %, at two or
three image borders. The table is skin coloured and stands in front of the dark room behind it, so it
passed both existing gates (not the target; at least 5 cm in front of its surroundings) and became the
occluder. Reconstruction then had no background round the object and refused the model.

Hands in three real recordings (two hand-held ducks, one toy): 9 to 11 % of the frame in the median, at
most 15 %, at one image border (two in 35 of 1200 frames, never three).

Rule (`track_video.hand_is_scene`, settings `hand_scene_fraction` 0.35, `hand_scene_borders` 3,
`hand_scene_border_fraction` 0.2): a single detection that covers 35 % of the frame, or 20 % while it
reaches three borders, is scenery. It is dropped before the other gates and recorded as
`hand_rejected_as_scene`. After it the recording has no hand label and gives a model 0.19 mm (median) from
truth. Not covered: a hand track that starts on a real hand and grows onto a table of the same colour
during propagation.

## A hand inside the tap's mask (2026-11-16)

On two rendered recordings of the generality suite (`both`, `clutter`) the tap's mask on the seed frame held
95 % of the hand that gripped the object from below. The hand detector found that hand (IoU 0.96 with the true
hand), and `hand_is_target` rejected it in every frame because 89-95 % of it lay inside the target's mask (limit
20 %); the colour test beside it compares with a colour model made from that same mask. Nothing ever took the
hand out again: over the trusted views 12 % (`both`) and 16 % (`clutter`) of the object's label was hand, and the
models carried finger ridges (surface error 13-15 mm at the 90th percentile).

Rule (`track_video.hand_inside_seed`, settings `hand_inside_seed_*`), **at the seed frame only** (there the
sessions, the colour model and the guards are made from the result; later the target's memory already holds
whatever the seed held): a candidate rejected as the target is taken as the hand when it holds no object tap, is
at most half of the tap's mask, its colours are unlike the rest of the mask (Bhattacharyya coefficient of 16-bin
Lab histograms at most 0.5), the depth sensor measures it at least 5 cm in front of its surroundings, at least
30 % of its pixels are skin-like (`cues.skin`), and the object resolved again with it as the hand keeps its taps
and at least half of the mask's pixels. Object and hand are then prompted together (`{1: object, 2: hand}`), the
event `hand_inside_seed` is recorded, the report warns that the seed held a hand, and the result always asks for
review (`review_reasons`): the tests show a distinct, skin-like part that stands out, which a skin-coloured part
of an object would be too.

Measured at the seed frames, the tests separate cleanly:

| seed frame | share of the tap's mask | colour vs the rest | in front of surroundings | skin-like |
|---|---|---|---|---|
| `both`, `clutter` (the swallowed hand) | 0.26 | 0.00 | 0.20 m | 0 % (rendered hands are magenta) |
| real standing duck (detector 'hand' on the duck) | 0.11 | 0.58 | 0.008 m | 0 % |
| real toy on a bedsheet (detector calls the toy a hand) | 1.00 | - | 0.07 m | 5 % |
| real in-hand duck (hand already outside the mask) | 0.00 | 0.42 | 0.42 m | 52 % |

Skin is the strongest sign of a hand, not proof of one; colour and depth only say "a distinct part that stands out of the scene": a
two-coloured object with a protruding part (the black hat of the first real capture) passes both, and a hand
gripping from below lies at the object's own depth (rendered: 0.31 against 0.30 m). The colour limit lies between
the real hand against the yellow duck (0.42: a real hand swallowed by that duck's mask would score about this) and
the detector's 'hand' on the duck (0.58), on one measurement each. The rule fires on none of the five real
recordings on disk, so their labels are unchanged. (Colour figures recomputed with the production histogram after
review found an integer overflow in the first probe scripts; the verdicts were made with the production code.)

Ground truth, with the skin test switched off (`hh_tracker_config {"hand_inside_seed_min_skin": 0}`) because the
rendered hands are not skin coloured; segmentation is deterministic (a re-run with the old code reproduced all
226 label maps of `both` exactly):

| recording | outcome | pose ADD median | surface median / p90 | completeness median | focus label vs truth |
|---|---|---|---|---|---|
| `both`, before | degraded | 0.97 mm | 0.82 / 13.2 mm | 0.73 mm | 0.75 |
| `both`, hand separated | good | 0.75 mm | 0.48 / 1.98 mm | 0.55 mm | 0.89 |
| `clutter`, before (code of 2026-11-14) | degraded | 0.49 mm | 0.54 / 14.8 mm | 0.31 mm | 0.77 |
| `clutter`, hand separated | good | 0.34 mm | 0.15 / 0.61 mm | 0.21 mm | 0.98 |

Not covered: a hand swallowed later than the seed (the memory would have to be replayed); a skin-coloured part of
an object that the detector calls a hand is separated too, and only the review request catches it. Also found: the rendered hands of the suite never pass the skin
test of the hand *evidence* (`cues.hand_evidence`), so on recordings whose hand is not in view at the seed
(setdown, release_recontact, support_contact, underside, and the regression suite's turn_a) the hand is never
detected and ends up as background. That is a property of the test renders (real hands pass: the in-hand ducks
have a hand label in 238 of 238 and 197 of 240 frames); it is left as it is.

## Speed without changing a pixel (2026-12-17)

Profile on 300 real frames of the Dec 13 in-hand scan (RTX 5080, bf16, idle GPU), 102-105 ms per frame:
image encoder 45 ms (compute-bound: batches of 1 to 16 frames all cost 44-47 ms a frame), memory attention
24 ms (cross-attention, 4096 queries against 28,736 memory tokens at width 256; the memory-efficient SDPA kernel
is the fastest one available here: math 8.0, plain matmul 5.0 against 4.2 ms a call; flash and cuDNN do not run
at this shape in the Windows build), mask decoder, memory encoder and preprocessing ~10 ms, the driver's CPU cues
~21 ms. Writing labels, thumbnails and review images added ~30 s per 1,200 frames. The tracker is deterministic:
two runs give byte-identical labels, so every change below was required to keep every output byte.

- The next frame's encoder features are computed in the prefetch thread on a second CUDA stream (same batch-1
  kernels; the encoder depends on the pixels alone) while the driver still judges the current frame, and are
  handed to the video session's feature cache (`TrackerModels.prepare`).
- Labels, thumbnails and review images are written by a thread pool while the GPU tracks later frames. A frame is
  handed over once its row can no longer change (it is not waiting in an entry confirmation).
- Frames the driver will not give SAM (excluded, or unobservable and untapped) are not encoded ahead.
- Not adopted: `labels.widen_uncertain` on a crop around the object. OpenCV's precise distance transform differs in
  the last float bit with the image width, which flipped 8-12 band pixels at fractional band widths (review, GPT);
  with publishing hidden behind tracking the full-frame transform costs nothing on the critical path.
- The image model shares the video model's weights (all 741 are present there with identical values).
- Not adopted: cuDNN attention forced on (7 % faster, changes every label file).

Checked byte for byte (every file in the staging directory, and the report minus timings) against the previous
code on five slices: both Dec 13 scans (300 frames each) and three November jobs (260, 200, 400 frames) that
cover a backward pass of up to 157 frames, 54 conditioned frames, 31 re-seed attempts, a prior re-prompt, lost and
uncertain frames and 20 hand-detector calls. In-hand slice on an idle GPU: 104 -> 75 ms per frame, 39.7 -> 25.2 s
for the run, peak VRAM 3.10 -> 2.78 GB. Expected on a full 1,200-frame scan: ~3.3 -> ~2 min for the stage.

## Smaller models, and what a phone can use (2026-12-17)

Measured inside this tracker (same guards, colour model, hand gating) against the Large tracker's labels, on the
five slices above. Large is not ground truth; frames where they disagree most were inspected by eye.

| model | easy slices (Dec 13), object IoU mean | hard slices a / b / c, mean (frames < 0.8) |
|---|---|---|
| SAM 2.1 base+ | 0.995 | 0.972 (4) / 0.988 (0) / 0.903 (31) |
| SAM 2.1 small | 0.994 | collapses on a (lost from the seed) / 0.985 (0) / 0.917 (34) |
| SAM 2.1 tiny | 0.995 | 0.973 (4) / 0.958 (0) / 0.946 (12) |
| EdgeTAM | 0.994 | collapses on a / 0.940 (0) / 0.926 (21) |

Slice a is the near-miss seed recording (a tap 5 px beside the toy); slice c has a textured checkerboard behind the
object, where the small models' masks are holey and spill onto the board (Large's are clean). So no smaller model
alone keeps the Large tracker's masks on hard footage.

A hybrid does: the small model's tracked mask as the prompt (box, interior point, hand as a negative point) for
SAM 2.1-L's **image** head, frame by frame. Its agreement with the Large tracker equals that of the same image
head prompted from Large's own masks (slice c: 0.985 mean, minimum 0.91, for tiny, EdgeTAM, base+ and the Large
control alike; slice a with tiny 0.995; slice b with EdgeTAM 0.989; no frame below 0.8). For a phone this means:
track identity with a small model during the recording, then re-cut the frames reconstruction uses (~300) with the
Large image model. Apple publishes Core ML packages of SAM 2.1 Large's image model (`apple/coreml-sam2.1-large`);
its time on the phone is not measured. Scripts and results: `ScanForgeServer/data/experiments/seg-speed-20261217/`.
