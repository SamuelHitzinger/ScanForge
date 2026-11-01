# Pipeline robustness: progress and checkpoints (resume from here)

Plan: docs/PIPELINE-ROBUSTNESS-PLAN.md. Study workspace (outside the repo): %TEMP%\sf-fast
(mkcopy.py = hardlinked seed-only job copies, run_masks.sh = sequential masks runs, logs_*.txt, runs.log).
GT and evaluate.py: %TEMP%\sf-seg.

## Rules
Never touch the other thread's uncommitted files (web/*, app.py, server/README.md, docs/HANDHELD-RESEARCH.md,
docs/PIPELINE-INSPECTOR.md, inspection.py, open-pipeline-inspector.ps1, test_inspection.py). Commit with explicit
paths, never push. One GPU job at a time. Say so before restarting the server (port 8765).

## Log
- 2026-11-01: read handoff. GPU idle, server up (PID 20524), no containers.
  Seed-only status drops (tracker v1, stored revisions): duck 9 isolated `fragmented`; rec2 3 isolated `fragmented`.
  The user tapped clusters on rec2 (877-888, 1275-1278, 1574-1595; then 0, 74, 208, 601, 847-875).
  HF Sam2Video tracking uses multimask (3 candidates) and argmax(iou_scores) in _single_frame_forward (~l.2132).
- Baseline launched: jobs/duck_base, jobs/rec2_base (current code, seed only) -> logs_*.txt.
- Plan written; Sol critique requested (codex gpt-6.1-sol).

## Next
1. Fold Sol's critique into the plan.
2. Per-stage fingerprints (3.1). 3. Synthetic edge scenes + fast tier harness. 4. Tracker v2. 5. Measure, Sol review.

## 2026-11-01 afternoon
- Sol critique folded in (plan §5). Helpers (Opus, delegate_task): per-stage fingerprints (provenance.py etc.),
  synthetic edge scenes (synthetic.py), BundleSDF anchor/stall/fault injection (bundlesdf_route/stage, runner.py).
- Baseline v1 seed-only, full length (same machine): duck 0.924 mIoU / 39/40 / 0 wrong, 9 isolated drops, 0.20 s/frame,
  3.26 GB; rec2 1200/1200 tracking, 40/40 taps hit, 0 drops, 0.181 s/frame. v1 copy: %TEMP%\sf-fast\track_video_v1.py.
- Profile (duck slice, 161 frames, 48.8 s): review images 24 s (lens LUT bisection redone per image, and a review image
  for every lost frame); SAM ~10 s; GDINO 1.7 s; colour ~4 s.
- The duck's isolated `fragmented` drops were a thin strand SAM separates by a few px (guard false alarm).
- Tracker v2 in track_video.py + cues.py (observability gate, compact SAM index, flow prior + prior/colour re-prompt,
  entry hysteresis logit>=3.5 & colour>=.5, evidence-driven hand detection, gap/relative fragmentation, small-grid cues,
  prefetch, no review images for confident absences) + exact lens cache in adapter.py.
- Hand evidence evolution (fast tier caught each): skin|near|motion -> 41-44 false calls/slice (warm sheet is skin-like,
  tilted sheet vs median depth, flow noise); novelty-gated -> 0 false but missed the rec2 pick-up (hand shares sheet
  colour bins); final: skin(Y>=70) AND (>=5 cm in front of a robust plane OR novel & moving), region back-off, tracked
  hand explains small leftovers.
- Fast tier `masks` (scripts/fast_tier): 5 real slices, 656 frames, ~113 s incl. model load. v2 PASSED; v1 FAILED
  (duck_start 8 hand-free calls / 3 false occluder frames / 9 isolated drops; rec2_start 7 hand-free calls).
- Running: full-length v2 on jobs/duck_v2, jobs/rec2_v2 (runs.log).

## 2026-11-01 evening
- Helpers done and committed: 96c2830 provenance, 9b4e34c route hardening, 556820e synthetic edges.
- Tracker v2 additions after the fast tier caught them: continuity acceptance + colour learning (new sides),
  track-before-confirm re-entry (3 consecutive detections, retro relabel), hand back-off 150 frames.
- Fast tier masks: 13 cases (5 real, 8 synthetic at 640x480, skin-toned hand); all pass except the documented
  known limit (synthetic hand_only re-entry showing a never-seen side), now scored as unknown.
- Full suite 1114 passed / 27 skipped (before test_hh_tracker_v2.py: 11 more tests, all pass).
- Running: route tier (`fast_tier.py route --cases rec2_pickup --faults`, log %TEMP%\sf-fast\route_tier.log);
  Sol implementation review (delegate_task). Uncommitted: track_video.py, cues.py, adapter.py, tests, scripts/fast_tier.
- Next: final full-length v2 runs on both recordings (GPU free), SEGMENTATION-TRACKER.md v2 section, commit, Sol fixes.

## 2026-11-01 late: done
- Sol implementation review: 10 findings, all addressed (continuity waives only colour; confirmation needs the other
  guards + logit >= 3.5 and commits guard state; unconfirmed candidates are unexplained -> review; hand evidence
  without a mandatory skin gate; fast tier enforces usable fraction / longest unusable run, GT-derived ignore band,
  known-limit frames reported; tentative reset on skips; SAM prompt tensors pruned; config.py out of closures, the
  settings VALUES a stage reads are fingerprinted instead).
- Route tier (rec2_pickup slice, fast preset): 209 s, registration consistent (100 %, median 1.24 mm), board peak
  7.3 GB, kill -> WorkerDied in 110 s, stall -> RouteStalled in 125 s, no container left.
- Final numbers: docs/SEGMENTATION-TRACKER.md "Tracker v2". Full suite 1128 passed / 27 skipped.
- Stamp run: masks tier PASSED (13/13); route tier then FAILED on an upstream texture-index bug (CUDA assert,
  intermittent): fixed in patch_route.py, image rebuilt, route tier passed (190 s, consistent 100 %/1.28 mm, 7.35 GB).
  validation.missing() == [] for the committed code.
- User asked to use the last frame that identified the object as a seed (known limit 1): last-seen re-seed + M-of-N
  bridging; hand_only now passes (0 false absence), all 13 cases pass, duck full length unchanged. Suite 1131/27.

## 2026-11-01 night: model-quality review and hand-over
- Fast test + production diagnosis (results: C:\Users\samue\ScanForgeServer\data\fast_tier\results\2026-11-01-model-review):
  segmentation 13/13; synthetic box (production) median 2.44 mm / p90 4.7 mm / coverage 85 %; real slice production
  finished after the object-support filter (973f848; was stalled by 192,741 SDF debris pieces).
- Remaining real-model problem: irregular black sheets within 1.5 cm of the duck = the toy's glossy black hat/cone with
  scattered iPhone LiDAR depth (camera frames confirm much of the toy is glossy black). Recordings have NO depth
  confidence (bundle supports ARKit conf/, this capture mode did not record it).
- Next (new thread):
  1. temporal depth-consistency filter for object depth (keep a depth pixel only if neighbouring frames, via poses,
     agree on that surface), measured on the real slice (production) and synthetic GT (no regression);
  2. first-frame anchor by physical size (area x depth^2) so the route tier really covers the pick-up;
  3. optionally: record ARKit depth confidence in the phone app and drop low-confidence object depth.
