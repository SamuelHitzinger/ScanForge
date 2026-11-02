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

## 2026-11-01/02 night: depth consistency + physical anchor (resume here)
Study workspace: %TEMP%\sf-depth (proto.py/filt.py/synth_eval.py/anchor_study.py; copy of the saved real-slice
production run in rec2_prod/; upstream sources in upstream/; brief for Sol: PLAN-FOR-CRITIQUE.md).
- The recordings are AVFoundation LiDAR, unfiltered, no confidence (bundle manifest depth_source).
- Finding: the black sheets are NOT mainly hat depth. Reprojected into temporal neighbours with BundleTrack's online
  poses, the cone's own depth agrees (median 1-3 mm); disagreement sits on silhouette / depth-discontinuity bands and
  thin parts (mixed pixels of the upsampled 256x192 sensor). Upstream's global refinement reads the RAW video depth
  (BundleTrack filters only its own tracking depth). With filter-kept depth only, 62.6 % of the delivered mesh area
  has no support within 4 mm (all depth: 11.6 %); the unsupported part is the sheets. Synthetic: 97.8 % kept,
  kept points 0.60 mm from GT.
- Anchor study (size+edge only): slice 324 -> 252 (physical), duck 123 -> 97 (physical) / 118 (physical + depth
  <= 1.25 x median), second recording 4 -> 6 (then luma -> 8).
- Plan sent to Sol for critique (delegate_task). Next: fold critique in, implement A (container filter) + B (anchor),
  rebuild image, measure.
- Sol critique folded in: texture keeps the unfiltered masks; pair gating by interior residual; votes only from
  neighbours where the point moved >= 3 px; supported / contradicted / unknown (unknown kept except in the edge
  band); strict agree > violate; keep masks applied after the silhouette erosion; missing report when requested
  fails; anchor references from whole, depth-backed frames.
- Built (uncommitted): scanforge_route.filter_refinement_depth + patch_route hooks (image rebuilt, build-route-8.log),
  runner env SCANFORGE_DEPTH_CONSISTENCY, route config depth_consistency ({} default), surface_support rejected
  masks, stage summary/warning, physical anchor + anchor_max_depth_ratio 1.25, fast tier --route-config.
  Tests: test_hh_depth_consistency.py (6), anchor test; suite 1140 passed / 27 skipped.
- GPU runs (%TEMP%\sf-depth\runs, production, new anchor 252): real off/on registration consistent (1.23/1.20 mm);
  filter kept 76.9 %; held-out mask check (silhouette_eval.py): surface in seen-empty space 25.6 -> 18.2 % (median),
  coverage 99.9 -> 98.2 %, area 644 -> 310 cm2. Synthetic ON: product p90 4.7 -> 7.1 mm, coverage 85 -> 66 %, poses
  worse too (rot 1.2 -> 2.2 deg) -> running controls synth_off + synth_on2 (run_ctrl.sh) to separate run variance.
- Sol implementation review: 3 findings, fixed (frames with < 2 reliable pairs keep their depth; off is sent
  explicitly and an unrequested report fails; the container report carries the filter code digest, checked by the
  host). The digest check caught a stale-image run (real_on2) live. Image rebuilt (build-route-9.log).
- Paired synthetic test (same saved tracking, refinement only, %TEMP%\sf-depth\paired): off -> on product median
  2.39 -> 2.33, p90 5.49 -> 5.06, >5 mm 12.8 -> 10.6 %, coverage 83.3 -> 83.7 %; poses unchanged. Unpaired run spread
  (p90 4.6-7.1) is tracking variance. synth_on3 peaked at 15.3 GB board memory (once, overlapping CPU test runs);
  other runs 6.9-8.3 GB.
- Anchors with the committed code: duck 118, second recording 8, slice 252. Suite 1142 passed / 27 skipped.
- Docs: BUNDLESDF-ROUTE.md "Depth consistency for the global refinement". Next: commit, final production runs on the
  committed code (real + synthetic), stamping runs, then the full second recording (filter on, then off) into
  data\fast_tier\results\2026-11-01-full-recording (driver %TEMP%\sf-depth\full\full.py).
- Committed 3bc5681. Final runs on it: real production registration 100 %/1.09 mm, filter kept 80.0 % (3 low-evidence
  frames), held-out seen-empty surface 27.1 % median (the earlier 18.2 % did not reproduce: run variance), 8.1 GB;
  synthetic production p90 5.50 mm, coverage 79.0 %, 9.6 GB. Stamps: masks tier PASSED, route tier passed.
- Paired real (saved tracking of final_real): seen-empty surface mean 26.7 -> 25.2 %, p90 38.1 -> 31.8 %, area
  695 -> 475 cm2 (approx. bad area 186 -> 120 cm2), coverage 99.8 -> 98.2 %. Modest: the flaps are SDF surface in
  unconstrained space, not depth noise. Renders %TEMP%\sf-depth\paired\r_{off,on}_render.png.
- Running (detached, %TEMP%\sf-depth\full\run_full.sh, log full.log): full second recording, filter on, then off,
  into data\fast_tier\results\2026-11-01-full-recording (off in filter_off\).
- Full second recording (requested by the user via the lead thread): default settings -> worker died ~frame 1402;
  stage fallback settings (lighter) filter ON finished but registration inconsistent (25 %, span 805-2080 = the
  pick-up break), 15.2 GB; filter OFF with the same settings died in tracking (frame 1545, 15.4 GB) -> no
  full-length pair, third attempt skipped. Renders in data\fast_tier\results\2026-11-01-full-recording.
  Details: BUNDLESDF-ROUTE.md "Full second recording".
- Next (not started): pick-up registration break (tracking), silhouette/space-carving clip of the product mesh,
  ARKit-confidence capture test (no app change needed: experimental "Rear LiDAR (ARKit sceneDepth)" already
  records conf/; the server stores it in hh/depth/*.npz 'conf' but does not use it yet), full-length GPU memory.
- 2026-11-02: user asked why it still looks spiky. Findings: (1) upstream refinement only learns free space within
  ~30 px of the mask on keyframes (17 on the slice): 36 % of the product lay where tracked views saw through it;
  (2) the black is mostly UNTEXTURED surface (upstream forward-splats keyframe pixels into a 512^2 atlas, no fill:
  67.7 % of slice surface samples exactly 0,0,0; full recording 27.4 %). Built silhouette carving
  (poses/silhouette_carve.py; Sol critique + review folded in): real slice carved 36.6 % of the product, held-out
  contradicted 52.4 -> 32.2 %, coverage 97.7 -> 97.3 %; synthetic GT unchanged (0.08 % carved). Next: texture fill.
- 2026-11-02 new phone scan (job 20261102-001924-a12e1a; held in hand the whole time, all sides): server restarted on
  31c48a0; job held before BundleSDF, fast test (%TEMP%\sf-depth\newscan\fast.py; lighter tracking 15 deg / 1/4,
  refine 300 steps, texture 512 from all keyframes) -> data\fast_tier\results\2026-11-02-new-scan: 1125/1128 tracked,
  anchor 129, registration CONSISTENT (100 %, 1.33 mm), depth kept 75 %, 15.4 GB peak, 37 min. The raw mesh is a
  closed but bloated blob (300 steps); carving removed 56 % of the product and left holes where the blob never formed
  the true surface (carve_overlay_small.jpg: masks right, mesh far bigger than the toy). Even refined-only views carve
  46 %. Open: carving on an under-trained SDF; judge on the production run (job resumed via /retry).
- 2026-11-02 ~02:15 PAUSED for a PC restart (resume here):
  - Job 20261102-001924-a12e1a is CANCELLED at stage bundlesdf. Ingest + masks are done (mask revision
    f0975f0d9739d4a3, status ok); no container left, GPU idle.
  - Production attempt 1 (defaults 10 deg / online 1/2): tracking was fine (1128 frames, 8 FAIL, 01:14-01:54, no
    memory death), depth filter kept 75.7 % over 198 keyframes. Then upstream's MAIN process died silently right
    after the global-refinement NerfRunner was built (01:55: no traceback, no kernel OOM, 40 GB RAM free). That
    points to a native/GPU crash with 198 keyframes; the fast test refined 120 keyframes fine.
  - RUNNER BUG: the orphaned multiprocessing workers kept the output pipe open, so the runner waited; only the
    20 min stall watchdog would have caught it. Fix: in runner.run_checked, treat "upstream process exited (poll()
    is not None) while the pipe stays open" as a dead run (kill the process group, raise WORKER_DIED).
  - To resume: set "bundlesdf_config": {"keyframe_min_rot": 15, "online_down_scale": 4} in the job's job.json (the
    stage's own fallback = route.lighter; ~120 keyframes), then POST /api/jobs/20261102-001924-a12e1a/retry with the
    server token (Bearer, data\token.txt). Expect ~45 min (tracking ~35, refinement + texture + carve ~10).
  - Still open: the runner bug above; refinement memory with many keyframes (cap keyframes or n_train_image);
    carving on an under-trained SDF (the fast test lost 56 % with holes); texture fill (18-68 % uncoloured).
  - After the reboot the server autostarts (start-server.ps1 -Background) on committed code plus the other
    thread's uncommitted app.py (imports fine as of 02:10).
- 2026-11-02 morning: runner fix 49a6b02 (orphaned workers after an upstream exit -> WORKER_DIED within ~1 min;
  checked with real processes in the container); route stamp passed. New-scan job resumed with
  bundlesdf_config 15 deg / 1/4: DONE at 09:56 in 30 min. 1126/1128 tracked, 124 keyframes, 2000 refine steps,
  registration consistent (100 %, 1.33 mm), depth kept 75.2 %. The carve removed 55.8 % of the product (824/1126
  views, 69 groups) -> delivered model.glb has big holes. The unclipped mesh looks coherent but is LARGER than the
  toy in every view (production_overlay_small.jpg in data\fast_tier\results\2026-11-02-new-scan): it grows into the
  hand's grip volume (hands are never free space) and fills the glossy cone; the carve correctly removes that, but
  the true surface underneath was never formed -> holes.
  Next: free-space supervision during refinement (rays outside the mask beyond upstream's 60 px band, all views),
  so the SDF itself shrinks to the silhouettes + depth instead of being trimmed afterwards; and texture fill.
