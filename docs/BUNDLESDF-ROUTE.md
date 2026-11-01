# BundleSDF route — ScanForge runs the BundleSDF system end to end (draft 2026-10-30)

User request (2026-10-30): "https://bundlesdf.github.io/ — work on having ScanForge use this exact
system." Until now BundleSDF was only an experimental *pose contender* behind masked COLMAP
(plan §3, `server/scripts/bundlesdf/BRINGUP.md`). This route makes BundleSDF the handheld
reconstruction system: its tracking, pose graph and neural object field produce the poses
**and** the textured mesh, the way upstream `run_custom.py` does.

## What upstream does (NVlabs/BundleSDF @ ffa67d4, `run_custom.py`)
1. Input: one RGB-D video (`rgb/`, `depth/` uint16 mm, `masks/`, `cam_K.txt`), every frame
   (`--stride 1`), a per-frame object mask (the paper takes a first-frame mask and propagates it
   with an off-the-shelf video segmenter, XMem). Mask eroded with a 3×3 kernel. Depth range 0.1–1 m.
2. `run_video`: BundleTrack (LoFTR matches + RANSAC + keyframe memory pool + online pose graph)
   tracks every frame; a neural SDF is trained concurrently on keyframes and feeds back.
   A frame whose estimate fails (`Frame.FAIL`) is **dropped and tracking continues** from the
   last good frame.
3. Global refinement (`run_global_nerf`, 2000 steps) and `get_texture=True` → `textured_mesh.obj`
   (+ material/texture) in the real-world metric frame; `ob_in_cam/<id>.txt` for every frame.

## How ScanForge currently deviates (all in `server/scripts/bundlesdf/` and `poses/bundlesdf.py`)
| # | ScanForge today | Upstream |
|---|---|---|
| D1 | Only pose keyframes (`use.pose`, ≤300, sparse) are fed | every frame of the video |
| D2 | `patch_occ.py` raises on the first `Frame.FAIL` ("refusing an unverified connection") | FAIL frame skipped, tracking continues |
| D3 | Texture disabled (`patch_continual.py` EXPORT_*: `get_texture=False`; Trimesh `remove_duplicate_faces` gone) | textured mesh |
| D4 | Run split at tracklet changes, gaps > 0.5 s, unverified transitions → separate components/gauges | one run per video |
| D5 | Only globally-refined keyframes count as valid poses | pose for every frame |
| D6 | BundleSDF mesh used only as "sparse geometry"; scale/dense/mesh/evidence stages rebuild the surface from COLMAP-style MVS | the neural-SDF textured mesh *is* the result |

ScanForge additions that stay because they are the equivalent of upstream inputs, not
replacements of the method: tap-to-select + SAM 2.1 propagation with hand/occluder labels
(≙ first-frame mask + XMem), and the occluder mask wired into tracking + SDF (the paper's
occlusion handling; patch already verified). Phone capture is unchanged (rear LiDAR / ARKit
sceneDepth RGB-D).

## Design (revised after Sol's critique, 2026-10-30)
**R1 — route.** New job field `hh_route`: `"bundlesdf"` (default for *new* handheld jobs) or
`"classic"` (today's COLMAP → dense → mesh chain, unchanged). Jobs without the field are classic,
so stored results and resume stay valid. The route selects the stage list:
`ingest → masks → review → bundlesdf → orient → export`.
Everything route-dependent must be route-aware, not just the list: `STAGE_NAMES` indexing in
`clear_frame_overrides` (stages.py:108), `RESET_FROM` (scale → evidence does not exist in the new
route; give the route its own reset table), the worker's `poses`/`identity` special cases
(jobs.py:297, :329), provenance output declarations and resume fingerprints (the route and the
BundleSDF implementation/image digest are inputs of the `bundlesdf` stage). The web UI reads the
stage list the server sends; check that, no `web/` edits (another thread owns them).

Code fingerprints are per stage (2026-11-01, `handheld/provenance.py`): each stage record holds
the digest of its own module's import closure plus declared subprocess modules and script files,
so a BundleSDF fix no longer reruns ingest or masks. Records written before the switch hold the
old whole-package digest: every stored job reruns each stage once on its next start.
`python -m scanforge_server.handheld.provenance stale <job_dir>` (from `server/`) lists which
stage records a restart would rerun because their code changed.

**R2 — input = a dense RGB-D stream (fixes D1, D4).** For the route, ingest selects frames for
tracking density, not sparse coverage: every RGB frame that has paired depth, up to the recorded
depth rate, capped at `hh_track_hard_cap` (1200; ≈40 s at 30 fps, ≈80 s at 15 fps). If the clip is
longer, thin uniformly to the cap and report the resulting cadence; reject below 10 fps with a
clear message rather than silently tracking across large motion. Input = `hh/track/*.jpg` +
`labels_track/` + `hh/depth/*.npz`, in time order, as **one** upstream video, one component.
The tracking grid has its own K: scale K from `hh/camera.json` (working grid) to the track grid
exactly as adapter.py does for the track images (adapter.py:245), and re-register depth into that
grid (poses/bundlesdf.py:55 already maps by K). Frames with no depth or no usable object pixels
are omitted and counted; report actual post-filter cadence and the longest gap. Inference
resolution: keep `max_side=640` (LiDAR is 256×192 upsampled — more pixels add no geometry).
Keep upstream depth range 0.1–1 m (zfar 1 m) and the 3×3 erosion kernel.

**R3 — upstream FAIL semantics (fixes D2).** Remove the raise: a FAIL frame is forgotten and
tracking continues (upstream bundlesdf.py:647-657). Record FAIL ids + reason in the native result.
Keep hard failures for: first-frame initialisation failure, worker traceback (runner.py guard),
timeout, and fewer than 2 globally refined keyframes. Report registration coverage (refined
keyframes / input frames, tracked / input) and the longest run of consecutive FAIL frames.

**R4 — texture (fixes D3).** Restore `get_texture=True, tex_res=512`. Narrow compat patch for
Trimesh (`remove_duplicate_faces` → `update_faces(unique_faces())`, both call sites:
nerf_runner.py:1490, Utils.py:282), then exercise the whole texture path (xatlas unwrap,
nvdiffrast projection) in the GPU run; fix the next failures the same way (exact-snippet patches).

**R5 — upstream deviations that remain, deliberately.** Restore upstream where it is cheap:
- *Free-space supervision.* The nerf_runner.py patch (patch_occ.py "Ensure online SDF…") zeroes
  every ray outside the object mask, undoing upstream's dilated-mask free-space rays. Restore the
  dilated mask and zero only the exclusion (occluder ∪ uncertain) pixels, so hands are never empty
  space but background still is.
- *Global training images* 64 vs upstream 500, and N_rand/chunk overrides: keep the upstream value
  if the GPU memory gate passes, else the largest value that fits; record the value used.
Everything kept is listed in the native result's `deviations` field.

**R6 — outputs.** Poses: keep the current rule — only globally refined keyframes are *valid*
poses (tracking poses are saved before global refinement moves keyframes and the mesh,
upstream bundlesdf.py:771/889/927); tracking poses are kept as provisional diagnostics. Mesh: the
textured mesh is the product. Publish the revision with the OBJ, its MTL and texture PNG under
their original relative names (today convert_output re-exports PLY and publish keeps only
geometry + native JSON, poses/bundlesdf.py:258/287). Units m, scale_source `metric_depth`,
export_scale_status `depth_metric` (not "calibrated"; E3 remains the validation path).
New stage `bundlesdf:st_bundlesdf` runs probe → prepare → run → convert → publish → select.
`orient` and a textured branch of `export` consume that mesh: `model.glb` (texture embedded) and
`model.usdz` for the phone (reuse whatever the static route uses to write USDZ, if anything; if
none exists, GLB + OBJ only and say so), same transform/units in every format. The evidence
contract stays classic-only.

**R7 — memory gate.** The 20-frame geometry-only smoke sampled 15.6 GB board memory with other
work on the GPU. Measure tracking, global refinement and texturing peaks separately on 300 and on
900+ frames before calling the route usable; if it does not fit, lower the hard cap for the route
and document it.

**Not changed:** classic route, E1/E2/E3 framework and stored results, iOS app.

## Verification
1. CPU tests: route stage list, route-aware resets/resume/overrides, track-grid K scaling and depth
   registration, cadence/gap reporting, FAIL-skip result conversion, textured OBJ/MTL/PNG round-trip
   through publish → export (GLB/USDZ same transform), classic route unchanged (full suite green).
2. Image rebuild (only the final patch layers change; compiled layers are cached).
3. GPU, detached script launched by the lead, never polled inside an agent:
   a. synthetic scene-3 job through the route: completes, textured mesh exported, held-out pose
      errors vs ground truth, peak memory per phase;
   b. the fast full-turn scene that failed at frame 16 under D1/D2, now fed densely;
   c. a ~300- and ~900-frame synthetic memory run (R7).
4. Real recording: the user's first iPhone handheld capture (short turn first).

## As built (2026-10-30)
Implementation log: `server/scripts/bundlesdf/ROUTE-PROGRESS.md`; usage: `server/scripts/bundlesdf/README.md`.
Deviations from the design above:
- **R1** New jobs get `hh_route` in `JobStore.create` (default from `settings.handheld_route`,
  env `SCANFORGE_HH_ROUTE`), so `app.py` needed no change. E1–E3 benchmark jobs are pinned to
  `classic`. The route stage function is `bundlesdf_stage:st_bundlesdf`; the classic tables are
  unchanged and the route has its own `BUNDLESDF_STAGES/FUNCS/RESET_FROM` (edits of stages the
  route lacks map to the stage that now owns that work: identity/dense/mesh → bundlesdf,
  scale/evidence → export, component → orient). Classic jobs resolve stages exactly as before.
- **R2** The route adapter is a new module `poses/bundlesdf_route.py`; `poses/bundlesdf.py`
  (the classic contender) is unchanged. Identity-unusable tracking frames are omitted and
  counted like missing depth. Transition events are recorded, not used to split.
- **R3/R4/R5** Container changes live in a new final-layer patch `patch_route.py` (+ helper
  `scanforge_route.py`) instead of editing `patch_occ.py`/`patch_continual.py`, so the compiled
  layers stay cached and the classic contender keeps its validated behaviour via environment
  switches (`runner.CLASSIC_ENV`). Two extra upstream fixes were needed: upstream's stray
  `pdb.set_trace()` in the re-choose-reference branch (headless BdbQuit would abort a FAIL-skip
  run) is removed, and Trimesh 5 also lacks `remove_degenerate_faces` (Utils.py:281). Route
  defaults are upstream's (`n_train_image` 500, config.yml ray/chunk sizes) until the R7 gate
  says otherwise; they are configurable per job (`bundlesdf_config`).
- **R6** The server has no USDZ writer (USDZ exists only in the iOS app), so the export writes
  GLB (texture embedded) + OBJ/MTL/PNG zip + STL (mm, Z-up, as in the classic export).
  Provisional tracking poses are stored as invalid frames carrying `T_CO`.
- **orient** For route revisions `st_orient` also uses the provisional online tracking poses
  of upright-phase frames for the gravity direction: BundleSDF adds keyframes on motion, so the
  static upright phase rarely has a refined pose (otherwise every route job needed a manual up).
- **Verification status** CPU tests (`tests/test_hh_route.py`) and two short GPU runs
  (`verify_route.py --cases debug,failskip --refine-steps 50`, 45 frames at 30 fps): both
  produced a textured mesh and textured GLB/OBJ end to end; the FAIL-skip run skipped three
  forced FAIL frames (reasons recorded) and continued. Short-run observation: mesh median
  distance to the GT box <1 mm but ~24 % of vertices >5 mm outside it where the hand occludes
  (unconstrained, never free space). Verification 3a–3c (2000 steps, 300/900 frames, memory per
  phase) is `verify_route.py` with its defaults, launched by the lead; until it passes, the
  upstream defaults (`n_train_image` 500, config.yml ray sizes) are unmeasured on 16 GB.
- **Verification 3a–3c follow-up (2026-10-30)** All four cases tracked every frame with 0 FAIL
  and a textured GLB; mem900 peaked at 13.1 GB board memory (~100 min). Analysis of the outputs
  (ROUTE-PROGRESS step 7–9):
  - *Pose metric.* On the short scene-3 arc the 4.3 mm translation error was the metric:
    centre-Umeyama alignment pivots near the cameras. `verify_route.py` now takes the alignment
    rotation from the calibration rotations (scene3: 0.28°/0.61 mm) and reports a free
    similarity scale.
  - *Excess surface.* 97–100 % of the mesh surface that no object depth supports lies on the
    static hand: excluded pixels are never free space, so the hand's visual hull stays closed
    onto the object (scene 3 adds the never-seen far side). New honest-surface step
    (`poses/surface_support.py`, in `convert_route_output`): faces farther than
    3 mm + 10 mm/m × depth from OBJECT depth (refined poses) are removed; texture untouched; the
    unclipped mesh stays in the revision; the removed fraction is in diagnostics and the export
    report. On the four runs: 35–60 % of the area removed, vertices >20 mm from the GT object
    11.7–13.8 % → 0 %, >5 mm 38–48 % → 2–6 %.
  - *Memory phases.* The route patch prints flushed `SCANFORGE_PHASE` markers before each
    phase's setup; `verify_route.py` classifies samples by them and reads only the current
    attempt's run.log. `global_refinement` was null because upstream's unflushed
    "Start training" sat in the child's pipe buffer and `tools.run` did not flush run.log per
    line (now line-buffered).
  - *Tracking speed (2026-10-30, ROUTE-PROGRESS step 10).* ~45 % of tracking was debug output:
    at upstream's `--debug_level 2` BundleTrack writes per-pair correspondence dumps with one
    flushed line per match (~23k writes/frame) into out_folder, which was the `/job` Windows
    bind mount (~3.8 s/frame before every bundle adjustment). Level 2 must stay: global
    refinement reuses the online SDF's normalisation from `<frame>/nerf/config.yml`, written only
    at that level. The runner now gives upstream a container-local scratch out_folder and copies
    the top-level files + `ob_in_cam/` back (full tree as `bundlesdf_debug.tar`): identical
    computation. Same input, 2000 steps (BundleSDF stage / tracking): scene3 711 → 335 s /
    553 → 175 s, fastturn 1032 → 734 s / 852 → 552 s, mem300 2420 → 1106 s / 2214 → 895 s,
    mem900 6226 → 1622 s / 5969 → 1347 s (non-keyframe frame median 5.8 → 0.47 s); pose errors,
    keyframes, mesh metrics and memory over baseline within run-to-run spread (upstream is not
    bit-reproducible). What remains is the strict online-SDF
    sync (`sync_max_delay` 0): ~12 s of SDF training per new keyframe, CPU/launch-bound
    (GPU ~20 %); changing it changes numerics or the method, so it stays.
  - *Size bias (open; upstream origin is a hypothesis).* On every full-turn case the refined poses put the
    object a constant +4.2 ± 0.5 mm farther along each optical axis (free-scale fit 1.015) and
    the mesh is inflated to match (+3 mm on the side faces): a self-consistent offset-surface
    solution. Inputs are consistent (depth back-projected with GT poses: 0.39 mm from the GT
    object). Short GPU diagnostics (`--cases orbit,fastturn_hd --refine-steps 50`) show the same
    bias without any hand (camera orbit, scale 1.0151) and with depth at RGB resolution (1.0155),
    so it is not the hand exclusion or the low-resolution depth. That points to upstream
    behaviour but does not prove it: these runs all use the patched route, so ScanForge's other
    modifications are not excluded. A 50-step refinement does not show the bias predates global
    refinement either; raw online poses suggest an earlier onset, but vary considerably. A matched
    pristine-upstream control is needed before attributing it definitively (Sol review,
    2026-10-30). Not tuned (upstream hyper-parameters stay); E3 metric validation remains the
    scale check.

## First real capture (2026-10-31, job 20261031-012757-6ba849)

Purple rubber duck with a black witch hat, turned in the hand ~20 cm from the rear LiDAR; 1141
frames fed (16 fps, masks from the tracker segmenter, docs/SEGMENTATION-TRACKER.md).

- **R7 memory gate failed with upstream values.** A keyframe every 5 deg gave 249 keyframes by
  frame 887; the online SDF keeps every keyframe's images and rays on the GPU, and its worker
  died silently while rebuilding the octree (WSL logged a failed GPU allocation), leaving the
  main process waiting forever (cancelled after ~2 h).
- New per-job settings (`bundlesdf_config`), upstream by default and recorded as deviations
  when set: `keyframe_min_rot` (BundleTrack keyframe.min_rot, upstream 5) and
  `online_down_scale` (online SDF image stride, upstream 1; the global refinement and texture
  keep full resolution). Patched in `patch_route.py` (SCANFORGE_KEYFRAME_MIN_ROT /
  SCANFORGE_ONLINE_DOWN_SCALE); image rebuilt, probe ok.
- With `keyframe_min_rot=10, online_down_scale=2`: 162 keyframes, board-memory peak 11.8 of 16.3
  GB, BundleSDF stage 48 min, 1129/1141 frames tracked (12 single-frame FAILs), all 162 keyframes
  globally refined, textured GLB/OBJ/STL exported (~146 x 139 x 133 mm bounding box).
- **The mesh was poor**: a lumpy shell in the right colours with holes and loose flaps.

### Diagnosis and fixes (2026-10-31, evening)

Tools: depth of every frame moved into the object frame by its pose, compared with the mesh
(`poses/registration_check.py`, now part of every route result).

- **That run's global refinement was inconsistent.** Only 12 % of its refined keyframes lie
  within 5 mm of its own mesh (median 29 mm; sheet phase 113 mm). Under the online tracking poses
  each phase was self-consistent (sheet phase 2.5 mm between frames 40 apart) but whole phases
  were registered 30 mm / 13 deg apart; the breaks coincide with the object cut by the image
  border (frames 81-95, 1113-1149) and with putting the duck down / picking it up.
- **Upstream bug (fixed):** `Utils.get_optimized_poses_in_real_world` anchors frame 0 by
  RIGHT-multiplying the optimised camera poses by `offset`, while `mesh_to_real_world` moves the
  mesh by `offset` from the LEFT. They agree only while offset ~ identity (upstream: "usually
  it's identity"); otherwise the exported poses do not fit the mesh and even their relative
  motion is wrong. `patch_route.py` now exports poses in the mesh gauge (inv(offset @ X @ F)),
  the offset itself, upstream's pose and the pre-refinement pose; the runner maps provisional
  tracking poses into the same gauge (T_CO @ inv(offset)). ScanForge's surface clipping and
  orientation used these poses. Tested with a synthetic large offset. **In every run measured
  since (three, offset recorded) the offset was exactly identity** (frame 0 appears held fixed),
  so this bug did not cause the poor model; the fix is kept because it is correct and free.
- **Runs vary.** Four runs on (nearly) the same input gave 12 %, 93 %, 9 % and 4 % of refined
  keyframes within 5 mm of the mesh (delivered; identical rerun; `lead_min_area_fraction` 0.7;
  `edge_cut_max_px` 20). In the bad runs the online tracking poses are already inconsistent
  (refinement neither causes nor repairs it); the breaks start at fragile moments: entry frames,
  pick-up (~936), the duck partly out of frame in the hand (~1111). BundleTrack is not
  deterministic. Neither filter option is adopted.
- **The good run** (identical settings to the delivered one) had offset = identity and was consistent: 93 % of 169 keyframes within 5 mm
  (median 1.9 mm; sheet 1.7, pick-up 2.4, in hand 1.9). Only the entry frames (81-107, the duck
  cut by the border or tiny) are off (62 mm). Its mesh is a coherent duck body; the glossy black
  hat stays sparse and fragmented (weak/missing LiDAR on it).
- **Registration check in every result** (`diagnostics.registration`, stage report): fraction of
  refined keyframes within 5 mm of the mesh; below 80 % the job warns that the model is likely
  distorted (the delivered run would have warned: 12 %).
- **Defaults:** `keyframe_min_rot` 10 and `online_down_scale` 2 are now the route defaults
  (upstream's values do not fit 16 GB on a real hand-turned capture). Synthetic re-verification
  (`verify_route.py`, %TEMP%/scanforge-route-verify4 vs verify3, same inputs): product mesh median
  scene3 0.36 -> 0.38 mm, fastturn 2.92 -> 2.91, mem300 3.05 -> 3.03, mem900 2.92 -> 3.01 mm;
  coverage unchanged; refined rotation median +0.00-0.05 deg (mem900 0.365 -> 0.403), translation
  unchanged; about half the keyframes; tracking memory over baseline 12.7 -> 6.8 GB (mem900);
  BundleSDF stage 35-40 % faster (mem900 1622 -> 1026 s). The registration check rates all four
  synthetic results consistent (100 % of keyframes, median 0.5 mm): no retry triggered.
- **Retry:** `attempts` (default 2): an inconsistent result is rerun once and the most
  consistent attempt is kept; the job says how many attempts ran and their consistency.
- **Capture advice from this data:** keep the object fully in frame, keep it in the hand for the
  whole recording (no put-down / pick-up), turn it slowly, hold the phone ~25-40 cm away.
- **Options (default off):** `edge_cut_max_px` drops every frame whose object touches the border
  (tested: 33 FAIL frames instead of 12, the gaps hurt tracking); `lead_min_area_fraction` starts
  the video at the first whole view (only leading frames are dropped).
- Export thumbnail: the tracked frame with the largest object (rotated upright), not the first
  recorded frame (which was a covered lens).

### Second real recording (2026-11-01, job 20261101-012908-c52ec0)

Attempt 1 of the route: only 4.5 % of 198 refined keyframes within 5 mm of the mesh (median
110 mm), 61 FAIL frames, the disagreeing span starting at the first frame. That first frame
(id 0) was underexposed (auto-exposure still ramping, brightness 85 vs ~140 a second later)
with the object cut by the border; a review tap had made it a trusted anchor, so it became
BundleSDF's frame 0, on which upstream fixes the object frame and its first model. The duck
recording also began on a bad anchor (a sliver of hat at the border). `lead_min_area_fraction`
0.7 is now the default: the video starts at the first whole view (second recording: frame 4;
duck: frame 123).

After the lead trim the second recording's attempt 1 was 67.5 % consistent (median 2.0 mm):
frames 820-2080 (turned in the hand) agree at ~1.7 mm, frames 4-807 (lying on the sheet, first
pick-up) are ~95 mm off, a registration break at the pick-up. Attempt 2 then hung at frame 993:
the online SDF worker died without a traceback (WSL logged a failed GPU allocation; this
recording makes 184-231 keyframes at 10 deg) and upstream waited for it.

- **Watchdog** (`runner.run_checked`): a zombie child of upstream seen in two consecutive checks
  (every 30 s) is a dead worker; the run is stopped with `SCANFORGE_WORKER_DIED` instead of
  hanging until the 3 h timeout. Tested in the container (a forked child exiting unreaped).
- **Memory fallback** (`route.WorkerDied`, `route.lighter`): the stage reruns such an attempt with
  half the online SDF resolution again and 1.5x the keyframe spacing (10 deg / 2 -> 15 deg / 4);
  a completed earlier attempt is kept if the last one dies; every attempt is reported.

### Fast test tier hardening (2026-11-01)

- **Anchor fails closed** (`route._anchor`): BundleSDF's frame 0 is the first usable tracking
  frame with object size >= `lead_min_area_fraction` (0.7) x the median (physical size since
  2026-11-01, see "Depth consistency" below), no border cut (<= 20
  edge-band pixels or `edge_cut_max_px`), mean luma of the frame and of the object's box >=
  `anchor_min_luma_fraction` (0.7) x their medians, and valid depth (the input's own validity)
  on >= `anchor_min_depth_fraction` (0.5) of the object. Earlier frames are omitted
  (`before_anchor_frame`); the anchor, its measurements and why each earlier candidate was
  skipped are in `diagnostics.anchor` and the stage summary. No qualifying frame: the job fails
  with the reasons (`route.AnchorError`), never a silent untrimmed start. Real recordings
  (CPU check): duck anchor 123 (unchanged); second recording 8 instead of 4 (frames 4 and 6
  were still dark: object-box luma below 0.7 x the median while auto-exposure ramped).
- **Stall watchdog** (`runner.run_checked`): no upstream output for `stall_timeout_s` (default
  1200 s; upstream prints ~130 lines per tracked frame and every 50 training steps) stops the
  process group with `SCANFORGE_STALLED` -> `route.RouteStalled`. The stage retries it with
  `lighter()` like a dead worker (the hangs seen were GPU-memory related; it costs nothing beyond
  the `attempts` budget) and reports `stalled` attempts. Zombie detection now means "a zombie
  for >= 30 s" (unchanged at the default 30 s check interval; checks run every
  min(30 s, timeout / 4)). Any exception around the container run, cancel and callback errors
  included, removes the named container.
- **Test-only faults** (`cfg["test_faults"]`, passed as `-e` to the container only when set):
  `kill_worker_after_s` SIGKILLs upstream's largest child (zombie watchdog must fire),
  `stall_after_s` SIGSTOPs upstream's process group (stall watchdog must fire).
  `scripts/bundlesdf/fault_check.py <job>` checks both in the container (run by hand).
- **Registration `unmeasured`** is no longer a silent success: the job warns that consistency
  could not be checked (no retry).
- **`route.fast_route_config()`**: refine_steps 150, n_train_image 32, tex_res 256, 1 attempt,
  keyframe/online settings as the route defaults. Fast tier smoke runs only, not a quality
  setting.

### Upstream texture-index bug (found by the fast tier, 2026-11-01)

A fast-tier route run crashed in texturing with a CUDA device-side assert
(`nerf_runner.mesh_texture_from_train_images`). Upstream flattens texel (u, v) with row stride W-1 and
decodes with %/(W-1), but u ranges over [0, W-1]. So u == W-1 wraps into the next row, and at
v == H-1 it indexes past the texture image. Whether it fires depends on the mesh, which explains why
the same slice had passed before. Production texturing (tex_res 512) runs the same code.
`patch_route.py` now clamps to the image and uses stride W; image rebuilt (build-route-6.log). The
route tier passed after the rebuild: 190 s, registration consistent (100 %, median 1.28 mm), 7.35 GB.

### Only the object goes on to texturing (2026-11-01)

A production-settings run on a short real slice hung in texturing. The mesh upstream handed over had
669k faces in 192,741 pieces filling the neural SDF's bounding cube: upstream's "keep the largest
piece" step left them all. Texture unwrapping (xatlas) never finished, and the stall watchdog stopped
the run after 20 min.

The SDF is only constrained near observed object depth. `scanforge_route.keep_supported` (patch in
`patch_route.py`, image rebuilt) therefore keeps only faces within 15 mm of the object's own depth
points: upstream's masked-depth cloud (biggest cluster), in the same normalised space as the mesh. It
then drops islands smaller than 2 % of the largest piece. BundleSDF's log reports it as
`SCANFORGE_SUPPORT ...`, and the fast route tier fails if it kept nothing or more than 50 pieces remain.

Measured at production settings:
- real slice: 144k -> 51k faces, 11 -> 1 pieces; finished in 260 s (was stalled); registration
  consistent, 1.2 mm;
- synthetic box: 573 -> 1 pieces; against the true shape, product mesh median 2.54 -> 2.44 mm, p90
  5.5 -> 4.7 mm, > 5 mm 13.8 -> 8.0 %, coverage 82.6 -> 85.4 %.

### Depth consistency for the global refinement (2026-11-01)

**Problem.** The real model had irregular black sheets radiating from the toy. The previous diagnosis
blamed the glossy black hat. Reprojecting each frame's object depth into its temporal neighbours, using
BundleTrack's online poses, shows otherwise: the cone's and hat's own depth agrees to 1-3 mm. The
disagreement sits in a band along every silhouette and depth jump, and on thin parts (feet).

That band is mixed ("flying") pixels. The recordings are AVFoundation LiDAR, unfiltered and without
confidence, 256x192, nearest-neighbour registered to the 640x480 inference grid.

Upstream filters the depth BundleTrack tracks on (erode, bilateral, edge-normal test, `config_ho3d.yml`).
`run_global_nerf`, however, reads the RAW video depth (`reader.get_depth`). That raw depth trains the final
SDF and seeds its octree and `keep_supported`.

On the saved real slice run, only 11.6 % of the delivered mesh area lacks object depth within 4 mm when
all depth counts. With only consistent depth it is 62.6 %, and the unsupported part is the sheets.

**Where.** Inside the container, between tracking and global refinement (`patch_route.py` hook after the
keyframes are loaded, before `compute_scene_bounds`). Object poses exist only after BundleTrack: the
object moves in the hand, so phone poses do not relate object surfaces. Estimating our own per-pair ICP in
`prepare_route_input` would add a second pose estimator. Tracking keeps upstream's own depth handling.

**Rule** (`scanforge_route.filter_refinement_depth`, Merrell et al. 2007 visibility-based fusion; MVS
geometric consistency as in COLMAP / MVSNet; the "stable after repeated observation" idea of point-based
RGB-D fusion, Keller et al. 2013). Every keyframe object pixel with depth is mapped into the tracked frames
at +-1, 2, 4, 8, 16 positions (FAIL frames excluded; only relative poses of nearby frames are used).

A neighbour votes only if:
- the pair is reliable: the median |residual| on both frames' eroded interiors is <= 3 mm over >= 200 px;
- the point moved >= 3 px in the image (otherwise it is the same upsampled sensor footprint).

Each pixel then falls into one of three classes:
- *supported*: >= 2 neighbours see the object within max(5 mm, 2 % z), and they outnumber contradictions;
- *contradicted*: a neighbour sees clearly BEHIND the point through a pixel that is not excluded (a
  free-space violation);
- *unknown*: otherwise.

Kept: supported pixels, plus unknown pixels outside the edge band (3 px from the silhouette or from a
> 10 mm depth jump). A frame with < 2 reliable pairs keeps everything except contradicted pixels.

Dropped pixels lose depth and object label and become exclusions: never free space, like `unavailable/`.
Texturing gets the unfiltered object masks back, since the RGB there is valid.

The container writes `scanforge_depth_filter.json` (totals, per-frame kept fraction, digest of the filter
code) and `scanforge_depth_rejected.npz`. The host:
- uses the rejections in the honest-surface clip (after the silhouette erosion);
- reports `diagnostics.depth_consistency`;
- warns when < 30 % is kept (then nothing is applied);
- FAILS when the filter was asked for but not run (stale image), when it ran although not asked for, or
  when the container's filter code differs from the server's (`scanforge_route.py` changed, image not
  rebuilt; this caught a real stale-image run during the measurements).

Route config `depth_consistency`: `{}` (default, the defaults) | overrides | `None` (upstream raw depth,
sent explicitly as `off`).

**Measured** (fast tier, production settings, %TEMP%\sf-depth\runs).
- Real slice `rec2_pickup`, anchor 252, one run each:

  | | off | on |
  |---|---|---|
  | registration (within 5 mm / median) | 100 % / 1.23 mm | 100 % / 1.20 mm |
  | kept / supported / contradicted depth | | 76.9 / 69.8 / 19.6 % |
  | surface in seen-empty space, held-out frames, median / p90 (masks only, `silhouette_eval.py`) | 25.6 / 40.9 % | 18.2 / 25.9 % |
  | silhouette coverage | 99.9 % | 98.2 % |
  | product mesh area / extents | 644 cm2 / 120x142x115 mm | 310 cm2 / 107x120x90 mm |

  These two runs also differ in tracking, and the result does not reproduce: the final run on the
  committed code (filter on, commit 3bc5681) gave 27.1 % median, 474 cm2. The PAIRED test below
  holds the tracking fixed.
- Real slice, PAIRED (saved tracking of that final run, refinement rerun off / on):

  | | off | on |
  |---|---|---|
  | surface in seen-empty space, median / mean / p90 | 24.3 / 26.7 / 38.1 % | 26.8 / 25.2 / 31.8 % |
  | approx. area in seen-empty space (mean x area) | 186 cm2 | 120 cm2 |
  | product mesh area / extents | 695 cm2 / 135x144x117 mm | 475 cm2 / 124x126x102 mm |
  | silhouette coverage | 99.8 % | 98.2 % |
  | registration median | 1.17 mm | 1.09 mm |

  So the filter removes about a third of the surface in seen-empty space, mostly the long spikes;
  the large black flaps stay. Most of the remaining bad surface is not depth noise.
- Synthetic `hand_object`, PAIRED: the same saved tracking, global refinement rerun with the filter
  off / on (`--mode global_refine`; upstream seeds it):

  | | off | on |
  |---|---|---|
  | product median | 2.39 mm | 2.33 mm |
  | p90 | 5.49 mm | 5.06 mm |
  | > 5 mm | 12.8 % | 10.6 % |
  | coverage | 83.3 % | 83.7 % |
  | refined poses | 1.50 deg / 6.7 mm | 1.48 deg / 6.6 mm |

  Full unpaired runs vary far more than this. With the filter on: p90 7.14 / 4.57 / 5.67 mm, coverage
  65.7 / 85.1 / 80.3 %. With it off: p90 5.47 / 5.52 mm, coverage 82.5 / 83.2 %. The spread follows the
  refined rotation error (1.26-2.15 deg). The earlier 2.44 / 4.7 / 85 % baseline was one favourable
  tracking run.

**Limits.**
- A spurious point BEHIND the true surface and away from any edge only ever sees "something in front"
  (occlusion, no evidence), so it is kept.
- A clean thin part seen by < 2 moving neighbours is unknown; it is dropped when it lies in the edge band.
- The rule is calibrated on one real slice and one synthetic case.
- 18 % of the filtered real surface still lies in space the camera saw as empty. That is the neural SDF
  closing unconstrained regions near the object, not depth noise. A silhouette (space-carving) clip of
  the product mesh is the obvious next step.

**Anchor by physical size.** `lead_min_area_fraction` now compares area x (median object depth)^2.
`anchor_max_depth_ratio` (1.25) requires the object at <= 1.25 x the median distance. Both medians come
from whole (not border-cut), depth-backed frames. New skip reason: `object_farther_than_usual`. Anchors:

| input | before | after |
|---|---|---|
| rec2_pickup slice | 324 (after the pick-up) | 252 (the first frame: the route tier now covers the pick-up) |
| duck recording | 123 | 118 |
| second recording | 8 | 8 |

Physical size alone would start the duck at 97. Frames 97-122 show the whole duck while it is brought
in, at 1.3-1.6 x the usual distance; the earlier entry frames registered ~62 mm off. The 1.25 cap is
provisional (1.2-1.25 give the same anchors, 1.4 does not), and there is still no absolute
sensor-sample requirement.
Checked with the committed `_anchor` on both recordings (CPU): duck 118, second recording 8, slice 252. Depth
is now read for every candidate: 20-24 s per full recording, before the container starts.

### Full second recording (2026-11-01, commit 3bc5681, filter on)

The full second recording (2092 frames, 1200 tracking frames) went through masks and the route at production
settings. The driver (%TEMP%\sf-depth\full\full.py) adds a temporary fast-tier case; it is not committed.
Results, JSON and renders: data\fast_tier\results\2026-11-01-full-recording.

- **Default settings** (10 deg, online scale 2): a worker died during tracking at ~frame 1402
  (`SCANFORGE_WORKER_DIED`, 12.5 GB board peak, 1661 s). The fast tier runs one attempt and has no fallback.
- **With the stage's own fallback** (`route.lighter`: 15 deg, online scale 4), filter on: finished in 1881 s.
  - Anchor 11 (the tier's fresh masks; 8 with the job's stored masks).
  - Depth filter: 124 keyframes, kept 75.6 %, supported 49.8 %, contradicted 18.1 %, 25 low-evidence frames.
  - `SCANFORGE_SUPPORT faces 52232 -> 44356, pieces 7665 -> 1`.
  - Registration INCONSISTENT: 25 % of keyframes within 5 mm, median 55.6 mm, disagreeing span 805-2080.
    That is the pick-up break this recording showed before.
  - Board peak 15.2 GB, over the tier's 14.5 GB budget.
  - Held-out frames: surface in seen-empty space median 32 % (mean 50 %, p90 96 %: frames registered to
    the other phase), silhouette coverage median 74 %.
  - Product mesh 444 cm2, 107x125x96 mm.
- **Filter off, same fallback settings:** the worker died in tracking at frame 1545 (15.4 GB peak), before
  the filter's place in the run. So there is no full-length off/on pair. Even the fallback settings sit at
  the edge of the 16 GB card here.

What the full recording shows:
- **The spiky black sheets are mainly a slice effect.** The slice is 4.8 s, one side and ~90 deg of turn.
  With every side observed, the full-length model is textured purple almost everywhere; the black flaps
  of the slice were surface no view constrained or textured, plus mixed-pixel spikes (the filter's part).
- **The glossy black hat and cone still come out porous and speckled.** That is the material's share: weak
  depth on the hat.
- **The dominant full-length defect is the registration break at the pick-up.** It fuses the sheet phase
  and the in-hand phase into a double shell. That is a tracking problem, not depth.

### Silhouette carving of the product mesh (2026-11-02)

**Why the mesh still looked spiky after the depth filter.** Upstream's global refinement teaches the SDF that space
is empty only along rays inside the object mask dilated by 60 px (`nerf_runner.py`, ray selection), and only on
keyframes (17 on the 4.8 s slice). Elsewhere the SDF may close space anywhere, and both support filters keep any
surface near object depth. On the filtered slice, 36 % of the product surface lay where >= 3 of the 131 tracked
views saw through it.

**Rule** (`poses/silhouette_carve.py`, host side in `convert_route_output`; Sol critique and review). The
classical visual hull (Laurentini 1994; space carving, Kutulakos & Seitz 2000) needs known viewpoints and exact
silhouettes, so this version is conservative and evidence-pooled, in the spirit of probabilistic silhouette
fusion (Franco & Boyer):
- Views: every tracked frame whose own eroded object depth lies within 3 mm (median) of the mesh under its pose.
  Nothing is carved unless the registration check is consistent.
- A view CONTRADICTS a point when the point projects onto a non-object, non-excluded pixel >= 8 px from the mask,
  where valid depth lies behind the point by max(10 mm, 3 % z). Missing depth is unknown, never empty. A view
  SUPPORTS it when the pixel is object with matching depth.
- Votes are pooled per viewpoint group (15 deg; directions measured from the points' centre, so a gauge change
  does not alter them). A point is carvable with >= 2 contradicting groups, two contradicting views >= 15 deg
  apart (group labels alone could be 2 deg apart), and more contradicting than supporting groups. A face goes
  only when all its corners and its centre are carvable.
- The view check is a heuristic rejection gate: it rejects frames of another phase, but it cannot prove a view
  is right.
- No island removal. Judged against the support-clipped product: removing > 60 % of it, or falling under the
  support guard, is refused with a warning, and the support-clipped product stays (never the unclipped mesh).
  Texture untouched (the same OBJ filtering as the honest-surface clip).
- Route config `silhouette_carve`: `{}` (default) | overrides | `None` (off).

**Measured** (saved runs re-converted, no GPU):

| | before | after |
|---|---|---|
| Real slice: carved | | 36.6 % of the product (130/131 views, 9 groups) |
| Real slice: extents | 124x126x102 mm | 93x120x103 mm |
| Real slice held-out (carve with 16-frame blocks A, judge on blocks B, support-only baseline mesh): surface contradicted by >= 3 held-out views | 52.4 % | 32.2 % |
| Real slice held-out: mask coverage median | 97.7 % | 97.3 % |
| Real slice held-out: area | 475 cm2 | 337 cm2 |
| Synthetic GT (same refinement output): carved | | 0.08 % of the product |
| Synthetic GT: product median / p90 / > 5 mm | 2.33 / 5.06 mm / 10.6 % | 2.33 / 5.06 mm / 10.5 % |
| Synthetic GT: coverage | 83.7 % | 83.7 % |

The full recording is skipped: its registration is inconsistent. Blocks see other angles than the carving
views, so the held-out number understates what all views remove. Render: %TEMP%\sf-depth\paired\r_on_carved_render.png.

**What still looks black is missing texture, not geometry.** Upstream texturing forward-splats each keyframe
object pixel into one texel of a 512x512 atlas, with no fill. Unhit texels stay exactly (0,0,0):
- slice (17 keyframes): 67.7 % of the product surface samples hit texels that are exactly (0,0,0) (15 % of the
  atlas written);
- full recording (124 keyframes): 27.4 % unwritten.

86 % of the unwritten slice surface was seen with matching depth by some tracked view (53 % by a keyframe).
Next: fill the texture (more views and/or in-chart filling or the SDF's colour field).
