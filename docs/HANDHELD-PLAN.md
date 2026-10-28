# ScanForge Handheld Scan — final design (after research + 3 Astra rounds)

Next stage of ScanForge: **scan an object while moving the phone, the object in your hand, or
both at once, in an ordinary cluttered scene** (see §0).
Baseline: the user's ChatGPT conversation "Explain 3D Scanning Methods" (segment the object,
track its rotation over time, accumulate confident points into a hypothetical model, keep every
observation, resolve conflicts, let a second model correct it). History: `HANDHELD-PLAN-draft-r0`
→ `-r1` (Astra: REWORK, 17 points) → `-r2` (REWORK, 16 points) → this (ACCEPT WITH CHANGES,
9 points + cuts, all applied). Evidence: `HANDHELD-RESEARCH.md`. Personal non-commercial
project, so non-commercial research code is allowed.

## 0. Requirement update (user, 2026-10-28)
> "I should be able to move the camera around and move the object around in my hand, other
> objects in the background and foreground should not interrupt this because segmentation
> should correctly identify what data corresponds to the object I want to scan."

What this changes (applied throughout this document):
- **Free motion.** The phone stand is optional. Camera motion, object motion, or both are one
  case: the PC estimates the object's pose relative to the camera (T_CO) per frame, which is
  the same whichever of the two moved. Setting the object down and picking it up again within
  one recording is allowed.
- **Grip changes inside one recording are in scope for Phase 1** (they were deferred to
  Phase 2). With global, object-masked pose estimation there is no motion model that a regrip
  could break; the risk is only occlusion. A recording whose frames don't all connect is kept
  as separate components, never forced together. This reverses an earlier deferral, so E1
  tests it explicitly (§6).
- **Clutter.** Other objects behind or in front of the target are expected. Segmentation must
  keep the *identity* of the tapped object across the whole recording (similar-looking
  distractors, short exits from the frame, objects passing in front), so §5 adds identity
  tracking and a geometric second pass.
- **Background no longer helps.** In static scans the background helps place the cameras.
  Here the object moves relative to the background, so poses come from object pixels only;
  the object must carry enough texture or shape.

## 1. What changed from the original idea, and why
| Original idea | Design | Why |
|---|---|---|
| 3 cameras + LiDAR | one RGB-D stream (LiDAR or TrueDepth) | iPhone APIs give one RGB + one depth stream; sensor chosen by measurement (E0) |
| track how each point moves | one rigid pose T_CO per frame | the object is rigid; per-point motion is unobservable noise |
| live model = the result | phone records + guides; PC re-estimates all poses and fuses | lets later evidence correct earlier frames (pose graph / loop closure) |
| median of repeated points | joint pose + surface optimisation, robust fusion | median can't fix pose error or tell same-point from nearby-point |
| keep every point | keep the whole recording (RGB, depth, calibration) | corrected poses can re-fuse the original data |
| segment object vs not | four labels: object / occluder / uncertain / background | the hand moves *with* the object, so leaked hand pixels become fake geometry |
| second model corrects the model | consistency checker first; inferred geometry in a separate layer | a plausible guess must never pass as a measurement |

## 1a. Target device: iPhone 16 Pro Max (A18 Pro)
- **Rear LiDAR:** same sparse dToF generation as the 15 Pro (reportedly ~111 emitter dots,
  ML-densified; unverified for the 16 Pro). Expect smooth, blurred depth on 5–30 cm objects, so
  it is a scale/consistency signal, not fine geometry. ARKit `sceneDepth` is commonly
  256×192 at 60 Hz; the actual AVFoundation formats are enumerated by the E0 probe.
- **Rear main camera (48 MP, 24 mm):** minimum focus is roughly 20 cm (iOS switches to the
  ultra-wide for macro). The capture locks the main camera and disables auto macro
  switching, because depth is registered to the main camera. Working distance 25–40 cm; E0
  measures the real close-focus limit, and its 20 cm test point is expected to fail focus.
- **Ultra-wide (48 MP, macro):** not used in Phase 1 (no paired depth). Possible later
  texture-only source.
- **Front TrueDepth:** structured light designed for faces at about 25–50 cm. Tested in E0 as
  the selfie-mode candidate. Its RGB is weaker than the main camera, so texture quality is
  part of the comparison.
- **A18 Pro:** the EdgeTAM figure (16 FPS, iPhone 15 Pro Max) is a lower bound for Phase 2;
  still benchmark the full sustained pipeline including thermals.
- **Storage/upload:** a 60 s recording (HEVC 4K + LiDAR depth) is a few hundred MB, so
  storage is not a limit on a Pro Max. Upload over Tailscale on home Wi-Fi is about 1 min;
  the job page shows the measured rate.

## 2. Supported envelope (Phase 1)
Rigid, matte, textured, not strongly symmetric, 5–30 cm; broad diffuse light; ≤60 s.
Phone handheld or on a stand; object handheld, turned, regripped, or set down; slow motion of
either. Cluttered background and foreground are fine. Out of scope: an identical copy of the
target in view at the same time, and the target being completely hidden or out of frame for
more than a few seconds (tracking then restarts as a new component). Low-texture / symmetric / glossy /
transparent / deformable / thin objects are warned about (not claimed to be reliably
auto-detected), with advice: show an asymmetric feature, add removable texture or markers, or
use the static Object Capture / web flows.

## 3. Architecture
- **Phone:** dependable recorder + limited capture feedback.
- **PC:** reconstruction with a separate `handheld` stage list (§7).
- **Frames:** object O (virtual static object), camera C, device/world W (display, IMU). The
  PC estimates T_CO per frame. ARKit/CoreMotion are never object pose or scale sources.
  Because only T_CO matters, "camera moved", "object moved" and "both moved" need no separate
  handling. Device motion (CoreMotion, optionally ARKit camera poses) is recorded and may later
  serve as a *prior* for live tracking (Phase 2), never as evidence of object pose.

### Method roles
| Method | Role | When |
|---|---|---|
| Object-masked COLMAP (similarity SfM) | default pose back-end + photogrammetric surface | Phase 0 first, Phase 1 |
| BundleSDF (RGB-D tracking + neural SDF, metric) | contender after a 1-day bring-up; its SDF surface evaluated alongside | Phase 0 |
| MASt3R-SLAM / VGGT / MapAnything | initialisation / recovery | only after a documented failure of the above |
| FoundationPose | relocalisation, registering grip-change segments | Phase 2 |
| 2DGS / PGSR | surface refinement with fixed validated poses | Phase 3 |

### Back-end contracts
- **Input adapter** (bundle → back-end): an RGB frame is paired with the nearest depth sample
  within ±½ depth-frame interval, else marked "no depth" (never interpolated); depth
  convention fixed to z-depth in metres in the RGB camera after registration via the bundle's
  extrinsics (disparity / radial range converted explicitly); invalid depth = 0 + validity
  mask; masks passed as {object, occluder, uncertain}. Back-end specifics: COLMAP gets
  pose masks for feature extraction; BundleSDF gets the object mask and an explicit
  occluder mask for tracking *and* SDF refinement (its `run_custom.py` passes
  `occ_mask=None`, so this must be wired and verified). Tested end-to-end with a synthetic
  moving target through decoder + adapter.
- **Output** (`poses/<backend>/`): frame IDs, T_CO (4×4), units, `scale_status`
  (metric / similarity / unknown), component IDs, per-frame validity + diagnostics, the
  intrinsics used, backend name/version/config hash, optional geometry + units. Adapter test:
  the same object points reproject identically through the native output and the exported
  COLMAP model.

## 4. Hand and occluder exclusion (enforced at every stage)
"Occluder" means anything between the camera and the target: hands, and any other object in the
foreground. Other objects behind the target are `background`. Pixels where an occluder covers
the target are unobserved, never empty space.
- **Conflict rules:** pixels claimed by both object and occluder, contact bands, and
  segmenter disagreement become `uncertain`. Uncertain pixels never count as geometry or
  texture evidence.
- **Pose mask** = eroded object. Features whose descriptor support touches a non-object pixel
  are rejected.
- **Surface validity mask** = object minus uncertain, transformed with each image. Original
  RGB is always kept; pixels are excluded by masks, never painted over.
- **Dense (conservative baseline):** stock COLMAP PatchMatch on the original images, then:
  - fusion with validity masks;
  - rejection of depths within k px of an occluder/uncertain boundary;
  - a source-view support check (fused points must project onto valid pixels).

  This accepts reduced completeness near the fingers. OpenMVS DensifyPointCloud masks are
  tested as an alternative.
- **Texture:** OpenMVS 2.4 `TextureMesh` with `<image>.mask.png` + `--ignore-mask-label`,
  tested on the installed binary. Faces with no valid view stay untextured. RefineMesh stays
  off until it passes the hand-proxy test.
- **Leakage metrics:**
  - occluder area labelled object, reported next to retained object area (not IoU alone);
  - fake geometry = reconstructed surface area within d mm of the hand proxy (synthetic data).

  Reviewed masks are called *reference annotations*, not ground truth.

## 5. Segmentation bootstrapping (PC)
SAM 2.1's video predictor takes spatial prompts, not text:
1. Grounding DINO proposes boxes for the object prompt and for "hand" on the first frames.
   The phone tap gives the object seed.
2. In the review UI, separate object and hand clicks are the dependable fallback.
3. Two independent tracks (object, occluder) are propagated **before** pose estimation.
4. If no hand seed is found, the job continues with a warning and a wider uncertain band
   around the object boundary.

Initial frame selection uses time, sharpness and ROI overlap only. Pose-based baseline
selection comes after the first registration.

### 5a. Keeping the target's identity in clutter
- **Seed:** the tap on the phone (frame ID + pixel) is stored in the recording and is the
  object prompt; a typed or spoken name is optional extra evidence.
- **Pass 1 — tracking:** SAM 2.1 video propagation from the seed, run forwards and backwards.
  Each frame's target mask is checked against an appearance memory of the target from
  confident frames (embedding similarity) and its depth against the previous frames. A frame
  that fails is marked `uncertain`, not guessed.
- **Re-acquisition:** after the target leaves the frame or is fully hidden, Grounding DINO
  candidates (with the prompt, if any) are matched to the appearance memory; a match below the
  threshold leaves the frames unassigned and starts a new component instead of risking a swap
  with a similar object.
- **Pass 2 — geometric check (after the first poses):** a coarse model of the target is
  rendered into every frame. Mask pixels far outside the rendered silhouette are leaks from
  another object; pixels inside the silhouette that aren't target (or whose sensor depth is in
  front of the model) are occluded. Masks are corrected, then poses and dense reconstruction
  run again on the corrected masks. This finds hands *and* any foreground object without
  having to name them.
- **Metrics:** identity switches (frames where the mask sits on the wrong object), distractor
  leakage (other-object pixels labelled target), and occluder leakage, each reported separately.

## 6. Phase 0 — experiments (probe app + PC scripts)
- **Probe app** (CI build + sideload, minimal UI):
  - capability report and format picker;
  - record + status;
  - exportable diagnostic bundle: device, iOS, build, formats, actual rates, dropped samples,
    sync stats, thermal state;
  - recovery of interrupted writes.
- **E0 sensors.** Combos compared:
  - rear AVFoundation LiDAR;
  - rear ARKit `sceneDepth` + confidence;
  - front TrueDepth;
  - unfiltered depth as the baseline (temporal smoothing is wrong for a rotating object).

  Repeatable setup: a flat target plus two objects at 20/30/40/50 cm, at 0° and 45°. Measured:
  bias, noise, valid-depth coverage, edge bleeding, RGB sharpness, minimum focus distance,
  sync, motion artefacts and thermals. Relative-accuracy depth is never an automatic metric
  anchor. → Shortlist of at most 2 combos.
- **Synthetic generator:** Blender handheld sequences:
  - rotating object with a rigidly attached hand proxy in a conspicuous colour;
  - independently moving camera and object (both, either), including a regrip and a set-down;
  - cluttered background, a similar-looking distractor object, and an object passing in front;
  - fixed lights;
  - rendered depth with iPhone-like noise and smoothing.

  It provides full-surface ground truth, true poses and contamination ground truth.
- **E1 poses:** evaluation frames frozen before any back-end runs.
  - **Synthetic:** pose error after one similarity alignment, fixed on designated
    calibration frames.
  - **Real:** an object-mounted ArUco board, masked out of all reconstruction inputs, gives an
    independent pose. It is aligned once on calibration frames, and frames where the marker
    is poorly visible are excluded, with a minimum share of frames required to have a valid
    reference.
  - **Loop consistency:** reported before and after optimisation and named as such, not
    "accuracy".
  - **Clips:** 2 supported objects × 3 repeats, each covering: phone still / object turned;
    phone moved / object still; both moving; one regrip; a cluttered table with a
    similar-looking distractor and a hand or object passing in front. Low-texture and
    symmetric clips test that the system rejects them.
  - **Runs:** masked COLMAP, then BundleSDF if its bring-up succeeds.
- **BundleSDF bring-up (1-day timebox):**
  - Environment: WSL2/Docker. Blackwell (sm_120) needs a rebuilt CUDA ≥12.8 / Torch / Kaolin
    stack.
  - Steps: GPU access → extensions → headless sample → reconstruction + refinement under
    16 GB → pin the working environment.
  - If it doesn't work in the day: record "not evaluated — environment blocked".
- **E2 masks:** automatic masks (§5, §5a) vs reference annotations, scored on occluder and
  distractor leakage, identity switches and retained area, with and without the pass-2
  geometric check.
- **E3 scale:**
  - Calibrate depth bias per selected device/format/distance band against calipered
    references. The printed part is measured, so its manufacturing error is kept separate.
  - The similarity branch is fitted on calibration frames and evaluated on withheld
    dimensions.
- **Gates.** Thresholds are frozen after the first synthetic run and before the held-out
  evaluation. "Neither back-end passed" is a valid result.
  - Synthetic: median rotation ≤1°, translation ≤1 mm; F-score@1 mm ≥90 %; hand-proxy fake
    surface ≤0.5 % of object area.
  - Real: ≥90 % of evaluation frames registered in one component; reference-pose
    disagreement ≤1° / ≤2 mm median; caliper dimensions within 1 %, or ship "unscaled".
  - Clutter: no identity switch in any evaluation clip; distractor leakage ≤0.5 % of target
    area; regrip clips stay in one component.
  - Processing-time target for a 60 s capture set here (provisionally ≤30 min).

## 7. Phase 1 — first usable handheld scan
### Phone
- Sensor/API from Phase 0, one capture API per recording. Focus, exposure and WB locked after
  a 2 s settle; stabilisation off.
- **Project model:** `ScanProject` gains, with backward-compatible decoding:
  - `captureMode` (`objectCapture` / `handheld`);
  - bundle location and state;
  - upload IDs and PC job ID.

  The library shows "Handheld — processed on your PC". The detail view offers Send to PC,
  upload progress, and Open PC result (persisted).
- **Flow and copy:**
  1. "Use soft, even light. Hold the phone, or put it on a stand, about 30 cm from the object."
  2. "Tap the object you want to scan." (Stored as the identity seed; also seeds a
     `VNTrackObjectRequest` ROI tracker for feedback.)
  3. Audible 3-2-1, then "Hold it upright and still" for 2 s.
  4. "Move the phone, the object, or both, slowly, until every side has been seen. You can
     change your grip or put it down; keep it in view." (≤60 s)
  5. Completion screen: **Send to PC**, **Keep for later**, **Retake**.
- **Feedback** (limited, and the UI says so):
  - ROI in frame;
  - ROI blur or too fast (sharpness + flow, never "degrees turned");
  - distance from depth in the ROI.

  Rear-camera mode uses spoken and beep cues. When the target is lost, recording continues
  with a cue; after 5 s lost it stops cleanly.
- **Failure states:**
  - **Interruption:** the bundle is closed at the last checkpoint and can be submitted as a
    partial recording or retaken. Continuing creates a new recording.
  - **Low storage:** checked before start (recording + packaging space).
  - **Thermal "serious":** stop and keep the data.
- **Bundle v1:**
  - **Container:** versioned, chunked, checksummed.
  - **Frames:** stable frame IDs; RGB PTS and depth timestamps with their clock domain;
    dropped/missing flags.
  - **RGB:** independently decodable HEVC segments (about 5 s each, lossy and labelled as
    such). Atomic manifest checkpoints mean at most the current segment is lost, and a
    recovery scan runs on relaunch.
  - **Depth:** native precision (no Float16 conversion) in zstd chunks, with units,
    type, accuracy, dimensions, invalid encoding, and confidence if the API provides it.
  - **Calibration:** intrinsics with reference dimensions, distortion LUTs, rectification
    state, RGB↔depth extrinsics, orientation and mirroring.
  - **Per frame:** CoreMotion attitude, exposure/ISO/focus.
  - **Size:** computed per format at start (LiDAR 256×192 Float32 30 fps ≈ 5.9 MB/s raw,
    before compression).
  - **Tests:** round trip, mirroring, dropped depth, timestamp gaps.
- **Upload:**
  - The complete bounded recording, through the existing resumable endpoints, with bundle
    validation before enqueueing.
  - Job and file IDs are persisted so the upload resumes after relaunch.
  - Foreground only.
  - The phone keeps the archive until the user deletes it.

### PC (`handheld` stage list; job creation, stage reporting, retries and result schema extended together)
| # | Stage | What | Edits invalidate |
|---|---|---|---|
| 1 | ingest | verify + decode bundle; frame budget (provisional: ≤300 frames at ≤1920 px for masks/poses, ≤120 views for dense); full recording kept for later selection; decoded-storage limit | all |
| 2 | masks | §5 tracks → labels | — |
| 3 | review | object/hand correction + propagation | poses onward |
| 4 | poses | back-end per contract; components kept | onward |
| 4b | identity + occlusion check | §5a pass 2: render coarse model, correct masks, re-run poses | onward |
| 5 | scale | §8 | exports + reports |
| 6 | orient | up from the registered upright keyframe; manual correction | exports |
| 7 | dense | §4 baseline | onward |
| 8 | mesh/texture | §4; Poisson fallback disabled | onward |
| 9 | evidence | per-face labels (§9) | exports |
| 10 | export | §9 | — |

## 8. Scale semantics
Three fields are reported separately:
- **`scale_source`:** `metric_depth` / `similarity_fit` / `manual` / `none`.
- **`scale_status`:** `metric` / `unscaled`.
- **`validation_status`:** `calibrated` (inherits E0/E3 calibration for this
  device/format/distance band) / `consistency_only` (withheld depth agrees but no calibration
  exists) / `manual_single_length` / `none`.

Automatic `metric` requires `calibrated`. Withheld-frame depth agreement is reported as a
consistency check, never as accuracy. With manual scale, the report says so explicitly: one
measured length doesn't validate the whole surface. Any scale change updates the mesh hashes,
dimensions and reports together.

## 9. Evidence, viewer and export
- **Face labels:**
  - *observed*: ≥3 supporting valid views, of which ≥2 within 60° of the normal, and low
    residual;
  - *weak*: some support;
  - *inferred*: no support, or algorithmically filled.

  Thresholds are versioned in the report. Support is evidence, not a metrology claim. The
  labels sit in a sidecar tied to the mesh hash and as PLY face attributes. STL is geometry
  only, with the report alongside.
- **Viewer** (web, plus Open PC result in the app):
  - normal GLB, with an **evidence-coloured GLB** toggle;
  - scale status badge;
  - "Missing surfaces: covered by fingers or never shown" explanation;
  - component picker when registration split.

  Handheld results skip viewer decimation initially (or the evidence is regenerated for the
  derived mesh). Real-size AR only appears for metric results.
- **Default export:** measured mesh with open holes. Closed meshes are deferred to Phase 3.

## 10. Testing for release
- One real-device capture-to-viewer test.
- Interrupted recording and interrupted-upload recovery.
- Mask edits invalidate poses onward.
- Corrupt or missing bundle data is rejected with a clear error.
- Unscaled and manual-scale exports are correct.
- Synthetic handheld regression in CI-able form (server tests).
- Regression smoke test that existing static photo / video / native scans are unchanged.

## 11. Roadmap (not prerequisites for Phase 1)
- **Phase 2 (live guidance):**
  - EdgeTAM Core ML segmentation (asynchronous, mask age shown);
  - masked-depth ICP preview (frozen on loss);
  - heuristic coverage direction map and "show this side" prompts;
  - joining *separate recordings* or components that didn't connect (FoundationPose plus
    geometric checks, else kept separate); grip changes inside one recording are Phase 1;
  - TrueDepth selfie mode if E0 supports it;
  - sustained on-phone benchmark.
- **Phase 3 (the "second model"):**
  - immutable recording → revisable estimate → inferred layer;
  - consistency checker on a validation split that reports ambiguity between pose, mask and
    depth faults and proposes fixes or rescans;
  - acceptance judged on an untouched test split or a rescan; completion must not degrade
    observed regions, and hidden geometry stays hypothetical;
  - learned completion (TRELLIS.2 if it fits 16 GB) and closed meshes;
  - static-pass merge (scale sheet + base);
  - 2DGS/PGSR refinement;
  - volumetric unknown-space coverage;
  - MASt3R-SLAM / VGGT / MapAnything adapters if failures justify them.

## 12. Build order
1. Probe app + E0.
2. Blender handheld generator.
3. Masked-COLMAP E1/E2/E3 scripts.
4. BundleSDF bring-up (timebox), then E1.
5. Freeze sensor, back-end and gates.
6. Phase 1: phone mode + bundle v1, PC `handheld` route, evidence viewer, release tests.
7. Phase 2, then Phase 3.
