# ScanForge Handheld Scan — final design (after research + 3 Astra rounds)

Next stage of ScanForge: **scan an object while moving the phone, the object in your hand, or
both at once, in an ordinary cluttered scene** (see §0).
Baseline: the user's ChatGPT conversation "Explain 3D Scanning Methods" (segment the object,
track its rotation over time, accumulate confident points into a hypothetical model, keep every
observation, resolve conflicts, let a second model correct it). History: [draft r0](archive/plan-history/HANDHELD-PLAN-draft-r0.md)
→ [r1](archive/plan-history/HANDHELD-PLAN-r1.md) (Astra: REWORK, 17 points) → [r2](archive/plan-history/HANDHELD-PLAN-r2.md) (REWORK, 16 points) → this (ACCEPT WITH CHANGES,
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
  Phase 2). Global, object-masked pose estimation has no motion model that a regrip could
  break, but a regrip or set-down can still break *observability*:
  - shared features can disappear;
  - the new contact adds hand features;
  - a new surface (or only a symmetric patch) comes into view;
  - camera and object moving together give no new baseline;
  - at a set-down, table texture next to the mask is briefly consistent with the object.

  So connections across such an event must be geometrically verified, with enough
  observable overlap (§7 stage 4). Unverified connections are rejected rather than left to
  bundle adjustment. A recording whose frames don't connect is kept as separate components,
  never forced together. Separate components are the safe fallback, not success: E1 gates
  connectable regrips on staying in one correct component (§6).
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
more than a few seconds. Losing the target ends its tracklet. Identity then needs a confirmed
re-acquisition or another tap; time out of frame never assigns identity. Geometric verification
then decides component membership (§5a). Low-texture / symmetric / glossy /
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
- **Pose mask** = eroded object. Features whose descriptor support (scaled with the feature's
  own scale) touches a non-object pixel are rejected.
- **Resampling:** label maps are resampled categorically (nearest, never through JPEG), with
  the exact geometric transform of their image. Unseen, invalidly remapped and occluded
  pixels are unavailable evidence, never free space.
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

Masks are tracked on the dense tracking frames (§5a). Initial pose-keyframe selection uses
time, sharpness and ROI overlap only. Pose-based baseline selection comes after the first
registration.

### 5a. Keeping the target's identity in clutter
(Revised after Astra round 4 and a research round, see `HANDHELD-RESEARCH.md`.)
Identity and registration are separate questions. A frame can show the right object and
still not register, or register cleanly onto the wrong object. Each frame therefore carries:
- **pixel labels** (§4);
- **`identity_status`**: `tracking` / `uncertain` / `lost` / `reacquire_pending` /
  `needs_review`;
- a **`tracklet_id`** (one unbroken run of confirmed identity);
- after stage 4, a **`pose_component_id`**.

Only `tracking` frames feed poses, geometry or the appearance memory. A frame whose identity
fails is excluded from reconstruction, even if its mask looks plausible.
- **Seed:** the tap on the phone is stored in the recording as an exact frame ID + pixel (the
  recording is already running when the user taps). It is the object prompt and the immutable
  seed exemplar. A typed or spoken name is optional extra evidence.
- **Tracking cadence:** masks are tracked on a dense, low-resolution frame sequence, with
  extra frames kept around occlusions and re-acquisitions. Pose keyframes are chosen from
  these frames afterwards (§7).
- **Pass 1 — tracking:**
  - SAM 2.1 video propagation of two objects, target and hand.
  - Identity evidence, none of it sufficient alone:
    - immutable seed exemplars, plus a viewpoint-diverse gallery that is updated cautiously
      (only from `tracking` frames);
    - masked patch-feature similarity, local feature correspondences and colour, each scored
      as a margin over a negative bank of competing objects;
    - a minimum visible area;
    - depth plausibility (distribution and time-dependent motion bounds). Depth is a veto,
      not proof; missing depth counts as no evidence.
  - Two thresholds: accept ≥ τ_hi, reject < τ_lo. Anything in between is `uncertain`.
  - **Memory policy:** only `tracking` predictions enter the committed tracker memory.
    Rejected, uncertain and pending predictions stay out of it, including cached outputs
    that are reused later.
    - When a frame fails, the committed session ends at the last `tracking` frame.
    - Candidates are tested in isolated temporary sessions.
    - A new committed session starts from the confirmed frame: the seed, a confirmed
      re-acquisition, or a review click.
    - Processing moves forward past a rejected interval; it is never replayed.
  - Bidirectional checking means overlapping propagation between trusted anchors in separate
    sessions. Disagreement becomes `uncertain`; agreement only corroborates.
- **Re-acquisition** (after the target leaves the frame or is fully hidden):
  - Proposals come from Grounding DINO with the prompt (when there is one) and,
    independently of any name, from class-agnostic SAM proposals (a grid of point prompts).
    Candidate recall is measured separately from identity acceptance.
  - Local correspondences: SIFT matches restricted to masked interiors (scale-aware
    support), verified by RANSAC on the fundamental matrix (never a homography for a
    non-planar object), with a minimum number of spatially spread inliers. Too few matches
    means insufficient evidence, not a different object.
  - A candidate is confirmed only if it clears the absolute threshold, beats the runner-up
    by a margin, and stays consistent over several frames.
  - Until confirmed, a candidate contributes nothing.
  - A confirmed target starts a new tracklet, which may become a separate pose component.
  - An unconfirmed candidate leaves the frames unassigned. If the disappearance was
    ambiguous, the job asks for another tap in the review (`needs_review`) instead of
    guessing.
- **Pass 2 — geometric check (stage 4b, after the first poses):**
  - **Scale:** a provisional depth-to-model scale is fitted per component, with its
    uncertainty, for internal use only. It is not the export scale (§8). If scale is not
    observable, the metric depth checks are skipped and the report says so.
  - **Coarse model:** built per component with a weighted TSDF, using only `tracking`
    frames, validated poses, valid depth and eroded target interiors. It never carves
    through occluder, uncertain or invalid pixels. It needs support from distinct
    viewpoints, keeps per-frame provenance, and leaves unseen space as unknown.
  - **Hold-out:** each frame is checked against a model built *without* its own temporal
    block, so a frame cannot validate its own contamination.
  - **Classes:** pixels are classed as *supported* / *contradicted* / *unknown*, with
    tolerances from the combined depth, pose, scale, timing and voxel uncertainty:
    - **Leak** (distractor or table): outside the dilated rendered silhouette *and*
      positively contradicted. The pixel's back-projected depth point lies in space that
      other trusted views observed as free. It is relabelled background.
    - **Occluder:** inside the silhouette, with sensor depth in front of the model by more
      than the tolerance, and the pixel either not target-like or on the occluder track.
      Otherwise it is `uncertain`.
    - **Unknown** (anything else, including outside the silhouette near the model, beyond
      the model's bounds without free-space evidence, or where nothing renders): the pass-1
      decision stands. An unseen underside or protrusion is never removed for being absent
      from an incomplete model.
  - **Never grown:** masks are never expanded to fill the rendered silhouette.
  - **Regrips:** voxels supported in only one grip segment but seen as free space in
    another are flagged. This catches a hand that stayed rigidly attached during a grip.
  - **Pass 1 is kept**, per mask and pose revision. Pass 2 runs one correction + pose
    re-estimation cycle, with an executable acceptance rule:
    - **Score**, on one fixed evaluation set *E* used for both passes:
      - *E* is the pixels of withheld frames that pass 1 *or* pass 2 labels as target and
        where the hold-out model renders with valid depth.
      - Each pixel's geometric verdict is *agree* or *contradict* (tolerance as above).
        Unknown pixels are left out of *E* for both passes.
      - `score(pass)` = share of *E* where "labelled target" equals "agree". A pass cannot
        raise its score by deleting pixels, because the denominator does not change.
      - Silhouette consistency (IoU of the target mask with the dilated hold-out silhouette
        on withheld frames) is a floor: it may not drop by more than a configured δ.
      - Improvement means `score(pass 2) ≥ score(pass 1) + ε` (configured).
    - **Evaluable support:** at least a configured share of `tracking` frames and pixels.
      With less, pass 2 is skipped and reported as "insufficient evidence".
    - **Floors:** retained-area proxy (pass-2 vs pass-1 object area outside leak regions),
      registration coverage, and connectivity (no extra components, the largest
      component's share is not reduced).
    - Pass 2 is accepted only if the score improves and every floor holds; otherwise it
      rolls back to pass 1.
    - TSDF-based corrections are skipped when scale or depth support can't give a usable
      model.
    - Each hold-out fold fits its provisional scale without the held-out block, and leaves
      a guard interval around it.
  - **Review:** large changes per frame are logged with provenance and can send the job to
    review.
  - This finds hands *and* any foreground object without having to name them, but it is a
    conservative gate, not a segmenter (no published system does exactly this).
- **Metrics:**
  - identity switches (frames where the mask sits on the wrong object);
  - wrong joins;
  - distractor leakage (other-object pixels labelled target);
  - occluder leakage;
  - retained target area and re-acquisition delay;
  - frames where the target is absent, scored explicitly (leakage per visible target area
    is undefined there).

  Each is reported separately. Abstaining everywhere is a failure, not a pass.
- **Diagnostics:** every identity event (candidate scores, runner-up margin, memory changes,
  rejection reason, pose connections across it, pass-2 changes) is logged per event.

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
  - transition cases: release and re-contact, support contact, the distinctive feature
    covered, a newly revealed underside, a distractor at the same depth, a foreground crossing,
    exit and re-entry, locally symmetric views, and camera + object moving together (nearly
    constant T_CO);
  - each scenario labelled *connectable* or *deliberately ambiguous/unobservable*;
  - fixed lights;
  - rendered depth with iPhone-like noise and smoothing.

  It provides full-surface ground truth, true poses and contamination ground truth. Scenes
  are split into a **development** set and an untouched **evaluation** set that differ in
  object, material, distractor, motion and lighting.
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
    symmetric clips test that the system rejects them. (Real clips are smoke tests, not broad
    evidence of clutter robustness.)
  - **Configurations:** oracle masks, automatic pass 1, pass 2. This separates
    pose-observability failures from segmentation failures.
  - **Transitions:** one alignment fixed on *pre-event* calibration frames (never realigned
    per grip segment). Reported:
    - transition-window registration coverage;
    - retained visible target area;
    - re-acquisition delay;
    - wrong joins;
    - pose-error tails and post-event pose error, not only clip-wide medians.

    Connectable scenarios must stay in one correct component. Ambiguous ones must abstain or
    split without a wrong join.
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
- **Gates.** "Neither back-end passed" is a valid result. Thresholds are frozen in this order:
  1. Gate thresholds are frozen after the first synthetic development run and before the
     held-out evaluation.
  2. Identity thresholds (τ_hi, τ_lo, margin, memory-update rule) are calibrated jointly
     against false acceptance *and* retention / re-acquisition on the synthetic development
     set only, then frozen and versioned.
  3. Those identity thresholds are evaluated once on the synthetic evaluation set, then on
     real development recordings.
  4. Re-tuning on real data creates a new configuration version, which needs a new untouched
     real test set.

  Marker (ArUco) pixels are kept out of identity features as well as reconstruction inputs.
  - Synthetic: median rotation ≤1°, translation ≤1 mm; F-score@1 mm ≥90 %; hand-proxy fake
    surface ≤0.5 % of object area.
  - Real: ≥90 % of evaluation frames registered in one component; reference-pose
    disagreement ≤1° / ≤2 mm median; caliper dimensions within 1 %, or ship "unscaled".
  - Clutter: no identity switch and no wrong join in any evaluation clip; distractor leakage
    ≤0.5 % of target area; connectable regrip clips stay in one correct component; retained
    target area and transition-window registration coverage above floors frozen with the
    gates (so rejecting everything fails).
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
  2. "Tap the object you want to scan." Recording is already running at this step, so the
     tapped frame exists in the bundle. It is stored as the identity seed (exact frame ID +
     pixel). It also seeds a `VNTrackObjectRequest` ROI tracker for feedback; the tracker's
     start box comes from a foreground-instance mask at the tap, else a depth-sized box.
     That feedback is approximate.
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
  - **Container:** versioned, chunked, checksummed: every committed payload and the critical
    metadata (frames, motion, calibration). An interrupted recording is the committed prefix:
    the frames, chunks and segments listed by the last manifest checkpoint, seed included.
  - **Frames:** stable frame IDs; RGB PTS and depth timestamps with their clock domain;
    dropped/missing flags.
  - **RGB:** independently decodable HEVC segments (about 5 s each, lossy and labelled as
    such). Atomic manifest checkpoints mean at most the current segment is lost, and a
    recovery scan runs on relaunch.
  - **Depth:** native precision (no Float16 conversion) in raw-DEFLATE chunks (§13), with units,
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
| 1 | ingest | verify + decode bundle. Frame budgets (provisional, reported separately): dense low-res tracking frames (≤900 at ≤1024 px); ≤300 pose keyframes at ≤1920 px; ≤120 dense views, chosen by pose baseline after stage 4. Every frame resampled to one common calibrated camera. Full recording kept for later selection; decoded-storage limit | all |
| 2 | masks | §5/§5a pass 1 → labels + per-frame identity status | — |
| 3 | review | approve a mask revision, or correct it: object/hand clicks, reject candidate, exclude interval, new seed; corrections re-propagate | masks onward |
| 4 | poses | back-end per contract on `tracking` frames; connections across regrip / set-down events geometrically verified, else split; components kept | onward |
| 4b | identity + occlusion check | §5a pass 2: provisional scale, hold-out coarse model, supported/contradicted/unknown, one correction + pose re-run, accept or roll back; may send the job back to review | onward |
| 5 | scale | §8 | evidence + exports + reports |
| 6 | orient | up from the registered upright frames; manual correction (requested when the chosen component has no upright evidence) | exports |
| 7 | dense | §4 baseline | onward |
| 8 | mesh/texture | §4; Poisson fallback disabled | onward |
| 9 | evidence | per-face labels (§9) | exports |
| 10 | export | §9 | — |

Stage outputs are published atomically with a provenance record: input hashes, config/model
revisions and output hashes. A retry restarts from its declared inputs, and pass-1 masks and
poses stay immutable next to the pass-2 candidates. Component selection refers to a pose
revision, not just a component number. Edits are rejected while the job is running.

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

## 13. Deviations recorded during implementation
- **Depth compression: raw DEFLATE, not zstd.** Apple's Compression framework has no zstd,
  and a third-party library is avoided. DEFLATE stays lossless and native precision.
- **§0 / §5a revised before building** (Astra round 4, REWORK; research notes in
  `HANDHELD-RESEARCH.md`):
  - identity status is separated from pose components;
  - tracker memory policy;
  - pass 2 uses supported / contradicted / unknown with a hold-out coarse model, provisional
    scale and rollback;
  - regrip observability;
  - transition-specific E1 and dev/eval threshold splits;
  - separate tracking / pose / dense frame budgets;
  - stage provenance.
- Implementation interfaces are pinned in `HANDHELD-IMPL.md`.
- **Labels** (`labels.py`):
  - Reference annotations may use id 255 ("not scored") for pixels a reviewer left
    undecided. Synthetic ground truth never uses it.
  - Widening the uncertain band and masking a region (e.g. the ArUco board) keep occluder
    pixels as `occluder`. Both labels are excluded anyway, and `occluder` keeps the "something
    is in front" information for stage 4b.
  - The no-hand-seed band is two-sided: object pixels near the boundary and background
    pixels next to the object.
  - The contact band is the pixels within the band width of both object and occluder.
  - An identity switch is when the largest non-target instance (hand, distractor, passing
    occluder or table) holds more target-labelled pixels than the target and at least half
    of them. A drift onto plain background counts as other leakage.
- **Pose contract** (`poses/contract.py`, `metrics.py`):
  - The COLMAP image id is the frame id + 1.
  - A frame registered in several COLMAP models goes to the largest model; the others are
    listed in its diagnostics.
  - The importer requires one identical PINHOLE camera (intrinsics fixed in COLMAP).
  - The E1 translation error is that of T_CO (object origin in the camera). Camera-centre
    error is reported as well.
  - Alignment uses Umeyama on camera centres, with a rotation-averaging fallback when the
    centres are collinear. Calibration and evaluation frames must not overlap.
  - Loop consistency compares relative motions with an independent reference.
- **Runner / API:**
  - Reopening a handheld review keeps later stages (it is not an edit). Clicks still reset
    from `masks`.
  - Edits that reset from `poses` or earlier also drop a manual scale or orientation, which
    were measured in the old pose frame.
  - Review clicks are merged per frame; too many points is a 400, not silent truncation.
- **Hand-proxy metric (§4, §6 gate):** "fake geometry" counts reconstructed surface within
  d mm of the hand proxy *and* more than d mm from the true object surface. Object surface
  where the fingers touch is real geometry.
  - Reports give both the literal "within d mm of the hand" figure and this off-surface
    figure; the gate applies to the off-surface one.
  - First oracle measurement (640×480 synthetic turntable): literal 1.19 %, off-surface
    0.28 %.
- **OpenMVS:** its CUDA DensifyPointCloud fails on the RTX 5080 (error 500), so the tested
  OpenMVS densify alternative runs on the CPU. COLMAP PatchMatch remains the default.
- **Masked COLMAP:** COLMAP's structure-less registration fallback is disabled.
  "Registered" frames with no supporting points are marked invalid.
- **Scale:** automatic metric scale needs calibration even for back-ends whose own output is
  metric (e.g. BundleSDF). When no explicit calibration/withheld split exists, a recorded
  temporal 70/30 split is used.
- **Evidence `ev-1`:** support is tested at face centroids. Low residual = ≤3× the median
  dense-point spacing, in model units so a later scale change can't change labels. The
  sidecar hash covers `model.ply`'s bytes.
- **Segmentation (as built):**
  - The gallery is diversified by appearance novelty, because poses don't exist yet at that
    stage.
  - Working-resolution labels are nearest-neighbour upsampled; the optional SAM image
    refinement is not used.
  - Reverse checks skip rejected and pending intervals (no-replay rule).
  - Automatic occluder seeding finds hands only; other occluders come from review clicks
    and pass 2.
- **Pose revisions:**
  - A revision id hashes a canonical JSON array of its inputs and excludes the revision
    fields themselves.
  - Retention keeps the newest 3 revisions plus the selected one.
  - Legacy geometry migrates to component 0.
- **F-score gate (§6):** computed against the *observable* ground-truth surface (faces
  visible and unoccluded in ≥2 frames), like the static benchmark that excludes the unseen
  bottom.
  - The measured mesh has open holes by design (§9). Unseen surface belongs to the Phase 3
    inferred layer.
  - The full-surface F-score is always reported next to it.
  - Decided before any gate freeze.
  - Oracle control after the fixes below: observed-surface 95.8 %, full-surface 87.6 %.
- **Dense diagnosis fixes:**
  - The synthetic packer encoded with x265 assuming 1,000,000 fps, starving each frame of
    bits. It is fixed, and earlier synthetic recordings must be repacked.
  - Handheld meshing uses OpenMVS `remove-spurious=5`, which removes unsupported long
    triangles spanning the grip. It trades a little completeness for precision and hand
    leakage.
  - Oracle control results:
    - precision@1 mm 74.0 → 99.9 %;
    - hand-proxy literal 1.53 → 0.075 %;
    - off-surface 0.37 % → none sampled.
  - The earlier 68 % control used the CPU OpenMVS densify path, not stock COLMAP. Stock
    COLMAP reached 99.2 % precision and 95.1 % observed F-score.
  - Not adopted:
    - no silhouette band;
    - no intrinsics shift;
    - no wider PatchMatch defaults;
    - RefineMesh and Poisson stay off.
- **BundleSDF bring-up:** succeeded within the timebox (~1 h 52 min) in a `sm_120` Docker
  image, with occluder masks wired through tracking, online SDF updates and global
  refinement. Upstream discarded the masks after the first update; that was patched.
  - Smoke split: 8/13 held-out frames, median 0.85° / 2.4 mm.
  - Full-turn tracking still fails.
- **Phase 3 environments:**
  - TRELLIS.2 is blocked: it needs 24 GB VRAM and the card has 16 GB. Completion falls back
    to guarded geometric hole filling in the inferred layer.
  - 2DGS runs (fixed poses, Docker). PGSR was not evaluated.
  - MapAnything runs and is gated on a documented back-end failure.
  - VGGT and MASt3R-SLAM are probe-only (no native environment).
  - FoundationPose runs (Docker) for Phase 2 joins.
- **Static-pass merge** reports its scale as `scale_source: static_merge` (a Phase 3
  addition to §8). Its validation is inherited from the static job's scale-sheet
  uncertainty and is never "calibrated" by itself.
- **Masked COLMAP (diagnosis fixes):**
  - Short recordings that fit the frame budgets keep every frame.
  - Near-duplicate views with no baseline (e.g. the still upright phase) are deferred
    before mapping and then registered independently by PnP against the model. They never
    get a copied pose, and a view that can't be verified stays an explicit abstention.
  - Auto-selection prefers the component with the most triangulated points, then frames.
    This is a heuristic, not an accuracy certificate.
  - The descriptor-support radius stays at 10.61 σ, derived from SiftGPU/VLFeat sampling
    (4+1 bins × 3σ).
  - Oracle-mask development runs: turntable / both / regrip register 225/225 frames in
    one component. Medians are 0.32° / 1.76 mm, 0.20° / 1.16 mm and 0.15° / 0.64 mm.
- **ARKit handheld path (§7 "stabilisation off"):** ARKit offers no public stabilisation
  control. The default handheld source is rear AVFoundation LiDAR (stabilisation `.off`).
  ARKit sceneDepth stays selectable only as an experimental setting, because it is one of the
  two E0 candidates.
  - The setting is off by default and labelled "stabilisation can't be turned off; pending
    E0".
  - The manifest records `stabilization: "uncontrolled (ARKit)"` rather than claiming off.
- **Segmentation fixes (2026-10-29, measured on 4 Blender dev scenes with real models):**
  - **Seed prompt:** a box + tap + hand-negative prompt replaces point-only SAM, whose most
    confident mask was a textured patch (12 % of the target). It now covers ~93 %.
  - **Pre-seed frames:** an independent reverse session from the seed tracks them.
  - **Area-stability rule** (±20 %): now gates only gallery admission. A rotating
    silhouette is not area-invariant.
  - **Gallery:** validated with box-conditioned quality on visible pixels.
  - **Unmeasured IoU:** reported as null.
  - **Hand proposals:** a fresh hand proposal is refined with verified target negatives.
  - **Standalone E1/E2:** enforce the evaluation freezes and ledger.
  - **Result:** automatic masked COLMAP registers 75–79/226 frames (was 0–50), with zero
    switches and zero leakage.
  - **Open:** retained target area is only 4–6 %. After the first uncertain-band frame
    (accept 0.76 vs τ_hi 0.78) most frames are rejected for negative margin.
    Identity-threshold calibration on the development set is still to do.
  - **Limits:** whole-object extent depends on proposal recall (point fallback when no
    box is found).
- **Measurement fragility found (2026-10-29, Sol, CPU-only on saved meshes):**
  - **What happened:** the same oracle route on `dev_both` scored observable F-score@1 mm
    0.90 in one run and 0.48 in another. No dense, mesh, pose or metric code changed between
    them, and the ground-truth surfaces are byte-identical.
  - **Cause, part 1:** COLMAP feature extraction varies between runs on identical inputs
    (11 frames differ; likely GPU nondeterminism), so the initial pair and the gauge change.
  - **Cause, part 2:** E1's single similarity alignment uses 5 calibration frames clustered
    in the early scan arc, which turns small pose differences into a large surface offset.
  - **Evidence:** through the other run's gauge the mesh scores 0.89. Shape-only ICP gives
    0.95 vs 0.94.
  - **Consequence:** the final benchmark's surface gates are noisy and may understate
    surface quality. Its identity calibration doesn't depend on them.
  - **Follow-up, needs a newly declared protocol:**
    - calibration frames spread over the whole scan for scenes without transitions
      (strictly pre-event for transition scenes);
    - repeatability settings and feature-content digests for COLMAP extraction.
- **Seed regression fixed (2026-10-29).** The stricter seed rules rejected objects resting
  on a table with no hand: the point-only reference extent had remote islands, or was a
  table/background hypothesis with depth IQR 0.28 m.
  - Fix: reference hypotheses are cleaned of insignificant islands and must themselves pass
    the connectivity and depth checks. No thresholds changed.
  - Masks-only on all 10 dev scenes, candidate 0: retained target area 89–98 % on 8 scenes.
    camera_orbit 95 %, setdown 97 %, same-depth distractor 96 %.
  - Zero identity switches everywhere.
  - Still low:
    - **Clutter 21 %:** gallery admission stalls at box-IoU 0.88 vs 0.9, then the score
      drifts below τ_hi.
    - **Exit/re-entry 43 %:** the re-acquired viewpoint has no verified local matches.
- **Retention fixes (2026-10-29), masks-only on 10 dev scenes, candidate 0:**
  - **Gallery admission:** gets a geometry route when only the box head disagrees.
    Required: two-way silhouette continuity, plausible depth and mutual F-RANSAC-verified
    matches to a trusted exemplar.
  - **Re-acquisition:** a confirmed view may enter the gallery.
  - **Gallery cadence:** counts sequence frames.
  - **Confirmation dip:** the same associated, locally verified candidate pauses instead
    of resetting.
  - **Not adopted (measured):** two-way ratio matching, 6 SIFT octave layers,
    diversity-based eviction (it cost turntable 5.5 points). The gallery stays FIFO.
  - **Results:** clutter 20.8 → 44.5 %, exit/re-entry 43.1 → 77.6 %. The other 8 scenes
    are unchanged (89–98 %). Zero identity switches.
  - **Remaining clutter loss is by design:** behind a foreground bar the object turns to
    never-seen faces (nearest gallery view 14–88° away), with no verified local matches.
    The policy refuses to confirm and asks for a review tap (`needs_review`).
- **Identity-calibration eligibility (protocol v3, decided before the run):**
  - **Eligible:** zero identity switches, wrong joins and absent-target false positives in
    every dev clip, pixel leakage within the frozen limits in every clip, and complete
    routes.
  - **Ranking:** first the number of dev clips meeting the frozen retention and transition
    floors, so pooled retention can't hide an abstaining clip. Then pooled retention,
    recovery share and delay.
  - **Floors:** they stay evaluation gates. They no longer block the identity freeze. A
    stricter interpretation made a single hard dev clip block the freeze, so the held-out
    set could never be evaluated, which §6 doesn't require ("neither back-end passed" is a
    valid result).
- **Protocol v3 additions:**
  - Calibration frames are spread over the whole scan for scenes without transitions
    (strictly pre-event for transition scenes).
  - A reported-only "simulated user review" configuration adds one positive tap per
    `needs_review` request. It is labelled as such and excluded from the automatic gates and
    from calibration.
- **Protocol v4 (user's choice "Restart as v4"):** identity calibration judges only what
  identity causes.
  - **Wrong joins:** counted only beyond the same scene's oracle-mask control.
  - **Unknown wrong-join verdicts** (E1 inconclusive): reported, not blocking.
  - **Deliberately ambiguous clips:** an explicit pose refusal counts as correct abstention.
    An identity switch or leakage there still blocks.
  - **Unchanged:** E1 wrong-join and accuracy gates at the held-out evaluation are exactly as
    frozen.
  - **Why:** under v3, even perfect-mask controls produced unknown verdicts on 5 scenes, a
    1.0–1.09 mm "wrong join" on regrip, and a correct refusal on co_motion, so no identity
    could ever freeze.
- **False hand box over the held target (e0a8191, 2026-10-29):** a fresh hand detection
  whose mask covers the held target no longer erases it.
  - **Tracking:** verified target correspondences against the last accepted observation are
    negatives for a refinement of the hand mask. Only pixels inside the target's last extent
    may leave the hand.
  - **Re-acquisition:** matches to the seed or gallery exemplars are the target evidence.
  - **Released pixels** ("conflict") are labelled UNCERTAIN. They may be fingers.
  - **Defect:** the next review found that these pixels still reached identity memory (see
    the review round below).
- **Final benchmark v4 stopped before identity calibration (2026-10-29).** At the user's
  choice "fix but dont rerun", there are no held-out results.
  - **Completed** (source 3206e6a5…, 19:05–21:15):
    - the oracle-mask control plus identity candidate 0 on all 10 dev scenes (20 routes);
    - the gate freeze at the floors declared in advance (retained 0.80, transitions 0.75;
      gates 4e465aa7…);
    - 2 of 10 dev scenes for candidate 1.
  - **Paused, then stopped:** the driver was paused before identity calibration and the
    held-out claim. The held-out set was never claimed, prepared or looked at.
  - **Candidate 0, automatic masks (pass 1), dev only:**

    | Scene | Retained | Median rotation | Median translation |
    |---|---|---|---|
    | turntable | 93 % | 0.18° | 0.8 mm |
    | camera_orbit | 95 % | 0.12° | 0.2 mm |
    | both | 98 % | 0.10° | 0.5 mm |
    | regrip | 92 % | 0.13° | 0.6 mm |
    | setdown | 97 % | 0.16° | 0.7 mm |
    | clutter | 45 % | 0.24° | 1.5 mm |
    | same-depth distractor | 96 % | 1.31° | 6.1 mm |
    | foreground crossing | 89 % | 2.05° | 12.0 mm |
    | exit/re-entry | 78 % | 2.39° | 13.6 mm |
    | co_motion | 93 % | correct pose refusal | correct pose refusal |

    Zero identity switches.
  - **Oracle-mask observations:**
    - The oracle-mask control also fails on co_motion: 1.3 % of frames are placed.
    - On same-depth distractor, foreground crossing and exit/re-entry its poses are worse
      than the automatic ones (2.6–7.6°, 15–44 mm; observable F-score@1 mm 0.02–0.22).
      COLMAP run-to-run variability, recorded above, is the likely cause. It is not
      diagnosed.
  - **Why stopped:** the review round below found a defect in exactly the hand/target
    separation the user's requirement depends on. A one-time held-out evaluation of code
    with a known defect would have been wasted.
- **Review round after 77366f9 (2026-10-29):** two read-only reviews.
  - **Reviews:**
    - **Sol:** 4 findings.
    - **Opus workflow:** 4 area reviewers, an adversarial verifier per area, and a
      completeness critic. 18 findings, 13 survived, 5 refuted.
  - **Missing E1 evidence:** a row with no E1 block was treated as an "unknown"
    (inconclusive) wrong-join verdict. It is now `E1 not evaluated`, which blocks.
    `UNKNOWN_RULE` already said so. v4 itself was unaffected: every v4 row carried an E1
    block.
  - **Manifest:** `manifest-v4.json` still carries v3 selection text and run ids beside
    `changes_v4`. It is left as declared, because its hash is in the source lock.
    `changes_v4` and the v4 driver are authoritative.
- **Hand/target conflict fix (2026-10-29/30).** Pixels a hand proposal releases for the
  target may be fingers. The finding came from both reviews.
  - **The leak:** these pixels reached identity features, gallery admission, review-anchor
    seeds and SAM 2 session memory. At re-acquisition, the whole hand was released when the
    refinement failed.
  - **Release and resolution:**
    - The release is now bounded by the target support.
    - Pixels outside the verified region stay *unresolved*. The verified region is the hull
      of mutual correspondences, plus an exemplar silhouette moved here or the last accepted
      silhouette.
    - Unresolved pixels are treated as hand everywhere.
  - **Conflict frames:** they are UNCERTAIN where released and never enter the gallery.
    Their unsanitized propagation trial is never committed as SAM memory. A trusted review
    anchor or confirmed separable re-acquisition may start a new session from its sanitized
    object mask, with unresolved pixels excluded and supplied as hand.
  - **Policy change, user-visible:**
    - If the refinement can't separate hand and target at re-acquisition, the frame offers
      no candidates. Re-acquisition then waits for a separable or absent hand.
    - If a hand mask swallows a tapped seed or review object, the tap refuses to seed and asks
      for review.
    - This replaces part of e0a8191: a *separable* false hand box still re-acquires. Neither
      case occurs on the 10 dev scenes.
  - **Driver defects:** the v4 driver's defects are fixed. The as-run copy and the remaining
    findings are in `final-gates-20261029/DRIVER-FIXES.md`.
  - **Measured, masks only, candidate 0:**
    - All 10 dev scenes, fix before the follow-up for SAM memory, non-separable
      re-acquisition and taps:
      - retention unchanged on every scene;
      - zero identity switches and absent-target false positives;
      - gallery admissions on conflict frames 12 → 0;
      - exit/re-entry's 29 false conflicts (one-way matches) gone.
    - A first, hull-only design was rejected: it cost camera_orbit 95 → 15 %.
  - **Follow-up GPU verification completed (2026-10-30, masks only):** camera_orbit and
    setdown were completed before the checkpoint; clutter and co_motion completed after it.
    Both references (`before.json`, the stopped v4 candidate-0 baseline, and
    `results-agent-fix/`, the pre-follow-up fix) have the same retention/leakage values:

    | Scene | Retained before → follow-up | Occluder leak px before → follow-up |
    |---|---|---|
    | camera_orbit | 94.9797 → 94.9372 % | 0 → 0 |
    | setdown | 96.7719 → 96.5861 % | 4761 → 3541 |
    | clutter | 44.5254 → 44.4999 % | 173 → 168 |
    | co_motion | 92.9922 → 93.0017 % | 0 → 0 |

    - Zero identity switches and absent-target false positives against both references;
      evaluation frame IDs and candidate-0 configuration match. No hand or occluder leakage
      increase. Largest retention drop: 0.186 percentage points (setdown), below 1 point.
    - All-frame hand-as-OBJECT pixels: camera_orbit 0 → 0, setdown 4809 → 3589,
      clutter 32 → 30, co_motion 0 → 0. This is a different frame set from the table's
      evaluation-frame occluder metric. Residual leakage remains; it is not claimed zero.
    - Camera-orbit distractor leakage rose slightly: 4077 → 4148 pixels,
      0.025269 → 0.025710 %. This is recorded separately from hand/occluder acceptance.
    - The other six scenes retain their existing fix results; they were not rerun.
      Conflict-frame gallery admissions remain zero across all ten scenes (baseline: 12).
    - Evidence: `handfix-20261029/comparison.{json,md}` and
      `handfix-20261029/sol-review/two-reference-comparison.{json,md}` under the experiments
      directory. No pose, dense, calibration or held-out run was performed.
  - **Sol review completed (2026-10-30):** the tracking, re-acquisition, anchor, reverse-seed
    and corroboration branches were inspected. Unresolved pixels are excluded from accepted
    identity inputs and session object masks; resolved target support may still inform
    identity. Gallery admission on conflict frames is blocked. Non-separable re-acquisition
    deferral and refusing unresolved taps are conservative abstentions, not identity claims.
    - Importing the two pre-fix modules from `2b0048a^` in memory, without rewriting the
      checkout, makes nine regression cases fail (82 pass, 3 skip). The additional
      confirmation-pause test covers a pre-existing gate: disabling that gate makes it fail.
    - **Residual defect found and fixed:** a hand proposal covering only the tapped part
      left enough target elsewhere to pass the anchor's area check. Any object tap still
      unresolved after tracking resolution now refuses the entire anchor, with reason
      `unresolved_tap_conflict`. No seed, gallery view or new session is created. New seed
      and mixed-tap review cases fail on `2b0048a` and pass after the guard.
    - One independent, read-only Opus review of this small follow-up found no blocking
      findings and independently passed both new cases. The focused suite passes
      (93 passed, 3 skipped). Full CPU suite after the follow-up: **990 passed, 26 skipped**.
    - **Evidence limit:** all four GPU runs use the same guarded source digest `0099c2be…`
      from `2b0048a`, before the final tap guard. Their traces have no hand/tap conflicts or
      review taps, so the new guard is verified by CPU regressions, not a new GPU run.
      Review/probe records are in `handfix-20261029/sol-review/`.

