# ScanForge Handheld Scan — draft r0 (before research merge + Astra)

Baseline: ChatGPT conversation "Explain 3D Scanning Methods" (user's idea: segment the object,
track its rotation over time, accumulate confident points into a hypothetical model, resolve
conflicts, let a second model correct it; goal = scan an object by turning it in your hand).
ChatGPT's verdict: feasible (closest prior art: NVIDIA BundleSDF), with four corrections:
one rigid 6-DoF pose per frame, keep raw observations and re-optimise past poses, robust
probabilistic fusion instead of per-point medians, keep AI-inferred geometry separate from
measured geometry.

## 0. Constraints from the current app (what we build on)
- Native iOS app (SwiftUI, iOS 18+, built on GitHub Actions, sideloaded; no Mac). Object
  Capture static-object flow + on-device `.reduced` photogrammetry + "Send to my PC".
- PC server (RTX 5080): ingest → COLMAP SfM → scale (ArUco sheet / ARKit centres) → Grounding
  DINO + SAM 2.1 masks → masked/cropped PatchMatch → OpenMVS mesh+texture → export. Synthetic
  benchmark: 0.21 mm median surface error, 0.19 % scale error.
- That pipeline assumes a **static object in a static scene** (background features help SfM,
  table plane = up, ARKit camera centres give scale). Handheld breaks all three assumptions.

## 1. Corrections to the conversation's premises (hardware reality)
- iPhone ≠ "3 synchronized cameras + LiDAR". ARKit delivers one RGB stream (wide) + LiDAR
  `sceneDepth` (256×192, ML-densified from a sparse ~576-point SPAD array). AVFoundation
  multi-cam cannot run alongside ARKit. Treat the phone as **one RGB-D sensor**.
- Rear LiDAR is designed for room scale; on 5–30 cm objects at 20–40 cm it is coarse/blurred.
- **Front TrueDepth** (structured light, 640×480 depth, built for 20–50 cm faces) is likely
  more accurate at hand-held distances, AND faces the user, so the user sees the live model
  while turning the object. Hypothesis to verify with research + a real test.

## 2. Core design decision: live model for guidance, global optimisation for accuracy
The user's "hypothetical model built in real time" is kept, but split by role:
- **Live (phone):** coarse object-frame model + coverage map so the user knows what is still
  unseen and when tracking is lost. Its failure never loses data.
- **Final (PC, later optionally on-device):** every raw frame is recorded; poses of ALL frames
  are re-estimated jointly (SfM bundle adjustment on object-only features = the "pose graph +
  loop closure" from the conversation), then dense fusion. This replaces "median of points".

## 3. Capture mode "Handheld" (native app)
Setup choice (one screen):
- **Selfie mode (default for small objects):** phone propped up, front TrueDepth faces the
  user; user turns the object in front of the screen, sees the live model fill in.
- **Rear mode:** rear wide + LiDAR, phone on a stand or held; voice/haptic guidance because
  the screen faces away (or a helper holds the phone). Better RGB for texture.

Flow:
1. Pick object (existing Find step: tap / prompt) in the live preview.
2. "Hold it upright and still for 1 s" → frame 0 defines object up-axis (gravity from IMU).
3. Turn slowly. UI: live model (green = measured, grey = unseen), coverage sphere of view
   directions, speed warning, "tracking lost — show a face you already scanned".
4. "Change grip" prompt when coverage plateaus (fingers hide regions); hand regions are
   excluded, and the region under the fingers is rescanned in the new grip.
5. Done when coverage ≥ target or user stops. Optional: a short static pass with the object
   on the scale sheet (gives sheet scale cross-check + table-referenced orientation).

Per-frame recording (capture bundle, raw observations kept as the conversation recommends):
RGB (HEVC video ~30 fps + full-res still every N degrees of estimated rotation / on
sharpness), depth (float16) + confidence, intrinsics, timestamp, device attitude (CoreMotion /
ARKit camera pose — needed to separate phone motion from object motion), on-device object and
hand masks (low-res), live tracker pose + its quality flag (as a prior only).

## 4. On-device live pipeline (Phase 2; Phase 1 records only with simple guidance)
- Segmentation ~10–15 Hz: `VNGenerateForegroundInstanceMaskRequest` (object+hand instance
  picked by the Find step) minus `VNGeneratePersonSegmentationRequest` / hand-pose region
  (hand). Mask edges eroded; depth confidence filter.
- Tracking ~10–15 Hz: frame-to-model point-to-plane ICP + colour term on masked depth points
  (Metal/Accelerate), initialised by constant-velocity prediction + IMU-compensated camera
  motion; relocalisation against model keyframes on loss. Symmetric objects: low-confidence
  flag, rely on texture.
- Model: small TSDF (e.g., 160³ voxels over the object box, ~2 mm) with weight + variance per
  voxel → rendered as measured / low-confidence / unknown. Coverage = histogram of observed
  normals vs view directions on a sphere.

## 5. PC pipeline variant `handheld` (Phase 1 core)
| Stage | What |
|---|---|
| ingest | unpack bundle; select ~100–200 frames (sharpness, rotation spread, mask quality); depth + confidence |
| masks | SAM 2.1 **video** predictor seeded by phone mask / prompt on frame 0 (+ re-prompts on grip changes); hand mask (Grounding DINO "hand" + SAM 2.1, or person seg) subtracted; eroded edges |
| poses | COLMAP SfM with features **only inside object masks** (per-image mask paths), so each frame becomes a virtual camera around a static object; live-tracker poses as priors/fallback; low-texture fallback = RGB-D ICP / BundleSDF-style tracker (Phase 3) |
| scale | robust ratio between sensor depth and SfM depth at sparse object points (high-confidence depth, interior of mask, IRLS/median + bootstrap uncertainty); optional cross-check from the static sheet pass |
| orient | up = IMU gravity at frame 0 transformed into object frame; base = lowest support plane if a static pass exists |
| dense/mesh | existing masked + cropped PatchMatch + OpenMVS; optional LiDAR/TrueDepth depth as prior for textureless regions |
| coverage | per-vertex observation count / angle; holes listed |
| export | as today + `measured` mask in report; optional hole fill flagged |

Known differences vs static scans: light is fixed in the world, so shading/specular moves
with the object → texture seams + matching noise (prefer diffuse light; texture blending).

## 6. Measured vs inferred (Phase 3)
- Default export = measured surface only (with holes reported).
- "Watertight" option: classical screened-Poisson fill first; learned completion
  (image-to-3D prior aligned to the scan) only for unobserved regions, written as a separate
  vertex colour / layer and listed in the report; never moves measured vertices.

## 7. Phases + evaluation
- **Phase 1 (value fast):** Handheld recording (rear + front) with simple guidance (rotation
  estimate from masked optical flow/IMU-free), bundle upload via existing protocol, PC
  `handheld` pipeline (object-masked SfM, sensor-depth scale, existing dense/mesh).
- **Phase 2:** on-device live tracker + TSDF preview + coverage + grip-change prompts.
- **Phase 3:** low-texture fallback (depth-based tracking), merge with static pass,
  measured-vs-inferred completion, on-device reconstruction from custom samples
  (`PhotogrammetrySession` with `PhotogrammetrySample.objectMask`, gravity NOT set) if
  available on iOS.
- Evaluation: Blender synthetic handheld sequences (object rotating, hand-proxy occluder,
  fixed lights) → chamfer/F-score, scale error, pose drift after full rotation; real objects
  with ground truth (3D-printed calibration part from a known STL, calipers).
