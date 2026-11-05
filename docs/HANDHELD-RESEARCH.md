# Handheld scan — research notes (2026-10-28)

Collected for docs/HANDHELD-PLAN*.md. "Verified" = primary page read; others secondary/recall.

**Licences:** ScanForge is a personal, non-commercial project (user decision, 2026-10-28), so
non-commercial research code (BundleSDF, FoundationPose, DUSt3R/MASt3R/CUT3R, VGGT, Inria-derived
splatting code) may be used. Licence notes below are kept only for reference.

## Tracking + reconstruction of unknown handheld objects
- **BundleSDF** (CVPR 2023, NVlabs): RGB-D, initial-frame target mask; keyframe memory pool +
  pose graph + neural SDF learned concurrently. The paper reports ~10 Hz tracking with slower
  background field-training cycles, plus optional final global refinement. It handles low
  texture, but combined occlusion, mask error and weak/symmetric geometry can cause failure
  ([paper, Appendix B/F](https://arxiv.org/html/2303.14158v1)). The demo's <1 m depth filter is
  configurable, not a fundamental range requirement. **Licence: NVIDIA non-commercial (verified).**
  Now integrated as an experimental backend: geometry-only GPU smoke succeeded, local smoke
  coverage failed the gate, and real-capture validation is pending
  (see `server/scripts/bundlesdf/BRINGUP.md`).
- FoundationPose (CVPR 2024): model-based / few-reference tracker, NVIDIA non-commercial.
- Splatting successors (preprint, no code): 6DOPE-GS (2DGS + joint pose, ~3.5 Hz, ≈BundleSDF
  accuracy, 5× faster), GTR (2025, symmetric objects). GHOST (CVPR'26 Findings, 2DGS hand-object,
  hand-aware loss, retrieved priors for hidden parts). HOLD (CVPR'24, MIT code, RGB-only).
- Correction (2026-10-29): BundleSDF's [official project page](https://bundlesdf.github.io/)
  explicitly demonstrates an iPhone-captured object. Handheld RGB-D reconstruction from
  iPhone input is therefore not a novel gap by itself. Our remaining work is reliable
  capture/integration, target identity, calibration, inspection and validation on our own
  hardware/data; it is not proof of superiority over BundleSDF.
- Related current NVIDIA integration: [Video to Data reconstruction](https://nvidia-isaac.github.io/video_to_data/reconstruction/)
  combines hand/object recovery, segmentation, pose trajectories and diagnostic renders;
  its object-mesh path offers BundleSDF and single-image SAM3D alternatives.

## Feed-forward reconstruction (PC only; no Core ML/ANE ports found)
- DUSt3R / MASt3R / MASt3R-SLAM / CUT3R: CC BY-NC-SA.
- VGGT: non-commercial default; separate commercial checkpoint on request. No depth input.
- **MapAnything** (Meta 2025): Apache-2.0 code + Apache checkpoint; accepts optional depth,
  intrinsics, poses; metric output → best candidate for pose initialisation / low-texture
  fallback. No small-object accuracy benchmark published.

## Segmentation
- SAM 2.1 (Apache-2.0): PC video predictor (already used by the server).
- **EdgeTAM** (Meta 2025): 16 FPS on iPhone 15 Pro Max via Core ML (authors' figure); community
  Core ML video port ~10 FPS, `.cpuAndGPU`. Only credible on-device video segmenter found.
- SAM 3/3.1: server-scale, gated weights.
- No benchmark for hand-vs-object separation during grasp; prompted segmenters leak at grasp
  boundaries.

## iPhone LiDAR at close range
- `ARDepthData` 60 Hz depth + confidence (verified). Resolution (256×192 commonly; one report
  584×384) and min range not documented by Apple.
- dToF with sparse dots: ~576 (iPhone 12 Pro), reportedly ~111 (iPhone 15 Pro); dense map is
  ML upsampling → smoothed edges, sub-cm features unresolvable (forum-sourced).
- Accuracy: cm-level for >10 cm objects (Luetzenburg 2021); σ < 0.5 cm 0.2–5 m (Aalto 2020);
  <1 % of size via Scaniverse (Yanchuk 2026). Sub-cm at 20–60 cm unproven → calibrate.
- (Not covered by research; to verify) front TrueDepth structured-light depth at 20–50 cm.

## Apple Object Capture
- PhotogrammetrySession iOS 17+ (LiDAR device) / macOS 12+. iOS: `.reduced` only.
- Flip passes assume a static object between passes.
- `PhotogrammetrySample` inputs: image, `objectMask`, `depthDataMap` (scale only), `gravity`,
  metadata. **No pose/intrinsics input** (Apple DTS). Poses only as output.

## Fusion / surfaces (DTU chamfer, relative only)
- 2DGS 0.74–0.80 (~19 min), NeuS2 ~0.70 (~5 min), PGSR/GOF ~30 min, Neuralangelo >30 h.
  Inria-derived code lineages likely non-commercial.
- Practical: GPU TSDF with per-voxel weight+variance (confidence-map driven) as metric anchor;
  optional splatting/neural refinement.

## Shape priors
- TRELLIS.2 (MIT, deps nvdiffrast): ≥24 GB VRAM (user's RTX 5080 has 16 GB → not as-is).
- Hunyuan3D 2.1: community licence excludes EU/UK/South Korea → check before using.
- Partial-input conditioned completion: research only (DiffComplete, BridgeShape, RealDiff).
- Provenance separation is a design choice; no paper formalises it.

## Evaluation
- Metrics: chamfer, F-score@τ, completeness, ADD/ADD-S AUC, ATE/RPE, loop-closure drift.
- Datasets: HO3D, YCBInEOAT, BEHAVE, DexYCB, HOI4D (RealSense/Kinect, not iPhone noise).
- Build own benchmark: printed/known reference objects + ground-truth meshes.

## Target identity in clutter (added 2026-10-28 for plan §5a; Sonnet research round)
- **SAM 2 limitation (paper):** confuses nearby look-alikes and thin/fast parts; remedy is
  re-prompting from trusted frames ([2408.00714](https://arxiv.org/pdf/2408.00714)).
- **DAM4SAM / SAM2.1++ (CVPR 2025, Apache-2.0):** distractor-aware memory, no retraining, same
  SAM2.1 weights. Rules: no memory update on empty masks, update every Δ=5 frames, anchor when
  mask/alternative box-area ratio < 0.7, predicted IoU > 0.8, area within ±20 % of the 10-frame
  median. DiDi quality 0.694 vs 0.649 (SAM2.1), VOTS2024 0.711 vs 0.661. Ships a fork of the
  original `sam2` code (torch 2.1), not a transformers patch ([2411.17576](https://arxiv.org/html/2411.17576v1)).
- **SAMURAI:** Kalman box prior; poor fit for jerky handheld motion; paper internally
  inconsistent. **SAM2Long:** long-video error accumulation, CC BY-NC. **EdgeTAM:** phone speed,
  less accurate (MOSE 70.0 vs SAM2.1-B+ 76.6). Partial occlusion keeps occlusion scores high
  (SAMITE), so `object_score_logits` alone is not a safe uncertainty trigger.
- **Identity embedding:** no published DINOv2 threshold for instance identity; CLS token is a
  weak signal for same-category look-alikes (indirect evidence). Use mean-pooled patch tokens
  inside the mask + colour histogram, a margin against a negative bank of distractor crops, and
  two thresholds (accept ≥τ_hi, reject <τ_lo, band = uncertain), calibrated on own data.
- **Hand–object:** EgoHOS (MIT, Linux/mmcv) poor out-of-domain transfer; HOLD and GHOST track
  the hand as a separate SAM object seeded by clicks / a few pixels. HaMeR (MANO, NC) could give
  hand prompts.
- **Render-and-compare mask correction:** no published system does exactly §5a pass 2 (closest:
  IHOR, AAAI 2024). Risks: leaks baked into the coarse model, silhouettes weak on concavities,
  lock-in. Mitigations: render only where pass-1 poses are confident, dilated silhouette for leak
  removal, sensor depth with a margin as the independent occluder test, ≤2 rounds, log pass-1 vs
  pass-2 changes and flag large ones for review.
- **transformers SAM 2 video API (docs):** `processor.init_video_session(video=..., inference_device=...,
  video_storage_device="cpu")`, `add_inputs_to_inference_session(frame_idx, obj_ids, input_points,
  input_labels)` (multi-object via `obj_ids=[1, 2]`), `model.propagate_in_video_iterator(session,
  start_frame_idx, reverse=...)`; backward propagation is not demonstrated in the docs (test it).
  ~300 frames at 1024² fit if frames stay in CPU RAM (estimate).
