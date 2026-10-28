# Handheld scan — research notes (2026-10-28)

Collected for docs/HANDHELD-PLAN*.md. "Verified" = primary page read; others secondary/recall.

**Licences:** ScanForge is a personal, non-commercial project (user decision, 2026-10-28), so
non-commercial research code (BundleSDF, FoundationPose, DUSt3R/MASt3R/CUT3R, VGGT, Inria-derived
splatting code) may be used. Licence notes below are kept only for reference.

## Tracking + reconstruction of unknown handheld objects
- **BundleSDF** (CVPR 2023, NVlabs): RGB-D, first-frame mask only; keyframe memory pool + pose
  graph + neural SDF trained concurrently; ~10 Hz tracking, slower parallel reconstruction.
  YCBInEOAT/HO3D strong; fails with heavy occlusion, textureless/symmetric objects; depth <1 m
  assumption. **Licence: NVIDIA non-commercial (verified).** Use as blueprint, not dependency.
- FoundationPose (CVPR 2024): model-based / few-reference tracker, NVIDIA non-commercial.
- Splatting successors (preprint, no code): 6DOPE-GS (2DGS + joint pose, ~3.5 Hz, ≈BundleSDF
  accuracy, 5× faster), GTR (2025, symmetric objects). GHOST (CVPR'26 Findings, 2DGS hand-object,
  hand-aware loss, retrieved priors for hidden parts). HOLD (CVPR'24, MIT code, RGB-only).
- No public system combines handheld RGB-D object rotation + iPhone sensor → real gap.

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
