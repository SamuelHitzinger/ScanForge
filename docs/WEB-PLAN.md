# ScanForge Web + PC server — final design (after research + 2 Astra rounds)

## Why this shape
- iPhone Safari exposes no LiDAR/depth/WebXR, so the web app is photogrammetry-only. Full-res
  stills come from the library picker; video via the native camera.
- The user's PC (RTX 5080, 61 GB RAM) runs the heavy, most accurate open pipeline:
  COLMAP 4.2.1 (CUDA) SfM + PatchMatch MVS, OpenMVS 2.4 mesh refinement and texturing.
- Published evidence: photogrammetry sub-mm to sub-cm; phone LiDAR meshes 1–3 cm. Background
  removal + frame selection matter a lot (Matuzevičius 2021 ≈12× lower error).

## Pipeline (server/scanforge_server/pipeline)
| Stage | What | Notes |
|---|---|---|
| ingest | photos (HEIC→JPEG once, JPEG untouched, EXIF orientation recorded and neutralised losslessly), video (ffmpeg 3–4 fps → sharpest frame per window, blur floor), native zip (largest pass + ARKit centres) | camera groups by make/model/lens/focal/size |
| sfm | SIFT GPU at full resolution, exhaustive + guided matching, incremental mapper, largest model | background features kept (static scene helps) |
| scale | ArUco sheet: corners triangulated from ≥3 views, reprojection-checked, all corner pairs ≥30 mm vs printed layout; ARKit: RANSAC similarity on camera centres; picks lower uncertainty | no reference ⇒ "unscaled", manual 2-point scale in viewer |
| keyframes | Grounding DINO (prompt) on all images → rays → object centre → 6 keyframes spread in 3D → SAM 2.1 masks; taps replace the prompt | user review gate (optional auto-confirm) |
| allmasks | geometry-guided prompting: seeds = sparse points OBSERVED inside eroded keyframe masks and never outside dilated ones; per image SAM 2.1 with box + seed points (+ background negatives); consistency check; fallback to detection box; else blank (view dropped from fusion) | conservative |
| dense | undistort (photos + masks through the same transform), crop every view to its mask bbox + margin with shifted principal point, PatchMatch (geom. consistency), fusion unmasked + masked | crop = several-fold speed-up |
| mesh | OpenMVS InterfaceCOLMAP (dense import verified) → ReconstructMesh → RefineMesh → TextureMesh; fallback COLMAP Poisson | raw meshes kept |
| export | table plane = up, base at y=0, metric scale; GLB (+ light web GLB), OBJ zip, STL mm Z-up, PLY, dims, report | |

## Front ends
- Web app (`web/`): pairing, new scan (prompt typed or spoken, photos/video), resumable
  chunked upload (fingerprint + per-chunk SHA-256), progress, object review with tap
  correction, mask strip, `<model-viewer>` with AR Quick Look, measuring/scale tool, downloads.
- Native app: "Send to my PC" uploads the Export-for-PC zip with the same protocol; ARKit
  poses give metric scale.

## Measured on this PC (RTX 5080), synthetic ground truth
Blender scene: textured mug (Ø 80 mm, 95 mm tall, handle) + ball + box distractors + ScanForge
scale sheet; 60 renders at 2016×1512, three camera heights; prompt "blue mug".

| Metric | Result |
|---|---|
| Photos registered | 60 / 60 (0.85 px reprojection) |
| Object isolation | mug only, in all 60 photos (6 keyframes + 54 geometry-guided) |
| Surface accuracy (recon → truth) | median 0.21 mm, mean 0.25 mm, p90 0.35 mm |
| Completeness (truth → recon) | median 0.19 mm, p90 0.33 mm |
| F-score @1 mm / @2 mm | 99.3 % / 99.7 % |
| Scale from the sheet | 0.19 % error (reported uncertainty ±0.22 %) |
| Dimensions (above base) | 125.8 × 80.5 × 95.5 mm vs truth 125.5 × 80 × 95 mm |
| Time | ~14 min total; dense 11.6 min with mask-cropping (≈3× faster than full frames) |

These are near-ideal conditions (sharp renders, good texture, even light). Real phone photos
will be worse; the numbers show the pipeline itself doesn't limit accuracy.

## Deferred
Merging flipped passes, LiDAR depth fusion, Gaussian-splat/neural surfaces (PGSR/2DGS), SAM 3,
in-browser live capture.
