# Plan r1 — ScanForge Web + PC reconstruction server (after research + on-machine tests)

## Verified on the user's PC (2026-10-27)
- RTX 5080 16 GB, 61 GB RAM. PyTorch 2.11+cu128 runs (sm_120). COLMAP 4.2.1 CUDA binary runs
  SIFT GPU, exhaustive matching, global_mapper and **patch_match_stereo on GPU (92% util)**.
  Option names changed in 4.x (`FeatureExtraction.max_image_size`, `FeatureExtraction.use_gpu`).
- Test set: AliceVision "monstree" (41 iPhone-7 photos, 12 MP, figurine on table):
  41/41 registered, 23.8k points, 1.39 px mean reprojection error (global mapper, 2400 px).
- OpenMVS 2.4.0 Windows CUDA binaries downloaded (InterfaceCOLMAP, DensifyPointCloud,
  ReconstructMesh, RefineMesh, TextureMesh). ffmpeg installed. iPhone already on Tailscale.

## Research facts that shape the design
- iOS Safari: no WebXR/LiDAR/depth; ImageCapture.takePhoto unsupported; getUserMedia max res
  unknown (historically ≤1080p) → live in-page capture is NOT the primary path.
  `<input type=file>` library multi-select keeps full-res stills (HEIC→JPEG, EXIF mostly kept on
  iOS 16.4+); `accept=video/* capture` records 4K video. webkitSpeechRecognition partial
  (needs Siri/Dictation, flaky in home-screen apps) → typed fallback always.
- Studies disagree on video vs stills (Quispe-Enriquez 2023: stills 0.22 mm vs video 0.47 mm;
  De Waele 2026: video sub-mm with good frame selection). Background removal + frame selection
  matter a lot (Matuzevičius 2021: ~12× error reduction).
- COLMAP masks: feature masks `<img>.png` (0 = no features); `StereoFusion.mask_path` drops fused
  points; patch-match ignores masks. Incremental `mapper` = accuracy reference; global = speed.
- Grounding DINO (`IDEA-Research/grounding-dino-base`, Apache-2) + SAM 2.1 video
  (`facebook/sam2.1-hiera-large`, Apache-2) in transformers ≥5. SAM 3 is gated (needs the user to
  accept Meta's licence) → optional later.
- Scale: ArUco (cv2.aruco in opencv-contrib 4.12) triangulated with COLMAP poses; native-app
  uploads: align to ARKit camera centres (`model_aligner`, Umeyama) — ARKit is metric.
- Tailscale Serve gives a valid HTTPS cert on the tailnet (camera/mic need HTTPS).
- usd-core has Windows wheels → USDZ for AR Quick Look; trimesh → GLB/STL/OBJ.

## Product
Two front ends, one server:
1. **Web app** (PWA served by the PC over Tailscale HTTPS). No install beyond the Tailscale app the
   user already has. Flow: New scan → name + prompt (type or mic) → choose input:
   - **Photos (best accuracy)**: guidance screen ("walk around, ~60–120 photos, 3 heights") then
     library multi-select of the shots taken with the iPhone Camera app.
   - **Video (easiest)**: record with native camera, 4K, slow orbit, 2–3 heights.
   - optional: print the **ScanForge scale sheet** (ArUco, known size) and place it on the table.
   → chunked resumable upload → server analyses the first frames and shows **mask preview**:
   "Is this the object?" (prompt result highlighted) → Confirm / change prompt / tap the object.
   → reconstruction progress (stages, ETA) → **viewer** (`<model-viewer>`, AR via USDZ Quick
   Look) → downloads (GLB, OBJ+texture zip, STL mm, PLY, USDZ) + measured dimensions + manual
   scale tool when no reference was detected.
2. **Native app**: new "Send to PC" button (server URL + token in Settings) uploading the existing
   Export-for-PC zip (passes + ARKit manifest). Server uses ARKit poses for metric scale.

## Server pipeline (one GPU job at a time, resumable stages, logs)
1. Ingest: photos (HEIC→JPEG, EXIF orientation applied), video (ffmpeg → candidate frames at
   ~4 fps → keep sharpest per window by Laplacian variance, drop near-duplicates → 80–250 frames),
   native zip (pass folders + manifest).
2. Segment: Grounding DINO on a few frames → best box (or user tap point) → SAM 2.1 video
   propagation forward + backward → masks, dilated ~1%. Auto mode (no prompt): box = most
   central salient detection for "object." prompt. Preview overlays for review.
3. SfM: COLMAP SIFT GPU (max 3200 px, single camera per video / per EXIF model), exhaustive
   matching (≤300 images), incremental `mapper`; fallback global_mapper if incremental fails.
   Features on the background ARE used (static scene helps registration); masked SfM only for
   flipped multi-pass native captures (per pass, object-only features).
4. Scale: ArUco corners triangulated → median scale; else ARKit alignment; else unit-less with
   manual scale tool.
5. Dense: undistort (max 2400 px) → patch_match_stereo (geom consistency) → stereo_fusion with
   undistorted masks → object point cloud.
6. Mesh: OpenMVS (InterfaceCOLMAP → ReconstructMesh → RefineMesh → TextureMesh) for a refined
   textured mesh; fallback COLMAP poisson_mesher + mesh_texturer. Crop to the masked-cloud
   bounding box + remove support plane residue (RANSAC) + keep largest component.
7. Export: GLB (textured), OBJ zip, STL (mm), PLY, USDZ; thumbnails; dimensions.

## Ops
- Code in repo `server/` + `web/`; runtime in C:\Users\samue\ScanForgeServer (venv, tools, data).
- FastAPI + uvicorn on 127.0.0.1:8765; `tailscale serve --bg 8765` → https://samuel-pc.<tailnet>.ts.net.
- Auth: random token; pairing link/QR sets a cookie on the phone.
- Autostart: Windows scheduled task at logon (no admin), `start/stop` scripts.
- Validation without the user: run full pipeline on monstree; inspect mask overlays and renders;
  unit-test scale math with synthetic cameras; API tests with httpx.

## Questions for critique
- Photos-first vs video-first default? Frame budget?
- Incremental vs global mapper; exhaustive vs sequential for video.
- OpenMVS refine+texture vs COLMAP-only meshing for small objects (accuracy vs robustness).
- Masking strategy (SfM unmasked, fusion masked) — sound? Risk of masks eating thin parts.
- Anything materially more accurate that's realistic here (e.g. PGSR/2DGS as optional stage)?
- v1 scope cut to stay robust.
