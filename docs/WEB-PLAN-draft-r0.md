# Draft r0 — ScanForge Web + PC reconstruction server

## Environment (measured)
- PC "samuel-pc": Windows 11, RTX 5080 16 GB (Blackwell, sm_120 → needs CUDA 12.8+ builds),
  61 GB RAM, 401 GB free, Python 3.12/3.13/3.14, Docker 29, Tailscale 1.102 (iPhone already on
  the tailnet). No ffmpeg, no COLMAP yet.

## Architecture
```
iPhone Safari (PWA)  ──HTTPS (tailscale serve)──▶  FastAPI on samuel-pc  ──▶  GPU worker
Native ScanForge app ──"Send to PC" (zip)──────▶        (same API)            (one job at a time)
```

### Web app (static, no build step)
- New scan: name, prompt (text + mic via webkitSpeechRecognition), capture mode:
  1. **Record video** with the native camera (`<input type=file accept=video/* capture>`) — 4K,
     simplest for the user, server picks sharp frames.
  2. **Photos** from library (multi-select) — highest per-frame quality.
  3. **Guided live capture** (getUserMedia, auto-snap on sharpness + orientation coverage ring).
- Tap the object on a preview frame (optional point prompt for SAM).
- Chunked, resumable upload with progress.
- Job page: stage progress, **mask review strip** ("is this the right object?" → confirm / re-prompt /
  tap), 3D viewer (`<model-viewer>`, AR via Quick Look with USDZ), downloads, scale tool.
- Printable **scale sheet** (ArUco markers, known size) for metric scale without LiDAR.

### Server pipeline
1. Ingest: video → ffmpeg frames, keep sharpest per time window (Laplacian variance), 80–250
   frames; photos (HEIC→JPEG); native zip (pass folders + ARKit manifest).
2. Segment: Grounding DINO (prompt) → box on keyframes → SAM 2.1 video predictor propagates
   masks through the ordered frames; tap point overrides. Masks reviewed by the user.
3. SfM: COLMAP SIFT (GPU) + exhaustive/sequential matching + mapper (or GLOMAP). Background kept
   for registration (static object); masks applied in SfM only for flipped multi-pass captures.
4. Scale: ArUco sheet (triangulated corners → scale) or ARKit poses (COLMAP model_aligner);
   else manual "known length" in the viewer.
5. Dense: undistort → patch_match_stereo (CUDA) → stereo_fusion with object masks.
6. Mesh: screened Poisson → crop to masked region → drop small components → (OpenMVS refine
   + texture if available, else vertex colours).
7. Export: GLB, OBJ, STL (mm), PLY, USDZ (usd-core).

### Ops
- Python 3.12 venv, PyTorch cu128, transformers; COLMAP Windows CUDA binary; ffmpeg via winget.
- Runs as a background process; `tailscale serve` exposes HTTPS on the tailnet.
- Shared-secret token; jobs on disk under a data dir; one GPU job at a time.

## Open questions
- Does the COLMAP Windows CUDA binary run on Blackwell (sm_120)? If not: Docker CUDA image
  or build from source / CPU fallback.
- Video frames vs still photos for accuracy; recommended default capture mode.
- OpenMVS on Windows for texturing/refinement vs simpler vertex colours.
- How to validate accuracy end-to-end on this PC without the user (synthetic or public dataset).
