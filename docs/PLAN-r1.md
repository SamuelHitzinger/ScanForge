# Plan r1 — "ScanForge" iPhone object scanner (revised after research)

## Hard facts (verified in Apple docs / research)
- `ObjectCaptureSession`/`ObjectCaptureView`: iOS 17+, LiDAR + A14+. Guided capture, auto bounding
  box, flip passes, `isOverCaptureEnabled` (keep shooting past on-device cap for Mac recon),
  `checkpointDirectory`.
- On-device `PhotogrammetrySession` (iOS) supports **only `.reduced`** (<50k tris, 2K textures).
  `.full` (250k, 8K) / `.raw` (up to 30M tris) / `.custom` are macOS-only.
- `PhotogrammetrySample(contentsOf:)` (iOS 18) loads OC HEICs with `depthDataMap`,
  `depthConfidenceMap`, `gravity`, `boundingBox` (simd_float4x4 unit-cube transform),
  `camera.intrinsics`, `camera.transform`, `sessionID`, `scanPassID`. `objectMask` is settable.
- `PhotogrammetrySession(input: some Sequence<PhotogrammetrySample>)` exists on iOS 17+.
- Request `.modelFile(url:detail:geometry:)` — URL to folder => OBJ output; Geometry(bounds:) crops.
- Peer-reviewed numbers: phone LiDAR meshes ~1–3 cm error; photogrammetry sub-cm to low-mm.
  => Photogrammetry is the accuracy core; LiDAR = metric scale + low-texture help + preview.
- Can't run a second camera session while OC owns the camera; no public API to set OC's box.
- Dev box is Windows (no Xcode). Build via GitHub Actions macOS runner -> unsigned IPA -> Sideloadly.

## Pipeline
1. **Target (custom ARSession, before capture)** — user speaks/types a prompt ("the blue mug") or
   taps, or does nothing (auto = object resting on the table nearest centre).
   - Speech: `SFSpeechRecognizer` on-device. If iOS 26 + Apple Intelligence, Foundation Models
     extracts the object noun phrase; else simple heuristic noun extraction.
   - Candidates: `VNGenerateForegroundInstanceMaskRequest` instances.
   - Matching: crop each instance, `VNClassifyImageRequest` labels + `NLEmbedding` similarity to
     the prompt; colour words matched against mean instance hue. Tap overrides.
   - Auto mode: LiDAR depth + ARKit horizontal plane: prefer instances whose 3D points sit just
     above a detected horizontal plane, nearest screen centre.
   - UI highlights the chosen object and guides the user to centre it, then hands off.
2. **Capture (ObjectCaptureSession)** — Apple's guided capture with over-capture on, checkpoint
   dir, prompts to flip for a second pass. Image dir per project.
3. **Isolation masks (post-capture, on device)** — load each HEIC via
   `PhotogrammetrySample(contentsOf:)`; project the OC `boundingBox` corners through
   `camera.intrinsics/transform` into the image; run foreground instance masks; pick the
   instance(s) with highest overlap with the projected box (and, on the first frame, the prompt
   match); refine with depth (drop mask pixels whose LiDAR depth is outside the box). Set
   `objectMask`. Save masks as PNG for export.
4. **On-device reconstruction** — `PhotogrammetrySession(input: samples)` -> `.reduced` USDZ and
   OBJ folder, `geometry` = OC bounding box (padded). Fallback to folder input without masks if
   the sample path errors.
5. **Max-accuracy path** — "Export capture package" (zip: HEICs, masks, checkpoint, manifest.json
   with prompt, bounding box, per-image intrinsics/poses) + **companion macOS CLI**
   (`ScanForgeReconstruct`, Swift Package) running the same masked pipeline at `.full`/`.raw`/
   `.custom`. Also a Windows-friendly export: JPEGs + masks + Nerfstudio `transforms.json`
   (poses/intrinsics) for RealityScan / COLMAP / 2DGS on the user's NVIDIA PC.
6. **Viewer + export** — RealityKit/QuickLook viewer, dimensions in mm, scale-check tool
   (enter known length). Exports: USDZ, OBJ (+MTL, textures), PLY/STL via ModelIO (checked
   with `canExportFileExtension`). Share sheet + Files app.

## Open questions for critique
- Is the per-frame mask derivation sound, or will masks hurt OC reconstruction (Apple already
  masks internally)? Should masks be optional / A-B toggle?
- Is the separate Target step worth it vs. just letting OC detect the centred object?
- Better on-device open-vocab grounding that's realistic to ship without huge models?
- Anything that would materially beat this for accuracy on an iPhone (e.g., custom AVFoundation
  48MP ProRAW capture + LiDAR depth instead of OC)?
- Scope: what to cut for a v1 that compiles first time without a Mac to test on?
