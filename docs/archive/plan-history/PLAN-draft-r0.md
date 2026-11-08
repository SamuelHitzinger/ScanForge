# Draft plan r0 — iPhone LiDAR + camera + AI object scanner ("ScanForge")

## Constraints discovered
- Dev machine is Windows 11 (no Xcode, no Swift iOS SDK). Code cannot be compiled locally.
  Build path: XcodeGen `project.yml` + GitHub Actions macOS runner -> unsigned IPA -> sideload
  (Sideloadly / AltStore with free Apple ID, 7-day re-sign) OR a borrowed Mac / paid dev account.
- Target: iPhone Pro with LiDAR, iOS 18+ (Object Capture APIs need iOS 17+, LiDAR).

## Core idea
Two capture engines behind one UI, plus a shared selection + export layer.

### Engine A — "Guided" (Apple Object Capture)
- `ObjectCaptureSession` + `ObjectCaptureView`: Apple's guided capture (auto bounding box,
  coverage dial, flip prompts, LiDAR-assisted, auto shutter, quality checks).
- On-device `PhotogrammetrySession` on the captured image folder -> USDZ.
- Object isolation = Apple's bounding box (user adjusts by dragging); it crops reconstruction.
- Best default for "object on table" accuracy.

### Engine B — "Smart / prompted" (custom ARKit pipeline)
- `ARSession` with `ARWorldTrackingConfiguration`, `.sceneDepth` + `.smoothedSceneDepth`,
  plane detection, `sceneReconstruction = .mesh`.
- **Selection** (before capture):
  1. Voice or typed prompt (on-device `SFSpeechRecognizer`, `requiresOnDeviceRecognition`).
  2. `VNGenerateForegroundInstanceMaskRequest` -> candidate instances.
  3. Match instance to prompt: crop each instance, `VNClassifyImageRequest` labels,
     score vs prompt with `NLEmbedding` word similarity; fallback = tap-to-select;
     no prompt = instance nearest screen centre that rests on a horizontal plane.
  4. Lift 2D mask to 3D with LiDAR depth + intrinsics + pose; RANSAC/ARPlaneAnchor to remove
     support plane; largest cluster -> oriented 3D bounding box (gravity-aligned).
- **Capture**: auto-trigger keyframes by pose novelty (angle/translation thresholds),
  `captureHighResolutionFrame` (iOS 16+) for 12–48 MP stills, store depth (LiDAR),
  confidence, intrinsics, pose, gravity, and a per-frame object mask (instance mask ∩ projected
  3D box). Coverage UI = azimuth/elevation bins around the box.
- **Reconstruction**: `PhotogrammetrySession(input: [PhotogrammetrySample])` with
  `depthDataMap`, `objectMask`, `gravity`; request `.modelFile(url:detail:geometry:)` with
  `Geometry(bounds:)` = the 3D box -> crops table away. Metric scale from LiDAR.
- **Instant preview / fallback**: ARKit mesh anchors cropped to the box (cm accuracy, fast).

### Shared
- Project library (SwiftData or JSON on disk), QuickLook/RealityKit viewer, measure tool.
- Export: USDZ (native), OBJ / PLY / STL via `MDLAsset` round-trip; share sheet + Files app
  (`UIFileSharingEnabled`, `LSSupportsOpeningDocumentsInPlace`).
- **Pro export** for maximum accuracy offline: zip of full-res images + depth + poses +
  masks in Nerfstudio/COLMAP-compatible `transforms.json`, so the user can run
  Mac `PhotogrammetrySession` at `.full/.raw` detail, or 2DGS / Gaussian-surfel meshing
  on their NVIDIA PC.

## Accuracy levers
- High-res stills over video frames; locked exposure/focus per capture; many views (60–200),
  two passes (upright + flipped); LiDAR depth as metric prior; masks to stop background
  features polluting reconstruction; gravity for orientation; bounding box cropping.

## Open questions
- Can PhotogrammetrySession on iOS accept custom `PhotogrammetrySample` sequences, and which
  detail levels are allowed on-device?
- Is the voice-prompt matching via VNClassify + NLEmbedding good enough, or is an
  open-vocab Core ML detector (YOLO-World / OWL-ViT / Grounding DINO tiny) worth bundling?
- Should Engine A be the only engine at first (lower risk), with B added later?
