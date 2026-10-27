# ScanForge — final plan (after research + 2 Astra rounds)

## Accuracy strategy (evidence-based)
- Phone LiDAR meshes are ~1–3 cm accurate (Luetzenburg 2021, Costantino 2022, Hamdan 2026);
  photogrammetry reaches sub-cm (EGU25-7731, Grobler 2025). So the geometry core is
  **photogrammetry**, with LiDAR supplying metric scale + help on low-texture objects. Apple's
  Object Capture does exactly this and stores LiDAR depth/gravity/poses in each HEIC.
- On iPhone, `PhotogrammetrySession` only supports `.reduced` (<50k triangles, 2K textures).
  For maximum accuracy the same capture is exported for desktop reconstruction. The user has
  no Mac but has an NVIDIA PC → **RealityScan (Epic, free)** is the max-accuracy path.

## Pipeline
1. **Find object (optional)** — own ARSession. Voice (on-device `SFSpeechRecognizer`), typed
   prompt, tap, or auto ("object resting on the table nearest the centre").
   Candidates = `VNGenerateForegroundInstanceMaskRequest` instances; prompt matching =
   `VNClassifyImageRequest` labels + `NLEmbedding` similarity + colour words. Has explicit
   **ambiguous / no match** states, tap override, Skip, and a mandatory Confirm. It only guides
   framing; ARSession is fully torn down before capture, and the UI says "confirm the object
   again" because the selection cannot be transferred to Object Capture.
2. **Capture** — `ObjectCaptureSession` + `ObjectCaptureView` (guided, LiDAR-assisted).
   Detect → user adjusts box → capture → after each completed pass: flip (disabled when
   `.objectNotFlippable`), another pass at a different height, or finish. Checkpoint dir on.
   "Also capture for PC" toggle = `isOverCaptureEnabled` (extra shots only help desktop recon).
3. **Reconstruct on device** — folder input (keeps Apple's embedded bounding box + automatic
   masking), `.reduced` USDZ + OBJ (two requests; OBJ failure non-fatal; USDZ kept if session
   fails later), checkpoint reuse, optional `featureSensitivity = .high` for low-texture objects.
4. **View + export** — QuickLook (object + AR at real scale), approximate dimensions,
   USDZ, OBJ (zip), **STL/PLY written by our own code in millimetres, Z-up**, re-read and
   verified (non-empty, dimensions match), labelled "geometry only, untextured".
5. **Export for PC** — zip: `pass_N/IMG.jpg` (full-res, orientation baked, EXIF kept) +
   optional `IMG.jpg.mask.png` (RealityScan's automatic layer convention; white = object),
   `manifest.json` (sessionID, scanPassID, intrinsics/pose/gravity as *approximate metadata in
   original-HEIC coordinates*), `originals/` HEICs outside the import tree, and a README with
   the RealityScan workflow incl. scale constraints + independent dimension checks.

## Deferred (documented as roadmap)
Custom masks fed to on-device recon, explicit crop transforms, Foundation Models prompt parsing,
open-vocab Core ML detector (EdgeSAM / YOLOE), custom RAW capture, Gaussian splats, Mac CLI,
mask review UI.

## Build
Windows host → GitHub Actions macOS runner (XcodeGen + xcodebuild, unsigned) → IPA →
Sideloadly (free Apple ID, 7-day re-sign). Device testing required before claiming reliability.
