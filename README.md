# ScanForge — accurate 3D scans of objects with your iPhone

ScanForge has two parts:

- **ScanForge Web + PC server** (no app install). Open a web page on the iPhone, say or type
  what to scan ("the blue mug"), take photos or a video, and your Windows PC (NVIDIA GPU) does
  the rest:
  - AI isolation of that object (Grounding DINO + SAM 2.1, made consistent across all photos with 3D geometry)
  - full-detail photogrammetry (COLMAP + OpenMVS)
  - real-world scale from the printable ScanForge scale sheet
  - a textured model to view in AR or download (GLB, OBJ, STL in mm, PLY)

  See [`server/README.md`](server/README.md) and [`docs/WEB-PLAN.md`](docs/WEB-PLAN.md).
- **Native iOS app** (below). It uses LiDAR with Apple Object Capture, and "Send to my PC" pushes
  its capture to the same server, where the iPhone's motion tracking supplies metric scale.

## Native iOS app

Native iOS app (Swift/SwiftUI, iOS 18+) for **LiDAR iPhones/iPads** (iPhone 12 Pro or newer Pro).

1. **Find object** (optional): say or type what to scan ("the blue mug"), or tap it, or let it
   pick the object resting on the table nearest the centre. On-device Vision segmentation +
   speech; it highlights the object and guides you to centre it.
2. **Capture**: Apple Object Capture (guided, LiDAR-assisted, photos with depth + gravity),
   multiple passes, optional flip for the underside. The table is excluded by the object box.
3. **Build**: on-device photogrammetry → textured **USDZ** + **OBJ**.
4. **Download**: USDZ, OBJ (zip), **STL / PLY in millimetres** (verified after writing), share
   sheet / Files app (all projects are also visible in Files → On My iPhone → ScanForge).
5. **Maximum accuracy**: *Export for PC* produces a RealityScan-ready zip (full-res JPEGs per
   pass, optional `*.jpg.mask.png` masks, manifest, README). Reconstruct on a Windows PC.

Why this design: see [`docs/PLAN.md`](docs/PLAN.md). In short, published studies put phone-LiDAR
meshes at about 1–3 cm error, while photogrammetry reaches sub-cm. So photogrammetry is the core
and LiDAR supplies scale and robustness. The iPhone can only build Apple's `.reduced` detail
level, so full detail comes from the PC route.

## Updating the app on the iPhone (day to day)

The project lives in `C:\Users\samue\ScanForge` (pushed to GitHub `SamuelHitzinger/ScanForge`).
1. Commit and push changes. GitHub Actions builds the app; every build gets its own build
   number (shown in Settings → General → iPhone Storage → ScanForge).
2. `powershell -ExecutionPolicy Bypass -File scripts\update-phone.ps1`. It waits for that build
   and puts it at `dist\ScanForge.ipa`, which is always the same path.
3. Plug in the iPhone, close ScanForge on the phone, and press **Start** in Sideloadly. That same
   file stays selected, so Start is all it takes. Do the same every 7 days to renew the free
   signature.

## Building it from Windows (no Mac needed)

iOS apps must be compiled with Xcode on macOS. Two options:

### A. GitHub Actions (free) + Sideloadly
1. Push this folder to a GitHub repository (private is fine).
2. The workflow `.github/workflows/build.yml` runs on a macOS runner and runs XcodeGen, then
   `xcodebuild`. It uploads **ScanForge-unsigned.ipa** as an artifact (Actions → run → Artifacts).
3. On Windows, install **iTunes from apple.com** (not the Microsoft Store version) and **Sideloadly**.
4. Connect the iPhone, drag the IPA into Sideloadly, and sign in with your Apple ID. The free
   account signature lasts 7 days; re-sideload after that.
5. On the iPhone, open Settings → General → VPN & Device Management and trust your Apple ID.
   On iOS 16+ also enable Settings → Privacy & Security → Developer Mode.

### B. Any Mac with Xcode 16+ (or 26)
```
brew install xcodegen
xcodegen generate
open ScanForge.xcodeproj   # set your Team under Signing, run on the iPhone
```

Object Capture does not run in the Simulator. Use a real LiDAR device.

## Using it well
- Matte, textured, rigid objects; diffuse light; walk slowly; 2–3 heights; flip if rigid.
- For a trustworthy size: place a ruler nearby. Check 2–3 dimensions with calipers.
- STL is geometry-only, in mm, Z-up. Inspect it in your slicer before printing.

## Project layout
```
project.yml                  XcodeGen spec (bundle id com.scanforge.app, iOS 18)
ScanForge/App                entry point
ScanForge/Models             project model + on-disk store (Documents/Projects/<id>)
ScanForge/Find               Find-object step: Vision instance masks, prompt matcher, speech
ScanForge/Capture            ObjectCaptureSession wrapper + UI
ScanForge/Reconstruct        PhotogrammetrySession (USDZ + OBJ, .reduced)
ScanForge/Export             STL/PLY writer (mm, verified), PC export zip, thumbnails
ScanForge/Views              library, new scan, flow, detail/export, tips
ScanForge/Lab                Sensor Lab + the shared RGB-D recorder (scanforge-rgbd v1 bundles)
ScanForge/Handheld           handheld capture flow, coordinates, feedback, upload
ScanForge/Handheld/Live      Phase 2 live guidance (EdgeTAM, ICP preview, coverage, benchmark)
server/                      PC server; handheld route in server/scanforge_server/handheld
docs/                        research-driven plans and their revisions
```

## Status / limitations
- Written on Windows without a compiler, so **the first CI build is the first compile**.
  Expect possible small fixes.
- Not yet tested on a device. Camera handoff, thermal behaviour and export fidelity need a
  real-phone test before relying on it.
- Prompt matching is heuristic (Vision labels + word embeddings + colour). It says when it's
  unsure and always lets you tap. Object Capture's own box is what actually defines the scan.

## Handheld scanning (move the phone, the object, or both)
Designed in [`docs/HANDHELD-PLAN.md`](docs/HANDHELD-PLAN.md) (interfaces:
[`docs/HANDHELD-IMPL.md`](docs/HANDHELD-IMPL.md); deviations: plan §13).
- **Phone:**
  - New scan → *Handheld — processed on your PC*.
  - Tap the object, hold it upright for 2 s, then move the phone and/or the object
    (regrips and set-downs are fine) for up to 60 s.
  - Send to PC, which resumes after a relaunch.
  - Live guidance (EdgeTAM mask, ICP preview, "show this side") turns on when the PC
    serves the converted models.
  - Sensor Lab (Library → Sensor Lab) records raw RGB-D for the sensor experiments.
- **PC:** a `handheld` job route:
  1. ingest
  2. masks + review
  3. poses (masked COLMAP; BundleSDF optional)
  4. geometric identity check + second review
  5. scale (§8: metric only with a depth calibration)
  6. orient
  7. dense
  8. mesh
  9. evidence
  10. export

  The web viewer shows an evidence-coloured model and the scale status.
- **Status:** synthetic benchmarks only. Nothing has been recorded on the phone yet, so
  every real-data gate (E0 sensor test, real E1/E2/E3, device tests) is *pending real data*;
  see `server/README.md` for what to record.

Custom masks fed into on-device reconstruction, Apple Foundation Models prompt parsing (iOS 26),
open-vocabulary Core ML detector (e.g. EdgeSAM / YOLOE), mask review UI, GLB export,
Gaussian-splat preview.
