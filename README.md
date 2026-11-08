# ScanForge — iPhone capture and PC 3D reconstruction

ScanForge combines a native SwiftUI app (iOS 18+), a Windows/NVIDIA reconstruction
server and a browser interface. The source is one Git repository. Recordings,
installed tools, model weights and job outputs live separately under
`%USERPROFILE%\ScanForgeServer`.

## Workflows

| Workflow | Capture | Reconstruction |
|---|---|---|
| **Handheld — processed on your PC** | Recorded RGB, depth, calibration and motion; move the phone, the rigid object, or both | **BundleSDF is the default for new handheld jobs.** Segmentation/review precedes joint pose and surface reconstruction. |
| **Static PC photogrammetry** | Photos, ordinary video, or an exported native capture of a fixed object | COLMAP camera reconstruction, object masks/review, OpenMVS dense reconstruction and textured mesh |
| **Native Object Capture** | Apple's guided capture, with optional Find-object framing | On-device RealityKit photogrammetry at reduced detail; USDZ/OBJ and mesh export |
| **Reference scans** | Numbered native Object Capture sessions with the object fixed | Original images are retained; uploads queue while the PC reconstructs the shared collection |

The classic handheld route remains available for existing jobs and explicit
`hh_route="classic"` jobs. It separates pose estimation, geometric checks, scale,
dense reconstruction, meshing and evidence. Stored jobs retain their route;
jobs predating the route field use classic. Experimental recovery/refinement tools
are opt-in and do not run as additional default stages.

The current BundleSDF route is:

```text
ingest → masks → review → BundleSDF tracking/reconstruction → orient → export
```

The authoritative route definitions are in
[`handheld/stages.py`](server/scanforge_server/handheld/stages.py); defaults are in
[`config.py`](server/scanforge_server/config.py). See
[`docs/BUNDLESDF-ROUTE.md`](docs/BUNDLESDF-ROUTE.md) for the integration and its
deviations from upstream.

## Handheld capture

Choose **New scan → Handheld — processed on your PC**, select a workflow, tap the
target and complete preparation before scanning. Rear AVFoundation LiDAR is the
default depth source. ARKit scene depth and front TrueDepth remain experimental
options. Camera capabilities and the selected format are recorded at runtime.

The writer stores a versioned `scanforge-rgbd` bundle with RGB video, depth chunks,
timestamps, per-sample calibration, motion and checksums. Preparation is recorded
as well, so the saved recording can be longer than the scan phase. Capture stops
retain saved data; a `target_lost` stop describes tracking loss, not proof that the
object physically left the image.

Exposure ceilings are experimental options; legacy exposure remains the default.
The 8 ms comparison is promising capture evidence, not a validated default or a
physical-accuracy result. Read
[`docs/CAPTURE-INPUT-QUALITY.md`](docs/CAPTURE-INPUT-QUALITY.md).

Optional EdgeTAM segmentation, ICP preview and coverage directions are on-device
guidance. They do not supply the final backend pose trajectory. The paired PC
serves their Core ML packages. Sensor Lab records diagnostic captures without
automatically reconstructing them.

## PC server and inspection

Setup and processing commands are documented in [`server/README.md`](server/README.md).
The native app and web app use the same resumable upload and job API. Reconstruction
jobs and original observations are stored under
`%USERPROFILE%\ScanForgeServer\data\jobs\<job-id>`.

The browser provides mask review, job progress and result downloads. Handheld
BundleSDF exports include textured GLB/OBJ and geometry-only STL. Units and output
transforms are recorded in the report; depth-derived metres do not certify size
accuracy. Native on-device reconstruction has a separate USDZ/OBJ export path.

For read-only frame, mask, depth and point-cloud inspection:

```powershell
powershell -ExecutionPolicy Bypass -File server\scripts\open-pipeline-inspector.ps1
```

The launcher can start an inspector-only process that does not resume queued
reconstruction work. See [`docs/PIPELINE-INSPECTOR.md`](docs/PIPELINE-INSPECTOR.md).
Reference collection instructions are in
[`docs/REFERENCE-SCANS.md`](docs/REFERENCE-SCANS.md).

## Building and testing

The iOS project is generated from `project.yml` using XcodeGen. On a Mac:

```sh
brew install xcodegen
xcodegen generate
swift test
open ScanForge.xcodeproj
```

The GitHub Actions [build workflow](.github/workflows/build.yml) runs on macOS for
pushes to `main`, pull requests and manual dispatch. It runs pure Swift capture
policy tests, hosted iOS policy/recording-writer tests and a Release device build,
then publishes `ScanForge-unsigned.ipa`. Simulator tests do not exercise real
camera hardware or Object Capture.

After a successful published `main` build, Windows users can retrieve the IPA with
`scripts\update-phone.ps1`; the stable output path is `dist\ScanForge.ipa`.
Installation/signing uses Sideloadly and may require local user authentication.
For other branch builds, download the matching workflow artifact explicitly.

Server tests, from `server/` with its Python environment active:

```powershell
python -m pytest -q tests
```

The reference-catalog UI has a lightweight Node check from the repository root:

```powershell
node --test server/tests/reference-ui.test.cjs
```

GPU and synthetic reconstruction checks are separate from ordinary unit tests.
Their setup and limits are documented under `server/scripts/` and
`server/benchmarks/`.

## Project layout

```text
ScanForge/App                 iOS entry point
ScanForge/Models              projects, local persistence and reference upload queue
ScanForge/Find                optional Vision/prompt/speech framing assistance
ScanForge/Capture             Apple Object Capture flow
ScanForge/Reconstruct         on-device RealityKit reconstruction
ScanForge/Lab                 sensor sources, capture policies and RGB-D writer
ScanForge/Handheld            handheld capture flow, feedback and upload
ScanForge/Handheld/Live        optional EdgeTAM / ICP / coverage guidance
ScanForge/Export               native mesh/PC exports, transport and thumbnails
ScanForge/Views                library, workflow and result UI
server/scanforge_server        API, jobs and pipeline implementation
server/scripts                engine setup, runners and diagnostic tools
server/tests, server/benchmarks validation and evaluation
web                           browser capture, review, results and inspector
Tests                         Swift policy and recording tests
docs                          current designs, interfaces and experiment reports
dist                          generated/downloaded app builds (not source)
```

## Validation status

Real iPhone recordings, installed builds and successful hosted capture/writer tests
exist. This does not establish reconstruction accuracy. The reviewed in-hand duck
run has inconsistent BundleSDF poses and a distorted surface; the cause has not
been fully isolated or fixed. Registration warnings must be taken seriously even
when a job exports a model.

Physical RGB/depth alignment, cross-sensor comparison, complete pose coverage and
dimensional accuracy still need independent validation. Live coverage is heuristic;
metric units are not an accuracy certificate. Check model alignment and compare
several dimensions with real measurements before relying on an export.

Current capture and reconstruction evidence:
[`CAPTURE-INPUT-QUALITY.md`](docs/CAPTURE-INPUT-QUALITY.md),
[`CAPTURE-POSE-SUPPORT.md`](docs/CAPTURE-POSE-SUPPORT.md), and
[`DUCK-RECONSTRUCTION.md`](docs/DUCK-RECONSTRUCTION.md).
