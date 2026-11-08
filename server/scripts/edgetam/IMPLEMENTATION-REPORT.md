# Phone live-guidance implementation handoff

This implementation is **not device-validated or iOS-compiled**. Windows cannot do the
requested macOS/Xcode CI build; no commit or push was made. The previous Phase 1 CI
success is not evidence that these new Swift files compile. No device benchmark results
have been invented.

## Delivered code

- `ScanForge/Handheld/Live/LiveModelStore.swift`: authenticated model discovery/download,
  bounded ZIP_STORED extraction with path/CRC/tree-hash checks, async Core ML compilation,
  persistent compiled cache, whole-set installed marker.
- `ScanForge/Handheld/Live/LiveSegmenter.swift`: four actual model interfaces, CPU+GPU
  loading, native-image preprocessing, immutable tap seed, conditioning/recent/pointer
  memory banks, asynchronous single-flight inference, frame drops, mask capture time and
  stage timing. Rejected predictions stop memory updates; masks are never recorded.
- `ScanForge/Handheld/Live/DepthICP.swift`: sampled masked depth, surface normals,
  projective point-to-plane least-squares registration, residual/inlier/observability
  gates, camera-to-object accumulation and a bounded voxel-filtered preview cloud.
  Loss freezes reference, pose and cloud; three valid registrations to the last trusted
  reference are needed to resume. No identity assignment from motion alone.
- `ScanForge/Handheld/Live/CoverageMap.swift`: equal-area spherical direction bins,
  dwell threshold, approximate direction prompts, Canvas map and point preview.
  Directions follow the existing HandheldCoordinates portrait/mirror boundary.
- `ScanForge/Handheld/Live/LiveGuidance.swift`: independent single-flight segmentation
  and ICP scheduling, capture/depth ownership, age gating, snapshots and counters.
- `ScanForge/Handheld/Live/SelfieCaptureSource.swift`: synchronized TrueDepth colour/depth
  source using the existing Lab writer/calibration/motion path. Native pixels stay
  unmirrored, preview is mirrored, camera_position is front. Fixed focus is represented
  separately from a successful focus lock.
- `ScanForge/Handheld/Live/LiveBenchmarkView.swift`: real 180-second recording, one-second
  FPS/stage-latency/mask-age/drop/thermal/battery samples, saved `benchmark.json` and
  manifest copy under Documents/Lab, normal Lab bundle upload via PCServerClient.
- Small integration edits: `HandheldCaptureModel.swift`, `HandheldCaptureView.swift`,
  `HandheldFeedback.swift`, `HandheldRecording.swift`. Guidance defaults off until models
  are installed, honours the toggle, and uses the existing ROI tracker as fallback.
  Experimental TrueDepth is hidden behind its default-off E0 setting.
- `server/scanforge_server/models_route.py`; one router inclusion line in `app.py`;
  `server/tests/test_hh_models_route.py`.
- `server/scripts/edgetam/{convert,fetch_community,inspect_contract,verify_downloads}.py`,
  `edgetam_contract.json`, README, this handoff and logs.

No docs/, Lab files, PCServer files, Python reconstruction modules, or other builders'
files were edited by this implementation. Shared-checkout changes outside this list
belong to the other builders.

## Conversion, assets and I/O

The actual source conversion succeeded twice. The pinned official exporter produces
image, prompt and mask-decoder packages (10,025,550 / 2,131,796 / 10,319,512 bytes).
Its missing video-memory export is handled by reusing the licensed community four-model
port, whose packages are installed in `C:\Users\samue\ScanForgeServer\data\models\`.
The four packages including attribution total **54,777,602 bytes**. Exact component
sizes, revisions, SHA checks, initial failure, conversion log, environment inventory,
commands and removal instructions are in [README.md](README.md) and `logs/`.

The full actual I/O schema is [edgetam_contract.json](edgetam_contract.json), extracted
from the model protobufs. Key contract: RGB8 1024x1024 native unmirrored image; float16
feature/mask/memory tensors; int32 point labels; one conditioning + six recent 512x64
memories, sixteen 256-element pointers, 3648 attention tokens, 1792 rotary weights.
The seed is expressed in native_norm; Vision's lower-left box conversion remains in
HandheldCoordinates. Core ML's mask raster is top-left, and is not passed through a
Vision box flip. Device parity of memory ordering/temporal positions/rotary weights
remains required.

## Verification

- Model-route tests: **10 passed, 1 skipped**; the skip is the actual symlink case because
  Windows denied unprivileged symlink creation. Portable case-sensitive tree ordering,
  auth, traversal, missing/incomplete packages, stored ZIP contract, CRC and revision
  changes are tested. Log: `evidence/models-route-tests.txt`.
- Real four-model API smoke: all four packages listed and downloaded through TestClient;
  Python ZIP CRC verification returned no bad entries for every archive.
- Downloaded asset inventory and package manifest references: passed; see
  `evidence/community_result.json`.
- Tree-sitter parsed all 14 Handheld Swift files without syntax errors. This is explicitly
  **not Swift typechecking, SDK validation or an iOS build**.
- `git diff --check`: passed for tracked edits.
- Final full server suite: **734 passed, 26 skipped in 223.63 seconds**, exit code 0,
  using the requested Windows server interpreter and `-m pytest -q tests` from server/.
  The complete output is in `evidence/server-suite.txt`. Earlier runs while builders were editing reported 691 passed/23 skipped/
  2 failures, then 719 passed/26 skipped/1 failure. Failures were in BundleSDF fixtures and
  source-provenance assertions, outside the assigned files. The BundleSDF/runner cases
  passed on isolated rerun; geometric-check provenance failures varied by parameter.
  `provenance.code_version()` hashes every server-package Python file, so concurrent
  source edits can invalidate an in-flight stage (an identified mechanism, not proof
  that every observed failure had that cause). No unrelated test was weakened.

## Compile-risk checklist for the CI owner

These are the API/generic/concurrency sites to inspect if CI rejects the new Swift.
Public Core ML APIs were checked against Apple's documentation; none uses a third-party
Swift package or Swift 6-only language feature.

| File:line | Why it needs the actual SDK/compiler |
|---|---|
| Live/LiveModelStore.swift:65 | `try await MLModel.compileModel(at:)` overload resolution; async form documented by Apple. |
| Live/LiveModelStore.swift:91 | Foundation Data slicing, FileHandle streaming, CryptoKit revision/CRC extraction; syntax-only checked, ZIP execution awaits iOS. |
| Live/LiveSegmenter.swift:47 | Task.detached to serial queue; MLModel instances cross the task/queue boundary. Swift 5 mode is intentional; Swift 6 strict Sendable diagnostics differ. |
| Live/LiveSegmenter.swift:53 | `MLModel.load(contentsOf:configuration:)` async overload and `.cpuAndGPU`. |
| Live/LiveSegmenter.swift:197 | `MLDictionaryFeatureProvider(dictionary:)` bridges `[String: MLFeatureValue]` to `[String: Any]`; prediction returns protocol existential. |
| Live/LiveSegmenter.swift:208 | `.float16` MLMultiArray and Float16 bit-pattern/pointer operations; raw contiguous input arrays, stride-checked output fast path. |
| Live/LiveGuidance.swift:80 | Background snapshot callback; every UI recipient explicitly hops to MainActor. |
| Live/DepthICP.swift:102 | `UnsafeRawBufferPointer.loadUnaligned`; already used by the existing capture code, but not compiled here. |
| Live/DepthICP.swift:174 | simd quaternion/matrix constructors and mixed SIMD3/SIMD4 overload inference. |
| Live/CoverageMap.swift:52 | SwiftUI Canvas rendering and SIMD point-cloud reduction in a ViewBuilder/Canvas closure. |
| Live/SelfieCaptureSource.swift:51 | AVCapture rotation/mirroring, depth synchronizer, intrinsic attachment APIs; patterned after existing compiled Lab source. |
| Live/SelfieCaptureSource.swift:69 | Reuse of internal Lab static focus/lock/calibration helpers and inherited designated initializer. |
| Live/LiveBenchmarkView.swift:8 | MainActor @Observable model with capture callbacks, finite writer-close retention and Task closures. |
| Live/LiveBenchmarkView.swift:184 | `Task.detached` calling existing `nonisolated LabStore.zip`; async existing PCServer upload. |
| HandheldCaptureModel.swift:137 | Weak pipeline callback capture, Observable state publication via MainActor Task. |
| HandheldCaptureModel.swift:370 | Awaiting throwing detached model installation from the MainActor UI task. |

References: [async compileModel](https://developer.apple.com/documentation/coreml/mlmodel/compilemodel(at:)),
[MLModel loading](https://developer.apple.com/documentation/coreml/mlmodel/load(contentsof:configuration:completionhandler:)),
[float16](https://developer.apple.com/documentation/coreml/mlmultiarraydatatype/float16),
[dictionary provider](https://developer.apple.com/documentation/coreml/mldictionaryfeatureprovider/init(dictionary:)).

## Real-device gates and deviations

1. **Sensor Lab navigation**: LabView.swift is outside the explicit allowed files. The
   benchmark is reachable from Handheld intro -> Live guidance, and writes/uploads Lab
   recordings. The owning builder must add `NavigationLink("Sustained live benchmark")
   { LiveBenchmarkView() }` to the Sensor Lab list. This requirement remains incomplete.
2. **No iOS compile/push**: CI needs the user's approved push by the parent builder. No
   first-time compile guarantee can be established on Windows.
3. **No source rebuild of the community video split**: public conversion source for that
   split was not present. Official three-model conversion was really run; video packages
   are pinned licensed reuse. No independent Core ML/PyTorch video parity is claimed.
4. **ICP is a preview**: native calibrated depth is sampled without on-phone distortion-LUT
   rectification. Low-inlier/high-residual/unobservable fits freeze. Test small objects,
   sparse LiDAR edges, false lock on hands, symmetry, regrips, timestamp pairing, accumulated
   drift and three-frame re-lock. Cloud is capped at 12,000 voxels, 3 mm preview spacing.
5. **Coverage is heuristic**: direction bins, not surface completeness. It freezes on ICP
   loss instead of substituting phone attitude (which cannot observe an independently
   rotated object). Prompts are relative to seed portrait axes, not measured object top.
6. **Segmentation loss**: rejected predictions freeze memory, discard the usable mask and
   require a retake/new seed. ICP alone can re-lock against its last trusted reference;
   the phone does not silently reassign object identity. IoU/area/age gates are provisional.
7. **TrueDepth pending E0**: test front camera availability, fixed/auto focus, calibration,
   RGB/depth timing and alignment, all basis-vector/orientation/mirror cases, exported seed
   round-trip and recorded `camera_position=front, mirrored=false`. The preview is mirrored
   using HandheldCoordinates; native pixels are deliberately not mirrored.
8. **Sustained A18 Pro run pending**: run 180 seconds on the iPhone 16 Pro Max. Report actual
   FPS/latency/age/drop distributions with thermal and battery traces; the authors' 16 FPS
   reference is a lower-bound planning figure, not this implementation's measurement.
   Benchmark samples record whether segmentation/ICP actually ran. Without models the
   report explicitly identifies the capture+ROI+ICP fallback. At critical thermal state
   the benchmark saves a partial run; Phase 1's existing serious-thermal stop is unchanged.
9. **On-phone runtime checks**: package compilation with bundled LICENSE/NOTICE, cache
   reinstall after an OS-invalidated compiled model, interrupt/install retry, masked-depth
   alignment, memory order, point seed pixel centers, no masks in bundles, UI performance,
   Lab reload/recovery and a real authenticated upload. All remain device work.
