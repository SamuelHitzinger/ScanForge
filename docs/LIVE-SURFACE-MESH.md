# Detailed live surface mesh — 2026-11-18

## Current status — suspended 2026-11-19

Live coverage is temporarily disabled in normal builds following another unsuccessful
phone test. Both the surface mesh and the older heuristic depth/direction overlay are
parked; saved enabled preferences and installed EdgeTAM models cannot activate them.
Their controls, model-install action, live panels and post-recording summary are hidden.
Normal capture does not construct either coverage pipeline or require its model download.
Preview, object selection, camera preparation, distance feedback and explicit Start
recording remain available.

The implementation, replay tools and tests are retained for future work. To expose the
experimental controls in a development build, add `SCANFORGE_EXPERIMENTAL_LIVE_COVERAGE`
to `SWIFT_ACTIVE_COMPILATION_CONDITIONS`, then explicitly select the desired overlay.
Neither overlay defaults on for a fresh install, even in that development build.
Previously saved opt-ins apply only when the development build flag is present.
Do not enable the flag in the normal distribution workflow until device validation passes.
The sections below describe the retained experiment, not the default capture experience.

The sparse point indicator did not meet the requested surface display. The replacement
uses measured, connected triangles with per-vertex view-diversity colours, a larger live
view and an expandable orbit/zoom view. Camera recording still uses the selected RGB
format; mesh resolution is independent of the 4032 × 3024 video.

## Implementation

- Native calibrated LiDAR sampling, up to 320 × 240, replaces the 80 × 60 grid **for
  meshing**. The pose/quality worker keeps its cheaper sampling. Exact own-frame object
  masks are required in-hand. Stationary mapping includes all valid depth in the frame,
  independent of the target ROI. No separate room workflow is added.
- Sparse signed-distance fusion uses 3 mm cells for in-hand and close standing objects
  (locked focus at most 0.6 m); larger stationary scenes use 2 cm cells. This is cell
  spacing, not measured sensor accuracy. A narrow occupied band preserves both sides
  of an 8 mm synthetic plate; an unconstrained symmetric band failed that check.
- Shared marching-tetrahedra edge vertices form an indexed surface. Every cube corner
  requires two measured frames. There is no hull, learned shape prior, smoothing that
  fills holes, or fabricated backside. Unknown measured regions stay grey.
- Red/yellow/green retain the existing qualified view-diversity meaning. Repeated pixels
  or frames cannot create independent views. Focus uses axial distance, consistent with
  the calibrated camera policy. Motion quality remains the existing ROI proxy, not a
  per-triangle sharpness measurement. Colour is not reconstruction completeness.
- A separate single-flight utility worker accepts at most roughly 3 depth packets/s.
  It never retains RGB pixel buffers or waits on the recorder/pose queue. Raw depth and
  exact masks are retained for pose-corrected rebuilding: at most 180 packets and 64 MiB
  of sensor data. Corrections are matched by exact timestamp. Rebuilds remain possible
  after retention fills. Local BA corrections are exposed; global loop closure is not.
- Close meshes cap at 600,000 voxels/180,000 triangles; larger stationary scenes at
  1,200,000 voxels/600,000 triangles. Capacity is reported in metadata and the UI. The
  live map freezes retained extent at its packet/byte limit and asks for another pass.
  Drop/thermal disable and recording stop also stop mesh work without joining it.
- The renderer uses indexed positions, normals and colours in SceneKit. The old preview
  dots are removed. Geometry is shown in its own persistent 3D view, avoiding stale
  projection onto a newer moving-object image. The enlarged view supports orbit, zoom
  and triangle edges. [Apple geometry sources](https://developer.apple.com/documentation/scenekit/scngeometrysource)
  and [camera controls](https://developer.apple.com/documentation/scenekit/scnview/allowscameracontrol).

## Measurements and limits

The actual production Swift fusion was replayed on Build 16's raw-derived rectified
depth and forward-only EdgeTAM mask journal, using saved causal Swift object poses.
No reference pose was supplied to fusion. The below numbers are from the final narrow
occupied-band implementation. Focus/motion grading was not replayed: all grades in
these exports are unknown, and the pictures use neutral shading.

| Same first 5 seconds, 13 depth packets | Coarse comparison | Detailed mesh |
|---|---:|---:|
| Sampling width | 80 | 320 |
| Cell size | 10 mm | 3 mm |
| Valid sampled points | 3,382 | 53,145 |
| Connected triangles | 676 | 8,394 |
| Vertices | 429 | 5,006 |
| Host integration median | 0.35 ms | 4.87 ms |

The complete 60 s replay fused 148 packets into 28,849 triangles and 16,039 vertices,
without hitting capacity. Host integration median was 5.08 ms; final extraction was
35.04 ms. These are PC CPU timings, excluding the iOS calibration sampler, renderer,
segmentation and recording contention. They do not establish phone performance.

Tests verify connected edge sharing, measured holes, averaging depth noise, rejecting
invalid inputs, capacity bounds, independent-view counting, preservation of a 12 mm
sinusoidal relief, and preservation of the 8 mm plate's two faces. The real mesh worker
is compiled in the Linux geometry harness with platform stubs; it verifies native-depth
meshing, exact pose rebuilding even at retained-frame capacity, and stop behaviour.

The existing in-hand tracker still has material full-turn drift. A local frame-to-model
alignment comparator improved Build 16's position p90 from 11.81 to 6.24 cm on the same
17 PC-reference matches, but worsened Fixture B from 4.47 to 4.79 cm and its endpoint
rotation from 14.88° to 31.92°. That experiment used the earlier symmetric-band core.
It is **not enabled in the app**. This work improves surface detail and presentation;
it does not settle the outstanding in-hand global tracking/coverage accuracy gate.

Apple SDK compilation and iPhone testing are still required. Neither a PC mesh image
nor a passing portable test is a phone screenshot or a no-dropped-frames result.

## Reproduce

Run with release Swift on Linux/WSL or macOS. `PACKED` is produced by
`research/object_swift_replay.py pack`; `TELEMETRY.jsonl` is its actual Swift tracker run.

```sh
python3 server/scripts/coverage/surface_mesh_replay.py PACKED TELEMETRY.jsonl mesh.json \
  --duration 5 --voxel .003 --width 320
python3 server/scripts/coverage/surface_mesh_replay.py PACKED TELEMETRY.jsonl coarse.json \
  --duration 5 --voxel .01 --width 80
python server/scripts/coverage/render_surface_mesh.py coarse.json mesh.json --output comparison.png
python3 server/scripts/coverage/swift_replay.py run
```

The wrapper records source and pose hashes. The renderer requires NumPy/Matplotlib;
its colours are explicitly neutral. `--local-alignment-research` is a rejected
comparison arm, not production behaviour. Device verification is in the
[phone protocol](CAPTURE-PHONE-PROTOCOL.md#6-detailed-surface-mesh).

## Verification status — 2026-11-18

- Portable Swift: 68 passed. The pre-existing Linux-only
  `CalibratedDistanceTests.testCornerCentreBoundaryAndFloatMetadata` NSNumber/CGFloat
  bridge failure was excluded; Apple-platform CI must run the complete package.
- Full server suite: 880 passed, 6 skipped; the subsequently added mesh-source diagnostic
  test passed with all six `test_check_capture.py` tests.
- Actual mesh/geometry worker harness and capture admission/join harness passed.
- Read-only Sol review and the main review resolved retained-capacity rebuilding,
  bounded retained sensor bytes, and clearing old renderer geometry on an empty rebuilt
  mesh. The requested Claude planning/review was unavailable because its weekly quota
  was exhausted; no cross-provider review is claimed.
- Cached nine-case reconstruction audit: 3 passed, 6 failed, unchanged from the
  pre-mesh audit. No reconstruction implementation or result was altered or rebaselined.
- iOS source parsing passed. Apple SDK type checking, SceneKit rendering, phone heat,
  memory and recording-drop tests remain pending. GitHub remote access still fails
  with `Could not resolve host: github.com`; no new IPA was built for this change.

## Drift correction — 2026-11-19

This section supersedes the earlier statement that global corrections are unavailable.
The in-hand mesh now has a separate appearance-revisit worker and a bounded metric
pose graph. Local tracking retains its original coordinate frame. The mesh keeps each
raw pose and applies the graph's interpolated correction before rebuilding retained
depth packets, including after packet capacity is reached. Repeated publications do
not apply the same correction twice.

The worker copies up to 1280×960 luma from the exact writer-admitted RGB frame, at most
2.5 times/s and only while ready. Calibration, SIFT, matching and graph solving run
on its own single-flight utility queue. OpenCV's internal parallelism is limited to one
thread before feature work starts. It retains at most 160 sparse frames, each with at
most 500 features; it does not retain camera pixel buffers. Detection uses the
masked object's bounding rectangle with context. The descriptor budget is applied
after masking, so background features cannot consume it. OpenCV is pinned to
[4.12.0](https://github.com/yeatse/opencv-spm/tree/4.12.0), whose package pins its
binary checksum. The same C++ feature code runs in the replay and phone bridge.

Matches require mutual descriptor agreement, at least 12 distinct physical feature
locations, spatial support, metric depth agreement, and forward/backward image
checks after pose refinement. Duplicate SIFT orientations cannot count as independent
points. One strongest verified revisit is admitted per event. The graph measures
translation at the observed object patch, alongside rotation; independently weighting
camera-centre translation produced a better-looking path but worse surface alignment
and was rejected. An optimizing step alone is not treated as correspondence evidence.

### Measured on the original Build 16 recording

The C++ frontend used original higher-resolution RGB, the existing forward-only
EdgeTAM mask journal, and measured depth. The actual Swift graph ran chronologically
on saved causal Swift local poses. Reference poses were read only afterward for
scoring. No fitted reference poses or known shape entered estimation or meshing.

| Metric, same 60 s recording | Previous tracker | With verified revisits |
|---|---:|---:|
| Endpoint camera-position drift | 19.58 cm | 1.89 cm |
| Endpoint rotation drift | 80.07° | 8.72° |
| Position p90 over 69 reference views, final rebuilt map | 15.14 cm | 4.51 cm |
| Rotation median, final rebuilt map | 34.93° | 8.69° |
| Independent surface-pair median, 558 correspondences | 5.064 mm | 4.877 mm |
| Independent surface-pair p90 | 9.808 mm | 9.727 mm |
| Independent viewing-angle error p90 | 23.99° | 15.94° |

Six long revisits passed the production checks. At 640×480, none passed the same
checks; increasing real image detail made the difference. The independent surface
set has 23 candidate pairs but only one stricter pair, and mainly checks earlier
views; it does not establish full-surface accuracy. The 22 s Fixture B replay found
no revisit and left its 220 poses unchanged (its existing endpoint error remains
5.57 cm / 14.53°). Synthetic tests independently exercise verified loops and invalid
matches, including actual textured images rotated by 60° and 180°.

Final corrected fusion produces 22,112 triangles from the same 148 native-depth
packets, versus 28,849 before correction. These counts are not completeness scores.
The comparison at `dist/coverage-preview/drift-mesh-comparison.png` uses actual Swift
fusion, with neutral shading because focus/motion grading was not replayed.

On the host with one OpenCV thread, cropped feature detection took 8.60 s and all
matching 36.05 s across 148 events; the largest graph solve took 70.44 ms. Its matches
and key journal were byte-identical to the earlier unrestricted-thread run. The sparse
archive is bounded to about 42.6 MB, but measured whole replay peak RSS was 241 MiB because SIFT also
needs temporary image pyramids. These are CPU-host measurements, not iPhone timing
or memory results. No change to recording resolution, cadence, exposure, or PC
reconstruction was made by this drift fix.

### Remaining validation

This reduces measured drift; it does not make tracking exact or correct it before
recognizable surfaces return. Unobserved areas remain empty. Ambiguous appearances
can still prevent a revisit, and a lost local track still requires a new recording.
Phone heat, memory, rendering, and recording contention require a real device scan.
The app continues to pause coverage on thermal/drop conditions.

Portable Swift: 81 tests passed, excluding the same pre-existing Linux-only
NSNumber/CGFloat assertion. The actual mesh harness additionally checks global
correction at retention capacity and repeated-revision idempotence. C++ self-tests,
the capture admission/join harness, and all seven capture diagnostic tests pass.
The complete server suite passed 882 tests with six skips.
The cached reconstruction audit remains 3 pass / 6 pre-existing failures, unchanged.
Astra planning and read-only Sol review were completed; the review's capacity-copy
waste was fixed. Claude cross-provider review remains unavailable due to its quota.

Replay entry points: `swift/ObjectGraphReplay.swift` under `server/scripts/coverage/`;
`research/revisit_highres_pack.py`, `research/revisit_core_replay.cpp` and
`research/object_loop_replay.py` are archived (tag `archive/pre-cleanup-2026-11-30`). Online-at-emission
and final rebuilt pose arrays are exported separately. Evidence is recorded in
`server/scripts/coverage/evidence/object-drift-20261119.json` (archived).

### Apple build verification — 2026-11-19

[GitHub build 44419811547](https://github.com/SamuelHitzinger/ScanForge/actions/runs/44419811547)
passed at source commit `4b96fcf`: all 82 pure Swift tests on macOS, all 82 policy
tests and nine hosted recording tests on the iOS simulator, and the unsigned Release
device build. Earlier Apple compiler errors were resolved with explicit CoreGraphics
imports and simpler typed numeric expressions in tests; no assertions were removed.

The downloaded IPA is `dist/ScanForge-coverage-4b96fcf.ipa`, version 0.1.0 build 28.
Its ZIP integrity, device platform, bundle identifier and included OpenCV framework
were checked. SHA-256: `bb6307d9ea40cc771146f80c58bf9c320b205e31dba7abc53578503827426379`.
The frozen print-benchmark `dist/ScanForge.ipa` is preserved. This supersedes the older
network/build limitation above; physical iPhone rendering, heat, memory and recording
contention checks remain unmeasured.
