# Detailed live surface mesh — 2026-11-18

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
