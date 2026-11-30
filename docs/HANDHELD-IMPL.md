# Handheld scan: implementation contract

Implements the archived `HANDHELD-PLAN.md` (the v1 design, see ARCHIVE.md; section numbers below refer to it). This file pins
the interfaces that the parts are built against. It is not a second design. If a part must
deviate from the plan, the deviation goes into the plan's §13 "Deviations" (with the reason)
and the code says so in a comment.

Conventions used everywhere:
- Python 3.12, numpy 2.2, opencv-contrib 4.12, open3d 0.20, trimesh 5.2, torch 2.11 cu128,
  transformers 5.21 (has `Sam2VideoModel`, `Sam2VideoProcessor`, `EdgeTamVideoModel`,
  `Dinov2Model`). Server venv: `C:\Users\samue\ScanForgeServer\venv\Scripts\python.exe`.
  Tests: `cd server && python -m pytest -q tests` (must stay green; GPU/COLMAP/Blender-only
  tests are marked `@pytest.mark.slow` and skipped unless `SCANFORGE_SLOW=1`).
- Camera frame: OpenCV (x right, y down, z forward). `T_CO` maps object points to camera:
  `x_C = R x_O + t`. 4×4 matrices are stored row-major as 16 floats.
- Image pixels: origin at the top-left pixel's *centre* is (0, 0) (COLMAP puts the first
  pixel centre at (0.5, 0.5); the COLMAP exporter adds 0.5 to the principal point and to
  feature coordinates, the importer subtracts it). Coordinates are in the sensor-native
  landscape image (never rotated for display, never mirrored). Normalised coordinates span
  the whole image: `u = (x + 0.5) / width`, inverse `x = u * width - 0.5` (same for y).
  This is the only normalised space stored in bundles and APIs (`native_norm`, top-left
  origin). Vision uses a lower-left origin. The phone converts at one boundary
  (`HandheldCoordinates.swift`): for an orientation-matched image, a point is
  `v_top = 1 - v_vision` and a box is `y_top = 1 - y_vision - height`. The preview's
  rotation, mirroring and aspect-fill crop are undone there too. This is tested with
  asymmetric points and boxes for both cameras.
- Frame IDs are the bundle's `id` (stable, consecutive). Working file names use
  `f_{id:06d}`.
- Every stage reads and writes files inside the job folder only and is resumable
  (`stages/<name>.done` markers, as in the static pipeline).

## 1. Module map and owners

```
server/scanforge_server/handheld/
  bundle.py        reader + verifier for scanforge-rgbd v1 (lab and handheld)         [bundle]
  synthetic.py     CPU procedural RGB-D scenes -> real bundles + ground truth          [bundle]
  adapter.py       §3 input adapter: frame table, RGB decode, depth pairing/registration [adapter]
  ingest.py        stage 1: st_ingest (verify, decode, frame budget, storage limit)   [adapter]
  labels.py        §4 four-label maps, conflict rules, pose / surface-validity masks  [labels]
  identity.py      §5a model-free core: appearance memory, checks, re-acquisition     [segment]
  segment_video.py §5/§5a pass 1 on the GPU (subprocess): SAM 2.1 video, DINO, DINOv2   [segment]
  masks.py         stage 2 st_masks + review helpers (stage 3)                        [segment]
  poses/contract.py   §3 pose output contract, COLMAP export, reprojection check      [contract]
  poses/colmap_masked.py  object-masked COLMAP back-end                                [colmap]
  poses/bundlesdf.py      BundleSDF back-end (WSL2/Docker runner, occ_mask wiring)     [bundlesdf]
  poses/runner.py         stage 4 st_poses: run back-end(s), keep components           [colmap]
  poses/join.py           Phase 2: join components / recordings (FoundationPose + geometric) [phase2pc]
  poses/feedforward.py    Phase 3: MASt3R-SLAM / VGGT / MapAnything adapters (gated)   [phase3]
  geomcheck.py     stage 4b st_identity: §5a pass 2 render-and-compare, re-run poses   [geomcheck]
  scale.py         stage 5 st_scale: §8 scale semantics, calibration table lookup      [scale]
  orient.py        stage 6 st_orient: up from the upright phase + manual correction    [scale]
  dense.py         stage 7 st_dense: §4 dense baseline                                  [dense]
  mesh.py          stage 8 st_mesh: OpenMVS mesh + masked texture, no Poisson          [dense]
  evidence.py      stage 9 st_evidence: §9 face labels, sidecar, PLY attrs, evidence GLB [evidence]
  export.py        stage 10 st_export: §9 exports                                       [evidence]
  stages.py        HANDHELD_STAGES list, lazy stage-function map, invalidation map      [runner]
  coverage.py      Phase 3 volumetric unknown-space coverage                            [phase3]
  consistency.py   Phase 3 consistency checker (validation split, fault ambiguity)     [phase3]
  completion.py    Phase 3 inferred layer, learned completion hook, closed meshes      [phase3]
  merge_static.py  Phase 3 static-pass merge (scale sheet + base)                      [phase3]
  refine.py        Phase 3 2DGS / PGSR refinement adapter (fixed validated poses)      [phase3]
  experiments/e1.py e2.py e3.py gates.py gates.json   §6 experiments and frozen gates  [experiments]
  evaluation_frames.py  §6 E1 calibration/evaluation frame selection (whole-scan / pre-event) [experiments]
server/benchmarks/make_handheld_scene.py   Blender handheld generator (§6)             [blender]
server/benchmarks/run_handheld_bench.py    end-to-end synthetic benchmark -> gate report [experiments]
server/benchmarks/simulated_review.py      reported-only simulated review tap            [experiments]
server/scripts/bundlesdf/                  WSL2/Docker bring-up for BundleSDF           [bundlesdf]
ScanForge/Handheld/                         phone handheld mode (§7) + Phase 2 live     [ios-*]
web/app.js, web/styles.css                  handheld review UI + viewer (§9)            [web]
server/scanforge_server/jobs.py, app.py     per-type stage lists, handheld API          [runner]/[web]
```
Static pipeline files (`pipeline/*`) are not changed except where a shared helper is
factored out; the static stage order and outputs stay identical (regression tests).

## 2. Bundle v1 (scanforge-rgbd, `version: 1`)

The Sensor Lab format (documented in `bundle.py`) plus the fields below. A recording with
`capture_mode: "handheld"` must have them; lab recordings (no `capture_mode`, or `"lab"`)
stay readable exactly as before. Depth chunks stay raw DEFLATE (see plan §13: Apple's
Compression framework has no zstd).

manifest.json additions:
```jsonc
"capture_mode": "handheld",                    // "lab" when absent
"clock_domain": "host_uptime_s",              // all t_* and motion t
"app": {"version": "0.1.0", "build": "57"},
"seed": {"frame_id": 12, "x": 0.53, "y": 0.47,   // tap, normalised, native landscape RGB image
         "t": 1234.5, "prompt": "blue mug" | null,
         "roi": [x0, y0, x1, y1] | null},          // optional normalised ROI from the tracker
"phases": [{"name": "settle", "t0": .., "t1": ..},   // 2 s, focus/exposure/WB then locked
           {"name": "upright", "t0": .., "t1": ..},  // "Hold it upright and still"
           {"name": "scan", "t0": .., "t1": ..}],
"rgb_format": {"codec": "hevc", "lossy": true, "width": 1920, "height": 1440, "fps": 30,
               "stabilization": "off", "camera": "back_wide", "auto_macro": false,
               "locks": {"focus": true, "exposure": true, "white_balance": true, "t_locked": ..}},
"depth_format": {"units": "m", "type": "z", "dtype": "float32", "invalid": "<=0 or non-finite",
                 "accuracy": "absolute" | "relative" | "unknown", "filtered": false,
                 "registered_to_rgb": true, "confidence": "uint8 0..2" | null,
                 "width": 256, "height": 192, "fps": 30},
"orientation": {"sensor": "landscape_native", "mirrored": false,
                "interface": "portrait", "camera_position": "back" | "front"},
"size_estimate": {"bytes_per_s_raw_depth": 5898240, "bytes_per_s_video": .., "seconds_max": 60},
"stop_reason": "user" | "target_lost" | "thermal" | "storage" | "time_limit" | "interrupted" | "failed",
"checksums": {"video/seg_0000.mov": "<sha256>", "depth/chunk_0000.bin": "<sha256>", ...}
```
- `depth_chunks[i]` gains `"sha256"` (and `"conf_sha256"` when there is a confidence file),
  written when the chunk is published. `video_segments[i]` gains `"sha256"` once complete.
  `checksums` is the union, written at finish (interrupted recordings: whatever the last
  checkpoint listed). The reader verifies every listed checksum; a mismatch is an error.
- calibration.json adds `"rectified": false` (frames are not undistorted on the phone),
  `"depth_to_rgb": [16 floats]` (identity when registered), keeps the AVFoundation LUTs.
- frames.jsonl per frame adds `"attitude": [x, y, z, w]` (nearest CoreMotion quaternion),
  `"gravity": [x, y, z]` (device frame, g units), `"rgb_dropped": true` / `"depth_missing": true`
  flags when that half is absent, `"roi": [x0, y0, x1, y1]` (normalised, the phone's
  VNTrackObjectRequest box when it has one; feedback only, never a mask), plus the existing
  `exposure_s`, `iso`, `lens_position`.
- Device → camera: CoreMotion's device frame (x toward the right edge, y toward the top,
  z out of the screen) maps to the OpenCV frame of the native landscape image (home button /
  device bottom on the image's right) by fixed rotations, defined once in `bundle.py` as
  `R_CAM_FROM_DEVICE = {"back": [[0,-1,0],[-1,0,0],[0,0,-1]], "front": [[0,1,0],[-1,0,0],[0,0,1]]}`
  (`v_cam = R @ v_dev`; front = unmirrored image). Check: phone upright in portrait, gravity
  (0,-1,0) in the device frame → +x (image right) for the rear camera, which is why portrait
  frames need EXIF orientation 6. The front-camera matrix is derived, not yet verified on the
  device (E0).

Synthetic raw frames (shared by `synthetic.py` and the Blender generator): a generator
writes `raw/meta.json` (scenario, fps, rgb/depth sizes, K, seed, phases, calibration/eval
frame ids, camera position, mirrored, per-frame t / gravity_dev / attitude / roi),
`raw/rgb/f_{i:06d}.png` (uint8), `raw/depth/f_{i:06d}.npy` (float32 clean z metres at the
depth resolution, 0 = no hit), `raw/labels/f_{i:06d}.png` (instance labels as below),
`raw/poses.json`, `raw/object.ply`, `raw/hand.ply` (optional). `python -m
scanforge_server.handheld.synthetic pack <raw> <out> [--noise iphone_lidar] [--drop-depth N]
[--gap S]` adds iPhone-like depth noise (σ ∝ z², edge bleeding at depth discontinuities,
holes; no temporal smoothing), encodes HEVC segments with ffmpeg, writes the bundle to
`<out>/recording` and ground truth to `<out>/gt`. `synthetic.make_scene(out, SceneSpec)`
renders a CPU procedural scene into the same raw format and packs it (fast, used by tests).

`bundle.Bundle` gains: `capture_mode`, `seed`, `phases`, `depth_format`, `verify()` that
checks checksums and the handheld-required fields, and `validate_for_handheld()` returning a
list of user-facing errors (used by the API before enqueueing).

Ground truth written by the generators next to a recording (never inside it):
```
<scene>/recording/            the bundle (what the phone would upload)
<scene>/gt/meta.json          scenario, object name, units "m", calibration frame ids, eval frame ids
<scene>/gt/poses.json         {"frames": [{"id", "T_CO": [16]}]}   true object->camera
<scene>/gt/object.ply         full object surface (metres, object frame)
<scene>/gt/hand.ply           hand proxy in the object frame per grip segment (or per frame list)
<scene>/gt/labels/f_{id:06d}.png  uint8 instance labels: 0 background, 1 target, 2 hand,
                                  3 distractor, 4 passing occluder, 5 table/support
```

## 3. Job layout (`input_type: "handheld"`)
```
bundle/<rec>/                 unpacked recording; read-only after ingest (hash in hh/ingest.json)
hh/ingest.json                verify report, frame budget, decoded bytes, warnings
hh/frames.json                frame table (adapter): see §4
hh/camera.json                working RGB intrinsics: {"width","height","K":[9],"model":"PINHOLE","rectified":true}
images/f_{id:06d}.jpg         working RGB (<=1920 px long side, rectified), selected frames only
hh/depth/f_{id:06d}.npz       {"depth": float32 HxW z metres in the RGB camera, 0 = invalid,
                               "valid": bool HxW, "K": float64 3x3 for this depth resolution,
                               "t": float, "dt_ms": float}
hh/labels/f_{id:06d}.png      uint8 label map at working resolution (labels.py values)
hh/labels_pass1/              labels before stage 4b correction (kept for E2)
hh/seg/report.json            per-frame status, identity score, identity segments, counts
hh/seg/thumbs/, hh/review/    small overlays for the web UI
hh/review_clicks.json         user clicks from the review UI
poses/<backend>[_pass1]/poses.json (+ colmap/<component>/ txt model)   pose contract §5
poses/selected.json           {"backend", "component", "pass": 1|2}
hh/geomcheck/report.json      stage 4b metrics
scale.json, orient.json       §8 fields / up vector
dense/, mvs/                  as in the static pipeline
evidence/evidence.json        sidecar (mesh hash, thresholds, per-face labels)
output/                       exports + report.json
```

## 4. Frame table (`hh/frames.json`)
```jsonc
{"version": 1, "rgb": {"width": 1920, "height": 1440}, "depth_interval_s": 0.0333,
 "frames": [{"id": 0, "t": 1000.0, "seg": 0, "seg_frame": 0,
             "depth": {"chunk": 0, "chunk_frame": 0, "t": 1000.001, "dt_ms": 1.0} | null,
             "sharpness": 123.4, "phase": "settle"|"upright"|"scan"|null,
             "use": {"pose": true, "dense": false}}]}
```
- Depth pairing: nearest depth sample within ±½ depth interval, else `null` (never
  interpolated). Depth converted to z metres in the RGB camera (disparity → 1/d, radial range →
  z = r / sqrt(1 + x_n² + y_n²), extrinsics applied with a z-buffer when not registered).
- Frame budget (provisional, config `settings`): ≤300 frames at ≤1920 px for masks/poses,
  ≤120 for dense; selection by time spread, sharpness and ROI overlap only (§5). The full
  recording stays in `bundle/` for later selection.

## 5. Labels (`labels.py`)
`BACKGROUND = 0, OBJECT = 1, OCCLUDER = 2, UNCERTAIN = 3` (PNG uint8). Functions:
`compose(object_mask, occluder_mask, *, contact_band_px, disagreement=None) -> labels`
(both-claimed, contact band and segmenter disagreement become UNCERTAIN), `pose_mask(labels,
erode_px)`, `surface_validity(labels)`, `boundary_band(labels, k_px)` (pixels within k px of
OCCLUDER/UNCERTAIN), `widen_uncertain(labels, px)` (no hand seed: wider band), `transform`
helpers for resize/undistort, and `leakage(labels, gt)` metrics used by E2. As built:
also `dense_validity`, `resize_conservative`, `remap`, `warp`, `support_ok` with
`SIFT_SUPPORT_PER_SCALE` (≈10.61 px per unit keypoint scale), `clip_leakage`,
`reference_from_labels`, `save_mask` (0/255 PNG for COLMAP and OpenMVS).

## 6. Pose contract (`poses/contract.py`, `poses/<backend>/poses.json`)
```jsonc
{"format": "scanforge-poses", "version": 1,
 "backend": {"name": "colmap_masked", "version": "COLMAP 4.2.1", "config": {...}, "config_hash": "<sha256 of canonical JSON>"},
 "units": "model" | "m", "scale_status": "metric" | "similarity" | "unknown",
 "intrinsics": {"width", "height", "K": [9], "model": "PINHOLE"},       // as used
 "components": [{"id": 0, "frames": 212, "points": 5000}],
 "frames": [{"id": 12, "component": 0 | null, "valid": true, "T_CO": [16] | null,
             "diagnostics": {"inliers": 812, "reproj_px": 0.6, ...}}],
 "geometry": {"file": "points.ply", "units": "model"} | null}
```
`PoseResult` dataclass with `read(path)`, `write(path)`, `validate()`, `component_frames(c)`,
`to_colmap(component, out_dir)` (cameras/images/points3D txt; one PINHOLE camera) and
`reprojection_check(result, points_O, component, *, colmap_dir=None, tol_px=1e-6)`: points
reproject identically through the native T_CO and the exported COLMAP model (adapter test,
plan §3). `metrics.py`: `pose_errors`, `registration_share`, `loop_consistency`, Umeyama.

## 7. Handheld stage list (`handheld/stages.py`, run by `jobs.Worker`)
| name | weight | label | function | edits reset from |
|---|---|---|---|---|
| ingest | 0.04 | Unpacking the recording | `ingest:st_ingest` | ingest |
| masks | 0.14 | Following the object in every frame | `masks:st_masks` | – |
| review | 0.00 | Waiting for you to confirm the object | gate (runner) | masks (re-propagates with the clicks; poses onward invalid) |
| poses | 0.16 | Tracking the object's position | `poses.runner:st_poses` | poses |
| identity | 0.10 | Checking the outline against the object's shape | `geomcheck:st_identity` | identity |
| scale | 0.02 | Measuring scale | `scale:st_scale` | export |
| orient | 0.01 | Finding which way is up | `orient:st_orient` | export |
| dense | 0.30 | Computing depth | `dense:st_dense` | dense |
| mesh | 0.15 | Building the surface | `mesh:st_mesh` | mesh |
| evidence | 0.04 | Marking measured and missing surfaces | `evidence:st_evidence` | export |
| export | 0.04 | Exporting the model | `export:st_export` | – |

`jobs.stages_for(job)` returns the static list or this one; `reset_from`, retry, progress
weights and `/api/jobs/{id}` stage lists use the job's list. The review gate pauses when
`hh/seg/report.json` says `"status": "needs_review"` or `auto_confirm` is off.
Stage functions take the static `pipeline.stages.Context`.

## 8. API (handheld additions)
- `POST /api/jobs` accepts `input_type: "handheld"`.
- `POST /api/jobs/{id}/start`: unpack + `validate_for_handheld()`; errors → job `failed`
  with a clear message (HTTP 200 with the job, like lab); otherwise enqueue.
- `POST /api/jobs/{id}/review`: `{"action": "confirm"}`, `{"action": "reopen"}`,
  `{"action": "points", "points": {"<frame id>": [[nx, ny, "object"|"occluder"|"background"], ...]}}`
  (normalised, native landscape image) → `hh/review_clicks.json`, reset from `masks`.
- `POST /api/jobs/{id}/component` `{"component": k}` → reset from `identity`.
- `POST /api/jobs/{id}/orient` `{"up": [x, y, z]}` (output frame) → reset from `export`.
- `POST /api/jobs/{id}/scale` (existing, manual length) → `scale_source: manual`,
  `validation_status: manual_single_length`, reset from `export`.
- `GET /api/jobs/{id}` adds `"handheld": {frames, selected, components, scale, evidence, review}`.

## 9. Report / result schema additions (`output/report.json`)
```jsonc
"capture_mode": "handheld",
"scale": {"scale_source": "metric_depth"|"similarity_fit"|"manual"|"none",
          "scale_status": "metric"|"unscaled",
          "validation_status": "calibrated"|"consistency_only"|"manual_single_length"|"none",
          "meters_per_unit": .., "uncalibrated_estimate": {..} | null, "consistency": {..}, "note": ".."},
"evidence": {"thresholds_version": "ev-1", "counts": {"observed": n, "weak": n, "inferred": n},
             "areas": {...}, "sidecar": "evidence.json", "mesh_sha256": ".."},
"components": [...], "pose_backend": {...}, "identity_check": {...},
"files": [..., "model_evidence.glb", "model.ply (with face 'evidence')", "evidence.json"],
"output_units_per_model_unit": .., "transform_model_to_output": [[4x4]]   // as in static; /scale and /orient need them
```

## 10. Phone (Swift, `ScanForge/Handheld/`)
- `HandheldCaptureModel` (`@MainActor @Observable`): states `intro → tapSeed → countdown →
  upright → scanning → finishing → done(recording) | failed`. Uses a `LabCaptureSource`
  subclass configured per §7 (main camera, auto macro off, stabilisation off, locks after
  the 2 s settle) and `RGBDRecordingWriter` with `captureMode: "handheld"`.
- `HandheldFeedback`: `VNTrackObjectRequest` ROI from the tap, ROI-in-frame, blur/too-fast
  (Laplacian variance + frame-difference flow in the ROI), distance (median depth in ROI).
  Cues: `AVSpeechSynthesizer` + system sounds; lost target: cue, stop cleanly after 5 s.
- `ScanProject` adds `captureMode` (`objectCapture` default), `handheld: HandheldInfo?`
  (bundle folder name, state, upload job/file IDs, fingerprint, sent bytes, PC job ID,
  result URL); decoding stays backward compatible (`decodeIfPresent`).
- `PCServerClient.send` gets a resumable variant that persists `(jobID, fileID)` through a
  callback before the first chunk and resumes from the server's `received` offset.
- Phase 2 (`ScanForge/Handheld/Live/`): `LiveSegmenter` (EdgeTAM Core ML, async, mask age),
  `DepthICP` (masked point-to-plane ICP preview, frozen on loss), `CoverageMap` (direction
  bins + "show this side"), selfie mode behind a setting (pending E0), `LiveBenchmarkView`.

## 11. Contract revision r2 (after Astra round 4) — applied in workflow 2
Workflow 1 builds §1–§10. These changes are applied on top of them in workflow 2. Where they
conflict with §1–§10, §11 wins.
1. **Identity vs components.**
   - `hh/seg/report.json` frames carry `identity_status` (`tracking` | `uncertain` |
     `lost` | `reacquire_pending` | `needs_review`), `tracklet_id`, and the scores (accept,
     margin, runner-up, area, depth veto) of the identity evidence.
   - Events go to `hh/seg/events.jsonl`.
   - Only `tracking` frames get OBJECT labels that downstream stages may use.
     `labels.reconstruction_usable(frame)` is the single gate.
2. **Tracking cadence.**
   - The adapter also decodes *tracking frames* at ≤1024 px into `hh/track/f_{id:06d}.jpg`.
   - Sampling covers the whole duration (the cap never truncates the recording): the stride
     is the largest one that satisfies both the count cap `hh_max_track_frames` (900) and
     the maximum gap `hh_max_track_gap_s` (0.2 s).
   - Always kept: the seed, the upright phase and frames around transitions. Transitions are
     ROI loss, fast motion or a large frame-difference.
   - The maximum temporal gap is configured and reported.
   - When both limits plus the mandatory frames can't all be met, the budget may overflow
     explicitly up to `hh_track_hard_cap` (1200), with a warning. Beyond that, ingest stops
     with a diagnostic ("recording too long for the tracking budget"). The gap limit and the
     mandatory frames are never silently violated.
   - Pose keyframes (≤300 at ≤1920 px, `images/`) are a subset.
   - `frames.json` `use` gains `track`.
   - Dense views are selected *after* poses by baseline (`dense.select_views`), and
     `use.dense` from ingest is only a hint.
3. **Common camera.** Every working frame is resampled to one common calibrated PINHOLE camera
   (median K after the focus lock), so a single camera is exact. `hh/camera.json` records the
   per-frame source K and the warp.
4. **Coordinate spaces.**
   - `hh/spaces.json` records the RGB image-coordinate chain: native → (un-mirror) →
     rectified (LUT) → working (scale) → tracking (scale).
   - Each step has a forward map and, where one exists, an inverse; where inversion is
     undefined (outside the valid remap region) it returns "unavailable".
   - Depth is *not* part of this chain. Registered depth relates to the working camera by a
     scaled K. Unregistered depth needs a depth-dependent unprojection → extrinsics →
     projection with a z-buffer, which stores validity and the source correspondence and has
     no general inverse.
   - Review clicks and seeds name their space (`"space": "native_norm"`) and the image
     revision.
5. **Depth.**
   - Source calibration schema in `hh/camera.json`:
     - RGB intrinsics with reference dimensions;
     - depth intrinsics with reference dimensions, or a declared + verified "registered to
       RGB" relation;
     - depth→RGB extrinsics: direction, units, and whether this is the physical calibration
       or the transform for already-registered depth;
     - LUT direction/domain and rectification state.
   - `hh/depth/*.npz` adds `conf` (uint8, when available), `provenance` (source chunk/frame,
     conversion, registration), the signed pairing offset `dt_ms`, and `t_unc_ms`, an upper
     bound on timing uncertainty. `t_unc_ms` = |dt| + half the exposure + a configured
     clock/sync bound. Geometric checks use it as a motion tolerance; a pair whose bound is
     too large for the observed motion is rejected even within the half-interval rule.
   - AVFoundation extrinsic translations are millimetres; convert to metres.
   - AVDepthData is distorted like the RGB image, so it is rectified with the same LUT scaled
     to the depth grid.
   - Disparity `1/d` applies to inverse-metre disparity only.
   - Depth is never interpolated across discontinuities (nearest / min-filter resampling).
6. **Pose contract v1.1.**
   - Each component has its own `object_frame` id, `geometry` (file + units), `scale`
     (provisional estimate + uncertainty + status), and `revision`.
   - Inter-component transforms are stored explicitly (Phase 2 join) under `joins`.
   - `poses.json` gets a `revision` (hash of inputs + config).
   - `poses/selected.json` = `{backend, revision, component, pass}`.
   - Transition verification goes in `diagnostics.transitions`: events, verified
     connections, splits.
7. **Provenance.**
   - Each handheld stage writes `stages/<name>.json`, published atomically next to `.done`:
     `{inputs: {path: sha256}, config, model_revisions, code_version, outputs: {path: sha256}}`.
   - On resume a stage is re-run if any of these changed or if an output is missing or
     mismatched.
   - Revisions:
     - A revision id is `sha256(input fingerprint ‖ config ‖ model revisions ‖ code version ‖
       output digest)[:16]`, so a rerun after a model or code change, or any different
       published result, always gets a new id.
     - Mask runs produce `mask_revision` (inputs include the clicks), stored under
       `hh/masks/<mask_revision>/` (labels, report, events), with `hh/masks/current.json` as
       the pointer.
     - Pose runs produce `poses/<backend>/<pose_revision>/`.
   - Pass-1 revisions are immutable: a correction creates a new revision and never
     overwrites the old one. The last 3 revisions are kept.
8. **Edits.**
   - Every review/component/orient/scale request carries `expected_revision` (the mask or
     pose revision the UI showed). A stale request is rejected atomically with 409, both
     while running and while paused.
   - Review `confirm` approves the current mask revision without regenerating it.
   - `reopen` re-exposes the current revision.
   - Corrections (`points`, `reject_candidate {tracklet_id}`, `exclude {from_id, to_id}`,
     `seed {frame_id, nx, ny}`) reset from `masks`.
   - Manual scale resets from `evidence` (not `export`).
   - `component` resets from `identity`.
   - `orient` resets from `export`.
   - Stage 4b may set `needs_review`. The runner then pauses at a second gate (`review2`,
     between `identity` and `scale`) that reuses the review UI.
9. **Bundle.**
   - Every manifest checkpoint records the committed metadata exactly:
     - `frames.jsonl` byte length, line count and the sha256 of that prefix;
     - `motion.jsonl` byte length + sha256 of that prefix;
     - `calibration.json` sha256.

     The phone keeps incremental SHA-256 states and finalises a copy at each checkpoint.
   - At finish, `checksums` covers every payload and metadata file.
   - Verification requires a hash for every committed payload (chunk, segment, metadata)
     rather than checking only the hashes that happen to be listed. A missing hash is an
     error for a complete handheld recording; for an interrupted one, payloads beyond the
     last checkpoint are outside the committed prefix.
   - Interrupted recordings are the committed prefix: frames whose chunk/segment is listed in
     the last manifest checkpoint, with the seed kept only if its frame is in that prefix.
   - Absent halves are expressed by omitting the fields, never `null`.
   - `Bundle.verify(decode_depth=True)` keeps its signature.
10. **Phone.**
    - Recording starts on the tap screen, so the seed frame exists.
    - The tracker's start box comes from `VNGenerateForegroundInstanceMaskRequest` at the
      tap, else a depth-sized square.
    - The motion record stores quaternion convention, reference frame and timestamps.
    - `R_CAM_FROM_DEVICE` is tested on all three basis vectors for both cameras.
11. **Gates.** `experiments/gates.json` has `dev` and `eval` scene lists, frozen gate
    thresholds, and a separately versioned `identity` config (τ_hi, τ_lo, margin, memory
    rule). `run_handheld_bench.py` refuses `eval` until both are frozen. It runs three
    configurations (oracle masks, pass 1, pass 2) and reports the transition metrics of plan
    §6.
12. **Pass-2 acceptance.**
    - `geomcheck` implements the plan §5a acceptance rule: score, evaluable-support minimum,
      floors, rollback and "insufficient evidence" skip.
    - Leaks need positive free-space contradiction; geometric unknown keeps the pass-1
      label.
    - Per-fold provisional scale excludes the held-out block plus a guard interval.
    - Thresholds live in `experiments/gates.json` → `identity` / `geomcheck` (versioned).
13. **Re-acquisition proposals.**
    - Sources: Grounding DINO with the prompt when there is one, and class-agnostic SAM
      grid-point proposals.
    - Local correspondences: SIFT inside masked interiors with scale-aware support,
      fundamental-matrix RANSAC, and a minimum number of spatially spread inliers. Too few
      inliers = insufficient evidence.
    - Candidate recall is logged separately from acceptance.

## 12. As built (2026-10-29): interface changes from reviews and diagnoses
Recorded so this contract matches the code; the reasons are in plan §13.
1. **Review gates.** The handheld runner pauses at up to three gates, all on
   `POST /api/jobs/{id}/review`:
   - `review` after masks;
   - `review2` after the geometric check (`hh/geomcheck/report.json` `needs_review`);
   - a component gate when a manual component choice can't be remapped unambiguously after
     a mask correction (`poses/selection_required.json`). The candidate is pinned to the pose
     revision **and** to a digest of the pose stage's inputs. It is never reused under other
     inputs and never falls through to automatic selection.
2. **Edit tokens.** `GET /api/jobs/{id}` → `handheld`:
   - `mask_revision` is the token for `/review`.
   - `result_revision` is the token for `/scale`, `/orient` and `/component`. It digests the
     selected pose revision + component, `transform_model_to_output`,
     `output_units_per_model_unit` and the exported mesh's sha256.
   - A stale token, or any edit while queued or running, gets 409.
3. **Provenance.** The pose stage is pinned to the pass-1 mask revision it consumed, so an
   accepted pass 2 doesn't re-run it. It also includes the selected back-end's
   implementation scripts and Docker image. `code_version()` = digest of all
   `server/scanforge_server/**/*.py`.
4. **Bundle reader.**
   - Prefix hashes only for `frames.jsonl` and `motion.jsonl`; every other file needs a
     whole-file hash.
   - An interrupted recording requires `calibration.json` only once a checkpoint declared
     it (`calibration_file`, or an entry in `metadata` / `checksums`).
   - The phone writes calibration once, at the first depth frame, and checkpoints at every
     finished segment, at each depth-stall flush (every 30 input frames), and immediately
     when the seed is selected.
5. **Segmentation.**
   - The seed is a SAM box + tap + hand-negative prompt. The box comes from a proposal
     containing the tap; point-only is the fallback.
   - An independent reverse session tracks the pre-seed frames.
   - The area-stability rule gates only gallery admission.
   - Unmeasured IoU is `null`.
   - Fresh hand proposals are refined with verified target negatives.
   - **Gallery admission (cde4d7c).** A geometry route applies when only the box head
     disagrees. It needs:
     - two-way silhouette continuity;
     - plausible depth;
     - mutual F-RANSAC matches to a trusted exemplar.

     A confirmed re-acquired view may enter the gallery. The gallery cadence counts sequence
     frames.
   - **Hand/target conflicts (2026-10-30).** `protect_target` returns
     `(kept hand, released, unresolved, event)`.
     - **Released:** pixels leaving a hand proposal, bounded by the target support. That is
       the last extent while tracking, or the verified region widened by the continuity band
       at re-acquisition.
     - **Resolved:** released pixels inside the verified region. That region is the hull of
       the mutual correspondences, plus `identity.exemplar_extent` (a trusted exemplar's
       silhouette moved here by a RANSAC similarity) or `identity.previous_extent` (the last
       accepted silhouette).
     - **Unresolved:** all other released pixels. They count as hand for identity features,
       gallery evidence, the negative bank, seed and session object masks and raw masks, and
       they enter new sessions as hand.

     How frames with a conflict are treated:
     - A conflict frame is UNCERTAIN where it released pixels.
     - It never enters the gallery: memory admission is `blocked`, and a review anchor uses
       `anchor(remember=False)`.
     - Its unsanitized propagation trial never becomes SAM memory: the committed session
       is not advanced. Trusted anchors and confirmed separable re-acquisitions may start
       a new session with unresolved pixels removed from the object and supplied as hand.
     - A non-separable re-acquisition frame offers no candidates (`reacquisition_deferred`).
     - An unresolved seed/review-tap conflict leaves the dropped proposal's pixels unresolved,
       so a hand mask that swallows the tapped object refuses the seed and asks for review.
       If any object tap remains unresolved after tracking resolution, the whole anchor is
       refused (`unresolved_tap_conflict`), even when other target pixels pass the area floor.

     New fields and helpers:
     - `exemplar_target_points` requires mutual matches.
     - Report rows carry `hand_conflict_px` and `hand_conflict_unresolved_px`.
     - Events: `hand_target_conflict` (with `unresolved_px` and `kept_hand_px`),
       `hand_target_resolution` and `reacquisition_deferred`.
6. **Poses.**
   - Near-duplicate stationary views are deferred before mapping and then registered by
     PnP (never a copied pose).
   - Auto-selection prefers the component with the most triangulated points.
   - BundleSDF and feed-forward recovery use the shared transition detector, skip unsampled
     frames, and publish poses in the common working camera.
   - Recovery candidates carry triangulated geometry, or are blocked.
7. **Experiments.**
   - The F-score gate uses the observable ground-truth surface (seen unoccluded in ≥2
     frames), with full-surface reported alongside.
   - The hand-proxy gate uses the off-surface metric over the union of the hand poses, with
     the literal one reported.
   - E1/E2 enforce the freezes and the evaluation ledger at every entry point.
   - E2 `calibrate_reports` (policy `e2-full-route-v4`) picks the identity config from
     full-route development reruns:
     - **Eligible:** zero identity switches and absent-target false positives in every
       clip, with leakage within the frozen limits.
     - **Wrong joins:** count only beyond the scene's oracle-mask control. Unknown E1
       verdicts are reported, not blocking. A row with no E1 block, or a failed one, is
       `E1 not evaluated` and blocks.
     - **Ambiguous clips:** an explicit pose refusal counts as abstention.
     - **Ranking:** clips meeting the frozen retention/transition floors first, then
       retention, recovery, delay.
   - `evaluation_frames.py` (module map): five whole-scan calibration frames for scenes
     without transitions, strictly pre-event otherwise.
     `benchmarks/simulated_review.py`: the reported-only simulated review tap.
