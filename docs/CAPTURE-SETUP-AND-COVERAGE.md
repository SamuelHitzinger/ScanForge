# Automatic camera setup and live coverage map

Two changes to how the iPhone app records a scan, both judged by what the PC pipeline needs, not by how the
video looks. The user approved implementation on 2026-11-18, including in-hand tracking, with a separate room
workflow deferred. Commit, push and the GitHub device build still require approval. **Measured** means a number
from a recording, a replay or a test; **inferred** means reasoning or a source that has not been checked here.

## 2026-11-18: continuation and implementation status

The automatic camera policy is implemented for review. Its shutter/ISO thresholds are still hypotheses to test
on the phone, not a measured optimum. Both stationary full-frame and in-hand object-frame surface maps,
replay validators and telemetry are implemented as an **opt-in experiment**. The replacement in-hand
tracker stays connected through the real causal replay; accumulated drift and imperfect surface
association still prevent treating its colours as validated reconstruction quality. The live integration
is ready for build/device checks, which have not been performed.

The requested approval was recovered from the interrupted session: **build in-hand tracking now; no separate
room workflow; implement the design**. The newer build will precede the five-print series. The manual exposure
and resolution controls remain under Advanced. No additional approval of those decisions is needed.

### What changed after checking the evidence

- A view-direction count is not yet a validated reconstruction-quality score. Fixed 25°/70° thresholds pass
  one full-turn synthetic fixture and correlate with stereo-supported vertex density on the real build16
  object, but fail monotonicity on the high-resolution comparison scene. The live display says **view
  diversity**, remains off by default and never calls green reconstructed or complete. See the validation
  reports under `server/scripts/coverage/evidence/` when present; oracle poses/masks are labelled separately.
- Earlier in-hand oracle replays had both missing-mask pairing and coordinate-grid errors. Prepared masks
  live on the rectified common grid; their pixels cannot directly index raw distorted depth. Those runs are
  not clean feasibility tests. A new calibrated common-grid test tracked all 850 eligible oracle frames,
  matching 196 trusted SfM views across the scan, but accumulated **18.70 cm position RMS / 28.09 cm p90**
  and **56.04° median rotation error**. Small model corrections did not rescue it. A persistent-landmark
  PnP variant tracked only 39/850 frames and then lost the connected object frame for 57.56 seconds. Its
  1.77 cm prefix RMS does not qualify the tracker. These are failures with offline masks, not evidence
  about on-device segmentation. Reproduction and outputs: `server/scripts/coverage/research/README.md`.
- The depth-only world tracker lost tracking in real replays; it has been replaced in the live path with
  image landmarks, calibrated axial depth and absolute gyro rotation. The actual portable Swift tracker
  tracks 573/573 cap8, 533/544 baseline and 590/590 scan1 samples at approximately 10 Hz, with aligned
  position p90 errors of 1.45, 1.82 and 1.46 cm respectively. Baseline endpoint discrepancy is still 5.52 cm.
  These trajectory results do not establish 1 cm surface association. Independent revisit and lower-cadence
  checks are required; baseline currently loses long-term tracking at 5 Hz. Host tracking timings exclude
  capture-buffer copying, rectification and rendering and are not phone timings.
  [Reproduction and surface checks](../server/scripts/coverage/evidence/swift-stationary-visual-20261118.md).
- Official chronological EdgeTAM replay now uses the recorded Build16 tap plus a same-frame instance box.
  Tap alone selected only the protrusion; box plus tap follows the whole object. The Core ML-style seed
  mask selection accepted 753/753 sampled inputs. On 312 scan frames with prepared reference masks,
  median intersection-over-union is 0.972 and p10 is 0.944. This is a PyTorch replay, not Core ML device parity.
  The causal tracker input export includes all 600 sampled RGB frames, 562 paired raw depths and 38 RGB-only
  inputs. No prepared object masks or SfM poses are used as estimator input in that arm.
- The final portable Swift object tracker uses 640 × 480 image features, measured local-plane patch
  alignment and a bounded eight-camera RGB-D adjustment. It uses incidence/boundary-weighted depth;
  image-only scale refinement and unverified loop corrections are off. Actual Swift replay stays connected
  through **600/600 real samples**, including 38 without depth. Whole-scan position p90 remains **15.14 cm**;
  independent near-return surface discrepancy p90 is **9.81 mm**, with sparse strict revisit support.
  Scoring those Swift poses in the Python conservative surface replay at 10 Hz yields green precision
  **83.3% / 92.3%**, recall **27.1% / 13.5%**, against reference view grades on the two rendered scans.
  These are surface-view tests, not reconstruction
  completeness or phone measurements. [Native replay evidence](../server/scripts/coverage/evidence/swift-object-visual-20261118.md).
- In-hand association uses separate oriented layers, a 13 mm tangent / 4 mm normal gate, 25° normal
  agreement and rejection of ambiguous neighboring layers. The view margin is 8° per ray and the
  incidence margin is 10°. These are fixed replay hypotheses, not calibrated confidence bounds.
  A 12-view reservoir made stricter thresholds monotonic but did not generally improve precision;
  it remains a research option rather than an unmeasured live change.
- Capture observability and downstream mesh error are separate. Texture and photometric repeatability
  better predict stereo support than view count alone in the saved fixtures, while one saved mesh has
  a systematic shape error even on well-observed patches. We do not tune live advice to hide that failure.
  [Measured patch checks](../server/scripts/coverage/evidence/patch-observability-20261118.md).
- Global tone mapping still changes its global curve with the scene, according to Apple. Its effect on
  our matching is unmeasured. An Advanced test switch permits an actual on/off comparison on one build.
- The flicker experiment did not establish a reliable lamp-frequency detector. Automatic setup records
  `not_evaluated`; it does not silently lengthen a shutter beyond the motion bound to chase mains flicker.
- Bright scenes may need a shutter below the preferred 1 ms when the minimum ISO binds. The policy preserves
  metered exposure within hardware bounds rather than overexposing to retain that preference.

### Recording contract

The new surface worker receives value-owned depth and metadata **after writer admission**, on its own utility
queue, with at most one pending calculation and no retained full-resolution RGB buffer. A bounded history keeps up to eight
stored RGB metadata records for 0.2 seconds; selected records now include a value-owned luma copy of at most 640 × 480.
The copy duration is logged separately from worker latency. Each incoming depth sample uses the nearest admitted RGB timestamp
within half a frame period, capped at 25 ms, and its own depth calibration. It never assumes that the RGB and
depth in one synchronizer callback have the same timestamp. It starts at the scan phase. Busy
samples are skipped. New RGB drops reduce processing from 10 to 5 Hz, then disable coverage; serious thermal
state also disables it. These mechanisms do not prove zero overhead: the 4032 phone test remains mandatory.

In-hand coverage shares one EdgeTAM worker and disables the older live ICP worker. Scheduling marks the
exact inference RGB timestamp before writer admission; a bounded eight-entry / 0.75 s join admits only
the corresponding recorded image and mask. If a depth mate does not arrive within one frame, tracking
may use that RGB image with its current K and the last paired lens calibration from the locked camera.
This path has no depth timestamp or geometry and cannot advance grades. Dropping these RGB-only samples
caused the actual replay to fail after 363 poses. Missing masks pause guidance even when inference was
not selected for a pose update. Gaps over 0.4 s in the accepted object track require a new recording;
the app never silently rebases a surviving map. No full-resolution buffer waits for inference.

The persistent 3D overview shows measured surfaces. In-hand preview tint requires an exact displayed
RGB timestamp; delayed results still update the overview but are not painted onto a newer moving object.

Coverage results are bounded to 900 exact-timestamp entries in `manifest.coverage.samples`, with a version,
coordinate frame, tracking state and experimental provenance. They are not pasted into newer frame rows and
never enter PC pose estimation. Only the completed results available at stop are saved; any omitted in-flight
sample is counted. Depth/RGB calibration, absent quality measurements, planar degeneracy and stale frames
fail closed. Unknown space has no measured area and is excluded from claims about completeness.

Thin objects now retain up to four oriented surface layers per spatial cell. Front and back histories
stay separate; normal/distance matching gates are unchanged. The actual Swift geometry harness checks
both sides, and the Python replay assigns each stereo support point to at most one stored layer.

Recovery preserves health diagnostics and filters coverage to exact RGB/depth timestamps retained by
the last checkpoint. Aggregate map statistics are separated as runtime diagnostics because they cannot
be rolled back from samples. The full-resolution fallback also reaches the model independently of disk
recovery, so a failed save does not erase a measured reason to suspend full resolution next time.

The latest full server test run finished with **880 passed, 6 skipped** in 357 seconds. The nine-case cached
reconstruction gate (`run_suite.py --check-only --strict`) reported **3 pass, 6 fail** on already-saved results.
Those failures were not hidden or rebaselined. No production reconstruction code was changed for this task.
The cached check is not a fresh GPU reconstruction. All **16 camera-policy tests** and **10 surface-policy tests**
pass under Linux. The full Swift package still hits a pre-existing CGFloat/NSNumber bridging failure in
`CalibratedDistanceTests.testCornerCentreBoundaryAndFloatMetadata`, reproduced from unchanged HEAD.
With that one known Linux assertion excluded, **61 portable Swift tests pass**. The added hosted
writer recovery test still needs the Mac CI run.
iOS typechecking, hosted tests and device performance still need the approved GitHub build and phone.

The actual `CaptureCoverage` worker also passes **10 Linux integration scenarios** with stubbed
platform/geometry boundaries: both result arrival orders, writer rejection, busy/stop behavior,
pre-activation seed failure, loss during a worker, eviction, drops before the first mask, delayed depth,
and RGB-only continuity. This tests scheduling and telemetry, not Core ML or AVFoundation performance.
[Harness evidence](../server/scripts/coverage/evidence/swift-capture-worker-20261118.json).

The requested Sol review and a follow-up static integration check were completed. Fixes include retaining
historical flip-pass settings, using the locked focus distance for map scale, matching the replay's calibration
admission to the phone, and rejecting coverage inputs when the writer rejects the callback. A cross-provider
Opus review was attempted but could not run because the Claude account's weekly quota was exhausted.
The latest focused Python check after the checker/calibration and window-solver changes passed **31 tests**.

The next phone build can test automatic camera setup and both live coverage modes. First qualify recording
with coverage off, then compare matched map-on takes. Coverage must remain experimental until phone
cadence/overhead, mask parity, surface revisit accuracy and reconstruction-quality prediction pass their
checks. Existing recording processing is unchanged; the new offline tools are explicitly invoked.

## 2026-11-18: original design, with evidence corrections

The design below records earlier decisions and rejected depth-only prototypes. The continuation above
and linked native replay reports supersede its earlier in-hand availability and tracking descriptions.

### What the PC pipeline needs from a recording

- **Sharp frames.** Motion blur and defocus both cost SfM observations and stereo points (CAPTURE-INPUT-QUALITY.md,
  2026-11-18 warnings: views with more than ~6 px of predicted blur at 1920 lost observations).
- **One fixed camera.** Ingest rectifies every frame with its own lens tables to one common camera (the median K
  after the lock, `handheld/adapter.py`), and the pose solve then holds that PINHOLE camera fixed for all frames,
  never refining focal length or principal point (`recon/sfm.py`, `_commands`). Optical changes increase the
  burden on that mapping; fixed optics avoid relying on unvalidated compensation for every such change.
- **The same colours from every view.** Stereo compares patches between views (normalised cross-correlation, which
  absorbs a gain and offset per patch, not a changing tone curve). Exposure, white balance and tone mapping must
  not change during the scan.
- **Enough views of every surface from different directions**, at a distance inside the focus range and not at a
  grazing angle. COLMAP's stereo keeps a depth only if at least two other views agree and the views are at least
  3° apart (`filter_min_num_consistent` 2, `filter_min_triangulation_angle` 3°, COLMAP defaults).

---

## Part 1: camera setup

### Most of it is already settled

The handheld capture (`LabCaptureSource.configure` and `configureHandheld`) already uses the settings the pipeline
needs. Each was set for a reason recorded in CAPTURE-INPUT-QUALITY.md, and nothing found here argues against it:

| setting | today | why it stays |
|---|---|---|
| lens | 1× wide only, zoom 1, no lens switching or auto macro | LiDAR depth is registered to the wide camera; switching changes the intrinsics |
| stabilisation | off | it crops and moves the image per frame, so the intrinsics change |
| distortion correction | off | the raw image plus Apple's lens tables is what the server undistorts |
| video HDR | off | merges exposures, changing tone per frame |
| face-driven AF/AE | off | a face in view must not move focus or exposure |
| frame rate | 30 fps | LiDAR depth runs at most 30 fps, 4032 × 3024 at most 30 fps; blur depends on the shutter, not the frame rate |
| pixel format, codec | 8-bit 420f, HEVC at 0.25 bits per pixel per frame | see "Not changed" below |
| focus, exposure, white balance | settle 2–5 s on the tapped object, then lock all three and verify the lock | see below |

**Measured (7 real recordings, 2026-11-18, `research/camstats/summary.md`):** after the lock, exposure, ISO and
lens position were constant. White-balance gains were constant in the four recordings that reported them;
the older three did not report gains. Those four reported sRGB capture selection, BT.709 encoded primaries/transfer,
BT.601 matrix and full range. Capture colour space and encoded transfer tags are separate observations.

**Measured: the focus lock is essential.** The per-frame intrinsic matrix shows focus breathing: before the lock,
while autofocus moves, fx swings by up to 130 px at 1920 (r = −0.62 to −1.00 against lens position), and across
recordings fx ranges from 1378.6 to 1420.8 px (3 %) with the locked lens position (0.46 to 0.004). A focus change
during a recording would move fx by tens of pixels against a pose solve that holds it fixed. After the lock fx
still drifts by 1.2–2.4 px over a minute (0.1–0.2 %, cause unknown, possibly heat); that is small next to
the 3 %.

### What changes

#### 1. The shutter is chosen from the light and the workflow (replaces the Exposure picker)

Today the user picks "Legacy" (auto exposure up to ~30 ms), "8 ms ceiling" or "4 ms ceiling". The choice trades
motion blur against sensor noise, and the right answer depends on how bright the room is and how fast things move.
Both can be measured, so the app can choose.

**Measured inputs.**

- *Motion.* The speed of the object in the image during the scan phase of the six studied recordings
  (`warnings/frames.csv`, object-box flow, in px/s at 1920 width):

  | workflow | median | 75th pct | 90th pct |
  |---|---|---|---|
  | in hand (3 recordings) | 99 | 132 | 172 |
  | standing, phone walks round (3 recordings) | 169 | 214 | 250 |

- *Light.* ISO × exposure time of the seven recordings: 3.6 to 7.5 ISO·s (median 5.6), i.e. ISO 450–935 at 8 ms,
  all indoors. The format allows ISO up to 5184. No clipping (at most 0.3 % of the object box above 250).
- *Blur that matters.* The warning threshold of 4.8 px at 1920 (CAPTURE-INPUT-QUALITY.md) is where views started to
  lose observations.

**The rule (inferred from the measurements above; the noise limits need the phone).**

1. During the existing settle phase (2–5 s, auto exposure on the tapped object), read the auto-exposure result:
   brightness `B = ISO × exposure time`.
2. Motion bound: the shutter at which the 90th-percentile motion of the workflow gives half the warning blur,
   `T_motion = 2.4 px / flow_p90`: **10 ms standing, 14 ms in hand**. Above this, blur starts to cost views.
3. Light: the shutter that keeps ISO at a preferred 400, `T_light = B / 400`.
4. Shutter `T = clamp(T_light, 1 ms, T_motion)`, then `ISO = B / T`. Typical room (B = 5.6): **10 ms at ISO 560
   standing, 14 ms at ISO 400 in hand**. Daylight (B ≈ 1): 2.5 ms at ISO 400.
5. The shutter never goes beyond the motion bound to brighten the image (Astra's review: blur is not traded for
   brightness silently). If ISO would exceed 1600 at the motion bound, the app keeps the motion bound, raises ISO
   as needed (up to the format maximum) and says "Too dark for a good scan. Add soft light." before the
   countdown; the user may record anyway, and the manifest records it.
6. Set exposure with `setExposureModeCustom(duration:iso:)` (exact and repeatable) instead of an auto-exposure
   ceiling followed by a lock, then read it back as today.

The "moving too fast" warning keeps watching the actual motion against the chosen shutter, so a user who moves
faster than the 90th percentile is told, as now.

**Why not always the shortest shutter?** 8 ms and 4 ms were tried only as fixed ceilings. Shorter is not free:
halving the shutter doubles ISO and noise, and noise costs features and stereo matches in a way nobody has
measured on this phone. The rule takes no more shutter speed than the measured motion needs.

**Mains flicker (screening experiment).** Under lamps that flicker at 100 Hz (50 Hz mains), a shutter shorter than 10 ms can
show rolling bands that move from frame to frame, which would break the colour consistency between views.
Measured on the existing recordings: no banding at 8 ms. A detector on the frame-to-frame row brightness found the
same score in four 8 ms recordings (1.7–2.9) as in two approximately 30 ms controls (1.9–2.9), while a 2 %
band injected into a control scored 11.6. This screening found no distinction under those recordings' lights;
it does not rule out every flicker waveform or identify the mains frequency. Runtime detection and shutter
adaptation are deferred; the manifest explicitly records that they were not evaluated.

#### 2. The resolution is chosen by the app: 4032 × 3024 when the phone can sustain it

**Measured (synthetic, RECONSTRUCTION.md 2026-11-18):** a 4032 recording processed with the 1920 budgets reached
F@1 0.462 against 0.373 for a 1920 recording of the same scene; processing at full size gave 0.474 but needed
49.8 GB RAM. One render per arm; no repeat-based uncertainty estimate was measured.

**Inferred:** recording at 4032 preserves the option to reduce it to 1920
(`hh_full_res_max_side=0`) or process it with the 1920 budgets (today's default). This is not proof of a universal
quality advantage: readout, noise, ISP and compression can differ. Throughput is still unmeasured: the device
protocol of 2026-11-18 has not run.

**The rule.** Default 4032 × 3024 when the exact unbinned format with paired depth exists, the phone is not warm
(thermal state nominal or fair) and storage allows it. Otherwise 1920 × 1440. After each 4032 recording the app
checks its own counters (dropped RGB frames above 0.5 %, depth on fewer than 85 % of frames, thermal "serious");
if one fails, the next recordings use 1920 until the user resets it. The manifest records the reason.

#### 3. Focus: lock on the object as now, and warn when the object leaves the sharp range

The lock is kept (see above). New: the app knows the range of distances that stays sharp at the locked focus, and
replaces the fixed "move a little closer" at 45 cm with a warning tied to that range.

**Inferred (thin-lens optics):** the defocus blur in pixels is about `fx × (f / N) × |1/d − 1/d0|`, with `d0` the
distance focused on, `f` the focal length (6.77 mm from the frames' EXIF) and `N` the f-number (1.78). At 1920
(fx ≈ 1410) that is `5.4 px × |1/d − 1/d0|` with distances in metres. Locked at 25 cm, blur reaches the 4.8 px warning
level at 20.5 cm and at 32 cm. The depth of field at scan distances is a few centimetres, not tens.

**Measured (warnings study, `defocus.md`):** absolute edge width did not show a clean defocus trend across 18–30 cm
in the duck recordings; edge widths rose below 21 cm. That neither confirms nor refutes the formula (each recording
locked focus at a different distance and the edge measure has other contributions), so the warning uses the formula
with the existing measured near limit as a floor, and the device protocol measures it directly.

**The rule.** At the lock, take the object distance `d0` (the LiDAR ROI median that already exists) and the EXIF
focal length and f-number. During the scan, warn "Too close for the focus" or "Too far for the focus" when the
median object distance gives more than 4.8 px (scaled to the resolution) of predicted defocus, held 0.25 s like
the other warnings. The tap instruction gets one line: "Tap from the distance you will scan from." The near limit
from the lens's minimum focus distance stays.

#### 4. Global tone mapping on, colour space pinned

- **Global tone mapping.** Apple: by default the camera applies *local*, content-dependent tone curves; with
  `isGlobalToneMappingEnabled` one curve applies to all pixels. Local tone curves change a surface's brightness when
  the framing changes, which is exactly what stereo cannot absorb. Turn it on when the format supports it (support on
  the LiDAR formats is undocumented; read `isGlobalToneMappingSupported` per format), after the format is set
  (it resets on format changes), read it back and record it. Apple says the global curve still changes with the
  scene. **Unmeasured:** whether it improves matching; the device protocol records the same scene on and off.
- **Colour space.** Pin sRGB explicitly (`automaticallyConfiguresCaptureDeviceForWideColor = false`,
  `activeColorSpace = .sRGB`) so a future format never silently becomes P3 or HLG. It already is sRGB in practice.

#### 5. Light advice before recording, torch stays off

- The brightness `B` from step 1 decides the advice: "Good light" / "More light would help" / "Too dark".
- The torch stays off. A light that moves with the phone lights every view differently and moves highlights across
  the surface, which breaks the colour consistency between views; it is also weak and heats the phone (inferred,
  standard photogrammetry practice; Apple's Object Capture guide recommends diffuse, even light).
- The intro copy keeps "Use soft, even light", adding: "Daylight from a window or a bright room is best. Avoid direct
  sun and spotlights. Don't use the flashlight."

### Not changed, and why

| candidate | decision | reason |
|---|---|---|
| 60 fps | no | LiDAR depth and 4032 run at 30 at most; blur depends on the shutter |
| 10-bit, Apple Log, HLG | no | no evidence that features or stereo gain; whether they combine with LiDAR depth formats is undocumented; Log needs its own decoding on the PC |
| ProRes | no | not offered with depth formats as far as documented; 0.25 bpp HEVC already keeps the A/B fair |
| "saturation" | no | there is no saturation control for video in AVFoundation, and features and stereo work on brightness; colour accuracy only affects the texture |
| Smart HDR, Deep Fusion | n/a | photo features; Apple documents no such processing on the video data output |
| constant colour (iOS 18) | n/a | photo output only |
| ultra-wide macro, 48 MP stills | later | EXISTING-PRODUCTS.md R9, a separate experiment |
| white balance from a grey card | no | the locked auto white balance is already constant; absolute colour does not affect the pipeline |
| torch | no | see above |

### What goes into the manifest

`capture_settings.auto_setup` (version 1): brightness `B` and how it was measured, workflow, motion bound, chosen
shutter and ISO with the reason (light, motion, low light), the flicker check (score, decision), resolution and the
reason, global tone mapping (supported, requested, read back), colour space, focus distance `d0`, focal length,
f-number and the sharp range in metres, and the light advice shown. The Advanced section keeps the old manual
choices for A/B tests and records `"source": "manual"` when one is used.

---

## Part 2: live coverage map

While recording, the screen shows which surfaces in view have been seen well, which only weakly, and where
nothing has been seen yet, for everything in the frame (object, table, room), plus a short prompt where to go next.

### Where the poses and the geometry come from

A coverage map needs, for every frame, where the phone is (a 6-DoF pose) and what surface it sees (depth). The
recording path has the depth (LiDAR, 320 × 240 at 30 fps) but no pose: AVFoundation gives no world tracking.

**ARKit: rejected** (Apple docs, not measured here).
- ARKit runs its own camera session; a second AVCaptureSession on the same camera interrupts it. Coverage from ARKit
  would mean recording through ARKit.
- Apple's documented 4K path is a candidate alternative, but its supported formats must be enumerated on this
  device before claiming its maximum size or depth format. The current 4032 × 3024 AVFoundation path is measured;
  an equivalent ARKit path has not been demonstrated here. Camera controls alone are **not** a reason to reject
  ARKit: `configurableCaptureDeviceForPrimaryCamera` exposes the underlying capture device for configuration.
  Apple cautions that extreme changes can affect image-dependent ARKit features. Moving recording to ARKit
  would require a separate resolution, manual-control and tracking qualification, rather than a second session
  beside the existing recorder. See [camera configuration](https://developer.apple.com/documentation/arkit/arconfiguration/configurablecapturedeviceforprimarycamera)
  and [supported 4K format](https://developer.apple.com/documentation/arkit/arconfiguration/recommendedvideoformatfor4kresolution).
- RealityKit's ObjectCaptureSession has its own coverage dial and point cloud, but it runs its own ARKit camera and
  takes stills; it has no hook for our video writer.

**Chosen: the phone's own tracker from the gyro and the LiDAR depth, in the world frame.**
- Rotation from CoreMotion attitude. **Measured** (attitude.py, on cap8): the attitude agrees with the SfM camera
  rotations to 0.30° (median, consecutive frames) through the measured device-to-camera axis map.
- Translation (and a small rotation correction) by point-to-plane ICP of the frame's depth points against the
  surface built so far (frame-to-model, so errors do not add up frame by frame), starting from the gyro rotation.
- 10 frames per second, 80 × 60 depth points per frame, on its own queue; a frame is skipped when the worker is
  busy, never waited for (the pattern of the existing live guidance).

**Measured: replay on real standing recordings** (prototype in Python on the recorded depth and attitude, compared
with the PC pose solve after a similarity alignment; `scratchpad/cov/proto.py`, to be moved into
`server/scripts/coverage/`):

| recording | frames tracked | camera path vs SfM, RMS / p90 | rotation vs SfM, median | ICP residual |
|---|---|---|---|---|
| cap8 (walk round, path radius 28 cm) | 604 / 604 | 2.1 / 3.1 cm | 2.4° | 2.3 mm |
| baseline (radius 25 cm) | 571 / 573 | 4.5 / 4.5 cm | 4.8° | 2.0 mm |
| scan1 (radius 35 cm) | 620 / 620 | 1.8 / 2.7 cm | 1.4° | 2.1 mm |

Only the PC's trusted views are compared (a few SfM views are flipped by 180°; against the gyro the remaining views
agree to 0.1–0.3° per step). The PC scale differs from the tracker's by 3–9 % (the similarity alignment absorbs it;
the RMS above is at scale 1). Python takes ~2 min per minute of recording on one core; the phone has to do the same
work in under 0.1 s per processed frame, which is plausible for ~5,000 points but unmeasured.

**Known weakness (Astra's review): depth alone is blind along flat surfaces.** With the rotation from the gyro, a
phone sliding along a bare wall or above an empty table has no depth cue for that sliding. The three recordings had
an object and clutter in view, so they do not test it. The tracker therefore checks how well each frame constrains
the motion (the smallest eigenvalue of the ICP normal matrix against the largest); a poorly constrained frame adds no
coverage and the screen shows "Coverage paused: show more of the object". Adding colour feature tracks (Astra's
recommendation) is the fix if real scans hit this often; the replay harness will show it.

The global path error does not establish whether a revisited surface lands in the same voxels. That needs a
separate surface-association/loop-closure measurement, particularly with 1 cm cells.

**Measured: in hand, depth alone does not track the object.** Turned in the hand, the object moves and the room does
not, so coverage has to be built in the object's frame from the object's depth only. The same tracker on the in-hand
recording build16 followed the hand and table instead of the object when given the tracker box (23 cm from SfM); given
the PC's own object masks (an oracle the phone does not have), it held the object for about 40 frames and then lost
it for good. The object (a duck, ~5,000 depth pixels, turning a median 27°/s, 90th percentile 61°/s) is small,
smooth and half covered by the hand, and a lost tracker cannot find the object again without a relocalisation that
this design does not have.

**Revised scope after user review:**
- **Stationary object** (and any scene that stands still): full coverage map.
- **In hand:** required in this project, but the replay gate has not passed. The screen reports unavailable
  coverage and keeps existing warnings while visual/depth tracking is developed. No hand/background pose is
  substituted for object motion. (The old optional
  EdgeTAM + depth-ICP preview in `ScanForge/Handheld/Live/` uses the same frame-to-frame depth idea; it stays as it
  is, off unless installed.)
- **Room scans:** the app has no room workflow today (the PC pipeline is object-centred). The world-frame map covers
  everything the LiDAR sees up to 3 m; that alone does not validate room tracking. A separate room workflow was
  explicitly deferred by the user.

### What "covered" means

The measure has to predict what the PC will reconstruct, not just "seen once". Per surface voxel (1 cm for object
scans, 4 cm when the tapped object is farther than 60 cm), the phone keeps:

- the surface point and normal (running mean of the depth points that fall in it, which the tracker also uses);
- up to three actual camera centres, each at least 25° and 1 cm apart relative to the same fixed surfel anchor;
  bin boundaries do not create false independent views. Count only
  **good** observations: incidence below 70° (the angle between the surface normal and the line to the camera),
  distance inside the sharp range of Part 1, no "moving too fast" at that moment, tracker locked;
- the number of good observations.

Three states, drawn as a heat colour:

| state | rule (initial; fitted in validation) | colour |
|---|---|---|
| seen from one direction | 1 direction | red |
| seen from two directions | 2 directions (about 25° or more apart) | yellow |
| three independent views (quality unvalidated) | 3 or more directions | green |
| no qualified view, or no measured surface | unknown voxel, or no voxel | no tint |

Why directions and not frame counts: a minute of video gives hundreds of frames from almost the same place. Stereo
keeps a depth only when at least two other views agree from at least 3° apart, and a surface is reconstructed
reliably only when it was seen from both sides of its normal. Products publish no thresholds (Object Capture,
RealityScan, Polycam, Scaniverse, KIRI; `research_coverage.md`); the published measures closest to this are Hoppe
et al. 2012 (per-triangle redundancy, black below 3 views) and COLMAP's view priors (triangulation, incidence,
resolution). The thresholds above are a start; validation sets them.

### What the screen shows

1. **The live image, tinted.** Every depth sample in view is coloured by the state of its voxel (semi-transparent,
   smoothed, 10 updates per second). New surface turns red as it comes into view, then yellow and green as you move
   round it. Black, shiny or too distant surfaces (no LiDAR return) stay untinted.
2. **A small 3D view:** the measured coloured voxels from an oblique angle. Gaps are missing measurements;
   they cannot establish the extent of an unseen back.
3. **One prompt**: from the voxels near the tapped object, the side (left, right, back, top, low) with the most red
   or unseen area: "Go round to the left", "Show the top", "Go lower".
4. **At the end**: the share of the object's seen surface in each state on the done screen and in the manifest.

The colours and layout are our own; the idea of a coloured live surface plus a direction prompt is common to these
products.

### Recording must not suffer

- Today the feedback (Vision box tracking) already runs on the capture callback before the writer takes the frame
  (`LabCaptureSource`, `HandheldFeedback.process`). After writer admission, selected callbacks copy at most
  640 × 480 luma pixels with single-threaded vImage scaling; this copy has separately logged latency.
  Rectification, visual tracking and geometry run on the coverage worker.
- The tracker and map run on their own low-priority queue at 10 Hz and never block the camera or the writer;
  when a frame is still being processed, the next one is skipped.
- Stationary tracking uses owned reduced RGB and depth and caps the map at 300,000 voxels. Actual Swift dictionary,
  surfel and index memory must be measured; it is not demonstrated to fit in 10 MB.
- The device protocol records 4032 with the map on and off and compares drops, heat and depth gaps
  (`check_capture.py`). If the map costs frames, it drops to 5 Hz, then turns itself off for that recording; the
  manifest says so.

### What is written to the recording

- `manifest.coverage.samples`, exact processed RGB timestamps: `live_pose` (camera to world, 4 × 4 row-major,
  labelled tracking-only, never used as a refined pose), tracker state, ICP inliers and residual.
- `manifest.json` → `coverage`: version, mode (world or off and why), voxel size, thresholds, processing rate, frames
  processed and skipped, share of frames tracked, and the final state shares. This also lets the PC compare the
  phone's tracker with its own pose solve on every new recording.

### Validation before it ships (offline, on the PC)

The phone tracker is Swift. Its pure policy is tested in the `swift test` package. The separate Python
`server/scanforge_server/handheld/coverage.py` and replay CLI test the coverage measure with recorded or oracle
poses. They are not an implementation-equivalence proof or a replacement for replaying the actual Swift tracker.

1. **Tracker:** replay the standing recordings (table above) and every new phone recording against its SfM poses.
   Pass: no lost stretch longer than 2 s on the existing standing recordings; path within 5 cm p90.
2. **Coverage measure, synthetic:** on rendered scenes with true geometry and true poses
   (`benchmarks/make_fixture_scene.py`), compute the state of every true surface point from the recorded views and
   compare with the PC reconstruction: share of true surface within 1 mm (and 2 mm) of the reconstruction per
   state. Pass: completeness rises from red to yellow to green, and green is reconstructed clearly more often than
   red. The thresholds (directions, incidence) are set here.
3. **Coverage measure, real:** on real recordings, the same comparison against the density of stereo-checked points
   (COLMAP's fused points per voxel; the in-hand runs' stereo-supported vertices, using their SfM poses). The
   standing duck runs have no stereo-supported surface (stereo was refused on them), so they test the tracker only.
4. **Phone:** the device protocol below.

---

### Review by Astra (GPT-6 Astra, independent plan, 2026-11-18)

Astra planned from the problem alone, before seeing this design. Agreed: no ARKit for poses beside the 4032
AVFoundation recording; keep focus, exposure and white balance locked per pass; trial global tone mapping; keep
8-bit HEVC at 30 fps; cut 10-bit, Log, 60 fps and codec experiments; never claim "100 % complete" (an unseen back has
no known size); validate coverage offline and causally before the UI; room scans meet a PC gap (the PC scene route
fuses depth only to 1 m). Taken over: the shutter never exceeds the motion bound to brighten; a degeneracy check
that pauses coverage; coverage stays off the capture callback; `check_capture.py` counts every dropped frame and
timestamp gap, not just more than 0.5 %. Where we differ, with the evidence:

- *Pure depth tracking.* Astra proposed adding colour feature tracking. The earlier approximate gyro/depth
  prototype reported 2–5 cm trajectory RMS, but that did not validate surface revisits. The calibrated Swift
  tracker loses tracking on the real stationary replay under its degeneracy gates. The original disagreement
  is therefore not settled in favour of depth-only tracking; appearance constraints remain an open requirement.
- *Shutter.* Astra: start from 8 ms. The rule above gives 10–14 ms in a typical room from measured motion; at 8 ms
  the same motion gives less blur but 25–75 % more ISO. Neither is measured against reconstruction; the phone
  protocol compares them.
- *Order.* Astra: run the old build's device checks, then a print pilot to pick exposure and resolution, then
  freeze. Your decision: build these features, then scan all five composite prints with the newest build. The new
  build's device checks come first in the protocol, so a broken recorder still shows before the series.

## What only the phone can settle

Each is a short recording read on the PC with `check_capture.py`, never judged from the screen.

| question | how |
|---|---|
| Does 4032 × 3024 record without drops, depth gaps or heat, with the coverage map on? | three 60 s takes, map on and off |
| Is ISO 1600 a useful low-light warning, and is Automatic better than the manual ceilings? | randomized 4 ms, 8 ms and Automatic takes, three repeats each, PC reconstruction and `score_print.py` |
| Does global tone mapping exist on the LiDAR formats, and does it keep a static scene's brightness steadier? | static scene, panning slowly, on and off, ROI brightness over time |
| Is flicker visible at the selected shutter under a known flickering lamp? | lamp and daylight takes; no automatic detector is implemented |
| Does the defocus warning match where images get soft? | move from 15 to 45 cm after locking at 25 cm; edge width per distance on the PC |
| Does the phone's tracker match the PC pose solve on a new recording? | `live_pose` against the SfM poses |

## Decisions already received

2026-11-18 follow-up: the user rejected the sparse dots and requested a detailed
surface mesh. [Implementation, measurements and remaining gates](LIVE-SURFACE-MESH.md)
supersede the point-only display design. This does not close the in-hand drift gate.

Implement in-hand tracking now; defer a separate room workflow; implement the reviewed design with manual
camera controls under Advanced. Ask before a commit, push or GitHub build. The failed tracking/quality gates
above remain engineering work, not unanswered scope questions.

## Primary sources checked

- [Apple global tone mapping](https://developer.apple.com/documentation/avfoundation/avcapturedevice/isglobaltonemappingenabled)
  and [manual exposure](https://developer.apple.com/documentation/avfoundation/avcapturedevice/setexposuremodecustom(duration:iso:completionhandler:)):
  control semantics, not measured reconstruction benefits.
- [Apple LiDAR video capture](https://developer.apple.com/documentation/avfoundation/capturing-depth-using-the-lidar-camera)
  and [ARKit camera enhancements](https://developer.apple.com/videos/play/wwdc2022/10126/): paired capture
  architecture. The actual device capability inventory is stronger evidence for its available formats.
- [Apple Object Capture](https://developer.apple.com/videos/play/wwdc2023/10191/): capture dial, point-cloud
  preview and guidance for additional passes; it is a separate capture owner.
- [RealityScan review](https://dev.epicgames.com/documentation/en-us/realityscan-mobile/RealityScan-Review-Scan):
  point-cloud colour/quality modes and additional capture for weak regions.
- [Polycam Space Mode](https://learn.poly.cam/hc/en-us/articles/36655587097620-How-to-Use-Space-Mode-with-LiDAR-enabled-devices):
  blue unscanned grid replaced by mesh. No transferable numerical quality thresholds are published there.
- [Scaniverse techniques](https://ardk-documentation.nianticspatial.com/docs/scaniverse/techniques/index.html):
  live mesh stability, overlap and multiple viewpoints as guidance. These ideas informed the display;
  its layout is our own.
