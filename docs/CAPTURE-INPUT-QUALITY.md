# Rear RGB-D capture input checkpoint

## 2026-12-15 — Adaptive capture after build 152

This section supersedes the December 13 policy for new builds. The installed build
152 remains the control. No phone comparison with this revision has run.

- During setup, use recent object motion to choose shutter time and ISO together.
  Look for changing, row-correlated brightness on a quiet subject. A known regional
  mains frequency is a hint only when those bands persist and the shutter fits the
  motion and hardware limits. This cannot identify every PWM frequency. Keep
  shutter fixed when banding was observed. Otherwise, during a scan, sustained
  motion or stillness can trade shutter time against ISO in quarter-stop steps
  within a factor of two of lock and the workflow ceiling. Exposure correction is
  bounded relative to the initial shutter × ISO. Missing trusted evidence holds
  the controls. Low-contrast subjects get a higher HEVC budget (0.32 vs 0.25
  bits per pixel per nominal frame). Reserve the higher budget before start.
- Object scans can extend from 60 s up to 90 s. Count usable half-second windows
  and, for stationary objects only, distinct camera directions. An unknown view
  earns no credit. This is a proxy for coverage. An in-hand turn cannot be
  inferred from the phone's gyro. Stop still works at any time.
- Under sustained pressure, limit depth to 15 Hz first, then RGB to 15 Hz if
  supported. The original rate remains the nominal format. Per-frame target
  rates and actual timestamps establish the cadence. No depth is synthesized.
  [Apple's independent depth rate limit](https://developer.apple.com/documentation/avfoundation/avcapturedevice/activedepthdataminframeduration)
  is reset by changing formats. The serious-thermal stop still applies.
- The optical focus estimate uses at least the reported minimum distance. Keep
  the measured tap depth separately. Optional refocus requires sustained blur,
  fresh interior tracking, changed distance, little movement and RGB intrinsics.
  Up to three one-shot attempts are allowed. Exclude sweep frames from the
  ordinary reconstruction budget. Per-frame K and lens maps are rectified to
  one common pinhole. Validate corner residuals before enabling this by default.
- Optional 4K [Apple Log](https://developer.apple.com/documentation/avfoundation/avcapturecolorspace/applelog)
  uses HEVC Main10. The saved capability report for iPhone17,2 lists 3840 × 2160
  x422 formats 38 and 42 with colour-space value 3 and 320 × 180 Float32 depth
  at a common 30 Hz. The phone checks active colour and buffer depth. The
  updated PC verifies encoded bit depth, expands video-range BT.2020, inverts
  the [Apple Log transfer curve](https://antlerpost.com/colour-spaces/AppleLog.html),
  and applies one fixed display curve. Verify tags, range, Vision tracking,
  calibration, sustained timing and colour on real video before promotion.
- Optional ultra-wide photos after an object scan use a separate camera session
  and the largest advertised photo dimensions in its active format. They stay
  under Documents/Macro grouped by project and session. They are unregistered
  reference photos, excluded from RGB-D geometry, upload and mesh texture.
- The PC keeps original ingest data. It samples native video inside eroded PC
  masks after tracking, with bounded blur trades, time slots and seed preserved.
  Selected replacements live in the prepared revision. At high ISO, up to two
  neighbours can help denoise flat, aligned interior pixels. Colour fusion
  uses shared midtones when exposure changed and reduces isolated glare.
  Pixel evidence and agreement remain necessary for reflective surfaces.

### Read-only replay on the two original print 01 captures

The original build predates frame_quality, so this experiment called the new
mask scorer directly with the saved PC masks and working frame IDs. Each job
had 299 comparable scan slots plus its separate tap. For Stationary, 113 slots
changed. Median noise-adjusted native detail rose from 7.09 to 7.59 and the
median blur proxy fell from 2.95 to 2.71 px at 1920. Mean detail fell from
14.66 to 14.33. For In hand, 57 slots changed. Median detail rose from 16.63
to 17.24 and median estimated blur stayed at 0.83 px. These are selection
metrics on the tuning data. No claim of improved 3D accuracy or generalization
is supported by this comparison alone.

## 2026-12-13 — Adaptive rear capture

**One rear RGB camera plus LiDAR.** The default is AVFoundation. Build 145 on iPhone17,2
(iOS 27.2.1) reported just the wide constituent for the LiDAR device, 200 mm minimum
focus and 39 selectable depth pairs. The largest pair was unbinned 4032 × 3024 at
30 fps with 320 × 240 depth. Automatic resolution already prefers it when eligible.
8064 × 6048 was a maximum **photo** dimension. Both print 01 takes explicitly used
1920 × 1440 at 30 fps with 320 × 240 unfiltered depth and motion samples.
Their EXIF lens was 6.765 mm f/1.78. Neither recorded ARKit poses.

Apple describes [depth fusion and concurrent cameras](https://developer.apple.com/videos/play/wwdc2022/110429/).
The LiDAR output is already dense, estimated from the wide image and sparse LiDAR.
The [ultra-wide and 5× telephoto](https://support.apple.com/en-us/121032) could add macro
coverage and distant detail, respectively. Each would need its own calibration and a
measured overlap with the main camera. Apple permits extra cameras through MultiCam.
Only [supported device sets](https://developer.apple.com/documentation/avfoundation/avcapturedevice/discoverysession/supportedmulticamdevicesets)
and [eligible formats](https://developer.apple.com/documentation/avfoundation/avcapturedevice/format/ismulticamsupported)
can run, and [hardware cost above 1 prevents startup](https://developer.apple.com/documentation/avfoundation/avcapturemulticamsession/hardwarecost).
The new capabilities report includes rear_multi_cam and the camera type per AR format.
Discovery alone cannot establish throughput, alignment or hot performance. No secondary stream is enabled.

Optional [ARKit](https://developer.apple.com/videos/play/wwdc2022/10126/) uses one supported
world-tracking video format, the wide camera in ScanForge, with pose, intrinsics, scene
depth and confidence. The device recommended wide 3840 × 2160 at 30 fps for 4K.
Read actual depth dimensions from each recording. The format list doesn't specify them.
Front TrueDepth is another separate source.

### Evidence from the two saved recordings

Every stored RGB frame was decoded in native orientation and joined by segment and frame
index. The central third on each axis was used independently of the advisory Vision box.
Sharpness is variance of the four-neighbour grayscale Laplacian. Noise is RMS of the
2 × 2 diagonal difference divided by two where Sobel magnitude is below 12, sampled on
alternate pixels. This includes codec artifacts and texture. It cannot measure raw sensor noise.

| Job | Frames | EXIF shutter / ISO | Median sharpness | Median gray / noise proxy | Frames with >3% gray ≥250 |
|---|---:|---|---:|---:|---:|
| Stationary 20261213-142102-d41b53 | 1961 | 7.87 ms / 400 | 30.99 | 133.41 / 0.60 | 87 |
| In hand 20261213-142328-5fe8bb | 1958 | 6.67 ms / 400 | 14.61 | 123.09 / 0.43 | 0 |

Stationary had at most 0.083% near-white pixels on the object across 1,200 PC tracking
JPEGs using label 1. The in-hand box reached the outer 2% on 1,741 rows. Both still
reported boxes on almost every row. Tracking can drift without reporting loss.
In both takes the old near-warning frames had higher median central sharpness than
the rest (43.2 vs 9.8 and 15.9 vs 12.1). Despite constant lens readback, the stationary
principal point spanned 5.7 × 7.1 pixels. Keep per-frame intrinsics and the focus lock.
See the [measured effect of changing focus](CAPTURE-SETUP-AND-COVERAGE.md).

### What changes

* Small objects use the near autofocus hint, scenes use far and other handheld modes
  allow the full range. At the settle deadline, a stable lens and fresh light data
  permit a lock attempt. The existing device verification still has to pass.
* Automatic exposure compares the tap patch with the centre over half a second.
  Severe agreement allows a half-stop correction to the starting meter. In very dim
  conditions, subject to hardware availability, a low torch request (0.08) precedes
  another focus and metering cycle. Disable it in Advanced for reflective surfaces.
  Scene scans and manual exposure policies do not request it.
* During capture, shutter, white balance and focus stay fixed. For objects, only a
  fresh interior box with recent calibrated depth near the lock distance can supply
  the second brightness reading. The middle half of that box and the image centre must
  agree. Scene compares centre and whole frame. A small reflection is insufficient.
  After 0.5 s of severe clipping or darkness, ISO can step by 0.1 EV at most every
  0.25 s, bounded to ±1.5 EV and hardware limits. Each step needs device readback.
  This can still affect colour matching. Global tone mapping can change, so blindly
  dividing sRGB by gain would be unreliable. No flicker detection is claimed.
* The exposure lock flag describes the verified starting exposure. See exposure_scope,
  per-frame ISO and shutter provenance, iso_relative_to_lock, next_iso_request and
  torch_level for actual behaviour. The old bundle structure and focus timestamp remain.
  frame_quality v1 uses sparse full-range Y with a flat-area diagonal noise estimate.
  Its samples differ from the decoded-video experiment above. Gyro and quality
  measurements continue after box loss. Low contrast alone cannot trigger a speed warning.
* For fully measured bins the PC considers candidates within 0.05 thumbnail pixels
  of the steadiest frame, then avoids severe exposure loss and breaks near ties
  using noise-adjusted detail. Missing or untrusted measurements keep the old ranking.
  All original frames and the mandatory seed are retained. In an approximate replay
  using decoded Stationary frames, saved flow and the depth/box checks, 3 of 300 choices
  changed. Mean eroded-mask Laplacian variance on those three tracking images rose
  from 42.2 to 48.4. Median across all 300 stayed 52.2. This does not establish a gain
  in reconstruction accuracy. New settings and thresholds still need [phone tests](CAPTURE-PHONE-PROTOCOL.md).

Earlier entries below describe the builds at the time.

## 2026-11-18: resolution switch, flip pass, two capture warnings

These change how a scan is recorded, so they had to exist before the printed benchmark objects
(PRINT-BENCHMARK.md) are scanned (EXISTING-PRODUCTS.md R2, R5, R7). Measured here: the
warning thresholds on six existing recordings, the server path on synthetic recordings. **Not
yet measured: anything on the phone** (encoder throughput, drops, depth sync, heat, file size at
4032×3024; the warnings live). That needs the device protocol at the end of this section.

### Resolution switch (R2)

- The intro screen has a **Resolution** picker for rear AVFoundation LiDAR: 1920 × 1440
  (default, unchanged) or 4032 × 3024 (A/B trial). It is not remembered between captures; a
  flip pass starts at the resolution of the pass before it.
- 4032 × 3024 takes only an exact 4032 × 3024 format at 30 fps with paired depth (full-range
  when offered, unbinned preferred; `CapturePolicy.preferredFormat(_:resolution:)`). If none
  exists, the capture refuses with a message; it never records another size. The 2026-11-08
  `capabilities.json` lists formats 43/44 (420v/420f, 1-30 fps) with 320 × 240 depth at 1-30 fps.
- Only an **unbinned** format counts for the 4032 arm. The video output is told not to resize
  buffers (`automaticallyConfiguresOutputBufferDimensions = false`,
  `deliversPreviewSizedOutputBuffers = false`); the first delivered buffer's size is written to the
  manifest (`rgb_delivered_size`) and, on the rear LiDAR camera, a size other than the selected
  format stops the recording with a failure. The server refuses a recording whose video segments
  are another size than its `rgb_format` (none of the 2,542 recordings on disk is, apart from
  deliberately broken test fixtures). These three guards come from Sol's review.
- The encoder keeps 0.25 bits per pixel per frame at both sizes (≈ 20.7 Mbit/s at 1920,
  ≈ 91 Mbit/s at 4032), so compression is not an A/B variable.
- Manifest, additive: `capture_settings` = `{version, resolution (recorded), resolution_requested,
  resolution_default, video_bitrate_bps, video_bits_per_pixel_frame, warnings{...}}`. ARKit and
  the front camera ignore the choice and record their default.
- The capture screen shows "First pass · 4032 × 3024" (or flip/retake) throughout.

### Flip pass (R7, phone side)

- After a pass, **Flip pass** records the object again in the
  same project. Before 2026-11-18 a new recording replaced the project's single `handheld`
  record (the old folder stayed on disk, but the project lost its upload and PC job). Now the
  pass before is kept in `earlierPasses`, each with its own Send, upload state and PC job.
  The project screen lists every pass.
- Manifest, additive: `pass_index` (1-based), `pass_role` (`first` or `flip`),
  `previous_pass_id`. A **retake** replaces the latest pass, keeps its index and role, and adds
  `replaces_pass_id`; the replaced recording stays on the phone. `capture_group_id` (the project
  UUID) and `pass_id` are unchanged.
- The flip pass takes the workflow (standing / in hand) and resolution of the pass before it.
- The PC job of a later pass is named "<project> · Pass 2 · flip (turned over) · 4032×3024".
- Server: each job records `capture` (group, pass, role, size, settings) when its upload is
  checked; `GET /api/groups/{project UUID}` and the job page list the passes of the object, a
  retake marks the recording it replaces `superseded`. Each pass is still processed on its own.
  No joint solve: passes share no pose gauge.

### Two capture warnings (R5 subset)

Only "moving too fast" and "too close" were added or changed; nothing else (no coverage dial, no
multi-height prompt), so the capture does not change during the test series. The existing
"object lost", "keep the whole object in view", "move a little closer" (beyond 0.45 m) and
exposure messages are unchanged. The separate "looks blurry" message is now part of "moving too
fast". Code: `CaptureWarnings` in `CapturePolicy.swift`, used by `HandheldFeedback`.

**Rule.** "Moving too fast" when any of these has held for 0.25 s (the server keeps the steadiest
frame of each 0.2 s, so shorter bursts cost nothing):

| term | definition | limit |
|---|---|---|
| predicted blur | `roi_flow_px_per_s × exposure_s / image width` | > 0.0025 (4.8 px at 1920, 10.1 px at 4032) |
| phone rotation during the exposure | `|gyro| × exposure_s` | > 0.015 rad |
| sharpness | box sharpness / recent best (decaying over 10 s), after 1 s of tracking | < 0.35 (the old "blurry" rule) |

"Too close" when the median calibrated object distance of the last 0.5 s is below the lens's
`minimumFocusDistance` + 10 mm (0.21 m on this phone; it was + 20 mm). Each warning stays at least
0.5 s once shown. New per-frame metadata: `gyro_rad_s`, `warning_moving_too_fast`,
`warning_too_close`, `minimum_focus_distance_m`.

**Measured** (`data/experiments/preprint-20261118/warnings/`, `thresholds.json`, `tables.md`,
`warn_sim.md`): six real recordings with reconstructions, all 1920 × 1440, three in hand (build16
8 ms exposure, toy 30 ms, scan2 8 ms) and three standing (cap8 8 ms, baseline 30 ms, scan1 8 ms);
88 runs matched to them by dataset revision. The SfM frame ids are the recordings' frame ids.
Outcome per selected view: unregistered (1 of 1,594: no signal), distrusted by the outline
consensus, and "weak" (fewer than half the SfM observations of its neighbours). Real blur was
measured as excess edge width in the object mask (checked on synthetic blur).

| predicted blur (px at 1920) | standing: weak views, obs. ratio, measured excess width | in hand: weak views, measured excess |
|---|---|---|
| 0-2 | 0 %, 1.0, 2.0-2.9 px | 5 %, 2.0-2.6 px |
| 2-4 | 1-4 %, 1.0, 2.5-5.0 | 2-3 %, 2.1-3.3 |
| 4-6 | 4 %, 1.03, 4.1-4.7 | **19 %**, 5.2-5.5 |
| 6-8 | 6 %, **0.84**, 8.5 | 0 % (7 views), 7.7 |
| 8-12 | **44 %**, **0.54**, 13 | — |

- Gyro × exposure, standing: weak views ≤ 1 % below 0.01 rad, 7 % at 0.01-0.015, 19 % at
  0.015-0.02, 27 % above. Raw rate does not work: 1.1 rad/s did no harm at 8 ms, 0.6 rad/s did at
  30 ms. In hand the phone barely turns (median 0.03 rad/s) and the gyro cannot see the object
  turn: the blur term does the work there.
- Distrusted views are equally common in every motion bin: they come in long runs (59 frames on
  scan1, 9-12 and 16 elsewhere), i.e. wrongly attached segments, not blur.
- Too close: in low-motion frames edge width rose by 3.7-4.6 px at 0.20-0.21 m (build16, scan1)
  and by 1.6-1.8 px at 0.21-0.22 m; cap8 stayed sharp to 0.18 m and scan2 (focus locked nearest)
  to 0.16 m. Close frames did not lose SfM quality.
- Share of scan time the rule would have warned (old app rule in brackets): build16 0 % (41 %),
  cap8 4 % (82 %), baseline 56 % (77 %), toy 29 % (60 %), scan1 2 % (88 %), scan2 0 % (75 %). At
  8 ms the old 90 px/s flow limit was 0.7 px of blur, so it fired most of the time. Too close
  (< 0.21 m): 7, 21, 17, 9, 22 and 76 % (scan2 was held close).

**Inferred, not measured.** Above 4 px each bin comes from one 30 ms recording (baseline or toy);
the 0.015 rad limit rests on baseline alone; six recordings, two objects. Resolution independence
follows from the units, not from a 4032 recording (none exists yet). The thresholds are a
judgement between the registration effect and the 0.7 mm target (0.7 mm at 0.25 m ≈ 3.9 px),
not fitted cut-offs. Outcomes are censored by the steadiest-frame pick. Flow and sharpness exist
every second frame only.

### Device test protocol (to run on the phone)

Nothing here has run on the phone yet (2026-11-18). The app build is GitHub run 44295753262 (`dist/ScanForge.ipa`,
installed with Sideloadly). Every number is read on the PC from the uploaded recording with
`server/scripts/check_capture.py <job id> ...`, not judged from the screen. The script exits non-zero and lists
problems for: delivered size ≠ format, RGB outside 29–30.5 fps, more than 0.5 % RGB frames dropped, depth on fewer
than 85 % of frames or a depth gap above 15 frames, thermal state or camera pressure "serious" or worse, an
incomplete video segment, and missing per-frame warning fields.

1. **Format, cool phone.** Leave the phone idle and unplugged for 10 min. Rear LiDAR, In hand, Resolution
   "4032 × 3024 (A/B trial)". Record any textured object for 60 s, moving normally. Send it to the PC.
2. **Format, warm phone.** Immediately record two more 60 s takes at 4032, then one at "1920 × 1440 (default)".
   Send all three. Pass if each 4032 take shows delivered 4032×3024, about 30 fps, no drops and depth on most
   frames, and the warm takes stay at "fair" or better. Report file size per minute (expected about 4× the 1920
   take, which is about 275 MB/min).
3. **Moving too fast.** One 1920 take of 40 s: 10 s slow, 10 s fast swings, 10 s slow, 10 s fast shaking. The
   banner "Moving too fast. Slow down." should appear during the fast parts only and stay at least half a second.
   The check script reports how often and how long it was shown.
4. **Too close.** One 1920 take: start at about 30 cm, move in to about 12 cm for 5 s, back out. "Too close (min
   21 cm)" should appear only near the object (the script prints the limit the phone used:
   minimum focus 200 mm + 10 mm).
5. **Flip pass and retake.** In a project, record pass 1. On the done screen tap "Flip pass", turn the
   object over and record pass 2. Then "Retake" once and record again. Send all
   three. On the PC, `GET /api/groups/<capture group id>` must list three passes: first (1), flip (2) and a retake
   that replaces pass 2, with pass 2 marked as replaced. The project screen on the phone must list the earlier
   passes.
6. **Server path at 4032.** Process one 4032 take normally. Check `report.json` → `resolution`
   (`image_width` 4032, `full_resolution` false: the 1920 feature and stereo budgets, the default). Full size is
   a separate PC run (`evaluate_job.py --set full_resolution=true`) while watching memory: the synthetic run
   needed 49.8 GB RAM and 15.7 GB GPU memory for 100 views (RECONSTRUCTION.md, 2026-11-18).

## 2026-11-08 build14 follow-up

Two real recordings were independently analysed in the preserved
`2026-11-08-build14-research-de7e5fa9e0dd40d588bb52639d81f2cd` directory.
Cap8 is the leading experimental candidate, with focus/viewpoint/gain/ISP and
order confounds; it is not promoted. No cap4 or further phone capture is needed
for this change. The earlier validation statements below describe their original
checkpoint; build14 subsequently passed hosted Swift/iOS/writer checks and was
installed. The current change adds the following bounded corrections.

`Bundle.verify().cadence` is additive and labelled `capture-cadence-v2`.
Historical `timing.*_fps`, `_rate`, `_gaps`, warnings and backend timestamp pairing
are unchanged. New reports separate `(N-1)/(last-first)` effective delivered rate,
reciprocal positive-median interval, and rates per continuous timestamp segment.
Nonincreasing/nonfinite timestamps make whole-window effective rate unavailable.
Discontinuities above .2 s start a new segment and do not manufacture missing
slots; start/end gaps are not extrapolated. Quarter-slot tolerance around the
nearest integer admits jittered doubled intervals on either side of 2x. Off-grid
intervals are counted as ambiguous, not forced into the slot count. This is a
diagnostic fixed-cadence model, never proof of the physical drop cause.

RGB uses valid per-sample durations, then selected RGB fps, then observed median;
duration variation above 5% is labelled. Depth uses its own positive median:
the stored depth-format fps can inherit the selected RGB rate and is not an
independent measurement of depth cadence. Sustained slower/variable depth can
still hide missing slots; that limitation and model provenance are recorded.
Nil synchronized entries, explicit source flags, encoder rejection and manifest
source/writer counters stay separate; absent metadata remains unknown, not zero.
All-recording, phase and post-verified-lock scan summaries are separate, using
own sample timestamps in `t0,t1)` windows. The two real scan depth rates are
28.861/28.676 fps with 64/79 inferred one-slot holes, despite ~30 fps median
interval rates. Missing timestamp pairs remain 65/80; row offsets are not a
physical lag. Benchmark version is now `capture-input-benchmark-v2-cadence`;
existing benchmark destinations/reports are never overwritten.

Rear AVFoundation live distance uses `CalibratedDistance`, a four-entry measured
ROI/K history bounded to .2 s, with half the RGB sample duration (selected-rate
fallback), capped at 25 ms, as association tolerance. Carried 15 Hz tracker boxes
are not invented 30 Hz measurements. Depth is considered on every callback,
including depth-only rows, after the current tracker update. A future ROI is not
buffered or interpolated. No camera image, depth payload or world pose is retained.
Callbacks from untracked RGB times can therefore be explicitly unavailable.
When Vision instance segmentation cannot initialize the rear seed box, its
existing 10 cm projected-square fallback now assumes 30 cm standoff. It deliberately
does not use the unassociated callback depth at the tap; this rare startup-size
approximation also needs device validation.

For each sample, at most 4096 original depth pixels are unprojected with its own
K and numerically inverted forward LUT, then projected with the associated RGB
K and lens model into that ROI. Both grids use integer-centre coordinates;
corner-origin K becomes `scale*Kraw` followed by a -0.5 shift, and LUT evaluation
stays in the raw corner reference domain. Registered depth uses identity image
extrinsics; the physical translation is not applied again. The associated RGB
corner origin and borrowing that depth sample's LUT for RGB remain **explicitly
experimental**. Direct distorted-grid cancellation was considered but is not
assumed for distinct K/grids without evidence. Neither method validates physical
registration. Calibration/source/aspect/support failures have no normalized-box
fallback. Median positive z is advisory axial depth in a tracker ROI, not a mask,
Euclidean range or a physical focus-distance measurement. Minimum support is ten
positive samples and 50% validity, labelled provisional.

New `roi_depth` v1 metadata belongs to the depth callback row and includes
associated RGB PTS, depth PTS, tolerance, support, unavailable reason, generation
and model provenance. `roi_distance_m` is no longer emitted by this rear path;
historical/front/ARKit values retain their old semantics. `roi_measured_rgb_pts`
identifies carried tracker boxes. The UI can retain an explicitly age-labelled
recent measurement for at most 150 ms across ordinary missing/unmatched callbacks;
the native result also records delivery-based sample age so a delayed depth-only
callback cannot make an old reading fresh. A 50 ms UI refresh checks the reading's
expiry even during a complete callback stall; advice also checks freshness.
loss, calibration/support failure and lifecycle resets clear it. An unavailable
distance is shown explicitly. A separate association reset preserves the tracker
and seed generation at preparation/retry, lock, phase and end-of-pass boundaries;
new sensor/pass instances have no shared history. Front TrueDepth and ARKit keep
their source-specific experimental behavior. This change does not alter the
separate optional live ICP/coverage model or promote its poses.

Six new pure/hosted Swift tests cover calibrated correspondence against independent
Python golden vectors, varying own-sample K/LUT, pixel conventions, identity versus
physical extrinsics, timing/age, bounded history/reset and unavailable support.
Python tests cover cadence jitter, variable durations, discontinuities, boundaries,
flags and CPU diagnostic PnP direction/withheld-match behavior. Phone runtime
latency and real guidance still require device validation; hosted tests cannot
establish those. See [the calibrated local pose audit (archived)
for existing-recording evidence and the explicitly unrun GPU refinement experiment.

## Capture behavior

- Rear AVFoundation wide + LiDAR remains the default. Fixed zoom, HDR/stabilization
  off and unfiltered depth remain in the handheld path. Front TrueDepth and ARKit
  remain separate experimental paths.
- Runtime inventory records every supported RGB/depth format pair, complete rate
  ranges, binning, exposure/ISO limits, photo dimension limits, color spaces and
  device/focus support. Selection targets 1920×1440 at 30 fps, uses intersecting
  RGB/depth rates when reported, prefers nonbinned at equal RGB dimensions and selects the largest
  compatible depth format with deterministic ties. Fixed and fractional-rate
  fallbacks are preserved. If depth ranges are unreported, a compatible format uses
  a supported RGB rate and Apple's video-derived depth scheduler; the unknown depth
  cadence is labelled and measured separately, not claimed equal to RGB. Requested
  and selected settings are recorded.
- `legacy`, `cap8` and `cap4` exposure choices are available for rear AVFoundation.
  Caps apply after format/preset selection and are clamped to format bounds, with
  requested and actual ceilings logged. Exact framework CMTime bounds are retained;
  the cap is reapplied/read after session start and read again at lock. They are AE ceilings, not promises that
  every sample uses that exposure. High ISO/negative exposure offset warns; the
  selected cap is never silently relaxed to brighten a recording.
- Rear preparation requires at least 2 seconds and 300 ms continuously without
  AF/AE/WB adjustment, with a 5 second limit. Focus/exposure/WB modes and values are
  read back after locking; unsuccessful settling or verification stays in recorded
  preparation with a retry button. The observation window starts after seed work;
  preparation is bounded to 30 seconds/three attempts, with attempt history. Storage
  and recording deadlines reserve that budget plus a full 60-second scan. The tapped
  seed is retained; retry success clears the active preparation error.
- In-hand and stationary-object choices share the AVFoundation path. Group identity
  is the project UUID; each recording has a fresh pass UUID. A stationary-object flip
  requires another recording/pass. Grouping never establishes a common pose gauge.

## Additive recording metadata

The format remains `scanforge-rgbd` v1; `capture_policy.version` is 2.
`calibration.json` stays first-write-only. Existing payload hashes, metadata byte
prefixes and atomic checkpoints remain authoritative.

`frames.jsonl` adds `rgb_sample_pts`, `synchronized_rgb_timestamp`,
`rgb_sample_duration_s` when valid, `depth_timestamp` (including flagged depth
drops), `callback_id` and `host_delivery_time`. Sync states distinguish a nil
synchronized-data entry from a flagged drop. Encoder rejection is a separate storage
state. A callback with neither payload remains a metadata event; absence alone
does not establish a late drop. These are reported clocks, not physical timing proof.

Each delivered AVFoundation depth sample carries inline `depth_cal` version 2:
raw AVCameraCalibrationData K/reference dimensions and distortion center are retained
in Apple's documented top-left pixel-corner coordinates, alongside raw LUTs and
separately labelled physical extrinsics. At the boundary, corner-origin K becomes
`T(-0.5,-0.5) * diag(sx,sy,1) * Kraw` in integer pixel-centre coordinates. LUTs are
evaluated in the original corner domain, retaining Apple's raw center and radius.

The RGB CoreMedia attachment retains raw K, its own origin tag and provenance.
Its corner-origin treatment is an **experimental assumption** for coherence with
associated depth calibration: the attachment API does not explicitly document that
origin. AVCameraCalibrationData documentation is not cited as proof for RGB/ARKit
attachments. Untagged historical data keeps its previous integer-centre assumption,
now labelled. Version 1 inline calibration remains backwards-readable. `depth_observation` records quality, accuracy, filtering and actual
conversion provenance. Float32 source values remain losslessly packed Float32.
Apple's quality/absolute flags do not certify physical accuracy; delivered depth
is not described as independent raw LiDAR returns.

Callback-observed exposure, ISO, focus, white balance and their observation time
are explicitly labelled as device readbacks. `sample_exif` is recorded only when
supplied, and sample exposure/ISO are preferred when valid. Motion association records its sample timestamp and signed time error.
Color primaries/transfer/matrix/range are retained in frame metadata and encoded
stream tags where a complete supported tag triple is supplied; partial tags are
retained as metadata without constructing invalid encoder settings. Derived image metadata retains their source and WB provenance.

ROI measurements include existing flow/sharpness/distance plus sampled luma and
dark/bright fractions. Predicted blur is a normal-flow proxy times sample/observed shutter,
not measured physical blur. These remain advisory and create no rejection mask.
Near-focus advice uses runtime minimum focus distance plus a provisional 20 mm;
unknown minimum distance uses a labelled 220 mm fallback. Pressure, thermal state,
delivery gaps and recording payload backlog are recorded.

## Storage and recovery

The 64 MiB recording payload budget includes pending depth/confidence/JSONL/motion
and queued IO payloads. A chunk retains its reservation when queued; release occurs
after its IO block exits. Complete frame admission reserves JSONL and depth **before
RGB encoding**, so racing motion cannot consume the frame's metadata allowance.
AVAssetWriter owns its encoder buffers; the budget is not a total process
memory limit. Compression scratch, preview and analysis allocations are separate.

Exhaustion stops with failed status and a reason detail, retaining the last atomic
checkpoint. Failure recovery uses `committed_prefix_only: true`; new readers honor
that prefix even for failed status. The server accepts only explicitly recovered
failed prefixes with a reason, emits a failure warning, and still requires all normal
checksums, usable RGB/depth, seed and calibration checks. Ordinary failed recordings
and damaged committed prefixes remain blocked. First calibration hashes are never rewritten.
No queued depth observations are silently shed to continue scanning.

## Server boundary

`handheld/capture_calibration.py` owns optical calibration and association.
`handheld/calibration.py` continues to own the unchanged E3 measured sensor-bias
table APIs; these concepts are separate.

Timestamp pairing and its existing half-depth-interval tolerance are preserved.
Depth K resolves from the depth sample first, then timestamp-associated RGB K with
legacy calibration, then a labelled first-calibration fallback. Callback-row RGB K
is no longer used to infer timing. Independent RGB/depth K are stored in derivation
provenance. Registered depth uses an identity image extrinsic, never the physical
LiDAR-to-wide translation again. New inline depth K is not subjected to the legacy
assertion that it equals scaled RGB K. "Registered" here means a common optical frame,
not an assertion of identical pixel grids. Each grid uses its own K and lens model.
`H = Krgb * inv(Kd)` is logged only for rectified pinhole grids at a common reference;
it is not a homography between distorted raw images or proof of physical registration.
Disagreement above a provisional one-native-pixel advisory is telemetry, not a rejection.
Camera metadata describes structural checks; adaptation no longer mutates it to
claim globally verified registration.

Per-frame LUTs reach RGB remapping, depth remapping, coordinate conversion and mask
prompt coordinates. The legacy depth-intrinsics helper uses the same resolver.
Invalid inline calibration fails explicitly with the unusable observation ID;
the whole derivation aborts rather than silently falling back or publishing a partly
calibrated result. E0 uses up to 30,000 per-sample calibrated original-ray points for
inline recordings, including varying K/nonzero LUTs. Untagged E0 keeps its labelled
historical median-map approximation. Plane residuals remain static-protocol
consistency statistics, not absolute accuracy or certified sensor noise.

Derivations are labelled `capture-calibration-v3-origin-aware`. Ingest refuses to overwrite a
previous derivation version; use a new experiment/job destination. Existing common
camera/BundleSDF raster interfaces and historical rejection logic remain intact.
No tracking-only poses are promoted to refined poses.

## Validation and next measurements

The Python synthetic checks cover callback offsets/gaps, distinct K, varying LUTs
through mask coordinates, units/pixel centres, no doubled physical extrinsic,
invalid metadata and metadata-only/failed-prefix recovery. The affected regression
suites include scale/E3 experiments and masks.

Pure Swift tests are in `Tests/CapturePolicyTests` (`swift test`), also exposed as
an iOS unit-test target. Hosted `RecordingWriterTests` are written to exercise real writer
checkpoint recovery, pending plus queued payload exhaustion and a motion failure
after RGB acceptance before JSONL publication. HEVC-dependent coverage explicitly
skips when the runtime cannot encode it. These tests require execution on a Swift/
Xcode host; adding them does not establish iOS compilation or device behavior.
The workflow now includes a simulator `xcodebuild test` step and both test targets.
It has not been triggered here. The cumulative-budget tests use motion payloads
that fit an empty budget and only fail with retained queued/pending/frame bytes.

Before release: macOS/Xcode app build, pure-policy tests, hosted writer tests and a
real rear-LiDAR smoke test. No build has been pushed or triggered externally here.
Then alternate legacy/8 ms/4 ms policy order on the same object/light/distance bands,
with guided still and moving portions. Repeat the two finalists three times, test
both workflows and a depth-main synchronizer arm. Compare sharpness, clipping/noise,
valid ROI depth, gaps and refined-pose coverage with the same backend/config.
Promotion requires repeatable image/registration benefit, no median refined-view
coverage reduction and at most five percentage points of valid ROI depth loss.
There is no automatic default promotion.

The offline benchmark described below is implemented. Hardware-only high-resolution
video/photo/ARKit arms remain future work. Photo poses must be
registered independently; gaps over 0.2 s require explicit segmentation. Future
physical bias/repeatability checks need measured references with uncertainty;
plane-fit residuals alone cannot certify absolute accuracy or isolate pose error.

## Offline command

From `server/`, using the server virtual environment:

```powershell
& C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe -B -m scanforge_server.cli benchmark-capture `
  C:/Users/samue/ScanForgeServer/data/jobs/20261102-001924-a12e1a `
  --out C:/Users/samue/ScanForgeServer/data/capture_benchmarks/choose-a-new-name `
  --max-pairs 4 --downsample-side 640 --features 2000
```

The source may be an extracted recording directory or a job with exactly one
recording. Existing output directories and outputs inside the source are refused.
The command does not extract archives into jobs, ingest, invoke GPU models, run
tracking/fusion or access existing derived images as input.

It hashes the recording before and after, verifies committed checksums/prefixes,
and streams original video segments through the existing decoder. Up to 12 sampled
adjacent pairs are allowed (four by default). Gaps over 0.2 seconds and non-positive
timestamp gaps are explicit segment boundaries and are not registered. Selected native images are
exported losslessly to `native/*.png` with source and decoded-pixel hashes. They
retain native distortion/mirroring. `camera.json` and `spaces.json` provide their
per-observation calibrated coordinate access.

The native feature arm reads the full decoded image, including widths beyond
1920 pixels. The comparison arm area-downsamples the same original observations.
SIFT feature coordinates from both arms pass through the same per-frame calibration
before epipolar RANSAC, with the same feature budget and thresholds expressed in
common native pixels. Match/inlier counts and residuals are diagnostics; backgrounds,
hands, texture and degenerate motion can influence them. They are not registered
camera poses and do not independently establish a resolution benefit.

The native-ray diagnostic unprojects original depth pixels with their resolved K
and LUT, then compares retained raster samples with those original rays. It reports
lateral/axial coordinate approximation, valid depth and calibrated ROI coverage when
a registered RGB ROI is available. It neither restores historical reconstruction
rejections nor estimates physical sensor error. `report.json` includes runtime/code/
input/output hashes, derivation versions, timing/drop/calibration/quality summaries,
pair boundaries, warnings and limitations. New tests check source immutability,
overwrite/nested-output refusal, actual timestamp/inline calibration, full-resolution
feature access and gap handling. Identical resolution arms are labelled as such.
Identity z-depth axial differences are labelled algebraically zero, not independent
measurement. If processing fails after output creation, a failed/incomplete report
is written when the filesystem permits; the new directory is retained for diagnosis.

## Checkpoint results and review

Checkpoint validation on Windows (2026-11-06), after the review fixes: full server
regression **1,284 passed, 28 skipped** (206.65 s). This includes the new origin/LUT
common-ray tests, end-to-end ingestion of recovered failure prefixes, corrupt-prefix
refusal, benchmark partial-failure reporting and resolution-arm labels. `git diff
--check` and YAML parsing passed. Swift/Xcode tests were **not run**: `swift` is absent
on this machine. Both hosted and pure-policy tests are wired into the future macOS
workflow, which has not been triggered. All five protected reconstruction files
match their saved baseline hashes; the E3 `calibration.py` matches HEAD exactly.

The refreshed saved-duck command produced eight original 1920×1440 RGB observations
and four adjacent-pair diagnostics in 17.51 s. Its recording hashes matched before
and after; source verification had no errors, and code/output artifact hashes were
verified. The immutable result is
`C:/Users/samue/ScanForgeServer/data/capture_benchmarks/duck-input-origin-v3-852f69e8-8fec-4a26-bbc7-67a982135534/report.json`.
Earlier benchmark directories remain intact. The duck recording has **zero inline
calibration samples**: it exercises legacy decoding, not the new Apple-origin path.
Native feature support is sparse in these observations; fitted epipolar residuals
and nearest-raster differences establish neither a resolution benefit nor physical
accuracy. No exposure policy was promoted.

Opus 5.5 HIGH completed one read-only review. Its concrete storage, encoder, test,
clock, preparation, AE, provenance and benchmark findings were addressed locally.
The forced-K-equality recommendation was not adopted, with supervisor agreement:
same optical frame does not assert an identical pixel grid. The source-origin
finding led to the explicit boundary above, rather than an undocumented half-pixel
shift. Invalid inline metadata still aborts the whole derivation, now stated
explicitly. E0 now uses calibrated per-sample rays for new data rather than disabling
all nonzero-LUT recordings. No duplicate review was launched. The corrected changes
were verified by the Python suite; they have not received another independent review.

Remaining release evidence: macOS app/test compilation and simulator writer tests,
real-device capture/settling/backpressure smoke tests, actual format/cadence/color
readbacks, RGB attachment-origin validation, controlled shutter/noise comparisons,
high-resolution hardware arms and physical reference measurements. No phone/Mac is
connected, and no production ingest, GPU run, push, PR or external build was performed.

## Changed-file inventory

- Capture policy/inventory/source/writer: `ScanForge/Lab/CapturePolicy.swift`,
  `LabCapabilities.swift`, `LabCaptureSource.swift`, `RGBDRecordingWriter.swift`.
- Workflow/preparation/feedback/recovery: `ScanForge/Handheld/HandheldCaptureModel.swift`,
  `HandheldCaptureView.swift`, `HandheldFeedback.swift`, `HandheldRecording.swift`.
- Tests/build wiring: `Package.swift`, `Tests/CapturePolicyTests`,
  `Tests/RecordingWriterTests`, `project.yml`, `.github/workflows/build.yml`, `.gitignore`.
- Server: `server/scanforge_server/handheld/capture_calibration.py`,
  `capture_benchmark.py`, `adapter.py`, `bundle.py`, `ingest.py`, plus
  `server/scanforge_server/cli.py` and the two new capture test modules.
- Documentation: this file. The pre-existing reconstruction changes are excluded.

## Primary API references

- [Apple: calibration K origin](https://developer.apple.com/documentation/avfoundation/avcameracalibrationdata/intrinsicmatrix)
- [Apple: distortion center origin](https://developer.apple.com/documentation/avfoundation/avcameracalibrationdata/lensdistortioncenter)
- [Apple: depth cadence follows video](https://developer.apple.com/documentation/avfoundation/avcapturedevice/activedepthdataformat)
- [Apple: LiDAR capture](https://developer.apple.com/documentation/avfoundation/capturing-depth-using-the-lidar-camera)
- [Apple: AE ceiling and reset semantics](https://developer.apple.com/documentation/avfoundation/avcapturedevice/activemaxexposureduration)
- [Apple: photo dimension inventory](https://developer.apple.com/documentation/avfoundation/avcapturedevice/format/supportedmaxphotodimensions)
- [Apple: face-driven AF](https://developer.apple.com/documentation/avfoundation/avcapturedevice/isfacedrivenautofocusenabled)
- [Apple: face-driven AE](https://developer.apple.com/documentation/avfoundation/avcapturedevice/isfacedrivenautoexposureenabled)
- [Apple: pixel buffer color attachments](https://developer.apple.com/documentation/corevideo/cvbuffercopyattachment(_:_:_:))
- [OpenCV: SIFT](https://docs.opencv.org/4.x/da/df5/tutorial_py_sift_intro.html)
- [OpenCV: epipolar geometry and calibration](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
