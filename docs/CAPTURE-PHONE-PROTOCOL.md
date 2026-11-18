# Capture qualification — 2026-11-18

Use one recorded app build and the iPhone 16 Pro Max. Save build, OS, workflow, lighting,
print identifier and take order with every job. Commit, push and GitHub Actions build
still need approval. None of the checks below has been run on the phone for this change.

The user chose to build these features before scanning all five composite prints. First
qualify the recorder and select the settings on a small pilot, then keep those choices
fixed for the five-print series. Do not silently mix the old frozen IPA with this build.

## 1. Recorder and automatic setup

Use a stationary textured print, bright diffuse light, approximately 25–30 cm working
distance, a cool phone and enough storage. Tap from the distance used during the scan.

1. Record one 60 s take at manual 1920, coverage off, automatic exposure.
2. Record three 60 s takes at automatic resolution, coverage off. Confirm the manifest
   says the selected and delivered sizes are 4032×3024, or gives the explicit fallback reason.
3. If those pass, record three equivalent takes with the experimental surface map on.
   Leave the older optional segmentation preview off so this comparison isolates the map.
4. Upload each recording and run:

   ```powershell
   $scanPython = 'C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe'
   & $scanPython server/scripts/check_capture.py <job-id-or-bundle-path> --json
   ```

Acceptance: **zero RGB source/writer drops and zero unexplained RGB timestamp gaps**,
correct delivered size, complete video segments, paired depth on at least 85% of stored
RGB frames, no depth absence longer than 0.5 s and no serious/critical heat. Investigate
every reported drop or gap even if the average frame rate is 30. Coverage must not add
drops, gaps or thermal failures. A 0.5% automatic fallback threshold is not the zero-drop
qualification criterion. Do not force a hot phone to finish a test.

Inspect `capture_settings.auto_setup`: requested and actual shutter/ISO, verified focus,
white-balance and exposure locks, sRGB readback, tone-mapping support/request/readback,
focus distance/range and resolution reason. Missing values mean unknown. The policy is
provisional; `flicker` is explicitly unevaluated. Repeat one short bright and one dim
take to check the light advice and hardware-clamped exposure. Repeat a failed-full-resolution
case only after diagnosing it; the next automatic take should record the downgrade reason.

## 2. Choose the shutter using reconstruction

For each workflow, use the same print, scan path/duration, working distance and lighting.
Compare **8 ms ceiling**, **4 ms ceiling** and **Automatic** in randomized order, three
repetitions per setting. These are ceilings; compare the *actual* exposure and ISO logged
in the frames. Keep resolution, tone mapping and PC reconstruction options fixed.

Run the existing PC pipeline and `server/scripts/recon/score_print.py` on each output
using that print's matching truth model. Record registered/trusted views, stereo-supported
surface, accuracy and completeness, along with capture blur, exposure and drop diagnostics.
Separate lighting and motion effects; a single prettier-looking video cannot choose the
policy. Choose a policy only after the repeated reconstruction scores support it.

Recovery check: background the app during one short take, then reopen it. Confirm the
interrupted manifest references only committed video/depth and retains capture health.
Recovered coverage samples must name committed RGB and depth timestamps; aggregate
full-pass map counts belong only in `runtime_diagnostics`. A full-resolution fallback
decision must remain in the next take even when final saving fails. The injected writer
failure test covers that metadata path; do not fill phone storage to manufacture a failure.

## 3. Focus and tone mapping

- **Focus:** lock on a textured target at 25 cm. Slowly vary distance from 15 to 45 cm.
  Use uploaded frame edge sharpness versus calibrated distance to compare the warnings
  with actual softness. The thin-lens range is an estimate, not measured depth of field.
- **Tone mapping:** use the Advanced global-tone-mapping switch. With fixed lighting,
  record the same static textured target while a bright panel enters/leaves the edge of
  the image, once on and once off. Verify support and actual readback. Compare target
  luma and feature/stereo consistency, with matching logged exposure and focus. Repeat
  an orbit pair if the screening shows a difference. The global curve can still change.
- **Flicker:** capture a known flickering lamp and daylight at the chosen exposures.
  Examine row brightness/banding offline. This build does not claim runtime flicker
  detection or automatically select a mains period.

## 4. Stationary coverage experiment

Record an orbit around a static object with textured, non-planar surroundings, including
a return to the starting view. Then deliberately show a largely blank wall and return.
Read `manifest.coverage.samples`: each pose must refer to its exact RGB timestamp and
logged depth sample. Compare live poses with the offline scene pose solve, and compare
revisited surface positions before interpreting a coloured cell as the same surface.
Tracking loss/degeneracy must freeze accumulation; recovery must preserve the same map.

```powershell
& $scanPython server/scripts/coverage/replay.py bundle <bundle-path> --out <report.json>
```

Check rate/skips, maximum latency, tracking state, same-map recovery, map capacity and
memory in addition to recorder health. Red/yellow/green currently mean one/two/three
independent qualified views of *measured* surfaces. Unknown regions are untinted.
Neither green nor the share of observed cells means the object is complete. The current
quality rule fails one synthetic reconstruction check, so it remains experimental.

## 5. In-hand coverage experiment

Install EdgeTAM, enable the experimental surface view map, and record a textured rigid
print turning slowly through a full turn at 25–30 cm. Use the same lighting and camera
settings for a map-off take. Run `check_capture.py --json` on both uploads.

Require zero additional source/writer drops at 4032 × 3024, stable depth cadence, and no
serious thermal state. Inspect coverage worker/copy latency, mask age, busy skips and
`sample_integrity_faults` (must be empty). Each mask time must equal the admitted RGB
and live-pose timestamp. Geometry must name a committed depth sample. RGB-only poses
must have no depth timestamp and must not add surfaces or colours. Confirm Core ML
masks follow the whole object, not just the tapped protrusion or the hand.

Repeat with a brief depth dropout and then a deliberate target occlusion. Missing depth
may retain the same object frame through image landmarks; missing masks must pause
guidance and clear tint. Once pose continuity is lost for over 0.4 s, expect a new-recording
prompt and no new gauge in the existing map. Recording itself must continue normally.

The 3D view map is the persistent display. In-hand preview tint appears only when its
RGB timestamp matches the displayed image; delayed masks must not tint a newer frame.
Return to the first object orientation and compare measured surface locations offline.
Use the causal replay and surface validation tools linked in
`server/scripts/coverage/evidence/swift-object-visual-20261118.md`; the current real
replay has substantial accumulated drift. A smooth phone animation does not qualify
surface accuracy or reconstruction completeness.
