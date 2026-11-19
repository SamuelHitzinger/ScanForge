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

The 3D mesh is the persistent display. The old preview dots are removed; delayed
meshes must not be projected onto a newer moving-object image.
Return to the first object orientation and compare measured surface locations offline.
Use the causal replay and surface validation tools linked in
`server/scripts/coverage/evidence/swift-object-visual-20261118.md`; the current real
replay has substantial accumulated drift. A smooth phone animation does not qualify
surface accuracy or reconstruction completeness.

## 6. Detailed surface mesh

Use the mesh build for a close textured print, a standing object and a larger stationary
scene. Make matched 60 s mesh-on/mesh-off recordings at 4032 × 3024/30 fps. Upload both
and run `server/scripts/check_capture.py --json`; require zero additional RGB drops,
unchanged depth cadence, empty `mesh_source_faults`/`sample_integrity_faults`, and no
serious thermal state. Record mesh worker maximum time, publication count, age and
capacity flags alongside pose-worker latency. PC replay timings do not satisfy this.

Inspect a small notch, thin edge and unscanned backside. The detailed mesh should show
connected surfaces and leave unknown holes open. Expand the map, rotate and zoom it,
then enable triangle edges. The recording must continue while inspecting. At capacity
the UI must explain that another pass is needed; it must not imply newly viewed areas
were added. Check live and saved-pass layouts on the actual iPhone screen.

Return to the starting view on both stationary and in-hand recordings. Compare repeated
surface locations with independent PC correspondences and reconstruction before treating
green as reliable capture guidance. In-hand global drift is still an open gate. The
[mesh report](LIVE-SURFACE-MESH.md) separates verified detail from this limitation.

## 7. Verified revisits and drift correction — 2026-11-19

The new in-hand path uses occasional 1280-pixel images to recognize earlier surfaces,
then rebuilds the retained mesh. On one recorded full turn, endpoint drift fell from
19.6 cm / 80° to 1.9 cm / 8.7°. This is replay evidence, not a phone result.

Record a slowly turning textured print for 60 s, returning to at least two recognizable
earlier orientations. Keep the object above the locked minimum-focus distance. Repeat
with coverage disabled under the same lighting. Run `check_capture.py --json` on both.
Require empty `revisit_source_faults`, no additional recording drops, unchanged depth
cadence, and no serious thermal state. Compare `accepted_revisit_corrections`,
`mesh_global_pose_revision`, mesh `pose_rebuilds`, copy latency and revisit-worker
maximum time. A nonzero accepted count must eventually appear in the rebuilt mesh's
revision; a recording ending while background work is pending may omit that work.

Use Xcode/device memory diagnostics when available: the sparse archive has a 42.6 MB
bound, but SIFT's temporary allocations made the single-thread host replay peak 241 MiB. Host
timing and memory do not establish phone performance. Check expansion/orbit controls
while a correction rebuilds the mesh, and verify no old and corrected surfaces remain
as permanent duplicates. Repeated views must not erase measured thin edges.

Repeat with an untextured/symmetric object and a short pass with no return view. If no
revisit is verified, the app must not invent one or claim drift has been removed. The
existing lost-track/new-recording rule still applies. Compare repeated surface locations
and printed truth offline before treating coverage colours as an accuracy guarantee.

## 8. Preview readiness regression — 2026-11-19

**Update:** live coverage is now suspended in normal builds. Mesh-specific steps below
apply only to a development build with `SCANFORGE_EXPERIMENTAL_LIVE_COVERAGE` enabled.
For normal builds, verify that an upgrade with both old overlay preferences enabled
shows no live-guidance controls, mesh or heuristic panels, model-download requirement,
or coverage summary. Preview, selection, manual Start, recording and upload must still
work. Repeat without EdgeTAM installed. See [current status](LIVE-SURFACE-MESH.md).

The first physical build-28 test had no installed EdgeTAM models. Its saved manifest
reported `segmentation_unavailable`, zero submitted/processed coverage frames, and
2,282 RGB frames at 4032 × 3024 with zero source or writer RGB drops. The old empty
view incorrectly said it was building a mesh. The PC's Tailscale proxy was running
while the local server was stopped, explaining HTTP 502. The server was restarted
and the existing login-startup entry enabled; both authenticated `/api/me` and
`/api/models` succeeded using the phone's saved pairing configuration.

For the corrected build, press Continue with in-hand mesh enabled. Missing models
must download and compile before the camera opens; installation failure must remain
on the setup screen with an error. This one-time setup needs the paired PC. Once
installed, live tracking and meshing run on the phone.

Leave the preview open for at least 30 seconds, tap the object, and wait at Ready.
There must be no recording timer, file-writing frames, automatic countdown, or new
pass until Start recording is pressed. Cancel preview must retain the previous pass.
If the tracked object is wrong or lost, Choose object again must permit reselection.
Press Start recording: its fresh encoded seed must belong to this recording; the
preview image must not be assigned a recorded frame ID. Check the countdown, upright
phase and scan phase, then stop and inspect the actual mesh/status. Retry the saved
build-28 upload too; do not delete it to recover from an upload error.

Evidence: `server/scripts/coverage/evidence/device-readiness-20261119.json`.
This diagnoses the empty mesh in that test; it does not qualify on-phone performance
with EdgeTAM and the mesher enabled. Repeat the paired recording checks above.
