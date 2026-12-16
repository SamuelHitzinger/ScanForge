# Capture qualification

## 2026-12-16 — In-hand focus after tracking loss

Build 155 recorded the 4032 × 3024 carton scan (job 20261216-164402-9ed3e1)
with refocus enabled. It accepted the 14.08 ms shutter for a 14 ms request.
Vision stopped providing a measured box 1.43 s into the scan. Lens position
stayed at 0.160784 across 1,979 stored RGB frames with no focus transitions.
The initial estimated focus was 20 cm. The centre of the depth map moved out
to about 34 cm, then returned. In the warm 15 fps video phase only 444 of
888 RGB callbacks carried depth.

Build 156 enables refocus by default for new normal In hand object scans
with Automatic exposure. With no box, use a fresh registered depth map
to check a central foreground surface. This drives focus only. It never
relabels the target or earns coverage. A stable change in optical distance
can trigger a one-shot autofocus request even after sharpness history
expires. The centre hold is 0.8 s, the tracked hold 0.6 s, with at least
3 s between attempts and at most eight per scan. Avoid new sweeps in the
last 1.5 s before the recording deadline. Reset the independent depth
limit once video drops to 15 fps so depth can follow video.

Replaying the Swift policy on the 1,184 lost-box depth samples in this
scan, assuming the lens reaches each target, requested focus at 34.69 s
and 53.35 s. Check real lens movement, mask detail, per-frame K, transition
exclusion and actual depth cadence on a fresh near–far–near take. Watch for
focus on a hand or the table when it fills the centre. The default resolution
may fall back to 1920 × 1440 after the previous full-resolution depth gaps.

## 2026-12-16 — Shutter rounding regression

Build 154 stopped before Record with only “custom shutter exceeded the motion
bound” on the 4032 × 3024 preview. The actual exposure was not recorded.
The requested-duration check allowed 2% while the separate limit allowed
20 µs. Check both 14 ms in hand and 10 ms stationary with small positive
readback errors. The request stays bounded and the same tolerance applies
to setup and in-scan changes. A larger overshoot gets one shorter request
with ISO compensation. If custom verification fails, check a fixed lock
independently, including cadence. Inspect rgb_format.locks.custom_attempt
and exposure_scope. Fixed fallback has no adaptive shutter or gain.

For a phone check, use the original mixed-light scene and Automatic settings.
Record should become available even if the primary preview box disappears.
Verify exposure, ISO, camera mode, drops and the recorded seed on the PC.
Brief tracking recovery needs two strong observations overlapping the last
box within 0.8 s. Longer gaps retain the previous seed fallback.

## 2026-12-15 — Next build, after the two build 152 control scans

Keep the two controls at 1920 × 1440. Repeat the same views and lighting on
the updated build, with quality extension off for the timed comparison. Compare
inside the same object's PC masks, including loss intervals. Inspect the
shutter × ISO product and time to settle, noise, repeat-view colour, median
and worst-decile blur, clipped object pixels, mask drift and registration.
Run the print benchmark before changing default experimental options.

Test the experiments independently. Verify that a pause at a new distance
can trigger a single focus sweep, that no sweeping frame becomes a working
view, and that the same shape registers before and after the change. For
Apple Log, check for Main10 output, paired 320 × 180 depth, unchanged colour
on return and highlight recovery. Use the new PC decoder. For macro, inspect
saved close-ups separately. Check both object directions and depth stability
across temperature-driven rate changes. A full extra 30 s under lost tracking
is a bounded fallback. Direction counts alone cannot establish full coverage.

## 2026-12-13 — Adaptive rear capture, pending device validation

Keep this separate from the ongoing print benchmark. Record two 60 s passes after
the phone is available. Save the build and job IDs. Run `python server/scripts/check_capture.py --json JOB1 JOB2`.

1. Stationary, a matte textured print with a dim start, a bright window behind it
   during the orbit, then a return to the starting light. Keep some white detail
   on the object. Check torch level before lock, any glare, gain requests and actual
   EXIF, banding, clipping inside PC masks, frame drops and heat. A window alone
   should leave gain alone. Check colour agreement on return to the same view.
2. In hand, turn a dark or shiny part over a cluttered table and move through the
   near limit and back out. Check noise, sharpness inside PC masks, lock readback,
   box drift, speech and recording continuity. Loss must hold ISO. Verify stable
   focal length, RGB/depth association and tracking through the turn.

Also inspect `capabilities.json` for the reported rear camera sets, minimum focus
distances and MultiCam formats. Do not infer sustained operation from enumeration.
Check a distant Scene tap in preview and confirm the far preference on supported devices.
Compare against an identical fixed-light take if gain, glare or colour seams are suspect.
Check delivery and reconstruction on the paired recordings before claiming an improvement.

## Historical protocol — 2026-11-18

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
Compare Advanced → Exposure **≤ 8 ms**, **≤ 4 ms** and **Automatic** in randomized order, three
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
- **Tone mapping:** use Advanced → Global tone mapping. With fixed lighting,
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
`server/scripts/coverage/evidence/swift-object-visual-20261118.md` (archived); the current real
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

For the corrected build, press Start with in-hand mesh enabled. Missing models
must download and compile before the camera opens; installation failure must remain
on the setup screen with an error. This one-time setup needs the paired PC. Once
installed, live tracking and meshing run on the phone.

Leave the preview open for at least 30 seconds, tap the object, and wait at Ready.
There must be no recording timer, file-writing frames, automatic countdown, or new
pass until Record is pressed. Cancel must retain the previous pass.
If the tracked object is wrong or lost, Reselect must permit reselection.
Press Record: its fresh encoded seed must belong to this recording; the
preview image must not be assigned a recorded frame ID. Check the countdown, upright
phase and scan phase, then stop and inspect the actual mesh/status. Retry the saved
build-28 upload too; do not delete it to recover from an upload error.

Evidence: `server/scripts/coverage/evidence/device-readiness-20261119.json` (archived).
This diagnoses the empty mesh in that test; it does not qualify on-phone performance
with EdgeTAM and the mesher enabled. Repeat the paired recording checks above.

## 9. Several tapped objects (multi-tap) — 2026-11-19

Needs the first app build with multi-tap (docs/SCAN-MODES.md, milestone 2). Nothing here has run on the phone.
Every result is read on the PC (`check_capture.py`, the job's `scan_request` and model report), not judged from
the screen. Use two small, textured objects that can be held together, for example two composite prints taped
to one card a few centimetres apart.

1. **Add and remove.** Rear camera, In hand. Tap the first object and wait for Ready. Tap the second object: a cyan
   box numbered 2 appears and follows it. Tap a third object, then tap inside box 3: it disappears. The hint under
   the buttons names the number of objects. Record must stay disabled while a box is still being found.
2. **Two objects, held together.** With objects 1 and 2 selected, press Record. Turn the card a full turn for
   about 60 s, then stop and send. On the PC the job must show `scan_request` accepted with two selections on the
   seed frame, and the model must contain both objects (`report.selections`, rigidity "rigid").
3. **Moved apart.** Repeat with the two objects in separate hands, turning one of them on its own during the
   recording. The PC must refuse the model with "moved relative to each other" (or "could not be verified"); it
   must never deliver one object alone.
4. **Lost before recording.** Select two objects, then cover object 2 with a hand until its box turns red. Record
   must stay disabled and the screen must say "Object 2 lost". Tap the red box to remove it; Record
   works again with one object.
5. **Single tap unchanged.** One object only, as before. The PC job must show `scan_request` source "legacy" and
   process exactly as earlier builds did.

## 10. Surface mode — 2026-11-30

Needs the first app build with Surface mode (docs/SCAN-MODES.md, milestone 3) and the PC server started with
`SCANFORGE_HH_MODES=surface` (experiment switch; without it the PC refuses the scan with "Surface mode is not
supported yet"). Nothing here has run on the phone. Read results on the PC (the job's `scan_request`, the model's
`report.json` keys `region` and `surface`), not from the screen. Use a textured table top (wood grain, a printed
sheet or newspaper) with something flat but raised on it, for example a book 2–3 cm thick and a coin, and a cup
standing beside the region.

1. **Select.** Rear camera. Setup: Mode = Surface (the Workflow picker is hidden; Surface is stationary). Hold the phone
   about 35–40 cm above the table, tilted 20–40°. Press and drag over the region (book and coin inside, cup
   outside). A dashed green rectangle follows the finger; on release the camera settles and the region's outline
   (solid green) follows the table. A drag smaller than about 4 % of the screen must say "Drag a larger rectangle".
2. **Record.** Hold still until Ready, press Record, keep still for the countdown, then sweep slowly along
   the region and round it for about 30 s, keeping it in view. Stop and send.
3. **PC checks.** `scan_request.status` accepted with route "v2 surface (experiment)", one rectangle on the seed
   frame, the seed inside it. With depth and calibration, the rectangle carries `plane`; the report's
   `region.phone_plane.phone_normal_angle_deg` should be a few degrees at most. The model is an open patch:
   `surface.region_cover` above 0.8, the cup absent, the book's top about its thickness above the table
   (`surface.height_above_plane_mm.p99`), no warning about things cut at the relief band unless something tall
   stood in the region.
4. **Measure.** With calipers, measure the book's thickness and one of its edge lengths. Compare with the model
   (open the GLB in any viewer with a measuring tool). Record both in the job notes. These are the first real
   accuracy numbers for Surface; the synthetic ones are not device results.
5. **Refusals.** (a) Drag over a ball or a bowl only: the PC must refuse with "The selected region is not flat".
   (b) Record a Surface scan without moving the phone: the PC must refuse with "The camera hardly moved".
6. **Old modes unchanged.** One Object scan as before: `scan_request` source "legacy", processed as earlier.

## 11. Part lasso, flip join, Small, Large, Scene — 2026-11-30

All need the first app build with these modes and the PC server started with the matching experiment switch, for
example `SCANFORGE_HH_MODES=surface,part_lasso,small_object,large_object,scene` (each mode is refused without its
name). Nothing here has run on the phone. Read results on the PC (job `scan_request`, model `report.json`).

**Part lasso** (`part_lasso`). Object mode, a mug. Tap the mug, wait for Ready, press **Part** and draw a
loop round the handle only. A mint outline follows the mug; **Whole** removes it. Record as usual. PC:
`scan_request` has a tap with role tracking and a lasso with role output, scope part, both on the seed frame; the
model is the handle **with its back** (the side away from the phone at drawing time) and is open where it was cut;
`report.part.whole_object` gives the whole mug's size. Then draw a loop that crosses itself: the app must say "Loop not
usable".

**Flip join** (no switch; a PC command). Record a textured, clearly asymmetric object standing (first pass), then
**Flip pass**, turned over in place. When both jobs have models, on the PC:
`python -m scanforge_server.cli join <first job dir> <second job dir> --out <folder>`. Expect `overlap` above 0.25,
`contradiction` at most 0.03, `rival` null or clearly worse, and `surface_object.ply` with both the top and the
underside. Repeat with a plain box or a cylinder: the join must be **refused** ("unambiguously"), never guessed.

**Small object** (`small_object`). First the **still-capture feasibility gate**, before trusting any Small detail
figure: (1) in the app's Lab, record 10 s of the main camera at the highest resolution it offers at 15–20 cm and read
on the PC the delivered size (`check_capture.py`), the focus distance and lens position against the near-focus limit,
and whether every RGB frame has a paired depth frame; (2) a 25 mm printed object (composite_v2 smallest part):
Small mode, about 15 cm, standing on a speckled card, one pass and one flip pass. PC: `report.config` shows the
Small settings (`min_voxel` 0.0001, `hull_width` 1920, `full_resolution` true). Measure two lengths with calipers
that were not used for anything else and compare. Record the results; until then Small promises no finer detail than
Normal.

**Large object** (`large_object`). A chair. Step back so most of it is in view; walk all the way round, once at hip
height and once higher. PC: `report.config.shape_prior` false and `min_voxel` 0.001; frames where the chair is cut
by the image edge are expected (the outline abstains there). Measure the seat height and the diagonal of the seat
with a tape and compare.

**Scene** (`scene`). Setup: Mode = Scene. Tap something far away (only focus; nothing is selected). After Ready,
record a slow loop round a room, ending where you started (the limit is 5 minutes; watch the phone's temperature and
free storage, and note both). Have one person walk through once and one person stand still in view for a while. PC:
`scan_request` mode scene with no selection; `report.range` (qualified depth, bands), `report.drift`
(`depth_offset_spread_mm`, `doubled_fraction`), `report.transient`, and the segmentation report's
`static_world.people.frames_with_people`. The walking person must be absent from the model; record whether the
standing one is. Measure two room lengths (wall to wall, a doorway width) with a tape and compare. Then once along a
corridor or outside a house for the full 5 minutes: record the run time, the drift numbers and whether the PC refused.
