# Scan modes: design and build plan

Status: plan, 2026-11-19; milestones 0 and 1 done (section 7). It was designed with the user, challenged by Astra
(GPT-6 Astra, read-only review, 2026-11-19), and the review's repository claims were checked against the code.
Detail and accuracy figures are **targets to test, not results**.

## 1. What the user asked for (the decisions)

The user chooses one of five **modes** before scanning:

| Mode | Typical | Selection tools | What is kept | Motion |
|---|---|---|---|---|
| **Small object** | under about 4 cm (screw, figurine) | tap, lasso | only the selection | rigid, may move |
| **Normal object** | duck, cup, shoe | tap, lasso | only the selection | rigid, may move (in hand) |
| **Large object** | bike, chair, car part | tap, lasso | only the selection | rigid, may move (usually stands) |
| **Scene** | room, bookshelf, outside a house | none | all static surroundings, without people or the user's own body | everything static |
| **Surface** | a region of a table or a wall | press and drag a rectangle | only the region | static |

Rules from the user:
- **Tap** one or more objects. All tapped objects together are **one rigid object**: they are assumed to move
  together, for example turned in the hand.
- **Lasso**: drag a loop in the frame.
  - Round a whole object, it equals a tap.
  - Round part of an object (part of a bike frame), only that part is scanned.
  - Round an area, that area is scanned.
- **Scene** needs less detail, but as much range as possible and correct large-scale accuracy: overall dimensions
  right and no drift.
- **Surface**: press and drag over a surface; that region is scanned.

## 2. Structure

Five explicit modes, one shared machinery. Mode sets the capture plan and the processing budgets; it does not decide
whether the object moves (every object mode allows movement).

### Phone: records facts and intentions, never conclusions

- **Mode and selection record.** Fields:
  - mode;
  - selection kind (tap / lasso / rectangle);
  - the image it was drawn on (frame id);
  - the drawn geometry in that image;
  - include/exclude;
  - the on-phone mask;
  - the LiDAR depth and rays under it;
  - for a rectangle, the plane fit and its quality.

  The rectangle is fitted once the drag ends, on one identified frame. It is a revisable anchor that the PC
  refines with its own poses. A screen rectangle is in general a quadrilateral on a tilted plane.
- **Capture plan** (from the mode and the selection): camera, video or stills, resolution, focus distance, number
  of passes (flip pass; a second pass when a new focus distance is needed), and rig advice for small objects.
- **Camera controller**: already built (docs/CAPTURE-SETUP-AND-COVERAGE.md). It sets, locks and reads back focus,
  exposure, white balance and tone. **A focus change starts a new pass with its own calibration**, because the
  pose solve holds one PINHOLE K per camera (recon/sfm.py) and focus breathing moves fx by up to 3 %.
- **Live tracking and guidance**: warnings and coverage (existing prototype under ScanForge/Handheld/Live/;
  tracking drift is large, so it is guidance only).
- **Recorder**: everything above, plus exact RGB/depth timestamps, intrinsics and lens tables, gyro, delivered
  resolution, and capture failures.

### PC: shared stages

1. **Validate and calibrate**: ingest, one calibration group per pass and focus setting.
2. **Resolve selections and exclusions** into masks. Keep **tracking support** (pixels used for poses) separate
   from **requested output** (what is exported).
   - A partial lasso is an output region, not a physical outline.
   - SAM2 object propagation does not by itself keep an arbitrary material region on a turning object.
3. **Poses and rigidity.** Pose in the **target frame** (object pixels) or the **static world frame**.
   - Surrounding pixels are used for an object only when the data shows the object is static.
   - The gyro check alone does not prove that (recon/stationary.py documents symmetric moving objects defeating
     it).
   - Rigidity has three outcomes: rigid, not rigid, or not enough evidence.
4. **Metric scale**: LiDAR today. A measured length is optional; it fixes global scale, not local drift.
5. **Reconstruct.** Two methods:
   - **closed-object** (outline shape plus stereo), used where genuine outlines constrain the shape;
   - **open-surface** (stereo or depth, no carving), for partial objects, Surface, Scene and often Large.
6. **Trim, export, report.** Output keeps support classes (measured / outline / prior / unobserved). **Support is
   not accuracy**; an accuracy class stays "unvalidated" until calibrated on references.

### Boundary semantics (needed by Large, lasso parts, Surface)

Each mask edge pixel is one of four kinds:
- **genuine object/background boundary**: the only kind that gives outline evidence;
- **occlusion** (hand, another object);
- **image truncation** (the image border);
- **artificial selection edge** (lasso or rectangle).

Out-of-image pixels already abstain in recon/hull.py. Views are not thrown away for touching the border.

### Caching

Reuse the existing caches (SfM, continued SfM `again/inputs.json`, stereo, prior `generate.inputs.sha256`). Extend
dependencies step by step; do not rewrite caching.
- Changing only the output trim must reuse poses and depth.
- Changed masks or calibration invalidate everything that depends on them.
- Keep cancellation and resume.
- Keep "capture refused" separate from "tool failed".

## 3. Per mode

| | Small | Normal | Large | Scene | Surface |
|---|---|---|---|---|---|
| Camera (initial plan) | main camera at about 20 cm; 48 MP stills after a feasibility gate | 4032 video when sustainable | video, focus at its distance | focus far | focus on the plane |
| Poses | target frame | target frame in hand; world when proven static (today's v2) | target frame; world only when proven static | world frame, loop closure, global adjustment | world frame |
| Method | closed-object, full-resolution crops | closed-object (today's v2) | open-surface plus outlines where genuine | open-surface, spatial blocks | open-surface inside the region |
| Target (to test) | 0.05–0.1 mm | 0.2–0.5 mm | 1–2 mm | about 1 cm detail, correct overall size | as fine as the distance allows |

Mode notes:
- **Small.** The phone stand, turntable and scale ring are a **hypothesis**, not the design.
  - First check the delivered still size, calibration, depth pairing and cadence.
  - A plain circular ring gives no unique rotation correspondence. Any pose markers must rotate rigidly with the
    target and have verified geometry. The previous ChArUco board was removed for poor precision
    (EXISTING-PRODUCTS.md R9, R11).
  - Today's defaults are unsuitable unchanged for 0.05 mm: 0.25 mm minimum voxel, 3 mm stereo truncation and
    960 px outline maps (recon/pipeline.py).
- **Normal: multi-tap needs code changes, not just a union of prompts.**
  - The tap seed rejects hypotheses with another significant region (`segment_video.py`, `seed_mask`).
  - Meshing keeps the largest component by default (`recon/volume.py`, `extract_mesh(keep_largest=True)`).
  - Both must keep every selected component. If the components do not move together, **refuse** the scan or ask
    for a new selection. Never keep the largest part silently.
- **Large.** Cut-off outlines use the boundary semantics above. Memory and crop limits must not cap the object.
- **Scene: new capture and ingest, not just a worker.**
  - Handheld validation requires a tap seed (`bundle.py`, `_handheld_fields`) and ingest picks frames around it
    (`ingest.py`, `select_route_frames`).
  - Today's scene route keeps only background label 0, leaving a hole where the object stood. The new Scene keeps
    static objects too.
  - Depth is fused only to 1 m today, because sensor and stereo disagreed by more than 7 % farther away
    (recon/scene.py). Longer range is an experiment.
  - The dense volume coarsens its voxels to stay inside memory, so large scenes need spatial blocks.
- **Scene, people and own body.**
  - A person detector plus SAM2 handles whole and partial bodies.
  - Anything moving against the static world is also dropped. Motion alone misses a person standing still, and a
    detector alone may miss a hand or legs at the frame edge.
  - Excluded pixels are removed from features, depth, colour and free-space votes. Later clear views can still
    recover the background behind them.
- **Surface.**
  - Do not flatten relief onto the anchor plane.
  - Output an open patch, with no false wall at its edge.

## 4. How each mode is proven

Use the synthetic infrastructure with oracle and machine masks, to separate reconstruction errors from segmentation
errors (RECONSTRUCTION.md, oracle harness). Report accuracy **and** completeness, refusals, support fractions and run
time. **Freeze acceptance thresholds before evaluating new captures.** Inspect prints first (CAD is not the print),
use reference lengths not used for scale fitting, and repeat captures. Printed objects do not prove room-scale
accuracy.

| Mode | Hardest risks | Fixtures and captures | Decisive metrics |
|---|---|---|---|
| Small | optical resolution, still calibration, weak depth scale, marker slip | synthetic 10–40 mm targets with calibration error and slip; reduced `ball_bar`, `pin_array`, `relief_tile`; repeated stop-and-shoot captures, plain and speckled | held-out lengths, sphere form, smallest feature, repeatability, mask-edge error, memory and time |
| Normal | rigid union lost; symmetry; hand contamination; partial-lasso drift | two disconnected objects moving rigidly, then one moving on its own; partial lasso through a concavity; `mechanical`, `thin_parts`, `near_symmetric`, `undercut_cap`; hand, standing and flip captures | every selected component kept, correct spacing, rigidity refusals, region leakage, feature recovery, flip seam and underside error |
| Large | incomplete outlines, long-baseline pose error, thin parts, memory | synthetic chair or bike with every view cropped, plus a jointed counterexample; printed `thin_parts`, `branch_tree`; measured real chair and bike, including a moved one | overall dimensions and diagonals, local residuals, thin-part completeness, peak memory and time |
| Scene | drift, depth range bias, repeated rooms, plain walls, body removal | synthetic room or corridor loop with repeated shelves, depth bias, still and moving people, partial limbs; a real measured room loop, a bookshelf, an outdoor route | held-out distances across the scene, loop seam error, duplicate walls, plane flatness, depth error by range, person leakage |
| Surface | plane tracking degeneracy, region drift, false edge walls, lost relief | tilted analytic plane with relief, missing depth and a moving occluder; `relief_tile` / `chirp_wall` on a larger board; textured and bare table and wall | step heights, ripple recovery, flatness, edge displacement, leakage outside the region, false-wall area |

## 5. Build order (milestones)

0. **Reconcile the regression baseline first.** A frozen run reports 9/9 (RECONSTRUCTION.md, 2026-11-18), while a
   later cached check reports 3 pass / 6 fail (CAPTURE-SETUP-AND-COVERAGE.md). Attribute the failures; do not
   rebaseline them away.
1. **A normalised reconstruction request at the server boundary.**
   - Fields: mode, rigid-target identity, selections with tracking and output roles, calibration groups.
   - Legacy single-tap jobs become normal-object requests and run through the **unchanged** pipeline, with the same
     cache identities and bit-identical models.
   - Unsupported requests are refused before expensive work.
   - Tests: legacy equivalence, malformed selections, unsupported combinations.
   - No general worker framework, no cache rewrite.
2. **Check the current phone recording on the device, then multi-tap whole objects** (app and server). Keep
   disconnected selected geometry; test segmentation, rigidity and export together.
3. **Open-surface reconstruction:** Surface first, then the partial-object lasso, sharing the boundary and trim
   machinery and target-relative coordinates.
4. **Verified flip-pass joining** with separate calibration groups. Test asymmetric overlap and symmetric false
   joins.
5. **Small object**, after a short still-capture feasibility gate run early; promise no detail before it passes.
6. **Large object**, before full Scene: it exercises cut-off outlines, spatial blocks and long trajectories on a
   bounded target.
7. **Full Scene**: capture without a seed, body exclusion, qualified range extension, large-scale accuracy tests.

## 6. User answers (2026-11-19)

1. **A partial lasso means the whole physical part**, including its back and thickness, not just the visible
   surface.
2. **Yes:** automatically found whole-object pixels may be used to track a partial selection, while only the part is
   exported.
3. **Surface is for flat regions.**
4. **Small objects:**
   - usually stationary, with several runs at different orientations so that all sides are covered (flip
     passes);
   - handheld must still work.
5. **Scene: do whatever is possible now; quality is refined later.** It must handle anything from a room to walking
   round entire buildings or streets.
6. **Output is the most accurate model of what was measured.** Editing and refinement happen later in CAD.
   - Small gaps may be filled to fix inaccuracies, but whole regions must not be made up.
   - Low priority; don't over-invest here.

### Original questions

1. Does a partial lasso select only the visible surface, or the physical part including its back and thickness?
   May several lassos extend one selection?
2. May the app use automatically found whole-object pixels for tracking a partial selection, while exporting only
   the part?
3. Is Surface limited to roughly flat regions, or must it follow curved surfaces and wrap round edges?
4. Small: are a stand, turntable and markers acceptable requirements, or optional help? Must handheld still work?
5. Scene: what dimensional tolerance and what maximum extent count as success?
6. New modes: are closed, printable outputs with inferred completion wanted, or should unsupported regions stay
   open?

## 7. Progress

Evidence for every number below: `%USERPROFILE%/ScanForgeServer/data/experiments/scanmodes-20261119/`
(`CHECKPOINT.md` lists the files). **Measured** means a run, test or file hash; **inferred** means reasoning.

### Milestone 0: the regression baseline reconciled (2026-11-19)

**Measured.**

- The "3 pass / 6 fail" (CAPTURE-SETUP-AND-COVERAGE.md) is reproduced exactly by a read-only check of the
  **unsuffixed** result folders under `recon-20261110/work/`. Their run records date from 2026-11-11 (the code of
  that day); `suite.json` was rebaselined on 2026-11-17 for the new defaults. The six failures are old results
  against new bounds. Their numbers are the 2026-11-10 Results table of RECONSTRUCTION.md (for example `fixture_a`
  refused with "140 of 300 views agree", the standing duck 1.65 mm to the reference). Nothing regressed.
- The frozen 9/9 (RECONSTRUCTION.md, 2026-11-18) is the suffix `preprint_20261118`. It ran a frozen copy of commit
  83dbad9 plus a working-tree diff, not HEAD. Checked from the repository, every case of it now reads "the run
  record was made with another command", because the record names the copy's `evaluate_job.py`.
- HEAD (b8f377b) differs from that copy in reconstruction code:
  - `full_resolution` default True → False (inert: no suite case is above 1920 px);
  - the shape prior's generation cache key v1 → v3, so every prior is generated again;
  - two ingest guards that the suite does not exercise.

  HEAD had never been through the suite.
- HEAD through the suite (suffix `m0_20261119`, a byte-identical frozen copy of the working tree, seeded with the
  pose solves including the cached second pass, the stereo and the prior folders of `preprint_20261118`):
  **9 of 9 pass**, 53 min (`regression-m0.md`).
- Against `preprint_20261118`, by SHA-256 (`compare_m0.json`): all seven model cases are **bit-identical** in
  `model.glb`, `model.ply`, `model.stl`, `model_support.glb`, `surface_object.ply`, `registration.npz` and
  `support.npz`. The two refusal cases give the same reasons. The prior was really generated again (new files and
  logs, v3 key), and its meshes (`generated_object.ply`, `gen_normalised.ply`) are bit-identical to the day
  before. So on this machine the seeded generation repeated exactly.
- Fast tier on HEAD: full server tests **882 passed, 6 skipped** (`pytest-m0-head.log`).

**Baseline from now on:** suffix `m0_20261119` (HEAD b8f377b). Check it with the frozen copy's `run_suite.py`
(`code_m0/server`), since the run records name that copy.

### Milestone 1: the normalised reconstruction request (2026-11-19)

**Built.** `server/scanforge_server/handheld/scan_request.py` (schema `scanforge-scan-request-v1`):

- **Fields:**
  - `mode`;
  - `target` (`rigid_object` for the object modes, `static_world` for Scene and Surface);
  - `tracking.source`:
    - `selections`;
    - `automatic_whole_object`: the part is output only and the whole object is tracked (user answer 2);
    - `static_world`.
  - `selections[]`, each with:
    - id and calibration `group`;
    - frame, time, image revision;
    - tap point, lasso polygon, or rectangle corners with the phone's plane fit;
    - `include` / `exclude`;
    - independent `tracking` / `output` roles;
    - `scope` (`whole_object`, `part` = the whole physical part per user answer 1, `region`);
    - optional evidence files (mask, depth, rays) by path and SHA-256.
  - `calibration_groups[]`: pass, camera, focus lock and lens position, and all frames or a frame span.
    Spans within one pass must not overlap.
- **Sources:** the recording's `manifest.scan_request`, or the create-job body's `scan_request`. When both are
  present they must be equal (409, naming the first differing field). With neither, the request is legacy: the
  seed becomes a normal-object request with one whole-object tap serving both roles, one rigid target and one
  calibration group (the pass).
- **This server runs exactly one request:**
  - Normal object, one included whole-object tap with both roles, tracked from selections, one calibration group
    covering the whole recording.
  - The request is bound to the recording: the frame exists, the group is this pass, and the tap is the seed
    (same point, prompt, image revision, region and time). Camera and focus lock are the recording's; evidence
    files exist with their hash.
  - Everything else is refused before ingest. **400** malformed (with the field path), **409** contradicts the
    recording or the other source, **422** not supported yet. Each refusal has a stable code (`mode_unsupported`,
    `selection_unsupported`, `calibration_groups_unsupported`, `segment_unsupported`, `seed_disagrees`, ...).
  - An explicit request always builds the focus object. The legacy background and occluder segments stay
    available only to single-tap recordings.
- **Where it is checked:**
  - `POST /api/jobs` refuses before a job exists.
  - Upload check: `/start` and `/retry` via `prepare_and_admit` (the unchanged `prepare()`, then admission). A
    Scene recording without a tap is told about its mode, not about the missing tap.
  - CLI `run` and `resume`.
  - The worker, before it touches a job (restart, CLI, direct runs). This check never raises.
  - `POST /reconstruct` and CLI `reconstruct`.
  - A refused job ends `failed` with the reason in `error` and `job.scan_request`. Its files are untouched, and
    a retry checks it again.
- **Not stage code, on purpose.** Only `jobs.py`, `app.py` and `cli.py` import the module. It is stored in
  `job.json` fields no stage reads (`scan_request`, `scan_request_api`). No stage-closure file was edited:
  `stages.py`, `bundle.py`, `passes.py` and `provenance.py` are in every stage's closure.

**Tests** (`server/tests/test_scan_request.py`, 86):
- requests of every mode, flip passes and focus changes;
- 30 malformed requests (nested role values of any type included);
- 10 unsupported combinations;
- source conflicts;
- every field that must agree with the recording;
- real synthetic recordings through `prepare()`;
- the worker refusing a pending request after a restart;
- the default-segment case, CLI `run`, the API;
- a legacy job reusing every stage and its model after admission.

Full server tests: **968 passed, 6 skipped** (`pytest-m1c.log`).

**Unchanged, measured:**
- The code versions and import closures of ingest, segmentation, observations, reconstruction and the review
  gate are **identical** between HEAD and the milestone 1 tree (`fingerprints_m0.json` = `fingerprints_m1.json`).
  None of the closures contains the new module, `jobs.py`, `app.py` or `cli.py`. So stored jobs keep their stage
  records, dataset and model revisions, and caches.
- The regression suite with the milestone 1 code (suffix `m1_20261119`, a frozen copy, seeded from
  `m0_20261119`): **9 of 9 pass** in 26 min (`regression-m1.md`). All nine cases are bit-identical to milestone 0
  by SHA-256 in every compared file (`compare_m1.json`): the seven deliverables, `sfm/sfm.npz`, the pose solve's
  `inputs.sha256` and the prior's `generate.inputs.sha256` (the prior was reused, not generated again). Both
  refusals give the same reasons.

**Inferred.** The suite calls `evaluate_job.py`, which runs the pipeline directly. It proves that the
reconstruction is unchanged, not the boundary; the boundary is covered by the tests above.

**Reviewed** by Astra (read-only, 2026-11-19). Its six findings were fixed before the runs above:
- a crash on nested role values;
- an explicit request built as background under a background server default;
- the worker check not binding to the recording;
- stated fields the pipeline ignores going unchecked;
- no per-selection group, and no way to state automatic whole-object tracking;
- missing tests.

Committed as e3b5fa8.

### Milestone 2: several tapped objects — first design failed validation (2026-11-19)

**Status: in progress. The server refuses several taps** unless the experiment switch `SCANFORGE_HH_MULTI_TAP=1` is
set. The user chose to redesign (below). The app's multi-tap screens are written but held back, uncommitted and
never compiled, until the server can process several taps.

**Built (committed, behind the switch):**
- `handheld/multi_target.py`: one unchanged single-object tracker run per tap, fused per frame:
  - object where exactly one object claims a pixel; uncertain on double claims and contact bands;
  - component maps beside the labels;
  - a frame is usable only when every object is tracked or confidently absent;
  - an identity-conflict guard: two objects' masks overlapping by more than half of the smaller reject both
    tracklets everywhere.
- `recon/components.py`:
  - the three-way rigidity verdict over all registered views: outline lag against the best object, a run of
    lagging views, and track span;
  - part selection that keeps every selected object and refuses when an object's own pixels are less than 70 %
    covered by the delivered mesh.
- `recon/pipeline.py`: for several objects only, the shape prior is off and the largest-part rule is off.
- `synthetic.py`: a second, differently textured box beside the target (`companion` rigid or independent,
  `companion_motion`), with instance truth and a two-tap scan request in the manifest.

**Unchanged, measured:**
- Single-tap scans: the 9-case suite with this code passes 9 of 9, every compared file bit-identical to milestone 1
  (`compare_m2.json`).
- Legacy synthetic renders are byte-identical (three scenarios).
- Full server tests: 995 passed, 6 skipped.
- Stage code changed (segmentation and reconstruction), so stored jobs rerun those stages once if they are
  processed again, as after every earlier stage change. The suite's datasets are fixed, so it is not affected.

**Measured on synthetic two-box recordings** (turntable in hand, 640 × 480, 150 frames; `m2/`):

| fixture | expected | first code | final code (identity guard) |
|---|---|---|---|
| rigid | model | model, both objects, rigid | model, both objects, rigid |
| independent (120°, 4 cm) | refused | **model (wrong)** | **model (wrong)**, after re-segmentation |
| independent, half motion | refused | refused (moved) | refused (moved) |
| independent variant 1 | refused | **model (wrong)**: both trackers re-acquired box 1 | refused, too few frames |
| rigid variants 2, 3 | model | refused, not enough evidence | refused, too few frames (guard) |

What these show:
- The outline signal misses an object that turns about its own place: it keeps projecting onto object pixels.
- Track span (0.72 rigid, 0.23 independent on the first pair) is not stable: a re-segmentation of the same
  recording gave 0.54 and passed.
- Per-tap trackers swap identity.
- The guard against swaps also rejects ordinary rigid scans.
- The tracker loses both boxes about halfway through the turn on several fixtures (each face has its own palette),
  so coverage is 25 to 40 % of directions.

**Redesign (agreed with the user, challenged by Astra, 2026-11-19).** Not built yet; these are targets, not results.

1. **One multi-object tracking session:**
   - persistent selection ids and exclusive visible ownership with an explicit unknown class;
   - raw per-object masks kept for diagnosis;
   - conflicts quarantined and re-propagated from the last reliable anchor;
   - re-acquisition needs positive identity evidence.
2. **An explicit relative-motion test:**
   - each object's own RGB-D feature correspondences between the same frame pairs (short and wide baselines) must
     imply the same camera motion;
   - per-object sparse maps where depth is weak;
   - separate full pose solves as the reference used to validate the cheaper test.
3. **Verdicts:**
   - "not rigid" needs measured relative displacement above a tolerance;
   - "rigid" needs bounds below it over all captured intervals;
   - everything else is "not enough evidence".
4. **Fixtures:**
   - fair ones (matte objects with continuous texture);
   - the hard ones kept (per-face colours, similar objects, contact, occlusion, symmetry, move and return,
     slow drift).
5. **Completion bar:**
   - thresholds frozen before held-out tests;
   - zero moved-object deliveries;
   - a predeclared acceptance rate for rigid scans;
   - phone captures end to end.
