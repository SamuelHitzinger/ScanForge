# Scan modes: design and build plan

Status: plan, 2026-11-19; milestones 0 and 1 done; 2 to 7 built behind experiment switches and tested on synthetic and analytic data only, device validation pending (section 7, 2026-11-30). It was designed with the user, challenged by Astra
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
- **Tap** each piece to include in one rigid target. For example, tapping two boxes tells segmentation
  to mark the visible pixels of both boxes as foreground in the same mask. A gap between the boxes
  stays background. Reconstruction uses the whole selection to estimate one pose per frame and
  preserves both pieces at their observed spacing in one model.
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

### Milestone 2 redesign, steps A–C (2026-11-22, in progress)

Evidence: `scanmodes-20261119/m2r/` (`DECISIONS-AB.md`, `DECISIONS-C.md`, `fixtures.py`, `b_oracle/`, `c_eval/`).
Nothing committed yet.

**A. Fixtures (measured).** `synthetic.py` gained a continuous matte texture, companion paths (turn in place, slide,
drift, move-and-return, knock, excursion), twin / plain-cylinder companions, contact and hidden spans, and per-frame
companion truth. Default options render byte-identical files (manifest time stamps aside). 74 fixtures (33 dev,
41 held-out), frozen (`fixtures.frozen.json`) after the planning challenge (gpt-6-astra, gemini-4-neon) and before any
threshold. Truth class from visible frames only: a move-and-return entirely while hidden, and a plain cylinder
turning on its axis, are "still" (the model would be right). Bar: zero moved deliveries; held-out fair still
fixtures at least 80 % models (10 of 12; a gate, not a population rate).

**B. Rigidity verdict with truth masks (measured, dev only).** `recon/rigidity.py`: per-object pose solves,
one bounded constant scale ratio, windows, inter-window and intra-window displacement, gap and edge rules, temporal
pose continuity, LiDAR depth agreement of each object's own poses. On all 33 dev fixtures:
- **zero moved deliveries** at every tolerance tried (4–7 mm); the closest moved fixture (11.5 mm drift) measures
  8.5–9.1 mm;
- **fair still acceptance 5 of 8 at best** — below the 80 % bar. The three failures are per-object pose solve
  faults, not thresholds: stretches of frames whose pose is smoothly wrong by 5–180° (a 180° flip across a hidden
  gap; a solve bending by up to 122° on the walk-round capture) that the object's own outline check trusts.
  LiDAR depth agreement flags the grossly wrong frames (11–36 % depth disagreement against at most 1.9 % on good
  frames) and turns false "not rigid" into "not enough evidence", but does not lift acceptance.
- hard still fixtures: twins, contact and twins-in-contact give models; hidden spans and the plain cylinder refuse.

**C. Joint tracker (built; dev run in progress).** `handheld/joint_track.py`: one SAM session per direction for all
selected objects, object-scoped memory (verified on the GPU against Transformers' own forward: identical for one
object, each object identical to its own session), joint identity decision, conflict quarantine with memory
rewind, exclusivity before memory, raw per-object masks kept. First probe (measured): IoU with truth 0.98 median,
no identity swaps; verdict on machine masks agrees with truth on two fixtures.

**Inferred.** With independent per-object pose solves the 80 % acceptance bar is out of reach on these fixtures
even with perfect masks; meeting it needs better per-object poses (or another rigidity measurement), not
different thresholds.

### Milestone 2 target clarification (2026-11-29)

The taps describe membership in one target from segmentation onward. A frame can show one or more
disconnected foreground regions. Assigning each visible pixel to a particular box and solving a full
pose for each box are not requirements for accepting a scan. The November 22 experiments above
measured a design that imposed those requirements.

The next development test is whether one foreground mask follows the full selection and whether features
from across that selection agree with one rigid reconstruction. The existing moved-box fixtures still
apply. A scan needs evidence from both selected pieces to establish that their spacing and orientation
were preserved. This approach has yet to be validated.

### Milestone 2 combined-target implementation and tracker repairs (2026-11-29)

- **Change 1.** The experimental multi-tap server resolves each positive tap on the seed frame,
  combines the selected pixels and prompts one SAM foreground memory per direction. The mask can
  have disconnected regions. Reconstruction fits one pose per frame to the combined target.
  Optical-flow support from the seed regions is retained separately to check that the shared
  pose and delivered surface have evidence from each piece.
- **Change 2.** The tracker clears usable object and instance labels from frames it marks
  uncertain. An empty neighbour mask no longer reaches OpenCV's distance transform while
  generating negative prompts. The November 22 queue recorded 34 attempts, including 17
  label-validation failures and one OpenCV failure.
- **Development tests.** The frozen run is under `experiments/combined-boxes-20261129`.
  It uses the two previous failure cases (`d_fair_rigid_3`, `d_fair_rigid_orbit`) and a case
  where one box turns and slides (`d_fair_turnslide_1`). The checkpoint records the shared-pose
  depth tolerances before testing. The held-out benchmark and phone captures are separate.

**Measured on the final freeze, `experiments/combined-boxes-20261129b`.** All five synthetic
recordings completed segmentation. The full server test suite passed (1,048 passed, 10 skipped).

| Two-box recording | Model result | Median combined-mask IoU |
| --- | --- | --- |
| Stationary on table, 90° front arc | Both boxes delivered in one model | 0.804 |
| Same table and camera path, one box turned and slid | Refused for relative motion | 0.799 |
| Rigid pair held in hand, full turn | Incorrectly refused for relative motion | 0.661 |
| One box turned and slid during the full turn | Refused at outline consensus, 46 of 119 views agreed | 0.815 |
| Stationary pair, full walk-around | Refused for insufficient evidence | 0.851 |

In the stationary tabletop export, the gap between the two largest mesh pieces along the true
separation axis measured 28.64 mm against the true 30.00 mm. Those pieces held 99.08% of mesh
area. Mesh-to-truth surface error had a 1.75 mm median and a 23.96 mm 90th percentile. The
front arc left incomplete surfaces. In the hand-held rigid case, the median fraction of predicted
foreground outside the boxes was 26.0%, mostly the hand. The original two preparation exceptions
did not recur. Multi-tap remains experimental. No held-out or device result is claimed.

### Milestone 2 stationary two-box refusals (2026-11-30)

The two November 29 false refusals exposed three distinct problems.

- One tap proposal left a hole at the neighbouring click while claiming most of the
  neighbouring box and the hand. At the exact seed coordinates in the hand-held scan,
  it claimed 37,597 pixels on the other box. The seed resolver now checks coverage of
  the neighbouring region as well as its click before combining proposals.
- Removing the hand from the target made the old labeller mark it as visible background.
  The hull then carved away part of the box behind the hand. In a diagnostic replay,
  marking only the true hand pixels unknown restored the rigid verdict with the same poses.
  The production tracker follows the disputed part of the seed proposal and labels it
  uncertain so those rays abstain from carving. Truth masks are used only for diagnosis
  and scoring.
- Optical flow lost all support for at least one tap in 67 of 120 hand-held scan frames
  and 103 of 120 walk-around frames. The shared pose now links seed depths to 3D surface
  landmarks. Each view measures support from its own depth and foreground observations.
  In a weak interval, landmarks observed on both sides must project onto the measured
  surface or behind a measured occluder. The 5 mm depth agreement limit still applies.

In the hand-held scan the propagated hand mask still missed parts of the hand.
For a combined target with a disputed seed region, reconstruction now keeps the
uncertain labels intact. A background pixel can carve only as far as the measured
surface plus 5 mm. The outline check also accounts for surfaces hidden behind that
depth. On the same poses and segmentation, this took the share of views flagging
the first box for motion from 31% to zero.

**Measured on the two previously failing development recordings.** Both have
a 30.00 mm gap. Gap estimates below use the facing extrema of the two largest
mesh pieces along the true separation axis. Surface error is distance from a
sample of the reconstructed surface to the nearest point on either true box.

| Synthetic scan | Export | Trusted views | Gap | Median surface error | 90th percentile |
| --- | --- | ---: | ---: | ---: | ---: |
| Rigid pair held in the hand | Both boxes in one model | 120 | 20.75 mm | 0.25 mm | 1.73 mm |
| Stationary pair, camera walks around | Both boxes in one model | 118 | 29.07 mm | 0.20 mm | 1.38 mm |

The two largest pieces accounted for 99.30% and 99.92% of exported area,
respectively. Across hand-held frames, median foreground overlap with the true
pair rose from 0.661 to 0.831. Stray foreground fell from a median of 26% to
zero, with a new maximum of 0.19%. For the hand-held scan, 82.2% of the first
box's true surface and 97.5% of the second box's surface lay within 5 mm of the
mesh. The narrow reconstructed gap and the missing surfaces are accuracy limits
of the delivered model. These are development fixtures.

Both moving controls produced no model. The full-turn control reported relative
motion. The tabletop control reported insufficient evidence that both parts
stayed together. The rigid tabletop control still delivered both boxes in one
model, with a 28.64 mm gap. Full server pytest passed (1,052 passed, 10 skipped).
All nine single-tap regression cases passed using a fresh result suffix and
the previous run's caches. Every compared deliverable matched its baseline
SHA-256. The frozen code, jobs, ground-truth scores and hash comparison are in
`ScanForgeServer/data/experiments/combined-fix-20261130b`. Phone validation
is still pending and multi-tap remains behind the experiment switch.

### Milestones 3–7: all remaining modes built behind experiment switches (2026-11-30)

Evidence: `ScanForgeServer/data/experiments/scanmodes-20261130/` (`queue.py`, `queue_m567.py`, `scores*.json`,
`score_*.py`, `fixtures/`, frozen code `code_m34/`, `code_m567/`). Nothing here has run on the phone. Every new mode
is refused unless the server runs with `SCANFORGE_HH_MODES` naming it (`surface`, `part_lasso`, `small_object`,
`large_object`, `scene`); flip joining is a CLI command. Device protocols: CAPTURE-PHONE-PROTOCOL.md sections 10, 11.

**Surface (milestone 3).**
- Phone: Scan = Surface; press and drag a rectangle on the preview. Its bounding box seeds the box tracker; on the
  first recorded frame the corners are placed in the tracked box and committed with the LiDAR plane under them
  (`SurfaceSelection.swift`; the seed is the rectangle's centre, so ingest is unchanged).
- Server: admission binds the rectangle to the seed frame (`scan_request.py`); segmentation labels every pixel static
  world and carries the rectangle, in working pixels, into the mask report (`static_world.py`), so it enters the
  dataset revision; reconstruction (`recon/surface.py`) poses from the whole image, anchors a plane on the drawing
  frame's depth inside the rectangle (refused when no plane holds half of it), casts the outline onto it, fuses depth
  in the plane's frame inside a height band, refines the plane on the fused patch, and cuts the open patch exactly
  along the outline (no cap). Relief is kept; something standing higher than the band is cut there with a warning.
  The drawing frame is added to the pose solve (it is before the scan phase).

**Part lasso (milestone 3).** User answers 1 and 2: the whole object is tracked, posed, carved and checked as for a
tap; only the delivered model is cut, to the lasso's viewing cone from the drawing camera (`recon/part.py`; exact
half-space clipping, ear clipping for concave loops, a union for several loops, open cut). Admission accepts a
whole-object lasso (= a tap), a tracking tap with output-only part lassos, or part lassos alone with
`automatic_whole_object` tracking (the seed inside the first lasso). The lasso is committed on the pre-scan seed
frame, which the object path does not pose; it is moved to the nearest posed frame by the object's tracked masks and
refused when they overlap by less than 75 % after the move. Phone: **Select a part** draws a loop
(`PartSelection.swift`), kept relative to the tracked box.

**Verified flip-pass joining (milestone 4).** `recon/join.py`, `handheld/join_passes.py`, `cli join`. Each pass stays
its own job, calibration and pose gauge; the two finished models are joined: measured surface only; a global search
(24 principal-axis rotations plus 288 spread ones, trimmed ICP, then point-to-plane with a bounded scale);
verification by overlap, residual, scale, and **free space**: neither pass's measured surface may lie outside the
other's outline shape (the object pipeline now also writes `outline_shape.npz`, a new file beside the deliverables);
a clearly different alignment that is as consistent is **ambiguous and refused**. Merge: the first pass whole, the
second's measured surface where the first had none, the first's unmeasured surface replaced there; each pass's
vertex colours are kept.

**Small and Large (milestones 5, 6).** One object path with per-mode settings (`recon/pipeline.PROFILES`, chosen by
the request's mode in the reconstruction stage): Small 0.1 mm minimum voxel, 1.2 mm stereo band, 1920 px outline
maps, full resolution; Large 1 mm minimum and 8 mm maximum voxel, 12 mm stereo band, no shape prior. Normal and every
legacy scan keep `ReconConfig()` exactly (same stage config and revisions). These settings are starting points; the
Small still-capture feasibility gate (protocol section 11) has not run, so Small promises nothing finer than Normal.

**Scene (milestone 7).** No selection: the phone commits the first recorded frame's centre as an anchor seed and a
scene request; scan limit 300 s with the storage check scaled (unverified on the phone). Segmentation detects people
and body parts in every frame (`scene_people.py`: GroundingDINO "person. hand. arm. leg. foot. shoe." boxes, SAM 2.1
masks, the mask stage's pinned revisions) and labels them occluder. Reconstruction (`recon/scene_world.py`): the
static-scene machinery plus a per-pixel transient filter against a first fusion; depth beyond 1 m only in distance
bands where sensor depth agrees with the pose solve's triangulated points (independent of the sensor) within 3 %;
fusion in spatial blocks at 1 cm, cut half-open at block faces; drift measured as the seam between the first and
second half of the walk and as the spread of the per-view depth offsets (which absorb drift along the view axis:
measured on the analytic room, a 25 cm drift showed as 63 mm offsets, not as doubled walls). Sequential matching with
loop detection above 120 views. The background-only route (scene.py, segment background) is unchanged and distinct.

**Tests (measured).** Server: `test_surface_mode.py` (23: admission, binding, switches, Scene labels with a stand-in
detector, Small/Large settings), `test_recon_surface.py` (5), `test_recon_part.py` (5), `test_recon_join.py` (4),
`test_recon_scene_world.py` (5). Analytic results: Surface on a tilted board, steps of 10 and 4 mm measured to
±1.5 mm (the bound tested), no vertex outside the region beyond half a voxel, region cover above 0.9, steep faces
under 5 %; a spherical cap refused as not flat. Part: cut exactly on the cone (front at x = 10 mm, back at the cone's
wider x), back kept, concave L followed, union of two loops. Join on analytic passes: an asymmetric block and its flip
joined to 0.13° and 0.34 mm, a symmetric box refused as ambiguous, two different objects and too little overlap
refused. Scene on an analytic room: the static box kept, a passer-by present in 6 views removed, far bands used when
they agree and cut at 1.5 m when far depth reads 5 % long, 6+ blocks give the same area as one (3 %), drift reported.
Swift: `SurfaceSelectionTests`, `PartSelectionTests`, `MultiTapSelectionTests` extended — **not compiled here** (no
Mac); CI compiles them on push.

**Measured on synthetic recordings through the full pipeline (2026-11-30).** Frozen code `code_m34` (Surface, part,
flip, Small) and `code_m567` (final: part reruns, Large, Scene); scores against ground truth with the scene or object
frame aligned on the trusted views' cameras (`score_*.py`, `scores*.json`, `score_<case>.json`).

| Case | Result |
|---|---|
| Surface sweep, 3 variants (default, eval variant 1, every 3rd depth frame dropped) | scale -0.10 to -0.28 %; steps 10 / 4 mm measured +0.17..+0.21 / -0.02..-0.05 mm; at most 1.09 mm outside the region (1 mm voxel); cover 93.6-96.1 %; flatness 0.21-0.23 mm median |
| Part, tap + lasso round the right 45 % (rerun with the transfer) | delivered; lasso moved from frame 7 to the first scan frame (0.77 s, mask IoU 0.994); accuracy 1.43 / 2.16 mm (median / p90); leakage 0.01 %; completeness 22 %, of the part's back 2 %: the standing orbit leaves the whole model itself mostly open (77 % of its outline shape unobserved), so there was little back to keep |
| Part, lasso alone, automatic whole-object tracking | **refused** at the outline consensus (0 of 50 views agree): the seed inside the part did not give a usable whole-object track; open |
| Part, first runs without the transfer | refused, "could not be placed" (the reason the transfer was added) |
| Flip join, real-pipeline pair | **refused** (38 % contradiction after counting intersect-mode prior surface as evidence). The flip pass's poses are wrong for half the orbit although the unchanged object pipeline trusted 58 / 60 views: FINDING-flip-second-poses.md. A positive end-to-end join is still unmeasured |
| Small, 23 x 15 x 30 mm box at 11 cm, 640 px: Normal vs Small settings | accuracy 0.35 / 0.80 vs 0.25 / 0.61 mm; completeness p90 1.08 vs 3.11 mm; F@0.25 mm 0.32 vs 0.44, F@1 mm 0.91 vs 0.87; 414 vs 942 s |
| Large, 450 x 390 x 600 mm box at 0.75 m, 24 / 90 frames cut by the border: Normal vs Large | accuracy 4.85 vs 5.19 mm median; F@1 mm 0.070 vs 0.052; 1413 vs 548 s. The Large settings are faster, not more accurate; the 1-2 mm target is not met |
| Scene, room walk (180 frames, passer-by in 54) | 115 of 180 registered views trusted; scale +2.0 %; accuracy 9.0 / 20.9 mm; 32 % of the true room within 3 cm (only part of it was seen); box on the table 56 % within 2 cm (kept, not a hole); passer-by ghost 0.15 % of the surface; drift: seam 10 mm median, doubled 0.08 %, depth-offset spread 5 mm; range used to 2.0 m (stopped for too few held-out points beyond; the room ends at about 2.1 m); 2 blocks |

Unchanged legacy behaviour (both freezes): full server tests 1052 -> 1095 passed, 10 skipped (`code_m567`); the 9-case
regression suite passed with fresh suffixes `scanmodes_20261130` and `scanmodes567_20261130`, seeded from
`stationaryfix_20261130b`, and all 74 compared files of all 9 cases are SHA-256-identical to it (`compare_*.json`).
Default synthetic renders byte-identical to the previous freeze (`synthetic_identity.json`).

People detector (Scene) on 9 real in-hand frames of two earlier recordings: 99-100 % of the tracker's hand pixels
covered, 1-13 % of the held object masked with them. Not tested on whole people.
