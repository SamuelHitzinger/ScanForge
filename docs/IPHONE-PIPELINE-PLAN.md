# ScanForge on the iPhone: plan for a 7-minute on-device pipeline

Status: **plan, 2026-12-10. Nothing in it has been built or run.** It answers one request: turn the
whole repo and process into a pipeline that runs on an iPhone 17 Pro Max, finishes a scan 7 minutes
after it starts, and is as good as or better than today's PC pipeline for small detailed objects,
stationary scans, in-hand scans and scene scans.

How to read the numbers:

- **Measured**: measured in this project on the PC (the doc or data file is named).
- **Reported**: from a third-party source found by the research reports (review, paper, Apple forum).
- **Estimated**: arithmetic on the two above. No reconstruction step has ever been timed on a phone.
- **Allocation**: a time or memory budget this plan sets as a target to hit.

Inputs, all in `%USERPROFILE%/ScanForgeServer/data/experiments/iphone-plan-20261210/`:
`research/C1` (PC pipeline inventory), `C2` (iOS app inventory), `R1` (iPhone platform), `R2` (on-device
products), `R3` (models on mobile), `R4` (dense reconstruction), and two independent partner designs in
`partners/` (GPT-6.2 Astra, Claude Fable 5.2). Gemini 4 Neon was asked too and could not run (quota).

## 1. The target, and what this plan assumes

| Question | Assumption used here |
|---|---|
| What are the 7 minutes? | 420 s of wall clock from pressing Record to a finished model that is saved on the phone and open in an in-app viewer. Capture, flipping the object and all processing are inside it. |
| Where does it run? | Entirely on the phone, no PC, no network, app in the foreground (section 3 says why foreground). |
| Which phone? | iPhone 17 Pro Max (A19 Pro, 12 GB). The iPhone 16 Pro Max used so far (A18 Pro, 8 GB) can develop and compare, but cannot prove the time or memory target. |
| What is "on par or better"? | Per scan kind, against the frozen PC pipeline: first on the same recordings, then on live scans paired with a PC run of the same recording (section 6). A good room cannot offset a worse small object. |
| Which rules stay? | Output is what was measured; support classes on every vertex; stereo may only carve; unobserved surface is cut, not invented; a refusal with a reason is fine and a wrong model is not; ungated weights only; no boards or markers. |

If the 7 minutes were meant as processing time after capture, every budget below gains 60 to 130 s.

## 2. Verdict

A straight port cannot work. A redesigned pipeline can plausibly meet the target for most scan kinds,
and three experiments on the PC will say how many within about three weeks, before any iOS engineering.

| Scan kind | Can it reach par in 7 minutes? | What decides it |
|---|---|---|
| Scene (one room, one facade) | Likely | Today's bar is modest (4 mm to 1 cm voxels from LiDAR). The phone can fuse depth while walking. Open: pose drift over a loop. |
| Standing object, one pass | Likely | Poses are the easy case. Today's stereo is thrown away on both real standing scans, so the bar is an outline shape. |
| In-hand object | Possible, not shown | Whether in-hand poses survive with a small fraction of today's 44,850 matched pairs (experiment P), and whether dense stereo fits in about 110 s (experiment D). |
| Standing object with a flip pass | Tight | Time (two captures and a flip), and the PC has never produced a successful join to be on par with. |
| Small detailed object | Yes at today's measured bar; the 0.05 to 0.1 mm target is a separate question | Optics, not compute: at 20 cm only a slab of a few millimetres is in focus. |
| Large object, part lasso, surface | Follows the standing object | Same machinery; today's bars are synthetic only. |

Three facts frame all of it:

1. **Nobody ships this.** No app builds a small-object model on the phone with an independently measured
   accuracy. Apple Object Capture on iPhone runs only at its `reduced` detail level (about 1 mm
   triangles), has no in-hand mode and takes no poses (Reported, R2).
2. **The phone has about 1/20 of the RTX 5080's sustained GPU throughput and about 6 GB of memory**
   (Reported and Estimated, R1). Four to five minutes of phone compute are worth roughly 8 to 30 s of
   the 5080. Today's pipeline uses 20 to 30 minutes and 26.8 GB. That is about 50 to 150 times too much
   GPU work.
3. **The largest error and the largest cost are the same stage: poses.** True poses take the surface
   error from 0.46 to 0.11 mm (Measured, RECONSTRUCTION.md oracle ablation), matching and the pose solve
   are 5 to 11 of the 20 to 30 minutes, and a fresh solve of the same input is not repeatable (one in three
   `fixture_b` solves broken; a duck solve 38 degrees off on 2026-12-10). The plan fixes that stage first.

## 3. What the phone gives us

All Reported or Estimated (R1), none measured by us. Section 7 lists the device probes that replace them.

| Resource | Figure | Consequence |
|---|---|---|
| GPU, sustained general compute | 1/15 to 1/35 of the RTX 5080, central 1/20; holds 65 to 72 % of peak after 20 min of stress | Budget GPU stages at 1/28 |
| Neural networks, well converted | 1/10 to 1/25; small batch-1 models near parity | EdgeTAM-class models are fine; SAM2.1 as used today is about 20 times too slow |
| CPU | single thread about equal to the PC; multi-thread about 1/2 | Bundle adjustment and geometry on the CPU are affordable |
| Memory | about 6 GB per app with the increased-memory-limit entitlement (one developer's measurement on a 17 Pro Max); GPU memory counts inside it | Allocation: 3 GB peak, hard limit 4.5 GB while the camera runs |
| Background | no GPU in the background on any iPhone; CPU 4 to 5 times slower there | The 7 minutes hold only in the foreground: auto-lock off during a scan, every stage checkpointed |
| Heat | up to 11.5 W under load; a second scan starts already warm | Cap GPU duty during capture; test the third scan in a row |
| Camera | main 48 MP 1/1.28" f/1.78, rolling shutter under 3 ms; 48 MP is stills only; LiDAR depth 320 x 240 (AVFoundation) or 256 x 192 at 60 Hz (ARKit); sensor-shift stabiliser moves the principal point and has no public off switch for video | Keep 4032 x 3024 video for objects; log intrinsics per frame |
| Frameworks | Core ML today; iOS 27 adds Core AI as its successor for neural networks; Ceres builds for iOS with Accelerate's sparse solvers; no iOS port of COLMAP, OpenMVS or any Metal PatchMatch was found | The dense kernels are ours to write |

## 4. Where today's time goes

Measured on the RTX 5080 (C1; `suite-20261210`, `speedup-20261203`):

| Stage | Today on the PC | What the phone does instead | Phone, after capture (Allocation, in-hand) |
|---|---:|---|---:|
| Ingest: decode twice, pick 1,200 + 300 frames | 122 s | Gone. Frames come straight from the camera | 0 |
| Segmentation: SAM2.1-L on 1,200 frames + GroundingDINO | 213 s | EdgeTAM at about 10 Hz and Apple Vision for hands, while recording | 0 |
| Dataset publication | 49 s | Gone as a pass (hand-off in memory; the recording is still written) | 2 s |
| Features | 13 to 17 s | While recording | 0 |
| Matching: 27,000 to 45,000 pairs | 250 to 460 s | A small, chosen set of pairs; part of it while recording | 70 s |
| Incremental mapper + second pass | 75 to 210 s | One deterministic global solve started from tracked poses | 35 s |
| Scale, consensus, hull | 35 to 80 s (with the last row) | Same rules as GPU kernels | 15 s |
| PatchMatch stereo, 80 to 120 views | 292 to 450 s | Stereo that starts at the hull, on object pixels, on 30 to 48 views, behind a probe of its own gate | 110 s |
| Shape prior (Hunyuan3D-Omni, 14.7 GB, 8.6 GB VRAM) | 91 to 121 s | Not on the phone; its job moves to capture guidance and an evidence-based trim | 20 s (fusion, gates, trim) |
| Mesh, support, colour, export | in the 35 to 80 s above | Same logic in C++ | 20 s |
| **Total** | **about 1,250 s for the cold synthetic case; 20 to 30 min for real 300-view scans** | | **about 270 s + 80 s capture + 70 s reserve = 420 s** |

The total row for the PC is a sum of stage measurements: no run has been timed from upload to export
on current code.

The saving has three parts, roughly: a third of the work disappears (decode, publication, the prior,
pairs that cannot match, depth samples that only average noise), about half is replaced by a cheaper
algorithm that uses what the pipeline already knows (a pose guess, the visual hull), and a fifth moves
into the capture time, when the phone is otherwise idle.

## 5. Architecture

### 5.1 One method, three places to run it

| Runner | What it is | What it proves |
|---|---|---|
| **PC lab profile** | A `phone_profile` switch in today's Python pipeline: the phone's algorithms and budgets, on the RTX 5080 | The replacement algorithms are as good as today's (truth suites, oracle ablation) |
| **Portable core on the Mac** | The code that ships: C++17 + Metal kernels + Core ML models, built for macOS and iOS from one source, as a command-line tool that reads `scanforge-rgbd` recordings | The shipping code reproduces the lab profile |
| **Phone** | The same core in the app: first in replay mode (a stored recording fed at 30 fps as if from the camera), then live | Time, heat and memory; then the live capture loop |

Two properties make "on par" provable at all:

- **The phone still writes today's recording.** Every phone scan can be sent to the PC pipeline, so
  parity is always a paired comparison on the same frames. "Send to my PC" stays as the reference route.
- **Replay mode.** The synthetic truth suites run through the phone itself.

### 5.2 While recording

Capture stays as it is (AVFoundation, 4032 x 3024 at 30 fps, 320 x 240 LiDAR depth, CoreMotion, locked
focus, exposure and white balance). Beside the recorder, a live front end runs with the GPU capped at
about half duty and backing off when the phone warms:

| Step | What | With |
|---|---|---|
| Keyframes | Steadiest frame per time bin, denser where the object turns fast, skipped while it rests | CPU |
| Masks | EdgeTAM video tracker at about 10 Hz; focus / occluder / uncertain / other keep their meaning | Core ML (the app already has a four-model EdgeTAM port, compiled out today) |
| Hands | Vision hand pose and person mask as occluder proposals, replacing GroundingDINO | Vision |
| Crop store | Each keyframe's object crop at native resolution, written to disk; luma pyramids | CPU |
| Features | ALIKED on the crop (object) or the frame (standing, scene) | Core ML |
| Tracking | LightGlue to the last few keyframes, pose by PnP against a local map, windowed bundle adjustment | Core ML + CPU |
| Coverage | Which directions were seen, which surface was never seen free of the hand, which views are connected into one graph | Metal + CPU |

Nothing later depends on the live work having finished; what was skipped is done after capture.

The live solve is also the main thing the PC pipeline cannot do. It can say "that side never connected,
show it again" at second 40 instead of refusing after half an hour, show the mask so a tap beside the
object is seen at once, refuse a feature-poor object in ten seconds, and end the scan when coverage is
reached instead of at a fixed 60 s. The earlier live code was suspended because it tracked with depth
ICP and, even after its loop-closure fix, was 1.9 cm off at the end of a turn and 4.5 cm off at p90
(Measured, LIVE-SURFACE-MESH.md); here the live tracker is the same feature solve that produces the result,
so guidance and result cannot disagree.

### 5.3 After recording

1. Complete the matching (5.4).
2. Solve poses once, deterministically; today's outline consensus judges them; dropped views are
   re-registered against the trusted model.
3. Scale from LiDAR as today, with its refusal.
4. Fine hull, as today's rule, on the GPU.
5. Dense stereo (5.5), then today's fusion and checks unchanged: carve only, three agreeing views, the
   0.7 mm agreement with the solve's points, the outline guard, the sensor alarm.
6. Mesh, support classes, vertex colours, GLB / PLY / STL, report, and a viewer in the app (none exists
   for v2 today).

Every stage writes a checkpoint, so a phone call costs a stage and not the scan.

### 5.4 Poses

**In hand.** The project's evidence: exhaustive matching works; sequential matching with vocabulary-tree
loops registered every view with poses up to 175 degrees wrong. Both partners argue, and I agree, that
those trials do not settle the question, for two reasons. They ran through a mapper whose repeated
solves of the same input differ by tens of degrees, so one bad pruned run is not evidence about pruning.
And the pairs were chosen by time or appearance, while the phone has something the PC never had: a
provisional pose for every keyframe.

The design is a skeleton and a fill:

1. **Skeleton.** After capture, pick about 40 sharp anchor keyframes that span every grip and every
   side, and match all 780 pairs among them. This is exhaustive matching where it matters: long-range
   links across regrips do not depend on the provisional poses being right.
2. **Fill.** Match every other keyframe to its nearest anchors and keyframes by viewing direction from
   the skeleton, plus a few retrieval candidates; a cheap descriptor count decides which pairs go to
   LightGlue at all.
3. **Solve.** Build tracks, start from the tracked poses, run one global bundle adjustment with fixed
   seeds and ordering (Ceres), so the same input gives the same poses.
4. **Challenge weak joins.** Where the graph is held by few links (a regrip, a symmetric side), keep the
   competing solutions and test them against held-out matches and outlines. If they cannot be told apart
   and the user is still scanning, ask for a short overlapping sweep; otherwise refuse. A 180 degree
   alternative is never averaged in.

The budget is pairs times milliseconds per pair: 70 s buys about 2,300 pairs at 30 ms or 5,800 at 12 ms.
Experiment P finds the pairs needed; device probe X2 finds the milliseconds.

**Standing.** Background and object features together, pairs from time neighbours and gyro viewing
direction, the same solver, and today's checks (gyro agreement, track spans, fallback to an object-only
solve). Gyro-chosen pairs failed one held-out case by size on 2026-12-10; under a repeatable solver that
gets re-judged on distributions, not one draw. ARKit is not used for objects: it owns the camera, does
not offer 4032 x 3024 video, and cannot be fed the synthetic truth recordings.

**Flip.** A joint solve, not a join of two finished models: pass-2 keyframes are matched on object
pixels against pass-1 keyframes and tied into one bundle adjustment in the object's frame; the existing
verified ICP join stays as the check. Pass 1 is finalised while the user flips and records pass 2.

### 5.5 Dense stereo

Today: COLMAP PatchMatch on 80 to 120 crops, 292 to 450 s. On the phone that is hours. The stage needs
about 35 to 125 times less work at equal quality, and the pipeline already holds what makes that possible:

- **The hull bounds every depth from outside and stereo may only carve.** Start each depth at the hull
  and search inward over millimetres.
- **Only object pixels matter**, and only textured ones can pass.
- **The output is a 0.25 to 0.3 mm volume.** 120 depth maps at 0.1 mm per pixel mostly average noise;
  the error that remains is pose error. 30 to 48 well-chosen reference views still give every surface
  point three views.
- **Parallel propagation.** Checkerboard (ACMH-style) propagation measures about 6 times faster than
  COLMAP's row-by-row sweeps (Reported, R4), and COLMAP's stage keeps the 5080 at about 60 of 400 W
  (Measured), so it is far from an efficient use of even the desktop GPU.
- **Probe the gate first.** The 0.7 mm gate runs today after all stereo is computed, and both real
  standing ducks fail it: about 450 s thrown away per scan (Measured, C1). On the phone, 6 to 8 views
  are computed first; a scan that fails the gate skips the stage.

Two candidates, decided by experiment D on the PC:

- **D-A, hull-seeded checkerboard PatchMatch in Metal** (conservative; both partners and R4 recommend
  it). Estimated 1 to 3 s per depth map on the phone, 60 to 280 s per scan. That range straddles the
  110 s allocation.
- **D-B, surface-centric sweep** (Fable's challenger): search inward along the hull normal per surface
  element for the offset where three views agree, then rasterise into depth maps so today's fusion and
  guards are reused. About 20 times fewer image samples on paper; unproven on thin parts and deep
  concavities.

Gaussian splats and neural surfaces are not in the 7-minute path: the accurate ones take 36 to 48
minutes on a desktop GPU, the fast ones are less accurate, and their surface is modelled, not measured
(R4). They return in section 11 as a labelled refinement.

### 5.6 Segmentation

EdgeTAM is the only tracker with a measured iPhone video speed (16 fps on an iPhone 15 Pro Max; the
smallest SAM 2 runs at about 1 fps there; Reported). On a replay of the real Build16 recording its masks
agree with the PC's at a median IoU of 0.972, p10 0.944 (Measured, CAPTURE-SETUP-AND-COVERAGE.md; a
PyTorch replay, not the phone). Masks cost mostly completeness; the dangerous failures are identity
failures (the hand or a look-alike in the focus label), and those are decided by the tracker logic
around the model (colour model, hand rules, seed handling), which ports as code. Experiment S swaps
EdgeTAM into the PC tracker and runs the generality suite before anything else depends on it.

### 5.7 The generative shape prior

Hunyuan3D-Omni cannot run on the phone (14.7 GB of weights, 8.6 GB VRAM). Its measured value in
"intersect" mode is small on full turns (F@1 0.765 to 0.770) and real on partial turns (0.446 to 0.470;
worst-decile error 10.9 to 4.95 mm): it removes outline junk where few views bounded the hull. The user
chose it by eye, so this plan does not drop it silently. Experiment G compares, on the suites and in
the user's fixed renders:

1. prior off;
2. an evidence-based trim: outline-only surface bounded by too few views from too narrow a spread of
   directions is treated like unobserved surface and cut (never filled);
3. live coverage guidance, which prevents the partial turn in the first place (scored as a whole-protocol
   comparison, section 6);
4. a small generative model (Hunyuan3D-2mini-Turbo, estimated 20 to 60 s on the phone) in intersect
   mode, only if 1 to 3 lose;
5. Omni intersect, the control.

### 5.8 Per scan kind

| | In hand | Standing (+ flip) | Small detailed | Scene |
|---|---|---|---|---|
| Capture | 60 to 80 s, phone nearly still | 50 to 60 s per pass, 15 to 20 s flip | 2 to 3 orientations of 35 to 40 s, or in hand | a walk of up to about 3 min |
| Camera | main, 4032 video | main, 4032 video | main at minimum focus, native-resolution crops | ARKit world tracking, or AVFoundation as today (experiment N) |
| Poses | object pixels, skeleton and fill | scene + object, gyro-guided pairs; joint solve across passes | as standing, per orientation, joined on object pixels | ARKit poses as the start, corrected on keyframes and at loop closure |
| Shape | hull + hull-seeded stereo | same; table plane closes the underside where measured | same at 0.1 mm voxels; stereo weighted by measured sharpness | LiDAR depth fused into short sections while walking; sections rebuilt from stored depth after pose correction; today's per-image depth offset |
| During capture | masks, features, tracking, coverage | same; pass 1 finalised during pass 2 | same | everything except the final correction and re-fusion |
| Bar today | 0.39 / 1.60 mm, F@1 0.767 (`fixture_b`) | 0.17 / 1.62 mm, F@1 0.797 (`camera_orbit`); no successful flip join exists | 0.25 / 0.61 mm (synthetic, 942 s) | 9.0 / 20.9 mm, scale +2.0 % (synthetic room) |

Notes:

- **Small objects are limited by optics.** At 20 cm with the main camera's f/1.78 lens, only a slab of
  roughly 7 mm is pixel-sharp at 12 MP, and 48 MP is diffraction-limited to about half its pixel count
  (Estimated; R2 gives 8 to 15 mm). Compute is cheap here (a 40 mm object is about 550 px wide). The
  plan builds in a focus policy (lock on the surface facing the camera, weight stereo by local
  sharpness) and runs an optics test (experiment O) before promising anything finer than today's bar.
  The synthetic Small case sits at 11 cm, closer than the lens focuses, and renders no defocus, so
  today's bar is itself optimistic.
- **Scene means what can be walked in about three minutes**: a room or a facade. A longer walk can
  still be scanned; its processing then finishes some minutes after the walk ends, not 7 minutes after
  it starts. A late loop correction over a five-minute walk has to re-fuse about 43 depth keyframes
  per second to fit (Estimated, Astra), which is a device benchmark of its own.
- **Large, part lasso and surface** reuse the standing machinery (open surface, cut-off outlines, lasso
  cone, plane-anchored patch) and come last.

### 5.9 Frameworks and code

| Layer | Choice |
|---|---|
| App, capture, UI, results | Swift; AVFoundation as today; ARKit only for Scene |
| Networks | Core ML: EdgeTAM, ALIKED, LightGlue in single precision on the GPU with fixed keypoint counts (half precision gave 91 % match agreement here; experiment H decides whether that matters). Core AI on iOS 27 only if it measures faster |
| Detectors | Vision: hand pose, person mask |
| Geometry | C++17: Eigen, Ceres with Accelerate's sparse solvers, PoseLib; our own deterministic track builder and solver |
| GPU kernels | Metal compute: hull vote, stereo, fusion, visibility, colour. Each has a CPU reference in C++ and golden-vector tests taken from today's analytic unit tests |
| Mesh and export | C++ marching cubes, own GLB / PLY / STL writers with the support attribute, USDZ for the viewer |
| Not used | on-device training, MLX in the core path, Object Capture as a component, any gated weight |

App changes that the plan needs regardless: the increased-memory-limit entitlement, bundled models,
auto-lock off during a scan, a result viewer with the support overlay, replay mode, per-stage timing and
thermal logging.

### 5.10 Budgets

Time, in seconds (Allocation; partner estimates in the last column for comparison):

| Scan | Capture | Poses | Scale, hull | Stereo or re-fusion | Fusion, gates | Mesh, colour, export, open | Reserve | Total | Partners' estimate after capture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| In hand | 80 | 105 | 15 | 110 | 20 | 20 | 70 | 420 | Astra 260; Fable 235 to 330 |
| Standing, one pass | 70 | 70 | 15 | 100 | 20 | 20 | 125 | 420 | Astra 210; Fable 250 to 330 |
| Standing + flip | 130 | 80 | 20 | 105 | 25 | 20 | 40 | 420 | Astra 258; Fable 260 to 320 |
| Small, 3 orientations | 135 | 85 | 20 | 100 | 20 | 20 | 40 | 420 | Astra 265; Fable 200 to 280 |
| Scene, room loop | 180 | 40 | 30 | 60 | 15 | 25 | 70 | 420 | Astra 165; Fable 90 to 180 |

Memory (Allocation): 3 GB peak, 4.5 GB hard limit, against a reported ceiling near 6 GB. The PC's
26.8 GB is COLMAP's whole-image caches, not something the method needs: crops live on disk, one
reference view is in flight at a time, and the volumes are narrow bands (Estimated peak 2.0 to 3.0 GB by
both partners).

## 6. Proving "on par or better"

**Freeze first.** Pin the PC commit, weights, settings and scorer. Because a fresh pose solve is a draw
from a chaotic process, the baseline is a distribution: five fresh solves per truth case, recording
median and worst.

**Two comparisons, different questions.**

- *Same recording* (estimator against estimator): the PC pipeline and the candidate on identical frames,
  one stage swapped at a time, then end to end.
- *Whole protocol* (what the user gets): live phone scans with guidance, each recording also processed
  by the frozen PC pipeline. This is where guidance, native-resolution crops and early refusal can win.

**Gates** (margins are provisional and are frozen before the first candidate is scored):

| Gate | Rule |
|---|---|
| Non-inferior | Candidate median no worse than the baseline median plus a margin (0.03 mm surface median, 0.02 F-score, 10 % on ADD and p90); candidate worst run no worse than the baseline's worst |
| Classes | On the 15 generality cases: no new wrong model, no more incorrect refusals than today. Cases that must be refused are still refused for the same kind of reason. A refusal on a scan the PC delivers counts as a lost delivery |
| Support honesty | The stereo-measured share may not rise without an accuracy gain on measured surface |
| Immediate fail | A newly invented region, a lost critical feature, a wrong unit or support label, a newly accepted known-negative case |
| Device | Ten consecutive replays: 95th percentile at most 420 s, peak memory under 4.5 GB, thermal state never above "serious"; then the same on the third live scan in a row |

**Per kind**: the truth suites before the port; after it, the five printed CAD objects scanned on the
phone and scored per feature against CAD for both pipelines; for scenes a real room with 8 to 10
tape-measured distances that nothing else used.

**The missing piece is real truth.** Every real result today is judged by eye or against another phone
scan. Until the printed benchmark is scanned and scored on the PC, "on par" on real objects cannot be
shown for any pipeline. That scan session is a prerequisite of this plan, and it needs the user.

## 7. Phase 0: the experiments that decide

Everything here runs before any iOS engineering. PC = Windows PC, agents can run it unattended.

| ID | Question | Method | Decides | Where, effort |
|---|---|---|---|---|
| B0 | What is the baseline, as a distribution? | Freeze; five fresh solves per case; cold end-to-end time; per-stage memory | Every later gate | PC, 3 to 4 days of mostly unattended GPU time |
| B1 | How good is today's pipeline on real objects? | The five PETG prints: in hand, standing, flip (15 scans), scored per feature | The real bar | **User scans**, about 1 to 2 hours; PC scores |
| P | Do in-hand poses hold with few pairs and a repeatable solver? | On existing match databases: anchors-only (about 1,200 pairs), guided 25 % (about 6,000), skeleton and fill, COLMAP's global mapper, each against the baseline distribution; anchors chosen only from what the phone would know; whole arcs and asymmetric features withheld; 90 and 180 degree alternatives injected | Whether in-hand fits 7 minutes at all | PC, 3 to 5 days |
| D | Does dense stereo fit in about 110 phone-seconds at parity? | Sweep today's stage down (views, sources, iterations, object pixels, hull range); ACMH; prototypes of D-A and D-B inside `scripts/lab.py`; F@1 against GPU time | The dense design, or the fallback ladder | PC, 1 week |
| S | Does EdgeTAM keep identities? | EdgeTAM in the PC tracker with a stand-in for Vision hands; generality suite | Segmentation model, or keyframe re-segmentation | PC, 2 to 3 days |
| G | What replaces the prior? | The five arms of 5.7; suites and the user's fixed renders | Prior policy on the phone | PC, 1 to 2 days + **user's eye** |
| H | Does half precision or conversion change poses? | Half- and single-precision ALIKED and LightGlue through the deterministic solver; then the Core ML conversions on the Mac | Precision and runtime of the matcher | PC 1 day, Mac 3 to 4 days |
| X | What does the phone really deliver? | On the device, camera running: a Metal sample-and-correlate kernel; EdgeTAM, ALIKED, LightGlue latency; a 7-minute load with thermal and memory logging; the memory ceiling; per-frame intrinsics on one standing and one in-hand take; 24 and 48 MP still cadence; an Object Capture run on the prints (time, polygons, score) | Replaces every Estimated figure in section 3 | **Phone + Mac**, 2 to 3 days |
| O | What can the optics resolve on a small part? | A relief tile and pin array at 15, 20, 25 cm, focus locked front and centre; 12 MP video against paused stills; reconstruct on the PC | Small-mode promise | **Phone** + PC, 2 days |
| F | Can two passes be joined at all? | Joint object-masked solve of two passes on the PC against a synthetic two-pass truth, positive and symmetric-negative | The flip baseline | PC, 3 to 4 days |
| N | Which pose source for scenes? | An ARKit room loop and the same room with today's capture, scored on tape-measured distances and loop seam | Scene capture stack | **Phone** + PC, 2 to 3 days |

P, D and X run in parallel in the first week. If P fails there is no 7-minute in-hand mode at par, only
a longer one, and that is known before any iOS code exists.

**Gate G0** (end of Phase 0), per scan kind: the PC lab profile is non-inferior on both suites, and its
phone time, computed from the rates measured in X, is at most 380 s. A kind that fails enters the
fallback ladder (section 9) now, not at the end.

## 8. Roadmap

Effort is weeks of focused agent-led work with one human tester; calendar time will be longer. The two
partners' independent totals were 14 to 26 and 16 to 21 weeks.

| Phase | Work | Gate | Effort |
|---|---|---|---|
| **0. Decide** | Section 7 | G0 per scan kind | 2 to 3 weeks |
| **1A. Portable core on the Mac** | Deterministic solver, Core ML models, Metal kernels for hull, stereo, fusion; command-line tool on recordings; golden-vector tests | G1: Mac results equal the lab profile within the margins on both suites | 4 to 5 weeks |
| **1B. App shell and a Scene slice on the phone** (parallel to 1A) | Entitlement, bundled models, checkpoints, thermal handling, result viewer, export, replay mode; a room scan from Record to offline viewer | G1B: a measured room finished inside 420 s with peak memory and heat recorded; first end-to-end time on the device | 3 to 4 weeks |
| **2. Object core on the phone, replay** | iOS build of the core; replays of stored recordings at capture rate | G2: ten replays, p95 at most 420 s, under 4.5 GB, output equal to the Mac's | 3 to 4 weeks |
| **3. Live in hand and standing** | Streaming front end, guidance, early refusal, scan-until-covered | G3: printed objects paired with the PC, non-inferior per feature, zero wrong models in 20 scans | 3 weeks |
| **4. Flip, Small, Large, Part, Surface, longer scenes** | Joint multi-pass solve; small-object focus policy; open-surface modes; loop correction at length | The per-kind gates of section 6 | 4 to 6 weeks |
| **5. Beyond parity** | Section 11 | Each item must beat the suite to be adopted | open |

Order of risk retired: poses, stereo, the phone factor, masks, integration. Phase 1B exists so that
integration problems (memory, heat, the viewer, checkpoints) surface on the easiest scan kind while the
hard one is still on the Mac.

## 9. Fallback ladder

When a scan kind cannot reach par in 7 minutes, take the first rung that passes the gates and say in
the report which rung ran.

1. **Give processing the capture's slack.** A guided scan that reaches coverage in 45 s leaves 30 s more.
2. **Trim measured redundancy only** (stereo references, keyframes), each step validated non-inferior.
3. **Par quality, more time**: a 9 to 10 minute tier with the same output. A missed time target is
   better than a missed quality target.
4. **Two-stage result**: a labelled preview at 7 minutes with honest support classes, the full model
   when the remaining work finishes in the foreground.
5. **Finish elsewhere**: the same recording on the Mac core or the PC pipeline.

Never: a silently weaker model, a relaxed gate reported as a pass, or a new timer after a flip.
Expected to need the ladder: flip passes and three-orientation Small scans (rung 3), in-hand if
experiment P forces a large pair count.

## 10. Risks

| # | Risk | Why it matters | Resolved by |
|---|---|---|---|
| 1 | In-hand poses fail with few pairs | It is the largest error and the mode no product offers | P |
| 2 | Stereo at parity does not fit about 110 s | Estimates span 60 to 280 s | D, X |
| 3 | The phone is slower, hotter or tighter on memory than reported | Every budget scales with it; nobody has measured capture plus four minutes of full load | X |
| 4 | EdgeTAM lets the hand or a look-alike into the focus label | The one wrong model the suites ever found came from labels | S |
| 5 | Removing the prior brings back partial-turn junk | The user chose it by eye | G |
| 6 | Small-object optics | A few millimetres of depth of field at 20 cm | O |
| 7 | Flip and scene loops close wrongly and silently | No positive flip join exists on the PC; ordinary bundle adjustment made ARKit's room-scale poses worse in one paper (Reported) | F, N |
| 8 | Platform friction | LightGlue conversion with early exit, Core ML memory accounting under iOS 27, foreground-only GPU, unverified reports of Object Capture failing on the 17 Pro | H, X |
| 9 | No physical truth | Parity on real objects is unprovable without it | B1 |

## 11. Beyond parity

Ideas an on-device pipeline has and the PC pipeline lacks. Each is an experiment that has to earn
adoption on the suites, as every earlier change had to.

**Bets in the main plan:** guidance that knows the solve; scan until covered; refusal in seconds;
native-resolution object crops (the 4032 arm halved the p90 error on the synthetic fixture at 49.8 GB
on the PC; per object pixel it costs the phone megabytes).

**Cheap experiments worth running early:**

- **Per-frame intrinsics and the stabiliser.** The sensor-shift stabiliser moves the principal point
  and cannot be switched off for video. While the phone walks, the stabiliser works; in hand the phone
  is nearly still. Standing scans are exactly where stereo depth maps agree half as well (0.32 against
  0.17 mm, Measured) and where stereo is refused or harmful (`cap8`: F@2 0.81 to 0.82 with stereo
  against 0.89 without, Measured 2026-12-10). The pose solve holds one fixed camera matrix. If the
  logged principal point moves by pixels on a standing take, a per-frame principal point with a strong
  prior is a direct attack on that defect, and it would improve the PC pipeline too. It is part of probe X.
- **TrueDepth as measured depth for texture-poor surface.** LiDAR was rejected for geometry: on the
  real ducks it lies about 5 mm from the solve's points (Measured, RECONSTRUCTION.md). The front
  structured-light sensor is a different instrument with sub-millimetre figures reported at close range
  ([arXiv 2201.10865](https://arxiv.org/abs/2201.10865), Reported), and with the front camera the user
  can see the screen while turning an object in front of a propped phone. The app already has an
  experimental front capture source. Run the test that disqualified LiDAR (depth against the solve's
  points on the duck). Below about 0.5 mm it would be a new measured class for the 74 to 89 % of a
  low-texture object that stereo cannot fill.
- **Object Capture as a labelled baseline** for standing objects (part of probe X).
- **Torch for dark standing scans**, tested on a matte and a glossy print first.

**Later:** photometric mesh refinement and shading-based refinement for relief below 0.5 mm (shading
only on single-colour matte surface, behind a check); a short surface-constrained splat as a separately
labelled refinement; a second scale witness from the wide and ultra-wide lens baseline; learned stereo
for low-texture regions; the 4x telephoto for stationary small objects, if its minimum focus allows.

**Not now:** 48 MP stills as the main capture (1 to 2 frames per second, diffraction-limited),
flash photometric stereo (does not fit the budget), ultra-wide macro (no LiDAR pairing).

## 12. Where the partners disagreed, and what this plan chose

| Question | Astra | Fable | Chosen |
|---|---|---|---|
| In-hand pairs | About 40 anchors all-pairs plus about 400, the rest attached by PnP | About 25 % of all pairs by provisional geometry and retrieval | Skeleton and fill; both partner designs are arms of experiment P |
| ARKit for standing objects | Compare as an arm | No: camera ownership, no 4032 video, cannot run the truth suites | No for objects; measured for scenes (N) |
| Stills and macro for Small | Test before porting anything | Not now | One optics test (O) decides; video stays the default |
| The prior | Replace with observation-backed carving; must recover the partial-turn result | Off; guidance replaces it | Experiment G with both, plus a small model as last arm |
| First device milestone | A room and a stationary object end to end, early | Mac core first, phone in replay | Both, as parallel tracks 1A and 1B |
| Dense during capture | No | No, except multi-pass | No for single-pass objects; yes for pass 1 of a flip and for scenes |

Both partners and the research agree on the rest: redesign instead of port, a live front end, a
deterministic solver judged on distributions, hull-seeded stereo, EdgeTAM, the recording kept for paired
comparison, and physical truth as a prerequisite.

## 13. Decisions needed from the user

1. Is the 7 minutes Record-to-finished (assumed here), or processing after capture?
2. Is an iPhone 17 Pro Max available for testing now? Until it is, time and memory gates cannot close.
3. The print scans (B1): five objects, in hand, standing and flipped. Nothing real can be called "on
   par" without them.
4. The prior: is it acceptable to leave it off the phone if experiment G shows no loss in the suites
   and in the fixed renders?
5. Scene: is "what can be walked in about three minutes, finished at 7" the right meaning, with longer
   walks finishing later?
6. Start Phase 0?
