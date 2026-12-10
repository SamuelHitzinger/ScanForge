# ScanForge on the iPhone: plan for a 7-minute on-device pipeline

Status: **plan, 2026-12-10, revised after a challenge round by two planning partners. Nothing in it
has been built or run.** It answers one request: turn the whole repo and process into a pipeline that
runs on an iPhone 17 Pro Max, finishes a scan 7 minutes after it starts, and is as good as or better
than today's PC pipeline for small detailed objects, stationary scans, in-hand scans and scene scans.

How to read the numbers:

- **Measured**: measured in this project on the PC (the doc or data file is named).
- **Reported**: from a third-party source found by the research reports (paper, review, Apple forum).
- **Estimated**: arithmetic on the two above.
- **Allocation**: a time, memory or rate this plan sets as a target. It is a decision, not evidence.

No ScanForge v2 stage has been timed on the target phone. Every phone figure below is Reported,
Estimated or an Allocation until the device probes of section 7 replace it.

Inputs, all in `%USERPROFILE%/ScanForgeServer/data/experiments/iphone-plan-20261210/`:
`research/C1` (PC pipeline inventory), `C2` (iOS app inventory), `R1` (iPhone platform), `R2` (on-device
products), `R3` (models on mobile), `R4` (dense reconstruction); two independent partner designs and
their two challenges of this plan in `partners/` (GPT-6.2 Astra, Claude Fable 5.2). Gemini 4 Neon was
asked too and could not run (quota).

## 1. The target, and what this plan assumes

| Question | Assumption used here |
|---|---|
| What are the 7 minutes? | 420 s of wall clock from pressing Record to a finished model that is saved on the phone and reopened from disk in an in-app viewer. Capture, flipping the object and all processing are inside it. |
| Where does it run? | Entirely on the phone, no PC, no network, app in the foreground (section 3 says why foreground). |
| Which phone? | iPhone 17 Pro Max (A19 Pro, 12 GB). The iPhone 16 Pro Max used so far (A18 Pro, 8 GB) can develop and compare, but cannot prove the time or memory target. |
| What is "on par or better"? | Per scan kind, against the frozen PC pipeline: first on the same recordings, then on live scans paired with a PC run of the same recording (section 6). A good room cannot offset a worse small object. |
| Which rules stay? | Output is what was measured; support classes on every vertex; stereo may only carve; unobserved surface is cut, not invented; a refusal with a reason is fine and a wrong model is not; ungated weights only; no boards or markers. |

If the 7 minutes were meant as processing time after capture, every budget below gains its capture
time: 60 to 180 s.

## 2. Verdict

A straight port cannot work. A redesigned pipeline is plausible for a room loop and for a standing
object, open for in-hand scans, and unproven for flip, small and large objects. For several of those,
the PC pipeline itself has no result yet to be on par with. No scan kind has a measured time on the
target phone. Two screens on saved PC data (P0 and D0 in section 7, a day or two each) can reject the
in-hand design before anything else is spent.

| Scan kind | Can it reach par in 7 minutes? | What decides it |
|---|---|---|
| Scene: one indoor room loop | Plausible | Today's bar is modest: 1 cm blocks; the synthetic room scored 9.0 / 20.9 mm with 32 % of the room within 3 cm; no real room was scored. The phone can fuse depth while walking. Open: drift and the correction at loop closure. |
| Scene: facade, street, long walk, people in view | Unverified | The PC result stops at 2 m range and one synthetic passer-by. A walk much longer than three minutes cannot finish at seven. |
| Standing object, one pass | Plausible | Poses are the easy case. Parity needs dense stereo: on the synthetic orbit the outline shape alone scores F@1 0.446, with stereo 0.793. On the real standing recordings of the duck today's stereo is refused, for reasons not yet separated. |
| In-hand object | Possible, not shown | Whether a small set of matched pairs keeps the evidence that ties two grips together (P0, P), whether dense stereo fits about 110 s (D0, D), and whether a phone-sized tracker keeps the object's identity (S). |
| Standing object with a flip pass | Unproven before timing | The PC has never produced a correct join from real pipeline output (refused at 38 % contradiction; the flip pass's poses were wrong for half the orbit although 58 of 60 views were trusted). After that, time: it has the smallest reserve. |
| Small detailed object | Unproven on physical objects | Today's bar is one synthetic case (640 px, 11 cm) where the Small settings improved accuracy (0.35 / 0.80 to 0.25 / 0.61 mm) and worsened completeness (p90 1.08 to 3.11 mm). SCAN-MODES.md states that Small promises nothing finer than Normal until its capture test has run. The limit is optics, not compute. |
| Large object | Unproven | Synthetic: 5.19 mm median against a 1 to 2 mm target. Today's bar is itself not met. |
| Part lasso | Qualified | Tap and lasso delivered (1.43 / 2.16 mm, 2 % of the part's back); lasso alone is refused today. |
| Surface patch | Plausible on its own path | Synthetic steps of 10 and 4 mm measured to about 0.2 mm on the plane-anchored depth route; no stereo involved. |

Three facts frame all of it:

1. **Nobody ships this.** The research found no app that builds a small-object model on the phone
   with an independently measured accuracy. Apple Object Capture on iPhone runs only at its `reduced`
   detail level, has no in-hand mode and accepts no poses from the app (Reported, R2).
2. **The phone has roughly 1/15 to 1/35 of the RTX 5080's sustained GPU throughput and about 6 GB of
   memory for one app** (Estimated from benchmarks and one developer report, R1). Four to five minutes
   of phone GPU time are worth 7 to 20 s of the 5080. Today's pipeline takes 20 to 30 minutes of mixed
   CPU, GPU and disk work and 26.8 GB of memory. The dense stereo stage alone would need 74 to 115
   times less GPU work (section 5.5).
3. **Poses are both the largest known error and a large cost.** On the synthetic full turn, true poses
   and scale take the surface error from 0.46 to 0.11 mm (Measured, RECONSTRUCTION.md). Matching and
   the solve are 5 to 11 of the 20 to 30 minutes. A fresh solve of the same input is not repeatable:
   one of three `fixture_b` runs came out 130 degrees off, and a fresh solve of the real duck on
   2026-12-10 landed 38 degrees (median) from the good one and was refused. The plan attacks that
   stage first.

## 3. What the phone gives us

All Reported or Estimated (R1), none measured by us.

| Resource | Figure | Consequence |
|---|---|---|
| GPU, sustained general compute | 1/15 to 1/35 of the RTX 5080 (estimate from benchmarks; stress tests hold 65 to 72 % of peak after 20 min) | Allocation: GPU stages are budgeted at 1/28 |
| Neural networks, well converted | 1/10 to 1/25; small batch-1 models near parity | EdgeTAM-class models fit; the smallest SAM 2 runs video at about 1 fps on an iPhone 15 Pro Max, so today's SAM2.1-L does not |
| CPU | single thread about equal to the PC in benchmarks; multi-thread about 1/2 | Bundle adjustment and geometry on the CPU look affordable; no iOS timing exists |
| Memory | about 6 GB per app with the increased-memory-limit entitlement (one developer's report on a 17 Pro Max; 12 GB physical); GPU memory counts inside it | Allocation: 3 GB peak, 4.5 GB hard limit while the camera runs |
| Background | no GPU in the background on any iPhone | The 7 minutes hold only in the foreground: auto-lock off during a scan, every stage checkpointed |
| Heat | up to 11.5 W in stress tests; a second scan starts already warm | Cap GPU duty during capture; test the third scan in a row |
| Camera | main 48 MP 1/1.28" f/1.78, rolling shutter under 3 ms; 48 MP is stills only; LiDAR depth up to 320 x 240 (AVFoundation) or 256 x 192 at up to 60 Hz (ARKit); the sensor-shift stabiliser moves the principal point, and no public off switch for video was found | Keep 4032 x 3024 video for objects; log intrinsics per frame |
| Frameworks | Core ML today; iOS 27 adds Core AI as its successor; Ceres builds for iOS with Accelerate's sparse solvers; CPU COLMAP runs on iPhone in one open-source app (Cross3DGS, AGPL); no Core ML port of ALIKED + LightGlue and no Metal PatchMatch was found | The dense kernels are ours to write; COLMAP on the phone can serve as a reference solver |

## 4. Where today's time goes

Measured on the RTX 5080 (C1; `suite-20261210`, `speedup-20261203`):

| Stage | Today on the PC | What the phone does instead | Phone, after capture (Allocation, in-hand) |
|---|---:|---|---:|
| Ingest: decode twice, pick 1,200 + 300 frames | 122 s | Gone. Frames come straight from the camera | 0 |
| Segmentation: SAM2.1-L on 1,200 frames + GroundingDINO | 213 s | EdgeTAM and Apple Vision, while recording | 10 s to drain what the live front end left unfinished |
| Dataset publication | 49 s | Gone as a pass; the recording is still written during capture | 0 |
| Features | 13 to 17 s | While recording | 0 |
| Matching: 27,000 to 45,000 pairs | 250 to 460 s | A small, chosen set of pairs; part of it while recording | 70 s |
| Incremental mapper + second pass | 75 to 210 s | One deterministic global solve started from tracked poses | 35 s |
| Scale, consensus, hull | part of 35 to 80 s | Same rules as GPU kernels | 15 s |
| PatchMatch stereo, 80 to 120 views | 292 to 450 s | Stereo that starts at the hull, on object pixels, on 30 to 48 views | 110 s |
| Shape prior (Hunyuan3D-Omni, 14.7 GB, 8.6 GB VRAM) | 91 to 121 s | Not on the phone (section 5.7) | 0 |
| Fusion, guards, pose alarm | part of 35 to 80 s | Same rules | 20 s |
| Mesh, support, colour, export, reopen | part of 35 to 80 s | Same logic in C++ | 20 s |
| **Total** | **about 1,250 s composite; 20 to 30 min inferred for real 300-view scans** | | **280 s + 80 s capture + 60 s reserve = 420 s** |

The PC total is a composite: ingest, segmentation and publication from a real recording (384 s) plus a
cold synthetic reconstruction (869 s). No run has been timed from upload to export on current code.

The saving has three sources. Work that disappears: decoding, publication, the prior, pairs that
cannot match. Work replaced by a cheaper algorithm that uses what the pipeline already knows: a pose
guess for pair selection, the visual hull for stereo. Work moved into the capture time, when the phone
is otherwise idle. How much each contributes is what Phase 0 measures.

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
- **Replay mode.** The synthetic truth suites run through the phone itself. Replay does not load the
  camera and the encoder, so time and heat claims need live scans as well.

### 5.2 While recording

Capture stays as it is (AVFoundation, 4032 x 3024 at 30 fps, LiDAR depth, CoreMotion, locked focus,
exposure and white balance). That format has one qualified 76 s run on the 16 Pro Max with no dropped
frames; it has never run beside other work. The recorder has priority: the live front end sheds load
when the writer or the thermal state comes under pressure.

| Step | What | With |
|---|---|---|
| Keyframes | Steadiest frame per time bin, denser where the object turns fast, skipped while it rests | CPU |
| Masks | EdgeTAM video tracker, 10 Hz target, 5 Hz floor, every keyframe; focus / occluder / uncertain / other keep their meaning | Core ML (the app already has a four-model EdgeTAM port, compiled out today) |
| Hands, people | Vision hand pose and person masks as occluder proposals, replacing GroundingDINO | Vision |
| Crop store | Each keyframe's object crop at native resolution, written to disk; luma pyramids | CPU |
| Features | ALIKED on the crop (object) or the frame (standing, scene) | Core ML |
| Tracking | LightGlue to the last few keyframes and to a growing set of anchor keyframes, pose by PnP against a local map, windowed bundle adjustment | Core ML + CPU |
| Coverage | Which directions were seen, which surface was never seen free of the hand, which views are connected into one graph | Metal + CPU |

This is the least certain part of the time budget. At EdgeTAM's published 16 fps (iPhone 15 Pro Max,
model alone), 800 mask updates in an 80 s capture are 50 s of inference before features, matching and
the recorder compete for the same chip. So nothing later depends on the live work having finished:
what was skipped is queued and done after Record-stop, and the budgets carry 10 s for that. Probe X
measures the real backlog on a warm phone.

The live solve is also the main thing the PC pipeline cannot do. It is meant to say "that side never
connected, show it again" at second 40 instead of refusing after half an hour, to show the mask so a
tap beside the object is seen at once, to refuse a feature-poor object early, and to end the scan when
coverage is reached. The earlier live code was suspended; after its loop-closure fix it was still
1.9 cm off at the end of a turn and 4.5 cm off at p90 (Measured, LIVE-SURFACE-MESH.md). Here the live
tracker uses the same features as the final solve. That does not make its advice right: provisional
poses differ from final ones. Until experiment L (section 8) shows that its stop, continue and refuse
decisions predict the final result, guidance is advice and the user's Stop button decides.

### 5.3 After recording

1. Drain the live queue; complete the matching (5.4).
2. Solve poses once, deterministically; today's outline consensus judges them; dropped views are
   re-registered against the trusted model.
3. Scale from LiDAR as today, with its refusal.
4. Fine hull, as today's rule, on the GPU.
5. Dense stereo (5.5), then today's fusion and checks unchanged: carve only, three agreeing views, the
   0.7 mm agreement with the solve's points measured on at least 200 distinct points, the outline
   guard, the pose alarm (a plain carve judged against the outlines, also when the depth is refused),
   the sensor alarm.
6. Mesh, support classes, vertex colours, export, report, and a viewer in the app (none exists for v2
   today).

Every stage writes a checkpoint, so a phone call costs a stage and not the scan.

### 5.4 Poses

**In hand.** The project's evidence against fewer pairs: sequential matching with vocabulary-tree
loops registered 299 of 299 duck views at poses up to 175 degrees from the exhaustive solve, and with
29 % of all pairs the toy was still up to 38 degrees off (Measured, RECONSTRUCTION.md). Both partners
argue, and I agree, that those trials do not settle the question. They ran through a mapper whose
repeated solves of the same input differ by tens of degrees, so one bad pruned run is not evidence
about pruning. And the pairs were chosen by time or appearance, not by geometry.

Astra's challenge cuts the other way and is the first thing to test: a repeatable solver repeats a
wrong answer just as faithfully. Two grips are tied together only by matches between views of the two
grips. The live track breaks exactly there, so a provisional pose is least reliable where it is needed
most, and on a near-symmetric object even a connected graph has two plausible answers.

The design is a skeleton and a fill:

1. **Skeleton.** About 40 sharp anchor keyframes that span every grip and every side, picked while
   recording, with all 780 pairs among them matched. This is exhaustive matching where it matters:
   links across regrips do not depend on the provisional poses being right.
2. **Fill.** Every other keyframe is matched to its nearest anchors and keyframes by viewing direction
   from the skeleton, plus a few retrieval candidates; a cheap descriptor count decides which pairs go
   to LightGlue at all.
3. **Solve.** Build tracks, start from the tracked poses, run one global bundle adjustment with fixed
   seeds and ordering (Ceres), so the same input gives the same poses.
4. **Challenge weak joins.** Where the graph is held by few links, keep the competing solutions and
   test them against held-out matches and outlines. First spend more matches there, from sharp frames
   kept in reserve on both sides of the break. If the answers still cannot be told apart and the user
   is still scanning, ask for the one view where their predicted outlines differ most; otherwise
   refuse. A 180 degree alternative is never averaged in.

Pair accounting for 300 keyframes. No iPhone latency for LightGlue exists; the columns bracket the
one embedded figure found (21.6 ms per pair at 1,024 keypoints on a Jetson Orin Nano, half precision):

| Arm | Candidate pairs | LightGlue calls after capture | At 12 ms | At 30 ms |
|---|---:|---:|---:|---:|
| Today: exhaustive | 44,850 | 44,850 | 538 s | 1,346 s |
| A: anchors only, the rest attached by PnP (Astra) | about 1,180 | about 1,180 | 14 s | 35 s |
| B: skeleton and fill (this plan) | about 3,900 | about 2,900 | 35 s | 87 s |
| C: 25 % of all pairs by provisional geometry (Fable) | about 11,200 | about 6,000 after a prefilter | 72 s | 180 s |

The 70 s allocation buys about 2,330 calls at 30 ms or 5,830 at 12 ms. The 35 s for everything after
matching (verification, tracks, global adjustment, consensus, re-registration) is an allocation too;
the research estimates 10 to 40 s for one full adjustment alone.

**Standing.** Background and object features together, pairs from time neighbours and gyro viewing
direction, the same solver, and today's checks (gyro agreement, track spans, fallback to an
object-only solve). Gyro-chosen pairs failed one held-out case by size on 2026-12-10; under a
repeatable solver that gets re-judged on distributions, not one draw. AVFoundation stays the default
for objects because ARKit owns the camera and does not deliver 4032 x 3024 video. The partners
disagree on whether ARKit's trajectory would help a standing object, so experiment N includes one
matched comparison on a small static object.

**Flip.** Each pass is solved on its own, with its own background, intrinsics and scale. The passes
are then linked only by tracks on the object's own surface, alternatives are compared, and the join is
checked by something the joint solve did not produce: pass 2's outlines and depth must not cut into
what pass 1 measured as solid, and the reverse. If the join is refused, the valid single-pass model is
delivered and the join is reported as failed. Pass 1 is finalised while the user flips and records
pass 2; a joint adjustment that moves pass 1 costs that work again, and the budget says so.

### 5.5 Dense stereo

Today: COLMAP PatchMatch on 80 to 120 crops, 292 to 450 s, and it helps on every truth case
(F@1 +0.05 to +0.35 over the outline shape; Measured, RECONSTRUCTION.md). On the phone the same job
would take hours. At the 1/28 allocation, 110 s of phone GPU are 3.9 s of the 5080: the stage needs 74
to 115 times less GPU work at equal quality.

Where that could come from:

- **Start at the hull.** Stereo may only carve, so each depth can start at the hull and search inward.
  The hull is an outer bound only as far as masks and poses are right, and today's hull is tolerant,
  not strict: how narrow the search may be without losing pockets, holes and thin parts is a measured
  question (D), not an assumption.
- **Only object pixels**, and only textured ones can pass.
- **Fewer reference views.** 30 to 48 instead of 80 to 120. Whether that loses surface is the cheapest
  test in the plan (D0: decimate saved depth maps and rerun today's fusion). An earlier PC trial kept
  88 % of the consistent pixels with 8 instead of 12 source views.
- **Parallel propagation.** Checkerboard (ACMH-style) PatchMatch is reported 3 to 6 times faster than
  COLMAP's sweeps as a whole method (Reported, R4); the gain on our crops is unmeasured.
- **Probe the gate first, with care.** The 0.7 mm gate runs today after all stereo is computed, and
  the real standing ducks fail it: the whole stage is thrown away. A probe of 6 to 8 views could spare
  that. It must not weaken two things: the gate needs 200 distinct points from views spread over the
  scan, and the pose alarm is judged from stereo even when the depth is refused. So the probe has
  three outcomes (continue, skip, inconclusive and expand), the skip path still runs the alarm, and D0
  replays saved runs to show that no accept, refuse or alarm verdict changes.

The 110 s buy 2.3 to 3.7 s per reference view for 48 to 30 views, everything included. The research
estimate is 1 to 3 s per view for the matching alone (1600 x 1200, 40 % object pixels, 5 source views,
4 iterations) plus a geometric pass. The estimate straddles the allocation; nothing narrower can be
said before D and X.

Two candidates, decided by experiment D on the PC on the same poses and masks:

- **D-A, hull-seeded checkerboard PatchMatch in Metal** (conservative; both partners and R4 describe
  variants of it).
- **D-B, surface-centric sweep** (Fable's challenger): search inward along the hull normal per surface
  element for the offset where three views agree, then rasterise into depth maps so today's fusion and
  guards are reused. About 20 times fewer image samples on paper. Its risk: one inferred surface drawn
  into three maps is one hypothesis, not three agreeing measurements, so each patch must carry
  independent support from the images.

Dense work during a single-pass capture is off by default (heat, and a later pose correction
invalidates it). If the stereo stage misses its budget in Phase 2, an A/B of small opportunistic
tiles on stable arcs is the next thing to try. Gaussian splats and neural surfaces are not in the
7-minute path: the accurate ones take 36 to 48 minutes on a desktop GPU, the fast ones are less
accurate, and their surface is modelled, not measured (R4).

### 5.6 Segmentation

EdgeTAM is the fastest video tracker with a published iPhone figure (16 fps on an iPhone 15 Pro Max
by its authors; the smallest SAM 2 about 1 fps there; Reported). On a replay of the real Build16
recording its masks agree with the PC's at a median IoU of 0.972, p10 0.944, over 312 frames
(Measured, CAPTURE-SETUP-AND-COVERAGE.md; a PyTorch replay of one recording, and that recording
needed an instance box besides the tap).

Agreement on one recording is not identity. The dangerous failures are the hand or a look-alike in
the focus label: the suites' wrong models came from labels (`same_depth_distractor`, and the first
multi-tap design that delivered a moved object twice). Identity is decided by the tracker logic around
the model (colour model, hand rules, seed handling, a separately tracked hand), and the app's port
tracks one object today. Experiment S therefore runs EdgeTAM in its shipping format with real Vision
output and the real seed rules through the generality suite before anything depends on it.

### 5.7 The generative shape prior

Today's prior (Hunyuan3D-Omni, 14.7 GB of weights, 8.6 GB VRAM) does not fit the phone as it is. Its
measured value in "intersect" mode is small on full turns (F@1 0.765 to 0.770) and real on partial
turns (0.446 to 0.470; worst-decile error 10.9 to 4.95 mm): it removes outline junk where few views
bounded the hull, and still leaves 27 % of the junk beyond 5 mm. The user chose it by eye, so this
plan does not drop it silently. Two separate questions:

**On the same frozen partial recordings (experiment G):**

1. prior off;
2. weakly bounded outline surface gets its own support class, and is cut only where another view
   shows free space there (low coverage alone does not justify a cut: a thin true pin and a spurious
   rod look alike);
3. a small generative model in intersect mode (Hunyuan3D-2mini-Turbo: image-only, 20 to 60 s
   extrapolated, and it competes for the same memory), only if 1 and 2 lose;
4. Omni intersect, the control.

Judged on the suites (partial-turn p90, junk beyond 5 mm, no lost observed feature) and in the user's
fixed renders.

**In capture (Phase 3):** whether live guidance prevents the partial turn in the first place. That is
a comparison of guided against unguided scans, and it cannot repair a recording already made.

### 5.8 Per scan kind

| | In hand | Standing (+ flip) | Small detailed | Scene |
|---|---|---|---|---|
| Capture | 60 to 80 s, phone nearly still | 50 to 60 s per pass, 15 to 20 s flip | 2 orientations of 35 to 40 s with 15 to 20 s between, or in hand | a walk of up to about 3 min |
| Camera | main, 4032 video | main, 4032 video | main at minimum focus, native-resolution crops | ARKit world tracking, or AVFoundation as today (experiment N) |
| Poses | object pixels, skeleton and fill | scene + object, gyro-guided pairs; passes solved separately, then joined | as standing, per orientation, joined on object pixels | ARKit poses as the start, corrected on keyframes and at loop closure |
| Shape | hull + hull-seeded stereo | same; the underside stays open unless a flip pass measures it | same with the Small settings (0.1 mm minimum voxel); stereo weighted by measured sharpness | LiDAR depth fused into 1 cm blocks while walking; far depth only in range bands that agree with triangulated points; blocks rebuilt from stored depth after pose correction; people excluded from features, depth and colour |
| During capture | masks, features, tracking, coverage | same; pass 1 finalised during pass 2 | same | everything except the final correction and re-fusion |
| Bar today | 0.39 / 1.60 mm, F@1 0.767 (`fixture_b`) | 0.17 / 1.62 mm, F@1 0.797 (`camera_orbit`); no correct real-pipeline flip join exists | 0.25 / 0.61 mm accuracy, 3.11 mm completeness p90 (synthetic, 942 s) | 9.0 / 20.9 mm, 32 % of the room within 3 cm, scale +2.0 % (synthetic room) |

The other modes, which reuse this machinery and come last:

| Mode | Bar today (synthetic) | Phone approach | Test before it is promised |
|---|---|---|---|
| Large | 5.19 mm median; 1 to 2 mm target not met | standing route, cut-off outlines, coarser voxels | a real chair or bike, including one that is moved mid-scan (must be refused or handled) |
| Part lasso | tap + lasso 1.43 / 2.16 mm, back 2 %; lasso alone refused | standing route + lasso cone | lasso transfer, visible back side |
| Surface | steps to about 0.2 mm, cover 94 to 96 % | plane-anchored depth, no hull | a relief rectangle |
| Multi-tap rigid pair | 0.20 to 0.25 mm median; the redesign refuses some valid pairs | as today | a rigid pair kept with its spacing; a non-rigid pair refused |

Notes:

- **Small objects are limited by optics.** At 20 cm with the main camera's f/1.78 lens, a slab of
  about 7.6 mm is sharp to one pixel at 12 MP, about 15 mm to two pixels (Estimated, R2). Compute is
  cheap here (a 40 mm object is about 550 px wide). The plan builds in a focus policy (lock on the
  surface facing the camera, weight stereo by local sharpness) and runs the capture test that
  SCAN-MODES.md already requires (experiment O) before promising anything. Three orientations take 135
  to 160 s of capture and do not fit 7 minutes with a reserve; two do.
- **Scene means what can be walked in about three minutes.** At 6 selected depth keyframes per second
  a 180 s walk holds about 1,080 of them; rebuilding all of them after a late loop correction in the
  60 s allocated needs 18 per second (Estimated). Today's 300 s scan limit leaves 120 s to finish and
  is not promised at 7 minutes. A longer walk can still be scanned; its processing ends later.
- **A plane under a standing object is the table, not the object's underside.** The underside closes
  only where a flip pass measured it.

### 5.9 Frameworks, code and the result

| Layer | Choice |
|---|---|
| App, capture, UI, results | Swift; AVFoundation as today; ARKit only for Scene unless N says otherwise |
| Networks | Core ML: EdgeTAM, ALIKED, LightGlue in single precision on the GPU with fixed keypoint counts (half precision gave 91 % match agreement here; experiment H decides whether that matters). Core AI on iOS 27 only if it measures faster |
| Detectors | Vision: hand pose, person masks |
| Geometry | C++17: Eigen, Ceres with Accelerate's sparse solvers, PoseLib; our own deterministic track builder and solver. COLMAP on the CPU as a reference solver on the Mac and, if its build recipe carries over, on the phone |
| GPU kernels | Metal compute: hull vote, stereo, fusion, visibility, colour. Each has a CPU reference in C++ and golden-vector tests taken from today's analytic unit tests |
| Mesh and export | C++ marching cubes; GLB and PLY carry the support class per vertex; STL in millimetres with the report beside it (STL has no vertex attributes); every export is read back before the scan counts as finished |
| Not used | on-device training, MLX in the core path, Object Capture as a component, any gated weight |

App changes the plan needs regardless: the increased-memory-limit entitlement, bundled models,
auto-lock off during a scan, a result viewer whose support overlay is checked against the reloaded
mesh with networking off, replay mode, per-stage timing and thermal logging, resume after an
interruption, and a storage check before Record (4032 video at about 91 Mbit/s is about 1.5 GB for
135 s before depth, crops and checkpoints).

### 5.10 Budgets

Time, in seconds (Allocation; the last column gives the partners' own round-1 estimates):

| Scan | Capture | Drain live queue | Poses | Scale, hull | Stereo or re-fusion | Fusion, gates | Mesh, colour, export, reopen | Reserve | Total | Partners, after capture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| In hand | 80 | 10 | 105 | 15 | 110 | 20 | 20 | 60 | 420 | Astra 260; Fable 235 to 330 |
| Standing, one pass | 60 | 10 | 70 | 15 | 110 | 20 | 20 | 115 | 420 | Astra 210; Fable 250 to 330 |
| Standing + flip | 130 | 10 | 80 | 20 | 105 | 25 | 20 | 30 | 420 | Astra 258; Fable 260 to 320 |
| Small, 2 orientations | 100 | 10 | 85 | 20 | 100 | 20 | 20 | 65 | 420 | Astra 265 (one or two passes); Fable 200 to 280 |
| Scene, room loop | 180 | 10 | 40 | 30 | 60 | 15 | 25 | 60 | 420 | Astra 165; Fable 90 to 180 |

The flip row counts on pass 1's work overlapping the flip and pass 2 and still keeps only 30 s. It is
expected to need the fallback ladder (section 9).

Memory (Allocation): 3 GB peak, 4.5 GB hard limit, against a reported ceiling near 6 GB. The PC's
26.8 GB is the process-tree peak of one 100-view run; which stage peaks was not recorded. The phone
design keeps crops on disk, holds one reference view in flight and uses narrow-band volumes; the
partners estimate 2.0 to 2.6 GB (Fable) and allocate up to 3.2 GB (Astra). Probe X measures peak
footprint per stage, including the flip's overlap.

## 6. Proving "on par or better"

**Freeze first.** Pin the PC commit, weights, settings and scorer, and write down for every suite case
what the right outcome is (deliver, refuse, and for what kind of reason). Because a fresh pose solve
is a draw from a chaotic process, the baseline is a distribution: five fresh solves per truth case,
with median and worst, kept apart from cached reruns.

**Three comparisons, three questions.**

- *Same recording* (estimator against estimator): the PC pipeline and the candidate on identical
  frames, one stage swapped at a time, then end to end.
- *Guided against unguided capture* (does guidance help): alternating scans of the same objects by the
  same person under the same 420 s clock, each recording processed by both pipelines, every attempt
  counted.
- *Device*: time, heat and memory on live scans, cold and warm.

**Gates** (margins are provisional and are frozen before the first candidate is scored):

| Gate | Rule |
|---|---|
| Non-inferior | Per case: errors no larger than the baseline median plus a margin (0.03 mm surface median, 10 % on ADD and p90), F-scores no smaller than the baseline minus 0.02; candidate worst run no worse than the baseline's worst. Both directions (model to truth and truth to model), absolute scale before any fitted rescaling |
| Critical features | Per case, the named features (holes, tabs, thin parts, recesses) are recovered. A global F-score cannot see a lost tab |
| Dispositions | Every case that must be delivered is delivered; every case that must be refused is refused for the same kind of reason; no case known to produce a wrong model is accepted, including ones the PC accepts today. Ambiguity, timeout, tool failure and refusal are counted separately; a refusal on a scan the PC delivers is a lost delivery |
| Support honesty | Support classes are audited on a fixed surface against the source views; the measured share may not rise without measured accuracy to match, and may not rise by cutting other surface |
| Immediate fail | A newly invented region, a lost critical feature, a wrong unit or support label |
| Device | Ten consecutive replays inside 420 s with peak memory under 4.5 GB and thermal state never above "serious", then the third live scan in a row. These are engineering screens: ten of ten only bounds the on-time rate above 74 % at 95 % confidence, and 59 scans without a miss are needed to claim 95 %. Zero wrong models in 20 scans bounds the wrong-model rate below 14 %. The plan reports counts and bounds, not rates |

**Per kind**: the truth suites before the port; after it, the printed CAD objects scanned on the phone
and scored for both pipelines; for scenes a real room with 8 to 10 tape-measured distances that
nothing else used, plus seam and doubled-wall checks, because a small seam can hide drift.

**The missing piece is real truth.** Every real result today is judged by eye or against another phone
scan. Until the printed benchmark is scanned and scored on the PC, "on par" on real objects cannot be
shown for any pipeline. Two limits of that benchmark: a print is not its CAD file, so a handful of
caliper dimensions per print set the real margin, and where the truth cannot resolve the margin the
result is reported as inconclusive. And the five prints are 60 to 128 mm, so none of them is a Small
object: that mode needs its own measured part (experiment O).

## 7. Phase 0: the experiments that decide

These run before the port. PC = Windows PC, agents can run it unattended; the PC has one GPU, so
experiments whose timing matters run one at a time. X, O and N need a minimal probe build on the
phone.

| ID | Question | Method | Fails if | Where, effort |
|---|---|---|---|---|
| **P0** | Does a small anchor graph keep the evidence that ties two grips together? | On saved exhaustive match databases (duck, toy, `fixture_b`, regrip cases): pick 32 / 40 / 48 anchors and fill candidates from what the phone would know, with the live track assumed broken at each regrip; reveal only those pairs' verified matches; count independent, spread-out tracks across each regrip | No in-budget arm bridges every regrip of a case the PC delivers repeatably, or a wrong half-turn is accepted | PC, CPU only, day 1 |
| **D0** | Do 30 to 48 reference views lose surface? Does a probe change any verdict? | Decimate saved depth-map sets to 30 / 36 / 48 by angle and visibility and rerun today's fusion, gate and alarm; replay 6- and 8-view probes against the full-scan verdicts, including borderline and alarm cases | Outside the margins or a lost fine feature at 48 views; any changed accept, refuse or alarm verdict | PC, CPU only, days 1 to 2 |
| B0 | What is the baseline, as a distribution? | Freeze; case dispositions; five fresh solves per case; cold end-to-end time; per-stage memory | (measurement) | PC, 3 to 4 days of mostly unattended GPU time |
| B1 | How good is today's pipeline on real objects? | The five PETG prints: in hand, standing, flip (15 scans), a few caliper dimensions each, scored per feature | (measurement) | **User**, 1 to 2 hours; PC scores |
| P | Do in-hand poses hold with few pairs and a repeatable solver? | Arms A, B, C of 5.4 and COLMAP's global mapper through the deterministic solver, on re-extracted crop features, against the baseline distribution; whole arcs and asymmetric features withheld; 90 and 180 degree alternatives injected | No arm is non-inferior on poses and on the final model at 3,000 calls or fewer; an injected alternative is accepted | PC, 3 to 5 days |
| D | Does dense stereo fit about 110 phone-seconds at parity? | Sweep today's stage down (views, sources, iterations, object pixels, search range); ACMH; prototypes of D-A and D-B in `scripts/lab.py` on the same poses and masks; score F@1 and named fine features against GPU time, `camera_orbit` included | No arm within the margins whose GPU time, scaled by the rate X measures, fits 110 s | PC, 1 week |
| S | Does EdgeTAM keep identities? | EdgeTAM in shipping format, real Vision output and seed rules, in the PC tracker; generality suite; hand and look-alike confusion, recovery after re-entry, thin parts | An accepted look-alike or hand in the focus label, a lost disconnected selection, or fewer deliveries on required cases | PC + Mac, 3 to 4 days |
| G | What replaces the prior on stored partial scans? | The four arms of 5.7 on frozen partial recordings and a real thin rod; suites and the user's fixed renders | (ranks the arms; "prior off" passes if nothing measured or visible is lost) | PC, 1 to 2 days + **user's eye** |
| H | Does half precision or conversion change the result? | Half- and single-precision ALIKED and LightGlue through the deterministic solver to final geometry; then the Core ML conversions on the Mac, with latency per pair | Poses or final geometry outside the margins | PC 1 day, Mac 3 to 4 days |
| X | What does the phone really deliver? | Signed release build, camera running at 4032: capture alone, capture with the front end, and a 7-minute full load three times in a row. Logs: a Metal sample-and-correlate kernel's rate against the 5080, EdgeTAM / ALIKED / LightGlue latency, writer drops, queue age at Record-stop, peak memory, thermal state, per-frame intrinsics on one standing and one in-hand take, 24 and 48 MP still cadence, an Object Capture run on the prints | Kernel rate below 1/35 of the 5080; writer drops with the front end on; more than 15 s of backlog at Record-stop; under 5 GB usable; thermal state "critical" | **Phone + Mac**, 3 to 4 days |
| O | What can the optics resolve on a small part? | An object under 40 mm with caliper-measured dimensions and a relief tile, in hand and standing, at 15 / 20 / 25 cm; locked 12 MP video against paused 24 and 48 MP stills; full-quality reconstruction on the PC | The best desktop reconstruction misses today's Normal-mode result; that would rule out the capture protocol, not the phone | **Phone** + PC, 2 to 3 days |
| F | Can two passes be joined at all? | 5.4's flip design on the PC with real pipeline poses, against a synthetic two-pass truth | No correct asymmetric join with a bounded seam and a gain on the underside, or a symmetric, low-overlap or different-object pair is accepted | PC, 3 to 4 days |
| N | Which pose source for scenes, and does ARKit help a standing object? | A measured room loop with ARKit and with today's capture; one small static object in alternating orbits; a 300 s outdoor loop to find the envelope. Tape distances, seam, doubled walls, people ghosts | (chooses the scene capture stack and states the supported range) | **Phone** + PC, 3 days |

Order: P0 and D0 first, on saved data, without the GPU. Then B0 on the PC while X runs on the phone.
Then P, D, S, G, H, F in turn; B1, O and N whenever the user has time.

**Gate G0** (end of Phase 0), per scan kind: the PC lab profile is non-inferior on both suites, and its
predicted Record-to-viewer time, from the rates measured in X, is at most 380 s. G0 is provisional: a
prediction is not a device result, and only Phase 2 and 3 close it. A kind that fails enters the
fallback ladder (section 9) now, not at the end.

## 8. Roadmap

Effort is weeks of focused agent-led work with one human tester; calendar time will be longer. The two
partners' independent totals were 14 to 26 and 16 to 21 weeks. All durations are allocations.

| Phase | Work | Gate | Effort |
|---|---|---|---|
| **0. Decide** | Section 7 | G0 per scan kind, provisional | 2 to 3 weeks |
| **1A. Portable core on the Mac** | Deterministic solver, Core ML models, Metal kernels for hull, stereo, fusion; command-line tool on recordings; golden-vector tests | G1: Mac results equal the lab profile within the margins on both suites | 4 to 5 weeks |
| **1B. App shell and two thin slices on the phone** (parallel to 1A) | Entitlement, bundled models, checkpoints, thermal handling, result viewer, export, replay mode. Slice 1: a room scan from Record to offline viewer. Slice 2: a standing object with real masks, features and a few stereo tiles sharing the phone with the recorder | G1B: a measured room finished inside 420 s; the object slice records without drops; peak memory and heat logged. First end-to-end times on the device | 3 to 4 weeks |
| **2. Object core on the phone, replay** | iOS build of the core; replays of stored recordings at capture rate | G2: ten replays inside 420 s, under 4.5 GB, output equal to the Mac's | 3 to 4 weeks |
| **3. Live in hand and standing** | Streaming front end, guidance, early refusal. Experiment L: replay prefixes of real scans through the live tracker, freeze each stop / continue / refuse decision, compare with the full scan (premature stops, false early refusals, missed regrips). Guided against unguided scans | G3: printed objects paired with the PC, non-inferior per feature, no wrong model in 20 scans; guidance decisions validated by L before "scan until covered" replaces the user's Stop | 3 to 4 weeks |
| **4. Flip, Small, Large, Part, Surface, longer scenes** | Multi-pass join; small-object focus policy; open-surface modes; loop correction at length | The per-kind gates of section 6 and the tests of 5.8 | 4 to 6 weeks |
| **5. Beyond parity** | Section 11 | Each item must beat the suite to be adopted | open |

Order of risk retired: poses, stereo, the phone factor, masks, integration. Phase 1B exists so that
integration problems (memory, heat, the viewer, checkpoints, the recorder sharing the chip) surface
early, while the hard solver is still on the Mac.

## 9. Fallback ladder

When a scan kind cannot reach par in 7 minutes, take the first rung that passes the gates and say in
the report which rung ran.

1. **Give processing the capture's slack.** A scan that reaches coverage in 45 s leaves 30 s more.
2. **Trim measured redundancy only** (stereo references, keyframes), each step validated non-inferior.
3. **Par quality, more time**: a 9 to 10 minute tier with the same output. A missed time target is
   better than a missed quality target.
4. **Two-stage result**: a labelled preview at 7 minutes with honest support classes, the full model
   when the remaining work finishes in the foreground.
5. **Finish elsewhere**: the same recording on the Mac core or the PC pipeline.

Never: a silently weaker model, a relaxed gate reported as a pass, or a new timer after a flip.
Expected to need the ladder: flip passes and three-orientation Small scans (rung 3), in-hand if
experiment P forces a large pair count, scene walks beyond three minutes.

## 10. Risks

| # | Risk | Why it matters | Resolved by |
|---|---|---|---|
| 1 | A small pair set loses the link across a regrip, and the solver repeats the wrong answer | Largest error, and the mode no product offers | P0, P |
| 2 | Stereo at parity does not fit about 110 s | Needs 74 to 115 times less GPU work; estimates straddle the budget | D0, D, X |
| 3 | The phone is slower, hotter or tighter on memory than reported | Every budget scales with it; nobody has measured capture plus four minutes of full load | X |
| 4 | The live front end cannot keep up, or disturbs the recorder | 4032 capture has run once, alone, on the older phone | X, 1B |
| 5 | EdgeTAM lets the hand or a look-alike into the focus label | The suites' wrong models came from labels | S |
| 6 | Removing the prior brings back partial-turn junk | The user chose it by eye | G |
| 7 | Small-object optics | Millimetres of depth of field at 20 cm; no physical Small result exists | O |
| 8 | Flip and scene loops close wrongly and silently | No correct real-pipeline flip join exists on the PC; ordinary bundle adjustment made ARKit's room-scale poses worse in one paper (Reported) | F, N |
| 9 | Guidance gives wrong advice: a premature stop, a false refusal | It replaces the user's judgement of when the scan is done | L |
| 10 | A gate is passed by leaving surface out or refusing fast | Parity on paper, worse scans in the hand | Section 6: dispositions, both directions, critical features |
| 11 | Platform friction | LightGlue conversion, Core ML memory accounting under iOS 27, foreground-only GPU, unverified reports of Object Capture failing on the 17 Pro | H, X |
| 12 | No physical truth | Parity on real objects is unprovable without it | B1, O |

## 11. Beyond parity

Ideas an on-device pipeline has and the PC pipeline lacks. Each is an experiment that has to earn
adoption on the suites, as every earlier change had to.

**Bets in the main plan:** guidance that knows the solve; refusal in seconds; a deterministic solver
(which would improve the PC pipeline at once); native-resolution object crops. On the synthetic
fixture, processing a 4032 recording at full size took the p90 error from 18.2 mm (1920 recording)
and 10.0 mm (same 4032 recording at 1920 budgets) to 4.9 mm, with features and stereo crops both
changed, one render per arm, 49.8 GB on the PC. How much of that the crops alone give is not isolated.

**Cheap experiments worth running early:**

- **Per-frame intrinsics and the stabiliser.** The sensor-shift stabiliser moves the principal point.
  While the phone walks round a standing object the stabiliser works; in hand the phone is nearly
  still. On the standing duck, stereo points lie twice as far from the model built from them as on the
  in-hand duck (0.32 against 0.17 mm, Measured; the cause was not separated), and on current code
  stereo is refused for both real standing recordings. The pose solve holds one fixed camera matrix. If the logged principal point moves by
  pixels on a standing take, a per-frame principal point with a strong prior is a direct test of one
  possible cause, and it would improve the PC pipeline too. Part of probe X; scored at held-out
  depths so the extra freedom cannot hide error.
- **TrueDepth as measured depth for texture-poor surface.** LiDAR was rejected for geometry: on the
  real ducks it lies about 5 mm from the solve's points (Measured). The front structured-light sensor
  is a different instrument with sub-millimetre figures reported at close range on older phones
  ([arXiv 2201.10865](https://arxiv.org/abs/2201.10865), Reported), and with the front camera the user
  can see the screen while turning an object in front of a propped phone. The app already has an
  experimental front capture source. Run the test that disqualified LiDAR. Stereo fills 11 to 26 % of
  the object's pixels on real low-texture objects; a depth sensor below about 0.5 mm, with its own
  support class, could measure part of the rest.
- **A second scale witness for standing scans**: scale from background features with paired depth in
  the same solve, compared with the object-only estimate against caliper lengths. No marker, no second
  lens.
- **Object Capture as a labelled baseline** for standing objects (part of probe X).
- **Torch for dark standing scans**, tested on a matte and a glossy print first.

**Later:** photometric mesh refinement; shading-based relief only as a separate appearance output
unless independent geometry confirms it; a short surface-constrained splat as a separately labelled
refinement; learned stereo for low-texture regions; the 4x telephoto for stationary small objects, if
its minimum focus allows.

**Not now:** 48 MP stills as the main capture (cadence unmeasured, diffraction-limited; O tests it
once), flash photometric stereo (does not fit the budget), ultra-wide macro (no LiDAR pairing; only if
O shows the main camera loses real detail).

## 12. The partners: where they disagreed, and what their challenge changed

| Question | Astra | Fable | Chosen |
|---|---|---|---|
| In-hand pairs | About 40 anchors all-pairs plus about 400, the rest attached by PnP | About 25 % of all pairs by provisional geometry and retrieval | Skeleton and fill; all three are arms of experiment P |
| ARKit for standing objects | Compare as an arm | No: camera ownership, no 4032 video | AVFoundation by default; one matched comparison in N |
| Stills and macro for Small | Test before porting anything | Not now | One optics test (O) decides; video stays the default |
| The prior | Replace with observation-backed carving; must recover the partial-turn result | Off; guidance replaces it | Experiment G on stored scans, guidance judged separately in capture |
| First device milestone | A room and a stationary object end to end, early | Mac core first, phone in replay | Both, as parallel tracks 1A and 1B |
| Dense during capture | Test it opportunistically | No, except multi-pass | Off by default; an A/B only if the stereo budget is missed |

What the challenge round corrected in this plan:

- The standing verdict rested on "the bar is an outline shape". On the synthetic orbit stereo nearly
  doubles F@1, so standing parity needs dense stereo too.
- Small was "yes at today's bar"; the bar is one synthetic case that trades completeness for accuracy,
  and the benchmark prints are all larger than a Small object. Now "unproven".
- Flip was "tight"; the geometry is unproven before timing is a question.
- Scene was one row; indoor loop and everything else are now separate, and the 4 mm figure belonged
  to the older table-top background route.
- A repeatable solver was presented as the cure for wrong poses. It makes results comparable; it does
  not make a wrong regrip right. P0 was added as the first test.
- The stereo probe would have skipped the pose alarm; it keeps it now, and D0 was added.
- The live front end had no time after capture; it has 10 s and a measured backlog now.
- The gates allowed a known wrong model to be repeated and could be passed by omission; section 6 was
  rewritten around per-case dispositions, both error directions and critical features.
- "No iOS port of COLMAP" was wrong (Cross3DGS runs it on the CPU).
- Several arithmetic slips: pair counts, the GPU-seconds headline, capture ranges, a budget that
  summed to 422 s.

## 13. Decisions needed from the user

1. Is the 7 minutes Record-to-finished (assumed here), or processing after capture?
2. Is an iPhone 17 Pro Max available for testing now? Until it is, time and memory gates cannot close.
3. The print scans (B1): five objects, in hand, standing and flipped, plus a few caliper dimensions
   per print. Nothing real can be called "on par" without them.
4. A small test object (under 40 mm, dimensions measured) for the Small mode.
5. The prior: is it acceptable to leave it off the phone if experiment G shows no loss in the suites
   and in the fixed renders?
6. Scene: is "one room, walked in about three minutes, finished at 7" the right meaning, with facades
   and longer walks finishing later?
7. Start Phase 0? P0 and D0 need nothing from the user and take a day or two.
