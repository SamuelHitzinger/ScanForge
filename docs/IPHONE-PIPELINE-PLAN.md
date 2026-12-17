# ScanForge on the iPhone: plan for an on-device pipeline, finished 6 minutes after recording

Status: **plan, 2026-12-10, revised after a challenge round by two planning partners and, on
2026-12-11, with the user's answers (section 13). Nothing of the pipeline has been built. The first
two checks on saved PC data ran on 2026-12-11 (section 7.1), and a test app measured the memory limit
and the stereo rate on the user's iPhone 16 Pro Max on 2026-12-12 (section 7.2); a second partner
round the same day corrected budgets (section 12); on 2026-12-13 the same app timed the matcher and
the mask tracker on the phone (section 7.3), and the converted matcher was checked against the PC's
matches on a Mac and then on the phone itself (section 7.4).** It answers
one request: turn the whole repo and process into a pipeline that runs on the iPhone and is as good as
or better than today's PC pipeline for small detailed objects, stationary scans, in-hand scans and
scene scans. The request named an iPhone 17 Pro Max and 7 minutes from start to finish. The user has
since set the target: the iPhone 16 Pro Max first, and the model finished 6 minutes after the
recording ends, with the recording time free for any amount of work.

How to read the numbers:

- **Measured**: measured in this project on the PC (the doc or data file is named).
- **Reported**: from a third-party source found by the research reports (paper, review, Apple forum).
- **Estimated**: arithmetic on the two above.
- **Allocation**: a time, memory or rate this plan sets as a target. It is a decision, not evidence.

No ScanForge v2 stage has been timed on the target phone. Every phone figure below is Reported,
Estimated or an Allocation until the device probes of section 7 replace it. Four have been
replaced: the per-app memory limit without the entitlement and the rate of the stereo inner loop
(7.2), and the time of one matcher call and of one tracked mask frame (7.3). The matcher's matches
on the phone were then compared with the PC's on real pairs (7.4): on the GPU they are as close as
on a Mac, on the Neural Engine they fall below the line set for them. The tracker's masks are right
only with its propagator on the GPU, and no such setting has held the planned 5 masks per second for
a minute (7.3).

Inputs, all in `%USERPROFILE%/ScanForgeServer/data/experiments/iphone-plan-20261210/`:
`research/C1` (PC pipeline inventory), `C2` (iOS app inventory), `R1` (iPhone platform), `R2` (on-device
products), `R3` (models on mobile), `R4` (dense reconstruction); two independent partner designs and
their two challenges of this plan in `partners/` (GPT-6.2 Astra, Claude Fable 5.2). Gemini 4 Neon was
asked too and could not run (quota).

## 1. The target, and what this plan assumes

| Question | Assumption used here |
|---|---|
| What is the clock? | 360 s from the end of the recording to a finished model that is saved on the phone and reopened from disk in an in-app viewer. The recording itself is not counted, and any amount of work may run during it (user, 2026-12-11). |
| Where does it run? | Entirely on the phone, no PC, no network, app in the foreground (section 3 says why foreground). |
| Which phone? | iPhone 16 Pro Max first (A18 Pro, 8 GB): it is the phone in hand, and the plan is tuned for it (user, 2026-12-11). The 17 Pro Max (A19 Pro, 12 GB) is faster and has more memory; what fits the 16 fits it. |
| What is "on par or better"? | Per scan kind, against the frozen PC pipeline: first on the same recordings, then on live scans paired with a PC run of the same recording (section 6). A good room cannot offset a worse small object. |
| Which rules stay? | Output is what was measured; support classes on every vertex; stereo may only carve; unobserved surface is cut, not invented; a refusal with a reason is fine and a wrong model is not; ungated weights only; no boards or markers. |

Against the first draft (7 minutes including capture, on a 17 Pro Max) this gives slightly more
processing time on a phone with about two thirds of the GPU, so the budgets after recording are
tighter by about a third. What offsets it: recording time is free, so a capture can run longer and
carry more of the work, and a long walk costs nothing. The verdicts below did not move.

## 2. Verdict

A straight port cannot work. A redesigned pipeline is plausible for a scene walk, possible but not
shown for standing and in-hand objects, and unproven for flip, small and large objects. For several of
those, the PC pipeline itself has no result yet to be on par with. No scan kind has a measured time on
the phone. Two screens on saved PC data (P0 and D0 in section 7) ran on 2026-12-11 and did not reject
the in-hand design (section 7.1): about 5 % of today's image pairs carried the poses when the pairs
were chosen with knowledge of each view's direction, failed on the real duck when chosen by time
alone, and held again at 6 to 8 % of the pairs when chosen from match counts with no poses; stereo
kept its accuracy at 48 reference views and lost measured surface below that.

| Scan kind | Can it reach par 6 minutes after recording? | What decides it |
|---|---|---|
| Scene: indoor walk | Plausible | Today's bar is modest: 1 cm blocks; the synthetic room scored 9.0 / 20.9 mm with 32 % of the room within 3 cm; no real room was scored. The phone fuses depth while walking, and the walk is free time. Open: drift, the correction at loop closure, how fast stored depth can be fused again, and how to show parity at all (section 6). |
| Scene: facade, street, people in view | Unverified | Time is no longer the limit. Quality is: the PC result stops at 2 m range and one synthetic passer-by. |
| Standing object, one pass | Possible, not shown | It looks like the easy case and is not proven to be. The PC's standing default since 2026-12-10 (every pair under 45 degrees of gyro viewing direction) needs about 3 times fewer pairs at unchanged accuracy; the phone needs about 10 times fewer, which is also the open goal on the PC, and an earlier, tighter rule failed the suite by size. The standing route once trusted wrong poses and delivered a model (synthetic flip pass). Parity needs dense stereo: on the synthetic orbit the outline shape alone scores F@1 0.446, with stereo 0.793. The two real standing recordings are dark; their stereo is refused and their model today is outline shape plus prior. |
| In-hand object | Possible, not shown | Whether a small set of matched pairs keeps the evidence that ties two grips together (P0, P), whether dense stereo fits about 120 s (D0, D), whether a phone-sized tracker keeps the object's identity (S), and three latencies nobody has measured (5.10). |
| Standing object with a flip pass | Unproven; a longer scan | The PC has never produced a correct join from real pipeline output. Two passes cost about twice one pass: about 9 minutes of processing in all (5.10), which the user accepted (2026-12-11). |
| Small detailed object | Unknown until its capture test (O) | Today's bar is one synthetic case at 11 cm, closer than the lens focuses, without defocus; there the Small settings improved accuracy (0.35 / 0.80 to 0.25 / 0.61 mm) and worsened completeness (p90 1.08 to 3.11 mm). Limits: depth of field, scale from LiDAR at close range, and the join of several orientations. Compute is not the limit. The first test object is the printed benchy (user, 2026-12-11). |
| Large object | Unproven | Synthetic: 5.19 mm median against a 1 to 2 mm target. Today's bar is itself not met. |
| Part lasso | Qualified | Tap and lasso delivered (1.43 / 2.16 mm, 2 % of the part's back); lasso alone is refused today. |
| Surface patch | Plausible on its own path | Synthetic steps of 10 and 4 mm measured to about 0.2 mm on the plane-anchored depth route; no stereo involved. |

Three facts frame all of it:

1. **Nobody ships this.** The research found no app that builds a small-object model on the phone
   with an independently measured accuracy. Apple Object Capture on iPhone runs only at its `reduced`
   detail level, has no in-hand mode and accepts no poses from the app (Reported, R2).
2. **The 17 Pro Max has roughly 1/15 to 1/35 of the RTX 5080's sustained GPU throughput and about
   6 GB of memory for one app; the 16 Pro Max has about two thirds of that GPU and 8 GB in all**
   (Estimated from benchmarks and one developer report, R1). Six minutes of the 16 Pro Max's GPU are
   worth roughly 7 to 16 s of the 5080. Today's pipeline takes 20 to 30 minutes of mixed CPU, GPU and
   disk work and 26.8 GB of memory. The dense stereo stage alone would need about 100 to 150 times
   less GPU work (section 5.5).
3. **Poses and masks are the two largest known errors, and poses are also a large cost.** On the
   synthetic full turn, true poses take the median surface error from 0.46 to 0.11 mm; true masks lift
   F@1 from 0.62 to 0.73, true poses to 0.71, both to 0.87 (Measured, RECONSTRUCTION.md). Matching and
   the solve are 5 to 11 of the 20 to 30 minutes. A fresh solve of the same input is not repeatable:
   one of three `fixture_b` runs came out 130 degrees off, and a fresh solve of the real duck on
   2026-12-10 landed 38 degrees (median) from the good one and was refused. The plan attacks poses
   first and tests the mask model before anything depends on it.

## 3. What the phone gives us

All Reported or Estimated (R1, R3), none measured by us. The research was done for the 17 Pro Max;
the 16 Pro Max figures are scaled from it and are the first thing probe X replaces.

| Resource | Figure | Consequence |
|---|---|---|
| GPU, sustained general compute | 17 Pro Max: 1/15 to 1/35 of the RTX 5080 (estimate from benchmarks; stress tests hold 65 to 72 % of peak after 20 min). 16 Pro Max: about two thirds of that (memory bandwidth 60 against 76 GB/s; 55 to 65 % of peak under stress, no vapour chamber) | Allocation: GPU stages are budgeted at 1/40 of the 5080 |
| Neural networks | Estimates for the 17 Pro Max: EdgeTAM 35 to 60 ms per frame, ALIKED 25 to 50 ms per frame, LightGlue 30 to 80 ms per pair (no published iPhone figure; needs single precision). EdgeTAM's one measurement, 16 fps, is from an iPhone 15 Pro Max, so it holds for the 16. Measured on the 16 Pro Max (7.3): EdgeTAM with right masks 128 to 151 ms per frame for the first 20 s and 222 to 315 ms after that (propagator on the GPU; 62 to 73 ms with it on the Neural Engine, where every tracked mask comes out empty); LightGlue in half precision on the Neural Engine 4.5 / 15.9 / 58.6 ms per pair at 256 / 512 / 1,024 keypoints a side, in single precision on the GPU 37 and 105 ms at 512 and 1,024. ALIKED is not measured | These three latencies decide the in-hand budget (5.10); today's SAM2.1-L does not fit (the smallest SAM 2 runs video at about 1 fps on an iPhone 15 Pro Max) |
| CPU | single thread about equal to the PC in benchmarks; multi-thread about 1/2 (17 Pro Max; the 16 is a little slower) | Bundle adjustment and geometry on the CPU look affordable; no iOS timing exists |
| Memory | 17 Pro Max: about 6 GB per app with the increased-memory-limit entitlement (one developer's report; 12 GB physical). 16 Pro Max: 8 GB physical, per-app limit not researched. GPU memory counts inside it | Allocation: 2.35 GB peak on the 16 Pro Max without the entitlement, from X's first measurement (5.10, 7.2) |
| Background | no GPU in the background on any iPhone | The 6 minutes hold only in the foreground: auto-lock off during a scan, every stage checkpointed |
| Heat | up to 11.5 W in stress tests (17 Pro Max); a second scan starts already warm | Cap GPU duty during capture; test the third scan in a row |
| Camera | main 48 MP 1/1.28" f/1.78, rolling shutter under 3 ms; 48 MP is stills only; LiDAR depth up to 320 x 240 (AVFoundation) or 256 x 192 at up to 60 Hz (ARKit, which also offers 3840 x 2160 video); the sensor-shift stabiliser moves the principal point, and no public off switch for video was found | Object capture moves from today's 1920 x 1440 to 4032 x 3024 video (5.2) |
| Frameworks | Core ML today; iOS 27 adds Core AI as its successor; Ceres builds for iOS with Accelerate's sparse solvers; CPU COLMAP runs on iPhone in one open-source app (Cross3DGS, AGPL); no Core ML port of ALIKED + LightGlue and no Metal PatchMatch was found | The dense kernels are ours to write; COLMAP on the phone can serve as a reference solver |

## 4. Where today's time goes

Measured on the RTX 5080 (C1; `suite-20261210`, `speedup-20261203`):

| Stage | Today on the PC | What the phone does instead | Phone, after recording (Allocation, in-hand, 16 Pro Max) |
|---|---:|---|---:|
| Ingest: decode twice, pick 1,200 + 300 frames | 122 s | Gone. Frames come straight from the camera | 0 |
| Segmentation: SAM2.1-L on 1,200 frames + GroundingDINO | 213 s | EdgeTAM and Apple Vision, while recording | 20 s to drain what the live front end left unfinished |
| Dataset publication | 49 s | Gone as a pass; the recording is still written during capture | 0 |
| Features | 13 to 17 s | While recording | 0 |
| Matching: 27,000 to 45,000 pairs | 250 to 460 s | A small, chosen set of pairs; as much of it as fits while recording | 80 s |
| Incremental mapper + second pass | 75 to 210 s | One deterministic global solve started from tracked poses | 35 s |
| Scale, consensus, hull | 13 to 21 s | Same rules as GPU kernels | 15 s |
| PatchMatch stereo, 80 to 120 views | 292 to 450 s | Stereo that starts at the hull, on object pixels, on 48 or more reference views (7.1) | 120 s |
| Shape prior (Hunyuan3D-Omni, 14.7 GB, 8.6 GB VRAM) | 91 to 121 s | Not on the phone (section 5.7) | 0 |
| Fusion, guards, pose alarm | about 25 s | Same rules | 20 s |
| Mesh, support, colour, export, reopen | 17 to 24 s | Same logic in C++ | 20 s |
| **Total** | **about 1,250 s composite; 20 to 30 min inferred for real 300-view scans** | | **310 s + 50 s reserve = 360 s** |

The PC total is a composite: ingest, segmentation and publication from a real recording (384 s) plus a
cold synthetic reconstruction (869 s). No run has been timed from upload to export on current code.

The three rows after stereo and prior have no basis yet: the phone is allotted about what today's
Python takes on the PC. Whether C++ and Metal versions make up the phone's deficit is unmeasured;
experiment D profiles those stages and probe X times a kernel for each.

The saving has three sources. Work that disappears: decoding, publication, the prior, pairs that
cannot match. Work replaced by a cheaper algorithm that uses what the pipeline already knows: a pose
guess for pair selection, the visual hull for stereo. Work moved into the capture time. How much each
contributes is what Phase 0 measures.

## 5. Architecture

### 5.1 One method, three places to run it

| Runner | What it is | What it proves |
|---|---|---|
| **PC lab profile** | A `phone_profile` switch in today's Python pipeline: the phone's algorithms and budgets, on the RTX 5080 | The replacement algorithms are as good as today's (truth suites, oracle ablation) |
| **Portable core on the Mac** | The code that ships: C++17 + Metal kernels + Core ML models, built for macOS and iOS from one source, as a command-line tool that reads `scanforge-rgbd` recordings | The shipping code reproduces the lab profile |
| **Phone** | The same core in the app: first in replay mode (a stored recording fed at 30 fps as if from the camera), then live | Time, heat and memory; then the live capture loop |

Two properties make "on par" provable for objects:

- **The phone still writes today's recording.** Every object scan can be sent to the PC pipeline, so
  parity is a paired comparison on the same frames. "Send to my PC" stays as the reference route.
- **Replay mode.** The synthetic truth suites run through the phone itself. Replay does not load the
  camera and the encoder, so time and heat claims need live scans as well.

Neither holds for a Scene captured with ARKit: it cannot be fed a stored recording, and its frames
differ from today's format. Section 6 says how Scene parity is shown instead.

### 5.2 While recording

Object capture moves to 4032 x 3024 at 30 fps with LiDAR depth, CoreMotion and locked focus, exposure
and white balance. That is a change: today's default, and every recording the PC has processed, is
1920 x 1440. The 4032 format has one qualified 76 s run on the 16 Pro Max with no dropped frames, and
has never run beside other work. The recorder has priority: the live front end sheds load when the
writer or the thermal state comes under pressure, and 1920 capture stays as the fallback. Models are
loaded before Record.

| Step | What | With |
|---|---|---|
| Keyframes | About 300 per scan: the steadiest frame per time bin, denser where the object turns fast, skipped while it rests | CPU |
| Masks | EdgeTAM video tracker at about 5 Hz and on every keyframe, propagated between; focus / occluder / uncertain / other keep their meaning | Core ML (the app already has a four-model EdgeTAM port, compiled out today) |
| Hands, people | Vision hand pose and person masks as occluder proposals, replacing GroundingDINO | Vision |
| Crop store | Each keyframe's object crop at native resolution, written to disk; luma pyramids | CPU |
| Features | ALIKED on the crop (object) or the frame (standing, scene) | Core ML |
| Tracking | LightGlue to the previous keyframe and the nearest anchor keyframe, pose by PnP against a local map, windowed bundle adjustment | Core ML + CPU |
| Coverage | Which directions were seen, which surface was never seen free of the hand, which views are connected into one graph | Metal + CPU |

This is the least certain part of the time budget. At the latencies estimated for the 17 Pro Max, an
80 s in-hand capture asks for 14 to 24 s of mask inference, 8 to 15 s of features and 18 to 48 s of
matching: 40 to 87 s of GPU work, where a half-duty cap leaves about 40 s, and the 16 Pro Max is
slower. Two things absorb that. Recording time is free, so the capture may run longer (up to about two
minutes in hand) and the screen shows when the live work has caught up. And nothing later depends on
the live work having finished: what was skipped is queued and done after Record-stop, with 20 s in the
budgets for it. Heat is the limit on both, and probe X measures it.

The first phone results and the second partner round (section 12) add three things:

- The 40 to 87 s count the three networks as one GPU queue. A network that runs on the Neural
  Engine in half precision is on a separate unit, and whether half precision is admissible is H's
  question. So H decides the shape of the front end, not only a speed.
- Shed work is not free. A skipped mask frame changes the tracker's later state and a skipped
  anchor changes later matching, so X counts dropped frames and the age of the queue at
  Record-stop, and work matched live is reused only if the frames, masks and anchors it used are
  the ones the final keyframe selection keeps.
- The feature network's input size is a budget parameter and a parity parameter. Every keypoint
  count in this plan comes from 1920 recordings reduced to 1600 px. One 4032 frame gave 802
  features at 1600 px and 2,262 at full size (Measured on the PC, `sfm.py`), and the matcher pays
  for keypoints at least in proportion (5.4).

The live solve is also the main thing the PC pipeline cannot do. It is meant to say "that side never
connected, show it again" at second 40 instead of refusing after half an hour, to show the mask so a
tap beside the object is seen at once, and to refuse a feature-poor object early. The app's earlier
feature-based live tracker, with verified revisits, still ended 1.9 cm and 8.7 degrees off on the
in-hand duck and found no revisit on `fixture_b` (Measured, LIVE-SURFACE-MESH.md). That is good enough
to choose pairs and not good enough to promise guidance. Until experiment L (section 8) shows that the
live stop, continue and refuse decisions predict the final result, guidance is advice, the user's Stop
button decides, and each mode keeps a capture limit (for heat and storage) shown as a countdown.

### 5.3 After recording

1. Drain the live queue; complete the matching (5.4); write the features to disk and unload the
   tracker and the feature network as soon as nothing queued needs them (memory, 5.10).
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

The challenge round added three cautions, and they shape the first experiments:

- A repeatable solver repeats a wrong answer just as faithfully. The one repeatable variant measured
  here (batched matching) gave the same `fixture_b` solve three times, and it was the worse one (ADD
  p90 5.05 against 2.70 mm).
- Two grips are tied together only by matches between views of the two grips. The live track breaks
  exactly there, so a provisional pose is least reliable where it is needed most, and on a
  near-symmetric object even a connected graph has two plausible answers.
- Exhaustive matching buys long, redundant tracks. Fewer pairs shorten them for the very views that
  feed hull and stereo, so the test must score every used view and the final surface, not the number
  of registered views.

The design is a skeleton and a fill:

1. **Skeleton.** About 40 sharp anchor keyframes that span every grip and every side, picked while
   recording, with all 780 pairs among them matched. This is exhaustive matching where it matters:
   links across regrips do not depend on the provisional poses being right.
2. **Fill.** Every other keyframe is matched to its nearest anchors and keyframes by viewing direction
   from the skeleton, plus a few retrieval candidates, in priority order. A cheap descriptor count
   decides which pairs go to LightGlue at all, and matching stops once every cut of the view graph
   holds a set number of verified links: easy objects finish early, the rest of the budget goes to the
   weakest join.
3. **Solve.** Build tracks, start from the tracked poses, run one global bundle adjustment with fixed
   seeds and ordering (Ceres), so the same input gives the same poses.
4. **Challenge weak joins.** Where the graph is held by few links, keep the competing solutions and
   test them against held-out matches and outlines. First spend more matches there, from sharp frames
   kept in reserve on both sides of the break. If the answers still cannot be told apart and the user
   is still scanning, ask for the one view where their predicted outlines differ most; otherwise
   refuse. A 180 degree alternative is never averaged in. Each alternative is another solve.

P0 and its follow-up tested the fill on saved data (7.1, Measured). Picking by time alone failed on
the real duck. Picking by the match graph, with no poses at all, held on all three cases at 2,025 to
2,098 pairs for 233 to 264 views: 40 anchors evenly spaced in time with all pairs among them; every
other keyframe to the two anchors before and the two after it and to its two time neighbours; then to
the three anchors that share the most matches with its best-linked anchor. Anchors picked by
appearance change instead of time broke the duck. So the fill's first rule is the match graph, and
viewing direction from live poses is an addition to test, not a requirement. By this rule only the
last step (249 to 329 pairs here) waits for the finished anchor graph; the rest can be matched while
recording if the live budget allows (X). At 300 keyframes the rule comes to about 2,300 pairs
(Estimated). It does not make the solver safe: a slightly larger pair set gave one wholly wrong solve
in three on `fixture_b` with every view registered, so steps 3 and 4 stay.

Pair accounting for 300 keyframes, at the 30 to 80 ms per pair estimated for the 17 Pro Max (the
research named one embedded figure, 21.6 ms at 1,024 keypoints on a Jetson Orin Nano in half
precision; its source could not be found again on 2026-12-12, so it is unconfirmed; the 16 Pro Max
is assumed to sit in the slower half):

| Arm | LightGlue calls | At 30 ms | At 80 ms |
|---|---:|---:|---:|
| Today: exhaustive, 44,850 pairs | 44,850 | 1,346 s | 3,588 s |
| A: anchors only, the rest attached by PnP (Astra) | about 1,180 | 35 s | 94 s |
| B: skeleton and fill (this plan) | about 2,100, of which the 780 skeleton pairs can run while recording | 63 s | 168 s |
| C: 25 % of all pairs by provisional geometry (Fable) | about 6,000 after a prefilter | 180 s | 480 s |

The 80 s allocation after recording buys about 2,670 calls at 30 ms and 1,000 at 80 ms. With the
skeleton matched during a longer capture, arm B needs about 1,300 calls afterwards and fits up to
about 60 ms per pair. Beyond that the options are fewer keypoints, a lighter matcher (XFeat with
LighterGlue, estimated 10 to 25 ms, less accurate), or more recording time. The 35 s for everything
after matching (verification, tracks, one global adjustment, consensus, re-registration) is an
allocation too; the research estimates 10 to 40 s for one full adjustment alone.

"60 ms" is not one number: what a scan can afford follows from its pair count, and what a pair
costs from its keypoints. With 80 s for matching, a scan of N pairs, of which L are already matched
when the recording ends, can spend 80,000 / (N - L) ms per pair on average:

| Pairs (case) | None matched while recording | The 780 skeleton pairs matched while recording |
|---|---:|---:|
| 2,025 (duck, 233 views) | 39.5 ms | 64.3 ms |
| 2,098 (`fixture_b`, 264 views) | 38.1 ms | 60.7 ms |
| 2,300 (300 keyframes, Estimated) | 34.8 ms | 52.6 ms |

On these pair lists a duck view carries a median of 341 keypoints (476 at the 90th percentile) and
a `fixture_b` view 562 (727) (Measured on P0's databases; 1920 recordings, features at 1600 px). By
the matcher's layer sizes a `fixture_b` pair is about 1.8 times the arithmetic of a duck pair
(Estimated), so one phone gives two latencies on the two cases. The matcher is therefore timed on
whole real pair lists, with the phone warm, not at one keypoint count. A pair matched while
recording is credited once: to the live front end's time or to this allocation, not to both.

**Standing.** Background and object features together, pairs chosen by gyro viewing direction and
time, the same solver, and today's checks (gyro agreement, track spans, fallback to an object-only
solve). The PC is on the same road: since 2026-12-10 its standing default matches every pair under
45 degrees of gyro viewing direction, about 3 times fewer pairs at all-pairs accuracy in two runs per
recording, and the user's goal there is about 10 times. The phone needs that 10 times, so one
experiment (PS) serves both. What it has to respect: an earlier, tighter rule (the 30 nearest views)
dropped the wide pairs and failed `stationary_baseline` by size (-1.41 % against a bound of 1.01 %);
exhaustive standing matching is the PC's most expensive solve (about 445 s of matching plus 200 s of
mapping) against 90 s here; and the standing route's checks once passed poses that were up to about
147 degrees wrong (`flip_second`, 58 of 60 views trusted, a model delivered).

Standing matching is not priced by the table above, and it is tighter than in hand. A standing view
carries about as many keypoints as an in-hand view: a median of 406 per view, 702 at the 90th
percentile and at most 1,520 on `stationary_baseline` (238 views), and 230, 664 and 1,170 on
`scene_cap8` (300 views) (Measured on the suite's saved background-and-object databases; 1920
recordings, features at 1600 px). So a pair costs about the same. But a tenth of all pairs of
300 views is still about 4,500 pairs, and if the 90 s for poses keep 35 s for everything after
matching, the remaining 55 s buy them only at about 12 ms per pair (Estimated), a third of what in
hand may spend. Standing therefore needs at least one of: most pairs matched while recording (a
pair chosen by gyro direction is known as soon as both views exist), a cap on keypoints per frame,
or fewer keyframes. PS reports the pair count and the keypoint cap at which poses hold, not only
the rule.

AVFoundation stays the default for objects because ARKit owns the camera. ARKit does offer
3840 x 2160 video and metric poses without matching, so experiment N includes a matched comparison on
a standing object.

**Flip.** Each pass is solved on its own, with its own background, intrinsics and scale; the object
moves against the background between passes, so a joint solve is a two-body problem. The passes are
linked only by tracks on the object's own surface, alternatives are compared, and the join is checked
by something the solve did not produce: pass 2's outlines and depth must not cut into what pass 1
measured as solid, and the reverse. If the join is refused, the valid single-pass model is delivered
and the join is reported as failed. If pass 1 is finalised while the user records pass 2, its poses
are frozen and the join is a registration; if they may still move, pass 1's dense work is stale.
The PC's flip failure was the second pass's own solve, not the join, so PS comes before F.

### 5.5 Dense stereo

Today: COLMAP PatchMatch on 80 to 120 crops, 292 to 450 s, and it helps on every truth case
(F@1 +0.05 to +0.35 over the outline shape; Measured, RECONSTRUCTION.md). On the phone the same job
would take hours. At the 1/40 allocation, 120 s of the 16 Pro Max's GPU are 3.0 s of the 5080: the
stage needs about 100 to 150 times less GPU work at equal quality.

What the project has measured about its own stereo sets the design:

- With 120 views spread over the sphere, a view's partners are 15 degrees away, 90 % of the depth is
  noise before the cross-view check, and stereo fills 10 % of the in-hand duck. Partners that are
  neighbours in time raised that to 18 %, at twice the time. So fewer reference views only works if
  each one draws its source views from all 300 keyframes at small angles. The phone has those crops on
  disk; the PC's selection never had them.
- Stereo depth lies 1.5 to 3.6 mm inside the outline shape on the duck, and the error sits in hollows.
  Each depth can start at the hull, because stereo may only carve, but the search has to cover the
  whole interval the hull allows, coarsely first, and the truth suite needs a concave case to show a
  missed recess.
- Cheap levers have measured costs: 8 instead of 12 source views kept 88 % of the consistent pixels,
  2 geometric iterations 90 %.
- The 0.7 mm gate separates sound cases (up to 0.58 mm) from refused ones (from 0.68 mm). A probe on
  a few views could spare a stage that would be thrown away, as it is today on the real standing
  ducks. It must not skip the pose alarm, which is judged from stereo even when the depth is refused,
  so the probe has three outcomes (continue, skip, inconclusive and expand) and the skip path still
  runs the alarm. D0 replayed saved runs (7.1): a probe of 6 to 8 views is too small. On the two
  refused standing ducks it usually collects fewer than the 200 distinct points the gate needs, and
  today's rule then uses the depth; every probe that reached 200 points decided as the full set does.
  Subsets of 24 views (one per case) decided as the full set on all six cases. So the probe is the first 24
  reference views, fewer than 200 points means "inconclusive, expand" and never "accept", and a
  refused scan saves about half of the stereo stage, not most of it.

Further candidates for the reduction: only object pixels, and only textured ones can pass; fewer
reference views than today's 80 to 120, with 48 as the floor: D0 found accuracy unchanged at 48 and
the stereo-measured share of the surface down by 2.5 to 5.4 points, at and beyond the 3 points
section 6 allows, and 36 or 30 views lose 3.5 to 12 points (7.1); checkerboard propagation, reported 3
to 6 times faster than COLMAP's sweeps as a whole method (R4), unmeasured on our crops.

The 120 s buy 2.5 s per reference view at 48 views and 2.0 s at 60, everything included. The research
estimate for the 17 Pro Max is 1 to 3 s per view for the matching alone (1600 x 1200, 40 % object
pixels, 5 source views, 4 iterations) plus about a minute for a geometric pass over 80 views; on the
16 Pro Max that is about 1.5 to 4.5 s per view. The estimate straddles the allocation; nothing
narrower can be said before D and X.

X has since measured the matching arithmetic on the 16 Pro Max (7.2): 0.36 to 0.39 s per reference
view sustained over 6 minutes at thermal state "serious", 0.45 s in the worst 5 s, at today's PC
window of 36 taps, 8 hypotheses, 5 sources and 4 iterations. That is 3 to 12 times faster than
the estimate above, so the stage's time now depends on the recipe (the PC's 12 sources and 5 + 3
iterations are about three times the evaluations per view at the PC's crop size, 7.2) and on
everything the kernel leaves out
(propagation, the geometric pass, filtering, fusion, reading crops), which only a real
implementation on real crops can time.

Two candidates, decided by experiment D on the PC on the same poses and masks:

- **D-A, hull-seeded checkerboard PatchMatch in Metal** (conservative; both partners and R4 describe
  variants of it).
- **D-B, surface-centric sweep** (Fable's challenger): search inward along the hull normal per surface
  element for the offset where three views agree, then rasterise into depth maps so today's fusion and
  guards are reused. About 20 times fewer image samples on paper. Its risk: one inferred surface drawn
  into three maps is one hypothesis, not three agreeing measurements, so each patch must carry
  independent support from the images.

Dense work during capture starts off (heat, and a later pose correction invalidates it), with one
exception worth testing from the beginning: on a standing scan a small probe at second 20 can tell the
user that the scene is too dark for stereo while the object still stands there. Both real standing
ducks lost their stereo in a dark recording (median grey 20 of 255 inside the mask). Because recording
time is free, stereo tiles on arcs whose poses have settled are the first thing to try if the stage
misses its 120 s, compared A/B on a warm phone. Gaussian
splats and neural surfaces are not in the 6-minute path: the accurate ones take 36 to 48 minutes on a
desktop GPU, the fast ones are less accurate, and their surface is modelled, not measured (R4).

### 5.6 Segmentation

EdgeTAM is the fastest video tracker with a published iPhone figure (16 fps on an iPhone 15 Pro Max
by its authors; the smallest SAM 2 about 1 fps there; Reported). On a replay of the real Build16
recording its masks agree with the PC's masks (not with truth) at a median IoU of 0.972, p10 0.944,
over 312 frames (Measured, CAPTURE-SETUP-AND-COVERAGE.md; a PyTorch replay of one recording, and that
recording needed an instance box besides the tap).

Agreement on one recording is not identity, and masks weigh as much as poses (fact 3). The dangerous
failures are the hand or a look-alike in the focus label; two of the suites' three wrong models came
from labels (`same_depth_distractor`, and the first multi-tap design that delivered a moved object
twice). Identity is decided by the tracker logic around the model, and that logic leans on the model:
the hand is tracked as a second object, colour completion feeds back as conditioning frames, the hand
is dropped on the model's presence output. The app's port tracks one object at 256 x 256 today. So
the experiment has two halves: S1 runs EdgeTAM with the PC's hand logic through the 15 generality
cases, and S2 runs real Vision output on the real in-hand recordings, because a hand detector here has
already taken a rendered table for a hand.

**EdgeTAM alone does not keep the PC's masks on hard footage (2026-12-17).** Measured on the PC by
the segmentation-speed thread, not rerun here: `docs/SEGMENTATION-TRACKER.md` on branch
`t3/segmentation-speed`, section "Smaller models, and what a phone can use"; data in
`ScanForgeServer/data/experiments/seg-speed-20261217/`. Smaller video models ran inside the PC's
own tracker logic (same guards, colour model and hand handling) and were compared with the labels
of the PC's SAM 2.1 Large tracker, which is not truth; the worst frames were looked at by eye.

- On easy 300-frame slices EdgeTAM agrees with Large at an object IoU of 0.994, like SAM 2.1 tiny,
  small and base+ (0.994 to 0.995).
- On hard slices it does not. With a tap 5 px beside the object EdgeTAM loses the object from the
  first frame; in front of a checkerboard its masks have holes and spill onto the board (mean
  0.926, 21 frames under 0.8), where Large's are clean. No smaller model alone held up there.
- A two-step design does: the small model's tracked mask (box, a point inside, the hand as a
  negative point) prompts SAM 2.1 Large's image model frame by frame. That agrees with the Large
  tracker as well as the same image model prompted from Large's own masks (checkerboard: 0.985
  mean, 0.91 minimum; no frame under 0.8 on any slice), with EdgeTAM, tiny or base+ as the tracker.
- For the phone this splits the job: a small tracker carries the object's identity while
  recording, and the frames reconstruction uses (about 300) are cut again with the Large image
  model. Core ML packages of that model are published (`apple/coreml-sam2.1-large`). Its time on
  the phone is not measured and is in no budget of 5.10: 300 frames cost 60 s at 200 ms a frame
  and 150 s at 500 ms (Estimated), unless they are cut while recording as the frames are chosen.
  That time joins experiment X. S1 and S2 stay as they are, with this design as a second arm.

### 5.7 The generative shape prior

Today's prior (Hunyuan3D-Omni, 14.7 GB of weights, 8.6 GB VRAM) does not fit the phone as it is. Its
measured value in "intersect" mode is small on full turns (F@1 0.765 to 0.770) and real on partial
turns (0.446 to 0.470; worst-decile error 10.9 to 4.95 mm): it removes outline junk where few views
bounded the hull, and still leaves 27 % of the junk beyond 5 mm. Why it removes what it removes is not
fully explained. On the real ducks, 10.5 % of the in-hand model's surface is prior class and the
standing models are outline shape plus prior; no real scan has been run with the prior off. The user
chose it by eye, so this plan does not drop it silently. Two separate questions:

**On the same frozen recordings (experiment G):**

1. prior off, first on the three real duck cases (cached, hours);
2. weakly bounded outline surface gets its own support class, and is cut only where another view
   shows free space there (low coverage alone does not justify a cut: a thin true pin and a spurious
   rod look alike);
3. a small generative model in intersect mode (Hunyuan3D-2mini-Turbo: image-only, 20 to 60 s
   extrapolated, and it competes for the same memory), only if 1 and 2 lose;
4. Omni intersect, the control.

Judged on the suites (arm 2 passes with a partial-turn worst decile at or below 6 mm and no fin or
pin of the `thin_parts` benchmark print cut) and in the user's fixed renders.

**In capture (Phase 3):** whether live guidance prevents the partial turn in the first place. That is
a comparison of guided against unguided scans, and it cannot repair a recording already made.

### 5.8 Per scan kind

| | In hand | Standing (+ flip) | Small detailed | Scene |
|---|---|---|---|---|
| Capture (typical; not counted) | 60 to 120 s, phone nearly still | 50 to 60 s per pass, 15 to 20 s flip | one pass in hand or standing; more orientations make it a longer scan, like a flip | a walk up to today's 300 s limit |
| Camera | main, 4032 video | main, 4032 video | main, at the distance O chooses between 20 and 35 cm; native-resolution crops | ARKit world tracking, or AVFoundation as today (experiment N) |
| Poses | object pixels, skeleton and fill | scene + object, gyro-guided pairs; passes solved separately, then joined | as standing, per orientation, joined on object pixels | ARKit poses as the start, corrected on keyframes and at loop closure |
| Shape | hull + hull-seeded stereo | same; the underside stays open unless a flip pass measures it | same with the Small settings (0.1 mm minimum voxel); stereo weighted by measured sharpness | LiDAR depth fused into 1 cm blocks while walking; far depth only in range bands that agree with triangulated points; blocks rebuilt from stored depth after pose correction; people excluded from features, depth and colour |
| Scale | LiDAR, as today | LiDAR, checked against scale from the table's points | LiDAR is weak at 20 cm and a 25 mm object spans about 28 depth pixels: scale from the table's points, or refuse | LiDAR with today's per-image offset |
| Bar today | 0.39 / 1.60 mm, F@1 0.767 (`fixture_b`) | 0.17 / 1.62 mm, F@1 0.797 (`camera_orbit`); no correct real-pipeline flip join exists | 0.25 / 0.61 mm accuracy, 3.11 mm completeness p90 (synthetic, 942 s) | 9.0 / 20.9 mm, 32 % of the room within 3 cm, scale +2.0 % (synthetic room) |

The other modes, which reuse this machinery and come last:

| Mode | Bar today (synthetic) | Phone approach | Test before it is promised |
|---|---|---|---|
| Large | 5.19 mm median; 1 to 2 mm target not met | standing route, cut-off outlines, coarser voxels | a real chair or bike, including one that is moved mid-scan (must be refused or handled) |
| Part lasso | tap + lasso 1.43 / 2.16 mm, back 2 %; lasso alone refused | standing route + lasso cone | lasso transfer, visible back side |
| Surface | steps to about 0.2 mm, cover 94 to 96 % | plane-anchored depth, no hull | a relief rectangle |
| Multi-tap rigid pair | 0.20 to 0.25 mm median; the redesign refuses some valid pairs | as today | a rigid pair kept with its spacing; a non-rigid pair refused |

Notes:

- **Small objects.** Phone cameras reach 0.05 to 0.1 mm local precision on textured surface with
  careful capture and desktop processing (Reported, R2), so the camera can do it. The binding limits
  are elsewhere. Depth of field: at 20 cm a slab of 7.6 to 15 mm is sharp, at 30 cm 17 to 34 mm
  (Estimated, R2), so minimum focus is the wrong default for anything deep. Scale: see the table.
  And several orientations need the join that has not yet worked, and each one adds a pass of
  processing. The first test object is the printed benchy (60 x 31 x 48 mm; its 3 mm chimney hole,
  4 mm hawsepipes and name plate are the detail checks). It is larger than the mode's own 40 mm
  limit, so it tests detail, not the smallest size.
- **A scene walk is free time; what counts is the 6 minutes after it.** At 6 selected depth keyframes
  per second a 300 s walk holds about 1,800 of them; rebuilding all of them after a late loop
  correction in the 120 s allocated needs 15 per second, where the PC's Python fusion did 3.6 to 9
  (Estimated). That rate is a device number for probe X.
- **A plane under a standing object is the table, not the object's underside.** The underside closes
  only where a flip pass measured it.

### 5.9 Frameworks, code and the result

| Layer | Choice |
|---|---|
| App, capture, UI, results | Swift; AVFoundation as today; ARKit only for Scene unless N says otherwise |
| Networks | Core ML with fixed keypoint counts. Until 7.3 the design was single precision on the GPU (half precision gave 91 % match agreement here). Measured, that does not fit: LightGlue fits its budget only in half precision, one pair per call, one package per keypoint size; on the GPU its matches are as close to the PC's on the phone as on a Mac and the harder test scan is 20 s over; on the Neural Engine it is faster, but reproduces fewer of the PC's matches than the line set for it, on the phone as on the Mac (7.3, 7.4). EdgeTAM is 2.5 to 3 times faster there than on the GPU, but every tracked mask is empty there: its propagator is wrong on the Neural Engine, on the phone and on a Mac. With the propagator on the GPU the masks are right, at 6.4 to 7.8 frames per second for the first 20 s and 3.2 to 4.4 after that, back to back, against the 5 that 5.2 wants; whether pacing at 5 Hz holds is not measured (7.3). With the final assignment kept in single precision, half precision reproduced 99.2 to 99.4 % of the matches on the PC and 99.0 to 99.3 % in Core ML on a Mac's GPU and on the phone's GPU (900 real pairs each). ALIKED: open. Core AI on iOS 27 only if it measures faster |
| Detectors | Vision: hand pose, person masks |
| Geometry | C++17: Eigen, Ceres with Accelerate's sparse solvers, PoseLib; our own deterministic track builder and solver. COLMAP on the CPU as a reference solver on the Mac and, if its build recipe carries over, on the phone |
| GPU kernels | Metal compute: hull vote, stereo, fusion, visibility, colour. Each has a CPU reference in C++ and golden-vector tests taken from today's analytic unit tests |
| Mesh and export | C++ marching cubes; GLB and PLY carry the support class per vertex; STL in millimetres with the report beside it (STL has no vertex attributes); every export is read back before the scan counts as finished |
| Not used | on-device training, MLX in the core path, Object Capture as a component, any gated weight |

App changes the plan needs regardless: the increased-memory-limit entitlement, bundled models,
auto-lock off during a scan, a result viewer whose support overlay is checked against the reloaded
mesh with networking off, export through the share sheet and Files, a refusal screen with the reason
and one next action, progress and cancel, resume after an interruption, replay mode, per-stage timing
and thermal logging, a Low Power Mode check, and a storage check before Record (4032 video at about
91 Mbit/s is about 0.9 GB per 80 s before depth, crops and checkpoints).

### 5.10 Budgets

Time after the recording ends, in seconds, on the 16 Pro Max (Allocation):

| Scan | Drain live queue | Poses | Scale, hull | Stereo or re-fusion | Fusion, gates | Mesh, colour, export, reopen | Reserve | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| In hand | 20 | 115 | 15 | 120 | 20 | 20 | 50 | 360 |
| Standing, one pass | 20 | 90 | 15 | 120 | 20 | 20 | 75 | 360 |
| Small (benchy), one pass | 20 | 115 | 20 | 120 | 20 | 20 | 45 | 360 |
| Scene, walk up to 300 s | 20 | 60 | 30 | 120 | 20 | 40 | 70 | 360 |

The partners' own estimates for one object pass after capture were 200 to 330 s, on the 17 Pro Max.

The object rows hold only if three unmeasured rates hold. H and X measure them first:

| Rate | The budget needs | Estimated (17 Pro Max; the 16 is slower) |
|---|---|---|
| LightGlue, per pair, single precision, at the scan's own keypoint counts (5.4) | in hand: 53 to 64 ms or less with the skeleton matched while recording, 35 to 40 ms or less without. Standing: about 12 ms unless most pairs are matched while recording | 30 to 80 ms. Measured on the 16 Pro Max (7.3), the network alone, not hot: 4.5 / 15.9 / 58.6 ms at 256 / 512 / 1,024 keypoints a side in half precision on the Neural Engine, which over the two test scans' pair lists is 14 to 34 ms per pair with five package sizes (Estimated). Single precision runs on the GPU only: 37 and 105 ms at 512 and 1,024 |
| Live front end (masks, features, live matching) | caught up by the end of a capture of at most about two minutes, at most 20 s left over | 40 to 87 s of GPU work per scan |
| Dense stereo, per reference view, all included | 2.0 to 2.5 s (60 to 48 views; 48 is the floor, 7.1) | 1 to 3 s for matching alone, plus a geometric pass. Measured on the 16 Pro Max (7.2): 0.36 to 0.45 s for the matching arithmetic alone, hot; the rest of the stage is not measured |

**Rates count hot.** On the phone the thermal state reached "serious" 38 s into full GPU load and
stayed there, and the stereo kernel settled at 0.68 of its cool rate (7.2). A scan reaches its
6 minutes after up to two minutes of front-end load, so a rate enters this table only as measured
after such a warm-up; a cool burst is an upper bound. The factor 0.68 belongs to that kernel on the
GPU and is not carried over to the networks, the CPU or the Neural Engine. The split between the
columns of the first table is still the one from before 7.2: if D confirms that stereo needs less
than its 120 s, 20 to 30 s move to poses, where the matcher needs them.

**Standing with a flip is a longer scan**, which the user accepted. Two passes at about 245 s each
from poses to fusion, 30 s for the join and its checks and 40 s for drain and export come to about
560 s of processing. If pass 1 is processed while the object waits, before pass 2 is recorded, the
model is ready about 6 minutes after the second recording; otherwise about 9. More orientations of a
small object cost the same again per orientation.

Memory (Allocation): 2.35 GB peak on the 16 Pro Max without the entitlement (2.5 GB before the
limit was measured); the 17 Pro Max is reported near 6 GB. The PC's 26.8 GB is the process-tree peak of one 100-view run; which
stage peaks was not recorded. The phone design keeps crops on disk, holds one reference view in flight
and uses narrow-band volumes; the partners estimate 2.0 to 2.6 GB (Fable) and allocate up to 3.2 GB
(Astra). Probe X measures the limit first, then peak footprint per stage. Measured on the
16 Pro Max without the entitlement (7.2): limit about 3.4 GB, memory warnings from 2.7 GB, 2.9 GB
allocated without the app being stopped. Section 6's device gate asks for a peak at least 1 GB
under the measured limit, which is 2.35 GB here, so that is the allocation; the earlier 2.5 GB lay
0.2 GB under the warning level and above that gate. Astra's 3.2 GB does not fit without the
entitlement, whose effect is not measured yet. The limit is an estimate taken at launch and moves
with what else the phone holds, so the app reads its remaining headroom at run time as well.

The stage that peaks may be the front end, not stereo. ALIKED's full-resolution feature map alone
is about 1 GB in single precision at 1600 x 1200 (128 channels; Estimated from the network's
layout, not measured), next to three loaded models and the recorder's 4032 buffers. So the tracker
and the feature network are unloaded once the recording has stopped and their queues are empty
(5.3), and peak footprint is measured per stage, the front end first.

## 6. Proving "on par or better"

**Freeze first.** Pin the PC commit, weights, settings and scorer, and write down for every suite case
what the right outcome is (deliver, refuse, and for what kind of reason). Because a fresh pose solve
is a draw from a chaotic process, the baseline is a distribution: five fresh solves per truth case,
kept apart from cached reruns. A repeatable candidate has no spread of its own, so it is run ten times
over small input changes (keyframe phase shifted, 2 % of matches dropped, half against single
precision). That is where a repeatable solver's variance goes, and "Mac equals lab" and "phone equals
Mac" will meet it.

**Three comparisons, three questions.**

- *Same recording* (estimator against estimator): the PC pipeline and the candidate on identical
  frames. Every stage swap is judged end to end against the frozen baseline, with one total margin.
- *Guided against unguided capture* (does guidance help): alternating scans of the same objects by the
  same person under the same clock, each recording processed by both pipelines, every attempt
  counted.
- *Device*: time, heat and memory on live scans, cold and warm.

**Gates** (margins are set from the baseline's measured spread before the first candidate is scored):

| Gate | Rule |
|---|---|
| Non-inferior | Per case, candidate median against baseline median: errors no larger than the baseline plus the margin, F-scores no smaller than the baseline minus the margin, in both directions (model to truth and truth to model), with absolute scale before any fitted rescaling. Delivery rate and wrong-model rate are compared separately. Where the baseline's spread exceeds the margin the result is "inconclusive", not a pass. One fresh render moves F@1 by about 0.1 today, so margins like 0.03 mm and 0.02 F will be available only on cases that prove that stable |
| Critical features | Per case, the named features (holes, tabs, thin parts, recesses) are recovered. A global F-score cannot see a lost tab |
| Dispositions | Every case that must be delivered is delivered; every case that must be refused is refused for the same kind of reason; no case known to produce a wrong model is accepted, including ones the PC accepts today (`flip_second`, `same_depth_distractor`). Ambiguity, timeout, tool failure and refusal are counted separately; a refusal on a scan the PC delivers is a lost delivery |
| Support honesty | Support classes are audited on a fixed surface against the source views. The stereo-measured share may not fall by more than 3 points (today's suite rule) and may not rise by cutting other surface |
| Immediate fail | A newly invented region, a lost critical feature, a wrong unit or support label |
| Device | Ten consecutive replays finished inside 360 s after the recording ends, with peak memory at least 1 GB under the measured limit and thermal state never above "serious", then live scans, the third in a row included. These are engineering screens: ten of ten only bounds the on-time rate above 74 % at 95 % confidence, and 59 scans without a miss are needed to claim 95 %. Zero wrong models in 20 scans bounds the wrong-model rate below 14 %. The plan reports counts and bounds, not rates |

**Per kind.** Objects: the truth suites before the port, then real objects scanned on the phone and
scored for both pipelines. Scene: the synthetic room cannot be fed to ARKit and an ARKit take is not
today's recording, so parity is shown on matched takes of the same real room, one per capture stack,
with ten tape-measured distances that nothing else used (within 1 %), the loop seam (no worse than
the PC route's) and doubled-wall checks, because a small seam can hide drift.

**The missing piece is real truth.** Every real result today is judged by eye or against another phone
scan. Until the printed benchmark is scanned and scored on the PC, "on par" on real objects cannot be
shown for any pipeline. That benchmark has limits, and the plan adds to it:

- A print is not its CAD file: a handful of caliper dimensions per print set the real margin.
- The five prints are single-colour PETG, which is poor for stereo, and features under 0.6 mm are not
  expected to print. Three textured everyday objects with caliper lengths join them.
- The prints are 60 to 128 mm, so none is a Small object: that mode needs its own measured part (O).
- Every real scan also gets two paired measures that need no truth: outline agreement on held-out
  frames and photo similarity of renders against held-out frames.

## 7. Phase 0: the experiments that decide

These run before the port. PC = Windows PC, agents can run it unattended; the PC has one GPU, so
experiments whose timing matters run one at a time. X, O and N need a small probe build on the phone,
and X's network timings need H's conversions first. Each experiment is one round whose decision is
stated here beforehand. If a check fails on something the user asked for, the cause is found and
brought to the user; nothing is reverted on a failed check alone.

| ID | Question | Method | Fails if | Where, effort |
|---|---|---|---|---|
| **P0** | Can any small pair set carry in-hand poses? | On the saved exhaustive match databases (duck and `fixture_b` are on disk): (a) best case: keep 40 anchors all-pairs plus the nearest fill pairs chosen from the known-good poses, run COLMAP's mapper five times per arm and five times on the full database; (b) what the phone would know: anchors picked causally, the live track assumed broken at each regrip, count independent, spread-out tracks across each regrip | (a) best-case selection at 1,200 to 2,300 pairs breaks more often than exhaustive, or leaves `fixture_b`'s rotation and ADD outside the exhaustive spread; (b) no in-budget arm bridges every regrip, or a wrong half-turn is accepted. A pass proves nothing yet | **Done 2026-12-11 (7.1)**, three runs per arm, 15 minutes of running. Part (a) not refuted; time-only picking failed on the duck |
| **D0** | Do 30 to 48 reference views lose surface? Does a probe change any verdict? | Decimate saved depth-map sets (`fixture_b`, `turn_a`, duck, cap8, statbase) to 30 / 36 / 48 by angle and visibility and rerun today's fusion, gate and alarm; compute the gate from 6- and 8-view probe subsets | Outside the margins or a lost fine feature at 48 views; any probe decision that differs from the full-set decision | **Done 2026-12-11 (7.1)**, 17 minutes. Accuracy holds at 48 views, stereo share falls; the 6- to 8-view probe failed |
| B0 | What is the baseline, as a distribution? | Freeze; case dispositions; five fresh solves per case (pose-only reruns first, on the CPU); cold end-to-end time; per-stage time and memory; one 4032 recording through the PC | (measurement) | PC, 3 to 4 days of mostly unattended GPU time |
| B1 | How good is today's pipeline on real objects? | The five PETG prints and three textured objects: in hand, standing, flip; a few caliper dimensions each; one take at 4032 | (measurement) | **User**, about 2 hours, when there is time (2026-12-11: later); PC scores. Until then real-object parity stays open and Phase 0 runs on the truth suites and existing recordings |
| P | Do in-hand poses hold with few pairs and a repeatable solver? | Arms A, B, C of 5.4 and COLMAP's global mapper through the deterministic solver, on re-extracted crop features; whole arcs and asymmetric features withheld; 90 and 180 degree alternatives injected; every used view and the final surface scored | At the pair count the budget buys at the measured latency: rotation median or ADD p90 outside the baseline spread on `fixture_b` and `turn_a`, a draw more than 10 degrees from the good cluster on duck or toy, or an injected alternative accepted | PC, 3 to 5 days |
| PS | Do standing poses hold with about 10 times fewer pairs? | Pair rules beyond today's "under 45 degrees" (gyro direction, time, a few wide pairs kept on purpose) on the cap8, statbase and `camera_orbit` databases against five exhaustive solves each. This is also the PC's open speed goal | Size or either surface distance outside the suite bounds on any of the three, or `flip_second` not refused | PC, 2 to 3 days |
| D | Does dense stereo fit about 120 phone-seconds at parity? | Sweep today's stage down (reference views, source spacing and count, iterations, object pixels, search range); ACMH; prototypes of D-A and D-B in `scripts/lab.py` on the same poses and masks; a rendered concave truth case; kernel-seconds on the 5080, and a profile of every non-stereo stage | No arm with F@1 within the margin, stereo share within 3 points and the named fine features kept on `fixture_b`, `turn_a`, `camera_orbit` and the concave case, whose kernel time scaled by X's rate fits 120 s | PC, 1 week |
| S1 | Does EdgeTAM keep identities? | EdgeTAM with the PC's hand logic on the 15 generality cases | Any outcome class worsens, or hull volume and F@1 leave the margins | PC, 2 to 3 days |
| S2 | Do Vision's hands and people replace GroundingDINO? | Vision hand pose and person masks on the real in-hand recordings against the PC tracker's occluder label, in the shipping model format | Hand pixels in the focus label, or occluder recall below the PC's | Mac, 2 to 3 days |
| G | What replaces the prior on stored scans? | The four arms of 5.7, prior-off on the real ducks first; frozen partial recordings and the `thin_parts` print (rendered, or its B1 scan); the user's fixed renders | (ranks the arms; pass lines in 5.7) | PC, 3 to 4 days + **user's eye** |
| H | Does half precision or conversion change the result, and how fast is it? | Half- and single-precision ALIKED and LightGlue through the deterministic solver to final geometry; then the Core ML conversions on the Mac | Pose medians outside the perturbation spread of section 6 | PC 1 day, Mac 3 to 4 days |
| X | What does the phone really deliver? | Signed release build on the 16 Pro Max. First the per-app memory limit. Then capture at 4032 alone; capture with EdgeTAM, ALIKED and LightGlue at the planned rates for 80 and 120 s; a 6-minute full load three times in a row. Kernels timed against the 5080 with the conversion table fixed beforehand: stereo sample-and-correlate, silhouette vote, depth fusion (15 keyframes per second needed for Scene), visibility, Ceres on an exported 300-view problem. Also: model load time, writer drops, queue age at Record-stop, peak memory, thermal state, 24 and 48 MP still cadence, an Object Capture run on the prints | Stereo kernel below 1/50 of the 5080; writer drops with the front end on; under 3.5 GB usable; thermal state "critical". Otherwise it outputs the three rates of 5.10 and the conversion table | **Phone + Mac**, 4 to 5 days. **First slice done 2026-12-12 (7.2)**: memory limit without the entitlement (3.4 GB, under the line) and the stereo kernel (five to six times the budget's need, hot, never "critical"); about 2 hours including building the app. **Second slice done 2026-12-13 (7.3)**: LightGlue and EdgeTAM timed, about 20 minutes on the phone. Open: the limit with the entitlement, whether the converted matcher gives the PC's matches, a working setting for EdgeTAM inside its budget, ALIKED, the networks hot and sharing the Neural Engine, capture under load, the other kernels, the 5080 comparison |
| O | Where can a small part be captured well enough? | The printed benchy (chimney hole, hawsepipes, name plate) and the prints' 0.6 mm rib and groove, in hand and standing at 20 / 25 / 30 / 35 cm; locked 12 MP video against paused 24 and 48 MP stills; LiDAR scale error and refusal rate against object size; full-quality reconstruction on the PC. An object under 40 mm follows later | No distance at which the 0.6 mm rib and groove are resolved while a 30 mm deep part is sharp front to back. That would rule out the capture protocol, not the phone | **Phone** + PC, 2 to 3 days |
| F | Can two passes be joined at all? | 5.4's flip design in its two-body form on the PC with real pipeline poses, on the synthetic flip and one real flipped duck; cross-pass verified matches per pair reported | No asymmetric join within 0.5 degrees and 0.5 mm with a gain on the underside, or the symmetric case or `flip_second` accepted | PC, 3 to 4 days, after PS |
| N | Which pose source for scenes, and does ARKit help a standing object? | A measured room loop with ARKit and with today's capture; a standing duck at 3840 x 2160 with the PC pipeline started from ARKit's poses against an AVFoundation take; a 300 s outdoor loop to find the envelope | Scene: taped distances off by more than 1 %, or a loop seam worse than the PC route's (then AVFoundation stays) | **Phone** + PC, 3 to 4 days |

Order, by how cheaply each can stop the plan: P0 and D0 on saved data (done); then the pose-only part
of B0; then D, H and X; then P, PS, S1, S2, G, F; B1, O and N whenever the user has time.

**The effort column is not to be trusted.** It was written as working days of a person and adds up to
about 31 days. P0 and D0 were listed as two days and took 17 minutes of running on 2026-12-11, with an
agent writing the scripts in the same sitting. Most other PC-only rows are the same kind of work
(scripts on saved data plus compute), so each is sized from its run time before it starts, in hours.
Rows that need new code are larger: the stereo prototypes of D and the two-body solve of F. What sets
the calendar is the rows that need the phone, the Mac or the user: X, O, N, S2, B1 and the pictures
of G. The week counts of section 8 were built from the same column and are too long by an amount
nobody has worked out.

**Gate G0** (end of Phase 0), per scan kind: the PC lab profile is non-inferior on both suites, and its
predicted time from the end of the recording to the viewer, from the rates and the conversion table
measured in X, is at most 320 s. G0 is provisional: a prediction is not a device result, and only Phase 2 and 3 close it. A kind
that fails enters the fallback ladder (section 9) now, not at the end.

### 7.1 Results of P0 and D0 (2026-12-11)

Both ran on saved PC data, CPU only, one round each. Reports, scripts and raw results:
`%USERPROFILE%/ScanForgeServer/data/experiments/iphone-phase0-20261211/p0` and `/d0` (`REPORT.md`).
Cut against the rows above: three mapper runs per arm instead of five; no count of tracks across each
regrip; no feature-by-feature look at fine details, only the overall figures.

**P0, in-hand poses from few pairs.** COLMAP's mapper with the pipeline's own options on pruned copies
of the saved exhaustive match databases; first solve only, no second pass. Arms: E = all pairs; A = 40
anchors spread over viewing direction (chosen from the finished solve), all 780 anchor pairs, and per
other view its 3 nearest anchors by direction and 2 time neighbours; A2 = the same with 6 and 4; C = 40
anchors evenly spaced in time, each other view to the 2 anchors before and after it in time and its 2
time neighbours. Three runs per arm.

| Case | E, all pairs | A | A2 | C, time only |
|---|---|---|---|---|
| Pairs kept (duck / `fixture_b` / `turn_a`) | 27,028 / 34,716 / 7,140 | 1,514 / 1,638 / 1,062 | 2,253 / 2,497 / 1,355 | 1,696 / 1,849 / 1,137 |
| `fixture_b` (truth): rotation median, position p90 | 0.44 deg, 5.4 mm | 0.53 deg, 3.4 to 3.6 mm | 0.38 deg, 4.8 mm | 0.46 deg, 3.4 mm |
| `turn_a` (truth): rotation median, position p90 | 0.68 deg, 7.4 mm | 0.57 deg, 6.2 mm | 0.72 deg, 7.6 mm | 0.56 to 0.66 deg, 7.1 to 7.6 mm |
| Real duck, views more than 20 degrees from the pipeline's solve | 2 views in 3 of 3 runs | none in 3 of 3 | 3 views in 2 of 3 runs | a group of 7 about 88 degrees off in 3 of 3; 6 views unregistered in 2 of 3 |

- Not refuted: with pairs chosen by known viewing direction, about 5 % of the pairs (15 % on
  `turn_a`, which has only 120 views) solved all three cases as well as all pairs did. No run split
  into several models.
- Time-only picking is not enough on real data. It matched A on both synthetic cases and failed on
  the duck in every run. The design therefore depends on knowing roughly where each view looks before
  the pairs are picked, or on another source of links that leave a view's own stretch of the
  recording. A and A2 took the direction from the finished solve, which the phone does not have; the
  follow-up below tests picking from match counts alone.
- The duck figures leave out the 18 views the pipeline itself rejects after its first pass (frames 923
  to 1039, 1459, 1956): every first solve, E included, places that group differently.
- The three runs of E scored identically on every case, so the mapper's known non-repeatability
  (section 2: one of three `fixture_b` runs 130 degrees off) did not occur, and there was no spread to
  compare against. Three runs cannot show a rare failure.
- Limits: one real object, scored against a solve of the same database and not against truth; the
  pruned pairs carry matches made by the PC's features, so the phone's own features and tracker are
  untested.

**P0 follow-up, pairs picked without poses** (same day, same data, 10 minutes of running, three runs
per arm). A rule may use a pair's match count only if that pair counts as matched. CX = C plus
expansion: each view's best-linked anchor, then the 3 anchors with the most matches to that anchor.
K = anchors picked when the match count to the latest anchor falls below a threshold (40 anchors),
otherwise as C. KX = K plus expansion; KX6 = the same with 6.

| Arm | Pairs matched (duck / `fixture_b` / `turn_a`) | `fixture_b` rotation median, position p90 | Real duck, views more than 20 degrees off |
|---|---|---|---|
| E, all pairs | 27,028 / 34,716 / 7,140 | 0.44 deg, 5.4 mm | 2 in 3 of 3 runs |
| C | 1,696 / 1,849 / 1,137 | 0.46 deg, 3.4 mm | 7 in 3 of 3 |
| **CX** | 2,025 / 2,098 / 1,202 | 0.40 deg, 3.8 mm | **none in 3 of 3** |
| K | 1,687 / 1,837 / 1,126 | 0.70 deg, 4.7 mm | about 90 in 3 of 3 |
| KX | 2,066 / 2,099 / 1,176 | 0.42 deg, 3.7 mm | 2 in two runs, 5 in one |
| KX6 | 2,500 / 2,621 / 1,395 | 0.40 deg, 3.9 mm in two runs; **104 deg in the third** | 1 or 2 in every run |

- Passed, by CX only: on the duck all 233 views registered and none more than 20 degrees off in
  3 of 3 runs; on `fixture_b` and `turn_a` (0.59 to 0.60 deg, 7.1 to 7.3 mm) it is at or better than
  all pairs. A comparison of relative rotations, which needs no alignment, confirms the duck result
  and the broken runs.
- Why C failed and CX did not: the 7 views C placed wrong were linked almost only to each other and
  their neighbours. A linked them to the earlier pass over the same side of the duck (frames 1637 to
  1691, 65 to 112 matches). CX contains none of A's 18 such links, but twice as many strong links out
  of that stretch as C (22 against 11), and that was enough.
- Anchors by appearance change (K) are worse than anchors by time on every case and break the duck.
- The mapper stays fragile. KX6 on `fixture_b`, the easiest case, gave one wholly wrong solve in
  three, with all 264 views registered in one model. Three runs cannot say how often CX would do the
  same, and the pass on the duck rests on two views (815, 822) that all pairs get wrong.
- Limits as above: one real object without truth, first solve only, matches from the PC's features.

**D0, fewer reference depth maps, and a probe before the gate.** The pipeline's own fusion, gate,
outline guard and pose alarm on saved depth maps, shape prior off. The control reproduced the
documented `fixture_b` result (F@1 0.762 and 0.386 mm against 0.764 and 0.38), and the gate replay
matched every saved `stereo_agreement.json`.

| Reference views | `fixture_b` F@1 | accuracy median / p90 | completeness p90 | stereo share | Duck stereo share |
|---|---|---|---|---|---|
| 80 (today) | 0.762 | 0.386 / 1.62 mm | 2.07 mm | 46.9 % | 14.9 % |
| 48 | 0.758 | 0.380 / 1.64 mm | 2.19 mm | 41.5 % | 12.4 % |
| 36 | 0.751 | 0.378 / 1.63 mm | 2.40 mm | 37.7 % | 11.4 % |
| 30 | 0.742 | 0.392 / 1.66 mm | 2.49 mm | 34.6 % | 9.6 % |

- Accuracy holds at 48 views. The stereo-measured share does not: minus 5.4 points on `fixture_b`,
  beyond the 3 points section 6 allows, and minus 2.5 on the duck. The rule written for this check
  applied the share limit to the duck only, so the check's own verdict was "pass at 48"; by section 6
  it is a pass on accuracy and a fail on share for `fixture_b`. 48 is the floor. `turn_a` has only 40
  views and did not change at 30 or 24 (F@1 0.646, 0.647, 0.651).
- No arm lost its stereo to the outline guard or raised the pose alarm, and every subset of 48, 36, 30
  and 24 views gave the full set's decision at the gate.
- The probe of 6 or 8 views failed. Share of 20 draws whose decision differed from the full set's:
  `fixture_b`, `turn_a`, the in-hand duck and `camera_orbit` 0 %; `focus_cap8` (refused at 0.805 mm)
  15 to 95 %; `stationary_baseline` (refused at 1.143 mm) 100 %. The cause is the 200-point minimum:
  on those two cases such a probe has a median of 72 to 234 distinct points, and below 200 the rule
  uses the depth. All 33 probes of
  `focus_cap8` that reached 200 points refused. 5.5 now sets the probe at 24 views.
- Limit: the saved maps were computed with the full pool of source views. This shows what the fusion
  loses with fewer reference views, not what maps computed on the phone from fewer sources look like.

### 7.2 First slice of X on the phone: memory limit and stereo rate (2026-12-12)

The first slice of X is a separate app, "SF Probe" (`Probe/`, bundle id `com.scanforge.probe`,
installed next to ScanForge by `scripts/install-probe.sh`; `Probe/README.md` has the details). It
measures the per-app memory limit, with and without the increased-memory-limit entitlement, and the
GPU rate of the stereo inner loop in bursts and over three sustained rounds of 6 minutes with the
thermal state. Its unit is one evaluation = one (pixel, plane hypothesis, source image) triple with a
36-tap window, which is the window the PC uses today (11 x 11 at every other pixel, `window_step` 2);
a reference view of the plan needs about 123 million of them under the assumption of
8 hypotheses per pixel per iteration, 5 sources and 4 iterations, so 2.0 to 2.5 s per view needs
about 50 to 60 million evaluations per second, sustained. It compiles in CI (`probe-build.yml`) and
was reviewed once across providers. This first slice did not time the networks; 7.3 adds LightGlue
and EdgeTAM.

It ran on the user's iPhone 16 Pro Max on 2026-12-12 (iPhone17,2, iOS 27.2.1, A18 Pro GPU, release
build of 3669bab, tests started from the Mac). The phone was out of its case and on the USB cable,
so charging; the room temperature was not recorded. Logs: `Probe/results/20261212-iphone17,2/`;
`python3 Probe/summarize.py <logs>` prints them. All figures in this section are Measured, on the
phone.

Memory, app without the entitlement:

| | MB |
|---|---:|
| Physical memory | 7,622 |
| Limit estimate at launch (available + footprint) | 3,376 |
| Allocated and written by the test (it stops 400 MB short on purpose) | 2,944 |
| Peak footprint | 2,959 |
| Footprint at the first of two memory warnings | 2,701 |

- The app was not stopped, so 2.9 GB is usable; it is a tested lower bound, not the point at which
  iOS ends the app.
- X's line "under 3.5 GB usable" is missed without the entitlement: the limit is 3.4 GB and the
  warnings start at 2.7 GB. 5.10's allocation was 2.5 GB, 0.2 GB below the warning level; it is
  now 2.35 GB, 1 GB under the limit, as section 6's device gate asks.
- With the entitlement ("SF Probe Big"): not measured. The app could not be signed because Xcode on
  the Mac was no longer signed in to the developer account. Open until the user signs in again.

GPU, stereo inner loop: 1600 x 1200, 767,972 object pixels (40 %), 5 sources. Rates are million
evaluations per second of wall clock; the GPU was busy for more than 99.9 % of it. A reference view
is 122.9 million evaluations.

| Run | Rate | Thermal state | Seconds per reference view |
|---|---|---|---|
| Burst 10 s, 8 hypotheses, 36 taps | 448 | nominal | 0.27 |
| Burst 10 s, 1 hypothesis, 36 taps | 471 | nominal | |
| Burst 10 s, 8 hypotheses, 121 taps (full 11 x 11) | 135 | fair | 0.91 |
| Pure bilinear sampling, 10 s | 34,600 taps | fair | |
| Sustained 6 min, round 1 | 340 mean; first 30 s 453, last 30 s 308, worst 5 s 275 | serious from 38 s | 0.36 mean, 0.45 worst |
| Round 2, after a 60 s pause | 319 mean; 403, 305, 303 | serious | 0.38 mean, 0.41 worst |
| Round 3, after a 60 s pause | 314 mean; 395, 305, 301 | serious | 0.39 mean, 0.41 worst |

- No command buffer failed. The thermal state went to "serious" 38 s into the first sustained round
  and stayed there to the end, the pauses included; it never reached "critical", X's fail line.
- The rate falls by about 30 % within two minutes (448 to about 305) and then holds flat through 18
  minutes of load. An earlier attempt, cut off after 4 minutes because the app left the foreground,
  shows the same course (394 in the first minute, then 326 to 328).
- The budget needs 50 to 60. Hot, the phone delivers about 300, five to six times the need; the
  worst 5 s window is 4.6 times the need.
- Both windows move the same number of taps (448 x 36 = 16.1 and 135 x 121 = 16.3 thousand million
  per second), about half the pure-sampling rate: the kernel is limited by texture reads, two per
  tap.
- The full 121-tap window was only measured as a burst. If it throttles like the 36-tap kernel (to
  0.68 of the burst rate; Estimated), a view takes about 1.3 s, still inside 2.0 to 2.5 s.

What this does not show:

- The images are synthetic and the hypotheses random. It is the sample-and-correlate arithmetic of
  the matching, without propagation, the geometric consistency pass, filtering, fusion or reading
  crops from disk. "Seconds per reference view" here is that arithmetic alone, not 5.10's "all
  included".
- Nothing else ran on the phone. In a scan the networks and the pose solver heat the phone before
  stereo starts, and they share the memory.
- One phone, out of its case, charging, one evening.
- X's line "stereo kernel below 1/50 of the 5080" needs the same kernel timed on the 5080. Not done;
  the direct comparison with the budget above made it less urgent, and D needs it for its
  conversion table.

What it changes:

- "Five to six times the need" is against the plan's reduced recipe (5 sources, 4 iterations,
  object pixels only, 123 million evaluations per view). The PC's recipe is larger: 12 sources and
  5 + 3 iterations on a crop of up to 1100 px. With the same 8 hypotheses, at the hot rate of 305
  (Estimated from the measured rate):

  | Recipe per reference view | Million evaluations | Seconds, hot |
  |---|---:|---:|
  | Plan: 768,000 object pixels, 5 sources, 4 iterations | 123 | 0.40 |
  | PC sources and iterations, object pixels of a 1100 px crop (40 %, 484,000) | 372 | 1.2 |
  | PC sources and iterations, every pixel of that crop (1.21 million) | 929 | 3.0 |

  So the measured margin is what lets the phone keep the PC's sources and iterations on object
  pixels inside 2.0 to 2.5 s per view; it is not room to spare on top of the PC's recipe.
- The PC needs about 3 to 4 s per view on the 5080 for this stage (292 to 450 s for 80 to 120
  crops), which is no faster than the phone's estimate in the table's last row. That cannot be the
  two GPUs' evaluation rates. The likely reason (an inference, not measured): COLMAP propagates in
  sweeps, one line of pixels at a time, so its time follows the sweep order and not the GPU's rate;
  `mvs.py` notes that a second process gave no gain. If so, the "100 to 150 times less GPU work" of
  5.5, which was scaled from COLMAP's time, overstates the reduction needed by a method that works
  on all pixels at once, as checkerboard propagation does and as this kernel was run. The same
  kernel on the 5080 would turn this into a number.
- The floor of 48 reference views was set by time. At the plan's recipe the matching for 80 views
  takes about 32 s of the 120 s, and at the PC's sources and iterations on object pixels about 96 s,
  so today's 80 views, which D0 showed keep 2.5 to 5.4 points more of the surface, are within reach
  as far as this kernel goes. Whether the whole stage fits is for a real PatchMatch in Metal on real
  crops to show.
- Of the two stereo candidates, D-A (hull-seeded PatchMatch in Metal) no longer needs a large cut
  in work to be affordable; D-B's 20 times fewer samples are not needed for time.
- Memory is now the tighter constraint. Without the entitlement the design has to stay under the
  warning level of about 2.7 GB, and under 2.35 GB to pass section 6's gate, or the entitlement
  has to add room; that measurement is the open one.
- The tests were started from the Mac without touching the phone, so further phone measurements
  need the phone plugged in and unlocked, the Mac awake, and nothing else from the user.
  `scripts/run-probe.sh` wraps the commands that were used; it ran for the first time in 7.3.

### 7.3 Second slice of X: the matcher and the mask tracker on the phone (2026-12-13)

SF Probe gained a model loader and two steps: `models` times any Core ML model on inputs of zeros,
and `edgetam` times the mask tracker's four models and then tracks frames back to back for 60 s
(`Probe/README.md`). LightGlue was converted to Core ML from the weights the PC uses
(`server/scripts/phone_models/`, interface in `LIGHTGLUE_CONTRACT.md`): the network up to, but
without, the final assignment; one pair per call; one package per keypoint count (256, 512 and
1,024 a side), in half and in single precision; and, for comparison, packages that accept a set of
keypoint counts with 1, 4 or 16 pairs per call. EdgeTAM is the community port the app already
carries, at its pinned revision. Same phone as 7.2, iOS 27.2.1, on the USB cable, Low Power Mode
off, build of 9118642, started from the Mac. Logs:
`Probe/results/20261212-iphone17,2/probe/probe-20261212-235025-624f.json` (matcher) and
`Probe/results/20261213-iphone17,2/probe/probe-20261213-000043-69a8.json` (tracker). Figures are
Measured on the phone unless marked.

**What these are not.** They are times, not results: the inputs were zeros and a synthetic image.
Whether the converted matcher's matches are right was checked afterwards, on a Mac and then on the
phone (7.4): right in single precision and in half precision on the GPU, below the line on the
Neural Engine. A
call's time is the network alone, without building its inputs, the assignment after it or
geometric verification.

Matcher, milliseconds per call (median; 30 calls for the half-precision fixed sizes, 20 for the
others; the 90th percentile lies within 2 % of the median for the half-precision fixed sizes and
within 4 % for the single-precision ones). The time is the prediction call alone, on the same
inputs every time; reading the outputs is not in it:

| Package | GPU (`cpuAndGPU`) | Neural Engine (`cpuAndNeuralEngine`) | Core ML's choice (`all`) |
|---|---:|---:|---|
| Half precision, 256 keypoints a side | 13.1 | 4.5 | 4.5, on the Neural Engine |
| Half precision, 512 | 29.0 | 15.9 | 15.9, Neural Engine |
| Half precision, 1,024 | 64.5 | 58.6 | 58.3, Neural Engine |
| Single precision, 512 | 37.0 | not run | 37.0, stays on the GPU |
| Single precision, 1,024 | 104.5 | not run | 119.2, GPU |
| Half precision, selectable counts, 1 pair at 512 | 30.0 | not run | 39.6, GPU |
| The same, 4 pairs per call | 206.0 (51.5 per pair) | not run | 219.2, GPU |
| The same, 16 pairs per call | 705.4 (44.1 per pair) | not run | 774.5, GPU |

- The thermal state went from nominal to fair during this run, so these are not hot rates.
- The Neural Engine takes the fixed-size half-precision packages: 700 of 748 operations are planned
  on it, and the other 48 have no device in Core ML's plan. A load for the Neural Engine takes
  1.2 to 1.7 s, the second time as well; one first load took 9 s (1,024 under `all`). It takes
  neither single precision nor the packages with selectable counts: under `all` those ran on the
  GPU, and under `all` each load of a selectable-count package took 16 to 35 s, against under 1 s
  on the GPU setting.
- More pairs per call do not pay on this GPU: 4 pairs cost 6.9 times one pair, 16 pairs 23.5 times.
  The phone matches one pair per call.
- Memory: at most 101 MB while timing a half-precision fixed-size package, 161 MB for single
  precision at 1,024, 341 MB with 16 pairs per call.

Against the 80 s of 5.4 (Estimated: the times above multiplied over the pair lists of the PC test
sets, where the larger side of a pair falls into the sizes 256 / 384 / 512 / 768 / 1,024 for
71 / 966 / 847 / 141 / 0 duck pairs and 8 / 60 / 213 / 1,611 / 206 `fixture_b` pairs):

| | duck, 2,025 pairs | `fixture_b`, 2,098 pairs |
|---|---:|---:|
| Budget per pair: nothing / the skeleton matched while recording | 39.5 / 64.3 ms | 38.1 / 60.7 ms |
| Neural Engine, half precision, the three measured sizes (a pair padded up to the next one) | 18.5 ms, 37 s | 52.8 ms, 111 s |
| Neural Engine, five sizes, as measured on 900 real pairs (7.4: 5.6 / 9.4 / 16.9 / 35.4 / 68.0 ms) | 14.2 ms, 29 s | 35.9 ms, 75 s |
| GPU, half precision, the three measured sizes | 30.9 ms, 63 s | 59.7 ms, 125 s |
| GPU, five sizes, as measured on 900 real pairs (7.4: 16.2 / 21.2 / 29.3 / 48.1 / 70.8 ms) | 26.3 ms, 53 s | 47.5 ms, 100 s |
| GPU, single precision (512 and 1,024 measured) | 41.7 ms, 84 s | 95.5 ms, 200 s |

- The two five-size rows use the times of the later run on real pairs (7.4), which replaced
  interpolated ones (they had given 28 and 71 s on the Neural Engine, 52 and 95 s on the GPU). In
  that run the GPU's calls came out 1 to 24 % slower than in the table above (16.2 against 13.1 ms
  at 256, 70.8 against 64.5 at 1,024): 27 s of calls back to back, during which the phone went from
  nominal to fair, and the later calls were the slower ones.
- On the Neural Engine in half precision, with five package sizes, the matcher's own time fits the
  80 s on both scans without any pair matched while recording: 29 s for the duck, 75 s for
  `fixture_b`. But its matches there do not meet the line set for them (7.4), so this is not the
  design.
- In single precision on the GPU, which was 5.9's design, `fixture_b` needs 200 s, 2.5 times the
  budget. So the matcher fits only in half precision, and experiment H's question, whether half
  precision changes the result, decides the design (7.4).
- In half precision on the GPU, with five package sizes, the duck takes 53 s and `fixture_b`
  100 s. `fixture_b` is then 20 s over unless the skeleton is matched while recording (its budget
  per pair is then 60.7 ms against 47.5) or stereo gives up time it does not need (5.10). This is
  the design (7.4).
- Standing (5.4, about 4,500 pairs in 55 s, 12 ms per pair), on the GPU: a pair costs 13 to 16 ms
  at up to 256 keypoints a side, 21 ms at up to 384 and 29 ms at up to 512, and standing views
  carry a median of 230 to 406. With every frame capped at 256 keypoints the pairs take 59 to 73 s,
  at 384 about 95 s, at 512 about 132 s (Estimated). So on the GPU standing does not fit its 55 s at
  any of these caps with 4,500 pairs: it needs up to a quarter fewer pairs at a cap of 256, or more
  of the pairs matched while recording. (On the Neural Engine it would take 25, 42 and 76 s.) Before
  these measurements the estimate of 30 to 80 ms per pair left it two and a half to seven times
  over. PS has to show what the poses tolerate.

Mask tracker (EdgeTAM), milliseconds, median of 50 calls:

| Setting | Image encoder | Propagator | One tracked frame: both, with packing inputs and reading outputs | Frames back to back for 60 s |
|---|---:|---:|---:|---|
| GPU (`cpuAndGPU`, the setting in the port's contract) | 44.9 | 103.3 | 152.2 | 4.4 per second (frame median 222 ms) |
| Core ML's choice (`all`) | 24.4 | 43.2 | 73.1 | not run |
| Neural Engine (`cpuAndNeuralEngine`) | 17.1 | 43.3 | 62.0 | 13.8 per second (frame median 72.5 ms; first 30 s 13.9, last 30 s 13.7, worst 5 s 13.5), **but every one of its 829 masks failed the acceptance check; see below** |

- The initializer, used once per seed, takes 37 / 23 / 25 ms on the three settings and the memory
  encoder 13 / 6 / 6 ms. The image encoder on the CPU alone takes 57 ms.
- The phone was at "serious" for the whole run, heated by an earlier try that the run script cut
  short. That try's per-model times, taken at "fair", are within 2 % of these, so the single calls
  were no slower at "serious". Back to back it is different: a frame took 222 ms on the GPU setting
  against 152 ms for the two calls timed singly (46 % more; worst 5 s 3.2 frames per second), and
  the propagator on the Neural Engine 51 ms against 43 (18 % more). Whether that is heat or the
  missing pauses between calls is not settled: on the cool phone a frame back to back took what
  the two calls take singly for 20 s (second run, below), but a 60 s run then lost more than half
  its rate after 25 s with the thermal state still nominal (the 60 s run, further below).
- Peak memory of the step: 627 MB, reached on the GPU setting while its models were timed singly;
  at least 472 MB during the back-to-back run on the Neural Engine setting.
- **On the Neural Engine the tracker's output was not usable in this run.** The test applies the
  app's own acceptance check to every tracked frame (predicted overlap at least 0.5, object score
  above 0, mask area within bounds, all values finite). On the GPU setting 0 of 262 frames failed
  it; on the Neural Engine 829 of 829 did, on the same image from the same seed. Which condition
  failed was not logged in this run; the second run (below) logged it: the masks are empty. So
  13.8 frames per second is the speed of the arithmetic, not of a
  working tracker. The port's contract names the GPU setting
  (`server/scripts/edgetam/edgetam_contract.json`), and its masks were checked there only.
- 5.2 plans masks at about 5 Hz and on every keyframe. The one setting whose masks passed, the
  GPU, reaches 4.4 frames per second on the hot phone and 6.4 on the cool one for 20 s (second
  run, below), with the GPU doing nothing else; no rate above 4.4 has been held for a minute (the
  60 s run, further below). Section 3's estimate was 35 to 60 ms per frame on the 17 Pro Max;
  measured on the GPU it is 151 to 222 ms.

Second tracker run, the phone cool (2026-12-13 midday; build of a4857f6, 10 calls per model, 20 s
back to back, thermal state nominal throughout, Low Power Mode off; log
`Probe/results/20261213-iphone17,2/probe/probe-tracker-1.json`). The test now logs what the
acceptance check saw:

| Setting | First mask, from the point (predicted overlap / area of 65,536 / object score) | Frames back to back for 20 s | Masks failing the check | A tracked mask (overlap / area / object score) |
|---|---|---|---:|---|
| GPU (`cpuAndGPU`) | 0.994 / 26,598 / 24.8 | 6.4 per second (frame median 151 ms, 90th percentile 170; worst 5 s 5.9) | 0 of 129 | last: 0.997 / 26,656 / 5.1 |
| Neural Engine (`cpuAndNeuralEngine`) | 0.995 / 26,602 / 25.2 | 16.0 per second (frame median 62.3 ms) | 321 of 321 | first counted: 0 / 0 / -1.8; last: 0 / 0 / -1.6 |
| Core ML's choice (`all`) | 0.995 / 26,602 / 25.2 | not run | | |

- On the Neural Engine the first mask is right and every counted tracked mask is empty: area 0,
  object score below 0, no value that is not finite. The model says "no object". So the image
  encoder and the initializer work there; the fault is in the propagator or in the memory encoder,
  whose output the first mask does not show. The six frames right after the first mask are not
  counted by the test, so whether the very first tracked mask is already empty is not known.
- On the GPU with the phone cool a frame back to back takes 151 ms, which is what the image encoder
  (44.7 ms) and the propagator (101.4 ms) take singly. That is 6.4 frames per second and 5.9 in the
  worst 5 s, against 4.4 on the hot phone the night before. But this run lasted 20 s and its last
  5 s were its slowest (6.7, 6.6, 6.6, then 5.9 per second), so it does not show a rate the phone
  holds; the 60 s run further below fell to 3.2. On these two settings the per-model times repeat
  the first run's within 2 %.
- Peak memory of the step 592 MB.

Which model fails: the four models on different units each, on the Mac (2026-12-13; MacBook Air
M2 through the test app's command-line build, so the M2's Neural Engine, not the phone's; 10 s per
mix; the test now also logs the six frames right after the first mask; log
`Probe/results/20261213-mac-m2/probe-cli-tracker-mix-mac.json`). Measured, on the Mac:

| Image encoder / initializer / memory encoder / propagator | Masks failing the check | Frames per second | Encoder / propagator, ms |
|---|---:|---:|---|
| Neural Engine / Neural Engine / Neural Engine / Neural Engine | 136 of 136 | 13.6 | 13.5 / 58.6 |
| Neural Engine / Neural Engine / Neural Engine / **GPU** | 0 of 97 | 9.7 | 13.6 / 88.5 |
| GPU / GPU / GPU / **Neural Engine** | 97 of 97 | 9.7 | 42.1 / 59.8 |
| Neural Engine / Neural Engine / GPU / Neural Engine | 136 of 136 | 13.5 | 13.6 / 58.7 |
| Neural Engine / GPU / GPU / GPU | 0 of 97 | 9.7 | 13.6 / 88.4 |
| Core ML's choice for all four | 0 of 77 | 7.6 | 13.6 / 115.4 |

- The propagator is the model that goes wrong on the Neural Engine. With it there every mask is
  empty from the first tracked frame on, whatever the other three run on; with it on the GPU every
  mask passes, also when the other three run on the Neural Engine. The empty masks carry the same
  values as on the phone (object score about -1.6 at the end, area 0).
- Under Core ML's own choice the Mac's masks pass, with a propagator time (115 ms) that says it did
  not run on the Neural Engine.

The same mixes on the phone (2026-12-13 afternoon; iPhone 16 Pro Max, build of 4d9a275, 10 s per
mix, thermal state nominal throughout, Low Power Mode off; log
`Probe/results/20261213-iphone17,2/probe/probe-tracker-mix-1.json`). Measured, on the phone:

| Image encoder / initializer / memory encoder / propagator | Masks failing the check | Frames per second over 10 s | Encoder / propagator, ms |
|---|---:|---:|---|
| Neural Engine / Neural Engine / Neural Engine / Neural Engine | 160 of 160 | 16.0 | 16.9 / 43.1 |
| Neural Engine / Neural Engine / Neural Engine / **GPU** | 0 of 78 | 7.8 | 23.1 / 102.4 |
| GPU / GPU / GPU / **Neural Engine** | 79 of 79 | 7.8 | 50.1 / 73.2 |
| Neural Engine / Neural Engine / GPU / Neural Engine | 160 of 160 | 16.0 | 16.9 / 43.1 |
| Neural Engine / GPU / GPU / GPU | 0 of 78 | 7.7 | 23.1 / 103.0 |
| Core ML's choice for all four | 154 of 154 | 15.3 | 19.9 / 43.0 |

- The phone agrees with the Mac: the propagator is the model that goes wrong on the Neural Engine,
  from the first tracked frame on (the six frames after the first mask are now logged: all empty
  with the propagator there, all right with it on the GPU). The image encoder, the initializer and
  the memory encoder are right on the Neural Engine.
- Core ML's own choice fails on the phone: it puts the propagator on the Neural Engine. It is not
  a way to get a working tracker.
- With the propagator on the GPU and the other three on the Neural Engine every mask passes, at
  7.8 frames per second over these 10 s (frame 128 ms), against 6.4 with everything on the GPU.
- What is wrong inside the propagator on the Neural Engine is not known. A conversion that keeps
  it right there would bring 16 frames per second (the propagator takes 43 ms there against 102).

The working mix for 60 s (propagator on the GPU, the other three on the Neural Engine; same
afternoon, thermal state nominal throughout; log `probe-tracker-mix-2.json` in the same folder).
Measured, on the phone:

| Seconds after launch | 10 | 15 | 20 | 25 | 30 | 35 | 40 to 65 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frames per second in the 5 s before | 7.8 | 7.8 | 7.8 | 6.7 | 3.8 | 3.3 | 3.2 to 3.3 |
| Frame, ms | 129 | 129 | 129 | 150 | 266 | 305 | 305 to 316 |

- All 281 masks pass. Over the minute: 4.7 frames per second; first 30 s 6.2, last 30 s 3.2.
- **The rate does not hold.** After about 20 s the frame time climbs from 129 ms to about 310 ms
  and stays there. The image encoder stays at 24 to 25 ms (90th percentile 25), so it is the
  propagator on the GPU that slows: median 132 ms over the run, 90th percentile 285, against 102
  at the start. The phone reported "nominal" the whole time, Low Power Mode was off and the app
  stayed in the foreground; nothing in the log changes at that moment. The cause is not known.
- Seen together: with everything on the GPU the hot phone held 4.4 per second for a minute (first
  run); the cool phone gave 6.4 for 20 s and was slowing at the end (second run); the mix gave 7.8
  for 20 s and then 3.2. **No setting with right masks has been shown to hold the 5 per second of
  5.2**, and what the GPU gives after the first 20 s (3.2 to 4.4) is below it.
- These runs push frames back to back. The app would ask for one mask every 200 ms, which leaves
  the GPU idle for about half of the time (the propagator takes 102 ms); whether the rate then
  holds is the open question. The test can now pace frames (`rate=5`) and logs the two models' times every 5 s; the
  run is prepared (the mix paced at 5 Hz for 120 s; everything on the GPU back to back for 60 s as
  the control; the mix at 3 Hz if 5 does not hold) and has not happened: the phone locked itself
  again and was then disconnected.

What this does not show:

- That the matcher's matches are right; for the tracker on the Neural Engine the run shows the
  opposite (above).
- Hot rates for the matcher, minutes of load on the Neural Engine, or the Neural Engine shared by
  tracker, feature network and matcher while the camera records. ALIKED is not converted or timed.
- The work around each matcher call: building the inputs, the assignment, verification.
- The sizes 384 and 768 were not in this run; they were measured later, on real pairs (7.4).
- One phone, charging, one evening. The limit with the entitlement is still open (7.2).

What it changes:

- The matcher's design is now: half precision, one pair per call, one fixed-size package per
  keypoint size (five sizes, about 25 MB each), each pair padded up to the next size. On the GPU
  its matches are as close to the PC's as half precision is anywhere (on a Mac and on the phone,
  7.4) and its time is 53 to 100 s for the two test scans. On the Neural Engine it is faster
  (29 to 75 s) and would leave the GPU free, the separation 5.2 asks for, but there it
  reproduces fewer of the PC's matches than the line allows, on the phone as on the Mac (7.4).
- The tracker is open again. Its propagator gives right masks only on the GPU, the unit stereo and
  the Metal kernels need. The best setting found (propagator on the GPU, the rest on the Neural
  Engine) gives 7.8 frames per second for 20 s and 3.2 after that, back to back; nothing with right
  masks has held the 5 Hz of 5.2 for a minute. The ways out, in order of cost: the same setting
  paced at 5 Hz, if the pauses keep the GPU fast (prepared); a conversion of the propagator that
  is right on the Neural Engine (16 frames per second there); masks at a lower rate, about 3 Hz,
  with propagation between; another tracker. Since 2026-12-17 the tracker's masks no longer have to
  be final: 5.6's two-step design asks the small tracker only to keep hold of the object, and cuts
  the frames that count with a larger image model.
- Two causes to test first, both on the Mac, where the failure is the same (suggested by the
  segmentation-speed thread's partners; not verified). For the empty masks: half-precision overflow
  inside the propagator's attention. The padding bias is an input the test sets to -10,000, so the
  test repeats the run with a smaller bias (-100), and separately hands the Neural Engine a memory
  bank already filled by the GPU, where no slot is padded. For the drop after 20 s: the GPU's clock
  stepping down under a power budget, or memory allocated per frame that grows; Xcode's GPU
  counters and allocation trace on the 60 s run show which.
- The next checks: the tracker paced at 5 Hz for two minutes; ALIKED converted and timed; the
  whole real pair lists timed on the warm phone with the work around each call. Solves are judged
  over several verification draws, because one draw cannot judge the duck (`networks/REPORT.md`).
- 5.10's estimate for the matcher (30 to 80 ms per pair) is replaced by the table above.
- `scripts/run-probe.sh` ran both tests. Its check whether the app is still running reported a
  running app as stopped and restarted it, twice; fixed in 94dbf55.

### 7.4 The converted matcher against the PC's matches (2026-12-13, on a Mac, then on the phone)

`server/scripts/phone_models/check_lightglue.py` ran the fixed-size packages with coremltools on a
MacBook Air M2 on 300 pairs from each of the three test sets (duck, `fixture_b`, `turn_a`; drawn
with a fixed seed), each pair padded to the smallest of 256 / 512 / 1,024, and compared the matches
with the PC's single-precision matches for the same pairs. The lines were set before the run.
Table and details: `server/scripts/phone_models/CHECK-RESULTS.md`. Measured, on the Mac.

| Configuration | PC matches reproduced | Matches not in the PC's | Pairs agreeing on kept or dropped (15-match rule) | Line | Verdict |
|---|---|---|---|---|---|
| Single precision, CPU | 99.99 to 100 % | 0 to 0.01 % | 100 % | 99.5 % reproduced | passes |
| Half precision, GPU | 99.06 to 99.32 % | 0.67 to 0.89 % | 100 % | 98.5 % reproduced, 99.5 % of pairs | passes |
| Half precision, Neural Engine | 97.50 to 98.53 % | 1.59 to 2.57 % | 99.0 to 99.7 % | the same | fails |

- The conversion and the host steps around the network are right: in single precision 1 match of
  97,131 differs. Padding a pair into a larger package gave the same matches; a pair with very
  unequal keypoint counts gave the PC's matches.
- Half precision on the GPU loses as much as half precision did on the PC's GPU (99.2 to 99.4 %
  there). The PC's own batched matcher reproduces 99.1 to 99.6 % of COLMAP's matches, so this is
  inside what the PC pipeline already lives with.
- On the Neural Engine the loss is two to three times larger, and 3 of 300 pairs change sides of
  the 15-match rule on two cases. At load Core ML logged that compiling for the Neural Engine had
  failed, while its plan still assigned the operations to it and the calls ran faster than on the
  GPU; what ran where is unsettled. It is the M2's Neural Engine, not the phone's.
- Whether a loss of this size moves poses is not known. On the PC the whole network in half
  precision, which reproduced only 95.2 to 97.9 %, stayed inside the bounds on `fixture_b` and
  `turn_a`, the two cases every arm passed, and the duck could not judge any arm (7.3's source,
  `networks/REPORT.md`). So this line is a caution, not a measured harm.
- The test app can run saved real inputs and keep the outputs (step `replay`, with
  `replay_pack.py` and `replay_score.py` in `server/scripts/phone_models/`). Through that path on
  the Mac, 40 pairs per case gave what coremltools gives on the same pairs: single precision
  100 %, GPU 98.6 to 99.2 %, Neural Engine 97.7 to 98.4 %.

**On the phone** (2026-12-13 midday, iPhone 16 Pro Max, build of 12a725b, thermal state nominal,
Low Power Mode off). The half-precision packages for 256 / 512 / 1,024 keypoints ran 40 pairs from
each test set through the `replay` step on the phone's GPU and on its Neural Engine; the outputs
were scored on the Mac against the PC's matches, with the same two lines. Logs and score:
`Probe/results/20261213-iphone17,2/probe/probe-replay-lg-2.json` and `out-replay-lg-2/`. Measured.

| Setting on the phone | PC matches reproduced (duck / `fixture_b` / `turn_a`) | Matches not in the PC's | Pairs agreeing on kept or dropped | Verdict |
|---|---|---|---|---|
| Half precision, GPU | 99.06 / 99.08 / 99.06 % | 0.86 to 1.15 % | 40 / 40 / 39 of 40 | first line passes; second line not judged by 40 pairs (below) |
| Half precision, Neural Engine | 97.69 / 98.26 / 98.46 % | 1.56 to 3.26 % | 40 / 40 / 39 of 40 | fails the first line on all three sets |

- The phone gives what the Mac gives. On the same pairs its Neural Engine is within 0.11 points of
  the Mac's on every set, its GPU within 0.5 points. So the Mac's check of 300 pairs per set stands
  for the phone as far as 40 pairs can show, and the Neural Engine's larger loss is the phone's
  too, not an oddity of the Mac's compile error.
- The second line cannot be judged with 40 pairs: one pair is 2.5 %, and the line is 99.5 %. One
  pair did change sides, `turn_a` pair 467: the PC has 14 matches (dropped by the 15-match rule),
  the phone's GPU 16 and its Neural Engine 15 (kept). On the Mac's GPU no pair of 900 changed
  sides. The run of 300 pairs per set on the phone followed (below).
- Times on real pairs, median per call: GPU 13.7 / 26.8 / 64.2 ms at 256 / 512 / 1,024 keypoints,
  Neural Engine 4.5 / 16.1 / 58.7 ms. They equal 7.3's times on zeros (13.1 / 29.0 / 64.5 and
  4.5 / 15.9 / 58.6), so 7.3's totals hold for real inputs.
- A first load takes 0.2 s for the GPU and 4.8 to 7.6 s for the Neural Engine (1.4 s the second
  time). Peak memory of the step 274 MB. No package was refused on either setting.
- Not shown by this run: the sizes 384 and 768, and a sample large enough for the second line.
  Both follow below.

**Five package sizes, 300 pairs per set, on the Mac** (2026-12-13; packages for 384 and 768
keypoints added, every pair padded to the smallest of the five sizes that holds it; through the
test app's command-line build on the MacBook Air M2; log and score in
`Probe/results/20261213-mac-m2/`). Measured, on the Mac:

| Setting on the Mac | PC matches reproduced (duck / `fixture_b` / `turn_a`) | Matches not in the PC's | Pairs agreeing on kept or dropped | Verdict |
|---|---|---|---|---|
| Half precision, GPU | 99.02 / 99.24 / 99.26 % | 0.67 to 0.97 % | 300 / 300 / 300 of 300 | passes both lines |
| Half precision, Neural Engine | 97.56 / 98.31 / 98.52 % | 1.64 to 2.54 % | 299 / 297 / 297 of 300 | fails both lines |

- The five-size design gives the same agreement as the three sizes did: the two added packages
  change nothing in the matches. On the Neural Engine 7 pairs of 900 change sides of the 15-match
  rule, all within 3 matches of it; on the GPU none.
- Median time per call on the Mac at 256 / 384 / 512 / 768 / 1,024 keypoints: GPU 12.1 / 15.5 /
  22.6 / 36.9 / 55.3 ms, Neural Engine 5.2 / 9.8 / 18.0 / 34.8 / 60.8 ms. On the Mac's GPU the two
  new sizes lie below the straight line between their neighbours (384 a third of the way from 256
  to 512, 768 under half of the way from 512 to 1,024), so 7.3's interpolated times for the phone
  are, if anything, high. The phone's own times are below.

**Five package sizes, 300 pairs per set, on the phone** (2026-12-13 afternoon; the same 900 pairs
and packages through the `replay` step on the iPhone 16 Pro Max, build of 4d9a275; thermal state
nominal at the start, fair from 34 s on; Low Power Mode off; log
`Probe/results/20261213-iphone17,2/probe/probe-replay-lg-300b.json`, score in
`out-replay-lg-300b/`). Measured, on the phone:

| Setting on the phone | PC matches reproduced (duck / `fixture_b` / `turn_a`) | Matches not in the PC's | Pairs agreeing on kept or dropped | Verdict |
|---|---|---|---|---|
| Half precision, GPU | 99.02 / 99.26 / 99.30 % | 0.75 to 0.88 % | 300 / 300 / 299 of 300 | passes both lines |
| Half precision, Neural Engine | 97.59 / 98.28 / 98.49 % | 1.54 to 2.26 % | 298 / 297 / 297 of 300 | fails both lines on every set |

- **This decides the matcher: it is built for the phone's GPU, in half precision, with five
  package sizes.** There it reproduces the PC's matches as well as half precision does on the PC's
  own GPU (99.2 to 99.4 %), and one pair of 900 changes sides of the 15-match rule (`turn_a` pair
  253: 14 matches on the PC, 15 on the phone).
- The Neural Engine stays the faster option that does not meet its line. Eight pairs of 900 change
  sides there, six of them the same pairs as on the Mac's Neural Engine. Whether its loss moves
  poses could only be shown by solving whole scans from its matches, which has not been done.
- Median time per call at 256 / 384 / 512 / 768 / 1,024 keypoints (248 / 213 / 154 / 254 / 31
  calls): GPU 16.2 / 21.2 / 29.3 / 48.1 / 70.8 ms, Neural Engine 5.6 / 9.4 / 16.9 / 35.4 / 68.0 ms.
  These are the times behind 7.3's five-size totals: 53 s for the duck and 100 s for `fixture_b`
  on the GPU. The GPU's 27 s of calls ran back to back; the last third of them took about a sixth
  longer than the first hundred.
- A first load takes under 0.2 s for the GPU and 5.3 to 9.2 s per package for the Neural Engine
  (1.6 s the second time). The pack of 928 MB took 34 s to copy to the phone and 4 s to unpack.
- Peak memory 989 MB, of which about 900 MB were there when the step began, right after the pack
  was unpacked; it fell to 59 MB by the end of the GPU setting. The step reads its input file
  mapped, so this looks like the unpacking, not the matcher; not looked into.
- A first try of this run stopped being valid after 611 pairs: the app left the foreground 30 s
  after it had become active. The phone was unlocked right after; the cause is not in the log. The
  repeat ran through.
- Not shown: the work around each call; a hot phone; whole pair lists in one go.

## 8. Roadmap

Effort is weeks of focused agent-led work with one human tester; calendar time will be longer. All
durations are allocations. The total is about 18 to 24 weeks if the gates pass. These week counts are
too long (2026-12-11, note on effort in section 7): the first two checks took minutes where the table
said days. Each phase is sized again from real run times before it starts.

| Phase | Work | Gate | Effort |
|---|---|---|---|
| **0. Decide** | Section 7 | G0 per scan kind, provisional | 4 to 5 weeks |
| **1A. Portable core on the Mac** | Deterministic solver, Core ML models, Metal kernels for hull, stereo, fusion; command-line tool on recordings; golden-vector tests | G1: Mac results equal the lab profile within the margins on both suites | 4 to 5 weeks |
| **1B. App shell and two thin slices on the phone** (parallel to 1A) | The app changes of 5.9. Slice 1: a standing object, hull only (capture, masks, poses, consensus, hull, mesh, support classes, viewer). It exercises most of the object core and pairs with the PC. Slice 2: a room scan from Record to offline viewer | G1B: the hull-only model within the margins of the PC's outline shape on the same recording, recorded without drops; the room's taped distances within 1 %; time, peak memory and heat logged. First end-to-end times on the device | 3 to 4 weeks |
| **2. Object core on the phone, replay** | iOS build of the core; replays of stored recordings at capture rate | G2: ten replays finished inside 360 s after the recording, inside the memory limit, output equal to the Mac's | 3 to 4 weeks |
| **3. Live in hand and standing** | Streaming front end, guidance, early refusal. Experiment L: replay prefixes of real scans through the live tracker, freeze each stop / continue / refuse decision, compare with the full scan (premature stops, false early refusals, missed regrips). Guided against unguided scans | G3: real objects paired with the PC, non-inferior per feature, no wrong model in 20 scans; guidance decisions validated by L before "scan until covered" replaces the user's Stop | 3 to 4 weeks |
| **4. Flip, Small, Large, Part, Surface, longer scenes** | Multi-pass join; small-object capture policy; open-surface modes; loop correction at length | The per-kind gates of section 6 and the tests of 5.8 | 4 to 6 weeks |
| **5. Beyond parity** | Section 11 | Each item must beat the suite to be adopted | open |

Order of risk retired: poses, stereo, the phone factor, masks, integration. Phase 1B exists so that
integration problems (memory, heat, the viewer, checkpoints, the recorder sharing the chip) surface
early, on the object path, while the hard solver is still on the Mac.

## 9. Fallback ladder

When a scan kind cannot reach par 6 minutes after recording, take the first rung that passes the gates
and say in the report which rung ran.

1. **Use the recording.** It is free time: a longer, guided capture lets more of the matching, and
   then stereo on settled arcs, finish before Record-stop.
2. **Trim measured redundancy only** (stereo references, keyframes), each step validated non-inferior.
3. **Par quality, more time**: the same output a few minutes later. A missed time target is better
   than a missed quality target.
4. **Two-stage result**: a labelled preview at 6 minutes with honest support classes, the full model
   when the remaining work finishes in the foreground.
5. **Finish elsewhere**: the same recording on the Mac core or the PC pipeline.

Never: a silently weaker model or a relaxed gate reported as a pass.
Planned on rung 3 from the start: flip scans and several orientations of a small object. Expected to
need the ladder: in-hand if the matcher is at the slow end or P forces a large pair count.

## 10. Risks

| # | Risk | Why it matters | Resolved by |
|---|---|---|---|
| 1 | A small pair set loses the link across a regrip, and the solver repeats the wrong answer | Largest error, and the mode no product offers | P0, P |
| 2 | Stereo at parity does not fit about 120 s | Needs about 100 to 150 times less GPU work; estimates straddle the budget | D0, D, X |
| 3 | The matcher and the live front end are at the slow end of their estimates | In-hand then needs a longer capture, or misses the 6 minutes by one to two | H, X |
| 4 | The 16 Pro Max is slower, hotter or tighter on memory than scaled from the 17 | Every budget scales with it; its per-app memory limit is not even known; nobody has measured capture plus six minutes of full load | X |
| 5 | Standing poses fail with the cheap pair rule, or wrong poses pass the checks | Already seen once each on the PC | PS |
| 6 | EdgeTAM lets the hand or a look-alike into the focus label | Masks weigh as much as poses; two wrong models came from labels | S1, S2 |
| 7 | Removing the prior changes the real standing models and brings back partial-turn junk | The user chose it by eye; real standing models are outline plus prior | G |
| 8 | Small objects: depth of field, close-range scale, the join | No physical Small result exists | O, F |
| 9 | Flip and scene loops close wrongly and silently | No correct real-pipeline flip join exists on the PC; ordinary bundle adjustment made ARKit's room-scale poses worse in one paper (Reported) | F, N |
| 10 | Guidance gives wrong advice: a premature stop, a false refusal | It replaces the user's judgement of when the scan is done | L |
| 11 | A gate is passed by leaving surface out, refusing fast, or comparing one run with a noisy baseline | Parity on paper, worse scans in the hand | Section 6 |
| 12 | The tail stages (hull, fusion, mesh, colour) are slower than allotted | Their budget has no basis yet | D, X |
| 13 | Platform friction | LightGlue conversion, Core ML memory accounting under iOS 27, foreground-only GPU, unverified reports of Object Capture failing on the 17 Pro | H, X |
| 14 | No physical truth | Parity on real objects is unprovable without it | B1, O |

## 11. Beyond parity

Ideas an on-device pipeline has and the PC pipeline lacks, or that this planning turned up for both.
Each is an experiment that has to earn adoption on the suites, as every earlier change had to.

**Bets in the main plan:** guidance that knows the solve; refusal in seconds; a repeatable solver;
native-resolution object crops. On the synthetic fixture, processing a 4032 recording at full size
took the p90 error from 18.2 mm (1920 recording) and 10.0 mm (same 4032 recording at 1920 budgets) to
4.9 mm, with features and stereo crops both changed, one render per arm, 49.8 GB on the PC. How much
of that the crops alone give is not isolated.

**Cheap experiments worth running early, all on the PC:**

- **Refine poses from the depth maps.** After the first fusion, move each view to minimise the
  distance between its depth map and the fused surface, then fuse again. It uses measured data only,
  is repeatable, and aims at the gap between 0.46 and 0.11 mm, the one place where the phone pipeline
  could beat the PC outright. Two to three days on `turn_a` and `fixture_b` with the oracle as the
  ceiling; adopt if the median moves a third of the way.
- **An unlogged shift of the principal point.** The pipeline already warps every frame by its own
  logged camera matrix, and the logged principal point moves about as much in hand as standing
  (about 3 px at 1920; read from two recordings during Fable's challenge). What is not logged is where
  the stabiliser really is. Test: let the adjustment estimate a per-image principal-point offset with a prior of
  about 1 px on cap8 and statbase; it earns a place if the offsets exceed their uncertainty and the
  stereo point gap falls below 0.70 mm where it is 0.75 to 1.10 mm today.
- **Scale from the table.** A standing solve triangulates thousands of background points at 30 to
  60 cm, where LiDAR is at its best. Compare with today's estimate on cap8 and statbase (hours), then
  on a caliper object. It is the scale witness the Small mode needs, without a marker.

**On the phone:**

- **TrueDepth as measured depth for texture-poor surface.** LiDAR was rejected for geometry: on the
  real ducks it lies about 5 mm from the solve's points (Measured). The front structured-light sensor
  is a different instrument with sub-millimetre figures reported at close range on older phones
  ([arXiv 2201.10865](https://arxiv.org/abs/2201.10865), Reported), and with the front camera the user
  can see the screen while turning an object in front of a propped phone. The app already has an
  experimental front capture source. Run the test that disqualified LiDAR. Stereo fills 11 to 26 % of
  the object's pixels on real low-texture objects; a depth sensor below about 0.5 mm, with its own
  support class, could measure part of the rest.
- **A stereo probe as light guidance** for standing scans (5.5).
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
| ARKit for standing objects | Compare as an arm | First no, then: measure it | AVFoundation by default; one matched comparison in N |
| Stills and macro for Small | Test before porting anything | Not now | One capture test (O) decides; video stays the default |
| The prior | Replace with observation-backed carving; must recover the partial-turn result | Off; guidance replaces it | Experiment G on stored scans, guidance judged separately in capture |
| First device milestone | A room and a stationary object end to end, early | A standing object, hull only, first | Hull-only object first, room second, both beside the Mac core |
| Dense during capture | Test it opportunistically | No, except a probe as guidance | Off by default; the standing probe is tested |

What the challenge round corrected in the draft of this plan:

- **Verdicts.** Standing was "likely" on the grounds that its bar is an outline shape; stereo nearly
  doubles F@1 on the standing truth case, and the cheap standing pair rule has failed once. Small was
  "yes at today's bar"; that bar cannot be reproduced on a real lens. Flip was "tight"; it is a longer
  tier. Scene was one row with a figure from the older table-top background route.
- **Poses.** A repeatable solver was presented as the cure for wrong poses. It makes results
  comparable; it does not make them right. P0 became the first test and standing got its own.
- **Stereo.** Fewer, wider views contradicted the project's own measurements; the probe would have
  skipped the pose alarm. D0 and a concave truth case were added.
- **Budgets.** The live front end did not fit its GPU cap; the matcher latency was an optimistic
  estimate; the tail stages had no basis; the flip row priced the second pass at 25 s; one budget
  summed to 422 s. Phase 0 was two to three weeks and is four to five.
- **Gates.** They allowed a known wrong model to be repeated, could be passed by omission, and
  compared one repeatable run with the worst draw of a noisy baseline.
- **Facts.** "No iOS port of COLMAP" was wrong. Per-frame intrinsics are already logged and applied,
  so the stabiliser idea was rewritten as a test for unlogged motion. Capture "as it is" is 1920, not
  4032. A table plane does not measure an underside.

A second round on 2026-12-12 took the first phone results (7.2) and the question of how to time the
three networks on the phone (Astra and Fable; Gemini 4 Neon had no quota; memos in
`%USERPROFILE%/ScanForgeServer/data/experiments/iphone-phase0-20261211/networks/partners/`):

- **Agreed and adopted.** LightGlue goes to Core ML from the repo's own `lightglue.py`, is timed on
  whole real pair lists from P0 with the phone warm, and is judged by the spread of the pose solve,
  not by identical matches: the PC's own batched matcher agrees with COLMAP on 98.2 % of the raw
  matches and still moved a `fixture_b` solve (5.4). EdgeTAM is timed in the same sitting, because
  its four Core ML packages already exist. The half-precision question is screened on the PC first,
  because it decides which phone timings may count.
- **Settled by documentation.** Running COLMAP's own ONNX files through ONNX Runtime was dropped for
  timing. Its Core ML provider's operator list lacks operators that both graphs use throughout
  (Gather, Neg, Selu, TopK; checked by Fable against the provider's documentation), so the graphs
  would be cut into many pieces with hops to the CPU between them, and the timing would be a bound
  of unknown looseness.
- **Settled by data.** One memo put whole-frame views at 800 to 2,300 keypoints, and so a standing
  pair at 3 to 12 times an in-hand pair. The saved standing databases show medians of 230 and 406
  (5.4). Standing is still under-priced, by its pair count and not by its keypoints.
- **Taken into this plan.** The matcher's budget per scan and its dependence on keypoints (5.4,
  5.10); rates counted hot (5.10); one memory target, 2.35 GB, and the front end as a possible
  memory peak (5.10); the Jetson figure marked unconfirmed (5.4); the feature network's input size
  as a budget parameter, and the cost of shed work (5.2).
- **Left open.** Moving 20 to 30 s from stereo to poses waits for D. ALIKED's conversion is
  time-boxed and does not hold up the first network timing.

## 13. Decisions

Decided by the user on 2026-12-11:

| Question | Answer |
|---|---|
| What does the clock measure? | 6 minutes from the end of the recording to the finished model. The recording is not counted, and any amount of work may run during it. This holds for scenes too |
| Which phone? | The iPhone 16 Pro Max first; the plan is tuned for it |
| Benchmark scans (B1) | Later. Until then real-object parity stays open |
| Small test object | The printed benchy, for now |
| A longer flip scan | Accepted |

Still open:

1. **The shape guess.** Today's PC pipeline runs a large AI model that guesses the object's overall
   shape from the photos. The pipeline uses that guess for one thing: trimming blobs of false material
   where too few views pinned the shape down. The model is far too large for the phone. Nothing needs
   deciding now: experiment G produces side-by-side pictures of scans with and without it, and the
   choice is made on those pictures.
2. **Started.** The user had the first two checks run on 2026-12-11 with a limit of a couple of
   hours; they took 17 minutes of running and their results are in section 7.1. From 2026-12-11 the
   iPhone work lives on the branch `main-iphone`, which takes in `main` from time to time.
