# v2 stage 3: a metric model of the chosen segment

`ingest → segmentation → reconstruction`. The third stage turns the published observation
dataset into a coloured, metric mesh of one segment: by default the tapped focus object,
turned in the hand in front of the phone. Code: `server/scanforge_server/handheld/recon/`.
The job, API and file contracts are in [V2-PIPELINE.md](V2-PIPELINE.md); this document
explains the method, the measurements that decided it, and how to test a change.

## The method in one paragraph

Only pixels that carry the chosen label shape the model. Where its camera poses come from
depends on how the object was recorded, which the phone's gyro tells: turned in the hand in
front of a phone that hardly moves, the object is posed from its own pixels, so the "world" of
the reconstruction is the segment's own frame and it does not matter that hand and phone both
move; standing still while the phone walks round it, it is posed from everything that stands
still, background and object together, and the frame is the room's. RGB decides
the shape: camera poses from structure from motion, an outer bound from the
silhouettes of all views that agree with each other, and photo-consistent stereo depth that
carves that bound wherever the surface has texture. The LiDAR depth decides one number:
metres per SfM unit. Every vertex records what supports it; surface that no view saw is cut
away when it is more than 2 % of the area and otherwise kept and marked *unobserved*, never
passed off as measured. When the views do not agree with each other no model is built and
the job says why.

| Step | Module | What it does |
|---|---|---|
| poses | `sfm.py`, `stationary.py`, `attitude.py` | COLMAP 4.2 with ALIKED features and LightGlue matching, features masked to the eroded segment label (for a standing object: to the background and object labels, each eroded on its own), fixed dataset intrinsics, exhaustive matching (a standing object's scene solve: the pairs whose viewing directions, from the phone's attitude, lie under 45 deg apart), incremental mapping; scene poses must agree with the phone's gyro. |
| scale | `scale.py` | median over frames of the per-frame median sensor-depth / SfM-depth ratio at sparse surface points; block-resampled uncertainty; ratio by distance |
| view check | `verify.py`, `hull.py` | tolerant visual hull by voxel voting (occluder, uncertain and out-of-image pixels abstain); views whose outline the common hull does not reproduce stop voting; fewer than half agreeing means no model; the share of directions the views look from is reported |
| outline shape | `hull.py` | fine hull of the trusted views (about 0.3 mm voxels) |
| stereo | `mvs.py`, `volume.py` | COLMAP PatchMatch with geometric consistency on object crops (non-segment pixels blacked out); the depth maps are fused projectively, move the surface only where at least three views voted, and may only carve the hull |
| checks | `verify.py` | stereo that contradicts the outlines is discarded; median distance between sensor depth and the model per view; two objections together, or a gross sensor distance, mean no model |
| shape prior | `prior.py` | Hunyuan3D-Omni in its own environment, conditioned on one photo and 2048 points of the observed surface (upright), registered with our scale. Default merge "intersect": the strict merge (carve outline-only surface up to 3 mm, rebuild never-seen regions from the prior), then only what both it and the views' own field hold solid, so the prior removes outline junk and never adds material. Measured surface stays exactly as stereo made it; an outline guard falls back to the views' own surface. On by default since 2026-11-17 (`shape_prior`, `prior_mode`) |
| mesh, support | `volume.py`, `support.py` | marching cubes; per-vertex class *stereo* (at least three views measured a surface within about 1 mm of that spot: a 0.8 mm band read at the nearest voxel), *silhouette* (seen as the segment, bounded by outlines) or *unobserved* |
| colour, export | `color.py`, `export.py` | robust per-vertex colour from the views that see each vertex (highlights trimmed); GLB (m, Y-up, `_SUPPORT` attribute), PLY (m), STL (mm), previews, `report.json` |

Removed on 2026-11-16 because they showed no benefit (see "Removed: four features that did not help"):
AffineGS learned refinement (`affinegs.py`), outline refinement of the poses (`silhouette.py`,
`refine_outlines`), dense stereo with partners in time (`stereo_dense`) and taking the static scene out of the
focus label (`clean_static_focus`).

### Evidence and sampling checks (2026-11-11)

The final trusted views now have to pass the adaptive outline threshold against the exact
strict hull they voted for. Tolerant discovery can recover a view, but final cleanup only
removes views, rebuilds and checks again. A minority, an unscorable view or an unstable
pruning sequence cannot silently become certified evidence. `consensus.threshold` and the
rounds in the report record the final check. This remains a consistency check, not an
independent measurement of accuracy.

Depth fusion samples between pixels using bilinear **inverse axial depth**: inverse depth is
affine over a projected plane, so a tilted plane stays a plane instead of becoming a series
of pixel steps. Interpolation requires four finite, positive, trusted neighbours whose depth
spread is at most 2% of the smallest depth and no larger than the truncation distance
(3 mm for object stereo by default). At holes, mask boundaries, larger depth jumps
and image borders it falls back to the trusted nearest pixel. Invalid values abstain before
any signed-distance arithmetic. `stereo_sampling=nearest` provides a controlled comparison;
the default is `inverse_depth`. The scene path uses the same sampler. Neither interpolation
nor a free-space vote changes the definition of a stereo-measured vertex.

Stereo's outline guard now checks both the existing median agreement and the 90th percentile
of **paired per-view losses**, using the same views before and after carving. Improvement on
most views cannot hide a large loss seen from a smaller group of directions. Either loss
above `stereo_max_outline_loss` rejects the stereo carve and retains the silhouette surface;
the per-view loss percentile is included in `stereo.outline_iou`.

The stereo input writer also preserves pixel-centre alignment when resizing categorical
masks, uses each axis's actual resize ratio for sparse feature coordinates, and marks
single-view tracks as untriangulated instead of referring to absent 3D points. The corrected
input bytes invalidate affected stereo caches; saved scans and previous models remain intact.

These are bounded corrections to the existing method. The weighted distance-volume approach
follows [Curless and Levoy](https://graphics.stanford.edu/papers/volrange/); the coordinate
conventions are checked against [COLMAP's calibration documentation](https://colmap.github.io/faq.html#using-calibration-from-opencv-kalibr-or-other-tools).
[COLMAP's fusion implementation](https://github.com/colmap/colmap/blob/main/src/colmap/mvs/fusion.cc)
also checks geometric agreement before combining measurements. Replacing this pipeline with
a different reconstruction system would need its own capture-level accuracy evidence.

Validation of these corrections: **693 server tests passed, 6 skipped**, including explicit
tests for a late-invalidated pose, long consensus cascades, a minority-view stereo failure,
tilted planes, small ledges, missing/non-finite depth, CPU/GPU agreement, and reciprocal
COLMAP tracks. The exact tilted-plane test reduces mean projective distance error from
0.24407 mm with nearest sampling to 0.00001385 mm with inverse-depth sampling. This isolates
numerical resampling error; it is **not** the accuracy of a phone scan. On the real `cap8`
scene with the original poses held fixed, held-out sensor disagreement remains effectively
unchanged (3.845 versus 3.852 mm median absolute error). Sensor and pose errors dominate it.

Removing the fine hull's one-pixel safety margin was also tested and not adopted. It reduces
the inflation of a silhouette-only shape, but on the full textured-box reconstruction a
small median-distance gain came with slightly worse F-score at 1 mm. The ordinary margin
and all saved regression bounds are retained.

The complete saved-data regression run also passed **all nine cases with the original
bounds**. All seven models retained stereo; both feature-poor captures were refused for
their expected reasons, and the trusted-view counts stayed the same. Median surface
distances (mm) were:

| Capture | Recorded baseline | Updated pipeline | Reference |
|---|---:|---:|---|
| `turn_a`, true masks | 0.452 | 0.452 | ground truth |
| `turn_a`, machine masks | 0.544 | 0.546 | ground truth |
| printed fixture, full turn | 0.349 | 0.344 | ground truth |
| printed fixture, partial turn | 0.864 | 0.864 | ground truth |
| real duck, in hand | 0.921 | 0.930 | independent estimate |
| real duck, standing (`cap8`) | 1.651 | 1.640 | independent estimate |
| real duck, second standing scan | 1.535 | 1.536 | independent estimate |

These small, mixed changes establish no general improvement in capture-level accuracy.
The demonstrated benefits are numerical precision and explicit protection against the
failure cases above. The stereo-input corrections required fresh COLMAP depth maps, so
the whole-pipeline comparison cannot isolate resampling. A separate comparison on the
same rebuilt box depth maps gave 0.450 mm with nearest sampling and 0.452 mm with inverse
depth: its aggregate error is effectively unchanged too. The real reference shares the
phone's calibration and is not ground truth.

Local evidence is under `~/ScanForgeServer/data/experiments/recon-accuracy-20261111/`
(`pytest-final.log`, `suite.md`, `comparison.json`, `accuracy-comparison.html` and the
controlled experiments). The nine model/refusal runs are stored beside the originals
under `recon-20261110/work/*_accuracy_20261111`; no regression bounds were rebaselined.

## AffineGS on `V2-affinegs`

*Removed on 2026-11-16: on the one real capture where it acted, the mesh with and without it was identical
(0.000 mm). The section is kept as the record.*

Object reconstruction now tries an **AffineGS spatial rectification adapter** after the
accepted stereo carve. This adapts the spatial affine depth model, gradient-derived scale
field, guided filtering and metric realignment in equations 1, 3 and 9 of the
[AffineGS paper](https://arxiv.org/html/2611.07709v1). It uses measured stereo in place of
Gaussian-rendered depth. It does **not** implement Gaussian optimization, the paper's
normal/gradient training losses or its room-scale mesh backend. The
[public upstream release](https://github.com/eldentse/AffineGS-LLFF-public) is an LLFF
image experiment; no upstream implementation is vendored here. `affinegs.py` is the adapter.

The aim is to transfer a monocular prior's shape into small stereo gaps without allowing
that prediction to replace trusted measurements. Poses and calibrated crop intrinsics stay
fixed, using integer pixel centres. The existing sensor-derived metric scale stays fixed;
sensor depth already in metres is never rescaled or used as an object surface anchor.
Background reconstruction keeps its existing scene path.

The branch enables the adapter by default through `ReconConfig.affinegs`. It uses
[Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf),
pinned to revision `5426e4f0f36572d16453bbda7a8389317b1bef99`. The server's existing
PyTorch, Transformers, OpenCV and SciPy dependencies suffice; no CUDA extension, Gaussian
renderer or WSL worker is needed. Prepare the model outside a reconstruction job:

```powershell
& C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe server/scripts/recon/prepare_affinegs.py
```

This downloads the pinned weights and runs actual inference. `--image IMAGE --out FILE.npz`
saves a real-image smoke result. Jobs use the local cache only, and retain the accepted
stereo/outline surface with a reason in `report.affinegs` and a warning if the model is
unavailable or the prior fails validation. The revision fingerprint includes the complete
reconstruction settings, pinned model, cache readiness, dependency versions and device;
preparing a previously missing model permits a new immutable revision. Reports include
method scope, model identity, per-component training/held-out counts and residuals,
multi-view pixel counts, guard results and fallback reasons. Nothing downloads during a job.

The evidence gates are deliberately conservative:

1. RGB outside the eroded object label is neutralized before inference. Statistics and
   filtering use valid object pixels only, separately for each connected mask component.
   Hands, background, uncertain labels and invalid values cannot seed the affine fields.
2. One fifth of twice-radius stereo blocks (48 by 48 at the default radius) is reserved
   before normalization, gradients, filtering and realignment. Remaining stereo must contain
   contiguous gradients. Predictions must
   pass held-out median error at 1 mm and p90 at 2 mm, and cannot materially underperform
   a valid positive global alignment on the same held-out pixels. An invalid global fit
   cannot veto an independently validated local fit. The fit is not redone on held-out data.
   This checks consistency near available texture, not accuracy inside an unseen gap.
3. Coefficients extend at most 24 crop pixels from a valid stereo-gradient anchor. Each
   successive four-pixel distance band needs at least 32 held-out samples and must pass
   the error gates; emission stops at the largest actually validated distance. Predictions
   need agreement to 1 mm in at least three distinct calibrated views with camera centres
   at least 2 mm from the reference. Duplicate frame IDs and coincident poses abstain.
4. Learned depth has its own volume. A prediction may lie at most 4 mm behind the accepted
   mesh along a ray; carving is also restricted to a 4 mm shell inside the accepted field.
   It only removes material. Every stereo-constrained cell, and the full smoothing footprint
   around it, is protected. Thin regions with no safe interior are excluded. No measured
   stereo volume is modified.
5. The entire proposal is discarded if paired per-view outline loss p90 or median exceeds
   0.01, or median sensor disagreement worsens by over 0.5 mm. Empty proposals and changes
   that cannot reach the extracted surface are discarded too. Component counts and Euler
   characteristics are checked on all mesh components before largest-component selection;
   a topology change discards the proposal. Cancellation propagates
   through inference boundaries, consistency and volume integration; it is never a fallback.

Every possibly affected observed surface vertex, including the smoothing footprint, receives
**class 4, `learned-affinegs`**, with a purple support preview. Existing values remain
0 unobserved, 1 silhouette, 2 stereo, 3 scene sensor depth. Actual stereo proximity takes
precedence. GLB and PLY retain class 4, the report lists its fraction, and the model summary
shows the inferred fraction. STL carries geometry only, as before. Multi-view agreement
cannot rule out a coherent hallucination; this branch establishes no general physical
accuracy improvement on phone scans.

For a controlled comparison, `evaluate_job.py ... --set affinegs.enabled=false` disables
the adapter. `evaluate_affinegs.py OUTPUT` runs a frozen analytic 3.5 mm smooth-basin
fixture through the actual rectifier, consistency checks, volume fusion and mesher,
comparing no prior, global affine alignment and local rectification. Its prior is analytic,
not network output, and it does not substitute for capture-level evaluation. The ablation
uses the production baseline-render depth bound, outline, sensor, thin-part and topology
guards. `--gap-radius-mm 7` also tests a larger texture gap; the default radius is 5 mm.

Only missing optional dependencies or cached model files cause an unavailable-prior
fallback. Inference and CUDA errors fail the job for retry instead of sealing a transient
failure permanently into a weaker model revision.

### Adapter validation (2026-11-11)

**716 server tests passed, 6 skipped.** The 23 added cases cover masks and disconnected
components, ill-conditioned priors, held-out error and distance gates, calibrated crop
centres, duplicate camera positions, cancellation, retryable inference errors, thin plates,
transactional outline/sensor rollback, model-readiness revision changes and learned support
through the complete object pipeline, GLB and PLY. The original 693-test accuracy work is
preserved. Real CUDA inference also passed with the pinned checkpoint on the RTX 5080;
the saved-capture runs use that actual network on the segmented RGB crops.

The frozen analytic basin fixture, with all production geometry guards, measured:

| Stereo gap radius | No prior, median / p90 mm | Global affine, median / p90 mm | Local rectification, median / p90 mm |
|---|---:|---:|---:|
| 5 mm | 3.281 / 3.654 | 3.281 / 3.490 | 3.281 / 3.654 |
| 7 mm | 3.281 / 3.654 | 3.281 / 3.654 | 2.559 / 3.651 |

At 5 mm the local proposal abstains: preserving the stereo footprint leaves no eligible
carve. At 7 mm the local proposal passes all production guards, while the global proposal
produces no accepted carve. The median improves but the tail barely changes; much of the
basin still bulges. This is an isolated mechanism test with an analytic distorted prior,
not evidence that the network reconstructs real object concavities accurately. Earlier,
less conservative experiments are not the reported implementation.

Evidence is under `~/ScanForgeServer/data/experiments/affinegs-20261111/`: `pytest-final.log`,
`smoke.json`, `concavity/evaluation.json`, `concavity-gap7/evaluation.json` and
`geometry-comparison.html`. `baseline/tracked.patch` and copies of the three prior accuracy
test files preserve the starting state; `affinegs-only.patch` isolates this feature's changes.

The final saved-capture suite passed **all nine cases with the original bounds**, without
rebaselining. All seven expected models retained stereo, both feature-poor cases were refused
for their expected reasons, and trusted-view counts stayed unchanged. Six models retained
the accepted baseline because no eligible or sufficiently validated learned proposal remained.
The in-hand duck accepted four changed field cells and marked 0.054% of vertices as possibly
influenced by learned depth. All seven reported median surface/reference distances are
unchanged from the preceding accuracy-fix baseline. This demonstrates regression protection,
not a capture-level accuracy improvement. `suite-final.md` and `comparison.json` contain the
full results; the new outputs are under `recon-20261110/work/*_affinegs_final_20261111`.

## Robustness work after the first refused scan (2026-11-12)

The first real v2 scan (job 20261111-232015-9632bf: a toy lying on a bed for 24 s, then turned
in the hand; 78 s, 2343 frames) ended with "too few views of the chosen segment connect (33 of
292)". What was measured, and what changed. The experiment folder is
`~/ScanForgeServer/data/experiments/anyobject-20261112/` (`notes/`, `forensics/`, `suite/`,
`acceptance/`).

### What had gone wrong

- **Not the object and not the poses.** The focus label lay on the bedsheet (a median 81 % of
  the image): the tap had fallen 5 px beside the toy and the segmenter took its surroundings
  ([SEGMENTATION-TRACKER.md](SEGMENTATION-TRACKER.md), "A tap beside the object"). The "object
  solve" was a solve of a white sheet: a median of 2 image features per view, 247 of 292 views
  without a connected partner. With the labels corrected the unchanged solve registers 275 of
  277 views (11,102 points, 1.50 px). The toy is no smaller, darker or less sharp than the duck
  that reconstructs (mask 6.6 % against 6.0 % of the image, mean grey 53 against 50).
- **Frames from before the scan.** Ingest spread the 300 working frames evenly over the whole
  recording; 62 of the 292 pose frames lay before the scan phase (aiming, focus lock,
  countdown). They lifted the phone's turn from 26 deg (scan only) to 54 deg, across the 30 deg
  limit, so the capture was tried as a standing object first.
- **The rejected scene solve was a good object solve.** Its points lay on the toy (10,630 of
  12,259); it agreed with the gyro to 0.2 deg per step while the toy lay still and differed by
  8.7 deg once the toy was turned, which is what turning looks like. The whole-recording gyro
  check could only reject it.
- **Nothing was left to look at.** A refused reconstruction deleted its COLMAP logs with its
  staging folder.

### What changed

| Change | Where | Effect |
|---|---|---|
| A tap beside the object resolves to the object, or stops with a message | `segment_video.py` | the same recording now segments the toy |
| Reconstruction reads the scan phase only; ingest spends its 300 full-size frames on the scan and takes the steadiest frame of each time bin (motion inside the phone's tracking box) | `sfm.scan_frames`, `adapter.working_frames` | 290 of 290 scan views registered; phone turn 26 deg; frames 0.2 s apart instead of 0.27 s |
| A refusal keeps the tool logs, the solved cameras and a diagnosis (features per view, connected pairs), and its message names a segment without surface detail or views that follow each other too fast | `stage.keep_diagnostics`, `sfm.database_summary` | `<job>/diagnostics/reconstruction/` |
| The report records, per three seconds, whether the object kept its orientation in the room while the phone turned, or was turned | `attitude.motion_windows` | on the rerun: 6 s still, 51 s turning |
| A scene solve is only taken for a standing object if its own tracks say so, and a scene solve refused at any later step gets the object's own solve | `stationary.track_spans`, `pipeline.reconstruct` | see below |

The rerun of the recording with these changes (`acceptance/`): 290 of 290 views registered,
282 trusted (outline agreement 0.946), views from 99 % of the directions, scale spread 1.2 %,
29 % of the vertices stereo-measured, sensor 4.6 mm (alarm at 8.4 mm). Against the 2026-11-09
reference duck (the toy is that duck): size -1.1 %, 0.91 / 3.57 mm (median / 90th percentile,
model to reference), 0.71 / 2.09 mm back, F-score at 2 mm 0.82. The in-hand duck of the suite
has 0.92 / 4.67 mm and 0.78. The reference is an estimate made with the same phone, so this is
agreement, not accuracy.

### Did the object stand still? The solve's own tracks say

A solve of scene and object together that agrees with the gyro shows where the camera was. It
does not show that the object stood still: on a ground-truth recording of an object turned in
the hand while the phone moved round it by 30 deg, such a solve agreed with the gyro to 0.02
deg per step (the room carried it), the object's outlines did not object either, and the model
ended 84 mm from the depth sensor. What tells the two apart is how long the solve could follow
its points: a point on a body that stands still is seen from view to view for as long as it
faces the camera; a point on an object that moves fits the room's solve only between a few
neighbouring views.

| Solve of scene and object together | Median track span, object points | ... room points | Ratio |
|---|---:|---:|---:|
| object standing, phone walks round (synthetic, exact truth) | 45 views | 13 | 3.5 |
| real duck standing on a cloth (`cap8`) | 54 | 15 | 3.6 |
| object turned in the hand, phone moves 30 deg (synthetic) | 11 | 57 | 0.19 |

Below a ratio of 0.5 (`scene_min_track_ratio`) the scene's poses are not used and the object is
posed from its own pixels. Three recordings set that limit. What the test does not see: with
fewer than 50 tracked points on the object or on the room there is nothing to compare and the
scene's poses pass as before; a span runs from a point's first to its last sighting, so an
object that is lifted and put back where it stood looks followed all the way; and room pixels
that carry the focus label by mistake count as object points and lengthen its tracks. As a second line, a capture posed
from the scene that is refused at any later step (sensor, stereo, coverage), not only by the
outline consensus, is solved again from the object's own pixels before the refusal stands.

### Measured and not adopted

- **The phone's gyro as a pose input for standing objects (2026-12-10; rotations not adopted; pairs
  chosen by it are the scene solve's default, by angle, see the last point).** Two real stationary duck
  recordings (cap8, the held-out second one); no exact poses exist for a standing real recording, so
  the yardsticks are COLMAP's own run-to-run spread and the suite's duck-reference scores
  (`server/benchmarks/gyro_pretest/`, results and CHECKPOINT.md in
  `data/experiments/gyro-pretest-20261210`; pycolmap 4.2.1 + pyceres in `tools/da3/venv`).
  - *Gyro quality against the scene solve:* time sync is fine (best offset +2 / −17 ms); one fixed
    camera-to-IMU rotation of 2.1 / 1.05 deg remains beyond `DEVICE_TO_CAMERA`; relative rotations
    agree to 0.2 deg over 0.25 s, 0.4–0.5 deg over 1 s and 1.1–1.5 deg over 5–10 s; absolute
    rotations after one alignment are 0.9–1.2 deg off (p90 1.7–2.8). In one recording one frame is
    172 deg from the gyro in COLMAP's solve and in some reruns: a wrong registration the gyro sees.
  - *COLMAP against itself:* three mapper runs on the same database differ by 0.03–0.35 deg (median)
    and 0.1–1.3 mm in camera centres; mapper 128–209 s.
  - *A, gyro rotations held fixed* (positions and points adjusted from COLMAP's own solve, the best
    case): reprojection error 1.48 → 2.34 px and 1.46 → 2.1 px, rotations 0.9–2.4 deg off, camera
    centres 3–4 mm. End to end the pipeline refuses these poses (the object's views no longer fit;
    the depth sensor 49 mm off) or falls back to the object-only solve. It could save at most the
    mapper's 2–3 minutes. Not adopted.
  - *B, gyro relative rotations as a soft prior* (windows ≤ 1 s, σ 0.2 deg + 0.25 deg/s, Cauchy loss,
    pyceres terms in COLMAP's bundle adjustment): it moves the solve 0.03 deg (median) and 0.1–0.2 mm,
    below COLMAP's own spread; end to end F@2mm 0.893 against 0.894 (control) and 0.891 (a COLMAP
    rerun). A bundle adjustment seeded with gyro rotations returns to COLMAP's solution. The run-to-run
    spread comes from the mapper's track set, which a prior cannot fix. No benefit; not adopted.
  - *Gyro-chosen pairs to match* (each view's 30 nearest by viewing direction plus 10 neighbours in
    time; 14 % of all pairs): matching 66 s instead of 445 s (cap8, measured, same matcher), mapper
    93–140 s instead of 128–209 s; poses 0.27–0.36 deg from the exhaustive solve, about COLMAP's own
    spread, and repeat runs agree to 0.08–0.14 deg. End to end, stereo off: F@2mm 0.892 / 0.895
    against 0.894 / 0.891 (control) and 0.891 / 0.894 (rerun); size −0.03 / −0.56 % against −0.03 /
    −0.19 %. With 7 % of the pairs (15 nearest + 5) the poses are 0.5–0.8 deg off and the size −0.81 %:
    too few. The 14 % selection saves about 7 minutes per standing scan at equal accuracy on these two
    recordings of one duck; the held-out one shrinks 0.35 % more. Made the default on 2026-12-10, it
    failed the regression suite on the frames current code selects (243 and 238, not the pre-test's 297
    and 287): the held-out duck came out 1.41 % small (bound 1.01 %), F@2mm 0.872, against −0.51 % and
    0.899 for the same code on the 2026-11-30 all-pairs solve.
  - *Why, and the fix: wide pairs.* The 30 nearest by viewing direction keep every pair under 20 deg,
    a quarter of those at 30–45 deg and none beyond (statbase: 274 of the pairs with 100 or more inliers
    lie at 30–45 deg; `pair_angles.py`). Those wide pairs give the triangulation angles that pin the
    geometry. Without them the poses lie 0.45–0.49 deg (median) from the all-pairs solve, where a second
    all-pairs run lies 0.17 deg from it, and the hull is carved by slightly wrong views: three 30-nearest
    runs gave F@2mm 0.872 / 0.888 / 0.887 and size −1.41 / −0.85 / −0.72 %; a second all-pairs run 0.892
    and −0.81 % (so part of the −1.41 % was a bad draw). Every pair under 45 deg (28–32 % of the pairs,
    98–100 % of those with 100 or more inliers, `select_pairs.py`) gives poses 0.23–0.28 deg from the
    all-pairs solve and 0.892 / 0.890, −0.73 / −0.72 % (two runs); cap8 0.892 / −0.33 % against 0.893 /
    −0.39 %. Spreading 15–20 % of the pairs evenly over angle bands kept fewer strong pairs than the
    nearest views did and was not run. Adopted as the default (`ReconConfig.scene_pairs` = "gyro",
    `SfmConfig.gyro_max_angle_deg` 45); the suite's two standing cases pass with fresh solves (cap8 F@2mm
    0.893, −0.32 %; held-out 0.896, −0.50 %), matching 1.6 min instead of 5.0 min on cap8.
  - *Side finding, corrected:* the pre-test's "cap8 now passes the stereo point check (0.68 mm, limit
    0.70) and gets worse (F@2mm 0.818, −2.1 %)" came from injecting the old 2026-11-11 scene solve (297
    frames). On the 243 frames current code selects, every solve so far refused stereo (0.85 mm for two
    all-pairs solves, 0.75 mm for a gyro-pair one), and the suite passes cap8. What stays true: stereo
    makes the standing duck worse whenever it passes, and the 0.70 mm limit lies between the synthetic
    turn cases (0.51–0.58 mm) and the standing ducks (0.68–1.10 mm, depending on the solve); the real
    recordings where stereo helps lie at 0.19–0.33 mm. See "Regression suite, 2026-12-10".
- **Depth Anything 3 as the pose source (2026-12-10).** DA3-GIANT-1.1 and DA3-LARGE-1.1, 504 px,
  on the frames of existing solves (`server/benchmarks/da3_pretest/`, results in
  `data/experiments/da3-pretest-20261210`), scored with the suite's own pose gauge:
  - *In hand, masked frames* (object kept, the rest black or grey, full frame): median rotation
    error against truth 57–100 deg, 6–42 deg between consecutive views (fixture_b, turn_a and
    fixture_a; 32 or 96 views; camera decoder or ray head). COLMAP on the same frames: 0.4–0.6 deg
    and ADD 0.4 / 2.3 mm. Unusable, like VGGT-1B before it.
  - *fixture_a*, where COLMAP registers everything at wrong poses (37 deg): DA3 is wrong too
    (69 deg). No robustness gain.
  - *Standing object, whole frames* (two real stationary ducks): DA3 agrees with COLMAP's scene
    solve to a median of 1.8–3.3 deg (p90 4–20 deg), too coarse to replace it.
  - *Choosing pairs to match* (150 views of cap8, 15 nearest per view): DA3 poses keep 31 % of the
    verified pairs (56 % of those with 100 or more inliers). The phone's gyro alone keeps 32 % / 57 %
    and COLMAP's own poses 32 % / 57 %: DA3 adds nothing the gyro does not already give.
  - Cost: 32 views 5 s and 11.4 GB; 64 views 14 s and 14.7 GB; 96 views at 1920 px do not fit in
    16 GB. The weights stay in `ScanForgeServer/tools/da3` (own venv).
  Not adopted. If matching time on standing objects is ever worth cutting, the gyro is the pair
    selector to test, not DA3.
- **Fewer matching pairs.** COLMAP's sequential matching (10 following views, views 2, 4, 8 ...
  apart, loop closures by vocabulary tree) needs 3,300 pairs instead of 45,000 and one minute
  instead of 7 to 33. On the printed fixture it registers 300 of 300 views within 0.3 deg
  (median) of the exhaustive solve. On the real duck it registers 299 of 299 views at poses up
  to 175 deg from the exhaustive solve (median 5.8 deg), on the toy 269 of 275 at a median 2.5
  deg; with loop closures for every view and 29 % of all pairs the toy is still up to 38 deg
  off. Registered is not right, again. Sequential pairs are not used; the object's own solve matches
  all pairs up to 150 views and anchor pairs above (2026-12-11, "Anchor and direction pairs"), a standing
  object's scene solve the pairs under 45 deg by its gyro (above).
- **Feature detection on object crops.** On 36 consecutive in-hand views of the toy, a crop
  enlarged 2.1 times gives 936 instead of 475 features on the object and 499 instead of 291
  verified matches between neighbours (1,664 and 674 with local contrast equalisation); 34 to 36
  of 36 views register either way. On 36 views spread over the recording (2.2 s apart) 19 to 24
  register in every variant. More features did not connect more views; closer views did. The
  budget of 8,192 features is not what limits detection (about 700 are found on a whole frame).
- **Full-resolution masks from object crops** (`refine_masks.py`, off): SAM's image head on a
  crop of the 1920 px image, prompted by the tracked mask's box. Against true labels the tracked
  outline is already 0.5 to 0.6 tracking pixels from truth away from the hand; the refined one is
  not consistently nearer (held out: 1.25 to 1.33 px on one fixture, 0.69 to 0.59 px on a
  synthetic scene; point prompts made it worse). The +-2 px of the nearest-neighbour upsample is
  not the outline error that costs accuracy; the uncertain band, the hand contact and an inward
  bias of 0.3 to 0.8 px are the candidates, untested.
- **The background as the camera's reference** (`room.background_track`; wired in as a record on 2026-11-13,
  removed 2026-11-16, see "Removed: the background reference and the scene-solve reuse"): a sparse
  solve of the background label (100 views, checked against the gyro, scaled by the sensor). On
  the real recording the background is a plain sheet: a median of 6 features per view, 47 of
  4,950 pairs verified, 9 of 100 views in the largest model. No track. The relation of an object
  solve to a reference track (`room.relate`: one similarity per time window between the two
  solves' cameras, static only when rotation and camera position both fit) is tested on analytic
  trajectories; on real data it has only been run against a 33-view solve of that sheet.
- **Reusing a gyro-rejected scene solve as the object's** (`scene_object_share`): removed 2026-11-16 after
  its first ground-truth test, see "Removed: the background reference and the scene-solve reuse".
- **Taking the static scene out of the focus label** (`stationary.StaticOnFocus`,
  `clean_static_focus`; removed 2026-11-16): when the object moved in a room whose solve is sound, a point the
  room's solve followed through most of the recording is the room, wherever it lies. Against
  true labels on the recording with the identical neighbour it removes part of the leak (focus
  pixels on other things: 26 % to 16 % at the 90th percentile), not all of it; on a recording
  where the object itself lay still for most of the time the same rule would erase 89 % of the
  object, and only the track test keeps it from running there.
- **AffineGS** is unchanged and still changes nothing measurable (not used on the rerun).

### A generality suite beside the regression suite

`run_suite.py` asks whether a case stayed within bounds of its own earlier result. It cannot
say that a delivered model is wrong. `server/scripts/recon/run_generality.py` (cases in
`generality.json`) judges recordings with exact truth absolutely: every case ends as *good*,
*degraded*, *WRONG MODEL*, *correct refusal*, *INCORRECT REFUSAL* or *CRASH*, from pose error
(ADD), surface error (median and 90th percentile), completeness and scale against limits fixed
before the first run, and scores whether the focus label is the right object at all. Refusing
everything fails every case that should give a model; delivering everything fails at the first
wrong one.

```powershell
& $py server/scripts/recon/run_generality.py --root <folder with prepared.json and jobs/> --report generality.md
```

The cases are 15 Blender recordings (1280x960, 226 frames: a speckled block with a tab, an
articulated hand, clutter) that the reconstruction was not tuned on. First results:

| Case | Outcome | Pose ADD median | Surface median / p90 | Completeness median | Focus label vs truth |
|---|---|---:|---:|---:|---:|
| turned in the hand, phone on a stand | good | 0.34 mm | 0.10 / 0.47 mm | 0.14 mm | 0.98 |
| turned in the hand, put down while the phone moves 54 deg, picked up again | good | 0.20 mm | 0.12 / 1.85 mm | 0.52 mm | 0.86 |
| object and phone move together (nothing to reconstruct from) | correct refusal | | | | 0.67 |
| turned in the hand while the phone moves 30 deg | first run: INCORRECT REFUSAL; with the track test: WRONG MODEL | 11.0 mm | 5.8 / 16.0 mm | 5.8 mm | 0.75 |
| standing, phone walks round (154 deg) | INCORRECT REFUSAL | | | | 0.98, then 0.56 to 0.81 |

The other ten cases had not finished when this was written (`generality.md` in the experiment folder).

The two failures have one cause behind them, reached by different ways. *Turned in the hand
while the phone moves*: in the first run the scene's poses were taken for a standing object (see
above). With the track test the object is posed from its own pixels, 159 of 159 views register,
132 are trusted, and the model is wrong (poses 9 deg and 11 mm off): a second block of the same
look stands on the table, the tracker takes it into the focus label whenever the target passes
it (label agreement 0.75), and its features, which do not move with the target, enter the
object's pose solve. Stereo contradicted the outlines (a warning) and the sensor stayed under its
alarm (10.2 against 11.9 mm), so the model was delivered. This is the one WRONG MODEL the suite
has found. With the true labels in place of the machine's, the same recording gives poses 0.14
deg and 0.31 mm from truth, a surface 0.08 mm from it (F-score at 1 mm 0.85) and a scale error of
-0.04 %: routing and pose solve are right, the labels are the cause. *Standing, phone walks round*: the poses are right (0.13 mm ADD against truth from the scene
solve), but a second block of the same look stands beside the target and the tracker takes both
for the target from frame 180 on (label agreement 0.56 to 0.81); the model then misses the
sensor by 53 mm and is refused. That is a segmentation limit (an identical neighbour), not
fixed.

### Views attached wrongly, and a second pass for them

The regression suite's printed fixture, solved on the scan-phase frames only (264 instead of 300
views), registered every view and lost 98 of them to the outline consensus: the whole last hold
after the third regrip, one unbroken run of views, 125 deg and 51 mm from truth, all with normal
reprojection error. Nothing wrong was delivered (the trusted 166 views are 1.5 mm from truth),
but a third of the recording was gone and the pose error rose from 0.55 to 1.5 mm. The earlier
solve of the same recording with 36 more views had attached that run correctly.

The matches for the right attachment exist: against the trusted views' points alone, the first
dropped view finds 209 inliers at a pose 5 deg from its neighbour in time. `sfm.continue_solve`
uses that: the trusted views' model is kept, the others are taken out, and COLMAP's mapper
continues from there. No feature is detected or matched again. Measured offline on that solve:
all 98 views register again in 20 s at 0.9 deg and 4.1 mm (median; trusted views 0.3 deg and 1.5
mm). Moving the run back as one rigid piece was tried first and reaches only 12 mm: the run is
not a displaced copy of the truth. In the pipeline (`second_pass`) the outline consensus judges
the second solve, which is taken only if every view that was trusted before is still trusted
and more are; the second solve is kept beside the first as `sfm/again/sfm.npz`. End to end on that
recording, against truth:

| Printed fixture, scan-phase frames | Views trusted | Pose ADD median | Scale error | Surface median / p90 | Completeness median / p90 | F-score @1 / @2 mm | Directions seen |
|---|---:|---:|---:|---:|---:|---:|---:|
| first pass only | 166 of 264 | 1.52 mm | +0.80 % | 0.52 / 1.78 mm | 0.69 / 4.24 mm | 0.686 / 0.841 | 55 % |
| with the second pass | 264 of 264 | 0.66 mm | +0.01 % | 0.39 / 2.03 mm | 0.38 / 1.93 mm | 0.756 / 0.902 | 75 % |
| the earlier solve of 300 views, which had not gone wrong | 297 of 300 | 0.55 mm | +0.13 % | 0.35 / 1.88 mm | 0.40 / 2.33 mm | 0.748 / 0.884 | 75 % |

The registered-again views do better in the finished model than their first poses suggested: the
consensus trusts all of them and the model is back at what the undisturbed solve gave. This is
one recording; the switch is `second_pass`.

### A printed board as the static reference

*Removed on 2026-11-16* (`board.py`, `fiducial.py`, `make_board.py`, the synthetic `--board` option): real
scans will not have a board in view, and on the one real print it never posed precisely enough to be used.
What follows is kept as the record of what was measured.

What stands still behind or under the object tells where the camera was, independently of the
object. Real backgrounds have been too plain for that (above); a printed board is the same idea
made reliable. `fiducial.py` detects a ChArUco board (9 by 12 squares of 20 mm on A4;
`scripts/recon/make_board.py` writes the PDF with a 100 mm check line) and poses the camera from
its known size: in metres, without the object's surface and without the depth sensor. Simulated
on 1920 px renders it is good to 0.03 mm and 0.01 deg at 0.2 to 0.4 m and 0 to 70 deg off the
normal, holds up to 10 px of motion blur, and takes 11 to 14 ms per frame. No real print has
been measured; a print 0.5 % off scale is 1.5 mm at 30 cm, and a bent sheet loses frames.

`board.py` decides what the board is worth for the object (`ReconConfig.board`, off):

- The object's own solve says that it kept one rigid relation to the board (`room.relate`: it
  stands on the board, or is fixed to a plate turned in the hand with it). Then every view the
  board poses is posed, also those the object solve did not register, and the similarity between
  the two solves' cameras gives the scale in metres.
- The object cannot be posed from its own pixels at all. Then it is assumed to be rigid to the
  board, the model is built in the board's frame from the outlines alone (search volume from the
  rays through the segment, no stereo), and the outline consensus is the only check of the
  assumption. On the analytic test scene: 1.5 mm median to the true shape or better.
- The object is turned in the hand in front of a board that lies still: the board poses the
  camera in the room, not the object, and nothing is taken from it.

For an object fixed to a carrier the plate must be stiff and the fixing mechanical; holding both
in one hand is not rigid, and a slip of a smooth symmetric object cannot be seen in the images.
Against truth, on a ray-cast recording of the textured box standing on the board while the
phone walks round it (1280x960, 180 views, the close-range depth noise preset; the board is
found in all 180 views at 0.06 px, and the object's solve says it kept one rigid relation to it
for the whole recording):

| Standing on the board | Pose ADD median | Rotation median | Scale error | Surface median / p90 | Completeness median | F-score @1 / @2 mm |
|---|---:|---:|---:|---:|---:|---:|
| board not used (poses from scene and object, scale from the depth sensor) | 2.01 mm | 0.096 deg | +0.76 % | 0.43 / 1.81 mm | 0.45 mm | 0.771 / 0.890 |
| board used | 0.01 mm | 0.006 deg | 0.00 % | 0.22 / 1.87 mm | 0.25 mm | 0.773 / 0.882 |

Nearly all of the 2 mm were scale: the depth sensor's unit was 0.8 % off, the board's is its
printed size. This is the best case a board can have (rendered flat, sharp and exactly to size);
it shows what the route removes, not what a print on a desk will reach.

The same recording with the object's own solve made to fail, so that the board alone poses it:
180 of 180 views trusted (outline agreement 0.99), poses 0.01 mm from truth as before, no
stereo. The outline-only surface was 4.41 mm from truth (F-score at 1 mm 0.00), which led to the
next section. The recordings with the object put down on the board and picked up again, and
turned in the hand in front of it, were still being evaluated when this was written
(`board-synth/results.json` in the experiment folder).

### The uncertain band made every outline shape too fat

Where no hand is tracked, segmentation marks every pixel within 8 tracking pixels of the
object's outline, inside and outside, as *uncertain* (`labels.widen_uncertain`: an untracked
hand next to the object must not count as object). Uncertain pixels abstain from carving. The
outline shape therefore stood a band's width outside the object in every such view: 16 to 17 px
at 960 px width, measured, 4 mm at 30 cm. Stereo carves that away where the surface has
texture; everywhere else it stays. On the recording posed exactly by the board, the outline-only
model against truth:

| Labels read for carving | Surface median / p90 | F-score @1 / @2 mm |
|---|---:|---:|
| the dataset's, band abstaining | 4.33 / 6.31 mm | 0.000 / 0.003 |
| band turned back into the outline (`carving_labels`) | 2.01 / 4.33 mm | 0.208 / 0.503 |
| true labels | 2.08 / 4.33 mm | 0.173 / 0.472 |

The band's own geometry says where the outline was: every background pixel within the band's
width of the object became uncertain, so an uncertain pixel deeper than that width from the
nearest definite background was object. Read that way the labels agree with the true ones to
0.991 and the model is what the true labels give. (Dividing the band by which side is nearer
gives the same numbers here, 1.98 mm, and would cut off any part thinner than the band, which
the band swallows whole; the depth rule keeps it.) The 2 mm that remain are what outlines seen from above
cannot carve from a box. Counting the band beyond a few pixels as background without giving the
inner half back to the object scores better still (0.85 mm) for the wrong reason: the object is
then 8 px too small in every view, which cancels part of the outline shape's own excess.
A view with any occluder label is left exactly as it is: the band is made only in frames
without a tracked hand, and beside a hand uncertain means that the hand may hide the object.
Uncertain regions of another origin in a hand-free view are read by the same rule, their rim
towards the background as background and the rest as object. `split_outline_band` is on. Whole
reconstructions, with poses and stereo depth taken unchanged from the runs before (made with
the first version of the rule, the division by the nearer side):

| Recording | Before | Band split |
|---|---|---|
| synthetic box standing on the board, truth (stereo on 85 %) | 0.43 / 1.81 mm, completeness 0.45 mm, F@2 0.890 | 0.40 / 1.77 mm, 0.40 mm, 0.899 |
| synthetic box turned in the hand, truth (hand tracked) | 0.10 / 0.47 mm, F@1 0.879 | the same |
| printed fixture, truth (hand tracked) | 0.39 / 2.03 mm, F@1 0.756 | 0.39 / 2.04 mm, 0.756 |
| real duck in the hand, reference (hand tracked) | size +0.2 %, F@2 0.82 | the same |
| real duck standing (`cap8`), reference | size -2.1 %, 1.70 / 3.88 mm, F@2 0.633 | size +2.5 %, 0.59 / 2.49 mm, F@2 0.853 |
| real duck standing, second recording, reference | size -0.9 %, 1.50 / 3.83 mm, F@2 0.680 | size +1.8 %, 0.60 / 2.20 mm, F@2 0.862 |

The captures with a tracked hand did not change in these runs (single frames in which the hand
is not tracked carry the band and are read by the rule). The two standing recordings
come 2.5 to 3 times closer to the reference duck (which is an estimate, built in part from
these recordings by another method: agreement, not accuracy), and the distance that the
section "A standing object" reported between standing and in-hand models of the same duck is
gone. One thing changed with it that is not understood yet: on both standing recordings the
stereo guard now discards the stereo carve (outline agreement 0.955 to 0.911 and 0.953 to 0.915,
90th percentile of the per-view loss 0.060 and 0.051 against a limit of 0.05), so those two
models are outline-only. The guard's limit was set while the band hid a few pixels of
disagreement at every outline; whether stereo really cuts into the standing duck's outline or
the limit has to move is open. On the ground-truth standing recording stereo is kept.

## Two real scans with a printed sheet, and what the background can give (2026-11-13)

Two recordings of the same toy duck, both with the printed board sheet in view, and the work they led to.
Scripts and results: `ScanForgeServer/data/experiments/anyobject-20261112/scan2/`, `placements/`, `distractor/`.
The reference duck used below is itself a phone scan (2026-11-09, standing, with its underside added): the
figures are agreement between scans, not accuracy.

| | standing on the sheet (job `20261112-220806-1f903a`) | sheet lying still, duck turned in the hand (`20261112-221207-2a4ad0`) |
|---|---|---|
| pose source | scene (phone turned 158 deg, 0.09 deg off the gyro) | object's own pixels (phone turned 16 deg) |
| registered / trusted views | 291 / 229 | 297 / 258 (second pass adopted, 254 -> 258) |
| surface points of the solve | 29,734, most of them on sheet and table | 9,175 |
| stereo | refused by the outline guard (0.946 -> 0.868) | used, 10 % of each view filled |
| model -> reference, median / p90 | 0.60 / 1.93 mm | 0.84 / 3.93 mm |
| size against the reference | +2.6 % | +2.1 % |
| coverage | underside open (20 %) | 98 % of directions, closed |
| time | 63 min | 68 min |

### Changes these scans forced

- **The track test is not asked when the recording says the object stands.** The app's manifest carries the
  workflow (`dataset.capture_workflow`: "static", "in_hand"). On the standing scan the ratio of track spans was
  0.26, below the 0.5 limit, because a richly printed sheet lengthens the room's tracks (39 views against 10 on
  the duck): the object would have been called "moved". With workflow "static" the test is skipped; outlines
  and the depth sensor still judge. The test's other gaps stay (few points, an object lifted and put back, room
  pixels labelled as object).
- **A real print poses the camera far less exactly than a render.** Corners were found to 1.6 px (median; 0.1 px
  on renders), 14 per view; a 1 px limit on the pose's reprojection error kept no frame. The limits are now
  3 px and 8 corners, and such a track is only *recorded*: poses and scale are taken from a board only when its
  track is render-like (`BoardConfig.precise_rms_px` 0.5, `precise_corners` 20, `max_scale_spread` 0.5 %). On
  this scan the board's rotations scatter 0.8 deg against the gyro where the scene solve, reading thousands of
  points off the same sheet, scatters 0.1 deg; its scale is 4 % below the depth sensor's (0.0598 against 0.0622
  m per unit), with 1 % between stretches. Which of the two is right is open: the printed 100 mm line has not
  been measured.
- **`background_reference` (on until 2026-11-16, since removed): the background's own camera track as a record.** For an object posed from its
  own pixels, `room.background_track` (100 frames, background pixels only, checked against the gyro) and
  `room.relate` are run and written to `pose_source["background"]`; nothing is taken from them. Nine minutes.

### What a camera track in the room can and cannot give a hand-turned object

Asked by the user: any static background pixels should fix the camera and help place the object. Measured on
the hand-turned scan, and argued independently by a second model given only the problem:

- The background did place the camera: 95 of 100 frames, 490 points, 0.38 deg per step off the gyro (tilt
  3.9 deg median, 16 deg at the 90th percentile), 0.30 m of travel at 0.72 m.
- It placed nothing of the object. With object-to-camera = (room-to-camera) x (object-in-room), a known camera
  in the room leaves the object's pose in the room free in every frame as long as the object moves: there is no
  geometric constraint, only priors (a smooth path, limited speed) and outlier flags. The duck turned in all 20
  three-second windows (15 to 56 deg each); zero seconds static. The gyro alone already says that.
- The depth sensor's scale is the same from background points and from the duck's (0.0632 against 0.0622 on
  the standing scan, within 1 % of each other from 0.15 to 0.4 m): the background does not correct the size.
- It is decisive while the object rests: one object-in-room transform per placement, the camera from the room.
  That is the standing route, and it is what a recording of "put down, walk round, turn over, walk round"
  would use twice.

**Placements, measured on ground truth (`placements/`, re-checked independently).** Three synthetic recordings
with a rest of 4 to 10 s, object solve already 0.15-0.20 mm on the resting frames:

- The fit `room.relate` / `room.fill` make today (camera centres laid on each other, a scale fitted per
  interval) is *worse* than the object's own solve even with the true camera track: 17 % and 68 % worse in
  median ADD on hidden frames and hidden 2 s blocks (set-down recording, gauge taken from the moving frames
  only). Rotation is 1.6 to 10 times better; the loss is a constant 0.2-0.3 mm in where the object is put, and
  a fitted scale that is 0.6 % off after 142 mm of camera travel.
- Anchoring the placement at the object (the object's centre carried into the room by each frame's pair of
  poses, median) and keeping the depth sensor's scale is 1.3 to 3 times better than the object's solve with the
  true camera track. That fit was chosen after the fact from six, on two recordings of one object in one
  resting pose. With the one estimated track on disk it is better on interleaved hidden frames (0.14 against
  0.19-0.24 mm) and worse on every hidden 2 s block (0.22-0.36 against 0.16-0.20 mm).
- No moving frame was ever called static (three recordings).
- Decision: `fill` stays what it is, a pose for frames the object solve did not register, inside static
  intervals. Replacing registered frames needs the object-anchored fit, a background-only track on these
  recordings and a recording with two placements; none of that exists yet.
- Follow-up 2026-11-16: with a background-only track the rotation of the placement helped and its position did
  not, and neither reached the model; `room.py` is removed (see "Removed: the background reference and the
  scene-solve reuse").

### The room's solve can say what is not the object (`room_on_focus`, on since 2026-11-16)

The suite's one wrong model (`both`): a second block of the same look stands on the table and is taken into the
focus label from the frame in which the two touch in the image (92 of 159 frames; 11 % of the focus pixels and
of the pose solve's observations, up to 31 % in a frame). `stationary.RoomOnFocus` asks, for every stretch of a
track that the room's solve followed on the focus label while the object demonstrably turned, whether the
room's cameras or the object's own explain it, keeps a room sighting only where the depth sensor agrees with the
room point's depth, and makes the focus pixels nearest to such sightings uncertain; the object is then solved
once more (`stationary.clean_focus`). Detection on ground truth: 91 % of the absorbed pixels and 88 % of its
observations removed at 98 % precision, 0.07 % of the target lost; nothing touched with true labels and on a
recording in which the object rests for 40 % of the frames. An independent re-run reproduced the figures and
qualified them: thresholds and controls were looked at on the same recordings, recall falls from 0.97 to 0.76
over the scan, the controls stay untouched for every setting with ratio 2 but not with 1.5, and the rule exists
only when a scene solve does (this recording qualifies by 0.01 deg of phone turn). Rules that do not work, also
measured: track lifetime (`clean_static_focus`: any share that catches the look-alike erases a resting object,
32 % at 0.5), keeping the largest blob (the label is one blob), "stays put after the gyro's rotation is removed"
(nothing stays put while the phone orbits), and the depth sensor alone (works here only because the look-alike
stands 17 cm behind).

**The model that results** (`suite/work/both_room2`, the same recording end to end with the switch on; 89 views
cleaned, the object solved again with 2,471 points instead of 3,737):

| labels | pose ADD median / p90 | rotation median | scale error | surface accuracy median / p90 | F@1 mm |
|---|---|---|---|---|---|
| from the tracker (the wrong model) | 11.04 / 25.59 mm | 8.97 deg | +2.43 % | 5.83 / 15.99 mm | 0.07 |
| from the tracker, `room_on_focus` | 0.40 / 0.93 mm | 0.20 deg | -0.02 % | 0.35 / 13.13 mm | 0.69 |
| true labels | 0.31 / 0.86 mm | 0.14 deg | -0.04 % | 0.08 / 0.69 mm | 0.85 |

The poses are those of true labels, and 156 of 159 views are trusted (132 before). The surface is not that of
true labels: at the end the hand held, ridges of the fingers remain where true labels leave clean cut-outs (9 %
of the tracker's focus pixels lie on the hand; the rule does not address that), which is the 13 mm at the 90th
percentile. Switched on 2026-11-16 after a clean A/B (see "`room_on_focus` on, and a hand inside the seed").

Three faults found by a cross-model review of the first version and fixed before this run: (1) the band rule
(`carving_labels`) read the pixels the rule had made uncertain as an outline band and turned them into
background or object again (126,758 pixels to background on this recording; only 113 views were trusted then).
`hull_views` now turns the band back on the labels as they were and keeps what the hook took out uncertain
(`RoomOnFocus.removed_pixels`, `plain`). (2) `_triangulate` returned a point after three undamped steps with
no check; cameras that see a point from one direction (a roll about the optical axis) gave a point behind the
cameras, which counted against the object. It now takes a step only if it fits better, and returns None
(no opinion) for a point behind a camera or seen under less than 2 deg of parallax. (3) The retry after a late
refusal of scene poses (`reconstruct` with `forced`) solved the object without the cleaning.

### Why stereo is refused or thin on these scans

`scan2/stereo_guard.py` rebuilds hull, stereo merge and guard of a finished revision from its files and a
folder of depth maps (it reproduces the pipeline's three guard figures to three decimals).

- **The outline shape is fat.** The pose solve's own surface points on the duck lie a median 1.5 mm (standing)
  and 1.3 mm (in hand) *inside* the outline shape; a quarter of them lie on it. Stereo depth lies 2.4 to 3.6 mm
  (standing) and 1.5 to 1.8 mm (in hand) inside it. This is most of the "2 to 3 % too large".
- **Standing scan: stereo is rightly refused.** The depth maps agree with their neighbours (0.25 mm scatter), but
  at the pixels where the solve has a surface point they differ from it by 1.3 mm (0.2 mm on the hand-turned
  scan), pixel by pixel, not view by view; merged, they put 60 % of those points more than 0.5 mm outside the
  model, take 26 % of the hull's volume and make the model worse against the reference (0.82 -> 1.77 mm). A
  median instead of a mean, a wider solid band, six agreeing views: none repairs it. The duck is dark in this
  recording (median grey 20 of 255 inside the mask, 48 in the hand-turned one): the white sheet filled the frame
  under evening light.
- **Hand-turned scan: stereo is thin because its views are far apart.** `mvs.select_views` spreads 120 views as
  far apart as possible; over a full sphere that is 15 deg between a view and its partners (7 deg on the
  standing scan). Before the cross-view check 90 % of the depth is noise, not a common shift: matching fails, the
  poses are not the cause (per-view offsets against the solve's points 0.10 mm).
- **Not the hand.** Surface that the hand's label dominates is 0.7 % of the model's area and 1 % of the area
  more than 3 mm from the reference; the error sits in hollows (neck, under beak and tail) and on the base.

**Dense stereo for hand-turned objects (`stereo_dense`; removed 2026-11-16).** Every trusted view, each compared with its six
neighbours before and after in time (`MvsConfig.partners="time"`), and a view claims solid space 3 mm behind its
surface instead of 1 mm. On the hand-turned duck (258 views, 59 instead of 30 minutes of stereo):

| merge | fill | outline agreement (guard) | solve's points outside by > 0.5 mm | size vs reference | model -> ref | ref -> model |
|---|---|---|---|---|---|---|
| outline shape alone | | 0.944 | 12 % | +3.7 % | 1.06 / 4.11 | 0.91 / 2.92 |
| pipeline: 120 spread views, 1 mm | 10 % | 0.937 (passes) | 25 % | +2.0 % | 0.83 / 3.93 | 0.66 / 2.17 |
| dense, 1 mm behind | 18 % | 0.905 (refused) | 41 % | -1.0 % | 0.84 / 3.44 | 0.59 / 1.73 |
| dense, 3 mm behind | 18 % | 0.928 (passes) | 29 % | -0.3 % | 0.79 / 3.58 | 0.53 / 1.58 |
| dense, 3 mm, six views, median | 18 % | 0.933 (passes) | 28 % | +0.4 % | 0.72 / 3.34 | 0.52 / 1.51 |

(mm, median / p90; closed meshes including the base.) Density and partners were changed together, so their
shares are not separated; one recording; the ground-truth suite has not run with it.

### Why the outline shape is fat: its vote, not the labels (2026-11-14)

The first guess was the labels. It was wrong. Scripts in `anyobject-20261112/scan2/`.

**The labels sit on the image's edge** (`outline_vs_edge.py`: along the outline that carving reads, the steepest
grey step across it, about 45 views and 22,000 outline samples per scan, away from the hand). The edge lies a
median 0.75 px (standing) and 0.5 px (in hand) of the 1920 px image *outside* the label, 0.09 and 0.06 mm at the
duck: the label is a hair thin, not fat. Medians per view: -2.0 to +1.0 px and -1.5 to 0 px.

**The vote keeps what few views contradict** (`hull_votes.py`, `hull_rules.py`: voxels of ground-truth runs by
their true distance outside the object). One pixel of the outline maps (960 px wide) is 0.45 mm at the object
in the suite's recordings and 0.25 mm on the real ducks at 17 cm. A voxel 1 to 2 mm outside the true surface is
seen outside the outline by a median 3 to 4 % of the views, and by 2 to 3 px; the vote allows 4 % and counts
only more than 1 px, so half of those voxels survive. Beyond 2 mm, 62 to 84 % of the surviving voxels have no
contradicting view at all: that part is what outlines cannot carve. A rule that counts views which see the
voxel *far* outside separately (`hull_far.py`) gains nothing: the views that contradict the excess do so by a
little, like the views that are a little wrong.

Outline shape alone against truth (`hull_truth.py`; median distance outside truth, F-score at 1 mm, share of
the surface cut more than 0.3 mm into truth). `turntable_hand` and `setdown` have the tracker's labels, `both`
the true ones; `setdown`'s cut is its unseen underside in every row.

| margin, allowed share | turntable_hand | setdown | both (true labels) |
|---|---|---|---|
| 1 px, 4 % (the consensus's vote) | 1.94 mm, 0.29, 0.5 % | 1.54, 0.21, 21.7 % | 2.23, 0.20, 0 % |
| 1 px, 2 % | 1.10, 0.47, 1.2 % | 1.06, 0.29, 22.7 % | 1.53, 0.30, 0 % |
| none, 4 % | 1.50, 0.40, 3.9 % | 1.16, 0.28, 23.9 % | 1.83, 0.32, 0.6 % |
| none, 2 % | 0.68, 0.61, 6.9 % | 0.66, 0.41, 25.3 % | 1.10, 0.50, 1.5 % |
| none, 1 % | 0.40, 0.64, 14.1 % | 0.53, 0.45, 25.2 % | 0.82, 0.59, 1.9 % |
| none, none | -0.20, 0.58, 44 % | 0.13, 0.52, 29.9 % | 0.28, 0.65, 4.7 % |

The two real ducks, outline shape alone against the reference duck (`hull_real.py`; size, reference to model
median / p90 in mm):

| margin, allowed share | standing | in hand |
|---|---|---|
| 1 px, 4 % | +3.3 %, 0.69 / 2.68 | +3.7 %, 0.91 / 2.92 |
| 1 px, 2 % | +2.1 %, 0.57 / 2.36 | +1.7 %, 0.62 / 2.06 |
| none, 4 % | +2.0 %, 0.54 / 2.40 | +2.5 %, 0.66 / 2.32 |
| none, 2 % | +0.9 %, 0.55 / 2.25 | +0.5 %, 0.54 / 1.96 |
| none, 1 % | -0.4 %, 0.66 / 2.51 | -1.2 %, 0.67 / 2.34 |

With no margin and 2 % the hand-turned duck's outline shape alone is as near to the reference as its dense
stereo model (0.53 / 1.58). With 1 % both ducks are carved too small.

**`tight_outline` (off).** The shape that becomes the model (step 4) is carved with no margin and 2 %
(`tight_outline_margin_px`, `tight_outline_tolerance`); the consensus keeps its own vote, so the trusted views
do not change. The 4 % and the pixel were set as a safe bound for stereo, which can only take volume away; as
the model itself the bound is 1 to 2 mm too far out. Not measured yet: what stereo makes of the tighter bound
(a dent the outlines cut cannot be filled again) and thin parts. `queue4.py` runs the ground-truth cases and
both real scans through the whole pipeline with it after the suites of `queue3.py`.

### The key ground-truth cases with these defaults, and two defects they showed (2026-11-14)

`queue3.py`, first step (`generality-v3-key.md`; the code of 2026-11-14 08:00, frozen in `code_snapshot_20261114`):

| case | outcome | pose ADD | surface median / p90 | views trusted |
|---|---|---|---|---|
| turntable_hand | good | 0.34 mm | 0.10 / 0.46 mm | 159 / 159 |
| both | degraded | 0.96 mm | 0.74 / 12.74 mm | 120 / 159 |
| camera_orbit | refused wrongly (as on 2026-11-12) | | | |
| setdown | stopped with an error (good on 2026-11-12) | | | |
| co_motion | refused rightly | | | |

**setdown: scene poses for an object that was carried about.** The object is turned in the hand, put down and
picked up again while the phone moves 54 deg. The gyro confirms the scene's solve, and the track test passes it
(the object's points are followed over a median 18 views, the room's over 30: 0.6 against a limit of 0.5; on
2026-11-12 another solve of the same recording had failed that test). The object's surface points under those
poses are triangulated wherever their short tracks meet: their box is 3.2 m for an object 0.16 m across, and
carving a box of that size is refused by `hull.carve` with an error nobody caught. Now (`check_views`): scene
poses are refused for the object when the box of its points is more than 4 times (`scene_max_spread`) the size
the views show (`verify.apparent_size`: the diagonal of the outline's box at the distance of the points'
median, median over views), and the object is posed from its own pixels as after any other refusal of the
scene's poses. The ratio is 20.5 on this recording, 2.6 on camera_orbit, 1.6 on the real standing duck. The
voxel of both carvings is also never smaller than the box's side / 800, so that no box can be too large to
carve.

**camera_orbit: the table was the hand.** The tracker's hand detector returned the rendered wooden table (skin
coloured) in every frame: 52 % of the frame in the median, up to 71 %, at two or three image borders. It stands
in front of the dark room behind it and so passed the depth test for occluders. As an occluder it abstains from
carving and is no background: the outline shape had nothing round the object to be carved by, and the model was
refused 53 mm from the depth sensor on both pose sources. Real hands in three recordings cover 9 to 11 % of the
frame in the median, at most 15 %, at one border (two in 35 of 1200 frames, never three). Now
(`track_video.hand_is_scene`): one detection that covers 35 % of the frame, or 20 % while reaching three
borders, is scenery and never becomes the hand (event `hand_rejected_as_scene`). Segmented again, the recording
has no hand label, and with unchanged reconstruction settings it gives a model: all 151 views registered, 105
trusted, pose ADD 0.14 mm, surface 0.19 / 1.75 mm, F-score at 1 mm 0.81 (`suite2/work/camera_orbit_fix`). The
46 views not trusted are the last part of the recording, where the tracker takes a second box of the same
pattern into the focus label (the defect of case `both`; `room_on_focus` is the switch for it).

**The same cases with `stereo_dense` and `room_on_focus` on** (`generality-v3x-key.md`, same code and labels):

| case | outcome | pose ADD | surface median / p90 | views trusted | time |
|---|---|---|---|---|---|
| turntable_hand | good | 0.34 mm | 0.12 / 0.33 mm | 159 / 159 | 1988 s (1014 s without) |
| both | degraded | 0.40 mm (0.96) | 0.22 / 13.20 mm (0.74 / 12.74) | 156 / 159 (120) | 2548 s (1760 s) |
| camera_orbit | refused wrongly (old labels) | | | | |
| setdown | good | 0.21 mm | 0.16 / 1.25 mm | 156 / 159 | 1834 s |
| co_motion | refused rightly | | | | |

setdown ran through here because this solve of the scene failed the track test (the same recording passed it
in the run above): the test sits on its limit for this recording, which is why the spread test was added.

**both: what is left is the hand, inside the focus label.** `room_on_focus` repairs the poses (0.96 -> 0.40
mm) and the views (120 -> 156 trusted), and the object's own surface is on truth (median 0.22 mm). The 90 %
figure is one mass at the held end, up to 28 mm outside truth, 24 % of the model's surface: the fingers
(`scan2/where_wrong.py`, `both_v3x_wrong.png`). The recording has no hand label at all. The detector did find
the hand (frames 21 to 23 and 174), and each time the tracker dropped it as "the target" (`hand_is_target`:
more than 20 % of the detection lies on the target), because the mask that the tap gave already held the
fingers, which lie in front of the box. A hand that never changes its grip is rigid with the object; only
the label can take it out, and with the true labels the same recording gives 0.08 / 0.70 mm. Not changed: the
rule exists because a part of a real toy was detected as a hand, the fingers here are magenta ellipsoids
that no skin test knows, and on the real hand-held recordings the hand is labelled (9 to 11 % of the frame).
Open: tell a hand lying on the object from a part of the object (skin colour of the detection against the
rest of the mask; SAM's part masks at the tap).

**The regression suite with the same code** (`regression-v3.md`, results `*anyobject3_20261113`; bounds of
2026-11-10). It fails, in three kinds:

- *View counts, by construction:* poses now use the scan phase's frames only (120 of 150, 264 of 297, 233 of
  299 ...), and every case's count is below its bound. The bounds need a new baseline.
- *Small:* `turn_a` with true masks F-score at 1 mm 0.733 (bound 0.741, baseline 0.771; all its other figures
  pass); `fixture_b` rotation 0.58 deg (bound 0.56; pose ADD 0.66 mm passes); `fixture_a` is refused as it
  should be, but by the depth sensor (16 mm) instead of by the outlines.
- *The two real standing ducks, size and stereo:* the model is far nearer to the reference (model to reference
  1.65 -> 0.60 mm and 1.53 -> 0.60 mm in the median, F-score at 2 mm 0.65 -> 0.85 and 0.67 -> 0.86), but
  stereo is thrown away by the outline guard (0 % of the vertices measured, 38 % and 34 % before), so the
  model is the outline shape and too large: +2.6 % and +2.1 % against the reference (-1.1 % and +0.3 % before).
  This is what `tight_outline` is for; `queue4.py` runs the suite once more with it (`suite_tight.json`,
  `regression-v4t.md`).

The hand-turned real duck is slightly better on every figure (size +1.1 %, model to reference 0.90 / 4.46 mm).

**The other ten ground-truth cases, defaults** (`generality-v3-rest.md`, first eight): release_recontact,
regrip, underside good; foreground_crossing degraded but within its expectation; two stopped with an error
and one degraded:

- *exit_reentry (object leaves the frame and comes back): a broken solve was given a unit.* The object's own
  solve registers 130 of 131 views at 0.73 px, but in two thirds of them its points sit practically at the
  camera: the depth sensor's scale per frame differs by eight orders of magnitude between frames (median
  absolute deviation 100 % of the scale), the median of them is 5.7 million metres per unit, and the carving
  box of 1.2e8 m stopped the run. Now `scale.metric_scale` refuses when the frames disagree by more than 25 %
  (`MAX_RELATIVE_MAD`): all 99 finished runs on record are at most 2.4 %, median 0.8 %. A refusal is what the
  case allows ("open").
- *feature_covered (the distinguishing mark covered for half the scan): COLMAP built no model.* COLMAP 4's
  mapper exits with an error when it builds no model at all ("Failed to create any sparse model"); `run_sfm`
  expected an empty result and the error stopped the run before the refusal "too few views connect" with its
  diagnosis. Now an empty mapper result is that refusal; any other failure of a COLMAP step is still an error.
- *clutter (clutter crossing behind the object): degraded by the hand, not the clutter.* Surface 0.53 / 14.6
  mm; 27 % of the model is more than 3 mm outside truth, all of it at the held end (up to 33 mm), and the
  recording has no hand label: the same grip and the same cause as `both` below (the fingers are in the
  focus label). The clutter behind the object did not enter the label.

- *same_depth_distractor (a box of the same pattern at the same depth): WRONG MODEL*, pose ADD 4.37 mm,
  surface 2.89 / 15.6 mm, 80 of 144 views trusted. The phone stood still (0 deg), so the object is posed from
  its own pixels and there is no room solve, and `room_on_focus` cannot act. From about frame 130 to 180 the
  tracker takes the standing box into the focus label (IoU against truth 0.94 -> 0.40, the label more than
  doubles); here the hand is labelled. *A 2D shortcut does not work* (`scan2/still_focus.py`: focus points
  tracked by optical flow against the background's image motion, a homography of the background label): the
  turned object often pauses (in a median frame 47 % of its true points move with the background within 1 px,
  in some frames all of them), and what stands in the room does not move with the background either (median
  2.9 px off: the background's motion is the table plane's, and anything standing up from it has parallax as
  soon as the phone moves at all). Telling a resting look-alike from a resting object needs the room's 3D
  solve, which needs the phone to move. Open: the tracker side (a second region of the same appearance that
  joins the mask between frames).
- *locally_symmetric (plain cylinder with one tab)* stopped the same way as feature_covered (COLMAP built no
  model); with the fix it is the refusal "too few views connect". exit_reentry's labels follow the wrong
  object after it comes back (focus IoU 0.47), which is where its broken solve comes from.
- *support_contact* had not been segmented: its preparation on 2026-11-12 failed with an error that no longer
  exists (`seed_problem` undefined); prepared again 2026-11-14 (job `20261114-180105-660c8c`).

**The same ten cases with `stereo_dense` and `room_on_focus` on** (`generality-v3x-rest.md`): release_recontact,
regrip, underside good as before (underside surface median 0.39 -> 0.27 mm); exit_reentry refused instead of
stopped; clutter better on every figure (surface median 0.53 -> 0.37 mm, F-score at 1 mm 0.675 -> 0.729) but
classed WRONG MODEL because its 90 % figure, the fingers, is 15.2 mm against a limit of 15; same_depth_distractor
pose ADD 4.37 -> 0.67 mm but surface p90 15.6 -> 22.3 mm; `room_on_focus` did not act on any of them (the phone
turned less than 30 deg). One real regression, from `stereo_dense`:

- *foreground_crossing: degraded (0.20 / 1.31 mm) -> WRONG MODEL (0.23 / 20.3 mm).* COLMAP wrote depth maps for
  all 146 views, and 138 of them were empty inside the mask: the views were compared with their six neighbours
  in time, and in this recording the object rests for long stretches, so consecutive views differ by a median
  0.5 deg and the six neighbours spanned 2.5 deg (same_depth_distractor: 0.3 deg per view; the real hand-turned
  duck 7.9, turntable_hand 2.3). Without baseline there is no depth; 38 % of the model stayed outline shape
  (8 % before) and bulged up to 41 mm. Now (`mvs.partner_list` with the views' directions, `MvsConfig.
  time_min_deg` 3, `time_max_deg` 60, `time_window` 90): walking away in time, a view takes only views at least
  3 deg from it and from the partners already taken; with fewer than two it gets COLMAP's choice. A steadily
  turned object keeps its plain neighbours (test). `queue5.py` reruns both cases and the real duck with it.

`queue4.py` reruns the four cases that stopped or were refused wrongly first (`generality-v4-fixed.md`).

`suite/prepared.json` now points camera_orbit at the new segmentation (the old one is kept under
`dev_camera_orbit_v0_r0_table_as_hand`); results `_v3` and `_v3x` of that case are from the old labels.
`queue4.py` reruns both cases with the fixes first (`generality-v4-fixed.md`).

### Open after these scans

- A length of the duck measured with a caliper, or a printed benchmark object: outline shape, solve's points,
  stereo and reference differ by 1 to 3 mm and no real measurement says which is right. The same for the 4 %
  between board and depth sensor.
- More light on the object for standing scans on a bright surface (or exposure metered on the object).
- `tight_outline` through the whole pipeline (queue4); if stereo models lose surface to it, use the tight shape
  only where stereo measured nothing.
- Placements with an object-anchored fit and a background-only track; a recording with two placements.
- `room_on_focus` on a look-alike at the target's distance and on real recordings.

## Defaults chosen by eye, a texture trial, and stereo that resumes (2026-11-15/16)

Experiments in `data/experiments/anyobject-20261112/` (queues 4 to 8, each from a frozen copy of the code).

### The reference duck is not ground truth

Until now the real ducks were scored against `data/reference_duck/2026-11-09-stationary-121357/
reference_with_bottom/duck_reference_neutral.glb`. That model is itself a phone scan: a silhouette-led shape
from the two standing recordings `cap8` and `baseline` (the same recordings as the regression suite's standing
duck cases), scaled by the same phone's depth sensor, with a partial underside from the in-hand recording. Its
own report calls it "an estimated development reference, not verified physical ground truth", with an outward
bias of the silhouette envelope and several millimetres of disagreement with the depth sensor. Projected into
the photos with our solves (placed by each run's fitted rigid transform) it does follow the outlines closely,
which is exactly what it was built from; that cannot show its hollows or its scale. The user ruled it out on
2026-11-16. Distances to it (`against_reference.json`, the regression suite's real-duck rows) measure agreement
between two phone-derived shapes, not accuracy, and no decision below rests on them. (Found on the way: in the
reference package as it stands, the cap8 masks and poses no longer reproduce its own silhouette check, IoU 0.07
instead of 0.94; the package's world-frame mesh was rewritten after that check. Not pursued.)

Real accuracy needs a caliper measurement of the duck or a printed benchmark object with known geometry
(docs/PRINT-BENCHMARK.md); the synthetic suites keep their exact ground truth.

### Judged by eye

Every model of the two real board scans (2026-11-12) and of the older standing recording `cap8` was rendered
the same way (neutral shading, five views, one coloured; `fusion/clean/render.py`, placed only to face the same
way) and shown side by side:

| letter | settings | standing duck | duck turned in the hand |
|---|---|---|---|
| A | defaults before 2026-11-16 | outline shape, stereo refused | stereo used, ~10 % per view |
| B | `tight_outline` | **cleanest and best overall** (user) | |
| C | `tight_outline` + `stereo_keep_outline` | most correct overall shape, but rough and pitted | **best of five** (user) |
| D | `tight_outline` + `stereo_dense` (old time partners) | | |
| E | `stereo_dense` (partners with the 3-60 deg rule) | | more detail, noisier than C |

What the label-free figures said agrees with that. On the standing duck C's carving goes 1.2 mm deeper than the
depth sensor in the signed median (B: 0.0 mm), the error of a group of farther views that read 2-3 mm too deep
between the solve's points (`fusion/CONCLUSION.md`). In the regression suite (`regression-v6k.md` against
`regression-v4t.md`) the ground-truth cases were about neutral with `stereo_keep_outline` (one printed partial
turn worse at the 90 % figure, 10.8 against 6.5 mm), and so were the key generality cases (`generality-v6k-key.md`).
`tight_outline` alone was about neutral on every ground-truth case (`regression-v4t.md`, `generality-v4t-*`).

**Cleaning C on standing objects did not work.** Four attempts on CPU from the saved depth, each checked by an
independent reviewer (`fusion/clean/{mesh_post,displacement,field_smooth,strict_votes}`): cleaning C's mesh
(pits filled, shards removed, smoothed), moving B toward C's low-pass displacement, smoothing the fused field
before meshing, and carving only where many distance-weighted views agree over a patch. All four were cleaner
than C and left the in-hand duck practically unchanged (except the displacement method, which stays at B
there); on the standing ducks all four landed between B and C, and the user still preferred B. The far views'
error is in the depth itself, so no filter can tell it from a real hollow; better standing stereo needs a better
capture (light on the dark glossy object, closer views).

**Now the defaults:** `tight_outline` on; `stereo_keep_outline` on, but only for an object posed from its own
pixels (`pipeline.keeps_outline`: `pose_source["used"] == "object"`, the hand-turned case). A standing object
posed from the room keeps the all-or-nothing guard (`report.stereo.kept_outline.skipped` says so); on the real
standing ducks that guard refuses stereo, which gives B. `stereo_dense` stays off; C with dense stereo is being
judged (`real/scan2_keep_dense`, queue8; to the eye more wrinkled than C). *Superseded on 2026-11-17: the route
condition is gone; the stereo depth's agreement with the solve's points decides for every route (see "One stereo rule
for standing and hand-turned objects").*

**Regression suite rebaselined** with these defaults (queue9, commit 1077604, `regression-v9.md`; all nine
cases pass the new `suite.json`). What the new baselines hold, against those of 2026-11-10:

- View counts are lower by construction (poses use the scan phase's frames only).
- The standing ducks are outline shapes now (stereo refused, 0 % stereo vertices), as the user chose.
- `fixture_b_smoke` (printed detail, partial turn, object poses) is worse with `stereo_keep_outline`: surface
  accuracy p90 4.8 -> 10.8 mm (6.5 with `tight_outline` alone), best-fit median 0.74 -> 1.19 mm. This is the
  one ground-truth case it hurts; the bound now holds it there, so a later change can show it back.
- `fixture_a` is still refused, but since 2026-11-13 by the pose check (depth sensor 14 mm off, stereo against
  the outlines) instead of with the old wording; its expected reason is now "could not be posed reliably".

### Texture: vertex colours stay

The user had found the early static scans better looking; that early result was Apple Object Capture, and our
models carry one colour per vertex (a trimmed mean of the views that see it), no texture atlas. Trial
(`texture/`, `RESULTS.md`): render the coloured model into every 8th trusted frame that was not used for
colouring and compare with the photo (mean absolute error, SSIM, gradient correlation, sharpness). OpenMVS 2.4
TextureMesh on the CPU (`--cuda-device -2`; its global seam levelling crashes with 0xC0000409, local levelling
corrupts the atlas) was unusable; a native best-view atlas (Potts labelling, charts, shelf packing) was sharper
but had seams and baked highlights; a hybrid (vertex colour plus clamped high-pass of the best view, gain 0.6)
trailed vertex colours by only 0.0015 SSIM on both scans. Vertex colours won on error and SSIM. Parked: what
limits sharpness is the capture (the glossy dark duck about 270 px across, motion blur), not the colouring.

### Stereo time, reuse and resume

PatchMatch stereo is 85-95 % of a run. Measured on 2026-11-16:

- **Reuse missed on floating-point noise.** Solving the same poses again changes them by up to 5e-12 relative;
  the stereo cache hashes the COLMAP text model, so 10-30 minutes of depth were recomputed for nothing. `mvs.
  prepare` now writes that model with 7 significant digits (`mvs._num`: under 0.001 px, about 10 nm at scan
  distance), and keeps a model file already written when the new one says the same up to 1e-6 relative or 1e-9
  absolute (`_same_numbers`), since a value on a rounding boundary still flips its last digit (Sol's review).
  Every existing stamp misses once. Also `_fingerprint` no longer includes the time-partner settings unless
  `partners == "time"`.
- **Interrupted stereo resumes.** COLMAP's patch_match_stereo skips a view whose depth and normal maps exist (one
  missing view of 260 took 8 s instead of the whole two-hour pass). `run_mvs` now writes `inputs.pending` once
  the partner list is in place; a later run with the same fingerprint skips the undistorter, removes maps an
  interruption cut short (`_drop_incomplete_maps`) and lets COLMAP do the rest. COLMAP makes every photometric
  map before any geometric one, and a geometric map reads its partners' photometric maps, so if any photometric
  map has to be made again, all geometric maps are made again too. Test:
  `test_interrupted_stereo_continues_where_it_stopped`.
- **The GPU is busy, not idle.** It draws about 60 of 400 W at "100 %": PatchMatch keeps one small image in
  flight. Three workers in one process (`gpu_index 0,0,0`) were slower (388 against 221 s for 24 views) and two
  processes only take turns, so neither helps. What saves time is not recomputing: fusion-only experiments
  replay saved depth on the CPU (`fusion/replay/replay.py`).

### Open

- A caliper length and two widths of the duck, or a printed benchmark object: the only way to measure accuracy
  on real captures.
- Better standing-object stereo through the capture (light, distance, sharper frames).
- Fingers in the focus label (`both`, `clutter`) and the resting look-alike (`same_depth_distractor`).

## Board removed; which input causes the error (2026-11-16)

**The printed board is gone.** The pose source is now the object's own pixels or the scene, nothing else;
`pose_source["used"]` is "object" or "scene". When the scene's poses are refused and the object is solved
again, `stationary.outlines_rejected` carries over only the evidence for that decision (`phone_turn`,
`object_spread`) and lists what it dropped under `invalidated` (Astra's review, 2026-11-12).

**Oracle ablation.** `evaluate_job.py --oracle-poses --oracle-pose-units m --pose-template OUT/sfm/sfm.npz
--frame-ids IDS.json` replaces the pose solve of a synthetic recording by its true poses: the template's real
image tracks are retriangulated at them (no point of the true mesh enters) and the scale is the oracle's
metres; second pass and outline refinement are off so nothing moves the poses again. With `--oracle-labels`
as well, `run_oracle_ablation.py JOB GT OUT [--mvs-views N]` runs the four combinations of estimated or true
poses and machine or true masks on one frozen frame list and writes `ablation.md`: the gap between pose rows
is the pose solve's error, between mask rows the segmentation's, and what remains with both true is the
reconstruction's own. `gt_eval.compare` now also reports completeness per octant of the true object
(`regional_completeness`), so a partial turn's missing side shows. Ported from Astra's isolated branch
(`accuracy/motion-surface-astra-20261112`); its other parts (learned stereo, pose proposals, board and
background reference fixes, stricter measured-support counting) were not taken: unrun on real captures, tied
to the board, or only a change of a reported label. Results: `experiments/recon-20261110/oracle-20261116/`.

First results (current defaults, surface accuracy median / p90 in mm, F-score at 1 mm):

| case | estimated poses, machine masks | true masks | true poses | both true |
|---|---|---|---|---|
| `turn_a` (full turn, textured box) | 0.46 / 1.30, 0.62 | 0.54 / 1.31, 0.73 | 0.11 / 0.85, 0.71 | 0.08 / 0.45, 0.87 |
| `fixture_b_smoke` (partial turn) | 1.01 / 10.7, 0.45 | 0.91 / 5.6, 0.46 | 0.77 / 12.4, 0.51 | 0.60 / 5.4, 0.53 |

On a full turn the pose solve is the largest error (true poses take the median from 0.46 to 0.11 mm, with
poses already within 1.6 mm ADD and 0.66 deg); the masks cost mostly completeness. On the partial turn the bad
tail (the p90 that `stereo_keep_outline` raised) comes from the masks, not the poses; what remains with both
true is the surface the clip never showed.

**AffineGS on the real hand-turned duck** (the only real capture on which it acts): with and without it the
mesh is identical, 0.000 mm apart everywhere (its 9 changed voxels do not survive meshing);
`affinegs-ab-20261116/duck_off`.

## Removed: four features that did not help (2026-11-16)

Judged by the user from before/after renders and the measurements above:

- **AffineGS** (`affinegs.py`, `prepare_affinegs.py`, `evaluate_affinegs.py`, support class 4 "learned"): it
  declined on both newer real scans and on the one real capture where it acted the mesh was identical with and
  without it, at 6 to 18 s and a depth-model load per job.
- **Dense stereo** (`stereo_dense`, `MvsConfig.partners="time"` and its settings): to the eye rougher and more
  pitted on the real hand-turned duck, at twice the stereo time. The stereo fingerprint keeps the removed
  partner settings at their old values (`mvs._settings`), so depth maps saved before stay reusable.
- **Outline refinement of the poses** (`silhouette.py`, `refine_outlines`, `evaluate_job.py --outlines`):
  never improved true pose error.
- **Static scene out of the focus label** (`clean_static_focus`, `stationary.StaticOnFocus`): removed only part
  of a look-alike and could erase a resting object; `room_on_focus` does that job better (on since 2026-11-16).

## Removed: the background reference and the scene-solve reuse (2026-11-16)

Both were tested for a gain in the model. The background reference gave small, inconsistent gains on the two
recordings it applies to; the scene-solve reuse gave wrong poses. Both were removed. Scripts and results:
`ScanForgeServer/data/experiments/recon-20261110/features-20261116/` (`rest_placement.py`, `inject_run.py`,
`share_route.py`, `outlier_check.py`). Plan challenged by Astra beforehand (prior: remove both).

**`background_reference`** (`room.py`, `reference.py`, `evaluate_reference.py`, `pose_source["background"]`;
about 9 minutes per in-hand job, a record only). What it could give:

- *Where it applies at all.* In the latest runs of the 9 regression and 15 generality cases, `room.relate`
  found a rest on two recordings only (`setdown`, `release_recontact`: 3.7 s, one placement each). Everywhere
  else the object turned all the time (0 s static) or the track failed (phone on a stand: no parallax;
  travel ratio below 0.2). No real capture has both: the in-hand duck (scan2) has a sound track and no rest;
  the toy on a bedsheet has a 6 s rest and a sheet that poses 9 of 100 frames.
- *Wrong views.* Its outlier flags are not wrong poses. Against truth: `fixture_b_smoke` flags 16 views
  with 0.2 to 1.06 mm ADD (trusted median 0.44), all during fast object motion; `setdown` flags one view as a
  212 mm jump that is 0.29 mm from truth; on `fixture_b` it flags one view at 0.41 mm and misses the trusted
  views of the last hold that are 4.7 to 5.0 mm off.
- *Posing the resting frames from the room* (the user's wish of 2026-11-12). Each rest's object-in-room
  placement from the background-only track (chordal-median rotation, position anchored at the object's
  centre, depth-sensor scale), put into the full reconstruction in place of the estimated poses of the frames
  the room posed (36 of 57 resting frames) and scored against truth. The pipeline is deterministic: a repeat
  of the control matched it to every digit.

ADD over all 159 registered frames (one frozen list); trusted views in brackets.

| recording | poses | ADD median / p90 (mm) | surface median / p90 (mm) | completeness median (mm) | F@1 / F@2 mm |
|---|---|---|---|---|---|
| `setdown` | estimated (control, 159) | 0.224 / 0.370 | 0.192 / 1.53 | 0.493 | 0.687 / 0.747 |
| | rotation from the room, position from the object solve (159) | 0.203 / 0.345 | 0.191 / 1.65 | 0.478 | 0.687 / 0.746 |
| | whole placement from the room (156) | 0.227 / 0.377 | 0.168 / 1.23 | 0.492 | 0.689 / 0.744 |
| | **true** poses for all 57 resting frames (156) | 0.148 / 0.328 | 0.160 / 1.30 | 0.499 | 0.686 / 0.739 |
| `release_recontact` | estimated (control, 159) | 0.179 / 0.700 | 0.194 / 2.08 | 0.448 | 0.688 / 0.771 |
| | rotation from the room (159) | 0.165 / 0.698 | 0.188 / 2.06 | 0.435 | 0.691 / 0.776 |
| | whole placement from the room (159) | 0.164 / 0.698 | 0.202 / 2.07 | 0.450 | 0.690 / 0.775 |
| | **true** poses for all resting frames (159) | 0.146 / 0.704 | 0.193 / 2.05 | 0.443 | 0.690 / 0.776 |

  The room's rotation is better than the object solve's while the object rests (0.13 -> 0.05-0.08 deg; ADD of
  the replaced frames 0.22 -> 0.16 and 0.15 -> 0.10 mm), its position is not. Rotation from the room improved
  every measure on `release_recontact` slightly and worsened the surface p90 on `setdown` (1.53 -> 1.65 mm).
  Even true poses for every resting frame (a ceiling for these two recordings, not for views a rest could add
  or for solves that break apart, which were not tested) move the model by hundredths of a millimetre with
  mixed signs: the object solve is already
  0.15-0.2 mm on resting frames, and the model's error is elsewhere (masks, unseen surface). Both recordings had
  been studied before, so a gain would still have needed a fresh recording to confirm it.
- Not tried, and why: bridging a regrip or joining split models (a room track says nothing about how the
  object was turned while out of sight, only about an unchanged placement); views missing from a rest (both
  recordings registered 159 of 159); a scale from the room (the same depth sensor gives it, within 1 %).

**`scene_object_share`** (off; reuse of a gyro-rejected scene solve as the object's own). Its route never ran
on any recording since the scan phase is read alone: real in-hand captures turn the phone 16-26 deg, below the
30 deg at which a scene solve is tried, and synthetic captures above it have the scene accepted by the gyro.
Forcing the attempt on six ground-truth recordings, it fired once (`turntable_hand`, 99.7 % of the points on
the object, 155 views handed on): those poses were 43 deg (median) and 43 mm ADD from truth, against 0.16 deg
and 0.35 mm for the object's own solve. (Where the scene solve is attempted anyway, a sound reuse would
save the object solve that follows; with poses this wrong there is nothing to save.) A
gyro-rejected scene solve is now never reused; the object is solved from its own pixels.

## `room_on_focus` on, and a hand inside the seed (2026-11-16)

The suite's `both` failed for two reasons in its labels: an identical block beside the target taken into the
focus label, and the hand that held the target. Both are now addressed. Results:
`ScanForgeServer/data/experiments/recon-20261110/features-20261116/` and `hand-20261116/`.

**`room_on_focus` (now on).** It acts only where a room solve passed the gyro and the object was still posed from
its own pixels: of the 15 generality recordings `both`, `setdown` and `co_motion` (from their reports and logs;
`co_motion` is refused while the object is solved, before the cleaning step);
on every other recording, and on the regression suite (the standing recordings take the scene route), it is
skipped, so only those three were run, with the same frozen code and saved solves, switch off and on:

| recording | switch off | switch on |
|---|---|---|
| `both` | degraded: ADD 0.97 mm, surface 0.82 / 13.2 mm, completeness 0.73 mm, 120/159 views trusted | degraded: ADD 0.36 mm, surface 0.43 / 13.3 mm, completeness 0.33 mm, 156/159 trusted |
| `setdown` (rests 40 % of the time) | good: 0.22 mm, 0.19 / 1.41 mm, 0.53 mm | identical |
| `co_motion` (nothing to reconstruct) | correct refusal | correct refusal |

The poses of `both` are now near those of true labels (0.31 mm); its 90th percentile is the hand. The rules were
set on `both` and `setdown`, and no third recording confirms them. `same_depth_distractor` (a look-alike while
the phone stands still) has no room solve and stays a wrong model.

**A hand inside the tap's mask** (segmentation, `track_video.hand_inside_seed`; SEGMENTATION-TRACKER.md "A hand
inside the tap's mask"): on `both` and `clutter` the seed mask had swallowed the hand and the hand gate rejected
it in every frame. Separated at the seed, with the skin test off for the magenta rendered hands: `both` degraded
-> good (ADD 0.97 -> 0.75 mm, surface 0.82 / 13.2 -> 0.48 / 1.98 mm), `clutter` degraded -> good (0.49 -> 0.34
mm, 0.54 / 14.8 -> 0.15 / 0.61 mm). It fires on none of the real recordings on disk; when it fires, the result
asks for review.

**Both together** (the defaults now, `both` with the hand separated and `room_on_focus` on): good, pose ADD 0.34 mm
(true labels: 0.31), surface 0.17 / 1.15 mm, completeness 0.24 mm, 159 of 159 views trusted; before both changes
degraded at 0.97 mm, 0.82 / 13.2 mm, 0.73 mm and 120 trusted.

Cost of `room_on_focus` where it acts: one more object solve (two if the cleaned labels give no
solve and the old ones are solved again); it does not compare the cleaned model with the uncleaned one.

## Three local models tested; the generative shape prior adopted (2026-11-17)

A decision study of three local-model additions: Prompt Depth Anything (metric depth from RGB + LiDAR), Hunyuan3D-Omni
(a generative shape prior conditioned on our points and one photo) and monocular normals (StableNormal-turbo, as installed
with Hi3DGen). In the first round none helped. In round two (below) the shape prior's carving helped a little and
consistently, and the user chose its strict form (carving and filling) as a default step: see "Adopted" at the end of this
section. PromptDA and the normals were not added. Everything lives
in `data/experiments/models-20261117/` (`notes/FINDINGS.md` has every number; `comparison.html` shows the renders;
`scripts/run_study.py CASE` re-runs the whole study on a case listed in `scripts/cases.json`, e.g. a printed benchmark
scan once it exists). Astra challenged the plan and Sol reviewed the results (both read-only); their corrections are in.

**How it was measured.** `scripts/lab.py` rebuilds steps 4-6 (outline shape, depth fusion with `stereo_keep_outline`
or the all-or-nothing guard, mesh, support, colour) from a finished current-default run, from a frozen copy of the code,
with the depth or post-step swapped. It reproduces the run's own model exactly (turn_a 0.408 / 1.230 mm, F@1 0.645).
- Cases: `turn_a`, `fixture_b` (full turn) and `fixture_b_smoke` (partial turn) against truth, plus the real duck turned in
  the hand (job 20261112-221207-2a4ad0) and the real standing duck (20261112-220806-1f903a).
- Truth surface is split into what PatchMatch measured, what was seen but not measured, and what no view saw.
- Real ducks are scored label-free on 32 / 28 withheld views (outline, LiDAR, photometric) and on half the solve's points.
  This hold-out is conditional: those views took part in the cached pose solve and lie 1.4-2.2 deg from a used view.

**Prompt Depth Anything (ViT-L): it inherits the LiDAR's noise at our distance.**
- Before fusion, at 20 cm against truth (`fixture_b`, close-range noise preset):
  - PromptDA: +3.6 mm signed bias, 4.8 mm per-view abs, 3.8 mm within-view MAD.
  - Its own LiDAR prompt: +0.2 / 4.7 / 4.5 mm.
  - PatchMatch: +0.2 / 0.54 / 0.22 mm.
- Against the solve's points on the real ducks: 6.1 / 7.5 mm abs, against 5.0 / 5.4 mm for the raw LiDAR and 0.8 / 1.7 mm
  for PatchMatch.
- Views disagree with each other by 3.5-4 mm, against 0.06-0.34 mm for PatchMatch.
- Two fix rounds (attention through SDPA with an fp16 encoder; a smoothed prompt like ARKit's) changed nothing.
- Fused, F@1 against truth:

  | | `fixture_b` | `fixture_b_smoke` | `turn_a` |
  |---|---|---|---|
  | current default | 0.765 | 0.446 | 0.645 |
  | PromptDA in place of PatchMatch | 0.647 | 0.326 | 0.524 |
  | PromptDA in PatchMatch's gaps | 0.723 | 0.432 | 0.644 |

- On the real in-hand duck, PromptDA depth alone takes outline agreement from 0.93 to 0.64. On the standing duck the guard
  refuses it.
- It is fast: 0.67 s per 1918 x 1442 frame, about 3 min a scan (PatchMatch takes 31 min). But it is not geometry at 17-30 cm.

**Hunyuan3D-Omni (point control): it invents the unseen side.**
- It fits the GPU: 7.9 GB peak, about 130 s per shape, 13 GB of weights.
- It needs its points upright in a canonical frame. Points in the photo's camera frame were ignored, and the shape filled
  its whole box.
- Alone and registered rigidly with our scale, its shape is lumpy:
  - `fixture_b`: 1.15 / 15 mm, F@1 0.50.
  - The real duck: wing-like sheets and toes appear where the hand was.
- Merged with a trust step:
  - Measured surface is frozen.
  - Outline-only surface may only be carved, at most 3 mm deep.
  - Surface that no view saw is filled where the outline shape and the agreed free space allow.
  - A final outline guard checks the result.
- Results of the merge:

  | case | F@1, default → merged | other effect |
  |---|---|---|
  | `fixture_b` (full turn) | 0.7647 → 0.7651 | completeness p90 2.09 → 1.96 mm, accuracy p90 1.60 → 1.66 mm: neutral |
  | `fixture_b_smoke` (partial turn), where a prior should help | 0.446 → 0.352 | filled unseen surface a median 11 mm from truth |
  | `turn_a` | 0.645 → 0.610 | |

- A first, looser merge also moved measured surface by up to 5 mm.

**Monocular normals: better directions, not better surface.**
- On outline-only surface the predicted normals are nearer the truth than ours:
  - `fixture_b`: 17 deg against 21 deg.
  - The partial turn: 17 deg against 50 deg.
- On stereo-measured surface they are worse: 18 deg against 12 deg.
- The refinement moved only outline-only vertices along their normals (rims and stereo vertices fixed), against plain
  smoothing with the identical vertices and bounds as the control. It turned the surface toward the truth's orientation
  (partial turn 50 → 42 deg, control 48 deg) but never placed it better:
  - F@1 0.7605 against 0.7645 (control) and 0.7647 (default) on `fixture_b`.
  - No measurable change on the real ducks (held-out IoU 0.920 for both).
- Cost: 0.25 s per view, 3.9 GB.

**The combination** of PromptDA and the prior was not run: neither showed promise alone.

**Round two (same day), after the user found the strict Omni merge and the smoothing better looking.**
- **Carve-only Omni.** The prior may only carve outline-only surface, at most 3 mm. Measured surface is frozen, the
  outlines are restored, never-seen surface is cut as the pipeline cuts it, and nothing is filled.
  - F@1 against truth:

    | case | default | carve-only (three seeds) | Omni strict (also fills unseen surface) |
    |---|---|---|---|
    | `fixture_b` | 0.7647 | 0.7665-0.7676 | 0.7651 |
    | `fixture_b_smoke` | 0.4463 | 0.4511-0.4538 | 0.352 |
    | `turn_a` | 0.6451 | 0.6452 | 0.610 |

  - Held-out photo SSIM, carve-only against default: in-hand duck 0.7144 -> 0.7168, standing duck 0.7121 -> 0.7194.
  - Held-out outline IoU, carve-only against default: in-hand duck 0.920 -> 0.913.
  - Two prior-free controls run through the same merge leave the default unchanged:
    - the generated shape replaced by a solid one;
    - the generated shape replaced by an empty one, so the cap and the outline restore alone decide.

    So the gain is the generated shape's, not the merge's.
  - A fixed 0.25 or 0.5 mm inset of the outline-only surface does not reproduce it.
- **What the change is.** A mostly even inward shift of outline-only surface, a median 0.17 mm (hand) and 0.24 mm
  (standing). Stereo-measured surface is untouched. It is too small to see at the comparison page's scale.
- **Seeds.** Three seeds give the same carving to 0.01 mm, although the generated shapes differ by a median 1-2.5 mm.
  The outline restore keeps only the part they agree on.
- **Edge-preserving smoothing of outline-only surface.** It moves under 0.1 % of the surface by more than 0.1 mm.
  Neutral: F@1 +0.000 to +0.001.
- **Table-plane cap for standing objects.** The underside is closed by the table plane, fitted to 12,196 of the scene
  solve's points: 0.39 mm residual, 1.3 deg from gravity. That replaces the 12 mm of outline shape that hung below the
  table. Label-free figures are about as good as Omni's fill, with measured rather than invented geometry.
- **Verdict.** Carve-only Omni helps, a little and consistently. Whether that is worth about 5 min per scan, a separate
  venv and 13 GB of weights is open until a printed object with exact CAD confirms it.

**Adopted: the shape prior, on by default, merged as "strict intersected with the pipeline's own solid".**

The path there, all on 2026-11-17, at the user's direction:
1. The user judged the strict merge (carving and filling) the best looking on the real ducks and chose it as the default.
2. With strict, the regression suite failed 6 of 9 cases (`models-20261117/notes/suite_prior.md`). Every failure is
   material the prior *added* where no view looked, rendered in `failures.html`:
   - `turn_a` with true masks F@1 0.738 -> 0.564: a block over the face the hand hid;
   - partial turn 0.447 -> 0.351;
   - both standing ducks: a wedge under the underside, 7.5 mm from the earlier scan.
3. Carve-only passed 9 of 9 (`suite_carve.md`). The user noticed, though, that strict removed outline junk that carve-only
   kept: the rod on the partial turn, the strings under `turn_a`'s small box.
   - Strict really removes it: 86 % of the model's surface more than 5 mm from truth is gone.
   - Strict-remove (the prior may only take material away, never add) removes about half. Lifting the 3 mm cap changed
     nothing. Turning the outline restore off changed nothing.
   - Strict's rebuild of never-seen regions takes junk away even where the generated shape is itself solid. Why is not
     fully explained.
4. "Intersect" keeps exactly strict's removals: the strict field, then only what both it and the pipeline's own field
   hold solid, with the pipeline's own trim of never-seen surface.

| case | default | strict | carve-only | strict-remove | intersect |
|---|---|---|---|---|---|
| `fixture_b_smoke` F@1 | 0.446 | 0.352 | 0.453 | 0.455 | **0.470** |
| `fixture_b_smoke`, worst-10 % error | 10.9 mm | 43.3 mm | 10.1 mm | 8.5 mm | **4.95 mm** |
| `fixture_b_smoke`, junk (> 5 mm off) left | 100 % | 28 % | 74 % | 47 % | **27 %** |
| `turn_a` F@1 | 0.645 | 0.610 | 0.645 | 0.652 | **0.656** |
| `fixture_b` F@1 | 0.765 | 0.765 | 0.768 | 0.768 | **0.770** |
| held-out photo SSIM, standing duck | 0.7121 | 0.7168 | 0.7194 | 0.7208 | 0.7208 |
| held-out photo SSIM, in-hand duck | 0.7144 | 0.7170 | 0.7168 | 0.7169 | 0.7170 |

Renders of all modes: `models-20261117/modes.html`.

The implementation:
- Code: `recon/prior.py` (condition, generation in a subprocess, registration, the merge ported from the study's
  `omni_merge.py`) and the pipeline's step "5b".
- Switches:
  - `shape_prior` (on);
  - `prior_mode`: "intersect" (default), "carve", or "strict" (fills unseen surface at the measured risk);
  - `PriorConfig`.
- Installation: `scripts/recon/install_shape_prior.sh`, into `~/ScanForgeServer/models/shape-prior`
  (`SCANFORGE_SHAPE_PRIOR_ROOT`): its own venv, the authors' code at commit 4d47c0c, 13 GB of weights and DINOv2-large.
  The generator loads the weights from that local path and runs offline.
- The stage's revision includes whether the prior is installed, its code commit and weights, and the generator script.
- Never stops a reconstruction. If the prior is not installed, fails or times out (20 min), or the merged shape
  contradicts the outlines, the model is built without it and `report.shape_prior.reason` says why. Cancellation is
  checked through the merge.
- Surface the prior moved gets support class 4, "prior-filled" (purple in `model_support.glb`). A stereo-measured
  vertex is never relabelled. The prior's working folder keeps only the condition photo, the generator's record and its log.
- Tests: `tests/test_recon_prior.py`, on analytic fields without the GPU model:
  - measured surface frozen exactly;
  - the 3 mm cap;
  - the three modes, and that intersect never adds material;
  - availability and runtime identity;
  - stereo labels kept;
  - the pipeline hook with a stand-in generator, accepted and failing.

  `tests/conftest.py` turns the prior off in tests unless `SCANFORGE_SLOW=1`.
- Cost about 5 min per scan in any mode (2.5 GPU, 8 GB; the rest CPU).

**Scope and what would reopen it.** These are verdicts on these models, these inputs and this integration. The evidence
is two synthetic objects with simulated LiDAR noise, one Omni seed, a conditional real hold-out and no physical truth.
- A real-world use of PromptDA needs a depth sensor that agrees with the object to well under 1 mm, or a model trained at
  object scale.
- A prior would need a shape model that follows its points to about 1 mm on the seen side before its unseen side can be
  trusted. The printed benchmark objects would test that.

## One stereo rule for standing and hand-turned objects (2026-11-17)

Until now the stereo rule depended on the pose route. An object posed from its own pixels (turned in the hand) got the
outline-restoring merge (`stereo_keep_outline`: `volume.keep_outline`, views claim solid 3 mm behind their surface). A
standing object posed from the room got the old all-or-nothing outline guard, which refused stereo on every real
standing duck, so those came out as outline shapes. Now every scan gets the same treatment, and a measurement decides
how far to trust the depth. The pose route still decides where the poses come from: it has a physical reason.
Everything is in `data/experiments/unify-stereo-20261117/` (`scripts/`, `results/`, `comparison.html`).

**The rule (`pipeline.py` step 5, `ReconConfig.stereo_max_point_gap_mm`).**
1. `mvs.point_agreement` measures, for every scan, how far the stereo depth lies from the pose solve's own surface
   points. It takes each point a stereo view observes (the point's mean reprojection error in the solve at most
   1.5 px), at the nearest pixel where the view sees it, inside the label, wherever the view has a depth. The figure
   is the median of |stereo depth − point depth| over these observations, in mm. A point seen by many views counts
   once per view; `points` counts distinct points and `point_abs_median_mm` takes each point's own median first.
   It does not depend on the outlines or the route. The full record goes to `stereo_agreement.json`, the summary to
   `report.stereo.point_agreement`. Its bias: points sit where features were found and stereo matched, the easier
   surface. It cannot see error between them, so it reads low where that error is large (the standing ducks).
2. Above 0.7 mm the depth is not used: the model is the outline shape, `report.stereo.refused` says why and a warning
   names the likely cause. With fewer than 200 distinct points nothing is measured and the depth is used.
3. Otherwise stereo is kept where it keeps the outlines, on every route: behind = truncation, restore, then the guard.
4. The pose alarm keeps its meaning. A plain, unrestored carve with views claiming solid only `stereo_behind` (1 mm)
   behind their surface is judged by the outline guard on every route (`stereo.alarm_outline_iou`, one extra depth
   fusion). Its verdict is `stereo.contradicted` and counts as "stereo contradicts the outlines", also when the depth
   was refused for its disagreement with the points. A refusal for that disagreement is not itself an objection to
   the poses; a refusal by the outline guard after the restore is (`stereo.refused_by_outlines`). The first version
   judged the alarm on the merge's 3 mm carve. Sol's review found that this weakened the standing route's alarm:
   cap8's paired loss p90 went 0.061 → 0.042 and baseline's 0.055 → 0.034, both under the limit of 0.05. With 1 mm
   the standing ducks are contradicted as before. Every ground-truth case with sound poses and the duck turned in the
   hand pass, so the hand-turned route, judged with 3 mm since 2026-11-16, gains no contradiction on any measured
   case. No run measured here has the depth sensor's alarm raised, so no outcome depends on it.
5. `stereo_max_point_gap_mm=None` turns the gate off; `stereo_keep_outline=False` gives the all-or-nothing guard on
   every route.

**The measure on every case** (`results/measure.json`; mm, pooled over observations):

| case | route | |stereo − point| median | in pixels of the stereo crop |
|---|---|---|---|
| `fixture_b` | object | 0.19 | 1.5 |
| `turntable_hand`, `release_recontact`, `underside` | object | 0.22-0.23 | 0.7-0.8 |
| real duck in hand: suite `duck`, scan2 | object | 0.24, 0.24 | 1.6, 1.9 |
| `camera_orbit` (the standing ground-truth case) | scene | 0.26 | 0.85 |
| `setdown`, `regrip`, `clutter`, `support_contact` | object | 0.26-0.30 | 0.9-1.0 |
| `fixture_b_smoke`, `foreground_crossing`, `both` | object | 0.31, 0.33, 0.39 | 2.4, 1.1, 1.3 |
| `turn_a` (640 px); with true labels | object | 0.51; 0.58 | 1.0 |
| `same_depth_distractor` (a look-alike inside the label) | object | 0.66 (1.24 in the older run with 4 mm pose error) | 2.2 (4.1) |
| `fixture_a`, `fixture_smoke` (refused: wrong poses) | | 0.81, 1.03 | 6.2, 7.9 |
| real standing ducks: `stationary_cap8`, `stationary_baseline`, scan1 | scene | **0.85, 1.09, 1.44** | 5.8, 7.5, 7.9 |
| `co_motion` (refused: nothing to reconstruct) | | 1.74 | 5.3 |

`turn_a_oracle` (true labels) measures 0.58 in the pipeline's own report (`measure.py` could not rebuild its crops).
`same_depth_distractor`'s 0.66 is from the stereo of a run of 2026-11-16 that left no report
(`results/measure_v1.json`); the run used everywhere else here (pose error 4.4 mm) measures 1.24.

Pooled over observations (the gate) or point by point (`point_abs_median_mm`, each point's own median first), in mm:
sound cases 0.19-0.58 pooled and 0.26-0.78 point by point (the in-hand ducks 0.62 and 0.78: their points are seen by
few views each); wrong poses, wrong labels and the real standing ducks 0.81-1.74 pooled and 1.61-2.42 point by
point (cap8 1.76, baseline 2.14, scan1 2.25). Both split the cases the same way. Point by point the gap is relatively a
little wider (×2.1 against ×1.5), but nothing here says which is the better statistic. Long tracks weigh heavily in the
pooled figure: in cap8, 1164 points give 3156 observations. Every case has at least 451 distinct points with a depth.

**No per-view gate.** On scan1 the "far views" (frames 1874-1972) read 1.31 mm, the other views 1.43 mm: the
error is spread over all views, not confined to that group. A per-view limit of 0.75 mm would keep 11 of 110 views on
scan1, 49 of 117 on cap8 and 29 of 95 on baseline. Models with such a gate were not built, so its effect is not
measured. The gate is per scan.

**Against truth: stereo helps on every case, and keeps helping far beyond the gap.** Steps 4-6 were rebuilt from each
finished run with `lab.py` (frozen copy of the code, without the shape prior). Each run was rebuilt three ways: outline
shape alone, kept stereo (the new rule), and plain stereo with the all-or-nothing guard (the old standing rule). F@1
and the accuracy median against truth (pose gauge):

| case | measure | F@1 outline / kept / plain | accuracy median, mm |
|---|---|---|---|
| `turn_a` | 0.51 | 0.473 / 0.645 / 0.649 | 0.71 / 0.41 / 0.38 |
| `fixture_b` | 0.19 | 0.668 / 0.764 / 0.748 | 0.53 / 0.38 / 0.39 |
| `fixture_b_smoke` | 0.31 | 0.239 / 0.447 / 0.466 | 8.35 / 1.01 / 0.93 |
| `camera_orbit` (standing) | 0.26 | 0.446 / **0.793** / 0.777 | 1.08 / **0.17** / 0.24 |
| `turntable_hand` | 0.23 | 0.687 / 0.877 / 0.870 | 0.49 / 0.15 / 0.16 |
| `both` | 0.39 | 0.416 / 0.604 / 0.665 | 1.31 / 0.82 / 0.76 |
| `setdown` | 0.26 | 0.440 / 0.684 / 0.664 | 0.85 / 0.19 / 0.21 |
| `release_recontact` | 0.22 | 0.608 / 0.677 / 0.667 | 0.55 / 0.20 / 0.21 |
| `regrip` | 0.26 | 0.543 / 0.865 / 0.851 | 0.77 / 0.12 / 0.13 |
| `underside` | 0.22 | 0.499 / 0.592 / 0.586 | 0.58 / 0.35 / 0.37 |
| `clutter` | 0.28 | 0.496 / 0.678 / 0.674 | 1.06 / 0.49 / 0.54 |
| `foreground_crossing` | 0.33 | 0.262 / 0.590 / 0.586 | 4.65 / 0.26 / 0.29 |
| `support_contact` | 0.30 | 0.219 / 0.492 / 0.484 | 16.6 / 0.44 / 0.50 |
| `same_depth_distractor` (old run) | 1.24 | 0.071 / 0.121 / 0.108 | 5.78 / 3.01 / 3.13 |

No truth case with a model lies above 0.66 mm, except that wrong-pose run of `same_depth_distractor`, and there stereo
still helps. So the truth cases alone cannot place a limit. To probe further, a spatially correlated error was put into the
depth of four truth cases (`scripts/perturb.py`). Every pixel's axial depth moves by A × g(X), with g a random field
over the object evaluated at the 3D point the pixel sees. Views that see the same place are wrong by the same amount
along their own axes. They therefore err together, as on the standing ducks, but they do not read exactly one shared
wrong surface. The numbers hold for this error model; the ducks' own error is not reproduced by it. Two forms were used: "smooth" (wavelength 20-40 mm) and "rough" (3-6 mm, pits). Kept stereo against
the outline shape, F@1:

| case (outline shape F@1) | injected A, mm → measure, mm → F@1 with kept stereo |
|---|---|
| `fixture_b` (0.668), smooth | 0 → 0.19 → 0.765; 1 → 0.79 → 0.752; 1.5 → 1.16 → 0.734; 2 → 1.53 → 0.717; 3 → 2.27 → 0.686 |
| `fixture_b`, rough | 0.5 → 0.43 → 0.763; 1 → 0.74 → 0.754; 2 → 1.39 → 0.719 |
| `camera_orbit` (0.446), rough | 0.5 → 0.46 → 0.793; 1 → 0.76 → 0.785; 2 → 1.41 → 0.710 |
| `fixture_b_smoke` (0.239), smooth | 1 → 0.79 → 0.431; 2 → 1.32 → 0.420; 3 → 1.84 → 0.408 |
| `turn_a` (0.473), smooth | 1 → 1.02 → 0.593; 2 → 1.69 → 0.516; 3 → 2.42 → **0.464** |

Against truth, kept stereo stays better than the outline shape up to a measure between 1.7 and 2.4 mm (`turn_a`
crosses between its samples at 1.69 and 2.42; `fixture_b` is about even at 2.27). That is well above the real standing ducks (0.85-1.44). The outline guard
never fired on any of these: an error that all views share keeps the outlines. Caveat: the injected error moves the
depth at the solve's points too, so the measure sees all of it. On the real ducks the error sat between the points
(fusion/CONCLUSION.md), so the same measure means a larger error there.

**The real standing ducks, label-free** (`lab.py`: the odd half of the solve's points, and 28-32 withheld views).
Neither is independent. The points took part in the pose solve and are written into the stereo inputs, though not into
the merge; the withheld views took part in poses, scale and consensus. So these figures show agreement with the solve,
not accuracy. Outline shape → kept stereo:

| | scan1 | cap8 | baseline |
|---|---|---|---|
| solve's held-out points, signed / abs median, mm | −1.00 / 1.94 → −0.12 / 1.27 | −0.98 / 1.66 → −0.02 / 0.97 | −1.18 / 1.75 → −0.13 / 1.01 |
| held-out photo SSIM | 0.712 → 0.706 | 0.778 → 0.756 | 0.779 → 0.756 |
| held-out photo MAE | 13.97 → 13.38 | 10.56 → 10.01 | 10.22 → 9.37 |
| held-out outline IoU | 0.960 → 0.956 | 0.998 → 0.995 | 0.999 → 0.997 |
| depth sensor, signed median, mm | −0.08 → −1.28 | +0.24 → −1.13 | +1.12 → −0.06 |

Kept stereo is closer to the solve's own points: the outline shape stands about 1 mm outside them. It is also closer
in colour. It is less alike in structure (SSIM) and a little worse on the outlines. That is the user's own verdict in
numbers: "most correct overall shape, but rough and pitted". On the duck turned in the hand (scan2, measure 0.24) the
same comparison goes the other way in structure: points 1.27 → 0.94 mm, SSIM 0.703 → 0.714, outline IoU 0.924 → 0.920.

**So the limit is not set by truth.** 0.7 mm lies in the empty gap between the highest sound case (0.58,
`turn_a_oracle`; the real in-hand ducks 0.24) and the lowest real standing duck (0.85). Any value from 0.59 to 0.80 gives the same
decisions on every case measured here (`fixture_a`, refused for its poses, reads 0.81). What puts the standing ducks on the outline side is the user's judgement by eye
of 2026-11-16, which this gate now reproduces without the route. That is one object, in one light, in three recordings.
There is no truth for them. The solve's own points agree better with their stereo models; held-out photos agree less
in structure. With a
limit of about 2 mm (below every truth crossing, above every real duck) the standing ducks would get stereo: one
number in `ReconConfig`. A printed benchmark object recorded standing, in good and in poor light, is what can settle it.

**What changed in the models** (full pipeline, shape prior on, `queue.py`; before = HEAD 9bdf646, after = this rule):

- `camera_orbit` (standing, ground truth; measure 0.26): plain stereo with the guard → stereo kept where it keeps the
  outlines. Against truth: accuracy median / p90 0.238 / 1.901 → **0.167 / 1.617 mm**, completeness 0.279 / 11.31 →
  0.198 / 11.48 mm, F@1 0.769 → **0.797**, F@2 0.848 → 0.853. Better on everything but completeness p90 (+0.17 mm).
- `same_depth_distractor` (a look-alike inside the label; this solve has a 4.4 mm pose error; measure 1.24):
  delivered as a degraded model (surface 2.94 / 10.83 mm, completeness 6.1 mm, an open, torn shell) → **refused**.
  The depth is not used, the outline shape is 21 mm from the depth sensor and the views cover 13 % of the directions,
  so the existing pose check refuses it. Its expectation ("open") allows both.
- Unchanged, checked: the real standing duck scan1 (bit-identical mesh; "refused" now names the 1.44 mm instead of
  the guard), all seven model cases of the regression suite including both standing ducks (bit-identical meshes),
  and the two refusal cases with the same reasons: `fixture_a` still "stereo depth contradicts the outlines", sensor
  14 mm; `fixture_smoke` sensor 25 mm instead of 10 mm, since without stereo its outline shape is fatter. Every
  object-route case below the limit takes the same code path as before.

**Regression suite** (`regression-new.md`): 9 of 9 pass against the bounds of `suite.json`, no rebaseline and no bound
moved. The standing ducks now report `stereo.refused` (0.85 and 1.09 mm) instead of the guard's refusal.

**Generality** (first version of the rule, `generality-new-*.md`). Good: `turntable_hand`, `camera_orbit`, `setdown`,
`release_recontact`, `regrip`, `underside`. Allowed by "open": `foreground_crossing` degraded, `same_depth_distractor`
refused (above). Correctly refused: `co_motion`. Its scene-route attempt still names "stereo depth contradicts the
outlines", so the alarm works on the standing route with the gate on. Fail as before this change: `both` and `clutter`,
degraded by the fingers inside the focus label (surface p90 12.8 and 13.4 mm). Both are on the object route below the
limit, so they took the code path of HEAD. `support_contact` degraded (allowed by "open"; surface 0.41 / 2.89 mm).

**Final round** (the code as it stands, after Sol's review: alarm on a 1 mm carve, distinct points counted; results
`*unifyfinal*`, `real/*_final`): Regression suite (`regression-final.md`): 9 of 9 pass, no bound moved. All seven model cases are bit-identical to
HEAD's runs; the standing ducks are refused by the measure (0.85, 1.09) and are again `contradicted` by the 1 mm
alarm, as under HEAD; `fixture_a` and `fixture_smoke` are refused for the same reasons as under HEAD.
Key generality cases (`generality-final-gen_final_key.md`): `turntable_hand`, `camera_orbit` and `setdown` good, with
meshes bit-identical to the first version (`camera_orbit` 0.17 / 1.62 mm, F@1 0.797 as above). `co_motion` is correctly
refused, its scene attempt still "stereo depth contradicts the outlines". `same_depth_distractor` is refused as in the
first version (allowed by "open"; the runner labels a refusal of an "open" case INCORRECT REFUSAL and passes it).
`both` is degraded as before (0.43 / 12.66 mm). Its mesh differs from the first version through its second-pass
re-solve (measure 0.30), not through the rule.

- Real standing duck scan1: bit-identical to HEAD (and to the first version). The depth is refused at 1.44 mm, and the
  1 mm alarm carve gives exactly HEAD's old guard figures (outline agreement 0.858, paired loss p90 0.097:
  contradicted, as before). The depth sensor is 4.7 mm off, under its alarm, so the model is delivered.
- Real duck turned in the hand, scan2: stereo kept where it keeps the outlines in HEAD, in the first version and in
  the final code (measure 0.24 mm, 21-22 % of the vertices stereo-measured, the 1 mm alarm passes at 0.016). The
  meshes are not identical: 225,566 (HEAD), 227,493 (first version) and 227,434 (final) vertices, 79.28 / 78.75 /
  78.74 mm wide, volume 136.60 / 136.15 / 136.14 cm³. The rule does not cause this; the inputs differ.
  - The first pose solve is byte-identical in all three runs. The second pass (`sfm.continue_solve`, re-registering
    48 dropped views) is computed again on every run and does not come out the same. HEAD's trusts 267 views, the two
    others 262. Against final, HEAD's cameras differ by 0.15 % in scale and a median 0.51 mm in position after a
    similarity fit; the first version's agree with final's to 0.00 mm.
  - So the stereo inputs differ and PatchMatch was recomputed in each run (different input fingerprints, depth maps
    written at 21:18, 23:12 and 23:52). The measure reads 0.237 / 0.241 / 0.243 mm on the three sets of depth maps.
  - First version against final: same poses, recomputed depth, and the code differs only in the alarm, which writes
    to the report. The meshes differ by 59 vertices, ≤ 0.34 mm in extent and 0.004 % in volume. That is the size of
    the noise from recomputing the depth alone. The rest of HEAD's difference comes from its different second pass.
  - Open, found here: the second pass is not cached and not repeatable, so every rerun of a hand-turned scan with
    dropped views recomputes its stereo (about 30 minutes for scan2) and shifts the model by a few tenths of a mm.

Comparison page with before/after renders (`fusion/clean/render.py`, same views, neutral shading) of every changed
model: `data/experiments/unify-stereo-20261117/comparison.html`.

Tests: `test_recon_core.py::test_one_stereo_rule_whatever_the_pose_route`, `::test_stereo_agreement_with_the_solves_points`,
`::test_stereo_that_contradicts_the_outlines_is_not_used` (gate and guard separately) and
`test_recon_stationary.py::test_one_stereo_rule_for_standing_and_hand_turned_objects`. The last one runs a standing and
a hand-turned analytic capture through the whole pipeline: true depth is used on both routes; depth 2 mm too deep in
every view is refused on both, with the poses not objected to; without a limit the same depth is used.

## Before the printed benchmark: caches, unchecked stereo, full resolution, passes (2026-11-18)

Four PC-side changes made before the prints are scanned (EXISTING-PRODUCTS.md R2, R7, R11; the
capture side is in CAPTURE-INPUT-QUALITY.md, "2026-11-18"). Processing of existing 1920 × 1440
recordings is unchanged: same code path, same cache identities; only report fields were added.
Results: `data/experiments/preprint-20261118/`.

**Regression suite** (measured 2026-11-18, frozen code, `regression-preprint.md`): 9 of 9 pass with every
metric equal to its baseline and no bound moved; all seven model meshes are bit-identical to unify-stereo's final
runs of 2026-11-17 (same `model.ply` SHA-256). Every stereo case reports `check.state` "passed" (the two standing
ducks "refused", as before) and none is `not_checked`; no case is above 1920 px, so `full_resolution` never applied.

### The second pass is reused, so a rerun gives the same model

`sfm.continue_solve` (the second pass that registers dropped views again, "Views attached wrongly")
ran COLMAP's mapper on every run. The mapper is not repeatable, so every rerun of a hand-turned scan
with dropped views moved its poses, recomputed its stereo (about 30 min on scan2) and moved the
model by tenths of a mm (found in "One stereo rule", above). Now the second pass is kept in
`sfm/again/` with `inputs.json`, the identity of everything it reads:

- the first pass's own stamp `sfm/inputs.sha256` (dataset, frames, masks, images, settings,
  COLMAP: everything its database was built from);
- the bytes of the first-pass model it continues;
- which views stay and which are taken out, the frame-to-image names;
- the SfM settings and the exact commands; the COLMAP executable's identity.

Not the database file: COLMAP's mapper writes to it on every run (its time stamp moved on scan2), so
its bytes are no identity of the matches in it. An answer that is no continuation of the trusted
model is remembered too. The consensus still judges the reused result each run, so adoption follows
the current settings. The shape prior's generator (a GPU diffusion run with a seed) is kept the same
way (`prior/generate.inputs.sha256`: condition photo, conditioning points, generator script,
settings, and, after Sol's review, the model code's commit and files and the weights' size and
date), because seeded GPU generation need not repeat bit for bit.

Tests: `test_recon_second_pass_cache.py` (a COLMAP stand-in that answers differently on every call:
an unchanged rerun runs nothing and returns identical poses, points and files; a changed trusted
set, first pass, model, setting or image set each solves again; a refused continuation is
remembered).

Real check (measured 2026-11-18; scan2, the duck turned in the hand, job 20261112-221207-2a4ad0, run
twice into one folder from a frozen copy of the code, `queue.py` steps `scan2_run1/2`,
`cache_check.json`). Both runs start from unify-stereo's first pose solve.

| | run 1 | run 2 (unchanged rerun) |
|---|---:|---:|
| second pass | computed: 48 dropped views registered again, 250 → 262 trusted, adopted | reused, same record |
| stereo | 1,682 s (new poses, recomputed) | 32 s (reused) |
| shape prior | 283 s | 85 s (generation reused) |
| whole run | 2,095 s | 239 s |
| model.glb / .ply / .stl, model_support.glb, surface_object.ply, registration.npz, support.npz | | **bit-identical** (same SHA-256) |

Run 1's model is not identical to unify-stereo's final run of the same scan (its second pass was
computed again once more, for the last time): 120 stereo views instead of 119, extent 78.97 × 77.59 ×
105.00 mm against 78.74 × 77.76 × 105.03, the same size of difference as described in "One stereo
rule". From now on a rerun of this folder repeats run 1 exactly.

### "Stereo not checked" (R11)

With fewer than `stereo_min_agreement_points` (200) distinct pose-solve points carrying a stereo
depth, the stereo rule ("One stereo rule") measures nothing and uses the depth anyway; with
`stereo_max_point_gap_mm=None` it is not measured either. Such depth only meets the outline guard.
Now `report.stereo.check` says `{checked, state: passed | refused | too_few_points | gate_off,
points, min_points, abs_median_mm, limit_mm, reason}`, `report.stereo.not_checked` is true when
depth shaped the model unchecked, a warning starting "Stereo not checked:" is added, and the job's
model summary carries `stereo_status` (`used`, `not_checked`, `refused`, `unused`) and the check.
The web page (which the app opens for a PC result) shows "Stereo not checked" in warning colour,
or the measured agreement when it was checked. No model changes. Tests:
`test_recon_core.py::test_stereo_check_states` (199/200 boundary, missing count, gate off) and
`::test_stereo_not_checked_is_reported` (whole pipeline: the same true depth unchecked with a huge
point minimum, checked and passed with the default; no stereo, no flag),
`test_capture_passes.py::test_web_page_names_the_passes` (the web note).

### Full-resolution recordings (R2)

A 4032 × 3024 recording used to be reduced to 1920 × 1440 at ingest (`hh_max_side`), silently.
Found on the way: COLMAP 4.2.1's ALIKED extractor reduces every image to 1600 px unless told
otherwise (`FeatureExtraction.max_image_size=-1`). Measured 2026-11-18 on one frame: a 1920 px
frame gives 789 features with the default and with 1600, 997 at 1920; the same frame enlarged to
4032 gives 802 with the default, 2262 at 4032 and 422 at 1024. So every solve so far used 1600 px
features; that stays the default for 1920 recordings (changing it would change every solve).

- Ingest: a recording whose longer side is above `hh_max_side` and at most
  `hh_full_res_max_side` (4032) keeps its native size as the working size; intrinsics follow the
  working size as before (`adapter.working_side`, `build_camera`). Segmentation still runs on
  `hh_track_side` (1024) frames. The decoded-storage limit grows with the working pixels (× 4.4).
  The new setting enters the ingest fingerprint only for such recordings.
- Reconstruction: `ReconConfig.full_resolution` (off by default since the synthetic result below; turn it on
  per run with `evaluate_job.py --set full_resolution=true`): images wider than 1920 px get features at
  their own width (`SfmConfig.max_image_side`, left out of the solve's fingerprint while unset) and
  stereo crops up to `1100 × width / 1920` px (2310 at 4032). Off, a 4032 recording is processed with
  the 1920 budgets on its full-size images. `report.resolution` records image width, feature size,
  stereo size and outline width for every run.
- Not scaled (open): pixel tolerances such as PatchMatch's 1 px geometric consistency and the stereo
  rule's 1.5 px point error mean half the angle at 4032. The hull still carves at 960 px.
- For a fair A/B, process both arms the same way and also process the 4032 recording with
  `full_resolution=false` and with `hh_full_res_max_side=0` (its own 1920 copy): that separates what
  the capture gives from what the processing budget gives.

Tests: `test_full_resolution.py` (working size, intrinsics against a reduced copy, storage limit,
ingest fingerprint unchanged for 1920 jobs and read-only, explicit feature size, the policy).
Synthetic end to end, measured 2026-11-18 (`data/experiments/preprint-20261118/synth4k.py`, frozen code;
`results.json`, `recon/<arm>/evaluation.json`). The printed-duck fixture (preset `b_smoke`, 120 frames, 100
used) was rendered at both sizes, packed as a phone recording (LiDAR noise model), ingested, segmented and
reconstructed against truth. The `r4032 budget` arm is the same 4032 job with `full_resolution=false`.

| | r1920 | r4032 full | r4032 budget |
|---|---|---|---|
| reconstruction time | 1309 s | 4662 s | 1729 s |
| of which pose solve / stereo (from file times) | ~1 / ~15 min | ~41 / ~31 min | ~2 / ~22 min |
| peak RAM (process tree) | 26.8 GB | **49.8 GB** of 61.5 | 27.1 GB |
| peak GPU memory | 11.5 GB | 15.7 GB of 16 | 11.1 GB |
| output on disk | 1.5 GB | 6.1 GB | 3.4 GB |
| recording / job after ingest | 43 MB / 0.40 GB | 148 MB / 0.75 GB | (same job) |
| ingest + segmentation | 155 s | 205 s | — |
| pose ADD median / p90 | 0.52 / — mm | 0.40 / 0.81 mm | 0.47 / 0.96 mm |
| scale error | +0.90 % | +0.68 % | +0.80 % |
| accuracy median / p90 | 1.16 / 18.22 mm | 0.79 / 4.90 mm | 0.82 / 10.00 mm |
| completeness median / p90 | 1.68 / 12.87 mm | 1.47 / 8.88 mm | 1.53 / 9.52 mm |
| F@1 mm / F@2 mm | 0.373 / 0.609 | 0.474 / 0.671 | 0.462 / 0.636 |
| stereo check: points, median gap | 1307, 0.38 mm | 3282, 0.18 mm | 1682, 0.31 mm |

All arms registered 100 of 100 views and passed the stereo check. Measured: the 4032 path runs end to end;
most of the median gain is already there with the 1920 budgets (F@1 0.462 against 0.474); processing at
full size mainly halves the p90 error (10.0 → 4.9 mm), at 2.7 × the time and 1.8 × the RAM of the budget arm.
Inferred, not measured: (1) one render per size and the mapper is not repeatable; this r1920 is below the suite's
`fixture_b_smoke` of the same preset (F@1 0.47), so differences of ~0.1 in F@1 are within what one fresh render
can move. (2) Renders have no motion blur, rolling shutter or real sensor noise, so the real gain is likely
smaller. (3) The RAM peak is the risk for real scans: 100 views took 49.8 GB; a 260-view scan at full
resolution may exceed the PC's 61.5 GB. Which stage peaks was not recorded (the sampler kept only the
maximum); the pose solve is the stage that grew most in time (≈ 40 ×). Decision (user, 2026-11-18):
`full_resolution` is off by default; a 4032 recording is processed with the 1920 budgets on its full-size
images, and full size is turned on per run once a real scan shows the memory fits.

### Passes of one object

Every job records its recording's `capture` identity (`handheld/passes.py`): group (the app's
project UUID), pass id, index, role (first / flip), previous and replaced pass, size and capture
settings. `GET /api/groups/{group}` lists the passes of an object in order with where each
recording, dataset and model is; the job page lists the other passes. Each pass is processed on
its own; no joint solve (EXISTING-PRODUCTS.md R7 remains open). Tests: `test_capture_passes.py`.

## Speed (2026-12-03/05)

Goal: the shortest run at no measurable loss. Each change was first measured on its own (equal or
bit-identical output where possible), then judged on the suite. Results and scripts:
`data/experiments/speedup-20261203/` (`CHECKPOINT.md` is the log).

| Step | Before | After | Loss |
|---|---|---|---|
| Stereo (PatchMatch), build16, 80 views | 819 s | ~300 s | 97.8 % of the consistent pixels; 97.5 % within 0.5 mm of the old depth, median 0.06 mm |
| Shape prior: signed distance of the generated mesh, fixture_b | 59 s of the 138 s cached prior | a few s | none (bit-equal merge, tested) |
| Shape prior: VAE decode to a mesh | 88-98 s | 7 s | same faces, vertices within 1e-6 (normalised) |
| Shape prior: nearest-surface lookups in the merge | 45 s, one thread | ~5 s (`workers=-1`) | none (model files byte-identical) |
| Ray casting for the outline and support checks | whole image | the mesh's projected box | none (bit-equal, tested) |
| ICP of the prior to the hull | tree rebuilt per iteration | built once | none (identical transform) |
| Matching of a standing object's scene solve (2026-12-10) | 5.0 min, all pairs (cap8) | 1.6 min, pairs under 45 deg by the gyro (32 %) | none measurable: suite cap8 F@2mm 0.893 / −0.32 %, held-out 0.896 / −0.50 % |

- **Stereo** (`mvs.py`): `window_step` 2 (every other pixel of the 11 × 11 window) and 3 geometric
  iterations instead of 5. Measured alone: two parallel COLMAP processes gave nothing (bit-identical,
  833 s); 2 geometric iterations 191 s but 0.90 of the pixels; 8 sources 730 s at 0.88; 8 samples 509 s.
  The settings are part of the stereo cache identity; old caches made with other settings are recomputed
  once.
- **Prior** (`prior.py`, `shape_prior_generate.py`): the generator subprocess now takes 41 s instead of
  130-140 s, and the step's own work (registration, signed distance, merge, outline check) 50 s instead
  of 92 s on fixture_b. `fast_decode` has to be passed to the pipeline call: `__call__` resets the VAE's
  flag to its own argument, which defaults to False. `GridSdf` computes the exact signed distance only in
  the band the merge reads, using a stride-4 coarse grid and the 1-Lipschitz bound to find that band. The
  decode uses the model's own hierarchical extractor (`fast_decode`, FlashVDM), which queries the
  network only near the surface. It is not exact in principle (a part thinner than the 128³ level's band
  could be missed), but on fixture_b the meshes have the same faces. 30 diffusion steps instead of 50
  saved 13 s, changed the shape, and were not taken.
- **Ray casting** (`render.py`): the window is the projected bounding box of the mesh's convex-hull
  vertices (projection is linear-fractional, so its extremes lie there). With a margin for float32
  rounding, it falls back to the whole image when the mesh is near the camera plane.

**Measured, not adopted:**

- **Batched LightGlue** (`lightglue.py`, `SfmConfig.match_engine="batched"`, opt-in): the same ONNX
  weights COLMAP uses, run in batches in PyTorch. Matching for all pairs took 78 s instead of 460 s.
  98.2 % of the matches and 99.8 % of the pair decisions are the same as COLMAP's. It was still not
  made the default. The incremental mapper is not repeatable: the duck's six solves (three per
  database) differ from each other by 36-94 deg p90. On fixture_b the batched database gave the same
  solve three times, 0.5-0.8 deg off the true poses (ADD p90 5.05 mm against 2.70 mm). COLMAP's own
  database solved correctly twice in three runs; the third was broken (130 deg). A pose bound in the
  suite therefore comes from a single draw of a chaotic process.
- **fp16 / TF32 in LightGlue**: 91 % / 97.8 % match agreement. Rejected.
- **Segmentation**: 0.159 s per frame (1200 frames in 213 s, GPU 64 % busy). The time goes to the HF
  SAM2 tracker's GPU work and kernel launches, and to a GPU sync in `_process_object_pointers`. Nothing
  lossless was found. The 0.29 s per frame logged by the job came from sharing the GPU with another run.
- **Threads for numpy splatting**: matmul from Python threads crashes the server's venv (access
  violation from its BLAS/OpenMP). Don't.

**Suite** (`suite_val.md`, code 4f0187a with the KD-tree change measured byte-identical on top of it;
poses reused from main's runs, stereo and prior recomputed): fixture_b and the real duck pass. Every
metric is within its bound and close to main's baselines: fixture_b ADD p90 2.40 mm (baseline 2.70),
surface accuracy 0.38 / 1.58 mm (0.38 / 1.55), F@1 0.767 (0.769). The duck is 0.81 / 3.86 mm to the
reference (0.82 / 3.68) with F@2 0.836 (0.834). Times per step for fixture_b with 80 stereo views: stereo
320 s (main 744 s on the same, though contended, machine) and prior 158 s (main 290 s). The prior's
non-generation part has since dropped by a further 42 s. The pose solve is unchanged, about 7 min with
COLMAP matching. The other seven cases ran with the stereo, signed-distance and ray-casting changes
(then with batched matching, `suite_new.md`) and passed. They have not yet run with fast decode and
COLMAP matching together.

## The static scene

A room is not an object with an outline, so this
segment has its own path (`scene.py`, `align.py`) without hull or silhouettes. Camera poses
come from the same structure from motion on the label-0 pixels, so the frame is the scene; that
only has a solution when the phone moves around a scene that stands still. The stage measures
how far the camera travelled against how far away the tracked points are and refuses below 20 %
("the camera hardly moved"; the one in-hand recording tested gives 9 %, the one stationary recording 26 %). The scale is the usual depth-sensor
ratio. The shape then comes from the phone's depth images, not from stereo: each registered
view's depth, restricted to label-0 pixels at least 1.2 % of the image width from any other
label, without depth steps above 3 % and within 1 m, is fused into a signed-distance volume (4
mm voxels, 16 mm truncation), and a surface is extracted only where at least three views
measured one. Nothing is closed or filled: the result is an open sheet with a hole where the
object stood. Before the final fusion one depth offset per image is estimated against the
common surface (coarse to fine, median zero) and images that still do not lie on it stop
contributing; the poses are never changed. Every eighth registered view is kept out and
afterwards compared with the model; a median difference above 3 % of the distance, or fewer
than half of the views on a common surface, means no model. All vertices carry support class 3
(depth-supported). The display up direction is the normal of the largest plane on the camera's
side. Segment "occluder" is refused: a hand is not rigid.

## A standing object

An object that stands on a table while the phone walks round it is one rigid body with the
room, and its own pixels alone do not pose it (see the measurements). `stationary.py` decides
the pose source in the order of cost:

1. The gyro, free. `attitude.phone_turn` is the angle that nine in ten working frames stay
   within of the phone's middle orientation. Below 30 deg the object was turned in the hand and
   the stage does exactly what it did before.
2. Otherwise one pose solve on background and object pixels together (`sfm.run_sfm` with the
   label pair; occluder and uncertain pixels stay out, and each label is eroded on its own so
   the outline between object and table gives no features), for the frames the object path
   would use. The solve claims that everything stands still, so the phone's attitude is a
   witness that no image influenced: the camera rotation from one registered frame to the next
   must agree with the gyro to 1 deg (median) and the direction of gravity must be the same in
   all frames to 8 deg (median). Only frames that carry an attitude are checked, so at least
   80 % of the working frames and of the solve's poses must carry one. A solve that fails this,
   or does not come about, or holds no points on the object, is not used and the object is
   solved from its own pixels.
   This solve does not match every pair of views (`ReconConfig.scene_pairs` = "gyro", `sfm.gyro_pairs`):
   only the pairs whose viewing directions, from the phone's attitude, lie under 45 deg apart, each
   view's 10 nearest in any case, and 10 views on either side in time; COLMAP's `matches_importer`
   reads the list (`pairs.txt` in the work folder). That is 28–32 % of the pairs; matching took 1.6 min
   instead of 5.0 min on cap8 at the all-pairs scores. Fewer pairs (each view's 30 nearest) drop the
   wide pairs and the model shrinks ("Measured and not adopted", the gyro). A view without attitude is matched with every other
   view (all pairs when fewer than two views carry one), and when the model registers fewer than
   90 % of the views (`recover_fraction`) the remaining pairs are matched and the views mapped
   again, as the sequential option did. The run's `stats["pairs"]`, `pairs_requested` and
   `pairs_listed` say which happened. The object's own solve cannot use the gyro: there the
   phone's rotation is not the camera's against the object. It matches every pair up to 150 views and
   anchor pairs above (see "Anchor and direction pairs for the object solve").
3. The scene's poses with the sparse points that lie on the object are handed on in the shape
   of an object-only solve; scale, outline consensus, hull, stereo with its guard, the sensor
   check, colour and export run unchanged. If the object's outlines (or its depth, for the
   scale) reject poses that agree with the gyro, that is taken to mean the object moved in the
   room after all, and only then a second solve, of the object alone, is made.

What the two checks establish is that the capture is consistent with a standing object, not
that the object stood still. The gyro vouches for the camera's rotations: not for its
positions, not for a slow common error in heading (a solve drifting 180 deg in heading over
300 frames shows 0.6 deg per step and no tilt), and not for the object. The outlines notice an
object that moved only as far as its outline changed. An object that turns about a vertical
axis while the phone walks round it passes both as far as it is symmetric about that axis: on
an analytic scene a dome with a 12 mm bump on its side comes back as the dome without the bump,
all views agreeing at 0.93 instead of 0.99. Two things stand against that, neither tested on a
recording: a real pose solve finds few points on a surface that moves against the room, and
too few of them send the object to its own solve; and stereo finds no consistent depth there,
which the report states in a warning (the model is carried by outlines only). A refused capture
writes no report, so its refusal names the pose source that was tried.

What is different about the result: the frame is the room's, so the display up direction is
against gravity as the motion sensor measured it (median over the trusted views), not a guess;
nobody looks at the side the object stands on, so the outline shape's underside and contact
area (and the part of the outline shape that reaches under the table, where no view from above
can carve) are seen by no view, are cut away like any unobserved surface, and the report says
so in a warning instead of advising a full turn; views come from about 60 % of the directions.
The report's `pose_source` records which solve was used and why, the phone's turn, and for a
scene solve its registration, its gyro agreement and the camera travel ratio. The scene solve
is cached in `sfm/scene` beside the object solve in `sfm`. The gyro check is not applied to an
object turned in the hand: the gyro knows the phone's rotation, not the object's.

The device-to-camera axes are the back camera's unless the dataset names the front camera
(`bundle.R_CAM_FROM_DEVICE`); only the back camera's are measured, the front camera's are
derived and unchecked by any recording. Wrong axes cannot pass for right ones: the phone's turn
does not depend on them, and a scene solve read through wrong axes misses the gyro by tens of
degrees and is not used. The stored image is the sensor's native, unmirrored landscape image
however the phone was held, so the interface orientation does not enter.

Conventions of the attitude (`attitude.py`, verified on the recording): the quaternion (x, y,
z, w) has the rotation matrix M with v_reference = M v_device (the recorded gravity equals M^T
(0, 0, -1) in all 2214 frames to 0.000 deg; the other reading is off by a median 46 deg); the
reference frame has z up, heading arbitrary; the back camera's image axes are camera x =
-device y, camera y = -device x, camera z = -device z (the only one of the 24 axis maps that
brings a background pose solve and the attitude together: 0.30 deg, the next best 2.4 deg).

## Measurements that decided the design

Real data: the in-hand duck recording "build16" (77 s, 2321 frames, object 19–23 cm from the
phone, turned and regripped in one hand; 300 working frames at 1920×1440). Synthetic data
has exact ground truth. All numbers are from 2026-11-10 on this machine (RTX 5080).

**The depth sensor cannot shape a small close object.** Against SfM depth at sparse points
the sensor depth on the object has a median absolute deviation of 3.7–5.4 mm with 5 %/95 %
points near −10/+12 mm; the object is about 80 mm. Three ways of using it for geometry were
tried and rejected:

- Pairwise poses from learned matches lifted by sensor depth (PnP) were consistent for only
  458 of 1198 consecutive frame pairs.
- Fusing the labelled sensor depth into the hull destroyed the model (outline agreement of
  the result with the masks fell from 0.97 to 0.69; brim and cape gone).
- A deliberately cautious version (interior pixels only, carve limited to 4 mm and to 35 %
  of the local thickness, at least 20 agreeing views) still cut into the object: outline
  agreement 0.87–0.93 and a model 3–6 % smaller than the independent reference.

The sensor reads far on a small object (it blends it with what is behind). So it gives the
unit and nothing else. Its absolute calibration is inherited: a constant sensor offset
changes every dimension, and the stage cannot detect that without a physical reference.

**Learned features make object-only SfM work.** With COLMAP's built-in ALIKED + LightGlue,
299 of 300 working frames register in one model (7,991 points, 1.48 px mean reprojection,
12.6 minutes). An earlier SIFT attempt on the same recording registered 147 of 209.
A feed-forward pose model (VGGT-1B on masked object crops) was unusable here: 22° median
error between consecutive views.

**Registered is not the same as right.** Views of the glossy black hat from behind register
with small reprojection error at visibly wrong poses. The silhouette consensus finds them:
31 of 299 views are dropped, and the remaining 268 agree with the common hull at a median
outline IoU of 0.968 (10th percentile 0.922). With machine masks at about 0.92–0.97 IoU
this is near what the masks allow.

**A visual hull bulges over flat and concave areas.** Stereo points on the real duck lie a
median 2.5 mm inside the hull (the flat underside, the belly). Stereo carving removes that
where it has support: stereo points then lie on the surface (median |distance| 0.14 mm) and
the model's size against the independent 2026-11-09 reference estimate changes from about
4 % too large to 1.3 % too large; the median distance to that reference is 0.9 mm from the
model and 0.7 mm from the reference (F-score at 2 mm 0.78; `reference_comparison.json`
beside the result, made by `scripts/recon/compare_models.py`). The reference was built from
other recordings (two stationary scans plus a separate SIFT solve) by a different method;
it is an estimate, not ground truth, and both share the phone's calibration.

**Stereo coverage is the weak point on low texture.** On the real duck only about 11 % of
object pixels get a geometrically consistent depth, so 16 % of the vertices are
stereo-measured (three views place a surface within about 1 mm of the vertex), 83 % are
silhouette-bounded and 1 % unobserved. Stereo still carves more than it certifies: free-space
votes of three views move the surface also where fewer than three see the surface itself.
On the textured synthetic box the fill is 97 %, on the printed fixture 53 %.

**A larger stereo patch buys coverage, not accuracy, at twice the time.** PatchMatch with a
window radius of 9 instead of 5 raises the fill on the real duck from 11 % to 18 % of object
pixels and brings its size to +0.6 % of the reference (from +1.3 %); on the printed fixture
the fill goes from 53 % to 66 % while accuracy against truth does not move (0.35 mm median
either way, F-score at 1 mm 0.75 / 0.74), and on the textured box it costs a little
(0.45 → 0.48 mm). Stereo time roughly doubles. The default stays 5; `mvs.window_radius=9`
is the setting to try on a low-texture object.

**A pose metric must not use camera centres.** Joining estimate and truth by camera centres
turns a little rotation noise into millimetres of fake offset on a small object (lever arm
30 cm). `gt_eval.pose_gauge` minimises the displacement of the object's own points instead,
and pose error is reported as ADD (mean displacement of model points).

**A soft silhouette biases poses.** A splatted, blurred silhouette is slightly fatter than
the true outline; every pose then shrinks its projection by moving away or turning, the same
way in every view. Outline refinement therefore renders the shape exactly and matches
outline points.

**A partial turn makes a model incomplete, not wrong.** A 4-second clip that shows the object
from 16 % of the directions around it (`fixture_b_smoke`) is posed to 0.41 mm median ADD and
0.27°; the surface that was seen is right in the median (0.86 mm) and 61 % of the reconstructed surface was
never seen as the object and is simply
missing. An earlier version of this document blamed a partial turn for a 7° pose error; that
clip (`fixture_smoke`) has the feature-poor surface described next, and the same motion with a
printed surface is fine. What a partial turn does remove is the cross-check: views from one
side can agree with each other while all being wrong, because no view from another side
contradicts them. `fixture_smoke` passes the outline consensus (106 of 120 views, IoU 0.95)
with poses 7° off.

**The depth sensor is a usable alarm, and stereo is a second one.** The sensor cannot shape
the object, but a model built from wrong poses misses it by more than the sensor's own noise:
the per-view median |sensor depth − model| is 4.9–5.6 mm on the sound models of hand-held
objects here (1.1 mm on the low-noise box), 11 mm on `fixture_smoke` and 52 mm on a real
stationary capture posed from the object alone (below). Stereo objects in its own way: depth
maps of views whose poses are off each other vote free space where the object is, and on
that stationary capture they carved an 80 mm object down to a 12 mm flake although 252 views
agreed on its outline at 0.95. So stereo that costs more than 0.05 of outline agreement is
discarded (hull-only surface, with a warning), and the stage refuses when two checks object
together (sensor above 8 mm plus discarded stereo, or plus views from under 35 % of the
directions) or when the sensor is more than 20 mm off. One objection alone is a warning.
These thresholds rest on two wrong models; they are safeguards to re-measure, not a
calibrated test.

**A standing object is posed from the whole static scene.** Recording "cap8" (the duck lying on
a white cloth, the phone circling it; 299 usable working frames). Three pose solves of the same
frames:

| pose solve | views registered | gyro: step / tilt (median) | camera travel / distance of tracked points | result of the object path |
|---|---|---|---|---|
| object pixels only | 292 of 298 | 5.1 deg / 49 deg | - | 252 views agree on the outline at 0.95, stereo carves an 80 mm duck to a 12 mm flake, sensor 52 mm off: refused |
| background pixels only | 245 of 300 | 0.30 deg / 2.2 deg | 0.26 | (scene path: usable; not tried for the object) |
| background and object together | 297 of 299 | 0.20 deg / 2.3 deg | 1.92 | model: all 297 views agree on the outline at 0.992 |

"Step" is the angle between the solve's and the gyro's camera rotation from one registered
frame to the next, "tilt" the angle between each frame's direction of gravity in the solve's
frame and their mean. The tilt of the sound solves is nearly the same in every frame: a
constant rotation of 2.2 deg between the camera's and the motion sensor's axes explains most of
it (1.0 deg remains with it); it is not modelled, the limit leaves room for it. The object's
features, 20 cm in front of the lens, are what fixes the camera positions (5,580 of the 10,355
points lie on the object). The style is told apart before any solve: the phone turned 155 deg
here and 161 deg in the second standing recording, against 5 deg while the real duck was turned
in the hand, 5 and 8 deg in the synthetic hand recordings and 0 on the synthetic tripod.

With those poses the object path delivers: scale spread over frames 1.2 % (object-only poses
4.5 %, in-hand duck 1.6 %); stereo on 120 views fills 26 % of the object pixels and costs 0.008
of outline agreement (0.992 to 0.984, limit 0.05); the sensor is 4.9 mm from the model (alarm
at 8.9 mm at this distance); 38 % of the vertices are stereo-measured, 62 % outline-bounded; 27
% of the outline shape's area was seen by nobody (underside, contact area) and is cut away;
views from 59 % of the directions. 18 minutes for the poses and 26 for the rest on a shared
GPU. Against the 2026-11-09 reference duck the model is 0.8 % smaller and 1.7 mm away (median,
model to reference; 1.3 mm reference to model; F-score at 2 mm 0.62), where the in-hand model
of the same duck is 1.3 % larger and 0.9 / 0.7 mm away (0.78). The reference was built from
this recording and its sibling by another method, so this is consistency, and the larger
distance of the standing model is a larger difference from that reference, not a measured
loss of accuracy. The model is visibly rougher than the in-hand one. Two measured differences
go with that: views from the upper half only
leave a fat outline shape (without stereo the model is 9 % larger than the reference in a free-
scale fit, F-score 0.53), so the steps where stereo support ends are larger; and the stereo
depth maps agree with each other half as well as in hand (stereo points lie a median 0.32 mm
from the model built from them; 0.17 mm on the in-hand duck, 0.10 mm on the printed fixture;
that figure does not separate pose error from reflections, masks or stereo matching).
Refining the scene's poses by bundle adjustment on the object's features alone moves them
(camera centres by 0.16 object radii, median, including a gauge change) and does not bring them
closer to the gyro (step 0.29 deg against 0.20); it was not adopted. Reprojection error
separates nothing here: 1.65 px on the object's points of the combined solve, 1.50 px in hand,
1.64 px for the wrong object-only solve.

**Held-out check.** A second standing recording of the same duck (2026-11-08 "baseline", 288
usable working frames, phone turn 161 deg) was run once with everything fixed on cap8: 287
views registered (9,354 points, 5,233 on the object), gyro step 0.26 deg / tilt 1.5 deg, travel
ratio 1.97; 283 views trusted at 0.986; scale spread 1.5 %; stereo fill 25 %, outline agreement
0.986 to 0.985; sensor 5.3 mm (alarm 9.0); 34 % of the vertices stereo-measured, 27 % of the
outline shape unobserved and cut away; 15 minutes for the poses, 21 for the rest. Against the
reference: size +0.3 %, 1.5 / 1.2 mm, F-score at 2 mm 0.67. The two standing models agree with
each other to 0.57 / 0.60 mm (F-score at 2 mm 0.93, sizes 1.0 % apart), and a second pose solve
of cap8 from scratch gives the same model within -1.1 % / 1.65 / 1.17 mm / 0.65 against the
reference. So on this duck, standing the same way and seen from the same directions, the
method repeats to about 0.6 mm. The 1.5 to 1.7 mm to the reference and to the in-hand model
are common to both recordings; two recordings of one object in one pose cannot say whether
they are an error of this method, of the reference (built from the same two recordings) or of
both. A stretch does not explain them: an affine fit of the stereo-measured
surface to the reference only lowers its distance from 1.4 to 1.0 mm.

**Features that slide are worse than no features.** The first realistic fixture (`fixture_a`:
smooth satin body, glossy hat, plain circular decals) registers all 300 views at 1.57 px
reprojection error, and every pose is wrong by 13–70 mm against truth. Under the true poses
only 41 % of its feature tracks reproject within 2 px (89 % on the textured box): the
features sit on rotationally symmetric rings and outlines (hat band, brim edge, round eyes)
and slide along them. Matching in video order and strict geometric thresholds do not help
(0.78 px reprojection, still 5–30° wrong), and frame-to-frame rotations are already 20–30 %
off. On the full turn the per-frame scale spread (10 % here, 1.6 % on the real duck) and the
outline consensus (140 of 300 views agree) both expose it, and the stage refuses with advice:
a few removable irregular marks on all sides make such an object scannable. The real duck
works because its print is detailed and asymmetric.

Two ways of rescuing such captures were measured with the true poses and shape and are not
worth building (`research/cue_audit/report.md` in the experiment folder):

- Dense point tracking through the video (CoTracker3) slides like ordinary features do. On
  `fixture_a` 15 % of tracks are within 2 px of their true surface point after 15 frames
  (46 % on `fixture_b`), 96 % of the wrong tracks err in the same direction as their
  neighbours, and a robust fit keeps mostly wrong ones as inliers; rotation over 15 frames
  comes out 26° wrong (true 23°). Neither the tracker's confidence nor an oracle that keeps
  only decal points repairs it.
- Outlines alone, even with the true shape and true masks, pin the pose only loosely: a
  1 px change of the outline at 960 px needs 1.8° in the image plane, about 4° of tilt and
  7–8° about the object's own axes, and a mirror pose about 115° away fits to under 3 px in
  half the frames.

Both cues are weak about the same axis, so combining them does not help either. The refusal
with the advice to add marks is the answer for such objects.

**For the static scene the depth sensor wins, with one correction per image.** Recording "cap8"
(2026-11-08, a duck standing on a white cloth, phone circling 13-22 cm above the cloth, 300
working frames): background-only SfM registers 245 views (4,013 points, 1.38 px); the camera
travels 0.27 m while the tracked points are 1.06 m away (ratio 0.26), because a plain cloth
gives no features and the room behind is out of focus. Its rotations agree with the gyroscope: between
consecutive frames they agree with the phone's gyro attitude to 0.11 deg (median; object-only
poses of the same recording: 1.5 deg). Fused as they are, depth images that were held out
differ from the surface by 9.2 mm (median, 3.7 % of the distance), almost uniformly within each
image; no global scale repairs that. One depth offset per image (|median| 3.9 mm, 5-95 %
-21..+13 mm) brings it to 3.8 mm (1.6 %; 90th percentile 31 mm), with 200 of 209 views on the
common surface. Moving each view rigidly onto the surface instead reaches 1.5 mm and is wrong:
views slide 27 mm in the cloth plane and their SfM features then reproject 94 px off instead of
1.5. Stereo on the same poses (60 views, 37 minutes) gives consistent depth on 1.2 % of the
pixels and 0.02 m2 of surface against 1.30 m2 from the sensor in 74 seconds; where stereo has a
surface, the corrected sensor depth agrees with it to 1.4 mm. Beyond about 1 m sensor depth and
triangulated points disagree by 7-15 % in this recording, so farther depth is not fused.
Agreement here is consistency of one capture with itself; no physical reference was measured.

## Ground truth and how to test a change

Recordings with exact truth live outside the repository under
`%USERPROFILE%/ScanForgeServer/data/experiments/recon-20261110/synthetic/`:

- `turn_a`: textured box, CPU ray caster (`handheld/synthetic.py make`), 150 frames 640×480.
  Easy; catches convention and regression errors in a few minutes.
- `fixture_smoke`, `fixture_a`, `fixture_b`: the duck-like fixture rendered in Blender
  (`server/benchmarks/make_fixture_scene.py`, checked by `verify_fixture_scene.py`):
  satin low-texture body, glossy black hat with a thin brim, thin cape, concavities, a few
  decals, world-fixed lighting, articulated hand with regrips, motion blur, 1920×1440 RGB
  and 320×240 depth with the `iphone_lidar_close` noise preset (calibrated to the statistics
  above). `fixture_a` is 750 frames with every side shown and deliberately feature-poor;
  `fixture_smoke` is a 120-frame partial turn of it; `fixture_b` and `fixture_b_smoke` are
  the same geometry and motion with printed, asymmetric artwork and a matte body, closer to
  the real duck (7.8 times more true feature matches per image pair than `fixture_a`).

A change to the reconstruction code is accepted or rejected by one command:

```powershell
$py = "$env:USERPROFILE\ScanForgeServer\venv\Scripts\python.exe"
& $py server/scripts/recon/run_suite.py --report suite.md
```

`server/scripts/recon/suite.json` lists the cases (the recordings above with true and with
machine masks, the captures that must be refused, and the real duck against its reference
model) and, for every watched number, the value measured when the bounds were set and the
bound. `run_suite.py` reconstructs each case with `evaluate_job.py` into its standing folder
under `work/`, where the pose solve and the stereo depth are cached and recomputed only when
their inputs change (a change to later steps takes about a minute per case; a change to poses
or stereo 20 to 30 minutes per case), then checks the result: a model case must end without
error and keep every metric within its bound, a refusal case must end in `NotReconstructable`
with the expected reason and without a model. It prints one table, writes
`work/suite-summary.json` and, with `--report`, the Results table in Markdown. With `--strict`
it exits with 0 only if every case passes; without it a case whose data folder is missing is
skipped. A result counts only if a run record exists that names this case and command and
the log is the one that run wrote; files without a run record are NOT RUN. The comparison
with a reference counts only if it was made with that reference file as it is now. `--cases a,b` selects cases, `--out-suffix TAG` uses fresh
folders, `--check-only` checks existing results without running, `--root` or
`SCANFORGE_RECON_ROOT` points at another data folder. The bounds are a gate against
regressions (about 30 % on errors, three points on F-scores and shares), not a statement of
accuracy; when a change improves a number on purpose, `--rebaseline NEW.json` writes a
candidate suite for review.

A new recording becomes a case by preparing it without the model stage and adding an entry to
`suite.json`:

```powershell
& $py -m scanforge_server.cli run <recording> --handheld --no-model --jobs-dir <root>/jobs
```

Against truth, `evaluation.json` holds pose error (ADD, rotation), scale error, and surface
accuracy / completeness / F-score at 1, 2 and 5 mm, both in the pose gauge (a wrong pose
cannot hide behind a mesh fit) and after a rigid best fit (shape alone). With true labels in
place of the machine segmentation (`--oracle-labels`) reconstruction error separates from
segmentation error. Without truth only self-consistency is reported (outline agreement with
the capture's own masks, sensor depth minus model); that is agreement, not accuracy, and it
can be raised by fitting to the masks. `evaluate_job.py` and `compare_models.py` (two models
in different frames, e.g. against a reference) remain usable on their own.

`server/scripts/recon/evaluate_scene.py JOB OUT [--source sensor|stereo] [--sfm-from OTHER_OUT]
[--set key=value]` reconstructs the scene into a new folder and prints held-out depth
agreement, coverage and the largest plane's residual; `tests/test_recon_scene.py` covers the
path on an analytic table scene without COLMAP.

`tests/test_recon_stationary.py` covers the pose-source decision, the multi-label mask, the
gyro measures with their conventions (also against the real recording when it is present) and a
standing object end to end on an analytic table scene without COLMAP.

Fast unit tests (`tests/test_recon_core.py`, `test_recon_color_export.py`,
`test_v2_reconstruction.py`, `test_recon_scene.py`, `test_recon_stationary.py`, `test_recon_suite.py`) cover the building blocks on analytic scenes and the stage
contract without COLMAP.

### Results

Numbers of 2026-11-10 with the reviewed code. Scale error is the size of the whole estimate
relative to truth (found from camera distances; a fit on object points cannot see it).

| Case | Outcome | Pose ADD median / p90 | Scale error | Surface accuracy median / p90 | F-score @1 mm / @2 mm |
|---|---|---|---|---|---|
| `turn_a`, true masks | model, 150 / 150 views trusted | 1.4 / 3.0 mm | +0.1 % | 0.45 / 1.2 mm | 0.77 / 0.88 |
| `turn_a`, machine masks (IoU 0.81) | model, 150 / 150 | 1.4 / 3.0 mm | +0.0 % | 0.54 / 1.3 mm | 0.63 / 0.76 |
| `fixture_b` (printed detail, full turn) | model, 297 / 300 | 0.55 / 2.6 mm | +0.1 % | 0.35 / 1.9 mm | 0.75 / 0.88 |
| `fixture_b_smoke` (printed, partial turn) | model with coverage warning, 105 / 120 | 0.41 / 0.94 mm | +0.6 % | 0.86 / 4.8 mm | 0.46 / 0.68 |
| `fixture_a` (feature-poor, full turn) | refused: 140 of 300 views agree | (35 / 71 mm) | — | — | — |
| `fixture_smoke` (feature-poor, partial turn) | refused: sensor 11 mm off, views from 13 % of directions | (3.7 / 6.7 mm) | (+2.4 %) | (4.3 / 27 mm) | (0.21 / 0.36) |
| real standing duck (`cap8`), posed from the scene | model, 297 / 297 | — | size -1.1 % vs reference | 1.65 / 4.1 mm to the reference | F@2 mm 0.65 |
| real standing duck, second recording (held out) | model, 283 / 287 | — | size +0.3 % vs reference | 1.5 / 3.8 mm to the reference | F@2 mm 0.67 |
| real duck vs 2026-11-09 reference | model, 268 / 299 | — | size +1.3 % vs reference | 0.92 / 4.7 mm to the reference | F@2 mm 0.78 |

Values in brackets are what the refused cases would have delivered; they are why the
refusals exist. `fixture_b` is the case closest to real use: full phone resolution, the
close-range sensor noise preset, a hand with regrips, gloss and motion blur, machine masks.
Its completeness is 0.40 mm median and 2.3 mm at the 90th percentile; 51 % of its vertices
are stereo-measured. The surface numbers of `fixture_b_smoke` are lower mainly because most of the object was
never shown (61 % of the reconstructed surface was cut away as unobserved); the part that
was seen also has a longer error tail (4.8 mm at the 90th percentile).
`turn_a` renders at 640×480, a third of the phone's resolution, with a single
unchanged grip: about a third to a half of its surface is hidden by the hand for the whole
recording and is cut from the model rather than invented, which is what limits its
completeness (median 0.56 mm, 90th percentile 12 mm with true masks).

### Regression suite, 2026-12-10

First full run since the speedup merge (778d5c2), on branch `t3/composite-bench`, one case at a time in the
standing result folders; logs, reports and CHECKPOINT.md in `data/experiments/suite-20261210`. All nine
cases pass with all pairs in every pose solve (7cfa790), and the two standing cases again with the scene
solve's pairs chosen by the gyro (ae3ec8d, below):

| Case | Outcome | Key numbers | Time (cache) |
|---|---|---|---|
| `fixture_b` | model, 264 / 264 | ADD 0.51 / 2.17 mm, F@1/2 0.767 / 0.919 | 883 s (pose solve 422 s, stereo 292 s) |
| `turn_a_oracle` | model, 120 / 120 | | 238 s |
| `turn_a` | model, 119 / 120 | | 157 s (poses reused) |
| `fixture_b_smoke` | model, 87 / 100 | | 270 s (poses reused) |
| `fixture_smoke` | refused as expected (sensor 25 mm, 15 % of directions) | | 234 s (poses reused) |
| `fixture_a` | refused as expected (sensor 14 mm, stereo contradicts the outlines) | | 369 s (poses reused) |
| duck (`build16_stereo`) | model, 218 / 233 | F@2 0.836, size −1.23 % | 179 s (12-05 poses and stereo reused) |
| `stationary_cap8` | model, 241 / 243 | F@2 0.893, size −0.39 % | 614 s (poses reused, stereo again) |
| `stationary_baseline` | model, 230 / 238 | F@2 0.899, size −0.51 % | 600 s (poses reused, stereo again) |

- A case whose pose solve and stereo are both reused costs 2.5–4 minutes (the shape prior takes about 90 s
  of it); with stereo recomputed about 10 minutes; with a new pose solve about 14–15 minutes. The standing
  folders held caches of 2026-11-11 that no longer matched; the 2026-11-30 caches do (the 12-03 ones were
  made with batched matching, which is another fingerprint).
- A new pose solve of the duck, with the same input fingerprint as the 12-05 one, landed 38 deg (median)
  from it and was refused (sensor 28 mm off): the mapper's lack of repeatability (see "Speed"), caught by
  the checks. With the 12-05 solve the case passes. A suite run that solves poses afresh can fail on a draw.
- With each view's 30 nearest as the scene solve's pairs (1193d89) `stationary_baseline` failed (size −1.41 %,
  reference-to-model p90 3.42 mm): those pairs lack the wide ones. With every pair under 45 deg (ae3ec8d)
  both standing cases pass with fresh solves: cap8 0.893 / −0.32 % in 752 s, held-out 0.896 / −0.50 % in
  717 s; see "Measured and not adopted", the gyro.
- Stereo was refused on both standing ducks in every run on the frames current code selects (0.75–1.10 mm
  against the 0.70 mm limit); the earlier report of a stereo regression on cap8 came from an old solve.

### Anchor and direction pairs for the object solve (2026-12-11)

The object solve of an object turned in the hand matched all pairs: 7 minutes on fixture_b (34,716 pairs).
Two changes taken over from the iPhone branch's measurements (IPHONE-PIPELINE-PLAN.md 7.1) and one found
here; data in `data/experiments/suite-20261211` and `data/experiments/dirpairs-20261211`.

- **Anchor pairs** (`SfmConfig.pairs="anchors"`, `ReconConfig.object_pairs`): 40 views evenly spaced in time
  matched with each other, every view with the next and with the two anchors on either side, then with the
  three anchors that share the most verified matches with its best-matched anchor. With 40 views or fewer, all
  pairs. 6–8 % of the pairs on the big cases. The second pass matches the views it takes out with every anchor
  first. A refused build after reduced pairs is built again from all pairs (`pose_source.all_pairs_retry`), so
  a refused capture costs twice: fixture_smoke 490 s instead of 234 s, fixture_a 823 s instead of 369 s.
- **The suite on anchor pairs alone** (d058999): eight of nine passed; fixture_b solved in 87 s instead of
  422 s (ADD 0.45 / 1.70 mm against 0.66 / 2.70), the duck in 86 s (size −0.87 %, F@2 0.817). fixture_b_smoke
  failed twice on fresh solves (surface p90 7.52 and 7.87 mm against 6.43, F@1 0.433 / 0.434 against 0.440,
  best-fit median 0.92 / 0.94 against 0.90). A fresh all-pairs rebuild on the same code passed (5.02 mm,
  0.474, 0.68 mm; ADD 0.42 / 0.89).
- **Why, and what was tried**, measured with the mapper alone on pruned copies of the saved all-pairs databases,
  three seeds per arm, every view registered in every run (pose ADD median / p90 against truth; the duck's
  rotation against the pipeline's own solve):

  | Case | All pairs | Anchor pairs | Anchor + direction pairs |
  |---|---|---|---|
  | fixture_b_smoke (100 views, partial turn) | 0.12–0.16 / 0.23–0.32 mm | 0.25–0.28 / 0.41–0.44 mm | 0.12–0.17 / 0.25–0.38 mm |
  | fixture_b (264) | 0.50–0.58 / 1.66–2.52 mm | 0.49 / 1.55–1.67 mm | 0.53–0.56 / 1.52–1.59 mm |
  | turn_a (120) | 1.53–1.59 / 2.82–3.06 mm | 1.44–1.53 / 2.29–2.48 mm | 1.46–1.54 / 2.36–2.58 mm |
  | duck (233), rotation median / p90 | 1.0 / 4.9–9.0 deg | 1.8–4.7 / 5.0–65.8 deg | 1.4–1.7 / 6.7–8.6 deg |
  | pairs (fixture_b / duck) | 34,716 / 27,028 | 2,098 / 2,025 | 3,770 / 3,536 |

  On the partial turn the anchor pairs doubled the pose error. Direction pairs (`direction_pairs`): solve once
  from the anchor pairs, take 40 views spread over the solved viewing directions (farthest-point sampling), all
  pairs among them, every view with its 4 nearest of those and its 4 nearest views, then solve again. They looked
  like the fix, but did not carry over to the pipeline. Built in (fee7281), fixture_b_smoke failed a third time:
  ADD 0.59 / 1.16 mm, surface p90 8.55 mm. Its solve scored 0.24 mm against truth, like the anchor-only solves,
  and 0.19–0.31 mm in five more mapper runs on that database, whose matches are identical to the all-pairs
  database's. The test's 0.12–0.17 came from one favourable pair set; three seeds do not show the mapper's spread.
  The duck failed on them (reference-to-model p90 3.99 mm, F@2 0.792) and fixture_b passed (pose solve 148 s).
- **What is kept** (822aa8f, 83e2cc1): scans of 150 views or fewer match all pairs (`anchor_min_views`; about
  30 s more on fixture_b_smoke, and the retry of a refused build is not needed there); longer scans match anchor
  pairs alone. The direction step stays as an option (`direction_count=40`), off. With these rules
  fixture_b_smoke passed (ADD 0.40 / 0.88 mm, surface p90 5.95 mm, F@1 0.464), turn_a passed, fixture_smoke was
  refused in 349 s, and a fresh duck build on anchor pairs passed again (232 / 233 trusted, size −0.71 %, F@2
  0.829, reference-to-model p90 2.76 mm). A refused long scan is still built twice: fixture_a 1064 s, full stereo each time.
- **Scoring note**: `gt_eval.pose_gauge` searches the scale only between 0.3 and 3, so an unscaled COLMAP solve
  (about 18 times truth here) has to be brought near truth size first, or ADD comes out near 1 m.
- **Stereo first-views stop, off on the PC** (`MvsConfig.probe_views=0`): the geometric pass ran first on 24
  spread views and stopped there when they were refused. It halved cap8's stereo (441 → 278 s), but the pose
  alarm "stereo contradicts the outlines" reads the stereo: with 24 views it no longer fired on cap8
  (outline-loss p90 0.060 → 0.014), and on stationary_baseline it dropped from 0.050 to 0.007. On the PC the
  full stereo is kept so the alarm keeps its strength; the trial stays available for the phone.

### Where the numbers come from

Table values and the support, stereo and sensor figures are in `evaluation.json` and
`report.json` of each result folder under `work/`, the comparison with the reference in
`work/build16_stereo/reference_comparison.json`, the last suite run in
`work/suite-summary.json`. The standing duck has three result folders: `work/focus_cap8` (the
suite's run of cap8, the row in the table), `work/stationary_cap8` (the first run of the same
recording, quoted in "A standing object is posed from the whole static scene"; the two differ
by a fresh pose solve) and `work/stationary_baseline` (the held-out recording); the pose-solve
comparison, the bundle-adjustment trial and the stereo residuals of that section are in
`notes/stationary-agent.md` and `work/stationary_scripts/`. Some figures in this document come from one-off analyses that
left notes rather than result files and cannot be recomputed from those folders alone: the
mask agreement of `turn_a` (0.81) and the pose errors of the refused captures against truth
(scripts in the session's scratch folder, not kept); the fixture's feature statistics
(`notes/fixture-agent.md`, `synthetic/feature_quality.py`); the gyroscope comparisons, the
uncorrected, rigid-fit and stereo variants of the scene and the 12 mm flake
(`notes/scene-agent.md`, `work/scene_scripts/`, `work/scene_cap8_*`); the tracking and
outline audit (`research/cue_audit/report.md`). Each of those rests on one recording.

## Limits

- Dimensions inherit the phone depth sensor's absolute calibration (see scale above). The
  spread of the per-frame scale on the real duck is 1.6 %, its block-resampled standard
  error 0.3 %, and the ratio drifts by 0.8 % between 19 and 22 cm, which hints at a sensor
  offset. A caliper measurement of a scanned object is the missing check.
- Silhouette-bounded surface is meant as an outer bound: where stereo has no support, flat
  and concave areas can bulge by millimetres. It is not a strict bound, since masks and
  poses are imperfect and the field is smoothed before meshing. The `_SUPPORT` attribute
  says which vertices are measured.
- Single views of glossy, textureless sides register wrongly; they are dropped, not
  repaired, so a side seen only in such views is bounded by fewer outlines. When most views
  are wrong together (feature-poor or symmetric objects, a standing object whose scene solve
  was rejected and which is then posed from itself) the capture is refused by the consensus or by the sensor and stereo checks;
  mutually consistent wrong poses that pass all of them are possible in principle and would
  not be noticed.
- The surface steps where stereo support ends: measured surface lies inside the hull, the
  neighbouring outline-bounded surface on it, and the transition between them is a smoothed
  wall of up to the local bulge, not a measurement.
- Masks decide outlines. A mask that systematically misses a part removes it.
- Runtime on this machine: poses 12–13 minutes for 300 views (exhaustive matching), stereo
  about 5 minutes for 80 views (10–20 before 2026-12-03), the shape prior about 2 minutes,
  everything else about 2 minutes. See "Speed (2026-12-03/05)".
- "No model" is reserved for outcomes of the capture (`NotReconstructable`). A tool that
  crashes fails the job; either way the published dataset stays available.

- Scene models are context geometry: 4 mm voxels, folds and ghost rims around the object's
  hole, ragged borders where few views looked, floating fragments of clutter. Held-out depth
  agrees to about 4 mm at 13-60 cm; that is consistency, not accuracy.
- The scene needs detail to solve poses from. A plain surface nearby with clutter far away
  gives weak camera positions (the report warns below a travel ratio of 0.4).
- The per-image depth offset and the 1 m range are fitted to one recording at table-top range.
- Scene runtime: poses 25 minutes for 300 views on a shared GPU, everything else about a minute
  (CPU is enough).

- A standing object comes without its underside and contact area; the model is open there.
  Recording it a second time on another side gives the missing part as a second model; joining
  the two is not built. - A standing object's model differs more from the reference than the
  in-hand one (1.7 mm against 0.9 mm on the one object measured). That reference was built
  from the standing recordings, so this is not an accuracy; no ground truth exists for a
  standing capture. What is measured: the outline shape of views from above is fat, and the
  stereo depth maps agree with each other half as well as in hand, for reasons not separated
  (poses, reflections, masks, matching). - The pose source is decided by the phone's rotation,
  on the two capture styles recorded (phone turn 0 to 8 deg in hand, 155 and 161 deg walked);
  the 30 deg limit is not a tested classifier of anything between. A phone on a tripod with the
  object on a turntable is an in-hand capture in this sense (and works as one). A second pose
  solve is made when the scene cannot be solved, fails the gyro, holds too few points on the
  object, or is rejected by the object's outlines; only the last points to a moved object. An
  object that turns about an axis of symmetry while the phone walks is not noticed and loses
  what stands off that axis (see "A standing object"). A dataset without attitude, with an
  attitude in fewer than 80 % of the working frames, or from a camera with unknown axes is
  treated as in-hand. - Nothing removes the table explicitly: background pixels are "other"
  for carving and black for stereo, so the table enters the model only through mask errors at
  the contact line, the outline tolerance and smoothing. - The gyro limits (1 deg between frames, 8 deg in tilt) rest on one phone and two
  recordings; the tilt figure contains a constant camera-to-sensor offset of about 2 deg that
  is not calibrated out. - Runtime of a standing object: one pose solve of the same size as
  before (18 minutes here), plus a second one only when the object moved in the room.

## Ideas not yet adopted

Kept here so they are not rediscovered from scratch; each needs a ground-truth win first.

- More object features (crops or a higher detection budget), and matching fewer pairs: both measured on
  2026-11-12 and not adopted (see "Measured and not adopted").
- Re-registering dropped views: done from their own matches against the trusted model (`second_pass`);
  tracking the outline from trusted neighbours is still open.
- Keeping static scene out of the focus label of a hand-held object: built as `room_on_focus` (on since
  2026-11-16), see
  "The room's solve can say what is not the object".
- Posing a resting object from the room (placements): measured twice and removed with the background
  reference; even true poses for the resting frames hardly change the model ("Removed: the background
  reference and the scene-solve reuse").
- Using the combined solve for the scene path too when the phone walked (the background-only
  solve registers 245 views with a travel ratio of 0.26, the combined one 297 with 1.92); needs
  the scene path's own held-out measure. - Calibrating the constant camera-to-sensor rotation
  (about 2 deg on this phone) so that the tilt check can be tight and the attitude can serve as
  a rotation prior for the solve. - Rolling-shutter-aware poses for walked captures (the room
  moves through the image at several hundred pixels per second, the object does not), as a
  candidate for the remaining gap to in-hand stereo consistency. - Joining two models of a
  standing object recorded on different sides.
- Stereo that copes with low texture (larger support, learned matching or multi-view
  stereo), or a neural surface with mask and photometric terms started from this result.
- Interpolating the stereo-measured hull offset across neighbouring untextured surface,
  marked as inferred.
