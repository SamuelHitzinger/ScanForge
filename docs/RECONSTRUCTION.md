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
| poses | `sfm.py`, `stationary.py`, `attitude.py` | COLMAP 4.2 with ALIKED features and LightGlue matching, features masked to the eroded segment label (for a standing object: to the background and object labels, each eroded on its own), fixed dataset intrinsics, exhaustive matching, incremental mapping; scene poses must agree with the phone's gyro. |
| scale | `scale.py` | median over frames of the per-frame median sensor-depth / SfM-depth ratio at sparse surface points; block-resampled uncertainty; ratio by distance |
| view check | `verify.py`, `hull.py` | tolerant visual hull by voxel voting (occluder, uncertain and out-of-image pixels abstain); views whose outline the common hull does not reproduce stop voting; fewer than half agreeing means no model; the share of directions the views look from is reported |
| outline shape | `hull.py` | fine hull of the trusted views (about 0.3 mm voxels) |
| stereo | `mvs.py`, `volume.py` | COLMAP PatchMatch with geometric consistency on object crops (non-segment pixels blacked out); the depth maps are fused projectively, move the surface only where at least three views voted, and may only carve the hull |
| learned refinement (`V2-affinegs`) | `affinegs.py` | masked AffineGS spatial rectification anchored to metric stereo, separately validated and bounded; optional learned support, class 4, with transactional fallback |
| checks | `verify.py` | stereo that contradicts the outlines is discarded; median distance between sensor depth and the model per view; two objections together, or a gross sensor distance, mean no model |
| mesh, support | `volume.py`, `support.py` | marching cubes; per-vertex class *stereo* (at least three views measured a surface within about 1 mm of that spot: a 0.8 mm band read at the nearest voxel), *silhouette* (seen as the segment, bounded by outlines) or *unobserved* |
| colour, export | `color.py`, `export.py` | robust per-vertex colour from the views that see each vertex (highlights trimmed); GLB (m, Y-up, `_SUPPORT` attribute), PLY (m), STL (mm), previews, `report.json` |

`silhouette.py` (resection of each view from its features plus its outline) exists and is
tested but is off by default: it has not yet shown a ground-truth benefit.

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
  10–20 minutes for 80 views, everything else about 2 minutes.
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

- More object features (crops or a higher detection budget), and matching fewer pairs.
- Re-registering dropped views by tracking the outline from trusted neighbours.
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
