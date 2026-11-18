# Metric RGB-D in-hand tracking

The local tracker follows the full Build 16 recording in the causal-mask replay. For an on-device trial, the leading candidate is the 640 × 480 tracker with stable keys, measured-plane patch alignment and incidence-weighted depth. Its surface association and angular support are more useful for coverage than choosing the smallest camera-path error. Phone inference, frame cadence and map behavior still need to be measured together.

## Measurements

| Run | Connected / eligible frames | Matched reference poses | Online position p90 / rotation median | Final graph position p90 / rotation median |
|---|---:|---:|---:|---:|
| [Build 16 prepared masks, consecutive-window BA](baseline.json) | 850 / 850 | 196 | 25.51 cm / 48.99° | — |
| [Build 16 prepared masks, frozen mature landmarks](mature.json) | 850 / 850 | 196 | 27.35 cm / 41.83° | — |
| [Build 16 prepared masks, dense SIFT revisits](dense.json) | 850 / 850 | 196 | 23.10 cm / 41.27° | 12.85 cm / 18.65° |
| [Build 16 prepared masks, stable adjustment keyframes](stable.json) | 850 / 850 | 196 | 19.01 cm / 24.98° | 10.40 cm / 18.09° |
| [Build 16 causal masks, raw-derived RGB-D, stable adjustment keyframes](edgetam-raw-stable.json) | 600 / 600 | 69 | 15.51 cm / 26.52° | 11.35 cm / 21.58° |
| [Build 16 causal masks, longer adjustment-keyframe baseline](edgetam-raw-stable-long.json) | 600 / 600 | 69 | 14.83 cm / 24.72° | 8.59 cm / 18.62° |
| [Build 16 causal masks, plane-warped patches at 640](edgetam-raw-plane.json) | 600 / 600 | 69 | 14.28 cm / 23.17° | 7.32 cm / 14.86° |
| [Build 16 causal masks, plane-warped patches at 960](edgetam-raw-plane-960.json) | 600 / 600 | 69 | 20.51 cm / 26.08° | 9.92 cm / 17.05° |
| [Build 16 causal masks, plane warps and incidence-weighted depth](edgetam-raw-plane-weighted-depth.json) | 600 / 600 | 69 | 13.40 cm / 20.80° | 4.96 cm / 10.89° |
| [Build 16 causal masks, local incidence-weighted depth](edgetam-raw-local-weighted.json) | 600 / 600 | 69 | 16.74 cm / 38.71° | — |
| [Build 16 causal masks, local RGB with metric scale from depth](edgetam-raw-local-scale.json) | 600 / 600 | 69 | 11.22 cm / 23.21° | — |
| [Build 16 causal masks, fixed oldest gauge over 40 historical keys](edgetam-raw-historical-ba.json) | 600 / 600 | 69 | 14.24 cm / 28.47° | 13.57 cm / 27.71° |
| [Printed fixture, known motion, consecutive-window BA](fixtureb.json) | 660 / 660 | 660 | 15.80 cm / 39.86° | 17.48 cm / 39.81° |
| [Printed fixture, known motion, longer stable keyframes](fixtureb-stable-long.json) | 660 / 660 | 660 | 8.53 cm / 19.72° | 9.45 cm / 20.58° |
| [Printed fixture, known motion, plane-warped patches at 640](fixtureb-plane.json) | 660 / 660 | 660 | 7.64 cm / 16.99° | 8.80 cm / 17.73° |
| [Printed fixture, known motion, plane-warped patches at 960](fixtureb-plane-960.json) | 660 / 660 | 660 | 5.33 cm / 13.11° | 5.50 cm / 13.19° |
| [Printed fixture, local incidence-weighted depth at 640](fixtureb-default-640.json) | 660 / 660 | 660 | 4.48 cm / 5.64° | — |
| [Printed fixture, 960 RGB with metric scale from depth](fixtureb-plane-960-scale.json) | 660 / 660 | 660 | 4.41 cm / 10.13° | 4.97 cm / 9.99° |
| [Printed fixture, fixed oldest gauge over 23 historical keys](fixtureb-historical-ba.json) | 660 / 660 | 660 | 3.70 cm / 7.64° | 3.44 cm / 7.18° |
| [Short printed fixture, local incidence-weighted depth at 640](r1920-default-640.json) | 100 / 100 | 100 | 2.50 cm / 5.67° | — |
| [Short printed fixture, 960 RGB with metric scale from depth](r1920-plane-960-scale.json) | 100 / 100 | 100 | 1.47 cm / 7.69° | 1.13 cm / 5.27° |

The report fits a rigid transform to the camera positions, then uses that frame alignment for both position and rotation error. It also reports first-pose alignment drift, which exposes accumulated error that a whole-trajectory fit can partially hide. The tracker runs forward before opening the Build 16 offline SfM or the fixture Blender reference for scoring.

The prepared input has desktop segmentation that can use later frames. The raw-derived arm uses 600 exact scan RGB frames with PC-replayed, forward-only EdgeTAM masks. It has 562 timestamp-associated calibrated LiDAR samples and 38 RGB-only frames. The tracker buffers until the paired camera inputs are available. The common RGB calibration is the saved offline ingest calibration. Phone compute and inference latency remain to be measured.

## Why low residuals were insufficient

- Build 16 consecutive-window BA reduced median short-interval error to 1.24 cm and 3.48° over 195 matched intervals of median duration 0.267 s. The median window reprojection residual was 0.42 px and the median depth residual was 2.89 mm. The whole scan still drifted. [Baseline metrics](baseline.json)
- Freezing 2,555 landmarks after at least five observations, 7° of bearing separation and qualified endpoint measurements reduced the short-interval medians to 0.78 cm and 2.12°. Keeping adjustment keyframes fixed over several measurements reduced them further to 0.69 cm and 2.01°. The causal replay also improved when the nominal interval increased from 0.30 to 0.55 s. [Frozen-landmark run](mature.json), [stable-keyframe run](stable.json), [longer baseline run](edgetam-raw-stable-long.json)
- Build 16 signed rotation gains were 0.95 over true-reference steps of 3–8°, 1.05 at 8–15° and 0.85 above 15°. Rotation-axis disagreements had medians of roughly 12–13° in those ranges. A single multiplicative gain would miscorrect many steps. [Build 16 observability](build16-observability.json)
- On the fixture, calibrated LK measurements evaluated at the known poses had 0.31 px median reprojection error and 1.01 mm median absolute depth error over 104,307 tracks. Starting 24 independent eight-camera fits from the true camera poses still produced 0.872 median end-angle gain, with a 2.39° median error. Freezing the raw one-view depth lifts gave 0.684 gain. This experiment exposes short-baseline measurement bias without inherited pose drift. Truth is used for initialization only in this explicit diagnostic. [Fixture observability](fixtureb-observability.json)
- Direct translation-only LK from immutable keyframe patches replaced more than 31,000 measurements in both the real causal and fixture replays. It did not reliably improve the pose scores. On the same synthetic feature endpoints, median age-seven errors were 1.49 px from chained LK and 1.62 px from the original patch. Sixteen solver iterations and lower initial damping did not improve the fixture. [Direct replay](fixtureb-direct.json), [iteration ablation](fixtureb-more-iterations.json), [damping ablation](fixtureb-low-damping.json)
- Using the measured local LiDAR plane and predicted relative pose to warp each source patch reduced age-seven RGB error to 0.93 px versus 1.16 px on the same 696 chained endpoints. The bidirectional patch fit compensates for brightness gain and bias. The truth-initialized window rotation error fell to 1.85° median at 640 and 1.33° at 960. [Fixture observability at 640](fixtureb-observability.json), [at 960](fixtureb-observability-960.json)
- On Build 16, the p90 absolute paired axial residual rises from 6.41 mm at 0–20° incidence to 14.28 mm at 60–80°. It rises from 5.56 mm at least 32 px inside the object mask to 18 mm within 4 px of the boundary at 640. The fixture shows a smaller rise with incidence and less than 0.06 mm median signed error across its incidence and boundary groups. [Build 16 observability](build16-observability.json), [fixture observability](fixtureb-observability.json)
- An RGB-only diagnostic triangulates its initial landmarks without depth and fixes only the scale gauge using one independently known camera separation. The 640 plane-patch median angle gain changes from 0.886 with RGB-D to 0.977 with RGB-only and the median endpoint angle error changes from 1.85° to 1.48°. At 960 the corresponding gain changes from 0.960 to 1.062 and the error from 1.33° to 1.15°. These are truth-initialized diagnostics separate from the causal tracker. [Fixture observability at 640](fixtureb-observability.json), [at 960](fixtureb-observability-960.json)
- Fresh CPU ALIKED N16ROT extraction produced 213 independent feature frames in a new descriptor database. After mask and depth gates, 114 queries were usable and 72 keyframes entered the bank. The BF/L2 matcher found one verified revisit, with no accuracy improvement. [ALIKED replay](aliked.json)

The pose graph shifts earlier keyframes when a revisit supplies new information. A verified long revisit in the sparse SIFT run moved an old estimated camera centre by up to 44 cm. A coverage map must be rebuilt from the corresponding depth snapshots after a correction. The submitted online path remains an immutable causal record. [Sparse graph run](graph.json)

## Surface utility and the live candidate

All rows below used the same 600 raw-derived RGB recordings, causal masks and calibrated depth. The pose estimates ran forward without global graph correction. The 23 independent learned revisit candidates supplied 556 points measured on both sides. Their best matches were checked against the registered depth. One pair meets the stricter independent residual and inlier gates.

| Local method | Revisit point association p90 | View separation error p90 | Tangential and normal gate accepted | Independent pairs supported after 41° estimated margin |
|---|---:|---:|---:|---:|
| [Plane warping and unweighted depth](real-surface-local-default.json) | 9.22 mm | 27.90° | 51.4% | 201 / 204 |
| [Plane warping and incidence-weighted depth](real-surface-local-weighted.json) | 10.75 mm | 19.24° | 52.3% | 215 / 215 |
| [Plane warping and RGB fit with metric depth scale](real-surface-local-scale.json) | 16.72 mm | 23.04° | 41.4% | 207 / 207 |

The angle test checks candidate same-surface correspondence consistency. On real data, correspondence errors, LiDAR noise and pose error can all contribute. The depth-weighted model reduces view direction error while retaining similar surface support. Its graph-corrected camera path reaches 4.96 cm p90 but moves the matching surface points further apart, from 11.23 mm before retrospective corrections to 17.49 mm after. The live candidate omits global corrections and uses the incidence-weighted local fit. [Before historical corrections](real-surface-weighted-online.json), [after corrections](real-surface-weighted-graph.json)

The surface association keeps separate normals within 1 cm cells, considers neighboring anchors within 13 mm tangentially and 4 mm along the normal, and rejects competing layers. It requires 25° plus the uncertainty of both rays for independent directions. The table uses the exact local weighted 640 configuration, 10° normal-incidence margin and an oracle map derived from the known camera poses. Sample identity error compares the same measured point transformed through the estimated and known poses after rigid trajectory alignment. The short fixture has independently rendered motion from the same object family. [Surface association](../uncertain_surface_map.py)

| Direction retention and view margin | Long fixture green precision / recall | Short fixture green precision / recall |
|---|---:|---:|
| First three qualifying directions, 8° | [82.5% / 35.2%](surface-fixtureb-default-640.json) | [85.9% / 12.3%](surface-r1920-default-640.json) |
| Twelve direction representatives, 8° | [81.1% / 29.5%](surface-fixtureb-reservoir-12-angle8.json) | [87.3% / 11.4%](surface-r1920-reservoir-12-angle8.json) |
| Twelve direction representatives, 12° | [78.2% / 20.7%](surface-fixtureb-reservoir-12-angle12.json) | [79.2% / 4.5%](surface-r1920-reservoir-12-angle12.json) |
| Twelve direction representatives, 8°, two observations per direction | [76.7% / 19.7%](surface-fixtureb-reservoir-12-angle8-support2.json) | [94.7% / 2.1%](surface-r1920-reservoir-12-angle8-support2.json) |

At 8°, the first-three map leaves 26.7% and 32.0% of oracle-seen samples unknown. Sample identity error p90 is 9.24 mm and 4.41 mm. View direction error p90 is 11.47° and 7.78°. The optional reservoir retains real camera centres using a fixed 12° redundancy test and removes the more crowded of the closest directional pair when full. Retention is independent of the grading margin. A qualified triangle needs three pairs that each clear the angular and 1 cm baseline gates. Increasing the margin can only remove certified triangles from the same retained candidates. Both rendered maps still show unsupported greens, and the larger margin does not improve their precision. The fixed margins are experimental settings. [Long fixture measurements](surface-fixtureb-default-640.json), [short fixture measurements](surface-r1920-default-640.json)

Earlier prototype trajectories reached about 89% and 90% green precision at 19% and 18% oracle-green recall. Exact voxel states without a conservative margin agreed on 28% of oracle-seen samples in the earlier long fixture experiment. Those prototype outcomes use separate trajectories. [Long prototype](surface-tangent-fixtureb.json), [short prototype](surface-tangent-r1920.json), [exact-voxel test](surface-online.json)

The measured live settings use at most eight camera states, at most 125 live landmarks, and keyframe admission after 0.55 s or after a 12° estimated view change and a minimum 0.292 s. The plane warp uses own-frame depth and bidirectional image alignment. The depth factor uses a 7 mm baseline deviation, raised near mask boundaries and at high incidence. Scale-only geometry remains an explicit comparison mode.

## Reproduce and inspect

Run under the ScanForge server Python environment from the repository root.

```powershell
$captureData = "$env:USERPROFILE/ScanForgeServer/data/experiments/recon-20261110"
$job = "$captureData/jobs/20261110-150300-da36b2"
$registration = "$captureData/work/build16_stereounifyfinal_20261117/registration.npz"
$tracker = "server/scripts/coverage/research/windowed_object_tracker.py"
$masks = "$captureData/work/build16_edgetam_cuda_tap_roi_stride3_20261118"
$inputs = "$captureData/work/build16_edgetam_unmasked_tracker_inputs_20261118"
$evidence = "$captureData/work/build16_windowed_coverage_20261118"

python $tracker $job adda720d48dac20d $registration --stable-keyframes --keyframe-period .55 --keyframe-angle 12 --freeze-mature --direct-keyframe-flow --warp-keyframe-patches --weighted-depth --causal-masks $masks --unmasked-inputs $inputs --out "$evidence/causal.json" --checkpoint "$evidence/causal.npz"
python $tracker "$captureData/jobs/20261110-183028-879855" 817506379806b893 "$captureData/synthetic/fixture_b/gt/poses.json" --stable-keyframes --keyframe-period .55 --keyframe-angle 12 --freeze-mature --pose-graph --dense-revisits --direct-keyframe-flow --warp-keyframe-patches --analysis-width 960
```

Saved checkpoints are under the local `build16_windowed_coverage_20261118` directory above. They contain original online estimates, separately refined estimates, RGB sample timestamps, earliest paired-input availability timestamps where recorded, and a bounded set of map keyframes. A result with later corrections carries their input timestamp. Timestamp fields represent availability of the inputs and exclude estimator latency. All transforms map the established object coordinates to the OpenCV camera frame in metres.

The independent optimizer is [rgbd_window.py](../rgbd_window.py). It takes metric landmarks, camera poses, per-camera intrinsics, pixel observations and optional axial depth with observation-specific uncertainty. It fixes the oldest connected camera gauge and eliminates 3 × 3 landmark blocks before solving the reduced camera equations. Tests cover noisy synthetic recovery, depth uncertainty, gauge connectivity, pose graph closure and photometric patch alignment.
