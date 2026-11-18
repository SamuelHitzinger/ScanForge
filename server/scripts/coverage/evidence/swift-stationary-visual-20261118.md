# Stationary RGB-D coverage replay, 2026-11-18

The stationary tracker now uses the recorded gyro to fix orientation and fits translation from
persistent image correspondences with metric depths. The frame's own depth contributes a soft
range residual when available. Features from earlier metric poses can maintain a pose across
missing depth. A pose with missing current geometry adds no surface and earns no grade.

The replay uses the app's portable Swift tracker and depth-lifting code, built with Swift 6.0.3
in release mode on WSL. FFmpeg decodes native images and OpenCV rectifies the reduced grayscale
grid with each matched depth sample's own lens table. The causal estimator accesses only the
current and earlier samples. The PC registration is opened after tracking ends and used for an
alignment with rotation and translation at fixed scale. The replay excludes AVFoundation image
copying, the iPhone rectifier, UI, thermal and recording overhead.

## Pose results

| Recording | 10 Hz tracked / sampled | Longest interval without pose | Trusted comparisons | Position p90 | Rotation p90 | Endpoint displacement error |
|---|---:|---:|---:|---:|---:|---:|
| cap8 | 573 / 573 | 0.167 s | 72 | 1.45 cm | 3.61° | 1.24 cm |
| baseline | 533 / 544 | 0.633 s | 74 | 1.82 cm | 3.55° | 5.52 cm |
| scan1 | 590 / 590 | 0.200 s | 85 | 1.46 cm | 1.50° | 1.65 cm |

Each comparison spans all four scan quartiles. All three 10 Hz runs pass the design's 2 s loss
and 5 cm p90 pose gates. The larger baseline endpoint discrepancy demonstrates local drift that
whole-trajectory p90 hides. Baseline also had two sampled depth callbacks without usable coverage
geometry. One kept an image-only pose from earlier metric anchors. The other withheld its pose.

At about 5 Hz, cap8 tracked 287/287 samples with a 0.33 s gap and 1.29 cm p90; scan1 tracked 295/295
with a 0.37 s gap and 1.27 cm p90. Baseline with the final retry logic tracked 59/272 samples and
ended in a 43.65 s loss. Qualification of the pose gates applies to the default cadence. A
gyro-based image warp retry recovered four additional poses in the 10 Hz replays without fixing
the 5 Hz baseline loss. A local 7 × 7 high-pass texture trial improved the 5 Hz baseline to
93/272 poses and still lost 36.58 s. It remains an exploratory result.

Host tracking took 17.5–28.8 ms median and 26.8–41.3 ms p90 across the 10 Hz clips. In portable
tests, a translating textured plane maintains pose through eight all-NaN depth inputs without
creating new geometry. Its no-seed control withholds the pose. Separate tests check same-ray
depth lifting across different grids and rejection of depth discontinuities.

## Surface results

The map replay keeps the exact paired native depth and the Swift pose at the matching RGB time.
It applies the same 80 × 60 geometry and grade thresholds using the original single-anchor
map. The subsequent distinct-layer storage fix addresses an anchor capacity issue, separate
from the pose scatter in this test. These recordings predate the
new focus telemetry, so the grades use an explicit 0.20–0.40 m assumption and their recorded ROI
motion estimates where present. Missing motion estimates withhold grades while pose and observed
geometry remain available. Stationary object meshes with stereo-labelled vertices provide one
diagnostic comparison in [the results below](#stereo-and-association).

For the revisit test, the estimated camera positions select likely revisits separated by at
least 4 s. Independent image descriptors, two-view geometry and bidirectional optical flow
establish local correspondences. Both ends must have coherent depth neighborhoods. The metric
scatter uses the saved Swift poses without fitting them to those measured patches.

| Recording | Verified near samples | Near spatial p90 | Near normal offset p90 | Share with normal offset over 10 mm |
|---|---:|---:|---:|---:|
| cap8 | 198 | 20.88 mm | 14.35 mm | 25.8% |
| baseline | 0 | — | — | — |
| scan1 | 707 | 3.35 mm | 2.95 mm | 0% |

Near means both measurements are within 60 cm. The stricter matching checks produced no
qualifying baseline patch pairs. Cap8's whole-frame result contains large far-scene outliers
even after appearance checks, so it cannot isolate registration drift from long-range depth or
false patch correspondence. Even the stronger near data fails to certify 1 cm association on
cap8. Scan1 had good agreement in the light of this test, within its tested view pairs.

### Stereo and association

Cap8 and scan1 have no stereo-supported vertices in the saved meshes used here. Baseline supplies
a fixed-scale alignment with its labelled stereo vertices. With the final 10 Hz visual poses,
shares of red/yellow/green 1 cm voxels with stereo-supported vertices were 1.20%, 3.99% and 6.29%.
These values depend on alignment, mesh tessellation, and comparing the whole visible scene map
with stereo labels on the object. They measure overlap with a saved reconstruction, and the
existing synthetic comparison still shows that grade order can fail the completeness test.

A local translation fit on half of the independently verified near pairs used a soft prior to
keep the visual pose and a 20 mm correction limit. Held-out normal p90 fell from 14.39 to 7.28 mm
on cap8 (79 samples) and from 3.06 to 2.26 mm on scan1 (351). This supports testing a bounded
geometry refinement. The cap8 result remains above the current 5 mm plane consistency limit.

The synthetic association stress uses 16,000 observations per scene, known layer identity,
exact layer normals and Gaussian offsets scaled to cap8's measured 14.35 mm normal and 19.34 mm
tangent p90. On a single plane, changing from 1 cm to 2 cm or 4 cm voxels raises the correct
association share from 29.7% to 56.6% or 77.7%. On same-facing surfaces 12 mm apart it also raises
wrong-layer assignments from 13.5% to 22.6% or 31.9%. Separately stored layers with a 20 mm
tangential search and 5 mm normal limit still have 18.9% wrong-layer assignments in that case.
With scan1-like errors the same separate-layer search is 99.4% correct for 12 mm separation.
The evidence favors improving pose agreement and testing distinct layers before widening
association. The app retains its existing surface resolution and experimental scope.

## Reproduce

Use the local cap8, baseline, and scan1 bundle job IDs from the
[depth-only replay](swift-world-replay-20261118.md). The registration paths below are relative to
the server data directory. The export, pack and evaluation commands
use the server Python environment. `run` can execute separately in WSL or macOS with Swift.

| Recording | Registration under the server data directory |
|---|---|
| cap8 | `experiments/recon-20261110/work/focus_cap8preprint_20261118/registration.npz` |
| baseline | `experiments/recon-20261110/work/stationary_baseline/registration.npz` |
| scan1 | `jobs/20261112-220806-1f903a/reconstruction/5ee10b7400bff640/registration.npz` |

```sh
python server/scripts/coverage/research/stationary_inputs.py BUNDLE EXPORT --stride 3
python server/scripts/coverage/research/stationary_replay.py EXPORT REGISTRATION --gyro-seed-only --fixed-gyro
python server/scripts/coverage/research/stationary_swift_replay.py pack EXPORT PACKED
python3 server/scripts/coverage/research/stationary_swift_replay.py run PACKED SWIFT_POSES
python server/scripts/coverage/research/stationary_swift_replay.py evaluate PACKED SWIFT_POSES REGISTRATION
python server/scripts/coverage/research/stationary_surface_replay.py BUNDLE EXPORT SWIFT_POSES --reconstruction RECON --focus-range 0.20 0.40
python server/scripts/coverage/research/stationary_association.py --normal-p90-m 0.01435 --tangent-p90-m 0.01934
```

Pass `--stride 2` to the Swift `run` command for roughly 5 Hz. The two `--*-p90-m` arguments of
the association stress control the measured scale of simulated offsets, and `--out` saves its
JSON report. The replay tools leave the source bundle and PC reconstruction files untouched.
