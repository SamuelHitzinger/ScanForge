# Build14 calibrated local pose support - 2026-11-08

This is a CPU diagnostic on the two immutable static-object recordings. It does
not reconstruct the duck, track a route or establish globally refined poses.
Legacy remains the default; cap8 remains an experimental candidate.

## Reproduce into a new directory

```powershell
& C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe -B server/scripts/capture_pose_support.py `
  --research C:/Users/samue/ScanForgeServer/data/capture_validation/2026-11-08-build14-research-de7e5fa9e0dd40d588bb52639d81f2cd `
  --out C:/Users/samue/ScanForgeServer/data/capture_validation/choose-a-new-pose-support-directory
```

The first result is under
`C:/Users/samue/ScanForgeServer/data/capture_validation/2026-11-08-capture-input-fixes-233554/pose-support/`.
The updated report with explicit per-image depth-pair availability is under the
sibling `pose-support-final/`. Each report hashes its own code and inputs. Keep
both; the first report is not silently rewritten.
The reviewed version is in `pose-support-reviewed/`, with all executed analysis
modules archived under `executed-code/`, SciPy version and RGB lens-source labels.
Unpaired RGB can have only a labelled first-calibration lens fallback for 2-D
diagnostics; it supplies no own-sample depth and no local depth-backed fit.

## Evidence and limits

Exactly the original 48 scan-phase images per recording are decoded on CPU, with
two OpenCV/BLAS threads, 1,200 SIFT features, the original appearance masks,
12-pixel interior erosion and the original visual-QA exclusions. The eight
previously selected low-flow adjacent pairs per run are evaluated. These are
favourable local-motion samples, not representative route coverage. The same
mutual Lowe-ratio .75 matching and calibrated coordinates are used in both runs.

Each depth feature uses the nearest ORIGINAL depth point projected with that
sample's K/LUT into its timestamp-associated RGB image, within 4.5 native pixels.
All 3x3 source support must be positive and finite with <=10 mm depth span.
These are provisional diagnostic gates; they do not restore or change any backend
depth rejection. RGB corner origin and sharing the associated sample's lens model
remain explicit experimental assumptions.

At least 20 joint depth correspondences are required for a pair-relative EPNP
RANSAC hypothesis (500 iterations, .999 confidence, four common-native-pixel
threshold). Every fourth match is withheld from fitting. Those withheld matches
are from the same image pair, not independent frames. The reverse direction is
fit independently; closure and cross-depth residuals expose disagreement.
Essential-matrix cheirality, homography support, spatial support and 3-D singular
values are reported separately. A fit is never labelled a globally valid pose.

The initial run completed in 54.7 s. Eight baseline and seven cap8 pairs survive
the existing mask QA. Four baseline pairs and all seven eligible cap8 pairs have
enough joint depth correspondences for a local PnP fit. One baseline pair has
zero joint support because one timestamp has no depth pair; it is not a sensor
failure or rejected sample restored by this analysis. The other three baseline
pairs have fewer than 20 joint depth correspondences.

Fitted baseline held-out median reprojection errors span 1.23-3.67 native pixels;
cap8 spans 2.08-3.49. Bidirectional closure spans 0.52-1.99 degrees / 2.52-8.02 mm
for baseline and 0.37-1.64 degrees / 0.98-5.35 mm for eligible cap8 pairs.
These are consistency residuals of noisy pair hypotheses, not physical accuracy.
In many pairs almost all matches support a homography while few survive essential
pose cheirality: small motion makes translation ambiguous. More local fits in
cap8 do not establish a causal shutter benefit or greater global pose coverage.
Focus, viewpoint, gain/ISP, texture and selection remain confounded.

Both 105/113-file capture parent trees and all 26 original research files match
their before/after SHA-256 inventories. No server, production rerun, GPU, mesh,
pose-chain output or historical duck reconstruction is involved.

## Proposed next experiment - not run or authorized here

Genuine refined-pose coverage needs a matched full-route tracking/refinement
experiment. It must use two NEW isolated experiment destinations, one per
recording, outside production jobs and outside all preserved input/export trees.
Never start the server/queue to launch it. Copy/hard-link only immutable recording
inputs with checksums; do not reuse the historical duck job or its gauge.

Before executing, obtain explicit user authorization for GPU tracking, segmentation
and BundleSDF global neural refinement (which includes neural geometry computation,
even if no final mesh is exported). A CPU local audit cannot bypass that scope.

Freeze source commit and full settings, dependency/container/model digests, seeds,
native recording hashes, own-frame K/LUT derivation version, selection and exact
frame IDs in each experiment. Use identical current policy: working side 1920,
track side 1024, BundleSDF inference side 640, track hard cap 1200, max tracking
gap .2 s and minimum effective input cadence 10 fps. Verify these against actual
settings before execution; do not silently change them to admit a failing run.
Preserve preparation/scan phase boundaries, unpaired-depth gaps, occlusion strata
and source/writer flags in the denominators. Include every eligible scan view
with a separate accounting of scan views omitted before tracking.

Run sequentially on one GPU. Proposed resource limit: 45 minutes per recording,
90 minutes total GPU time, 20 GiB new disk output per arm and a preflight GPU-memory
gate. Abort at the bound, retain failure provenance and do not expand automatically.
These are experiment caps, not estimated runtimes. No extra captures, production
restart, normal exports or reconstruction sweep belongs to this experiment.

Report globally refined valid views / route input and / eligible scan RGB, tracked
only views separately, longest invalid run, refined temporal/view coverage,
calibrated valid object-depth coverage and gap/occlusion/focus strata. Retain
`scanforge_depth_rejected.npz` and all native rejections exactly. No tracking-only
pose may be promoted to globally refined support, and no per-recording gauge may
be combined without independent registration. Compare using the same masks and
policy, documenting failures rather than selecting a successful subclip.

Reference contracts: [Apple calibration data](https://developer.apple.com/documentation/avfoundation/avcameracalibrationdata)
and [OpenCV calibrated PnP/essential-matrix APIs](https://docs.opencv.org/4.10.0/d9/d0c/group__calib3d.html).
