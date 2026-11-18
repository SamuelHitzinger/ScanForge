# Calibrated in-hand replay

The corrected-grid metric tracker stayed connected to the end of the Build 16 scan and accumulated large pose errors. The persistent landmark variant lost continuity after about 2.4 seconds. Both fail as a basis for the in-hand coverage map.

| Tracker | Connected available frames | Matched trusted SfM views | RMS / p90 camera position error | Median rotation error | Drift at last match after first-pose alignment |
|---|---:|---:|---:|---:|---:|
| [Pairwise LK and metric rigid RANSAC](object-common-grid-20261118.json) | 850 / 850 | 196 / 215 | 18.70 / 28.09 cm | 56.04° | 14.81 cm / 65.57° at 59.49 s |
| [Pairwise plus gated surfel ICP](object-common-grid-20261118.json) | 850 / 850 | 196 / 215 | 18.38 / 26.64 cm | 58.19° | 15.28 cm / 82.46° at 59.49 s |
| [Persistent landmarks with PnP RANSAC](object-common-grid-pnp-20261118.json) | 39 / 850 | 10 / 215 | 1.77 / 2.45 cm | 6.44° | 5.40 cm / 15.21° at 2.31 s |

The 850 source rows had a median spacing of 66.7 ms and covered the 60 s scan with a maximum observed pose gap of 0.267 s in the pairwise run. The 196 matched SfM poses were spread across all four scan quartiles. The PnP scores cover only the first quartile, with a 57.56 s tail without a connected pose. Position RMS and p90 use a rigid alignment of the matched camera centres with no scale fit. Endpoint drift uses the full six-degree-of-freedom alignment of the first matched camera and leaves later errors visible.

Only one pair of adjacent oracle rows had trusted SfM at both endpoints. Over 195 successive matched SfM intervals of median duration 0.267 s, the pairwise estimates had median relative translation and rotation errors of 2.67 cm and 7.19°. With surfel refinement they were 2.72 cm and 7.42°. The refinement accepted 260 corrections. High pairwise inlier counts and repeated acceptance therefore coexisted with accumulated drift.

## Input and coordinate checks

- The Build 16 scan had 1,800 stored RGB rows. Both runs used every row with an available prepared focus mask and paired depth in the same scan-phase subset as versions 4 and 5, before those earlier runs took every other row. The desktop labels may use information from later frames, and their availability and quality are advantages that live tracking has yet to demonstrate. The SfM reference is an estimate.
- Tracking RGB came from the prepared tracking JPEGs. Ingest remaps decoded RGB into the common undistorted pinhole camera using each frame's lens and intrinsic mapping. The grayscale LK image was a centre-scaled 640 × 480 reduction of this common grid. JPEG previews use an 8-bit display decode with unverified photometry. Calibrated camera rays are computed from the common K rather than interpreting native distorted RGB pixels as pinhole rays.
- All 850 prepared depth samples had their own recorded calibration and exactly matched the reported RGB timestamp. The adapter rectified and registered each one into the same common camera at 320 × 240. The replay verified the association and the centre-scaled RGB/depth K relation. Timestamp equality does not establish physical synchronization.
- Earlier prototypes used `pixel_xy_depth`, which indexes the **prepared, rectified** depth grid, directly against **native** depth. The paired `source_xy` mapping changed 47.1% of prepared object pixel coordinates. The aggregate mask intersection over union was still 96.3%, so the region overlapped substantially while individual ray and mask associations could differ. The earlier results establish what those implementations did on mismatched inputs. The corrected runs are the evidence for the matched-grid variants.

## Estimator details

The metric variant detects fresh features inside the eroded focus mask in each frame, checks forward-backward LK, and lifts each endpoint along its calibrated ray. Four valid same-mask depths within a 12 mm local span are required for inverse-depth interpolation. A rigid fit requires at least eight inliers within 6 mm and 45% consensus. Small, well-supported point-to-plane corrections to an accumulated object surfel map form the second arm. Surfel ICP corrects only an accepted pairwise step. It provides no relocalization.

The persistent variant lifts landmarks only at initialization and keyframe replenishment, then tracks their projections with LK and refines a PnP RANSAC result locally. It can bridge to a recent accepted keyframe within 0.4 s and retains a single object coordinate frame. Neither variant uses SfM during estimation or resets the coordinate frame and counts the new component as connected.

A next candidate would jointly refine poses and landmarks in a short sliding window, weight LiDAR as a depth prior and check descriptor-based revisits before resuming coverage across a lost stretch. Compare against a held-out scene with independently known motion to separate tracker drift from reference error.

## Reproduce

```powershell
$captureData = "$env:USERPROFILE/ScanForgeServer/data/experiments/recon-20261110"
$job = "$captureData/jobs/20261110-150300-da36b2"
$ref = "$captureData/work/build16_stereounifyfinal_20261117/registration.npz"
python server/scripts/coverage/research/proto_obj6.py $job adda720d48dac20d $ref
python server/scripts/coverage/research/proto_obj7.py $job adda720d48dac20d $ref
```

Run with the existing server Python environment. The measured CPU runs completed in about 27 s and 13 s.
