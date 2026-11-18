# Swift in-hand tracking replay

The production Swift estimator ran forward through all 600 Build 16 RGB frames with exact-time
causal masks. It retained the original object coordinate frame through 38 RGB-only frames.
The portable release build took 14.0 ms median and 15.1 ms p90 per input on the WSL host.
This timing covers the estimator. Device latency also includes RGB and depth preparation,
segmentation, frame scheduling, and coverage rendering.

The tracker uses stable measured keyframes, locally warped photometric patches, and incidence-
and boundary-weighted axial depth in an eight-camera window. The Swift feature frontend uses an
11 × 11 LK patch, while the Python reference uses 21 × 21. Swift proposes a pose with
robust fixed-point reprojection seeded at the previous estimate, with measured interframe
rigid alignment as a fallback. The Python proposal uses EPnP RANSAC. Both use their causal
window solve to qualify a new pose. Swift withholds pose after an unbridged 0.4 s gap and retains
the existing object gauge. Synthetic Swift tests exercise known motion, missing masks and
depth, depthless bridging, permanent withholding after a gap, and gain-robust plane patch recovery.

## Pose evidence

The real input uses saved common-camera calibration and independently applied exact-time
foreground masks on the RGB and depth grids. The synthetic inputs use prepared offline
masks. Reference SfM and fixture poses are read after tracking. Absolute comparisons use a
single rigid alignment at fixed metric scale. Separate first-pose alignment exposes end drift.

| Input | Causal pose coverage | Position p90 | Rotation median | First-pose end drift |
|---|---:|---:|---:|---:|
| Build 16, recorded 10 Hz | 600 / 600 | 15.14 cm | 34.93° | 19.58 cm, 80.07° |
| Build 16, sampled 5 Hz | 300 / 300 | 15.72 cm | 38.72° | 26.65 cm, 93.52° |
| Fixture B, 30 Hz | 660 / 660 | 3.94 cm | 5.39° | 5.13 cm, 16.40° |
| Fixture B, sampled 10 Hz | 220 / 220 | 4.48 cm | 5.25° | 5.57 cm, 14.53° |
| r1920, 30 Hz | 100 / 100 | 1.27 cm | 1.73° | 2.19 cm, 5.42° |
| r1920, sampled 10 Hz | 34 / 34 | 1.73 cm | 4.76° | 3.68 cm, 9.95° |

Dropping every RGB input without paired depth reduces the 10 Hz Build 16 result to
363 / 562 connected poses. The first unbridged gap is 0.40008 s between frames 1670
and 1682. The tracker withholds the remaining 21.68 s rather than starting a new object
gauge. Preserving RGB-only motion with exact masks is necessary for this recorded cadence.

Build 16 matched 69 trusted reference estimates on the 10 Hz schedule. The largest sampled pose
interval was 0.1001 s. The median frame had 111 verified features, a 0.56 px reprojection
residual and 15 accepted plane-warped patches. The matching no-graph Python weighted replay
had 16.74 cm p90 position error, 38.71° median rotation error, and 91.15° first-pose end
rotation drift. The full-scan drift in both implementations limits global object geometry.
[Local weighted Python replay](../research/sliding-window-evidence/edgetam-raw-local-weighted.json)

## Surface evidence

Archived independent feature candidates for Build 16 supplied 556 matched samples across 23
revisits. The causal Swift poses associated these samples at 9.81 mm p90. The single stricter
revisit supplied 35 points and measured 9.95 mm p90. The view separation error p90 was 24.06°.
The conservative tangent and normal gate accepted 47.5% of candidates with measured normals.
All 226 candidates called independent at the 41° margin also had support under the revisit
proxy. Candidate association, sensor noise and pose error all contribute to these numbers.

For the synthetic check, the ideal mesh supplies the same visible points and normals to the
estimated and oracle paths. The camera-to-object poses are the only changed input. The nearby
surface prototype uses 13 mm tangential and 4 mm normal limits, a 10° incidence margin and an
8° margin on each camera ray. An exact-cell baseline uses the original angle limit. At the
same 10 Hz pose and update cadence, the conservative prototype increased green precision on
both fixtures and withheld many oracle greens.

| Input | Matched surface point error p90 | Exact-cell green precision / recall | Conservative green precision / recall |
|---|---:|---:|---:|
| Fixture B | 12.09 mm | 64.3% / 43.7% | 83.3% / 27.1% |
| r1920 | 3.36 mm | 54.6% / 45.2% | 92.3% / 13.5% |

The production Swift map independently passes synthetic tests for 11 mm tangent reuse,
the 41° angular margin, separate parallel layers 6 mm apart, and withholding ambiguous
midpoint grades and tint. The tracker adapter tests exact mask time, pose inversion,
object-frame metadata and withholding geometry beyond 0.6 m. The synthetic point-identity
and revisit checks measure capture guidance evidence. Final mesh completeness remains a
separate outcome, and real-device qualification is pending.
[Patch observability replay](patch-observability-20261118.md)

## Reproduce

Use the Build 16 paths and server environment in the
[local-window replay](../research/sliding-window-evidence/README.md#reproduce-and-inspect).
Run `pack` and `evaluate` with that environment, and `run` with release Swift on macOS or on
Linux or WSL. On WSL substitute the corresponding `/mnt/c` path for the packed input
and output file.

```sh
python server/scripts/coverage/research/object_swift_replay.py pack JOB adda720d48dac20d PACKED \
  --masks MASK_JOURNAL --inputs RAW_DERIVED_INPUTS
python3 server/scripts/coverage/research/object_swift_replay.py run PACKED TELEMETRY.jsonl
python server/scripts/coverage/research/object_swift_replay.py evaluate PACKED TELEMETRY.jsonl \
  REGISTRATION.npz --checkpoint ONLINE.npz --out EVIDENCE.json
python3 server/scripts/coverage/swift_replay.py run
```

For Fixture B and r1920 use the prepared jobs and revisions documented in the
[Fixture B](../research/sliding-window-evidence/fixtureb-plane-960.json) and
[r1920](../research/sliding-window-evidence/r1920-plane-960.json) runs. Use the prepared mask
replay without `--masks` and `--inputs`, and pass the known `poses.json` file to `evaluate`.
Use `--stride 3` on their 30 Hz input to reproduce the 10 Hz rows, and use `--stride 2` on
Build 16 for 5 Hz. Use `--paired-only` to repeat the RGB-only bridge ablation. Score a
checkpoint with `coverage_pose_utility.py`, passing
`--raw-synthetic`, `--true-poses` and `--frame-stride 1` for the 10 Hz fixture table.
Run the conservative arm with `--tangential-association`. For the real revisit check, pass
the same raw inputs, causal masks and sequence calibration alongside the archived independent
match set. [Surface scoring tool](../research/coverage_pose_utility.py)
