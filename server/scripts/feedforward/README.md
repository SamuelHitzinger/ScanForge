> Historical v1 engine guide. This engine is removed from v2. Use main to inspect the previous implementation; evidence files remain preserved.

# Phase 3 recovery and completion tools

These tools are explicit CLI/Python APIs, not Phase 1 stages. They never select a
recovery pose revision or replace the default measured mesh automatically.

## Learned recovery

`handheld.poses.feedforward` exposes `record_failure`, `require_recovery`,
`prepare_input`, `convert_output`, `probe_environment`, and `run_feedforward`.
MapAnything is the only supported native run/probe backend. Native API and CLI
selections are checked before launching Docker or probing a GPU.
The recovery gate requires a baseline `colmap_masked` / `bundlesdf` failure report
with failed registration or registration coverage below a recorded threshold.
The report and current camera/frame/mask/selection inputs are hash-bound; a changed
report, mask revision or selection invalidates the gate. Explicit `force=True`
is recorded, and never bypasses identity/mask/calibration-contract checks.

From `server`, using the server venv Python:

```powershell
python -m scanforge_server.handheld.poses.feedforward --probe --backend mapanything
python -m scanforge_server.handheld.poses.feedforward JOB --failure-report JOB/poses/failure_report.json --failed-backend colmap_masked --reason "Registration coverage below gate"
python -m scanforge_server.handheld.poses.feedforward JOB --backend mapanything --cache C:/Users/samue/ScanForgePhase3Cache
python -m scanforge_server.handheld.poses.feedforward JOB --backend mapanything --force --cache C:/Users/samue/ScanForgePhase3Cache
```

MapAnything accepts intrinsics and optional registered z-depth, in metres. Missing
depth is omitted; invalid/excluded depth is zero. No device/world pose is used.
The model has no object-mask input, so the adapter uses the largest rectangle
containing **only** surface-valid object pixels in each frame. RGB values are not
painted over; original images/masks and crop coordinates are retained. Intrinsics
are translated with the crop and transformed by native preprocessing. This is
conservative and may discard a substantial portion of the object. Tracklets,
transition windows and long gaps split components; no automatic joins are made.

MapAnything conditions on calibration but can predict a different intrinsic matrix.
The adapter therefore refits its learned world-point correspondences using fixed-K
PnP/RANSAC, with inlier, reprojection and cheirality gates. Raw native poses,
predicted K, calibrated K and fit diagnostics are retained. These are internal
consistency checks on **learned** geometry, never measurement/accuracy validation.
The returned camera-to-world poses are inverted into `PoseResult.T_CO`. Units `m`
and scale status `metric` are provisional backend claims; §8 export calibration
remains required. Every candidate revision records that requirement explicitly.

The nonworking VGGT and MASt3R-SLAM native run/probe selections have been retired.
Their names and version metadata remain supported for existing saved revisions and
external canonical-output conversion. `prepare_input(..., backend='vggt')` or
`backend='mast3r_slam'` can still write inputs for an external bridge; neither
launches a native engine. `convert_output` accepts those external results using
calibrated common intrinsics, frame IDs, separate component membership and rigid
OpenCV camera-to-world matrices. Unknown IDs and unsupported metric claims are
rejected. Conversion publishes no automatic selection or accuracy certificate.

## Isolated setup and weights

`setup.ps1` builds `scanforge-feedforward:sm120` from the digest-pinned PyTorch
2.7.1 / CUDA 12.8 base. The MapAnything source commit, Apache checkpoint revision
and DINO encoder source revision are pinned in `runner.py`. No server venv packages
are changed. Image/runner hashes are recorded by the probes.

Container Hugging Face Xet and HTTP weight downloads stalled during bring-up.
The Windows download completed and matched the public LFS SHA-256. For a repeatable
download, run `download_weights.ps1 -CacheRoot C:/Users/samue/ScanForgePhase3Cache`.
It writes a local model folder only after verifying both file hashes. The runner
uses `/cache/local-mapanything` if present, verifies its hashes again, and otherwise
attempts the pinned Hub download. DINO sources are cached beneath `/cache/torch`.

`runner.py --smoke --size 518` exercises actual inference on synthetic inputs;
`--diagnostics DIR` retains intermediate learned point/mask/camera arrays. A failed
calibration consistency check is reported as a rejected candidate, not a success.
The generic API enforces process timeouts and removes its named container on timeout.

## Completion and static merge APIs

```powershell
python -m scanforge_server.handheld.completion JOB
python -m scanforge_server.handheld.merge_static HANDHELD_JOB STATIC_JOB
python -m scanforge_server.handheld.merge_static HANDHELD_JOB STATIC_JOB --fuse-base
```

`completion.Completer` is the backend interface; `GeometricCompleter` caps simple
convex planar boundary loops. Unsupported/nonmanifold boundaries are refused.
`validate_completion` requires unchanged measured topology and certifies a continuous
Hausdorff upper bound using matching triangle corners, not finite point sampling.
`complete_job` uses `record.snapshot_estimate` / `record.write_inferred`; only added
patch faces enter `inferred/<rev>`, all labelled inferred. `output/model_closed.*`
has its own hash-bound evidence and report explicitly identifying hypothetical
geometry. Existing `model.*`, `report.json`, `evidence.json` are never replaced.
STL is geometry-only, Z-up, mm for metric inputs; GLB uses evidence colours.

Geometric completion is the supported CLI method (`--method geometric` remains
accepted). The TRELLIS.2 placeholder and GPU probe have been retired because no
aligned partial-mesh completion bridge was implemented. Historical bring-up results
remain under `evidence/` and in `PHASE3-REPORT.md`; they are not current commands.
The Python `Completer` interface remains available for separately evaluated methods
that satisfy the measured-face preservation contract.

`merge_static.register_similarity` uses normalized FPFH and scaling RANSAC,
24 principal-axis hypotheses, similarity ICP, mutual residual/inlier checks,
competing-pose symmetry rejection and reverse-fit cycle consistency. `merge_jobs`
requires a metric scale-sheet static output with uncertainty and a table plane.
It publishes `alternatives/static_merge/<rev>` in the static export frame, with
transferred up/plane, hashes and a proposed `static_merge` scale source. Static
uncertainty is inherited as a spread; without explicit static calibration the
output remains a **metre-gauge candidate**, `consistency_only`, not calibrated metric
for default export/AR. This is a deliberate §8 Phase 3 extension, not an edit to
the existing enum. Optional base concatenation requires a hash-bound static evidence
sidecar and preserves source face IDs; unlabelled static Poisson faces cannot be
promoted to measured geometry. No seam filling is performed.

## Removal and retained artifacts

New images: `scanforge-feedforward:sm120` and `scanforge-refine:sm120`. Remove their
tags with `docker image rm` when finished. Earlier image IDs are in the build logs;
delete only task-specific images, never globally prune shared caches. All Python
packages are listed in each directory's `evidence/pip-freeze.txt`; refinement OS packages
are in [refine/evidence/dpkg-packages.txt](../refine/evidence/dpkg-packages.txt).
The shared base image and BundleSDF image pre-existed.

Downloads are isolated at `C:\Users\samue\ScanForgePhase3Cache`; synthetic jobs are
at `C:\Users\samue\ScanForgePhase3Smoke`. Both are disposable task-owned directories,
removable by those exact paths after inspection. No registry, host venv, Ubuntu
packages, permanent containers, services or scheduled tasks were changed/installed.
Build/probe/smoke/test logs in these two script directories document all attempts.
