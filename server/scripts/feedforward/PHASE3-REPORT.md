> Historical v1 engine guide. This engine is removed from v2. Use main to inspect the previous implementation; evidence files remain preserved.

# Phase 3 implementation handoff — 2026-10-28

Historical implementation report. The nonworking TRELLIS completion option and
native VGGT/MASt3R-SLAM run/probe options were retired during the 2026-11-09 cleanup.
The results and earlier interface descriptions below are retained as history;
use the [current guide](README.md) for supported commands. Canonical external-output
conversion and saved-result compatibility remain supported.

Implemented only the assigned files; no commits, pushes, state-changing repository
git commands, or edits to `docs/`. All tools are opt-in Python APIs/CLIs. Default
Phase 1 stages and measured exports remain unchanged. Other builders' files were
read/integrated through their public contracts, not edited.

## Delivered files and interfaces

- `server/scanforge_server/handheld/completion.py`: `Completer`,
  `GeometricCompleter`, `TrellisCompleter`, `validate_completion`, `complete_job`,
  `probe_trellis`. Convex planar hole caps preserve measured topology/vertices.
  Matching triangles provide a continuous Hausdorff upper bound. Added patches
  publish through the concurrent builder's actual `record.snapshot_estimate` and
  `record.write_inferred` APIs, with all patch faces inferred and output coordinates
  explicit. Closed PLY/GLB/STL exports have separate evidence/report sidecars;
  default `model.*`, `evidence.json`, `report.json` remain byte-for-byte unchanged.
- `server/scanforge_server/handheld/merge_static.py`: `register_similarity`,
  `merge_jobs`. FPFH + scaling RANSAC + multistart similarity ICP; mutual inlier/
  residual, competing-transform symmetry, and reverse-fit cycle checks. New
  `alternatives/static_merge/<rev>` outputs transfer scale and table/up orientation.
  Optional static base concatenation requires hash-bound static face evidence and
  records source face IDs. Inputs are checked again before publication.
- `server/scanforge_server/handheld/refine.py`: `prepare_input`,
  `probe_environment`, `run_refinement`. Validated revision/component gate,
  calibrated recentering, original RGB retention, masks, COLMAP cameras and measured
  seed PLY, actual isolated 2DGS execution, extraction, fresh face evidence, and
  alternative-only publication. Failed probes/runs produce explicit reports/logs.
- `server/scanforge_server/handheld/poses/feedforward.py`: `record_failure`,
  `require_recovery`, `prepare_input`, `convert_output`, `probe_environment`,
  `run_feedforward`. Baseline failure records are bound to report/input hashes;
  explicit force is recorded. Identity/transition boundaries stay separate.
  MapAnything accepts calibration and optional registered float z-depth, uses
  object-only crops and fixed-K PnP, and publishes PoseResult revisions without
  selecting them. Metric backend units do not certify §8 export calibration.
  VGGT/MASt3R-SLAM have canonical contract adapters and honest environment probes.
- `server/scripts/refine/`: Dockerfile, archive fetcher, isolated runner, setup,
  analytic sphere smoke test, independent TSDF probe, README, logs and inventories.
- `server/scripts/feedforward/`: Dockerfile, isolated runner, setup, checksum-verified
  Windows weight download, full API smoke test, README, logs, inventories, this report.
- `server/tests/test_hh_completion.py`, `server/tests/test_hh_phase3_adapters.py`:
  28 fast tests and 2 opt-in real GPU environment tests.

The CLIs run from `C:\Users\samue\ScanForge\server` using
`C:\Users\samue\ScanForgeServer\venv\Scripts\python.exe`:

```powershell
python -m scanforge_server.handheld.completion JOB
python -m scanforge_server.handheld.completion --probe-trellis
python -m scanforge_server.handheld.merge_static HANDHELD_JOB STATIC_JOB [--fuse-base]
python -m scanforge_server.handheld.refine JOB --validation VALIDATION.json
python -m scanforge_server.handheld.poses.feedforward JOB --backend mapanything --cache C:/Users/samue/ScanForgePhase3Cache
```

See the adjacent README for the failure-record CLI, force override, validation JSON,
layout preparation, configuration, all output paths, and environment setup.
These are Python APIs, not new HTTP routes; route/default-runner edits were outside
this builder's assigned files.

## Exact validation results

All commands below ran from `C:\Users\samue\ScanForge\server`.

```powershell
& C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe -m pytest -q tests/test_hh_completion.py tests/test_hh_phase3_adapters.py
# 28 passed, 2 skipped in 2.89s

$env:SCANFORGE_SLOW='1'
& C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe -m pytest -q tests/test_hh_phase3_adapters.py -k real_
# 2 passed, 23 deselected in 22.79s
# SCANFORGE_SLOW was scoped to that child PowerShell, not set persistently.

& C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe -m pytest -q tests
# 739 passed, 26 skipped in 191.00s
```

Logs: `focused-tests.log`, `slow-probes-final.log`, `full-suite-stable.log`.
The final full suite's before/after server-source fingerprints match:
`75df70bdb91be41aede877d0a2b4ed89e4d0df2a6d270622b9e8fa089105af19`.
Earlier runs exposed a concurrent missing consistency API and a provenance check
during live code edits; those attempts remain logged, not represented as passes.
The final run held implementation files stable and passed the entire current team
checkout. Python compilation of all assigned modules/scripts/tests also passed.

## Actual environment outcomes

### TRELLIS.2

`nvidia-smi` measured RTX 5080, **16,303 MiB**, compute capability **12.0**.
The [upstream requirement](https://github.com/microsoft/TRELLIS.2) is at least
24 GB. Result: **not run: needs >=24 GB VRAM**. No weights/dependencies were
installed and no smaller/offloaded variant was evaluated. Log: `evidence/probe-trellis.json`.
Even on a larger GPU, aligned partial-mesh completion needs a validated bridge;
image-to-3D generation alone cannot satisfy the observed-face guard.

### 2DGS

Six isolated build attempts from 22:08:24 to 22:38:40 Europe/Zurich, interleaved
with implementation/tests. Pinned 2DGS commit:
`f3e3b9fa67bbd1c75e05167ff37391d8dab2a678`; CUDA 12.8, PyTorch 2.7.1,
extensions compiled for sm_120. Fixed actual blockers: missing `<cfloat>` in
simple-knn; EGL/USB/mediapy dependencies; Open3D 0.20's metric-float TSDF bug.
The latter was reproduced independently with a constant one-metre plane and is
documented in [Open3D issue 7592](https://github.com/isl-org/Open3D/issues/7592).
The image alone is pinned to Open3D 0.19; host Open3D 0.20 is unchanged.

The probe tests imports, CUDA KNN, rasterizer forward/backward, and actual TSDF
plane extraction. Final probe: `../refine/evidence/probe-final.json`.

The complete API smoke used eight 96×96 analytic sphere views and 7,000 iterations.
It completed in approximately **462 seconds** wall time under concurrent workloads,
with **106,170,880 bytes peak PyTorch CUDA allocation**. It published an evaluated
**165,143-face** alternative: 26,187 observed, 101,747 weak, 37,209 inferred by the
existing evidence rules. These labels are support, not surface-accuracy guarantees.

Actual report:
`C:\Users\samue\ScanForgePhase3Smoke\refine-7\alternatives\refine\c16730f5657e4f9f\report.json`.
Log: `../refine/synthetic-smoke-7.log`. An earlier extraction diagnostic produced
159,297 triangles from a different trained run (`extraction-smoke-019.log`).
No result replaces a selected measured mesh. PGSR was not implemented/evaluated;
the requested 2DGS-and/or-PGSR option is fulfilled with 2DGS.

### MapAnything

Two image builds, 22:08:18–22:11:06 Europe/Zurich. The first exposed the conflict
between NumPy<2 and rerun-sdk's NumPy>=2 requirement; the isolated image uses NumPy 2.
CUDA/import probe passes on the actual RTX 5080. Source commit:
`3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9`; Apache checkpoint revision:
`00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a`; DINO source is pinned as well.

Container Xet/HTTP downloads stalled. Windows curl downloaded the 4,914,062,480-byte
checkpoint in about 14 seconds; its SHA-256 matches the pinned Hub LFS object.
Both config and checkpoint are verified again by the runner. Local weights are
used successfully, not substituted by random initialization.

Real two-view 518×518 inference succeeds, including intrinsics and optional depth.
The complete API smoke's model/inference portion took **126.98 seconds**, with
**7,905,989,120 bytes peak CUDA allocation** (7.36 GiB). Fixed-K PnP inlier ratios
were 0.9282 and 0.8345; those are learned internal consistency checks only.

Published PoseResult revision: **e5e709d7ce3e6d67**, under
`C:\Users\samue\ScanForgePhase3Smoke\mapanything-1\poses\mapanything`.
The full API smoke explicitly forced synthetic recovery instead of inventing a
baseline failure, returned two frames, left selection absent, and created no
calibrated export. Logs: `synthetic-e2e.log`, `smoke-mapanything-518.log`,
`evidence/probe-mapanything-final.json`. Low-resolution random-input attempts were rejected
by calibration consistency checks and remain recorded as failures.

### VGGT / MASt3R-SLAM

Both actual isolated probes return **not evaluated — environment blocked** because
their packages/checkpoints and native masked-input/trajectory bridges are not
installed/validated in the image. No inference/accuracy result is claimed.
Logs: `evidence/probe-vggt.json`, `evidence/probe-mast3r_slam.json`. Contract conversion and gating are
fast-tested; native execution remains future work.

## Installed things and removal

No host Python/venv or Ubuntu packages were changed, and no persistent services,
registry settings, schedules or permanent containers were created. WSL and Docker
were already running at the first probe.

New Docker images:

- `scanforge-refine:sm120`, final ID
  `sha256:a1138ae338d42d791d77a5862bb49f84adca7b1f65a830a5cbf1a336bccc5a5b`.
- `scanforge-feedforward:sm120`, final ID
  `sha256:c536532c122c1d391d6a76563536ef3eb1a362d98a65f083bcde0962bde7a638`.

Removal: `docker image rm scanforge-refine:sm120 scanforge-feedforward:sm120`.
Older task-only build-image IDs are preserved in the build logs. Remove only those
specific task images if reclaiming build cache; do not globally prune shared Docker
resources. The PyTorch base and BundleSDF image pre-existed and are not task-owned.
Complete final package inventories: `evidence/pip-freeze.txt`, `../refine/evidence/pip-freeze.txt`,
`../refine/evidence/dpkg-packages.txt`.

Task-owned disposable directories, removable by their exact absolute paths after
inspection:

- `C:\Users\samue\ScanForgePhase3Cache`: pinned weights/config, DINO source cache,
  synthetic diagnostic arrays, and retained partial failed downloads.
- `C:\Users\samue\ScanForgePhase3Smoke`: all synthetic jobs, trained Gaussians,
  candidate meshes, revisions and reports.

All launched task containers use `--rm`; timed-out/replaced smoke containers were
stopped by their exact names. Other builders' containers were not touched.

## Deviations and remaining limits

1. **Proposed §8 extension: `scale_source="static_merge"`.** It is emitted only in
   alternative outputs; the existing scale module/enum and docs were not edited.
   Scale-sheet uncertainty is inherited as spread, not relabelled E3 calibration.
   Without explicit static calibration, the alternative is a metre-gauge candidate
   with `consistency_only` validation and no calibrated real-size AR/default export.
2. Geometric completion intentionally handles convex planar manifold loops only;
   unsupported boundaries are rejected. General Poisson/learned remeshing is not
   passed off as preserved observed geometry.
3. 2DGS uses masked L1 and masked regularizers rather than stock unmasked SSIM;
   this is not a published-score reproduction. Calibrated recentering is explicit.
   Open3D 0.19 is required in this isolated TSDF path until the upstream regression
   is fixed. No host dependency upgrade/downgrade was made.
4. MapAnything needs conservative all-valid crops because its native interface
   lacks object masks, and fixed-K PnP because predicted ray intrinsics can differ
   from calibration. Crops can lose useful object support; rejected fits remain
   rejected. Learned output metre gauges still require §8 calibration.
5. Real-object accuracy/held-out acceptance was not evaluated: supplied smoke data
   is explicitly synthetic. No Phase 3 candidate is automatically accepted or used
   to fill measured evidence. Symmetric static registration is rejected; more
   real/partial-overlap data is needed to calibrate registration thresholds.
6. Static base fusion requires labelled static evidence; the legacy static pipeline
   may need an evidence sidecar before that optional path can run. Unlabelled
   Poisson faces are never silently treated as measured base geometry.
7. TRELLIS.2 is VRAM-blocked; VGGT/MASt3R native execution bridges and PGSR remain
   unevaluated as described above. No new HTTP routes/default backend selection
   were added outside this builder's authorized file scope.
