> Historical v1 engine guide. This engine is removed from v2. Use main to inspect the previous implementation; evidence files remain preserved.

# Phase 3 fixed-pose surface refinement

This is an on-demand alternative, not a default handheld stage. The Python API is
`handheld.refine.prepare_input(job, destination, validation=...)` and
`run_refinement(job, cfg=None, validation=None)`. It never selects/replaces the
measured mesh. Results and failed-run reports live under `alternatives/refine/<run>`.

From `server`, using the server venv Python:

```powershell
python -m scanforge_server.handheld.refine --probe
python -m scanforge_server.handheld.refine JOB --validation VALIDATION.json
python -m scanforge_server.handheld.refine JOB --prepare JOB/refine_input --validation VALIDATION.json
```

Validation must explicitly bind the selected immutable pose revision and component:

```json
{"status":"validated","pose_revision":"0123456789abcdef","component":0,"checks":{"reprojection":"reviewed and passed"}}
```

This is an attestation from a caller/reviewer, not an automated accuracy certificate.
The API can also read `poses/validation.json`. Missing/stale validation is rejected.
Seed mesh evidence must match that revision, component and exact mesh hash.

Inputs contain COLMAP TXT cameras/images, unchanged originals, surface-validity
masks, and measured seed vertices in a separate `sparse/0/points3D.ply`. The adapter
does **not** invent SfM feature tracks for mesh vertices. Off-centre principal
points are geometrically recentered; images use lossless PNG, masks exclude any
interpolation footprint touching invalid pixels, and the calibrated image transform
is recorded. Camera extrinsics never change. Original RGB files remain intact.

The 2DGS bridge optimizes only Gaussian parameters, using surface-valid L1 losses
plus masked distortion/normal regularization. SSIM is omitted because its windows
would otherwise read excluded pixels. This is an adaptation, not reproduction of
published 2DGS benchmark numbers. Masks also gate TSDF integration. The resulting
surface is evaluated through `evidence.evaluate_faces` and receives fresh labels.
Unsupported faces do not become observed just because a neural surface looks smooth.
No real-scan accuracy claim is made by environment or synthetic execution tests.

## Isolated environment

`setup.ps1` builds `scanforge-refine:sm120` from a digest-pinned PyTorch 2.7.1 /
CUDA 12.8 development image. 2DGS and rasterizer/knn source commits are pinned.
All extensions compile for `TORCH_CUDA_ARCH_LIST=12.0`. No host venv or Ubuntu
packages are changed. Runtime source is mounted read-only from this directory;
reports record its SHA-256 and the actual Docker image ID.

Bring-up found and fixed missing `<cfloat>` in simple-knn, missing EGL/USB/mediapy
dependencies, and an Open3D 0.20 metric-depth TSDF regression. `tsdf_probe.py`
reproduces the empty volume independently of learned geometry. The isolated image
pins Open3D 0.19; see [upstream issue 7592](https://github.com/isl-org/Open3D/issues/7592).
The host Open3D installation is unchanged. The probe exercises CUDA KNN,
rasterization forward/backward, imports, and an actual CPU TSDF plane reconstruction.

Build attempts, probes and synthetic logs are retained here. `synthetic_smoke.py`
constructs an analytic textured sphere and reference cameras, then invokes the
real adapter; it does not substitute a mesh for a failed neural extraction.
`--resume-iteration` on the isolated runner permits extraction diagnostics from
already trained Gaussians. PGSR is not implemented/evaluated; this task uses 2DGS.

## Removal

`docker image rm scanforge-refine:sm120` removes the task image. Older task-image
config IDs are recorded in `build-attempt-*.log`; remove only those specific images
if cleaning failed builds. Do not prune shared Docker images/caches globally.
`evidence/pip-freeze.txt` and `evidence/dpkg-packages.txt` list the complete final image environment.
The pre-existing PyTorch base and BundleSDF image are shared and must be retained.
Synthetic work is isolated at `C:\Users\samue\ScanForgePhase3Smoke`; it can be
removed by its exact absolute path after inspection. No services were installed.
