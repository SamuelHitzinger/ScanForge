> Historical v1 engine guide. This engine is removed from v2. Use main to inspect the previous implementation; evidence files remain preserved.

# BundleSDF bring-up record — 2026-10-28

Start approximately 21:12 Europe/Zurich (UTC+1), completed about 23:04: roughly
1 hour 52 minutes including build/debug iterations and real GPU runs.

## Final outcome

**Environment bring-up succeeded on the geometry-only smoke run. The contender
does not pass E1 coverage and is not validated for real captures.**

Run 5 passed the real opt-in pytest: **1 passed, 16 deselected in 1079.23 s
(17:59)**. It completed tracking, online SDF updates, 2,001 global-refinement
steps, mesh export, PoseResult validation and immutable publication through
`run_bundlesdf`. Test config: `timeout_s=1800`, `probe_timeout_s=180`, default
Docker runtime/image, no other overrides. Other builders shared the GPU.

* Published revision: `17c41adfb1a190ca`, component 0, 10 valid refined frames
  out of 35 total frames (20 pose-selected input frames).
* SDF PLY: **33,735 vertices, 67,516 faces**, units metres. The backend's metric
  gauge remains **uncalibrated for export** (`export_scale_status=unscaled`).
* Predeclared smoke split: 2 of 7 calibration frames available; rotation-based
  rigid alignment (calibration centres collinear), **no fitted scale**.
  **8/13 held-out frames registered (61.54%)**. On those eight: rotation median
  **0.846275 degrees**, p90 **1.352984 degrees**; translation median
  **2.358923 mm**, p90 **2.491561 mm**. Full rows/tails are in `evidence/smoke-result.json`.
* Generator's original split: **not evaluated — no calibration frame is
  registered in the component**. The smoke split was recorded before either
  geometry-export run; it is not a replacement E1 result.
  Its calibration IDs `[5, 7, 9, 11, 13]` were all excluded by ingest's pose-frame
  selection (`not_pose_keyframe`). The experiment/frame-budget owners should
  ensure frozen calibration frames are selected before claiming the original
  E1 split's metrics; this builder did not alter another owner's frame selection.
* Sampled maximum total board memory: **15,643 MiB / 16,303 MiB**, 1,023 samples
  at approximately one-second intervals. Includes desktop/other builders; this
  is not an isolated process peak or an instantaneous high-water measurement.
  Run completed on the actual 16-GB card without OOM.

Artifacts are at
`%TEMP%\scanforge-bundlesdf-scene-3\job\poses\bundlesdf\17c41adfb1a190ca\`
(`poses.json`, `geometry/component_0.ply`, revision manifest/native result).
`evidence/synthetic-run-5-memory.csv`, `evidence/environment-probe.json` and
`evidence/smoke-result.json` are frozen tracked snapshots. Original local run logs
`synthetic-run-5.log` and `slow-test-run-5.log` are untracked and remain outside `evidence/`.
`smoke-pose-revision/` is a byte-verified copy of the published revision and PLY;
`evidence/smoke-gt-poses.json` / `evidence/smoke-gt-meta.json` preserve the associated ground truth.
The split/scene use clean synthetic depth and oracle identity/object/occluder
masks; identity segmentation accuracy, noisy depth, surface accuracy, E0/E3
calibration and the full E1 challenge suite are not claimed.

## Execution log

1. Windows driver 617.14 exposes RTX 5080, 16303 MiB. WSL Ubuntu starts and
   `/usr/lib/wsl/lib/nvidia-smi` sees the same GPU. Existing WSL CUDA toolkit is
   12.8.93; only base conda existed and system Python had no Torch. No WSL package
   or Windows Python environment was modified.
2. Started the existing Docker Desktop application. Pulled official
   `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel`, digest
   `sha256:3d614dfd422b7e43647491cbf07d6acc516c032fc49c594a94afdebd52552fb9`.
   A real `docker run --rm --gpus all` tensor kernel returned Torch
   `2.7.1+cu128`, CUDA `12.8`, capability `(12,0)`, RTX 5080 and squared-arange
   checksum `1240`. This verifies GPU execution, not BundleSDF reconstruction.
3. Downloaded official NVlabs/BundleSDF at
   `ffa67d425240b5b76d2e387a7dd3d3735a7cf1a1`. Applied the exact occlusion
   patch to its real files; a second application produced identical file hashes.
4. Build attempt 1: native/Python dependencies installed inside Docker layers;
   Kaolin metadata failed because Cython was missing. Added Cython 0.29.37.
5. Build attempt 2: Kaolin 0.18.0, PyTorch3D 0.7.9, nvdiffrast 0.4.0,
   BundleSDF `common` and `gridencoder` built with `TORCH_CUDA_ARCH_LIST=12.0`.
   BundleTrack's CUDA library built, but its C++ library failed:
   `opencv2/cudaimgproc.hpp` / `cudafeatures2d.hpp` missing;
   system pybind11 used incomplete `PyFrameObject` on Python 3.11;
   PCL 1.12 expects std pointers instead of upstream Boost cloud pointers.
6. Added pinned CUDA OpenCV 4.11 build, pip pybind11 2.13.6 selection, and a
   narrow PCL cloud-pointer compatibility patch. Attempt 3 diagnosed missing
   explicit `cudev` in the OpenCV module whitelist; added it for attempt 4.
7. Attempt 4 built CUDA OpenCV (about 10 minutes), then exposed BundleTrack's
   additional `highgui` and `rgbd` headers. Attempt 5 added those modules (another
   roughly 10-minute OpenCV build) and exposed a missing PCL geometry include.
   Attempt 6 added `<pcl/common/geometry.h>` and completed the full native build.
   The official LoFTR weights downloaded successfully (46.3 MB).
8. Attempt 7 added pandas 2.2.3, an unconditional upstream import. The initial
   probe also exposed a native shutdown abort when importing the same extension
   as both `common` and `mycuda.common`. A minimal duplicate-import reproduction
   aborted; using only upstream's package-qualified import exited normally.
   Corrected the probe. Real Torch, Kaolin Morton, PyTorch3D KNN and nvdiffrast
   raster kernels, all extension imports, and the real entrypoint import passed.
9. Synthetic run 1 completed 2,001 global-refinement steps on a tiny first
   component, then failed at mesh extraction: Kaolin `unbatched_query` reported
   CUDA illegal memory access. No result was published. A harness bug had omitted
   identity records for non-keyframes, splitting the clip into 16 components.
   Fixed the oracle report to include every frame; a regression test failed
   before the correction and passes with one component afterward. The initial
   mesh-extraction failure remains a known sparse-component limitation; it is
   not evidence of a successful reconstruction.
10. Synthetic run 2 used the corrected single-component input. It completed the
    first online SDF training, then its worker crashed at the next update:
    `IndexError: index 5 is out of bounds for axis 0 with size 5` in
    `make_frame_rays`. Source inspection found an upstream bug: the continual
    branch clears `occ_masks_all`, then tests that cleared history and replaces
    the current update's valid masks with None. Added `patch_continual.py` and a
    CPU regression exercising first/later and non-continual mask selection.
    Stopped only this task's verified, hung container; preserved its log.
11. Attempt 8 applies the continual-mask fix in a final image layer, reusing all
    compiled extensions. A third real run is evaluated through the opt-in slow
    pytest against the corrected job, with a 1,200-second native timeout.
12. Run 3 completed online training at frames 12 and 14, confirming that the
    repaired continual branch consumes later masks. Tracking then rejected frame
    16 (`trans_diff ... 0.0213367 too big, FAIL`). The adapter aborted instead of
    joining across the failure; the slow test correctly failed (255.72 seconds).
    Added a process-group guard after observing upstream's dead-worker hang;
    tested with a deliberate worker-traceback fixture on Windows and in Linux.
13. Run 4 uses a separate `same_depth_distractor` scene: the same 35-frame/no-noise
    format, but 65 degrees of object motion instead of the fast full turn. It is
    an environment smoke test, not a replacement E1 result. Before running it,
    recorded `evidence/smoke-evaluation-split.json`: every third selected pose frame is
    calibration, all other selected pose frames are held out. The generator's
    original split is also retained in the scene's `gt/meta.json`.
14. Run 4 finished tracking, online updates, and all 2,001 global-refinement
    steps. Marching cubes produced 33,793 vertices / 67,506 faces. The optional
    texture step then failed because current Trimesh no longer has
    `remove_duplicate_faces`. No pose revision was published. The real slow test
    failed after 857.26 seconds; `synthetic-run-4.log` preserves the exception.
    This run was contended by other builders' GPU work.
15. Disabled upstream texture generation for the geometry-only pose contract;
    the optimized SDF surface still passes through the unchanged real-world
    gauge conversion and export. Attempt 9's exact-snippet guard rejected an
    indentation mismatch before writing. Corrected the expected snippet;
    attempt 10 built successfully. Run 5 repeats the real slow test with the
    same predeclared split and input job, using a 1,800-second native timeout.
    It passed; the measured results are recorded above. No further full training
    runs were started after this outcome.

The final candidate image is
`sha256:cd416fc9bc2cc6816bd89f7f8b7c54c6e29052ba01a07cf4b383f651f88f763e`.
Its source-built stack is Torch 2.7.1+cu128 / CUDA 12.8, Kaolin 0.18.0,
PyTorch3D 0.7.9, nvdiffrast 0.4.0, CUDA OpenCV 4.11 and BundleTrack/mycuda
built for sm_120. `evidence/environment-probe.json` preserves native binary hashes and
the successful kernel/import/patch verification. This local immutable image ID
pins the tested environment; future network builds can receive newer transitive
packages because apt/pip repositories are not frozen mirrors.

Full command/compiler/download logs are `build-attempt-*.log` in this directory.
Build commands are `docker build --progress plain -t scanforge-bundlesdf:sm120
server/scripts/bundlesdf` from the project root. Each retry reuses successful
layers and preserves the prior failure log.

## Input and contract verification

Final CPU checks (Windows server venv, run from `server/`):

* `C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe -m pytest -q tests/test_hh_bundlesdf.py`:
  **16 passed, 1 skipped** (3.88 s). The skipped test is the opt-in real GPU run.
* `C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe -m pytest -q tests`:
  **736 passed, 26 skipped** (190.12 s), preserved in `tests-full.log`.
* Real slow test: set `SCANFORGE_SLOW=1`, `SCANFORGE_BUNDLESDF_JOB` to the
  scene-3 job above, `SCANFORGE_BUNDLESDF_CONFIG={"timeout_s":1800,"probe_timeout_s":180}`;
  run the same venv Python with `-m pytest -q tests/test_hh_bundlesdf.py -k real_environment`:
  **1 passed, 16 deselected** (1079.23 s).
* Linux process-group watchdog fixture: passed, preserving the actual exception
  cause in the log. Its first Linux check revealed TextIO prefetch losing the
  final error line; draining the same buffered stream fixed it.
* `git apply --reverse --check occ_mask.patch` against the real patched pinned
  checkout: passed. Reapplying both exact-snippet scripts preserved file and
  patch-manifest hashes. The unified patch is stored with LF line endings.

Earlier concurrent full-suite attempts had provenance-validity failures while
Python sources were still being edited. The provenance digest intentionally
includes the whole handheld Python tree. Those cases passed separately, and the
final complete run above passed after this builder stopped editing code.

CPU tests cover registered depth to uint16 mm (invalid zero), nearest sampling
using K, aligned object/occluder/unavailable masks, current revision selection,
identity/transition splits, native mm pose and geometry conversion into metres,
contract/COLMAP reprojection, immutable publication and stale-input rejection.
Instrumented upstream fragments show that exclusions reach tracking, online SDF
and global SDF. Missing exclusion files fail closed; non-object rays cannot
become free-space supervision through mask dilation.

A real synthetic scene was created at
`C:\Users\samue\AppData\Local\Temp\scanforge-bundlesdf-scene`: 35 frames,
640x480 RGB, 160x120 depth, no depth noise, dev split. It was encoded as a real
bundle and decoded through ingest into `job/`, with a current immutable oracle
mask revision. This is input preparation, not a BundleSDF pose result.

## External state and removal

Everything installed/downloaded for this task is isolated:

* Docker base image above, task image `scanforge-bundlesdf:sm120` (12.62 GB image
  content), prior task image layers, and associated
  BuildKit layers containing apt dependencies, Python packages and the pinned
  source builds. Dockerfile lists direct dependencies; logs list downloaded
  packages and versions. `evidence/pip-freeze.txt` / `evidence/dpkg-packages.txt` inventory the final
  image, including base-image packages; source commits are pinned in Dockerfile.
  LoFTR `outdoor_ds.ckpt` is inside the image only, SHA256
  `21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec`.
  No packages installed into Windows or WSL system Python.
* Official source clone and applied patch at
  `C:\Users\samue\AppData\Local\Temp\scanforge-bundlesdf-source`.
* Synthetic scene/jobs at `%TEMP%\scanforge-bundlesdf-scene`,
  `%TEMP%\scanforge-bundlesdf-scene-2`, `%TEMP%\scanforge-bundlesdf-scene-3`.
* Task build/probe/smoke/test logs, memory CSVs and a sampler stop sentinel at
  `%TEMP%\scanforge-bundlesdf-*` (files only; preserve unrelated temp contents).
* Pytest's normal temporary fixtures beneath `%TEMP%\pytest-of-samue`.

Removal: remove the task image with `docker image rm scanforge-bundlesdf:sm120`;
remove the base tag if no other task uses it. Use `docker buildx du --verbose`
to identify this task's cache records and target those IDs when pruning; do not
globally prune shared cache. The explicitly named temporary directories and
the task log files can be removed with PowerShell `Remove-Item -LiteralPath`
after checking their resolved absolute paths. Leave unrelated pytest fixtures,
Docker images and WSL environments alone. Docker Desktop/Ubuntu were started;
they can be quit/terminated normally once no other task needs them.

Prior task image IDs (remove individually with `docker image rm <id>` only once
no running task uses them; no force needed):

* `sha256:9fecca66a720864cbf5702ee507473d973fc1bc7622785801ebf4da3ba028b44`
* `sha256:9a9a06f1626b48a899cfe4ddccb4f5807876daa4b1700e2196c6492909083bcb`
* `sha256:67fb15bd4b19db90bb5b735d2e2e231c0a5166c20c1f4021f0937f809375c180`

## Deviations and remaining validation

* No docs/ edits, git commits, pushes or repository state changes. Only assigned
  files were edited. This file records deviations for the parent to incorporate.
* The shared `reconstruction_usable` API landed in `masks.py`, whereas the plan
  names `labels.py`. The adapter now imports the shared masks gate (or the planned
  labels alias if present), including review exclusions. No duplicated local
  compatibility predicate remains. A regression checks that a review-excluded
  frame cannot pass solely because appearance still says tracking.
* No geometric transition verifier/joins: declared transition intervals abstain,
  and separate runs get separate components. This can fail E1's connectable
  regrip coverage gate and is not claimed as a passing contender.
* Only refined keyframes are valid; stale tracking-pose files are not combined
  with globally refined geometry. Frame coverage can consequently be lower.
* The experiment uses its own Python 3.11/Torch 2.7.1 cu128 container, independent
  of the Windows server's Python 3.12/Torch versions.
* Backend metric coordinates do not certify export calibration. Components
  explicitly retain unscaled export status until the scale stage establishes
  the calibration required by plan §8.
* The fast full-turn scene failed tracking at frame 16. The easy smoke's 61.54%
  held-out coverage is below E1's 90% gate. No passing E1 contender claim.
* Sparse/poorly normalized components can still fail native mesh extraction
  (run 1's Kaolin CUDA illegal-memory-access failure). Failures publish no pose
  revision; Python worker failures terminate promptly, and a native timeout
  bounds otherwise hung runs. This limitation needs investigation before wider use.
* Texture export is disabled because the pose contract needs a surface only;
  upstream's optional texture path is incompatible with the installed Trimesh API.
* All task-owned run containers and memory samplers have finished. Docker Desktop
  and Ubuntu remain running for other builders; they were not stopped globally.

> The smoke pose revision (poses + 67k-face mesh) was moved out of the repo to
> `%USERPROFILE%\ScanForgeServer\dataxperimentsundlesdf-smoke-pose-revision-20261028`.
