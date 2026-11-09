> Historical v1 engine guide. This engine is removed from v2. Use main to inspect the previous implementation; evidence files remain preserved.

# BundleSDF contender

The geometry-only GPU smoke passed on RTX 5080: real tracking/refinement,
metre SDF export and immutable pose publication. Read `BRINGUP.md` and
`evidence/smoke-result.json` for evidence and limitations: 61.54% held-out registration
on the easy smoke split fails the E1 coverage gate, and the fast full-turn clip
lost tracking. This remains an experimental contender, not a validated default.

## BundleSDF route (default for new handheld jobs)

Design: `docs/BUNDLESDF-ROUTE.md`; implementation log: `ROUTE-PROGRESS.md`. New handheld
jobs get `hh_route="bundlesdf"` (`SCANFORGE_HH_ROUTE=classic` switches the default back;
jobs without the field stay classic). Stages: `ingest -> masks -> review -> bundlesdf ->
orient -> export`.

* ingest (`adapter.select_route_frames`): every RGB frame with paired depth, one per depth
  sample, thinned uniformly to `hh_track_hard_cap` (1200); below `bundlesdf_min_fps` (10)
  the recording is refused.
* bundlesdf (`handheld/bundlesdf_stage.py`, `poses/bundlesdf_route.py`): `hh/track` +
  `labels_track/` + `hh/depth` as ONE upstream video (K scaled working -> tracking grid ->
  `max_side` 640). Upstream FAIL semantics (failed frames skipped, ids and logged reasons
  recorded); hard failures: first frame, worker traceback, timeout, <2 refined keyframes.
  Publishes `poses/bundlesdf/<rev>/geometry/textured_mesh.obj` + `material.mtl` +
  `material_0.png`. The video starts at the anchor (BundleSDF's frame 0): the first usable
  frame whose object has >= 0.7 x the median PHYSICAL size (area x depth^2) at <= 1.25 x the median
  distance, is not border-cut, is well exposed (frame and object-box luma >= 0.7 x median) and has
  depth on >= 50 % of the object; none qualifying fails the job with the reasons.
  Global refinement depth: temporal consistency filter (`scanforge_route.filter_refinement_depth`,
  route config `depth_consistency`, env `SCANFORGE_DEPTH_CONSISTENCY` JSON or `off`): keyframe depth
  that neighbouring frames (online poses) contradict, or that is unconfirmed on an edge, is dropped
  and excluded before the refinement; texturing keeps the full masks; report
  `scanforge_depth_filter.json`, rejected pixels `scanforge_depth_rejected.npz` (also used by the
  honest-surface clip). docs/BUNDLESDF-ROUTE.md "Depth consistency". Only globally refined keyframes are valid poses, other tracked frames keep
  provisional tracking poses (invalid). Selects component 0.
  Honest surface (`poses/surface_support.py`): the product geometry is
  `geometry/textured_mesh_supported.obj` — faces whose vertices lie farther than
  3 mm + 10 mm/m x depth from the OBJECT-labelled depth (5x5-eroded masks, refined poses) are
  removed, texture/MTL/UVs untouched; the unclipped `textured_mesh.obj` stays in the revision.
  `surface_support` (removed area/face fraction) is in the diagnostics and export report.
* export (`export.st_export_textured`): `model.glb` (texture embedded), `model_web.glb`,
  `model_obj.zip` (OBJ/MTL/PNG), `model.stl` (mm, Z-up), all from one transform. Scale
  `metric_depth` / `depth_metric` (not calibrated). No USDZ: the server has no USDZ writer.

Job option `bundlesdf_config` (defaults `poses.bundlesdf_route.ROUTE_DEFAULTS`):
`refine_steps` 2000, `n_train_image` 500, `n_rand`/`chunk`/`netchunk` None (= upstream
config.yml), `texture` true, `tex_res` 512, `max_side` 640, `timeout_s` 10800. The runner passes
them as `SCANFORGE_*` environment variables to `patch_route.py`'s hooks; values differing
from upstream are listed in the native result's `deviations`. The classic contender run
(`pose_backend=bundlesdf`) keeps its earlier values (FAIL raises, no texture, object-only rays,
64 images, 512 rays, 65536 chunks) through `runner.CLASSIC_ENV`.

Work dir: upstream runs with `--debug_level 2` (global refinement reuses the online SDF's
normalisation from `<frame>/nerf/config.yml`, written only at that level) but its out_folder
is container-local scratch (`runner.SCRATCH`, `/tmp/scanforge-route/<cid>`): at level 2
BundleTrack flushes one line per correspondence into per-pair files, ~4 s/frame on the `/job`
bind mount. After the run (also after a failure) the runner copies every top-level file and
`ob_in_cam/` to `output/<cid>/` and archives the complete upstream tree as
`output/<cid>/bundlesdf_debug.tar` (written as `.part`, then renamed; an archive failure is
logged and does not invalidate the result; after an upstream failure the export is best effort
and never replaces upstream's error). `SCANFORGE_SCRATCH` must be a shell-safe absolute path
outside `/job`. A killed container (timeout/cancel) loses the scratch tree. The container layer
needs room for the tree: ~1 GB at 900 frames (mem900: 63.7k files, 978 MiB), plus the archive
on the host.

Watchdogs (`runner.run_checked`, bind-mounted, no rebuild): a child of upstream that stays a
zombie for 30 s stops the run with `SCANFORGE_WORKER_DIED` (host: `route.WorkerDied`); no output
from upstream for `SCANFORGE_STALL_TIMEOUT_S` (route option `stall_timeout_s`, default 1200,
None = off) stops it with `SCANFORGE_STALLED` (host: `route.RouteStalled`, retried with lighter
settings like a dead worker). Cancel, timeout or any failure removes the named container
(`docker rm -f`).

Test-only faults (off unless set; the host passes them only from the route option
`test_faults`, never from its own environment): `SCANFORGE_TEST_KILL_WORKER_AFTER_S=<s>`
SIGKILLs upstream's largest child after s seconds, `SCANFORGE_TEST_STALL_AFTER_S=<s>` SIGSTOPs
upstream's process group. `fault_check.py <job_dir>` (GPU + Docker, run by hand on a small job,
never next to another GPU job) runs the fast preset (`route.fast_route_config`: refine_steps
150, n_train_image 32, tex_res 256, 1 attempt; a smoke setting, not a quality one) with each
fault and checks the exception, the time bound and that no container is left.

Patches: `patch_occ.py` -> `patch_continual.py` -> `patch_route.py` (final Docker layer, copies
`scanforge_route.py`). The probe checks all three patcher hashes; rebuild after changing any.

GPU verification (detached; never polled from an agent), from `server/`:

```text
python scripts/bundlesdf/verify_route.py --root %TEMP%/scanforge-route-verify
```

Cases `scene3,fastturn,mem300,mem900` (add `debug`, `failskip`, `orbit`, `fastturn_hd`),
`--refine-steps/--n-train-image/--n-rand/--chunk/--netchunk` override the config. Writes
`summary.json` (per-phase sampled board memory, refined/tracking held-out pose errors vs GT,
coverage, texture checks) after each case; reruns skip finished cases (`--force` reruns).
Memory phases come from the route patch's flushed `SCANFORGE_PHASE <name>` markers, printed
before each phase's setup; the sampler reads only the run.log of the attempt it started with.
Pose errors align by the calibration rotations (centre-Umeyama under `*_umeyama`);
`scale_free` is the free similarity scale (size bias check).

Official source: https://github.com/NVlabs/BundleSDF, pinned to
`ffa67d425240b5b76d2e387a7dd3d3735a7cf1a1`. Research/non-commercial upstream
licensing applies, including its bundled dependencies and model weights.

## API for the poses runner

```python
from scanforge_server.handheld.poses.bundlesdf import (
    run_bundlesdf, probe_environment, EnvironmentBlocked,
)

cfg = {"runtime": "docker", "image": "scanforge-bundlesdf:sm120",
       "max_side": 640, "max_gap_s": .5,
       "timeout_s": 7200, "probe_timeout_s": 120}
probe = probe_environment(cfg)  # {ok: bool, status: str, environment?: dict}
if probe["ok"]:
    result = run_bundlesdf(job_dir, cfg)  # published PoseResult v1.1
```

Errors are explicit: `EnvironmentBlocked` contains
`not evaluated — environment blocked: <reason>`; input failures raise
`ValueError`; native runtime failures raise `RuntimeError` with the run log path.
No automatic fallback labels a failed contender as successful.
The Linux runner terminates the upstream process group on a Python worker
traceback; otherwise upstream can wait indefinitely for a dead SDF worker.

Optional WSL config: `runtime="wsl"`, `distro="Ubuntu"`, absolute Linux
`python="/home/samue/scanforge-bundlesdf/env/bin/python"`,
`upstream="/home/samue/scanforge-bundlesdf/BundleSDF"`. WSL must contain the
same pinned sources, applied patch, compiled extensions and weights. This task's
setup uses Docker; it does not provision or modify the WSL system environment.
Paths are translated with `wslpath`; subprocesses use argument vectors. Native
upstream shell operations require a work path without spaces; Docker handles
Windows job paths containing spaces by mounting them at `/job`.

The stage owner calls this API from `st_poses(ctx)`, records its config and declares
the published immutable outputs through `ctx.provenance`. `run_bundlesdf` carries
`@tracked` dependency metadata for reuse, but is a **job_dir/cfg API**, not a
Context stage. It writes `write_revision` provenance itself; it does not create
`stages/poses.done` or change `poses/selected.json`.

Inputs:

* `hh/frames.json`, `hh/camera.json`, `images/f_<id>.jpg`, registered z-depth NPZ
  with `depth`, `valid`, `K` in `hh/depth/`.
* `hh/masks/current.json` pointing at an immutable revision containing
  `report.json`, `labels/`, optional `events.jsonl`. No legacy-mask fallback.
* Report frames have `id`, `identity_status`, `tracklet_id`; the only accepted
  identity is `tracking`, with no review exclusion. The shared
  `masks.reconstruction_usable` gate is used (or its planned `labels` alias when
  present). Missing identity fails closed.

Outputs:

* `hh/bundlesdf_work/run-*/input/<component>/`: `rgb/`, `depth/` (uint16 mm,
  invalid zero), `masks/` (OBJECT), `occluders/` (OCCLUDER only), `unavailable/`
  (OCCLUDER or UNCERTAIN or invalid depth), `cam_K.txt`; input manifest/hashes.
* The corresponding `output/` and `run.log` retain native debugging material.
* `poses/bundlesdf/<revision>/poses.json`, metre PLY geometry per component,
  native result JSON and revision manifest. Publication detects changed inputs.
  The contract maintains `current.json`, compatibility output, and retention.

Both camera and label transforms use pixel-centre conventions. Depth sampling
uses the depth NPZ's K to map to the common working camera with nearest-neighbour
sampling. Values beyond uint16 mm range fail, never wrap or clamp silently.
The adapter does not repeat pairing, registration, timing-uncertainty validation,
or calibration; those belong to ingest/scale and their recorded decisions.

## Pose validity and scale

Each unbroken identity/temporal run is an independent BundleSDF process and gauge.
Declared regrip/setdown/exit/occlusion events, tracklet changes, excluded identity
or missing-depth frames, and large temporal gaps split runs. This adapter does
not implement geometric joins; connectable regrips can therefore fail the E1
single-component gate. Tracking failure aborts instead of silently joining across
it. Frames inside declared transition intervals are excluded until a geometric
verifier exists; runs on opposite sides remain separate. Missing event detection
remains an upstream limitation.

Global refinement exports the actual optimized keyframe poses alongside its
real-world mesh. Only these frames are valid. Upstream `ob_in_cam/` files may be
stale after optimization and are deliberately not mixed with a refined surface.
Unrefined frames remain in the result with an explicit invalid reason. Geometry
is normalized to metres via the contract's gauge conversion. Optional upstream
texture generation is disabled: the contract publishes a PLY surface, and the
upstream texture path uses Trimesh APIs removed in the installed version.

Backend `units="m"`, `scale_status="metric"` means a depth-derived metre gauge.
Per-component diagnostics retain `export_scale_status="unscaled"` and
`validation_status="none"`. E0/E3 calibration must be established by the scale
stage before automatic calibrated metric export, per plan §8.

## Occlusion patch and verification

`patch_occ.py` and `patch_continual.py` embed the exact expected upstream snippets, refuse drift,
validates all hunks before writing, and is idempotent. `occ_mask.patch` is its
reviewable unified diff against the pinned upstream commit; `scanforge_occ.py`
must also be copied next to `run_custom.py` (the patch script does this).
Apply `patch_occ.py` first, then `patch_continual.py`. The latter repairs an
upstream continual-update bug: clearing the old mask-history list must not discard
the current update's occlusion masks. Both scripts and their resulting files are
checked by the environment probe. `occ_mask.patch` includes both changes.
The second script also selects geometry-only global export (`get_texture=False`).

The patch passes explicit masks to tracking, replaces the **second** upstream
`occ_mask=None` in the online keyframe/SDF queue, and loads masks in global
refinement (reader and saved-frame branches). The SDF ray selector also excludes
all non-object pixels after upstream's mask dilation. Unknown/invalid regions
cannot become free-space evidence. Missing masks fail closed. CPU tests execute
these transport fragments with instrumented consumers; this is not GPU validation.

## Reproduce and remove

From this project, run `server/scripts/bundlesdf/setup.ps1`. The container has
CUDA 12.8/Torch cu128 and builds Kaolin, PyTorch3D, nvdiffrast, BundleSDF's mycuda,
and BundleTrack for sm_120. It does not invoke upstream `build.sh`, which resets
the architecture list and hardcodes another Python path. Full source commits and
the base image digest are pinned; the candidate's remaining Python/system
dependencies are not yet a validated lock. A successful bring-up must additionally
archive `pip freeze`, image digest, extension build details and model SHA256.
The observed package inventories are `evidence/pip-freeze.txt` and `evidence/dpkg-packages.txt`;
`evidence/environment-probe.json` records the tested image ID, CUDA stack, native binary
hashes and model SHA256. Transitive apt/pip downloads are recorded, but are not
locked to a historical package mirror for future from-scratch builds.

The setup also builds CUDA-enabled OpenCV 4.11 from pinned official sources.
`patch_build.py` adapts upstream's PCL cloud pointers to the system PCL 1.12
`std::shared_ptr` ABI and uses pip pybind11 2.13.6 headers for Python 3.11.

The Dockerfile fetches the LoFTR checkpoint from the folder linked by the official
BundleSDF README. No XMem weights are needed (`use_segmenter=0`). The probe checks
the checkpoint hash, applied patch hashes, CUDA kernels, and extension imports.
Memory defaults are 640-pixel images, 512-ray batches, 65536 network chunks and
at most 64 refinement keyframes. These limits are **not** proof of a 16-GB pass.

Remove the task image with `docker image rm scanforge-bundlesdf:sm120`; remove the
downloaded base image by its pinned tag if unused elsewhere. BuildKit cache is
shared, so do not blindly prune another task's cache. Inspect `docker buildx du`
and use targeted cache IDs if removing this task's build cache. Native run folders
are inside the job; preserve published pose revisions and any logs still needed.

## Tests

From `server/`, using `C:/Users/samue/ScanForgeServer/venv/Scripts/python.exe`:

```text
python -m pytest -q tests/test_hh_bundlesdf.py
python -m pytest -q tests
```

Opt-in: set `SCANFORGE_SLOW=1`, `SCANFORGE_BUNDLESDF_JOB` to an ingested synthetic
job with a current oracle-mask revision, and optionally
`SCANFORGE_BUNDLESDF_CONFIG` to a JSON config. The slow test probes the real
environment, skips with its exact blocked reason when unavailable, otherwise
runs real tracking + reconstruction + refinement. Evaluate resulting poses with
`poses.metrics.pose_errors` against the scene's `gt/poses.json`; no fixture or
CPU-generated poses are presented as BundleSDF results.

Create a small real encoded/decoded bundle with oracle masks using
`python scripts/bundlesdf/synthetic_smoke.py --root <fresh-folder>`. Options
`--scenario same_depth_distractor --scan-seconds 3 --fps 10` select a 65-degree
motion with a separate distractor; the default turntable scenario performs a
full turn. Add `--run` to run and evaluate against the generator's GT split.
`evidence/smoke-evaluation-split.json` records the separate, predeclared keyframe split
used for the environment-only smoke experiment; it does not establish E1 gates.
