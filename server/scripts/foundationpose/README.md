> Historical v1 engine guide. This engine is removed from v2. Use main to inspect the previous implementation; evidence files remain preserved.

# Phase 2 component joins and FoundationPose

This implementation creates reviewable join associations. It never connects
Phase 1 grip boundaries implicitly, changes the user's selection, overwrites a
pose revision, or treats absent evidence as a successful check.

## APIs

From the server Python environment:

```python
from scanforge_server.handheld.poses.join import join_components, join_recordings
from scanforge_server.handheld.poses.contract import revision_path

candidate = join_components(job_dir, pose_result,
    pairs=[(1, 0)],  # optional; (from B, to A)
    config={"foundationpose": True})
path = revision_path(job_dir / "poses", "joined", candidate.revision)

candidate = join_recordings(job_a, job_b,
    pose_revision_a=None, pose_revision_b=None, config={"foundationpose": True})
```

Revision arguments accept a published PoseResult, immutable poses.json path,
unique revision hash, or None (resolve the pinned user selection). An unpublished
PoseResult is rejected. Join results use the existing v1.1 schema:
`{from, to, T, method, checks, accepted}`. `T` maps B points into A's gauge.
Every rejection retains reasons. If no transform exists, schema-required T is
identity with method `none` and accepted=false; it is not a measured identity.

```powershell
cd C:\Users\samue\ScanForge\server
& C:\Users\samue\ScanForgeServer\venv\Scripts\python.exe -m scanforge_server.handheld.poses.join C:\path\job
& C:\Users\samue\ScanForgeServer\venv\Scripts\python.exe -m scanforge_server.handheld.poses.join C:\path\jobA --with C:\path\jobB
```

Optional flags: `--revision`, `--other-revision`, `--config options.json`,
`--no-foundationpose`. JSON stdout gives the new path, revision and decisions.
A completed evaluation with rejected joins exits 0; an input error exits 2.

## Runner integration (owner action; runner.py was not edited)

The existing runner validates config keys, so it cannot accept `join` yet.
Its owner should consume these options before existing backend validation:

```python
options = dict(config or {})
join_enabled = options.pop("join", False)
join_options = options.pop("join_options", {})
# Existing run_poses body uses options and publishes its base result.
if join_enabled:
    from .join import join_components
    candidate = join_components(job_dir, result, config=join_options)
    # Expose candidate.revision for review; keep result and selected.json pinned.
```

In `st_poses`, declare the `poses/joined/<candidate.revision>` directory as an
output. Include join config, depth, selected immutable masks, and FoundationPose
environment/model identifiers in stage provenance. Join publications themselves
hash evidence files (including absent files), record source revisions and model
versions, and abort if evidence changes during registration. They use the source
pose's immutable mask revision when its provenance identifies one.

## Candidate generation and safety checks

* Open3D FPFH on independently normalized gauges, scale-aware RANSAC without a
  rigid edge-length constraint, then similarity ICP. Multiple PCA starts expose
  competing geometric solutions. The reverse registration is independent.
* Provisional depth scales provide initial scale ratios. Where the pose backend
  has no usable scale estimate, the existing depth-to-model scale fitter runs
  internally. This estimate does not change export calibration or source poses.
* FoundationPose registers A's mesh against each of B's views independently.
  Sparse COLMAP points can use the existing supported TSDF instead: ray hits are
  triangulated only across short edges, without completing unknown surfaces.
  Metric native poses are converted into B-to-A similarities, and disagreement
  between frames vetoes that candidate.
* Required final checks: bidirectional inlier ratio, residual against configured
  uncertainty, forward/reverse cycle error, positive free-space contradictions
  through CoarseModel, competing low-cost symmetry solutions, and reprojection
  into trusted target masks with agreeing depth in both components. Image checks
  z-buffer candidates and exclude occluder, uncertain, invalid and hidden pixels.
* Missing usable scale, distinct views, or image/free-space evidence rejects the
  join. FoundationPose errors only disable its proposal; geometry still runs.

The defaults are development thresholds, not frozen E1 acceptance gates. The
registrar's finite multistart search detects encountered ambiguity; it cannot
prove absence of every possible symmetry. No appearance-descriptor/texture
identity claim is made by the mask/depth cross-validation.

## Separate recordings and dense/export limitations

`join_recordings` copies foreign geometry under `external/<revision>/` in the new
revision in job A. Foreign component IDs are remapped and source job/revision/
component references are retained. Foreign components have zero **local** frames.
Their images and frame IDs are not silently attached to A's camera calibration.

No merged component is published in this implementation (merging was optional).
All accepted associations retain the original gauges and explicit transforms.
Dense/export must either consume the joins with their referenced recordings or
perform a separate image/calibration import and gauge change. Existing dense
consumers do not yet do that. Selecting a foreign association alone is not a
dense-ready combined recording.

## Isolated environment

The image extends the other builder's `scanforge-bundlesdf:sm120`, using its
PyTorch 2.7.1 / CUDA 12.8 / sm_120 native dependency builds. No host packages or
WSL venvs were installed. Docker was already running when work began.

```powershell
docker build --progress=plain -t scanforge-foundationpose:sm120 server/scripts/foundationpose
```

Upstream is pinned to `a1b694b83e633c2cb6115b9063d940a687759392`, fetched as a
source archive. The official scorer and refiner weights are downloaded into the
image, and their hashes are checked into `evidence/probe.json`. The runtime has no network
and only mounts the scripts read-only plus an automatically cleaned temporary
job directory. Probes and registrations time out and remove only their named
container. Setup/build details and exact inventory are in BRINGUP.md.

The upstream API and model-weight locations are from
[NVlabs/FoundationPose](https://github.com/NVlabs/FoundationPose) and its
[model-based demo](https://github.com/NVlabs/FoundationPose/blob/a1b694b83e633c2cb6115b9063d940a687759392/run_demo.py).
Upstream research licensing is retained inside the image.

## Reproduce validation

Run from `server/` with the server venv. `OMP_NUM_THREADS=2` bounds CPU contention.

```powershell
$env:OMP_NUM_THREADS='2'
& C:\Users\samue\ScanForgeServer\venv\Scripts\python.exe -m pytest -q tests/test_hh_join.py
& C:\Users\samue\ScanForgeServer\venv\Scripts\python.exe -m pytest -q tests
$env:SCANFORGE_SLOW='1'
& C:\Users\samue\ScanForgeServer\venv\Scripts\python.exe -m pytest -q -s tests/test_hh_join.py -k real_colmap_splits
& C:\Users\samue\ScanForgeServer\venv\Scripts\python.exe -m pytest -q -s tests/test_hh_join.py -k foundationpose_actual_registration
```

The slow COLMAP test reuses the existing synthetic COLMAP harness. It creates
actual make_scene regrip/setdown recordings, does not manufacture splits, joins
estimated models, and measures any accepted joins against GT using the existing
transition metrics. No accepted/evaluable join is reported as `wrong_joins=null`,
not a measured zero. `SCANFORGE_JOIN_RESULTS` optionally preserves scene artifacts.
The standalone `synthetic_smoke.py` measures real FoundationPose registration on
an asymmetric rendered mesh without feeding GT to the estimator.
