# ScanForge v2 server

Only handheld RGB-D recordings are accepted for new jobs. New jobs carry
`pipeline_version: 3` and `hh_route: "v2"` (v2 is the product name; it lives on `main`).

The stage registry is `scanforge_server/handheld/stages.py`:

1. `ingest`: verify the immutable recording; timestamp-pair and calibrate observations.
2. `segmentation`: publish immutable focus/occluder/context/uncertain labels and
   automatically prepare the categorized observation dataset. No review gate.
3. `reconstruction` (`handheld/recon/stage.py`, registered in `jobs.py`): rebuild the chosen
   segment as a metric mesh (`reconstruction/<revision>/model.glb|ply|stl`, `report.json`).
   20-40 minutes on the GPU (COLMAP + PyTorch). New jobs get it unless
   `SCANFORGE_HH_RECONSTRUCT=0`; `SCANFORGE_HH_RECONSTRUCT_SEGMENT` picks `focus`
   (default), `background` or `occluder`. Jobs stored before the stage keep two stages.

[Exact contracts, examples and API](../docs/V2-PIPELINE.md).

```powershell
python -m scanforge_server
python -m scanforge_server.cli run C:/recording.zip --handheld [--no-model]
python -m scanforge_server.cli resume JOB --from-stage segmentation
python -m scanforge_server.cli reconstruct JOB [--segment occluder]   # only the model stage
python -m scanforge_server.cli benchmark-capture C:/recording --out C:/new-report
python -m pytest -q
```

The CLI refuses legacy resumes. The API rejects non-handheld creation and all mutations
of old jobs. The worker skips old jobs even if their stored status is queued/running.
Reading an old job never migrates or rewrites it. Do not start a production server to
validate a code change; tests use isolated temporary homes.

Segmentation and reconstruction are the GPU stages; automatic data publication uses CPU
with separate provenance. A scan whose model cannot be built still ends `done` with its
dataset and `model.status: "unavailable"`. Model dimensions inherit the phone depth
sensor's calibration; silhouette-only surface is an outer bound
([design and measurements](../docs/RECONSTRUCTION.md)). There is no BundleSDF pose
estimator, orientation stage, static-photo route, reference-capture route or Sensor Lab
upload route in v2. Shared capture-diagnostic
readers and the old saved-result inspector remain.

`scripts/recon/` holds the reconstruction regression suite (`run_suite.py`, `suite.json`) and
evaluation tools; `scripts/coverage/` replays phone capture telemetry; `benchmarks/` builds the
synthetic and printed fixtures. Retired v1 engines and evidence are archived (see
[docs/README.md](../docs/README.md#archive)).
