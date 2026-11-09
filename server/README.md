# ScanForge v2 server

Only handheld RGB-D recordings are accepted for new jobs. New jobs carry
`pipeline_version: 2` and `hh_route: "v2"`.

The stage registry is `scanforge_server/handheld/stages.py`:

1. `ingest`: verify the immutable recording; timestamp-pair and calibrate observations.
2. `segmentation`: publish immutable object/occluder/background/uncertain label maps.
3. `review`: approve the current mask revision and prepare its camera-frame point dataset.

[Exact contracts, examples and API](../docs/V2-PIPELINE.md).

```powershell
python -m scanforge_server
python -m scanforge_server.cli run C:/recording.zip --handheld
python -m scanforge_server.cli resume JOB --from-stage segmentation
python -m scanforge_server.cli benchmark-capture C:/recording --out C:/new-report
python -m pytest -q
```

The CLI refuses legacy resumes. The API rejects non-handheld creation and all mutations
of old jobs. The worker skips old jobs even if their stored status is queued/running.
Reading an old job never migrates or rewrites it. Do not start a production server to
validate a code change; tests use isolated temporary homes.

Segmentation is the GPU stage; preparing points and the review manifest uses CPU only.
There is no mesh estimator, orientation stage, model export, static-photo route,
reference-capture route or Sensor Lab upload route in v2. Shared capture-diagnostic
readers and the old saved-result inspector remain.

`server/scripts/*/evidence/` contains historical setup evidence, not executable v2
engines. Old engine guides and benchmark/reconstruction reports are v1 history.
