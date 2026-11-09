# ScanForge v2 — handheld RGB-D preparation

v2 has one scanning method and one active pipeline:

```text
Handheld recording -> ingest -> segmentation -> categorized observations
```

The pipeline ends with a versioned dataset of images, segmentation labels, calibrated
camera-frame depth points and capture metadata. Object poses in a shared coordinate
system are **unresolved**. v2 does not run BundleSDF, orientation or model export.

- **iPhone:** `ScanForge/Handheld/` owns capture and upload. `ScanForge/Lab/` retains
  the shared sensor, calibration, policy and recording-writer infrastructure.
  `ScanForge/Handheld/Live/` provides optional advisory previews.
- **PC:** `server/scanforge_server/handheld/` owns ingest, segmentation and automatic
  observation publication. `jobs.py` runs two stages; `runtime.py` and `tools.py` provide runtime services.
- **Browser:** `web/` uploads handheld archives, inspects data and offers optional segmentation corrections.
- **Data:** recordings, installed tools/weights and jobs live separately under
  `%USERPROFILE%/ScanForgeServer`, not in this repository.

Read [the v2 stage and dataset contracts](docs/V2-PIPELINE.md) for exact inputs,
outputs, coordinates, API behavior and revision rules.

Existing older pipeline jobs are read-only: they can be listed, inspected and downloaded, but
cannot be retried, mutated or resumed. Original recordings, models, historical engine
evidence and the preserved reconstruction diagnostic scripts are retained. Legacy
pose readers and CPU saved-data diagnostic dependencies remain for that purpose.
`main` retains the previous full implementation; this work is isolated on `v2`.

## Run and verify

```powershell
# In server/, using the existing ScanForge Python environment
python -m scanforge_server
python -m pytest -q
python -m scanforge_server.cli run C:/recording.zip --handheld
```

On a Mac, use `xcodegen generate`, `swift test`, and the generated iOS project.
The macOS GitHub build workflow runs pure Swift policies, hosted iOS/writer tests,
and an unsigned Release build. Real camera behavior still requires device testing.

Capture calibration assumptions and physical-accuracy limits remain documented in
[CAPTURE-INPUT-QUALITY.md](docs/CAPTURE-INPUT-QUALITY.md). Historical design/reconstruction
reports describe v1 unless they explicitly identify v2.
