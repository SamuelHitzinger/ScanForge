# ScanForge v2 — handheld RGB-D scanning

v2 has one scanning method and one active pipeline:

```text
Handheld recording -> ingest -> segmentation -> categorized observations -> 3D model
```

Segmentation publishes a versioned dataset of images, segmentation labels, calibrated
camera-frame depth points and capture metadata; the dataset itself leaves object poses
**unresolved**. The reconstruction stage then rebuilds one chosen segment (by default the
tapped object) as a metric, coloured mesh: GLB, PLY and STL plus a report of what each part
of the surface rests on. Dimensions inherit the phone depth sensor's calibration, and
surface seen only in outlines is an outer bound. v2 does not run BundleSDF or orientation.
If a model cannot be built, the job still ends with its dataset and the reason.

- **iPhone:** `ScanForge/Handheld/` owns capture and upload. `ScanForge/Lab/` retains
  the shared sensor, calibration, policy and recording-writer infrastructure.
  `ScanForge/Handheld/Live/` provides optional advisory previews.
- **PC:** `server/scanforge_server/handheld/` owns ingest, segmentation and automatic
  observation publication; `handheld/recon/` reconstructs the model ([design](docs/RECONSTRUCTION.md)).
  `jobs.py` runs the three stages; `runtime.py` and `tools.py` provide runtime services.
- **Browser:** `web/` uploads handheld archives, shows and downloads the model, inspects data and
  offers optional segmentation corrections.
- **Data:** recordings, installed tools/weights and jobs live separately under
  `%USERPROFILE%/ScanForgeServer`, not in this repository.

Read [the v2 stage and dataset contracts](docs/V2-PIPELINE.md) for exact inputs,
outputs, coordinates, API behavior and revision rules.

Existing older pipeline jobs are read-only: they can be listed, inspected and downloaded, but
cannot be retried, mutated or resumed. Original recordings, models, historical engine
evidence and the preserved reconstruction diagnostic scripts are retained. Legacy
pose readers and CPU saved-data diagnostic dependencies remain for that purpose.
v2 is on `main`; the previous full implementation is kept on the `main_old` branch.

## Run and verify

```powershell
# In server/, using the existing ScanForge Python environment
python -m scanforge_server
python -m pytest -q
python -m scanforge_server.cli run C:/recording.zip --handheld
python -m scanforge_server.cli reconstruct JOB --segment focus
```

On a Mac, use `xcodegen generate`, `swift test`, and the generated iOS project.
The macOS GitHub build workflow runs pure Swift policies, hosted iOS/writer tests,
and an unsigned Release build. Real camera behavior still requires device testing.

Capture calibration assumptions and physical-accuracy limits remain documented in
[CAPTURE-INPUT-QUALITY.md](docs/CAPTURE-INPUT-QUALITY.md). Historical design/reconstruction
reports describe v1 unless they explicitly identify v2.
