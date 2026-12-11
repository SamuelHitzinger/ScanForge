# Documentation map

Use the root [README](../README.md) and [server guide](../server/README.md) for current
workflows. Stage selection in [handheld/stages.py](../server/scanforge_server/handheld/stages.py)
and [jobs.py](../server/scanforge_server/jobs.py) is authoritative when a design document
describes a different default.

| Area | Documents |
|---|---|
| Current pipeline | [v2 stages and contracts](V2-PIPELINE.md), [reconstruction: method and measurements](RECONSTRUCTION.md), [tracker](SEGMENTATION-TRACKER.md), [scan modes](SCAN-MODES.md) |
| Recording and calibration | [capture input quality](CAPTURE-INPUT-QUALITY.md), [phone protocol](CAPTURE-PHONE-PROTOCOL.md), [recording contract](HANDHELD-IMPL.md) |
| Phone capture aids | [camera setup and coverage](CAPTURE-SETUP-AND-COVERAGE.md), [live surface mesh](LIVE-SURFACE-MESH.md) (suspended) |
| Inspecting saved work | [pipeline inspector](PIPELINE-INSPECTOR.md) |
| Benchmarks and references | [print benchmark](PRINT-BENCHMARK.md), [reference scans](REFERENCE-SCANS.md), [existing products](EXISTING-PRODUCTS.md) |
| Plans | [on-device iPhone pipeline, finished 6 minutes after recording](IPHONE-PIPELINE-PLAN.md) (plan of 2026-12-11, nothing built) |

Design documents describe intent as well as implementation. A successful build or a
synthetic test does not establish physical calibration, real-scene pose accuracy or
complete surface coverage.

Pipeline code changes invalidate affected stage fingerprints. Retrying or resuming
an existing job can therefore rerun those stages, including expensive GPU work.
Completed observations and exports remain on disk.

## Archive

Material that no longer belongs to the v2 pipeline was removed from the working tree on
2026-11-30 and is preserved, at its original paths, in the annotated tag
`archive/pre-cleanup-2026-11-30` (commit `12c9dad`). Restore any of it with

```powershell
git checkout archive/pre-cleanup-2026-11-30 -- <path>
```

A verified git bundle of the repository and a compressed copy of untracked local material
(old IPAs, builds, logs) are under `%USERPROFILE%/ScanForgeServer/archive/repo/`; the manifest
with every removed path and its SHA-256 is
`%USERPROFILE%/ScanForgeServer/data/repo_cleanup/2026-11-30-cleanup/archive-removals.json`.

Experiment data that no current suite, test or tool reads (v1-era runs, superseded experiments,
older regression-suite result folders) is packed as `<folder>.tar.zst` in
`%USERPROFILE%/ScanForgeServer/archive/experiments/`, each with a `.manifest.json` naming its
original path and every file's SHA-256; every archive was read back and checked before its
folder was removed. Kept in place: `recon-20261110` (regression suite inputs, the standing and
latest suffixed results), `anyobject-20261112/suite*/jobs` (generality suite),
`final-bench-20261028`, `final-gates-20261029` (inspector) and `scanmodes-20261130`.
Restore one with `archive_dir.py`'s documented one-liner (Python 3.14 reads `.tar.zst`).

| Archived | What it was |
|---|---|
| `docs/BUNDLESDF-ROUTE.md`, `docs/DUCK-RECONSTRUCTION.md`, `docs/HANDOFF-PIPELINE-2026-11-01.md`, `docs/PIPELINE-ROBUSTNESS-*.md` | v1 BundleSDF route, its fast reconstruction and robustness work |
| `docs/HANDHELD-PLAN.md`, `docs/HANDHELD-RESEARCH.md`, `docs/PLAN.md`, `docs/WEB-PLAN.md`, `docs/archive/` | v1 design documents, their review history and v1 benchmarks |
| `docs/CAPTURE-POSE-SUPPORT.md`, `server/scripts/capture_pose_support.py` | build14 local pose-support diagnostic |
| `server/scripts/{bundlesdf,foundationpose,feedforward,refine}/` | Docker engine bring-up, runners and evidence (v2 uses no containers) |
| `server/scripts/fast_tier/` | fast test tier of the BundleSDF route |
| `server/scripts/edgetam/evidence/`, `IMPLEMENTATION-REPORT.md` | EdgeTAM conversion evidence (the conversion tools remain) |
| `server/scripts/coverage/evidence/`, most of `coverage/research/` | coverage prototypes, probes and measured reports of 2026-11-18/19 |
| `handheld/e0.py`, `record.py`, `transitions.py`, `poses/rgbd_fusion.py`, `poses/reconstruction_eval.py` and their tests | v1 phase-0 sensor comparison, model of record, transition gates, saved-route TSDF and mesh diagnostics |
