# Documentation map

Use the root [README](../README.md) and [server guide](../server/README.md) for current
workflows. Stage selection in [handheld/stages.py](../server/scanforge_server/handheld/stages.py)
and [jobs.py](../server/scanforge_server/jobs.py) is authoritative when an older design
document describes a different default.

| Area | Main documents |
|---|---|
| Current pipeline | [v2 stages and contracts](V2-PIPELINE.md), [model reconstruction: method and measurements](RECONSTRUCTION.md), [tracker](SEGMENTATION-TRACKER.md) |
| Retired v1 reconstruction | [BundleSDF route](BUNDLESDF-ROUTE.md) |
| Recording and calibration | [Capture input quality](CAPTURE-INPUT-QUALITY.md), [pose-support assessment](CAPTURE-POSE-SUPPORT.md) |
| Inspecting saved work | [Pipeline inspector](PIPELINE-INSPECTOR.md), [saved reconstruction experiments](DUCK-RECONSTRUCTION.md) |
| Native reference captures | [Reference scans](REFERENCE-SCANS.md) |
| Contracts and design | [Handheld implementation](HANDHELD-IMPL.md), [handheld plan](HANDHELD-PLAN.md), [research](HANDHELD-RESEARCH.md) |
| Other scanning routes | [Native Object Capture design](PLAN.md), [static web/PC design](WEB-PLAN.md) |
| Pipeline validation work | [Robustness plan](PIPELINE-ROBUSTNESS-PLAN.md), [progress](PIPELINE-ROBUSTNESS-PROGRESS.md) |

Design documents describe intent as well as implementation. A successful build or a
synthetic test does not establish physical calibration, real-scene pose accuracy or
complete surface coverage. The observed build16 reconstruction distortion remains
unresolved; this repository cleanup does not change its reconstruction algorithm.

Pipeline code changes invalidate affected stage fingerprints. Retrying or resuming
an existing job can therefore rerun those stages, including expensive GPU work.
Completed observations and exports remain on disk. Fast-tier stamps are also bound
to code fingerprints; ordinary unit tests do not replace a required GPU fast-tier run.
Use the inspector-only launcher when inspecting artifacts without resuming a queue.

Earlier design iterations are in [archive/plan-history](archive/plan-history/README.md).
Engine setup/test snapshots live in an `evidence/` folder beside the corresponding
Dockerfile and runner; see the [archive index](archive/README.md).
