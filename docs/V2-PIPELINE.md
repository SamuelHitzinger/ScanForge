# v2: captured data and segmentation

The product has two public stages: **ingest → segmentation**. Segmentation automatically
publishes a versioned observation dataset. There is no review gate, pose estimator,
BundleSDF, orientation or model export. New jobs use `pipeline_version: 3` and
`hh_route: "v2"`; the branch/product name remains v2.

## Modules

| Stage | Inputs | Outputs | Implementation |
|---|---|---|---|
| ingest | Immutable handheld RGB-D recording, committed metadata, calibration, motion and tapped seed | Calibrated observations, coordinate maps, full committed source catalog, selection/budget diagnostics | `handheld/ingest.py`, `source_catalog.py`, `adapter.py`, `bundle.py`, `capture_calibration.py` |
| segmentation | Ingest products, seed/prompt and optional revision-bound corrections | Immutable focus/occluder/uncertain/context labels and automatic camera-frame observation dataset | `handheld/masks.py`, `track_video.py`, `segment_video.py`, `identity.py`; CPU publication in `observations.py` |

`jobs.py` orchestrates both stages. `runtime.py` and `tools.py` provide context,
logging and cancellation. CPU publication has a separate internal `stages/observations.*`
provenance record, under segmentation progress. A change confined to `observations.py`
can rebuild its output without rerunning GPU segmentation. Source-catalog/calibration
changes belong to ingest and invalidate downstream work; contract changes require a new job.

## Ingest and retained data

`hh/source.json` catalogs every valid committed callback, including depth-only and
metadata-only rows. `hh/frames.json` describes decoded RGB, not every source callback.
Raw committed JSONL remains accessible even when a line cannot be parsed. Invalid-row
and bad-JSON counts are explicit.

Source descriptors expose native encoded video, raw depth/confidence chunks, full-rate
motion, calibration, manifest and declared runtime capabilities when present. Each has
a job-relative path, byte count and SHA-256. Partial JSONL is limited to checkpoint
prefixes; uncommitted tails are never served as data. Decode native video only at the
indexes referenced by committed source rows. Physical whole-file hashes are retained
separately for preservation checks, not as committed access descriptors.

Capture metadata includes formats, camera setup, phases, stop reason, app version,
clock data, device model, recorded color tags and ffprobe stream metadata when present.
No new phone APIs are introduced; absent measurements remain absent. Original encoded
RGB is authoritative. Derived 8-bit images/colors are resampled display decodes with
**unverified colorimetry**, not HDR/P3 validation. Full-rate CoreMotion measures the
device/reference frame, not object motion.

Existing own-sample depth calibration and timestamp association are retained. Depth
can belong to an earlier RGB callback. Camera-frame points use the saved rectified
depth K; no second lens LUT or extrinsic is applied. Physical registration remains
unvalidated.

Derived processing remains budgeted (defaults: 1,200 tracking and 300 working images).
Availability distinguishes processed, not selected, not segmented and unavailable.
Full source access does not imply every frame was segmented. Internal `use.pose` is a
compatibility name; published selection uses `working_rgb` and implies no pose validity.

## Segmentation roles and continuity

| Label | Meaning |
|---|---|
| 0 | Other scene content or background; does not mean no object exists |
| 1 | Focus target |
| 2 | Occluder; not a semantic hand class |
| 3 | Uncertain |
| 255 | Unassigned/unavailable |

Target and occlusion inference is unchanged. An occluder can be any intervening object.
Current automatic proposals are primarily hand-oriented; exhaustive generic-object
detection is not implemented. Optional corrections can label generic occluders.

Per-frame segments expose roles, label references/counts, focus selection intent and
existing machine-local tracklet evidence. Object classes, other-object instances,
cross-view scene identities and shared object poses remain unresolved. Future instance
maps belong alongside these labels and must not overwrite focus/occluder evidence.
All scene depth and original RGB remain available to those consumers.

Uncertainty, loss, exclusions and `needs_review` are published machine flags, not gates
or approvals. Only focus-labelled points in frames accepted by the existing machine
checks have `focus_confident_machine=true`. Live ROI/ICP/guidance remain explicitly
`capture_feedback_only`, never segmentation or pose truth.

## Automatic observation dataset

`prepared/<revision>/manifest.json` uses `scanforge-segmented-observations-v3`. Its
revision binds schema/producer code, ingest/mask revisions, source hashes, report and
corrections. `publication` is `automatic`, `human_review` is `none`, and
`object_assignment` distinguishes machine-only output from machine plus corrections.

The manifest contains immutable coordinate-space/source-catalog copies, camera,
capture metadata, committed source streams, motion, selection policy, segmentation
flags and every source callback. Each row links raw RGB and callback depth separately
from timestamp-associated processed depth, derived images, labels and points. Timing
separates callback/associated timestamps and exposes depth-minus-RGB offset plus the
existing heuristic uncertainty when available.

Point NPZs contain all finite positive **processed** depth samples:

| Arrays | Meaning |
|---|---|
| `points_camera_m`, `depth_z_m` | XYZ and axial depth in metres, each frame's camera |
| `K`, `depth_shape`, `pixel_xy_depth` | Saved depth calibration and integer pixel centres |
| `labels`, `focus_confident_machine` | Categorical roles and machine confidence eligibility |
| `confidence`, `confidence_available` | Saved confidence and explicit availability |
| `source_depth_xy`, `source_depth_xy_available` | Original depth-grid correspondence |
| `rgb_xy_working`, `rgb_xy_native`, `rgb_native_valid` | Calibrated image correspondence |
| `rgb_xy_preview`, `rgb_preview_u8`, `rgb_valid` | Bilinear derived color preview/validity |

Coordinates are OpenCV x-right/y-down/z-forward. Labels retain OpenCV categorical exact
resize on verified centre-scaled grids; other grids use calibrated nearest-centre
projection with exact-half ties lower. Colors are projected/resampled
and can have a timestamp offset; they are not guaranteed co-captured or photometric.

`object_pose` is null. Recorded ARKit camera-to-world is separate metadata with tracking,
mirroring and coordinate notes. It is not a moving-object pose. The basis hint is not a
validated native-image-to-working-camera conversion. See
[Apple's transform convention](https://developer.apple.com/documentation/arkit/arcamera/transform).

Publication uses fresh staging, atomic revision publication and a pointer written last.
Old revisions remain immutable. Reruns/errors/cancellation clear the current selection.

## Access and optional corrections

- `GET /api/jobs/{id}/dataset`: current completed manifest.
- `GET /api/jobs/{id}/dataset/files/{path}`: manifest-listed files, hash/size checked;
  checkpoint streams return exactly their committed bytes.
- `GET /api/jobs/{id}/datasets` and `/datasets/{revision}`: historical manifests.
  `/datasets/{revision}/files/{path}` downloads their hash-checked artifacts even with
  no current selection. Changed shared artifacts are refused rather than reinterpreted.
- `POST /api/jobs/{id}/segmentation/corrections`: optional revision-bound points,
  reject-candidate, exclude or seed edits. These rerun GPU segmentation and create new
  masks/data. Confirmation and reopen actions no longer exist.

Old version-1/2 jobs remain read-only: no mutation, resumption or in-place reinterpretation.
Existing approved v2 datasets retain their approval-binding checks. A new-contract
preparation of an old recording needs a new job. Recordings, models, exports and
benchmark evidence are preserved.

Native stream downloads currently verify the full descriptor before streaming and do
not support HTTP Range/seek. This costs an extra sequential read for large video files.
