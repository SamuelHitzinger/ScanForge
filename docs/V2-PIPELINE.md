# v2 pipeline and observation contract

## Scope

Handheld RGB-D is the only capture/upload method. The active registry contains exactly
`ingest`, `segmentation`, `review`. BundleSDF, orientation and export are removed.
There is no replacement pose estimator in this change.

## Modules and stage boundaries

| Stage | Input | Output | Owner |
|---|---|---|---|
| ingest | Immutable `scanforge-rgbd` recording: RGB, depth, timing, per-sample calibration, motion and seed | `hh/frames.json`, `hh/camera.json`, `hh/spaces.json`, `hh/ingest.json`; selected `images/`, `hh/track/`, `hh/depth/` | `handheld/ingest.py`, `adapter.py`, `bundle.py`, `capture_calibration.py` |
| segmentation | Ingest observations, seed, prompt and revision-bound review corrections | Immutable `hh/masks/<revision>/` with labels, tracking labels, report/events; review images and `current.json` pointer | `handheld/masks.py`, `segment_video.py`, `track_video.py`, `identity.py` |
| review | Current immutable mask revision, observations and matching approval | Immutable `prepared/<revision>/manifest.json` and per-frame point NPZs; `prepared/current.json` selects the reviewed result | `handheld/review.py`; worker owns the review gate |

`jobs.py` is orchestration, `runtime.py` is the stage Context, and `tools.py` is process
logging/cancellation. API and CLI share this registry. Future reconstruction stages
should consume the reviewed manifest; they must not infer inputs from legacy directories.

## Ingest semantics

Original source rows and raw bundle files remain available. Own-sample depth calibration
and timestamp association are unchanged. Resampling uses the existing rectified common
camera and pixel-centre conventions; no calibration, lens LUT or extrinsic is reapplied
when creating point clouds.

Frame selection is bounded by the observation/image budgets. It includes RGB observations
without depth and has no minimum tracking-rate gate. All source rows remain listed with
selection flags. The retained `use.track` flag means segmentation-image selection;
`use.pose` is a compatibility name for working-image selection, not pose validity.
`use.dense` is false. Selection/gap diagnostics and original data are retained.

## Reviewed manifest

Format: `scanforge-segmented-observations-v2`. Paths are job-relative, with SHA-256 hashes.
The dataset references immutable source images, masks and depth rather than duplicating
them. Every source frame is listed, including frames with missing/unselected products.

Top-level fields include image/mask revisions, approval, source input hashes, common
camera, coordinate-space record, original recording root/checksums, and `frames`.

Each frame contains:

- Stable frame ID, timestamp and capture metadata (including phase, timing/calibration
  provenance and recorded sensor/IMU/camera metadata when present).
- Explicit optional references to working/tracking RGB, working/tracking labels, depth
  and camera-frame points. Missing observations stay unavailable.
- Segmentation status and `usable_object_segmentation`; uncertain/excluded frames never
  become usable object geometry merely because they have depth.
- `object_pose: null`. Shared object poses are not estimated or implied.
- Optional `camera_to_world_arkit`, labelled with the recorded ARKit convention and
  tracking state. It describes the camera in ARKit world, not a moving object's pose.

Point NPZ arrays:

| Array | Meaning |
|---|---|
| `points_camera_m` | N x 3 finite positive saved depth samples unprojected with that sample's rectified depth K |
| `pixel_xy_depth` | N x 2 integer pixel centres on the saved depth grid |
| `labels` | Corresponding segmentation label; 255 when no mask is available |
| `usable_object` | Object-labelled sample AND a segmentation frame accepted as usable |
| `K`, `depth_shape` | Own saved depth-grid intrinsics and shape |

Coordinates are OpenCV camera coordinates: x right, y down, z forward, metres. Every
frame has a separate camera frame. The points are **not globally aligned**. Labels
are 0 background, 1 object, 2 occluder, 3 uncertain, 255 unavailable. Masks are sampled
onto the depth grid with `INTER_NEAREST_EXACT` and the same pixel-centre grid relation.
All finite positive depth is retained; the explicit mask separates object support.

## Review, invalidation and integrity

Manual review is the default. Explicit `SCANFORGE_HH_AUTO_REVIEW=1` or a job created
with `auto_confirm=true` can approve a clean (`ok`) segmentation revision automatically;
uncertain segmentation still pauses. The manifest records `approval.auto=true` for that
path and the browser labels the approval as automatic. Reopening always requires a new
manual decision. Approval names the exact current mask revision. A stale approval cannot publish or
serve a reviewed dataset. Reopen/edit clears the selected dataset and result; previous
immutable outputs remain. Old mask revisions are retained because datasets can pin them.
Publication uses a new staging directory and an atomic final pointer. Stage fingerprints
bind inputs/config/code and dynamic output hashes; the completion marker is written last.

## API

- `POST /api/jobs`: handheld only, `pipeline_version=2`, `hh_route=v2`.
- Existing resumable file/chunk registration, SHA-256 checking and `/start` remain.
- `POST /api/jobs/{id}/review`: revision-bound confirm/reopen/correction actions.
- `GET /api/jobs/{id}/dataset`: selected reviewed manifest, only while current and done.
- `GET /api/jobs/{id}/dataset/files/{job-relative-path}`: only artifacts listed in that manifest, verified against their stored hashes.
- `GET /api/inspect/...`: read-only observations and historical result inspection.

Component, scale, orientation and reference creation endpoints are removed. There is
no model-export endpoint for new jobs. Existing saved model downloads remain read-only.
Every mutating request for a legacy job returns 409; the worker and store also guard
legacy writes/resumes independently. Legacy job metadata is never rewritten to v2.

## Validation limits

This is a preparation contract, not a reconstruction-quality fix. Physical RGB/depth
registration and dimensional accuracy remain unvalidated. Device guidance and ARKit
camera poses are not substitutes for object-pose estimation. No GPU reconstruction or
production-job rerun is needed to validate these module boundaries.

## Reprocessing an older phone recording

The phone can explicitly **Prepare as a new v2 job** using the same retained recording
archive. Previous PC job IDs, upload identities and result links are saved in
`previousPCJobs`; source files are not replaced. Resuming a read-only legacy job is
rejected with instructions to use this action. Saved results remain accessible.
