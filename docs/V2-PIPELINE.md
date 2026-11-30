# v2: captured data, segmentation and model

The product has three public stages: **ingest → segmentation → reconstruction**.
Segmentation automatically publishes a versioned observation dataset; reconstruction
rebuilds one chosen segment of it as a metric 3D model. There is no review gate,
BundleSDF or orientation stage. New jobs use `pipeline_version: 3` and `hh_route: "v2"`;
the product name remains v2 (branch `main`). Jobs stored before the model stage existed have no
`reconstruction` field and keep the two earlier stages.

## Modules

| Stage | Inputs | Outputs | Implementation |
|---|---|---|---|
| ingest | Immutable handheld RGB-D recording, committed metadata, calibration, motion and tapped seed | Calibrated observations, coordinate maps, full committed source catalog, selection/budget diagnostics | `handheld/ingest.py`, `source_catalog.py`, `adapter.py`, `bundle.py`, `capture_calibration.py` |
| segmentation | Ingest products, seed/prompt and optional revision-bound corrections | Immutable focus/occluder/uncertain/context labels and automatic camera-frame observation dataset | `handheld/masks.py`, `track_video.py`, `segment_video.py`, `identity.py`; CPU publication in `observations.py` |
| reconstruction | The current observation dataset and the job's segment choice | Immutable model revision: GLB/PLY/STL, support and registration data, previews, report | `handheld/recon/stage.py` (stage), `handheld/recon/pipeline.py` (library) |

`jobs.py` orchestrates the stages and registers reconstruction (kept out of
`handheld/stages.py`, which is part of every stage's code fingerprint). `runtime.py` and `tools.py` provide context,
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

## Reconstruction (3D model)

How the model is computed and what its numbers mean is in
[RECONSTRUCTION.md](RECONSTRUCTION.md). In short: RGB views of the chosen segment give the
camera poses, outline and stereo shape; the depth sensor gives only the unit. **Dimensions
therefore inherit the phone depth sensor's calibration**; no physical reference is
measured. **Surface supported only by silhouettes is an outer bound**: flat or concave areas
without stereo support can bulge by millimetres. The report's `limits` list says this
with every model. The stage takes 20-40 minutes on the GPU and the second half of the
progress bar.

New jobs store `"reconstruction": {"enabled": true, "segment": "focus"}` from the settings
`hh_reconstruct` (`SCANFORGE_HH_RECONSTRUCT`, default on) and `hh_reconstruct_segment`
(`SCANFORGE_HH_RECONSTRUCT_SEGMENT`: `focus`, `background` or `occluder`).

`reconstruction/<revision>/` holds `report.json` (`scanforge-reconstruction-v1`),
`model.glb` (metres, Y-up, vertex colours, `_SUPPORT` attribute), `model_support.glb`,
`model.ply` (metres), `model.stl` (millimetres), `thumbnail.jpg`, `preview.jpg`,
`registration.npz`, `support.npz`, `surface_object.ply` and, of the COLMAP workspaces, only
`sfm/sfm.npz` and the logs. The revision is the first 16 hex digits of SHA-256 over the
dataset revision, the canonical stage configuration and the stage code fingerprint, so it
is known before computing: an existing revision is verified and reused, never rewritten.
New revisions are built in a fresh staging folder and published by atomic rename;
`reconstruction/current.json` (`{"revision", "dataset_revision", "segment"}`) is written
last. Old revisions are retained.

The job keeps `result` (the dataset) unchanged and adds `model`:

```json
{"status": "ready", "revision": "…", "segment": "focus",
 "report": "reconstruction/<rev>/report.json",
 "files": {"model.glb": "reconstruction/<rev>/model.glb", "…": "…"},
 "summary": {"extent_mm": [x, y, z], "frames_registered": n, "frames_trusted": n,
             "scale": {"metres_per_unit": s, "relative_mad": r}, "stereo_fill": f,
             "support": {"unobserved": a, "silhouette": b, "stereo": c, "prior": d},
             "unobserved_fraction": u}}
```

`support.prior` is the share of vertices the generative shape prior moved (class 4, purple in `model_support.glb`; `report.shape_prior` says whether it ran and why not): not measured, shown apart from stereo and silhouette surface. The prior runs in its own environment (`scripts/recon/install_shape_prior.sh`); without it the model is built as before.

On `V2-affinegs`, object summaries also include `support.learned`: inferred AffineGS
rectification support (class 4, purple in `model_support.glb`). It is shown separately
from measured stereo. `report.affinegs` records validation and fallback reasons. Model
cache readiness, dependency versions and device join the revision configuration so that
preparing the pinned prior after an unavailable-model fallback permits a fresh revision.
See [the AffineGS method and setup](RECONSTRUCTION.md#affinegs-on-v2-affinegs).

When the dataset cannot be reconstructed (too few connected views, views that disagree,
no dataset) the job still ends `done` with its dataset, a warning and
`"model": {"status": "unavailable", "reason": "…"}`; no completion marker is written, so
a later run tries again. Other errors fail the job; cancellation behaves as in the other
stages. Rerunning ingest or segmentation, or a corrections edit, clears `model`, the
pointer and the stage marker. Rebuilding only the model keeps the dataset and skips the
earlier stages while their provenance is valid.

## Access and optional corrections

- `GET /api/jobs/{id}/dataset`: current completed manifest.
- `GET /api/jobs/{id}/dataset/files/{path}`: manifest-listed files, hash/size checked;
  checkpoint streams return exactly their committed bytes.
- `GET /api/jobs/{id}/datasets` and `/datasets/{revision}`: historical manifests.
  `/datasets/{revision}/files/{path}` downloads their hash-checked artifacts even with
  no current selection. Changed shared artifacts are refused rather than reinterpreted.
- `GET /api/jobs/{id}/model`: `{"model": <job model block>, "report": <report.json>}`;
  404 with the reason when there is no model.
- `GET /api/jobs/{id}/model/files/{name}`: a file listed in the report, size/hash checked
  (`model/gltf-binary`, `model/stl`, `image/jpeg`; `?download=1` names the file).
- `POST /api/jobs/{id}/reconstruct` with optional `{"segment": "focus"|"background"|"occluder"}`:
  stores the choice and rebuilds only the model. Refused for legacy jobs, busy jobs and
  scans whose data is not ready. CLI: `python -m scanforge_server.cli reconstruct JOB
  [--segment …]`; `run --no-model` skips the stage; `resume --from-stage reconstruction`.
- `POST /api/jobs/{id}/segmentation/corrections`: optional revision-bound points,
  reject-candidate, exclude or seed edits. These rerun GPU segmentation and create new
  masks/data. Confirmation and reopen actions no longer exist.

Old version-1/2 jobs remain read-only: no mutation, resumption or in-place reinterpretation.
Existing approved v2 datasets retain their approval-binding checks. A new-contract
preparation of an old recording needs a new job. Recordings, models, exports and
benchmark evidence are preserved.

Native stream downloads currently verify the full descriptor before streaming and do
not support HTTP Range/seek. This costs an extra sequential read for large video files.

## Segment choice and method

`reconstruction.segment` selects the method. `focus` builds the closed object model described
above. `background` builds an open surface of the static scene from posed depth images
(`report.json` has `motion`, `depth_correction` and `consistency` instead of `coverage`;
`consensus.trusted` counts the fused views; `surface.open` is true, `surface.watertight` false,
`volume_cm3` null; every vertex has support class 3, depth-supported; `registration.npz`
additionally holds `depth_offset_m` per frame). It needs a recording in which the phone moves
around a scene that stands still; an in-hand recording ends with `model.status = "unavailable"`
and the reason "The camera hardly moved ...". `occluder` always ends unavailable: a hand is not
one rigid shape. The file table and the publication rules are the same for both methods.

`report.json` of an object model has `pose_source`: `used` ("object": posed from the object's
own pixels, the case of an object turned in the hand; "scene": posed from background and object
together, used when the phone walked and the capture is consistent with an object standing still), `reason`
(one sentence), `phone_turn` (`turn_deg`, `median_deg`, `frames`; null when the dataset has no
attitude) and `scene` (null, or the scene solve's `registration`, `gyro` with `step_deg` and
`tilt_deg`, `motion`, and `rejected` with the reason when it was solved and not used). With
"scene", `registration` describes the scene solve (`segment` is `[0, 1]`, `segment_points`
counts the sparse points on the object), `frames.object` names the room's frame, the display up
direction is measured (gravity), the surface is open underneath (`surface.unobserved_removed`
true, `watertight` false, `volume_cm3` null) and `warnings` says that the underside was never
seen. Nothing else changes: same files, same support classes, same job states. The stage needs
`capture_metadata.attitude` in the dataset's frame rows to recognise a standing object; without
it every capture is treated as in-hand. Work folders: `sfm/` (object solve) and `sfm/scene/`
(scene solve); both are pruned to `sfm.npz` and logs when a revision is sealed.
