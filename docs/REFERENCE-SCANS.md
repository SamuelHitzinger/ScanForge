# Temporary reference scans

Use **native ScanForge → Library → Reference scans · static objects (temporary)**.
This reuses the original `ObjectCaptureSession` / `CaptureView` route from the first
repository commit (`f67ea73`), including the phone state-delivery fix (`b60e38f`).
The web/PC route was added later (`2172849`). The native Library is the phone-facing
entry point; the web home also links to the shared collection at `/references.html`.
Normal and handheld capture flows retain their existing behavior.

## Capture 50–100 objects

1. Install an iOS build containing this change and use a normal processing server
   containing the same change. Pair once using **Connect PC once**. An inspector-only
   server cannot reserve, upload, retry, or reconstruct scans.
2. Optionally type a short label. Tap **Capture next object**. The PC atomically assigns
   `Object 0001`, `Object 0002`, etc. All devices share this numbering. Put the number on
   a physical tag next to the object for later pairing. Numbers may have gaps after cancellations.
3. Leave the object **fixed on the table**. Detect/adjust the box, capture while walking
   around it, and use **Another pass from a different height** for additional coverage.
   Never move, rotate, or flip the object in this section; flips are disabled. Use diffuse
   lighting and a matte, textured, rigid object. Aim for 60–150 overlapping photos.
4. Finish capture (at least 20 photos). Wait for Apple's **Saving images** to complete.
   This releases the camera and persists the local upload queue. The section returns;
   tap **Capture next object** immediately. Packaging/uploads run serially while the app
   is active, independently of PC reconstruction. There is no reduced on-device build.
5. Check **On this iPhone** for pending uploads/errors; **Retry pending uploads** retries
   without a new capture or job. A lost reservation response is recovered through
   **Resume this reservation**. Keep the original archive: retries send identical bytes.
6. Check **Shared PC collection**, or **Open catalog / review / retry on PC**. Confident
   static segmentation auto-confirms. Uncertain segmentation still pauses at `review`;
   open the scan to confirm/correct the object. Failed/cancelled reconstruction can be
   retried from the catalog with the same source and IDs. No reconstruction is required
   before capturing the next object.

Cancelled/interrupted captures retain partial files locally and never auto-upload as
completed references. Start a new numbered object to retake. If cancellation cannot
confirm the camera stopped, quit/reopen ScanForge before another capture. Completed
captures have an atomic local completion marker, allowing recovery if the app exits
between finishing the camera and saving the queue state.
After the PC acknowledges an incomplete capture's cancellation, **Remove incomplete
iPhone copy** offers an explicit confirmation before deleting those partial photos.

## One durable collection and retained quality

Collection ID: **`reference-v1`**. Catalog: authenticated `GET /api/reference`.
The existing `job.json` files are the authoritative on-disk shared database; the catalog
is derived from them, so there is no separate index that can lose an entry in a crash.
Each capture has a stable UUID, a separate object UUID, number, optional label,
`capture_mode=static_object_walkaround`, `source=ios_object_capture`, schema version,
and `quality=max`. Preserve the object UUID for later handheld pairing; a comparison
engine and ground-truth certification are outside this change.

Default central location:

```
%USERPROFILE%\ScanForgeServer\data\jobs\ref-<capture UUID>\
  job.json                 identity, queue state, errors, source SHA-256
  upload\<fingerprint>\    immutable original upload ZIP (full-resolution JPEGs + HEIC originals)
  native\<capture>_PC\     extracted manifest, original HEICs and full-resolution JPEGs
  images\                  working images (up to existing max_images limit)
  colmap\, dense\, mvs\    reconstruction workspace; full mesh, OBJ/MTL and texture images
  output\                  full model.glb, model_obj.zip, model.ply, model.stl, report.json,
                           and separate lighter model_web.glb
```

`SCANFORGE_HOME` overrides the server root. Set it consistently for the normal server,
CLI, and inspector before collecting data; moving an existing collection is a separate
administrative operation. Back up the whole `data/jobs/ref-*` trees, including uploads
and `mvs`, rather than only viewer GLBs. Ordinary job deletion is blocked for references
at both API and JobStore level; explicit PC filesystem administration can still remove data.

The manifest includes full SHA-256 hashes of every original and exported JPEG. The
server validates identity, file presence and hashes before ingest. Uploads use existing
chunk checksums, persisted offsets, final archive fingerprint verification, and full
archive SHA-256 comparison on the phone. Lost responses reuse the deterministic capture
job ID. Repeating `/start` never reconstructs an already accepted reference again.
Restarted queued/running PC jobs resume using existing stage markers in capture order.

All stationary passes are reconstructed together; ordinary native exports retain their
existing largest-pass behavior for flipped objects. `max` uses uncapped dense image
dimensions and OpenMVS refinement **and texturing at resolution level 0**. Reference jobs
fail visibly rather than silently substituting an unrefined/Poisson mesh. Successful
full-detail OBJ/MTL/textures in `mvs` and full exports are retained centrally; the lighter
phone preview is separate. The maximum setting does not establish measurement accuracy.

After upload verification, **Remove verified iPhone copy** rechecks the PC archive's
SHA-256 metadata and frees that local project's images/checkpoint/archive. It never
deletes the central reference. The PC must be reachable for this operation. Phone copies
are otherwise retained until explicitly removed.

## Practical limits and validation

- PC must be reachable to reserve each next number; capture does not start offline.
  Existing completed captures stay queued locally through an outage. Network failures
  are shown per object; retry from the section once connectivity is restored.
  A changed PC address can resume only after the app verifies the same existing
  capture/object reservation and source fingerprint there; it never recreates a missing
  capture on a different PC. A reservation whose response was never received still
  requires its original address to recover.
- Uploads/packaging are foreground work. Locking, switching apps, or suspension can
  pause/cancel it; reopening resumes persisted pending uploads. No arbitrary iOS
  background reconstruction or upload execution is promised.
- Current server limits: **8 GiB uploaded/unpacked source per job**, **300 working
  images** (evenly sampled if more; all originals retained), one GPU worker. Additional
  heights are useful; oversized over-captures increase storage without increasing the
  supported working-image limit.
- Disk use can be several GB per object, with sources, extraction, depth maps, meshes
  and textures all retained. 100 objects may require hundreds of GB. The phone checks
  at least 2 GB before capture and estimated packaging headroom. PC reservations require
  2 GiB free; registration checks outstanding upload sizes plus 4× source size and 2 GiB
  workspace headroom. This is a conservative admission check, **not** a guarantee that
  every max-quality reconstruction fits. Full storage/OOM failures retain sources and
  appear in the catalog; free space and retry. Let the phone cool between long batches.
- Packaging currently budgets 6× the original-image bytes plus 200 MB for staging,
  full-resolution JPEGs and temporary/final ZIPs. Archive hashing runs off the main actor.
  Malformed project manifests fail closed and report a Files recovery message; they are
  never silently reclassified as ordinary deletable scans.
- Hidden undersides remain unobserved when the object is fixed. Shiny, transparent,
  textureless, deformable, or highly symmetric objects may fail or reconstruct poorly.
  Measure reference objects independently if later comparisons require metric accuracy.
- Focused tests use temporary storage, synthetic images and stubbed processing tools.
  No real capture/reconstruction was performed. This Windows checkout has no Swift/Xcode
  compiler: iOS compilation, camera handoff, physical capture, thermal behavior and
  suspend/relaunch/upload tests still require a macOS build and a real LiDAR device.
  No build was pushed and no running server was restarted for this implementation.

Platform basis: Apple's [ObjectCaptureSession documentation](https://developer.apple.com/documentation/realitykit/objectcapturesession)
permits transferring images after `.completed`; its [over-capture feedback](https://developer.apple.com/documentation/realitykit/objectcapturesession/feedback-swift.enum/overcapturing)
describes images beyond the device limit. On-device reconstruction uses
[reduced detail](https://developer.apple.com/documentation/realitykit/photogrammetrysession/request/detail/reduced),
not the PC's `max` setting. Apple's [background transfer documentation](https://developer.apple.com/documentation/foundation/downloading-files-in-the-background)
requires a dedicated background URLSession configuration; this implementation uses
foreground sessions and a durable resume queue.
OpenMVS 2.4's [TextureMesh options](https://github.com/cdcseacave/openMVS/blob/v2.4.0/apps/TextureMesh/TextureMesh.cpp#L118)
and [RefineMesh options](https://github.com/cdcseacave/openMVS/blob/v2.4.0/apps/RefineMesh/RefineMesh.cpp#L114)
define resolution level as the number of image downscales; level 0 preserves the input
resolution. Texturing explicitly retains its existing level-0 default for normal scans too.
