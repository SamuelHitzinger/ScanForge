# Testing the scanning pipeline visually

Open the inspector on this PC:

```powershell
powershell -ExecutionPolicy Bypass -File server\scripts\open-pipeline-inspector.ps1
```

It reuses an existing server, or starts a **read-only inspector process** on
`127.0.0.1:8765` when necessary, and
opens `http://127.0.0.1:8765/pipeline.html`, pairing this browser with the
existing local secret. The launcher respects `SCANFORGE_HOME` and
`SCANFORGE_PORT` (or an explicit `-Port`). A process it starts uses
`SCANFORGE_INSPECTOR_ONLY=1`: it creates no worker, does not resume pending
jobs, and rejects processing/edit/upload requests. It does not start a benchmark.
To upload or process new scans, run the normal server with
`server\scripts\start-server.ps1`; if the viewer occupies that port, stop its
process first or use a different port for the normal server. The main app also links
to the inspector, and each handheld job has a direct link.

With the standard tailnet server setup, the same page is available at your
existing ScanForge HTTPS address followed by `/pipeline.html`. Pair through
the main app first. This is a PC processing viewer; it is not a phone camera
stream or on-device live reconstruction.

## What to try immediately

The run selector includes normal handheld jobs and the saved synthetic
development runs from `final-gates-20261029/v4-dev-candidate-{0,1}/jobs`.
Automatic turntable/hand tracking is selected initially when no normal jobs
exist. Start with that, then try regrip, clutter, foreground crossing and
exit/re-entry.

1. Click **Play**, step with the arrow buttons or arrow keys, or scrub the
   timeline. RGB and segmentation show the same recording frame ID.
2. Switch between colour overlay, categorical labels, object-only RGB and
   sensor depth. Depth colours use a fixed 0–1 metre range; black is invalid.
3. Drag the point cloud to orbit; scroll to zoom. **Full scan** shows the full
   accumulation. Uncheck **Accumulate frames** to inspect only one observation.
   Unregistered frames and frames with lost/excluded identity add no points.
4. The camera path comes from the saved object-relative poses. Choose a
   different component explicitly; components never share an object gauge.
5. Click a stage or select its report. Summary fields are shown first; the
   raw preview is limited to 16,000 characters. **Open artifact** provides the
   full saved report. Missing outputs stay visibly pending.
6. **Show perfect-mask controls** exposes the oracle-mask comparison runs,
   several of which have a final mesh and evidence-coloured mesh under
   **View**. These controls are labelled separately from automatic masks.

Historical automatic runs often stopped at an identity review. They do not
have a final mesh. Opening one does not resume or mutate that benchmark job.
The viewer never discovers or evaluates held-out data.

## Try a new recording

In the iPhone app, choose **New scan → Handheld — processed on your PC**,
tap the target, hold upright for the initial settle interval and record a
short scan of a rigid, matte, textured object. Upload to the PC. Alternatively,
use **New scan → Handheld recording** in the web app to upload an existing
ScanForge RGB-D recording ZIP. Ordinary phone videos use the separate static
video route and do not contain the depth/metadata needed by this inspector.

Open the scan's **Inspect frames, segmentation & 3D progress** link.
Available intermediate artifacts appear as each stage publishes them; the
inspector checks normal jobs every 5 seconds. Pending uploads/ingest remain
visible under their own scan ID, with a waiting state. Segmentation appears
only after the masks stage publishes its revision, not during its internal
per-frame inference. Use **Open scan / review** on the normal processing server to
approve or correct a requested mask review in the existing UI.

## Interpretation and current limitations

The 3D animation is sampled **diagnostic RGB-D accumulation using the final
saved poses**, in recording order. It does not replay the pose optimizer's
historical estimates, fuse a TSDF, fill hidden faces, or measure processing
latency. Each accepted frame contributes up to 600 object-depth samples, with
a total budget of 100,000. The first preparation takes around 10 seconds on
the current saved turntable scene; subsequent requests are cached in memory.
These are raw object-labelled sensor-depth samples, without dense reconstruction's
extra boundary/source-view support filtering. Reprojection errors, sensor noise
and mask leakage can therefore be inspected
directly instead of being hidden by meshing.

Depth is converted into the selected pose gauge using a matching saved scale
estimate, or a viewer-only fit using the scale stage's observation-aware sampler
and robust estimator. The sampler includes nearest-depth visibility and
boundary/depth-discontinuity checks. This fit is
provisional and never changes export scale. It does not certify metric
accuracy. Without usable scale/pose evidence, accumulation is withheld.
The cloud is shown in the selected pose coordinate frame/units. The exported
mesh uses its reported output orientation/units; the two views are not an
aligned cloud-on-mesh overlay.

The inspector pins its mask publication and selected pose revision. Changed
inputs cause a refresh conflict rather than mixed-revision geometry. It
does not write into recordings, masks, poses, exports or benchmark results.

The original implementation thread stopped protocol v4 before held-out
evaluation. Its saved results predate pending hand-pixel/gallery and driver
fixes. They are useful for visual debugging, not a claim that the accuracy or
identity gates passed. Real-device validation and genuine online model
building remain unverified. No iOS changes or builds are included here.
