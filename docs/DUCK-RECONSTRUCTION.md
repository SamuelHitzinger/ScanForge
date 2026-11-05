# Fast reconstruction from the saved duck scans

The 2026-11-05 iteration adds a CPU reconstruction path that reuses a selected,
immutable BundleSDF pose revision. It does not repeat segmentation or the roughly
30-minute tracking run. Existing captures, masks, poses and production exports are
kept intact. The checkpoint before this work is `6631331`.

## Run

From `server/`, using the server virtual environment:

```powershell
$scanPython = "$env:USERPROFILE\ScanForgeServer\venv\Scripts\python.exe"
& $scanPython -m pip install -r requirements-fusion.txt
& $scanPython -m scanforge_server.cli reconstruct-saved `
  "$env:USERPROFILE\ScanForgeServer\data\jobs\20261102-001924-a12e1a" `
  --out "$env:USERPROFILE\ScanForgeServer\data\reconstructions\duck-new-run" `
  --free-space --all-views
```

Choose a **new** output directory for every run. The command finds the saved route
whose native result matches the selected revision; it never chooses a run by its
modification time. `--threads 4` is the default to avoid oversubscribing small CPU
kernels. `--voxel-mm 1 --truncation-mm 5` are the observed-depth defaults.

`--free-space` enables conservative measured-background constraints. It is optional:
it improved outline fit on the newest scan, but trades some surface coverage for
less excess geometry. The defaults are a four-pixel silhouette margin and 0.1
background weight. Stronger background weights opened holes in the experiments.

The command first fuses training views and evaluates the result. `--all-views` then
builds a separate final model with every valid refined view. The full-data model's
training views are not described as held out. Reports identify source files, frame
IDs, parameters, code hashes, input image hashes, timings, and the previous model's
registration status. The comparison reports a tradeoff/regression when the new
mesh fails to improve all three of outline IoU, visible coverage, and depth inlier
coverage relative to the previous export.

Output directories:

- `candidate/`: training-only mesh in the original object frame, plus colour report.
- `evaluation/`: fixed-view metrics, exact split, and overlay contact sheet.
- `all_views/`: optional full-data mesh, kept separate from the evaluated candidate.
- `deliverable/`: oriented GLB and coloured PLY in metres; geometry-only STL in
  millimetres, Z-up. These meshes may have holes and are not certified print-ready.
- `report.json`: source provenance, comparison, output transform, hashes and limitations.

## What changed

`poses/rgbd_fusion.py` uses Open3D's tensor CPU TSDF integration. Only globally
refined poses are accepted. Masks, hands, unavailable pixels and saved temporal
depth rejections are distinct; unknown pixels never become empty space. Geometry
uses eroded object masks and a depth-discontinuity band to suppress mixed LiDAR
pixels. Optional background votes update only object-activated voxels, only when
measured background is behind the voxel. They cannot introduce negative TSDF or
background colour. This variant first activates the complete object block set,
then integrates object rays across that fixed set at full weight before adding
background votes. A final support check keeps it near observed depth.

`poses/surface_color.py` reprojects visible RGB onto mesh vertices. First-hit mesh
visibility, foreground labels, depth agreement and boundary checks reject hidden
surfaces and hands. It blends the best few views. Actual black is valid colour;
unobserved vertices retain their previous colour and their fraction is reported.
The integrated command uses the saved 1024x768 rectified RGB instead of the route's
640x480 images when available, after verifying the pixel-centre intrinsic transform
and that reducing the decoded high-resolution image reproduces the saved route PNG.
All supplied valid views are considered for colour by default.

`poses/reconstruction_eval.py` rasterizes filled triangles with a perspective-correct
z-buffer. It measures excess outline, missing outline, and visible depth errors.
Depth inlier coverage counts missing mesh pixels as failures, preventing an empty
or heavily clipped model from appearing accurate. Excluded pixels generally abstain;
mesh more than 10 mm in front of a measured hand is counted as an occluder violation.

The plain TSDF geometry run took approximately 1–1.5 seconds for 66 training views;
the conservative background variant took approximately 8 seconds. Evaluation of
48 views and two baseline meshes took 4.6 seconds. The first complete command with
training reconstruction, all-view reconstruction, colour, three-model evaluation
and export took 42.6 seconds. The final reviewed runs, including higher-resolution
colour checks, took 56.0 seconds with background constraints and 28.9 seconds for
plain fusion. These are this machine's measurements, not promises
for other hardware. Reconstruction uses no CUDA or Docker.

## Measured development results

Newest capture: `20261102-001924-a12e1a`, pose revision `a51abeef12da66f4`.
Results are under `ScanForgeServer/data/fast_tier/results/2026-11-05-duck/`.

The split alternates blocks of 16 **input-frame indices**, including invalid poses
before filtering: 66 valid train views, 58 valid withheld views, 48 sampled for
evaluation. All candidates use the same gauge; there is no fitted alignment or scale.

| Geometry | Outline IoU ↑ | Visible coverage ↑ | Excess projected surface ↓ | Depth MAE ↓ |
|---|---:|---:|---:|---:|
| Previous raw neural mesh | 0.715 | 94.6% | 25.5% | 3.93 mm |
| Previous delivered/clipped mesh | 0.698 | 77.2% | 12.0% | 15.80 mm |
| Observed-depth fusion | 0.748 | 92.3% | 20.2% | 4.44 mm |
| Fusion + conservative background | 0.759 | 89.3% | 16.5% | 4.20 mm |

Depth inlier coverage (within 10 mm, including missing pixels as failures) was
89.96% raw, 54.05% previously delivered, 86.91% plain fusion and 84.59% with
background constraints. Fusion improves the previously delivered model, but the
raw neural mesh retains higher coverage and lower depth MAE. The new mesh is not
a winner on every measure.

Reversing the temporal blocks (58 training views; 48 of the other 66 evaluated)
preserved the tradeoff: plain/background IoU 0.750/0.763, coverage 92.0%/90.1%,
excess surface 19.7%/16.7%, depth MAE 5.45/4.69 mm. This is another development
control, not an independent blind test.

Final outputs: `reviewed/deliverable/model.glb` uses conservative background
constraints; `reviewed_plain/deliverable/model.glb` preserves more coverage.
Both directories include PLY, STL, exact evaluation reports and input/code hashes.

These numbers measure agreement with the saved automatic masks, estimated poses
and device depth, **not physical ground truth**. Original pose refinement and the
inherited temporal depth rejection already used the recording, including withheld
views. The previous neural baselines used every view. This is a reconstruction-only
development split, repeatedly inspected during development, not a blind accuracy test.

The pose control reconstructed with saved pre-refinement poses as well. It did not
improve consistency (outline IoU about 0.739 versus 0.748), so it was not adopted.
Taubin smoothing of three or ten iterations slightly improved outline IoU but
worsened depth MAE; it was not adopted either.

An earlier-capture control (`20261031-012757-6ba849`, selected `db2c1e11356a9a6b`)
remains poor: its existing registration is inconsistent. Conservative fusion gave
IoU 0.318, visible coverage 46.0%, and depth MAE 29.1 mm, worse than that capture's
previous model on the same views. It is not merged into the newest reconstruction.
Saved-pose fusion does not repair tracking breaks or certify that different scans
share the same coordinate frame.

## Explicitly inferred shape experiment

`poses/silhouette_fusion.py` and `scripts/fast_tier/hull_sweep.py` compare a robust
visual hull with a hull refined by grouped depth evidence. Their evidence exports
distinguish depth-supported and inferred surface. Components reaching an arbitrary
volume boundary are rejected rather than closed against that box.

The first controls did not beat observed-depth fusion overall: plain hull IoU
0.745 / coverage 86.4% / depth MAE 6.46 mm; depth-refined hull 0.750 / 84.6% /
6.29 mm. Approximately 14–16% of their surface area was explicitly inferred.
This remains an experimental command, not the default or an assertion that hidden
parts of the duck have been recovered correctly.

A protected additive completion control retained observed TSDF detail and added
1,997 completion faces (about 4.3% area, split across 13 pieces). Including retained
TSDF faces without nearby depth, 4.57% of total area was labelled inferred.
It did not materially improve heldout agreement. Its patches are unstitched and
may overlap or leave gaps, so it
was not included in either final deliverable. The finite-grid projection uses
fixed arithmetic order to avoid chunk-dependent half-pixel silhouette votes.

## References

Validation: the complete server suite passed **1,249 tests**, with **28 skipped**
(380 seconds). Both final exports passed input/code/output hash checks, exact
candidate/evaluator split equality, and GLB-metre versus STL-millimetre checks.
The optional completion experiment also received a separate read-only review.

- [Open3D TSDF integration](https://www.open3d.org/docs/latest/tutorial/t_reconstruction_system/integration.html)
- [BundleSDF upstream](https://github.com/NVlabs/BundleSDF), pinned by the existing route
- [scikit-image marching cubes](https://scikit-image.org/docs/0.25.x/api/skimage.measure.html#skimage.measure.marching_cubes)
