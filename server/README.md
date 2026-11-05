# ScanForge server (Windows + NVIDIA)

Turns photos or a video of an object (from the ScanForge web app on your iPhone, or the native
ScanForge app) into an accurate, textured 3D model on your own PC. See `../docs/WEB-PLAN.md` for
the design and the reasoning behind it.

## Install (once)
```powershell
powershell -ExecutionPolicy Bypass -File server\scripts\install.ps1
```
This creates `%USERPROFILE%\ScanForgeServer` (Python venv with CUDA PyTorch, COLMAP 4.2.1 CUDA,
OpenMVS 2.4.0 CUDA) and installs ffmpeg. The AI models (Grounding DINO, SAM 2.1, ~2 GB) download on
the first scan.

## Run
```powershell
powershell -ExecutionPolicy Bypass -File server\scripts\start-server.ps1
```
It publishes the server on your tailnet only (`tailscale serve`, HTTPS, port 48765) and prints the
**pairing link**. Open it once on the iPhone (Tailscale must be on), then "Add to Home Screen".

Start automatically at login (no admin rights): `server\scripts\autostart.ps1` (`-Remove` to undo).

## Use from the command line
```powershell
python -m scanforge_server.cli run C:\photos\mug --prompt "blue mug"
python -m scanforge_server.cli resume <job-id> --from-stage dense
```

## Where things are
- Jobs: `%USERPROFILE%\ScanForgeServer\data\jobs\<id>\` (photos, masks, COLMAP/OpenMVS work,
  `output\` with model.glb / model_obj.zip / model.stl / model.ply / report.json, `logs\`).
- Pairing code: `%USERPROFILE%\ScanForgeServer\data\token.txt` (delete it to revoke all devices).

## Temporary reference batch scans

Native iPhone **Library → Reference scans** reuses guided Object Capture with the object
fixed and the user walking around it. Pair once; finish/save each capture, then capture
the next numbered object while upload and max-quality PC jobs queue. The shared catalog
is `/references.html` (also linked from web home), backed by `data/jobs/ref-<capture UUID>`.
Original HEICs, full-resolution JPEGs, hashes, stable object/capture IDs, full meshes and
textures are retained. See [reference scan usage, storage and limits](../docs/REFERENCE-SCANS.md).

## Tests and benchmark

**Fast iteration on the saved duck captures:** `python -m scanforge_server.cli reconstruct-saved <job-dir>
--out <new-dir> --free-space --all-views` reuses the selected poses for CPU depth fusion,
fixed-view checks, colour projection and GLB/PLY/STL export. Install
`requirements-fusion.txt` first. See [commands, measurements and limitations](../docs/DUCK-RECONSTRUCTION.md).
Original jobs and exports are preserved; this is a separate reconstruction experiment.

```powershell
python -m pytest -q tests
# synthetic ground-truth benchmark (Blender required)
blender -b --python benchmarks\make_synthetic_scene.py -- C:\tmp\synth ..\web\assets\scanforge-scale-sheet.png 60 2016
python -m scanforge_server.cli run C:\tmp\synth\images --prompt "blue mug"
python benchmarks\evaluate.py <job dir> C:\tmp\synth
```

## Sensor Lab recordings (handheld scan, Phase 0)
The iOS app's **Sensor Lab** (Library → Sensor Lab) records colour video + depth + calibration +
motion ("scanforge-rgbd" format, documented in `scanforge_server/handheld/bundle.py`). "Send to my
PC" uploads it as a `lab` job: the server unpacks and checks it (status *lab recording*), nothing is
reconstructed. Compare the depth sensors (E0 in `docs/HANDHELD-PLAN.md`):
```powershell
# in server\ with the ScanForge venv, like the CLI above
$jobs = "$env:USERPROFILE\ScanForgeServer\data\jobs"
python -m scanforge_server.handheld.e0 $jobs\<job-id> [$jobs\<job-id> ...] --json e0.json
```
It prints one row per recording: valid depth, centre depth and jitter, temporal noise, flat-target
plane fit (flatness, tilt, bias vs. the distance typed in the app) and colour sharpness.

## Handheld scans (`handheld` jobs)

**Visual testing:** run `powershell -ExecutionPolicy Bypass -File server\scripts\open-pipeline-inspector.ps1`
from the repository root. The [pipeline inspector](../docs/PIPELINE-INSPECTOR.md) offers frame playback,
RGB/mask/depth views, an interactive accumulated object point cloud, camera paths, stage reports,
and available final/evidence meshes. It includes saved development scans so you can test immediately.

The app's handheld mode uploads a scanforge-rgbd v1 recording. The server checks it at
upload and runs the handheld stage list (`scanforge_server/handheld/stages.py`; design in
`../docs/HANDHELD-PLAN.md` §7). You can also run a recording from the command line:
```powershell
python -m scanforge_server.cli run C:\rec\20261028-120000.zip --handheld
```
- **Review:** the web job page pauses at *review* (approve the object outline, or click
  object/hand/background, reject a candidate, exclude an interval, set a new seed) and
  again at *review2* when the geometric check changed a lot.
- **Result:**
  - Normal and evidence-coloured GLB (observed / weak / inferred surfaces).
  - Scale badge (§8): sizes are metric only with a depth calibration (E3) or a manual
    length.
  - Component picker and orientation control.
- **Pose back-ends:** `pose_backend` in the job: `colmap_masked` (default), `bundlesdf`
  or `both`. BundleSDF, FoundationPose (Phase 2 joins), 2DGS and MapAnything (Phase 3) run in
  Docker images built by `scripts/<name>/setup.ps1`; each README lists what is installed and
  how to remove it.
- **Phase 2/3 tools**, run on demand after a job finishes:
  ```powershell
  python -m scanforge_server.handheld.poses.join <job> [--with <job2>]
  python -m scanforge_server.handheld.coverage <job>
  python -m scanforge_server.handheld.consistency <job>
  python -m scanforge_server.handheld.completion <job>
  python -m scanforge_server.handheld.merge_static <handheld job> <static job>
  ```
- **Live-guidance models** for the phone: `scripts/edgetam/` converts or fetches EdgeTAM
  Core ML packages into `%USERPROFILE%\ScanForgeServer\data\models`. The app downloads
  them from `/api/models`.

### Experiments and gates (plan §6)
```powershell
# synthetic scenes: Blender generator -> raw frames -> bundle + ground truth
blender -b --python benchmarks\make_handheld_scene.py -- C:\tmp\raw regrip --frames 225 --size 1280x960
python -m scanforge_server.handheld.synthetic pack C:\tmp\raw C:\tmp\scene
python benchmarks\run_handheld_bench.py --help      # dev / eval runs, identity sweep, gate report
```
Gate thresholds, dev/eval scene lists and the identity config live in
`scanforge_server/handheld/experiments/gates.json`. Evaluation is refused until gates and
identity are frozen (`python -m scanforge_server.handheld.experiments.gates --help`).

### What to record on the phone (pending real data)
1. **E0 sensors:**
   - Sensor Lab, each depth mode (rear AVFoundation LiDAR, rear ARKit sceneDepth, front
     TrueDepth);
   - a flat target and two objects at 20 / 30 / 40 / 50 cm, at 0° and 45°;
   - then `python -m scanforge_server.handheld.e0 <jobs>`.
2. **E1/E2 clips:**
   - handheld mode, 2 supported objects (matte, textured, 5–30 cm) × 3 repeats;
   - in each repeat: phone still / object turned; phone moved / object still; both moving;
     one regrip; a cluttered table with a similar-looking distractor and a hand or object
     passing in front;
   - plus one low-texture and one symmetric object (they should be rejected);
   - for real pose references, stick the printed ArUco board on the object:
     `web/assets/scanforge-aruco-board.pdf`, printed at 100 % (its line must measure 100 mm).
3. **E3 scale:** objects you have measured with calipers (including the printed part),
   recorded at the E0 distances. Then run `python -m scanforge_server.handheld.experiments.e3 depth
   <measurements.json> --out <dir>` to write the depth calibration table.
4. **Release check:** one capture-to-viewer run on the phone, one interrupted recording and
   one interrupted upload.

