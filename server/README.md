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

## Tests and benchmark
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

