# One-time setup of the ScanForge reconstruction server on Windows + NVIDIA.
# Creates %USERPROFILE%\ScanForgeServer with a Python venv, COLMAP (CUDA) and OpenMVS (CUDA).
# Requires: Python 3.12, an NVIDIA GPU with a current driver, internet access.
$ErrorActionPreference = "Stop"
$Home_ = Join-Path $env:USERPROFILE "ScanForgeServer"
$Tools = Join-Path $Home_ "tools"
$Repo = Split-Path -Parent $PSScriptRoot
New-Item -ItemType Directory -Force $Tools | Out-Null

Write-Host "== Python environment"
if (-not (Test-Path "$Home_\venv")) { py -3.12 -m venv "$Home_\venv" }
$Py = "$Home_\venv\Scripts\python.exe"
& $Py -m pip install --upgrade pip
& $Py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
& $Py -m pip install -r (Join-Path $Repo "requirements.txt")

Write-Host "== ffmpeg"
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements --silent
}

function Get-Release($repo, $tag, $pattern, $dest) {
  $url = "https://api.github.com/repos/$repo/releases/tags/$tag"
  $rel = Invoke-RestMethod $url -Headers @{ "User-Agent" = "ScanForge" }
  $asset = $rel.assets | Where-Object { $_.name -like $pattern } | Select-Object -First 1
  if (-not $asset) { throw "No asset $pattern in $repo $tag" }
  $file = Join-Path $dest $asset.name
  New-Item -ItemType Directory -Force $dest | Out-Null
  Invoke-WebRequest $asset.browser_download_url -OutFile $file
  return $file
}

Write-Host "== COLMAP 4.2.1 (CUDA)"
if (-not (Test-Path "$Tools\colmap\bin\colmap.exe")) {
  $zip = Get-Release "colmap/colmap" "4.2.1" "colmap-x64-windows-cuda.zip" "$Tools\colmap"
  Expand-Archive $zip "$Tools\colmap" -Force; Remove-Item $zip
}

Write-Host "== OpenMVS 2.4.0 (CUDA)"
if (-not (Test-Path "$Tools\openmvs\cuda\TextureMesh.exe")) {
  $arc = Get-Release "cdcseacave/openMVS" "v2.4.0" "OpenMVS_Windows_x64_CUDA.7z" "$Tools\openmvs"
  $7z = "C:\Program Files\7-Zip\7z.exe"
  if (-not (Test-Path $7z)) { winget install --id 7zip.7zip -e --silent --accept-source-agreements --accept-package-agreements }
  & $7z x -y "-o$Tools\openmvs\cuda" $arc | Out-Null
}

Write-Host "== Checks"
& $Py -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
& "$Tools\colmap\bin\colmap.exe" help | Select-Object -First 1
Write-Host "Done. Start with scripts\start-server.ps1"
