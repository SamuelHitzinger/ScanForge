# One-time setup of the handheld v2 server on Windows + NVIDIA.
# Requires: Python 3.12, an NVIDIA GPU with a current driver, internet access.
param([string]$ColmapPackage)
$ErrorActionPreference = "Stop"
$Home_ = if ($env:SCANFORGE_HOME) { $env:SCANFORGE_HOME } else { Join-Path $env:USERPROFILE "ScanForgeServer" }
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

if ($ColmapPackage) {
  & $Py "$PSScriptRoot/install_colmap.py" $ColmapPackage
  if ($LASTEXITCODE -ne 0) { throw "COLMAP verification or installation failed" }
}

Write-Host "== Checks"
& $Py -c "import torch; print('CUDA available:', torch.cuda.is_available())"
Write-Host "Done. Start with server/scripts/start-server.ps1"
