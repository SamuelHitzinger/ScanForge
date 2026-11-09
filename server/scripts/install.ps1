# One-time setup of the handheld v2 preparation server on Windows + NVIDIA.
# Creates a Python environment; retired reconstruction tools are not installed.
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

Write-Host "== Checks"
& $Py -c "import torch; print('CUDA available:', torch.cuda.is_available())"
Write-Host "Done. Start with server/scripts/start-server.ps1"
