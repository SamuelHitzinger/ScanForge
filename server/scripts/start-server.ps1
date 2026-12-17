# Starts the ScanForge server and publishes it on your tailnet (HTTPS, tailnet-only).
#   -Background   start hidden (used by the autostart entry)
# Only adds a serve for -TailnetPort; existing `tailscale serve` entries on other ports are untouched.
param([switch]$Background, [int]$Port = 8765, [int]$TailnetPort = 48765)
$ErrorActionPreference = "Stop"
$Home_ = if ($env:SCANFORGE_HOME) { $env:SCANFORGE_HOME } else { Join-Path $env:USERPROFILE "ScanForgeServer" }
$Server = Split-Path -Parent $PSScriptRoot
$Py = "$Home_\venv\Scripts\python.exe"

$dns = (tailscale status --json | ConvertFrom-Json).Self.DNSName.TrimEnd(".")
$env:SCANFORGE_PORT = "$Port"
$env:PYTHONUNBUFFERED = "1"   # so the pairing link reaches the log immediately
$env:SCANFORGE_PUBLIC_URL = "https://$dns`:$TailnetPort"
# Ingest decodes the phone's video with ffmpeg. A shell started without WinGet's PATH entries (some agent and
# service shells) cannot find it, and every recording then fails with "[WinError 2]" (2026-12-13).
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  $ff = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin\ffmpeg.exe" -ErrorAction SilentlyContinue |
    Select-Object -First 1
  if ($ff) { $env:PATH = "$($ff.DirectoryName);$env:PATH" }
  else { Write-Warning "ffmpeg not found: recordings will fail to ingest. Install it (winget install Gyan.FFmpeg)." }
}
tailscale serve --bg --https=$TailnetPort "http://127.0.0.1:$Port" | Out-Null
if ($LASTEXITCODE -ne 0) { Write-Warning "tailscale serve failed; the server is only reachable on this PC." }

if ($Background) {
  $log = Join-Path $Home_ "data\server.log"
  New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
  Start-Process -FilePath $Py -ArgumentList "-m", "scanforge_server" -WorkingDirectory $Server `
    -WindowStyle Hidden -RedirectStandardError $log -RedirectStandardOutput "$log.out"
  exit 0
}

Set-Location $Server
& $Py -m scanforge_server   # prints the full pairing link
