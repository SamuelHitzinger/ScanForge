# Starts the ScanForge server and publishes it on your tailnet (HTTPS, tailnet-only).
#   -Background   start hidden (used by the autostart entry)
param([switch]$Background, [int]$Port = 8765, [int]$TailnetPort = 48765)
$ErrorActionPreference = "Stop"
$Home_ = Join-Path $env:USERPROFILE "ScanForgeServer"
$Server = Split-Path -Parent $PSScriptRoot
$Py = "$Home_\venv\Scripts\python.exe"
$env:SCANFORGE_PORT = "$Port"

# Tailscale: https://<pc>.<tailnet>.ts.net:<TailnetPort> -> 127.0.0.1:<Port>. Leaves other serves alone.
try {
  tailscale serve --bg --https=$TailnetPort "http://127.0.0.1:$Port" | Out-Null
} catch { Write-Warning "tailscale serve failed: $_" }

$dns = (tailscale status --json | ConvertFrom-Json).Self.DNSName.TrimEnd(".")
$token = if (Test-Path "$Home_\data\token.txt") { Get-Content "$Home_\data\token.txt" } else { $null }

if ($Background) {
  $log = Join-Path $Home_ "data\server.log"
  New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
  Start-Process -FilePath $Py -ArgumentList "-m", "scanforge_server" -WorkingDirectory $Server `
    -WindowStyle Hidden -RedirectStandardError $log -RedirectStandardOutput "$log.out"
  exit 0
}

Write-Host ""
Write-Host "ScanForge is starting. On your iPhone (Tailscale on) open:" -ForegroundColor Cyan
if ($token) { Write-Host "  https://$dns`:$TailnetPort/#pair=$token" -ForegroundColor Green }
else { Write-Host "  https://$dns`:$TailnetPort  (pairing link is printed below)" }
Write-Host ""
Set-Location $Server
& $Py -m scanforge_server
