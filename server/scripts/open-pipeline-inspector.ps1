# Open the inspector. If no server exists, start a read-only process with no worker.
param([int]$Port = 0)
$ErrorActionPreference = 'Stop'
$serverRoot = Split-Path -Parent $PSScriptRoot
$serverHome = if ($env:SCANFORGE_HOME) { $env:SCANFORGE_HOME } else { Join-Path $env:USERPROFILE 'ScanForgeServer' }
if ($Port -eq 0) { $Port = if ($env:SCANFORGE_PORT) { [int]$env:SCANFORGE_PORT } else { 8765 } }
if ($Port -lt 1 -or $Port -gt 65535) { throw 'Port must be between 1 and 65535.' }
$python = Join-Path $serverHome 'venv\Scripts\python.exe'
$baseUrl = "http://127.0.0.1:$Port"
$running = $false
try { $running = (Invoke-RestMethod "$baseUrl/api/health" -TimeoutSec 2).ok } catch {}
if (-not $running) {
    if (-not (Test-Path -LiteralPath $python)) { throw 'Install the ScanForge server first (server\scripts\install.ps1).' }
    $logFolder = Join-Path $serverHome 'data'
    New-Item -ItemType Directory -Force -Path $logFolder | Out-Null
    $previousInspectorMode = $env:SCANFORGE_INSPECTOR_ONLY
    try {
        $env:SCANFORGE_INSPECTOR_ONLY = '1'
        Start-Process -FilePath $python -ArgumentList @('-m', 'uvicorn', 'scanforge_server.app:app', '--host', '127.0.0.1', '--port', "$Port", '--log-level', 'warning') `
            -WorkingDirectory $serverRoot -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $logFolder 'inspector-server.out.log') `
            -RedirectStandardError (Join-Path $logFolder 'inspector-server.err.log')
    } finally { $env:SCANFORGE_INSPECTOR_ONLY = $previousInspectorMode }
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        Start-Sleep -Milliseconds 500
        try { $running = (Invoke-RestMethod "$baseUrl/api/health" -TimeoutSec 2).ok } catch {}
        if ($running) { break }
    }
    if (-not $running) { throw 'Server failed to start. Check ScanForgeServer\data\inspector-server.err.log.' }
}
# Reuse the main app's fragment-based pairing flow. The token is passed in the
# browser launch URL and may appear in process listings/history; the page clears
# its fragment immediately after pairing. Do not print the token here.
$pairingToken = (Get-Content -LiteralPath (Join-Path $serverHome 'data\token.txt') -Raw).Trim()
Start-Process "$baseUrl/pipeline.html#pair=$([uri]::EscapeDataString($pairingToken))"
Write-Output "Pipeline inspector: $baseUrl/pipeline.html"
