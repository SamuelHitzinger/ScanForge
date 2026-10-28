# Gets the newest ScanForge iPhone build from GitHub Actions and puts it at a fixed path,
# so Sideloadly (which keeps that path selected) only needs "Start" to update or re-sign.
#
#   powershell -ExecutionPolicy Bypass -File scripts\update-phone.ps1          # latest pushed commit
#   powershell -ExecutionPolicy Bypass -File scripts\update-phone.ps1 -Push    # push local commits first
#
# Requires: GitHub CLI logged in (gh auth status), the repo pushed to GitHub.
param([switch]$Push)
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
$Gh = (Get-Command gh -ErrorAction SilentlyContinue).Source
if (-not $Gh) { $Gh = "C:\Program Files\GitHub CLI\gh.exe" }
$Out = Join-Path $Repo "dist\ScanForge.ipa"
Set-Location $Repo

if ($Push) {
  git push
  if ($LASTEXITCODE -ne 0) { throw "git push failed" }
}
$sha = (git rev-parse HEAD).Trim()
$remote = (git rev-parse origin/main 2>$null)
if ($remote -and $remote.Trim() -ne $sha) {
  Write-Warning "Local commit $($sha.Substring(0,7)) is not on GitHub yet; using the build of origin/main. Run with -Push to publish it."
  $sha = $remote.Trim()
}

Write-Host "Waiting for the GitHub build of $($sha.Substring(0,7))..."
$run = $null
for ($i = 0; $i -lt 120; $i++) {
  $runs = & $Gh run list --workflow build.yml --limit 20 --json databaseId,headSha,status,conclusion | ConvertFrom-Json
  $run = $runs | Where-Object { $_.headSha -eq $sha } | Select-Object -First 1
  if ($run -and $run.status -eq "completed") { break }
  Start-Sleep -Seconds 15
}
if (-not $run) { throw "No GitHub build found for $sha." }
if ($run.conclusion -ne "success") { throw "The GitHub build failed ($($run.conclusion)): gh run view $($run.databaseId) --log-failed" }

$tmp = Join-Path $env:TEMP ("scanforge-ipa-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
& $Gh run download $run.databaseId -n ScanForge-unsigned-ipa -D $tmp
New-Item -ItemType Directory -Force (Split-Path $Out) | Out-Null
Copy-Item (Join-Path $tmp "ScanForge-unsigned.ipa") $Out -Force
Remove-Item -Recurse -Force $tmp
Write-Host "New app build: $Out (run $($run.databaseId))" -ForegroundColor Green

$goios = Join-Path $env:USERPROFILE "ScanForgeServer\tools\go-ios\ios.exe"
if (Test-Path $goios) {
  # go-ios prints a harmless warning on stderr; don't let it stop the script.
  $ErrorActionPreference = "Continue"
  $line = & cmd /c "`"$goios`" list 2>nul" | Select-Object -Last 1
  $devices = $null
  try { $devices = ($line | ConvertFrom-Json).deviceList } catch {}
  if ($devices) { Write-Host "iPhone connected." } else { Write-Warning "No iPhone connected over USB." }
}
Write-Host ""
Write-Host "To install: plug in the iPhone, CLOSE ScanForge on the phone, then press Start in Sideloadly"
Write-Host "(the IPA path above stays selected). The same Start re-signs the app every 7 days."
