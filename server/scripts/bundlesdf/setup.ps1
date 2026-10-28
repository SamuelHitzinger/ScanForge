param([string]$Image = 'scanforge-bundlesdf:sm120')
$ErrorActionPreference = 'Stop'
# All installs remain inside Docker layers. Does not change the host Python environment.
docker build --progress plain -t $Image $PSScriptRoot
if ($LASTEXITCODE -ne 0) { throw 'BundleSDF build blocked; retain the build log. See BRINGUP.md.' }
$probeOutput = docker run --rm --gpus all --mount "type=bind,source=$PSScriptRoot,target=/scanforge,readonly" $Image python /scanforge/runner.py --probe
if ($LASTEXITCODE -ne 0) { throw 'BundleSDF runtime probe failed' }
$probeOutput | Write-Output
$probeLine = $probeOutput | Where-Object { $_.StartsWith('SCANFORGE_PROBE=') } | Select-Object -Last 1
if (!$probeLine) { throw 'BundleSDF probe did not return a structured result' }
$probeResult = $probeLine.Substring('SCANFORGE_PROBE='.Length) | ConvertFrom-Json
if (!$probeResult.ok) { throw "not evaluated — environment blocked: $($probeResult.reason)" }
