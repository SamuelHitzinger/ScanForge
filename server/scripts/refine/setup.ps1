param([string]$Image = 'scanforge-refine:sm120')
$ErrorActionPreference = 'Stop'
docker build --progress plain -t $Image $PSScriptRoot
if ($LASTEXITCODE -ne 0) { throw 'Refinement image build failed; see captured build log' }
# Removal: docker image rm scanforge-refine:sm120
# All installations remain in Docker layers; no server/Ubuntu package changes.
