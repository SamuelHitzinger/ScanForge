param([string]$Image = 'scanforge-feedforward:sm120')
$ErrorActionPreference = 'Stop'
docker build --progress plain -t $Image $PSScriptRoot
if ($LASTEXITCODE -ne 0) { throw 'Feed-forward image build failed; see captured build log' }
# Removal: docker image rm scanforge-feedforward:sm120
# This script does not install anything in the server venv or modify WSL Ubuntu.
