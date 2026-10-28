param([Parameter(Mandatory=$true)][string]$CacheRoot)
$ErrorActionPreference = 'Stop'
$target = Join-Path ([System.IO.Path]::GetFullPath($CacheRoot)) 'local-mapanything'
New-Item -ItemType Directory -Force $target | Out-Null
$revision = '00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a'
$files = @{
    'config.json' = '65701d09d99ed37a21d295f0d138978b3d584ab3bccdbcb4a2853da212b676c5'
    'model.safetensors' = 'fa06c0fdccefc5048e072c85935d5789b1e36b307f3859033c17f9dcb9fd5201'
}
foreach ($name in $files.Keys) {
    $path = Join-Path $target $name
    if ((Test-Path -LiteralPath $path) -and (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -eq $files[$name]) { continue }
    $temporary = "$path.download"
    curl.exe --fail --location --retry 2 --connect-timeout 30 --max-time 900 --output $temporary "https://huggingface.co/facebook/map-anything-apache/resolve/$revision/$($name)?download=true"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $name" }
    if ((Get-FileHash -LiteralPath $temporary -Algorithm SHA256).Hash -ne $files[$name]) { throw "Checksum mismatch for $name" }
    Move-Item -LiteralPath $temporary -Destination $path -Force
}
Write-Output "Verified Apache checkpoint in $target"
# The caller owns this isolated cache; removal instructions are in README.md.
