# Adds (or with -Remove, removes) a per-user autostart entry so the ScanForge server starts
# hidden when you log in. No admin rights needed (uses the Startup folder).
param([switch]$Remove)
$startup = [Environment]::GetFolderPath("Startup")
$link = Join-Path $startup "ScanForge Server.lnk"
if ($Remove) { Remove-Item $link -ErrorAction SilentlyContinue; Write-Host "Autostart removed."; exit 0 }
$script = Join-Path $PSScriptRoot "start-server.ps1"
$shell = New-Object -ComObject WScript.Shell
$sc = $shell.CreateShortcut($link)
$sc.TargetPath = "powershell.exe"
$sc.Arguments = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`" -Background"
$sc.WindowStyle = 7
$sc.Description = "ScanForge reconstruction server"
$sc.Save()
Write-Host "Autostart added: $link"
