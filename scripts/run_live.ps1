# Avvia il desk e scrive tutto in logs\live.log (usato dal Task Scheduler).
# Uso manuale: powershell -ExecutionPolicy Bypass -File scripts\run_live.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"

$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "live.log"
if ((Test-Path $log) -and ((Get-Item $log).Length -gt 5MB)) {
    Move-Item -Force $log (Join-Path $logDir "live.old.log")
}

"[$(Get-Date -Format o)] avvio desk" | Out-File -Append -Encoding utf8 $log
& "$root\.venv\Scripts\desk.exe" live *>&1 | Out-File -Append -Encoding utf8 $log
