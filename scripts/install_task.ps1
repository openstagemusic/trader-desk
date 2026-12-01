# Registra (o rimuove) il desk come attivita' automatica al login di Windows.
# Uso:  powershell -ExecutionPolicy Bypass -File scripts\install_task.ps1
#       powershell -ExecutionPolicy Bypass -File scripts\install_task.ps1 -Remove
param([switch]$Remove)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$taskName = "DeskBTC"

if ($Remove) {
    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "attivita' '$taskName' rimossa"
    exit 0
}

$action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\scripts\run_live.ps1`"" `
    -WorkingDirectory $root

$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -RestartCount 999 `
    -ExecutionTimeLimit (New-TimeSpan -Seconds 0)

Register-ScheduledTask `
    -TaskName $taskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Description "Desk BTC Hyperliquid: segnali su Telegram" `
    -Force | Out-Null

Write-Host "attivita' '$taskName' registrata: parte a ogni login."
Write-Host "avvio immediato: Start-ScheduledTask -TaskName $taskName"
Write-Host "log: $root\logs\live.log"
