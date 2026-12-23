# Installs (or with -Remove deletes) the daily task. No administrator rights needed.
# Runs daily.py at 00:16 UTC while you are signed in. If the computer was off, it runs as soon as it can.
param([switch]$Remove)
$name = 'CryptoTrendDaily'
if ($Remove) { Unregister-ScheduledTask -TaskName $name -Confirm:$false; Write-Output "Task $name removed."; return }
$python = Join-Path $PSScriptRoot '.venv\Scripts\pythonw.exe'
if (-not (Test-Path $python)) { throw "Not found: $python. Create .venv first (see README.md)." }
$action = New-ScheduledTaskAction -Execute $python -Argument 'daily.py' -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -Daily -At '00:16'
$trigger.StartBoundary = (Get-Date).ToUniversalTime().ToString('yyyy-MM-dd') + 'T00:16:00Z'      # fixed to UTC
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RunOnlyIfNetworkAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Description 'Updates the crypto paper accounts once a day. Never trades real money.' -Force | Out-Null
Write-Output "Task $name installed. Next run (local time): $((Get-ScheduledTaskInfo -TaskName $name).NextRunTime)"
