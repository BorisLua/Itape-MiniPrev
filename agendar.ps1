# Agendador (Windows Task Scheduler) — Itape-MiniPrev
# Instalar:  powershell -ExecutionPolicy Bypass -File .\agendar.ps1
# Remover:   powershell -ExecutionPolicy Bypass -File .\agendar.ps1 -Remove
# Horarios:  previsao -Hour1 1 -Hour2 7 -Hour3 13 -Hour4 19 (padrao, 4x/dia);
#            aprendizado automatico diario -LearnHour 20 (padrao; roda auto_learn.py)
param([int]$Hour1 = 1, [int]$Hour2 = 7, [int]$Hour3 = 13, [int]$Hour4 = 19, [int]$LearnHour = 20, [switch]$Remove)

$TaskName = "Itape-MiniPrev-Forecast"
$LearnTask = "Itape-MiniPrev-AutoLearn"
$Dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = (Get-Command python -ErrorAction Stop).Source
$Script = Join-Path $Dir "forecaster.py"
$LearnScript = Join-Path $Dir "auto_learn.py"

if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $LearnTask -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "Tarefas '$TaskName' e '$LearnTask' removidas."
    exit 0
}

$action    = New-ScheduledTaskAction -Execute $Python -Argument "`"$Script`"" -WorkingDirectory $Dir
$triggers  = @(
    New-ScheduledTaskTrigger -Daily -At ([datetime]::Today.AddHours($Hour1))
    New-ScheduledTaskTrigger -Daily -At ([datetime]::Today.AddHours($Hour2))
    New-ScheduledTaskTrigger -Daily -At ([datetime]::Today.AddHours($Hour3))
    New-ScheduledTaskTrigger -Daily -At ([datetime]::Today.AddHours($Hour4))
)
$settings  = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
               -ExecutionTimeLimit (New-TimeSpan -Minutes 5)
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $triggers `
    -Settings $settings -Description "Mini forecaster Itapetininga (Open-Meteo) 4x/dia" -Force | Out-Null
Write-Host "OK: '$TaskName' agendada para $($Hour1):00, $($Hour2):00, $($Hour3):00 e $($Hour4):00 diarios."
Write-Host "Log: $Dir\forecasts_log.csv"

$learnAction   = New-ScheduledTaskAction -Execute $Python -Argument "`"$LearnScript`"" -WorkingDirectory $Dir
$learnTrigger  = New-ScheduledTaskTrigger -Daily -At ([datetime]::Today.AddHours($LearnHour))
$learnSettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
                   -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
Register-ScheduledTask -TaskName $LearnTask -Action $learnAction -Trigger $learnTrigger `
    -Settings $learnSettings -Description "Aprendizado automatico diario (bias N2 + treino N3 com trava de validacao)" -Force | Out-Null
Write-Host "OK: '$LearnTask' agendada para $($LearnHour):00 diario (auto_learn.py)."
Write-Host "Log: $Dir\auto_learn_log.csv"
