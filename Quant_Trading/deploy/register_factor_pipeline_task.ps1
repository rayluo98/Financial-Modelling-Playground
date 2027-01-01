# Register or update the weekday Windows Scheduled Task for the HRT+RMT Derived Factor Pipeline.
# Matches QuantTrading_MassiveOHLCVCatchup (17:00) and QuantTrading_SchwabL1Collector (09:29).

$ErrorActionPreference = "Stop"

$TaskName   = "QuantTrading_FactorModelPipeline"
$RepoRoot   = "C:\Users\raymo\OneDrive\Desktop\Playground\Financial-Modelling-Playground\Quant_Trading"
$RunnerPath = Join-Path $RepoRoot "deploy\run_factor_pipeline.ps1"

$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$RunnerPath`"" `
    -WorkingDirectory $RepoRoot

$Trigger = New-ScheduledTaskTrigger `
    -Weekly `
    -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday `
    -At "6:30PM"

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit ([TimeSpan]::Zero)

$Description = "Every weekday at 6:30 PM local time, incrementally syncs broad U.S. equity constituent daily bars and ETF flows, updates derived HRT+RMT factor/cosine-stability/multi-signal Parquet tables in Z:\rayluo98\datalake\derived\factor_models\model_id=hrt_hybrid_2w, and recompiles dashboard.html."

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description $Description `
    -Force | Out-Null

schtasks.exe /Query /TN $TaskName /V /FO LIST
