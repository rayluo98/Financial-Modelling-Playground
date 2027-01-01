# Weekday Derived Factor, Cosine Stability, SEC EDGAR PIT & Fundamental L/S Pipeline Runner
# Invoked by Windows Task Scheduler (QuantTrading_FactorModelPipeline) every weekday after market close.
# Incrementally refreshes broad constituent daily bars, ETF NAV flows, and stale (>70d) SEC EDGAR PIT
# filings, appends new causal snapshots into hrt_hybrid_2w & hrt_fundamental_ls_ext, and recompiles dashboards.

$ErrorActionPreference = "Stop"

$RepoRoot   = "C:\Users\raymo\OneDrive\Desktop\Playground\Financial-Modelling-Playground\Quant_Trading"
$PythonExe  = "C:\Users\raymo\AppData\Local\Programs\Python\Python310\python.exe"
$NasRoot    = "Z:\rayluo98"
$LakeDir    = Join-Path $NasRoot "datalake"
$DerivedDir = Join-Path $LakeDir "derived\factor_models"
$LogsDir    = Join-Path $NasRoot "_Logs"
$PidFile    = Join-Path $LogsDir "factor_pipeline.pid"
$RunLog     = Join-Path $LogsDir "factor_pipeline_runs.log"
$LatestSumm = Join-Path $LogsDir "factor_pipeline_summary_latest.txt"
$StdoutFile = Join-Path $LogsDir "factor_pipeline.last_stdout.json"
$StderrFile = Join-Path $LogsDir "factor_pipeline.out.log"

if (-not (Test-Path -LiteralPath $NasRoot)) {
    $fallback = Join-Path $env:LOCALAPPDATA "Quant_Trading\factor_pipeline_error.log"
    New-Item -ItemType Directory -Path (Split-Path $fallback) -Force | Out-Null
    Add-Content -LiteralPath $fallback -Value "$(Get-Date -Format o) [ERROR] NAS path $NasRoot is unreachable (check Z:\ mount)."
    exit 1
}

New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null

function Write-RunLog([string]$Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz') $Message"
    Add-Content -LiteralPath $RunLog -Value $line -Encoding UTF8
}

# 1. Guard against overlapping pipeline runs
if (Test-Path -LiteralPath $PidFile) {
    $rawPid = (Get-Content -LiteralPath $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    $parsedPid = 0
    if ($rawPid -and [int]::TryParse($rawPid.Trim(), [ref]$parsedPid)) {
        $proc = Get-Process -Id $parsedPid -ErrorAction SilentlyContinue
        if ($proc -and $proc.ProcessName -match "python") {
            Write-RunLog "[SKIP] factor_pipeline PID $parsedPid is already running (started $($proc.StartTime)). Skipping overlap."
            exit 0
        }
    }
}

# 2. Snapshot derived factor Parquet partitions before incremental update
$before = @{}
if (Test-Path -LiteralPath $DerivedDir) {
    Get-ChildItem -LiteralPath $DerivedDir -Recurse -Filter "*.parquet" -File | ForEach-Object {
        $rel = $_.FullName.Substring($DerivedDir.Length).TrimStart('\')
        $before[$rel] = [PSCustomObject]@{
            Length        = $_.Length
            LastWriteTime = $_.LastWriteTimeUtc
        }
    }
}

# 3. Execute python -m FactorModeling.pipeline
$env:QUANT_NAS_ROOT = $NasRoot
$env:PYTHONUTF8 = "1"
Set-Location -LiteralPath $RepoRoot

$runStart = Get-Date
Write-RunLog "[START] Launching FactorModeling.pipeline (hrt_hybrid_2w + hrt_fundamental_ls_ext) -> $DerivedDir"

$proc = Start-Process -FilePath $PythonExe `
    -ArgumentList @("-m", "FactorModeling.pipeline", "--lake-dir", $LakeDir, "--logs-dir", $LogsDir, "--model-id", "hrt_hybrid_2w", "--fundamental-model-id", "hrt_fundamental_ls_ext") `
    -WorkingDirectory $RepoRoot `
    -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput $StdoutFile `
    -RedirectStandardError $StderrFile

$exitCode = $proc.ExitCode
$jsonRaw  = if (Test-Path -LiteralPath $StdoutFile) { Get-Content -LiteralPath $StdoutFile -Raw } else { "" }

# 4. Diff updated/created derived Parquet partitions and write summary
$updatedPartitions = New-Object System.Collections.Generic.List[string]
if (Test-Path -LiteralPath $DerivedDir) {
    Get-ChildItem -LiteralPath $DerivedDir -Recurse -Filter "*.parquet" -File | ForEach-Object {
        $rel = $_.FullName.Substring($DerivedDir.Length).TrimStart('\')
        if (-not $before.ContainsKey($rel)) {
            $updatedPartitions.Add("CREATED  $rel ($([math]::Round($_.Length / 1KB, 1)) KB)")
        } else {
            $prev = $before[$rel]
            if ($_.LastWriteTimeUtc -gt $prev.LastWriteTime -or $_.Length -ne $prev.Length) {
                $deltaKB = [math]::Round(($_.Length - $prev.Length) / 1KB, 1)
                $sign = if ($deltaKB -ge 0) { "+$deltaKB" } else { "$deltaKB" }
                $updatedPartitions.Add("UPDATED  $rel ($([math]::Round($_.Length / 1KB, 1)) KB, ${sign} KB)")
            }
        }
    }
}

$elapsed = [math]::Round(((Get-Date) - $runStart).TotalMinutes, 2)
$partLines = if ($updatedPartitions.Count -gt 0) { ($updatedPartitions -join "`r`n  ") } else { "(none modified)" }

$summaryText = @"
=== HRT+RMT Derived Factor Pipeline Summary ===
Run Start  : $($runStart.ToString('yyyy-MM-dd HH:mm:ss zzz'))
Duration   : $elapsed min
Exit Code  : $exitCode
DerivedDir : $DerivedDir

Pipeline JSON Output:
$($jsonRaw.Trim())

Updated Derived Partitions ($($updatedPartitions.Count)):
  $partLines
"@

Set-Content -LiteralPath $LatestSumm -Value $summaryText -Encoding UTF8

if ($exitCode -ne 0) {
    $errTail = if (Test-Path -LiteralPath $StderrFile) { (Get-Content -LiteralPath $StderrFile -Tail 5) -join " | " } else { "" }
    Write-RunLog "[ERROR] exit=$exitCode duration=${elapsed}m tail=$errTail"
} else {
    Write-RunLog "[DONE] exit=0 duration=${elapsed}m updated_partitions=$($updatedPartitions.Count)"
}
exit $exitCode
