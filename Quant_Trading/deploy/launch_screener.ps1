# One-Click Launcher for the Live Dark-Mode 2-Week Factor Screener & Observatory
# Listens continuously to Z:\rayluo98\datalake\derived\factor_models\ and hot-reloads on pipeline updates.

param(
    [int]$Port = 8055,
    [string]$LakeDir = "Z:\rayluo98\datalake",
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$RepoRoot  = "C:\Users\raymo\OneDrive\Desktop\Playground\Financial-Modelling-Playground\Quant_Trading"
$PythonExe = "C:\Users\raymo\AppData\Local\Programs\Python\Python310\python.exe"

$env:QUANT_DATA_LAKE_DIR = $LakeDir
$env:PYTHONUTF8 = "1"
Set-Location -LiteralPath $RepoRoot

$url = "http://127.0.0.1:$Port"
Write-Host "Starting QuantTrading Live 2-Week Factor Screener at $url (watching $LakeDir)..." -ForegroundColor Cyan

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($targetUrl)
        Start-Sleep -Seconds 2
        Start-Process $targetUrl
    } -ArgumentList $url | Out-Null
}

& $PythonExe -m FactorModeling.screener_app --lake-dir $LakeDir --host 127.0.0.1 --port $Port --poll-sec 5.0
