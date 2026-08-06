# Launch a benchmark batch detached from the parent shell.
# Survives terminal/agent/extension-host restarts because Start-Process spawns
# the python interpreter with the Windows session manager as parent.
#
# Usage:
#   .\scripts\launch_detached.ps1 -Models "modelA,modelB" -BatchName "batch-A"
#
# Logs go to artifacts/fashion-5-runs/_logs/<batch-name>.{out,err}.log
# Per-run subdirs are written by the runner; resume support skips runs whose
# benchmark-report.json already exists.

param(
    [Parameter(Mandatory=$true)] [string] $Models,
    [Parameter(Mandatory=$true)] [string] $BatchName,
    [int] $Runs = 5,
    [int] $OnlyRun = 0,
    [int] $MaxWorkers = 4,
    [string] $Dialogs = "data/amazon_jeans_sample_20.json",
    [string] $OutputDir = "artifacts/fashion-5-runs",
    [string] $JudgeLlm = "openai:gpt-4.1"
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..").Path
$venvPython = Join-Path $repo ".venv\Scripts\python.exe"
$logDir = Join-Path $repo "$OutputDir\_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# ── Launch-lock pre-flight ───────────────────────────────────────────────
# For each requested model, check <model>/.lock. If present and the recorded
# PID is alive, refuse to launch (would race on the same run-N/ files).
# A stale lock (PID dead or no PID) is silently overwritten.
$modelList = $Models -split ','
$conflicts = @()
foreach ($m in $modelList) {
    $modelDir = Join-Path $repo "$OutputDir\$($m.Trim())"
    if ($OnlyRun -gt 0) {
        $lockPath = Join-Path $modelDir ".lock.run-$OnlyRun"
    } else {
        $lockPath = Join-Path $modelDir ".lock"
    }
    if (Test-Path $lockPath) {
        $lockPid = (Get-Content $lockPath -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
        if ($lockPid -match '^\d+$' -and (Get-Process -Id $lockPid -ErrorAction SilentlyContinue)) {
            $modelName = $m.Trim()
            $conflicts += "  ${modelName}: locked by PID $lockPid"
        }
    }
}
if ($conflicts.Count -gt 0) {
    Write-Host "ERROR: refusing to launch — these model dirs are already locked by live processes:" -ForegroundColor Red
    $conflicts | ForEach-Object { Write-Host $_ -ForegroundColor Red }
    Write-Host "If a previous batch crashed, manually delete the stale .lock file(s)." -ForegroundColor Yellow
    exit 2
}

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$outLog = Join-Path $logDir "$BatchName-$stamp.out.log"
$errLog = Join-Path $logDir "$BatchName-$stamp.err.log"

$pyArgs = @(
    "-u","-m","benchmark.run_benchmark",
    "--dialogs", $Dialogs,
    "--models", $Models,
    "--output-dir", $OutputDir,
    "--runs", $Runs,
    "--include-tool-messages",
    "--judge-llm", $JudgeLlm,
    "--max-workers", $MaxWorkers
)
if ($OnlyRun -gt 0) {
    $pyArgs += @("--only-run", $OnlyRun)
}

$env:PYTHONPATH = "src"
$proc = Start-Process -FilePath $venvPython `
    -ArgumentList $pyArgs `
    -WorkingDirectory $repo `
    -RedirectStandardOutput $outLog `
    -RedirectStandardError  $errLog `
    -WindowStyle Hidden `
    -PassThru

Write-Host "Detached batch '$BatchName' launched."
Write-Host "  PID:    $($proc.Id)"
Write-Host "  Models: $Models"
Write-Host "  STDOUT: $outLog"
Write-Host "  STDERR: $errLog"
$proc.Id | Out-File -Encoding utf8 (Join-Path $logDir "$BatchName-$stamp.pid")
