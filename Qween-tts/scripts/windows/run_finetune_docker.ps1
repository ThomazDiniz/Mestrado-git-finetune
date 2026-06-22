#Requires -Version 5.1
<#
  Full console + file log for docker build + docker run (finetune).
  Environment: RUN_NAME, INIT_MODEL_PATH, ... (inherited from cmd.exe).
#>
$ErrorActionPreference = 'Stop'

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$ts = Get-Date -Format 'yyyyMMdd_HHmmss'
$runName = $env:RUN_NAME
if ([string]::IsNullOrWhiteSpace($runName)) {
    $runName = "run_$ts"
    $env:RUN_NAME = $runName
}

$logDir = Join-Path $RepoRoot 'logs'
$null = New-Item -ItemType Directory -Force -Path $logDir
$logFile = Join-Path $logDir "finetune_windows_${runName}_$ts.log"

Write-Host ""
Write-Host "========== Windows log (full transcript) =========="
Write-Host "Log file: $logFile"
Write-Host "RUN_NAME: $runName"
Write-Host "Repo: $RepoRoot"
Write-Host "===================================================="
Write-Host ""

try {
    Start-Transcript -Path $logFile -Force -IncludeInvocationHeader | Out-Null
}
catch {
    Write-Warning ("Start-Transcript failed: " + $_.Exception.Message + " - continuing without file transcript.")
    $logFile = $null
}

function Stop-TranscriptSafe {
    try { Stop-Transcript | Out-Null } catch { }
}

try {
    Set-Location $RepoRoot
    Write-Host "[$(Get-Date -Format o)] docker image check / build..."
    $ensure = Join-Path $PSScriptRoot 'Ensure-DockerImage.ps1'
    . $ensure -RepoRoot $RepoRoot
    Write-Host "[$(Get-Date -Format o)] docker image ready."

    Write-Host "[$(Get-Date -Format o)] docker run (finetune) starting..."
    $vol = "$($RepoRoot):/workspace"
    $dockerRun = @(
        'run', '--rm', '--name', 'qweentts-finetune', '--gpus', 'all',
        '-e', "RUN_NAME=$($env:RUN_NAME)",
        '-e', 'DATASET_DIR=/workspace/filtered_char',
        '-e', "INIT_MODEL_PATH=$($env:INIT_MODEL_PATH)",
        '-e', "TOKENIZER_MODEL_PATH=$($env:TOKENIZER_MODEL_PATH)",
        '-e', "SPEAKER_NAME=$($env:SPEAKER_NAME)",
        '-e', "NUM_EPOCHS=$($env:NUM_EPOCHS)",
        '-e', "BATCH_SIZE=$($env:BATCH_SIZE)",
        '-e', "ACCUM=$($env:ACCUM)",
        '-e', "LR=$($env:LR)",
        '-e', "NUM_WORKERS=$($env:NUM_WORKERS)",
        '-e', "LOG_EVERY=$($env:LOG_EVERY)",
        '-e', "ATTN_IMPL=$($env:ATTN_IMPL)",
        '-e', "PRECISION=$($env:PRECISION)",
        '-e', "SAVE_TOP_K=$($env:SAVE_TOP_K)",
        '-e', "SAVE_EVERY_STEPS=$($env:SAVE_EVERY_STEPS)",
        '-e', "SKIP_PREPROCESS=$($env:SKIP_PREPROCESS)",
        '-e', "SKIP_TRAIN=$($env:SKIP_TRAIN)",
        '-e', "SKIP_INFER=$($env:SKIP_INFER)",
        '-e', "RESUME_EXPERIMENT=$($env:RESUME_EXPERIMENT)",
        '-v', $vol,
        'qweentts:latest',
        'bash', '/workspace/scripts/finetune.sh'
    )
    & docker @dockerRun
    if ($LASTEXITCODE -ne 0) {
        throw "docker run failed with exit code $LASTEXITCODE"
    }
    Write-Host "[$(Get-Date -Format o)] docker run OK."
    $last = Join-Path $RepoRoot 'logs\run_finetune_last.txt'
    $okLine = '[' + (Get-Date -Format 'o') + '] PS1 OK docker run RUN_NAME=' + [string]$env:RUN_NAME
    Add-Content -LiteralPath $last -Value $okLine -Encoding UTF8
    exit 0
}
catch {
    $errText = if ($_.Exception) { $_.Exception.Message } else { [string]$_ }
    Write-Error $errText
    $last = Join-Path $RepoRoot 'logs\run_finetune_last.txt'
    $errLine = '[' + (Get-Date -Format 'o') + '] PS1 ERROR: ' + $errText
    Add-Content -LiteralPath $last -Value $errLine -Encoding UTF8
    exit 1
}
finally {
    Stop-TranscriptSafe
}
