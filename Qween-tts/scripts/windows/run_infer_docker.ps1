#Requires -Version 5.1
$ErrorActionPreference = 'Stop'

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$ts = Get-Date -Format 'yyyyMMdd_HHmmss'
$runName = $env:RUN_NAME
if ([string]::IsNullOrWhiteSpace($runName)) {
    Write-Error "RUN_NAME is required (set in .bat or env)."
    exit 1
}

$logDir = Join-Path $RepoRoot 'logs'
$null = New-Item -ItemType Directory -Force -Path $logDir
$logFile = Join-Path $logDir "infer_windows_${runName}_$ts.log"

Write-Host "Log file: $logFile"

try { Start-Transcript -Path $logFile -Force -IncludeInvocationHeader | Out-Null } catch { Write-Warning $_.Exception.Message }

function Stop-TranscriptSafe { try { Stop-Transcript | Out-Null } catch { } }

try {
    Set-Location $RepoRoot
    $ensure = Join-Path $PSScriptRoot 'Ensure-DockerImage.ps1'
    . $ensure -RepoRoot $RepoRoot

    $vol = "$($RepoRoot):/workspace"
    $rn = $env:RUN_NAME
    $inner = 'python /workspace/scripts/infer.py --device ${DEVICE:-cuda:0} --dtype ${PRECISION:-bf16} --attn_implementation ${ATTN_IMPL:-sdpa} --speaker ${SPEAKER_NAME:-pb_sotaque} --baseline_model ${INIT_MODEL_PATH:-Qwen/Qwen3-TTS-12Hz-1.7B-Base} --run_dir /workspace/experiments/' + $rn + '/run --out_dir /workspace/experiments/' + $rn + '/inference'
    $dockerRun = @(
        'run', '--rm', '--name', 'qweentts-infer', '--gpus', 'all',
        '-e', "RUN_NAME=$($env:RUN_NAME)",
        '-e', "INIT_MODEL_PATH=$($env:INIT_MODEL_PATH)",
        '-e', "SPEAKER_NAME=$($env:SPEAKER_NAME)",
        '-e', "DEVICE=$($env:DEVICE)",
        '-e', "PRECISION=$($env:PRECISION)",
        '-e', "ATTN_IMPL=$($env:ATTN_IMPL)",
        '-v', $vol,
        'qweentts:latest',
        'bash', '-lc', $inner
    )
    & docker @dockerRun
    if ($LASTEXITCODE -ne 0) { throw "docker run failed: $LASTEXITCODE" }
    $last = Join-Path $RepoRoot 'logs\run_infer_last.txt'
    $okLine = '[' + (Get-Date -Format 'o') + '] PS1 infer OK RUN_NAME=' + [string]$runName
    Add-Content -LiteralPath $last -Value $okLine -Encoding UTF8
    exit 0
}
catch {
    $errText = if ($_.Exception) { $_.Exception.Message } else { [string]$_ }
    Write-Error $errText
    $last = Join-Path $RepoRoot 'logs\run_infer_last.txt'
    $errLine = '[' + (Get-Date -Format 'o') + '] PS1 infer ERROR: ' + $errText
    Add-Content -LiteralPath $last -Value $errLine -Encoding UTF8
    exit 1
}
finally {
    Stop-TranscriptSafe
}
