#Requires -Version 5.1
$ErrorActionPreference = 'Stop'

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$ts = Get-Date -Format 'yyyyMMdd_HHmmss'
$logDir = Join-Path $RepoRoot 'logs'
$null = New-Item -ItemType Directory -Force -Path $logDir
$logFile = Join-Path $logDir "synth_baseline_windows_$ts.log"

Write-Host "Log file: $logFile"

try { Start-Transcript -Path $logFile -Force -IncludeInvocationHeader | Out-Null } catch { Write-Warning $_.Exception.Message }

function Stop-TranscriptSafe { try { Stop-Transcript | Out-Null } catch { } }

try {
    Set-Location $RepoRoot
    $ensure = Join-Path $PSScriptRoot 'Ensure-DockerImage.ps1'
    . $ensure -RepoRoot $RepoRoot

    $vol = "$($RepoRoot):/workspace"
    $dockerRun = @(
        'run', '--rm', '--name', 'qweentts-synth-baseline', '--gpus', 'all',
        '-v', $vol,
        '-w', '/workspace',
        'qweentts:latest',
        'python', '/workspace/scripts/synth_baseline_ptbr.py', '--out_dir', '/workspace/output'
    )
    & docker @dockerRun
    if ($LASTEXITCODE -ne 0) { throw "docker run failed: $LASTEXITCODE" }
    $last = Join-Path $RepoRoot 'logs\run_synth_baseline_last.txt'
    $okLine = '[' + (Get-Date -Format 'o') + '] PS1 synth baseline OK'
    Add-Content -LiteralPath $last -Value $okLine -Encoding UTF8
    exit 0
}
catch {
    $errText = if ($_.Exception) { $_.Exception.Message } else { [string]$_ }
    Write-Error $errText
    $last = Join-Path $RepoRoot 'logs\run_synth_baseline_last.txt'
    $errLine = '[' + (Get-Date -Format 'o') + '] PS1 synth ERROR: ' + $errText
    Add-Content -LiteralPath $last -Value $errLine -Encoding UTF8
    exit 1
}
finally {
    Stop-TranscriptSafe
}
