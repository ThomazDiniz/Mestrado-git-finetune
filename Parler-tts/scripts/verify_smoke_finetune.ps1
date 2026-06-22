param(
    [Parameter(Mandatory = $true)]
    [string]$RunName
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$exp = Join-Path (Join-Path $root "experiments") $RunName
$log = Join-Path $exp "train.log"
$vec = Join-Path (Join-Path $exp "prep") "vectorized"
$run = Join-Path $exp "run"

$failures = @()

function Fail([string]$msg) {
    $script:failures += $msg
    Write-Host "FAIL: $msg" -ForegroundColor Red
}

Write-Host "Verifying smoke run: $exp"

if (-not (Test-Path $log)) { Fail "train.log missing" }
if (-not (Test-Path $vec)) { Fail "prep/vectorized missing" }
elseif (-not (Get-ChildItem $vec -Force | Select-Object -First 1)) { Fail "prep/vectorized is empty" }

if (-not (Test-Path $run)) { Fail "run/ missing" }
else {
    $ckpts = Get-ChildItem $run -Directory -Filter "checkpoint-*" -ErrorAction SilentlyContinue
    if (-not $ckpts) { Fail "no checkpoint-* under run/" }
    else {
        $step1 = $ckpts | Where-Object { $_.Name -match "checkpoint-1-" }
        if (-not $step1) {
            Fail "expected checkpoint-1-* (got: $($ckpts.Name -join ', '))"
        }
        else {
            Write-Host "OK: $($step1[0].Name)" -ForegroundColor Green
        }
    }
}

$stats = Join-Path (Join-Path $exp "prep") "dataset_stats.json"
if (-not (Test-Path $stats)) { Fail "prep/dataset_stats.json missing" }

$hparams = Join-Path (Join-Path $exp "artifacts") "resolved_hparams.json"
if (Test-Path $hparams) {
    $hp = Get-Content $hparams -Raw | ConvertFrom-Json
    if ($hp.effective_save_steps -ne 1) {
        Fail "effective_save_steps=$($hp.effective_save_steps) expected 1"
    }
    else {
        Write-Host "OK: effective_save_steps=1" -ForegroundColor Green
    }
}

if (Test-Path $log) {
    $text = Get-Content $log -Raw
    if ($text -notmatch "etapa=prep - done") { Fail "log missing prep done" }
    if ($text -notmatch "etapa=train - done") { Fail "log missing train done" }
    if ($text -notmatch "checkpoints:\s*1|checkpoint-1-") { Fail "log missing checkpoint confirmation" }
    if ($text -match "INICIO: a guardar checkpoint") {
        Write-Host "OK: checkpoint save log (INICIO)" -ForegroundColor Green
    }
    if ($text -match "fatal:|EXIT_FAILURE") { Fail "log contains fatal/EXIT_FAILURE" }
    if ($text -match "Traceback \(most recent") { Fail "log contains Python traceback" }
}

if ($failures.Count -gt 0) {
    Write-Host "`nSmoke verification failed ($($failures.Count) issue(s))." -ForegroundColor Red
    exit 1
}

Write-Host "`nAll smoke checks passed." -ForegroundColor Green
exit 0
