# Detecta se existe preprocessamento completo (dataset_stats + protos) para reutilizar.
# Chamado pelo run_finetune_paraiba.bat. Herda RUN_NAME e SKIP_PREPROCESS do ambiente.
param(
    [Parameter(Mandatory = $true)]
    [string]$ProjectRoot
)

function Emit-Line {
    param(
        [string]$SkipFlag,
        [string]$NamePart
    )
    # '|' nao pode ir dentro de "..." no PowerShell (parse como pipeline)
    $nameSafe = if ($null -eq $NamePart) { '' } else { [string]$NamePart }
    $line = ($SkipFlag.Trim() + '|' + $nameSafe.Trim())
    # So LF: for /f no CMD as vezes herda \r e quebra argv do docker
    [Console]::Out.Write($line + "`n")
    [Console]::Out.Flush()
}

function Test-PrepComplete {
    param([string]$ExpDir)
    $stats = Join-Path $ExpDir 'prep\data\dataset_stats.json'
    $protos = Join-Path $ExpDir 'prep\data\protos'
    if (-not (Test-Path -LiteralPath $stats)) { return $false }
    if (-not (Test-Path -LiteralPath $protos)) { return $false }
    $one = Get-ChildItem -LiteralPath $protos -Recurse -File -ErrorAction SilentlyContinue |
        Select-Object -First 1
    return [bool]$one
}

$userSkip = $env:SKIP_PREPROCESS
$runName = $env:RUN_NAME

# Forcar reprocessar tudo
if ($userSkip -eq '0') {
    [Console]::Error.WriteLine('[detect] SKIP_PREPROCESS=0 (forcado) - preprocessamento completo.')
    Emit-Line '0' ''
    exit 0
}
# Utilizador pediu skip explicito
if ($userSkip -eq '1') {
    [Console]::Error.WriteLine('[detect] SKIP_PREPROCESS=1 (definido pelo utilizador).')
    Emit-Line '1' $runName
    exit 0
}

$exRoot = Join-Path $ProjectRoot 'experiments'

if ($runName) {
    $expDir = Join-Path $exRoot $runName
    if (Test-PrepComplete $expDir) {
        [Console]::Error.WriteLine('[detect] Prep completo em experiments/' + $runName + ' - SKIP_PREPROCESS=1.')
        Emit-Line '1' $runName
    }
    else {
        [Console]::Error.WriteLine('[detect] Sem prep completo para RUN_NAME=' + $runName + ' - preprocessamento normal.')
        Emit-Line '0' $runName
    }
    exit 0
}

if (-not (Test-Path -LiteralPath $exRoot)) {
    [Console]::Error.WriteLine('[detect] Pasta experiments\ inexistente - preprocessamento normal.')
    Emit-Line '0' ''
    exit 0
}

$dirs = Get-ChildItem -LiteralPath $exRoot -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -like 'paraiba_*' } |
    Sort-Object LastWriteTime -Descending

foreach ($d in $dirs) {
    if (Test-PrepComplete $d.FullName) {
        [Console]::Error.WriteLine('[detect] Reutilizando ultimo prep completo: ' + $d.Name + ' - SKIP_PREPROCESS=1.')
        Emit-Line '1' $d.Name
        exit 0
    }
}

[Console]::Error.WriteLine('[detect] Nenhum experimento paraiba_* com prep completo - preprocessamento normal.')
Emit-Line '0' ''
