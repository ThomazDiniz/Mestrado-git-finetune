#Requires -Version 5.1
<#
  Runs `docker build` only when needed:
  - Image missing, or
  - docker/Dockerfile or docker/requirements.txt changed since last successful build

  Optional env (inherited from CMD):
  - SKIP_DOCKER_BUILD=1  -> never build if image qweentts:latest already exists (use with care)
  - FORCE_DOCKER_BUILD=1 -> always build (ignore hash marker)

  Writes: <repo>/.docker/build_inputs.sha256 after a successful build
#>
param(
    [Parameter(Mandatory = $true)]
    [string] $RepoRoot,

    [string] $ImageName = 'qweentts:latest',

    [string] $DockerfileRelative = 'docker\Dockerfile'
)

$ErrorActionPreference = 'Stop'

$markerDir = Join-Path $RepoRoot '.docker'
$markerFile = Join-Path $markerDir 'build_inputs.sha256'
$null = New-Item -ItemType Directory -Force -Path $markerDir

$dockerfile = Join-Path $RepoRoot $DockerfileRelative
$requirements = Join-Path $RepoRoot 'docker\requirements.txt'

if (-not (Test-Path -LiteralPath $dockerfile)) {
    throw "Missing Dockerfile: $dockerfile"
}
if (-not (Test-Path -LiteralPath $requirements)) {
    throw "Missing requirements: $requirements"
}

$hashCurrent = (Get-FileHash -LiteralPath $dockerfile -Algorithm SHA256).Hash + '|' + (Get-FileHash -LiteralPath $requirements -Algorithm SHA256).Hash

$haveImage = $false
& docker image inspect $ImageName 2>$null | Out-Null
if ($LASTEXITCODE -eq 0) {
    $haveImage = $true
}

$hashPrev = $null
if (Test-Path -LiteralPath $markerFile) {
    $hashPrev = (Get-Content -LiteralPath $markerFile -Raw).Trim()
}

$force = ($env:FORCE_DOCKER_BUILD -eq '1')
$skipByEnv = ($env:SKIP_DOCKER_BUILD -eq '1')

if (-not $force -and $skipByEnv -and $haveImage) {
    Write-Host "[Ensure-DockerImage] SKIP_DOCKER_BUILD=1 and image exists -> skipping docker build."
    return
}

if (-not $force -and $haveImage -and ($null -ne $hashPrev) -and ($hashPrev -eq $hashCurrent)) {
    Write-Host "[Ensure-DockerImage] Dockerfile + requirements unchanged -> skipping docker build (use FORCE_DOCKER_BUILD=1 or delete .docker\build_inputs.sha256 to rebuild)."
    return
}

Write-Host "[Ensure-DockerImage] docker build required (image missing, inputs changed, or FORCE_DOCKER_BUILD=1)."
& docker build -f $dockerfile -t $ImageName $RepoRoot
if ($LASTEXITCODE -ne 0) {
    throw "docker build failed with exit code $LASTEXITCODE"
}

Set-Content -LiteralPath $markerFile -Value $hashCurrent -NoNewline -Encoding ascii
Write-Host "[Ensure-DockerImage] docker build OK; wrote $markerFile"
