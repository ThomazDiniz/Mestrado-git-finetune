#Requires -Version 5.1
# Force LF on *.sh so Linux/Docker bash never sees CR (breaks: set -o pipefail).
param(
    [string] $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
)

$utf8NoBom = New-Object System.Text.UTF8Encoding $false
$fixed = @()
Get-ChildItem -Path (Join-Path $RepoRoot 'scripts') -Filter '*.sh' -Recurse -File | ForEach-Object {
    $raw = [IO.File]::ReadAllText($_.FullName)
    if ($raw -notmatch "`r") { return }
    $norm = $raw -replace "`r`n", "`n" -replace "`r", "`n"
    [IO.File]::WriteAllText($_.FullName, $norm, $utf8NoBom)
    $fixed += $_.FullName
}
if ($fixed.Count -gt 0) {
    Write-Host "Normalized LF: $($fixed -join '; ')"
} else {
    Write-Host "All scripts/*.sh already LF."
}
