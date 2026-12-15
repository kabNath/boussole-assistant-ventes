<#
.SYNOPSIS
    Brings results back from the GPU server without overwriting anything.

.DESCRIPTION
    Verifies the archive's SHA256 when one is supplied, lists what it holds,
    and extracts it into the repository -- but never on top of a file that
    already exists. Anything that would collide is written beside the original
    with a .from-gpu suffix and reported, so a local experiment is never lost
    to an unpacking.

    It does not touch Git. Nothing is staged, committed or reset: what arrives
    shows up as untracked or modified files for you to look at and commit
    yourself.

.EXAMPLE
    .\deploy\windows\Integrate-GpuResults.ps1 -Archive .\boussole-gpu-results-20261216T0900Z.tar.gz
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string] $Archive,
    [string] $Sha256,
    [switch] $Force,
    [switch] $WhatIfOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Root

if (-not (Test-Path $Archive)) { Write-Host "  $Archive not found" -ForegroundColor Red; exit 1 }
$archivePath = (Resolve-Path $Archive).Path

Write-Host "Integrating $([System.IO.Path]::GetFileName($archivePath))" -ForegroundColor Cyan

Write-Host "`n1. Integrity" -ForegroundColor Cyan
$actual = (Get-FileHash $archivePath -Algorithm SHA256).Hash.ToLower()
Write-Host "  sha256 $actual"
$expected = $Sha256
if (-not $expected -and (Test-Path "$archivePath.sha256")) {
    $expected = ((Get-Content "$archivePath.sha256" -Raw) -split '\s+')[0].ToLower()
    Write-Host "  expected (from the .sha256 beside it) $expected"
}
if ($expected) {
    if ($expected.ToLower() -ne $actual) {
        Write-Host "  MISMATCH -- this archive is not the one that was packed." -ForegroundColor Red
        exit 1
    }
    Write-Host "  verified" -ForegroundColor Green
} else {
    Write-Host "  no expected hash given; integrity not verified" -ForegroundColor Yellow
}

Write-Host "`n2. Contents" -ForegroundColor Cyan
$entries = & tar -tzf $archivePath
if ($LASTEXITCODE -ne 0) { Write-Host "  could not read the archive" -ForegroundColor Red; exit 1 }
$files = $entries | Where-Object { $_ -notmatch '/$' }
Write-Host "  $($files.Count) file(s)"
$files | Group-Object { ($_ -split '/')[0] } | ForEach-Object {
    Write-Host ("    {0,-28} {1} file(s)" -f $_.Name, $_.Count)
}

$collisions = @($files | Where-Object { Test-Path $_ })
if ($collisions.Count) {
    Write-Host "`n  $($collisions.Count) file(s) already exist here:" -ForegroundColor Yellow
    $collisions | Select-Object -First 12 | ForEach-Object { Write-Host "    $_" -ForegroundColor Yellow }
    if ($collisions.Count -gt 12) { Write-Host "    ... and $($collisions.Count - 12) more" -ForegroundColor Yellow }
    Write-Host "  They will be written beside the originals with a .from-gpu suffix." -ForegroundColor Yellow
}

if ($WhatIfOnly) { Write-Host "`nNothing was written (-WhatIfOnly)." -ForegroundColor Green; exit 0 }

Write-Host "`n3. Extracting" -ForegroundColor Cyan
$staging = Join-Path ([System.IO.Path]::GetTempPath()) ("boussole-gpu-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $staging -Force | Out-Null
& tar -xzf $archivePath -C $staging
if ($LASTEXITCODE -ne 0) { Write-Host "  extraction failed" -ForegroundColor Red; exit 1 }

$added = @(); $sidecar = @()
foreach ($rel in $files) {
    $src = Join-Path $staging ($rel -replace '/', '\')
    if (-not (Test-Path $src)) { continue }
    $dst = Join-Path $Root ($rel -replace '/', '\')
    $dstDir = Split-Path -Parent $dst
    if (-not (Test-Path $dstDir)) { New-Item -ItemType Directory -Path $dstDir -Force | Out-Null }
    if (Test-Path $dst) {
        if ($Force) {
            Copy-Item $src $dst -Force
            $added += $rel
        } else {
            # Never destroy a local file: the point of coming back from the
            # server is to gain results, not to lose work.
            Copy-Item $src "$dst.from-gpu" -Force
            $sidecar += "$rel.from-gpu"
        }
    } else {
        Copy-Item $src $dst
        $added += $rel
    }
}
Remove-Item $staging -Recurse -Force

Write-Host "  $($added.Count) file(s) added or replaced"
if ($sidecar.Count) {
    Write-Host "  $($sidecar.Count) written beside an existing file:" -ForegroundColor Yellow
    $sidecar | Select-Object -First 10 | ForEach-Object { Write-Host "    $_" -ForegroundColor Yellow }
    Write-Host "  Compare them yourself, then keep whichever you want." -ForegroundColor Yellow
}

Write-Host "`n4. Git" -ForegroundColor Cyan
Write-Host "  Nothing was staged, committed or reset. What arrived is visible with:" -ForegroundColor DarkGray
& git status --short | Select-Object -First 20 | ForEach-Object { Write-Host "    $_" }

$report = Join-Path $Root ("runs\integration-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + ".json")
New-Item -ItemType Directory -Path (Split-Path $report) -Force | Out-Null
@{
    archive = [System.IO.Path]::GetFileName($archivePath)
    sha256 = $actual
    verified = [bool]$expected
    added = $added
    written_beside_existing = $sidecar
    at = (Get-Date -Format 'o')
} | ConvertTo-Json -Depth 4 | Set-Content $report -Encoding UTF8
Write-Host "`n  report: $report" -ForegroundColor Green

Write-Host "`nNext:" -ForegroundColor Green
Write-Host "  python training/eval/evaluate.py --compare runs\eval\base-hf.json runs\eval\grpo.json"
Write-Host "  bash gpu/export_models.sh grpo        # on the server, to get servable weights"
exit 0
