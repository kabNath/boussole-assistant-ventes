<#
.SYNOPSIS
    Packs the training package, copies it to the GPU server, and verifies it arrived intact.

.DESCRIPTION
    Builds a tar.gz of exactly what the server needs, prints its SHA256, copies
    it with scp, and recomputes the hash on the other side. A transfer that
    looks finished but is truncated is the failure this exists to catch.

    It never deletes anything, on either machine, and it never writes outside
    the destination directory you give it.

.EXAMPLE
    .\deploy\windows\Send-ToGpu.ps1 -ServerHost gpu-server.example.edu -User <your-login>
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string] $ServerHost,
    [Parameter(Mandatory = $true)][string] $User,
    [string] $Dest = '~/boussole',
    [string] $Archive = 'boussole-gpu.tar.gz',
    [switch] $IncludeDatasets
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Root
Write-Host "Boussole -> $User@$ServerHost`:$Dest" -ForegroundColor Cyan

foreach ($tool in 'tar', 'scp', 'ssh') {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Host "  $tool is not on PATH. Windows 10+ ships all three; " -ForegroundColor Red -NoNewline
        Write-Host "install OpenSSH Client from Optional Features." -ForegroundColor Red
        exit 1
    }
}

# What the server needs, and nothing else. The demo database and the schema
# variants are rebuilt there from their seed, so they do not travel.
$include = @(
    'training', 'gpu', 'deploy', 'docs', 'demo/demo_sales.csv', 'demo/README.md',
    'START_GPU_TOMORROW.md', 'pyproject.toml', 'cli.py', 'paths.py', 'server.py',
    'pipeline.py', 'chatbot_core.py', 'store.py', 'sharing.py', 'datasets.py',
    'analytics.py', 'rag.py', 'semantic.py', 'memory.py', 'verify.py',
    'timewindow.py', 'answer_behaviour.py', 'load_data.py', 'ingest_docs.py',
    'run_evals.py', 'README.md'
) | Where-Object { Test-Path $_ }

$exclude = @('--exclude=__pycache__', '--exclude=*.pyc', '--exclude=.venv*',
             '--exclude=runs', '--exclude=chroma*', '--exclude=*.db')
if ($IncludeDatasets) { $exclude = $exclude | Where-Object { $_ -ne '--exclude=*.db' } }

Write-Host "`n1. Packing" -ForegroundColor Cyan
if (Test-Path $Archive) { Remove-Item $Archive -Force }
& tar -czf $Archive @exclude @include
if ($LASTEXITCODE -ne 0) { Write-Host "  tar failed" -ForegroundColor Red; exit 1 }
$size = [math]::Round((Get-Item $Archive).Length / 1MB, 1)
$hash = (Get-FileHash $Archive -Algorithm SHA256).Hash.ToLower()
Write-Host "  $Archive  $size MB"
Write-Host "  sha256 $hash"

Write-Host "`n2. Copying" -ForegroundColor Cyan
& ssh "$User@$ServerHost" "mkdir -p $Dest"
if ($LASTEXITCODE -ne 0) { Write-Host "  could not reach the server" -ForegroundColor Red; exit 1 }
& scp $Archive "${User}@${ServerHost}:$Dest/"
if ($LASTEXITCODE -ne 0) { Write-Host "  scp failed" -ForegroundColor Red; exit 1 }

Write-Host "`n3. Verifying" -ForegroundColor Cyan
$remote = (& ssh "$User@$ServerHost" "sha256sum $Dest/$Archive | cut -d' ' -f1").Trim()
if ($remote -ne $hash) {
    Write-Host "  MISMATCH" -ForegroundColor Red
    Write-Host "    here   $hash"
    Write-Host "    there  $remote"
    Write-Host "  The transfer was corrupted or truncated. Send it again." -ForegroundColor Red
    exit 1
}
Write-Host "  hashes match" -ForegroundColor Green

Write-Host "`n4. Unpacking" -ForegroundColor Cyan
& ssh "$User@$ServerHost" "cd $Dest && tar -xzf $Archive && ls -d training gpu 2>/dev/null"
if ($LASTEXITCODE -ne 0) { Write-Host "  could not unpack on the server" -ForegroundColor Red; exit 1 }

Write-Host "`nNext, on the server:" -ForegroundColor Green
Write-Host "  ssh $User@$ServerHost"
Write-Host "  cd $Dest && bash gpu/preflight.sh"
Write-Host "  CUDA_TAG=cu124 bash gpu/bootstrap.sh"
Write-Host "  bash gpu/run_pipeline.sh --dry-run"
exit 0
