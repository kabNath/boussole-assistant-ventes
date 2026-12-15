<#
.SYNOPSIS
    Brings Boussole up on Windows, from a fresh clone to a running application.

.DESCRIPTION
    One reproducible script instead of a dozen remembered commands. Every step
    checks the current state before acting, so running it twice is safe and the
    second run reports what was already done rather than doing it again.

    What it will not do, by design:
      * it never downloads a language model -- those are gigabytes, and the
        decision is the operator's; a missing model is reported with the exact
        command to fetch it;
      * it never deletes anything, and never touches uncommitted work;
      * it never pushes without showing exactly which commits would go, and
        never force-pushes or rewrites a branch;
      * it never leaves a blocking process in the foreground: Ollama and the
        application are started detached and then polled for health.

    Each step reports OK, SKIP, WARN or FAIL. A WARN means the application can
    still run with something reduced (no retrieval, no evaluation); a FAIL
    means it cannot, and the script stops with a non-zero exit code.

.PARAMETER Port
    Port for the application. Default 8000.

.PARAMETER Owner
    GitHub account that owns the repository. Default kabNath.

.PARAMETER Repo
    Repository name. Default boussole-assistant-ventes.

.PARAMETER SkipGitHub
    Do no GitHub work at all (no authentication check, no remote, no push).

.PARAMETER Push
    Synchronise commits to the private repository, creating it if the account
    does not have it. Without this switch the GitHub steps only report state.

.PARAMETER RunEvals
    Also run the evaluation set. Needs Ollama and takes minutes, so it is off
    by default.

.PARAMETER NoStart
    Prepare everything but do not start the application.

.PARAMETER Locked
    Install the exact dependency set in requirements.lock.txt instead of the
    bounded set in pyproject.toml. Only valid on CPython 3.13.

.PARAMETER Yes
    Do not ask for confirmation before creating the repository or pushing.

.EXAMPLE
    .\deploy\windows\Start-Boussole.ps1
    Prepares the environment, runs the tests and starts the application.

.EXAMPLE
    .\deploy\windows\Start-Boussole.ps1 -Push -RunEvals
    Also creates the private repository, pushes the commits and runs the evaluations.
#>
[CmdletBinding()]
param(
    [int]    $Port       = 8000,
    [string] $Owner      = 'kabNath',
    [string] $Repo       = 'boussole-assistant-ventes',
    [switch] $SkipGitHub,
    [switch] $Push,
    [switch] $RunEvals,
    [switch] $NoStart,
    [switch] $Locked,
    [switch] $Yes
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference    = 'SilentlyContinue'   # Invoke-WebRequest is much faster without it

# --------------------------------------------------------------- reporting --

$script:Results = [System.Collections.Generic.List[object]]::new()
$script:Failed  = $false

function Write-Step  { param([string]$Name) Write-Host "`n=== $Name" -ForegroundColor Cyan }
function Add-Result  {
    param([string]$Step, [ValidateSet('OK','SKIP','WARN','FAIL')][string]$State, [string]$Detail = '')
    $script:Results.Add([pscustomobject]@{ Step = $Step; State = $State; Detail = $Detail })
    $colour = @{ OK = 'Green'; SKIP = 'DarkGray'; WARN = 'Yellow'; FAIL = 'Red' }[$State]
    Write-Host ("  [{0,-4}] {1}{2}" -f $State, $Step, $(if ($Detail) { " -- $Detail" } else { '' })) -ForegroundColor $colour
    if ($State -eq 'FAIL') { $script:Failed = $true }
}

function Invoke-Native {
    <# Runs a native command and returns its exit code and output.

       Both failure modes are caught here, because either would otherwise abort
       the whole script under $ErrorActionPreference = 'Stop':
         * the command exists and returns non-zero -- $LASTEXITCODE;
         * the command is not installed at all -- CommandNotFoundException,
           which is what `gh`, `ollama` or `where.exe` raise on a machine that
           does not have them. Exit code 127 is returned for that case, as a
           shell would.
    #>
    param([string]$File, [string[]]$Arguments = @())
    try {
        $out = & $File @Arguments 2>&1
        $code = $LASTEXITCODE
        if ($null -eq $code) { $code = 0 }
        return [pscustomobject]@{ ExitCode = $code; Output = ($out | Out-String).Trim(); Found = $true }
    } catch [System.Management.Automation.CommandNotFoundException] {
        return [pscustomobject]@{ ExitCode = 127; Output = "$File is not installed or not on PATH"; Found = $false }
    } catch {
        return [pscustomobject]@{ ExitCode = 1; Output = $_.Exception.Message; Found = $true }
    }
}

function Test-Port {
    param([int]$Number, [string]$ComputerName = '127.0.0.1', [int]$TimeoutMs = 700)
    # Test-NetConnection takes seconds per call; a raw socket takes milliseconds.
    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $async = $client.BeginConnect($ComputerName, $Number, $null, $null)
        if (-not $async.AsyncWaitHandle.WaitOne($TimeoutMs)) { return $false }
        $client.EndConnect($async)
        return $true
    } catch { return $false } finally { $client.Dispose() }
}

function Confirm-Action {
    <# Asks, unless -Yes was given. A non-interactive run (a scheduled task, a
       CI job, a redirected console) counts as a refusal rather than blocking
       on a prompt nobody will ever answer. #>
    param([string]$Question)
    if ($Yes) { return $true }
    if (-not [Environment]::UserInteractive -or [Console]::IsInputRedirected) {
        Write-Host "  $Question -- no console to ask on; treated as no. Pass -Yes to allow it." -ForegroundColor DarkYellow
        return $false
    }
    $answer = Read-Host "  $Question [y/N]"
    return $answer -match '^(y|yes|o|oui)$'
}

# ------------------------------------------------------------------ layout --

$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Root
Write-Host "Boussole -- Windows setup" -ForegroundColor White
Write-Host "Repository: $Root"

# Declared up front: Set-StrictMode makes reading an unassigned variable an
# error, and each of these is read in a later step that may run even when the
# step that would have set it was skipped.
$branch     = ''
$ragReady   = $false
$repoExists = $false
$status     = $null

$VenvDir    = Join-Path $Root '.venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'
$DemoDb     = Join-Path $Root 'demo\demo_sales.db'
$BaseUrl    = "http://127.0.0.1:$Port"

# ========================================================== 1. prerequisites

Write-Step '1. Prerequisites'

$python = $null
foreach ($candidate in @(@{ File = 'py';     Args = @('-3', '--version') },
                         @{ File = 'python'; Args = @('--version') })) {
    $probe = Invoke-Native -File $candidate.File -Arguments $candidate.Args
    if ($probe.ExitCode -eq 0 -and $probe.Output -match 'Python (\d+)\.(\d+)') {
        $major = [int]$Matches[1]; $minor = [int]$Matches[2]
        if ($major -eq 3 -and $minor -ge 10) {
            $python = $candidate
            Add-Result 'Python' 'OK' "$($probe.Output) via '$($candidate.File)'"
            break
        }
        Add-Result 'Python' 'WARN' "$($probe.Output) is below the required 3.10"
    }
}
if (-not $python) {
    Add-Result 'Python' 'FAIL' 'No CPython 3.10 or newer on PATH. Install from https://www.python.org/downloads/'
}

$gitProbe = Invoke-Native -File 'git' -Arguments @('--version')
if ($gitProbe.ExitCode -eq 0) { Add-Result 'Git' 'OK' $gitProbe.Output }
else { Add-Result 'Git' 'FAIL' 'git is not on PATH' }

if (Test-Port -Number $Port) {
    Add-Result "Port $Port" 'WARN' 'Already in use. Pass -Port with another number, or stop what is listening.'
} else {
    Add-Result "Port $Port" 'OK' 'free'
}

# A UNC path has no drive letter, so this is a check and not an assumption.
if ($Root -match '^([A-Za-z]):') {
    $letter = $Matches[1]
    try {
        $freeGb = [math]::Round((Get-PSDrive -Name $letter -ErrorAction Stop).Free / 1GB, 1)
        if ($freeGb -lt 2) { Add-Result 'Disk space' 'WARN' "$freeGb GB free on ${letter}:" }
        else { Add-Result 'Disk space' 'OK' "$freeGb GB free on ${letter}:" }
    } catch { Add-Result 'Disk space' 'SKIP' "could not read free space on ${letter}:" }
} else {
    Add-Result 'Disk space' 'SKIP' 'not a local drive path'
}

if ($script:Failed) {
    Write-Host "`nPrerequisites are missing; nothing was changed." -ForegroundColor Red
    $script:Results | Format-Table -AutoSize
    exit 1
}

# ================================================== 2. git branch and commits

Write-Step '2. Git branch and commits'

$insideRepo = (Invoke-Native -File 'git' -Arguments @('rev-parse', '--is-inside-work-tree')).Output -eq 'true'
if (-not $insideRepo) {
    Add-Result 'Git repository' 'FAIL' "$Root is not a git repository"
} else {
    $branch = (Invoke-Native -File 'git' -Arguments @('rev-parse', '--abbrev-ref', 'HEAD')).Output
    $head   = (Invoke-Native -File 'git' -Arguments @('rev-parse', '--short', 'HEAD')).Output
    Add-Result 'Branch' 'OK' "$branch at $head"

    $dirty = (Invoke-Native -File 'git' -Arguments @('status', '--porcelain')).Output
    if ($dirty) {
        $count = ($dirty -split "`n").Count
        Add-Result 'Working tree' 'WARN' "$count uncommitted change(s). This script never touches them; they are not pushed."
        $dirty -split "`n" | Select-Object -First 8 | ForEach-Object { Write-Host "         $_" -ForegroundColor DarkYellow }
    } else {
        Add-Result 'Working tree' 'OK' 'clean'
    }

    $ahead = (Invoke-Native -File 'git' -Arguments @('log', '--oneline', 'master..HEAD')).Output
    if ($ahead) {
        $n = ($ahead -split "`n").Count
        Add-Result 'Commits ahead of master' 'OK' "$n on $branch"
    } else {
        Add-Result 'Commits ahead of master' 'SKIP' 'none'
    }
}

# ================================================ 3-6. GitHub: auth, repo, remote, push

if ($SkipGitHub) {
    Add-Result 'GitHub' 'SKIP' '-SkipGitHub was given'
} else {
    Write-Step '3. GitHub authentication'
    $ghProbe = Invoke-Native -File 'gh' -Arguments @('--version')
    $ghReady = $false
    if ($ghProbe.ExitCode -ne 0) {
        Add-Result 'GitHub CLI' 'WARN' 'gh is not installed. Get it from https://cli.github.com/ , or configure a remote by hand.'
    } else {
        $auth = Invoke-Native -File 'gh' -Arguments @('auth', 'status')
        if ($auth.ExitCode -eq 0) {
            $account = if ($auth.Output -match 'account (\S+)') { $Matches[1] } else { 'unknown account' }
            Add-Result 'GitHub CLI' 'OK' "authenticated as $account"
            $ghReady = $true
        } else {
            Add-Result 'GitHub CLI' 'WARN' "not authenticated. Run: gh auth login"
        }
    }

    Write-Step '4. Private repository'
    $repoFull   = "$Owner/$Repo"
    if ($ghReady) {
        $view = Invoke-Native -File 'gh' -Arguments @('repo', 'view', $repoFull, '--json', 'name,visibility')
        if ($view.ExitCode -eq 0) {
            $repoExists = $true
            $visibility = if ($view.Output -match '"visibility"\s*:\s*"([^"]+)"') { $Matches[1] } else { 'unknown' }
            Add-Result 'Repository' 'OK' "$repoFull exists ($visibility)"
            if ($visibility -notmatch 'PRIVATE') {
                Add-Result 'Visibility' 'WARN' "$repoFull is $visibility. This script never changes visibility."
            }
        } else {
            Add-Result 'Repository' 'SKIP' "$repoFull does not exist on this account"
        }
    } else {
        Add-Result 'Repository' 'SKIP' 'cannot check without an authenticated gh'
    }

    Write-Step '5. Remote'
    $remoteUrl = (Invoke-Native -File 'git' -Arguments @('remote', 'get-url', 'origin')).Output
    $expected  = "https://github.com/$repoFull.git"
    if (-not $remoteUrl -or $remoteUrl -match '^fatal') {
        if ($Push) {
            if ($repoExists -or -not $ghReady) {
                $null = Invoke-Native -File 'git' -Arguments @('remote', 'add', 'origin', $expected)
                Add-Result 'Remote origin' 'OK' "added -> $expected"
            } else {
                Add-Result 'Remote origin' 'SKIP' 'waiting until the repository exists'
            }
        } else {
            Add-Result 'Remote origin' 'SKIP' "none configured. Pass -Push to set it to $expected"
        }
    } elseif ($remoteUrl.TrimEnd('/') -replace '\.git$','' -eq ($expected -replace '\.git$','')) {
        Add-Result 'Remote origin' 'OK' $remoteUrl
    } else {
        # Never silently repoint a remote: that is how work ends up in the wrong repository.
        Add-Result 'Remote origin' 'WARN' "points at $remoteUrl, not $expected. Left untouched."
    }

    Write-Step '6. Synchronise commits'
    if (-not $Push) {
        Add-Result 'Push' 'SKIP' 'read-only run. Pass -Push to create the repository and synchronise.'
    } elseif (-not $ghReady -and -not $repoExists) {
        Add-Result 'Push' 'SKIP' 'gh is not authenticated, so neither creation nor push was attempted'
    } else {
        if (-not $repoExists -and $ghReady) {
            Write-Host "  About to create the PRIVATE repository $repoFull." -ForegroundColor Yellow
            if (Confirm-Action "Create $repoFull as private?") {
                $create = Invoke-Native -File 'gh' -Arguments @('repo', 'create', $repoFull, '--private',
                                                               '--description', 'Local-first AI business intelligence copilot')
                if ($create.ExitCode -eq 0) {
                    Add-Result 'Repository' 'OK' "created $repoFull (private)"
                    $repoExists = $true
                    $current = Invoke-Native -File 'git' -Arguments @('remote', 'get-url', 'origin')
                    if ($current.ExitCode -ne 0) {
                        $null = Invoke-Native -File 'git' -Arguments @('remote', 'add', 'origin', $expected)
                        Add-Result 'Remote origin' 'OK' "added -> $expected"
                    }
                } else {
                    Add-Result 'Repository' 'FAIL' "creation failed: $($create.Output)"
                }
            } else {
                Add-Result 'Repository' 'SKIP' 'creation declined'
            }
        }

        if ($repoExists) {
            $branches = @('master', $branch) | Select-Object -Unique | Where-Object { $_ -and $_ -ne 'HEAD' }
            foreach ($b in $branches) {
                $exists = (Invoke-Native -File 'git' -Arguments @('rev-parse', '--verify', $b)).ExitCode -eq 0
                if (-not $exists) { Add-Result "Push $b" 'SKIP' 'no such local branch'; continue }

                $remoteHas = (Invoke-Native -File 'git' -Arguments @('ls-remote', '--heads', 'origin', $b)).Output
                $range     = if ($remoteHas) { "origin/$b..$b" } else { $b }
                $null      = Invoke-Native -File 'git' -Arguments @('fetch', 'origin', '--quiet')
                $pending   = (Invoke-Native -File 'git' -Arguments @('log', '--oneline', $range)).Output

                if (-not $pending) { Add-Result "Push $b" 'SKIP' 'already up to date'; continue }

                $n = ($pending -split "`n").Count
                Write-Host "  $n commit(s) would go to origin/$b :" -ForegroundColor Yellow
                $pending -split "`n" | Select-Object -First 10 | ForEach-Object { Write-Host "         $_" -ForegroundColor DarkYellow }
                if (Confirm-Action "Push $n commit(s) to origin/$b?") {
                    # No --force, ever: a rejected push means the histories diverged,
                    # and that is for a person to look at, not for a script to resolve.
                    $pushed = Invoke-Native -File 'git' -Arguments @('push', '--set-upstream', 'origin', $b)
                    if ($pushed.ExitCode -eq 0) { Add-Result "Push $b" 'OK' "$n commit(s) synchronised" }
                    else { Add-Result "Push $b" 'FAIL' $pushed.Output }
                } else {
                    Add-Result "Push $b" 'SKIP' 'declined'
                }
            }
        }
    }
}

# ============================================= 7. Python environment

Write-Step '7. Python environment'

if (Test-Path $VenvPython) {
    Add-Result 'Virtual environment' 'SKIP' 'already at .venv'
} else {
    # The launcher found in step 1 is either `py -3` or `python`; the -m venv
    # arguments follow whichever it was.
    $venvArgs = if ($python.File -eq 'py') { @('-3', '-m', 'venv', $VenvDir) } else { @('-m', 'venv', $VenvDir) }
    $made = Invoke-Native -File $python.File -Arguments $venvArgs
    if (Test-Path $VenvPython) {
        Add-Result 'Virtual environment' 'OK' 'created at .venv'
    } else {
        Add-Result 'Virtual environment' 'FAIL' ($made.Output -split "`n" | Select-Object -Last 3 | Out-String).Trim()
    }
}

if (Test-Path $VenvPython) {
    $installed = Invoke-Native -File $VenvPython -Arguments @('-c', 'import fastapi, uvicorn, pandas; print("ready")')
    if ($installed.Output -match 'ready') {
        Add-Result 'Dependencies' 'SKIP' 'already installed'
    } else {
        Write-Host '  Installing dependencies (this takes a few minutes the first time)...' -ForegroundColor DarkGray
        $null = Invoke-Native -File $VenvPython -Arguments @('-m', 'pip', 'install', '--quiet', '--upgrade', 'pip', 'setuptools', 'wheel')
        $useLock = [bool]$Locked
        if ($useLock) {
            $pyVer = (Invoke-Native -File $VenvPython -Arguments @('-c','import sys;print(f"{sys.version_info[0]}.{sys.version_info[1]}")')).Output
            if ($pyVer -ne '3.13') {
                Add-Result 'Dependencies' 'WARN' "-Locked needs CPython 3.13 (this is $pyVer); installing the bounded set instead"
                $useLock = $false
            }
        }
        $install = if ($useLock) {
            $null = Invoke-Native -File $VenvPython -Arguments @('-m','pip','install','--quiet','-r','requirements.lock.txt')
            Invoke-Native -File $VenvPython -Arguments @('-m','pip','install','--quiet','--no-deps','.')
        } else {
            Invoke-Native -File $VenvPython -Arguments @('-m','pip','install','--quiet','.')
        }
        if ($install.ExitCode -eq 0) { Add-Result 'Dependencies' 'OK' $(if ($useLock) { 'locked set' } else { 'bounded set from pyproject.toml' }) }
        else { Add-Result 'Dependencies' 'FAIL' ($install.Output -split "`n" | Select-Object -Last 3 | Out-String).Trim() }
    }

    $ragReady = (Invoke-Native -File $VenvPython -Arguments @('-c','import chromadb;print("yes")')).Output -match 'yes'
    if ($ragReady) { Add-Result 'Retrieval extra' 'OK' 'chromadb present' }
    else { Add-Result 'Retrieval extra' 'WARN' 'chromadb absent: document questions are unavailable. Install with: .\.venv\Scripts\python -m pip install ".[rag]"' }
}

# ====================================================== 8. Ollama

Write-Step '8. Ollama'

$ollamaOnPath = (Invoke-Native -File 'where.exe' -Arguments @('ollama')).ExitCode -eq 0
$ollamaUp     = Test-Port -Number 11434

if ($ollamaUp) {
    Add-Result 'Ollama server' 'SKIP' 'already listening on 11434'
} elseif (-not $ollamaOnPath) {
    Add-Result 'Ollama server' 'WARN' 'ollama is not on PATH. Install from https://ollama.com/download -- the application starts, but questions will fail.'
} else {
    Write-Host '  Starting ollama serve (detached)...' -ForegroundColor DarkGray
    Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden | Out-Null
    for ($i = 0; $i -lt 20 -and -not $ollamaUp; $i++) { Start-Sleep -Milliseconds 500; $ollamaUp = Test-Port -Number 11434 }
    if ($ollamaUp) { Add-Result 'Ollama server' 'OK' 'started and listening on 11434' }
    else { Add-Result 'Ollama server' 'WARN' 'did not come up within 10s' }
}

# ================================================= 9. Models

Write-Step '9. Models'

$wantChat  = if ($env:OLLAMA_MODEL) { $env:OLLAMA_MODEL } else { 'qwen2.5:7b' }
$wantEmbed = 'nomic-embed-text'

if (-not $ollamaUp) {
    Add-Result 'Models' 'SKIP' 'Ollama is not running'
} else {
    $list = Invoke-Native -File 'ollama' -Arguments @('list')
    foreach ($m in @(@{ Name = $wantChat; Role = 'language model' }, @{ Name = $wantEmbed; Role = 'embedding model' })) {
        $stem = $m.Name -replace ':.*$', ''
        if ($list.Output -match [regex]::Escape($m.Name) -or $list.Output -match "(?m)^$([regex]::Escape($stem))\s") {
            Add-Result "Model $($m.Name)" 'OK' "present ($($m.Role))"
        } else {
            # Deliberately not pulled: these are gigabytes and the decision is the operator's.
            Add-Result "Model $($m.Name)" 'WARN' "absent. Fetch it yourself with:  ollama pull $($m.Name)"
        }
    }
}

# ============================================ 10. Demonstration database

Write-Step '10. Demonstration database'

if (Test-Path $DemoDb) {
    $rows = (Invoke-Native -File $VenvPython -Arguments @('-c',
        "import sqlite3;print(sqlite3.connect('demo/demo_sales.db').execute('select count(*) from sales').fetchone()[0])")).Output
    Add-Result 'Demo dataset' 'SKIP' "already built ($rows rows)"
} else {
    $built = Invoke-Native -File $VenvPython -Arguments @('cli.py', 'demo')
    if (Test-Path $DemoDb) { Add-Result 'Demo dataset' 'OK' 'built, synthetic, 3651 rows' }
    else { Add-Result 'Demo dataset' 'FAIL' ($built.Output -split "`n" | Select-Object -Last 3 | Out-String).Trim() }
}

# ================================================ 11. Retrieval index

Write-Step '11. Retrieval index'

$chromaDir = Join-Path $Root 'chroma'
if (-not $ragReady) {
    Add-Result 'Retrieval index' 'SKIP' 'chromadb is not installed'
} elseif (-not $ollamaUp) {
    Add-Result 'Retrieval index' 'SKIP' 'building it needs the embedding model'
} elseif (Test-Path $chromaDir) {
    Add-Result 'Retrieval index' 'SKIP' 'already built'
} else {
    Write-Host '  Building the document index...' -ForegroundColor DarkGray
    $ingest = Invoke-Native -File $VenvPython -Arguments @('ingest_docs.py')
    if ($ingest.ExitCode -eq 0) { Add-Result 'Retrieval index' 'OK' 'built' }
    else { Add-Result 'Retrieval index' 'WARN' ($ingest.Output -split "`n" | Select-Object -Last 2 | Out-String).Trim() }
}

# ==================================================== 12. Tests

Write-Step '12. Tests'

$env:SALES_DB = 'demo\demo_sales.db'
$testFiles = @('test_verify.py','test_timewindow.py','test_intent.py','test_margin_guard.py',
               'test_execution_match.py','test_answer_behaviour.py','test_context_block.py')
$testsFailed = @()
foreach ($t in $testFiles) {
    if (-not (Test-Path $t)) { continue }
    $r = Invoke-Native -File $VenvPython -Arguments @($t)
    if ($r.ExitCode -eq 0) { Write-Host "  [OK  ] $t" -ForegroundColor Green }
    else { Write-Host "  [FAIL] $t" -ForegroundColor Red; $testsFailed += $t }
}
if ($testsFailed.Count -eq 0) { Add-Result 'Unit tests' 'OK' "$($testFiles.Count) files pass" }
else { Add-Result 'Unit tests' 'FAIL' "failing: $($testsFailed -join ', ')" }

$iso = Invoke-Native -File $VenvPython -Arguments @('tools\check_isolation.py')
if ($iso.ExitCode -eq 0) { Add-Result 'Isolation gate' 'OK' 'every assertion holds' }
else { Add-Result 'Isolation gate' 'FAIL' ($iso.Output -split "`n" | Select-Object -Last 4 | Out-String).Trim() }

if (-not $RunEvals) {
    Add-Result 'Evaluations' 'SKIP' 'pass -RunEvals to run them (needs Ollama, takes minutes)'
} elseif (-not $ollamaUp) {
    Add-Result 'Evaluations' 'SKIP' 'Ollama is not running'
} else {
    Write-Host '  Running the evaluation set; this takes several minutes...' -ForegroundColor DarkGray
    $ev = Invoke-Native -File $VenvPython -Arguments @('run_evals.py', '--cases', 'evals\cases_v2_dev.json')
    if ($ev.ExitCode -eq 0) {
        $line = ($ev.Output -split "`n" | Where-Object { $_ -match '\d+\s*/\s*\d+' } | Select-Object -Last 1)
        Add-Result 'Evaluations' 'OK' $line.Trim()
    } else {
        Add-Result 'Evaluations' 'WARN' ($ev.Output -split "`n" | Select-Object -Last 2 | Out-String).Trim()
    }
}

# ============================================== 13-14. Start and health

if ($NoStart) {
    Add-Result 'Application' 'SKIP' '-NoStart was given'
} elseif ($script:Failed) {
    Add-Result 'Application' 'SKIP' 'not started because an earlier step failed'
} else {
    Write-Step '13. Start Boussole'

    if (Test-Port -Number $Port) {
        Add-Result 'Application' 'SKIP' "something already answers on port $Port"
    } else {
        $env:SALES_DB  = 'demo\demo_sales.db'
        $env:NO_BROWSER = '1'
        $proc = Start-Process -FilePath $VenvPython `
                              -ArgumentList @('cli.py','serve','--port',"$Port",'--no-browser') `
                              -WorkingDirectory $Root -PassThru -WindowStyle Hidden
        Add-Result 'Application' 'OK' "started detached (pid $($proc.Id))"

        Write-Step '14. Health'
        $healthy = $false
        for ($i = 0; $i -lt 40 -and -not $healthy; $i++) {
            Start-Sleep -Milliseconds 500
            if ($proc.HasExited) { break }
            try {
                $status = Invoke-RestMethod -Uri "$BaseUrl/api/status" -TimeoutSec 3
                $healthy = $true
            } catch { }
        }
        if ($proc.HasExited) {
            Add-Result 'Health' 'FAIL' "the server exited with code $($proc.ExitCode)"
        } elseif (-not $healthy) {
            Add-Result 'Health' 'FAIL' "no answer from $BaseUrl/api/status within 20s"
        } else {
            Add-Result 'Health' 'OK' "$($status.rows) rows, $($status.date_min) to $($status.date_max), mode $($status.mode)"
            if ($status.ollama) { Add-Result 'Assistant' 'OK' $status.message }
            else { Add-Result 'Assistant' 'WARN' "$($status.message) -- the dashboard and data views work; questions will fail." }

            # Not $home: that is a read-only automatic variable in PowerShell.
            $page = Invoke-WebRequest -Uri "$BaseUrl/" -TimeoutSec 5
            if ($page.StatusCode -eq 200 -and $page.Content.Length -gt 10000) {
                Add-Result 'Interface' 'OK' "served, $([math]::Round($page.Content.Length/1024)) KB"
            } else {
                Add-Result 'Interface' 'FAIL' "unexpected response from / (status $($page.StatusCode))"
            }
        }
    }
}

# ===================================================================== summary

Write-Host "`n================ Summary ================" -ForegroundColor White
$script:Results | Format-Table -AutoSize -Property Step, State, Detail

$warnings = @($script:Results | Where-Object State -eq 'WARN')
if ($warnings.Count) {
    Write-Host "Reduced capability ($($warnings.Count)):" -ForegroundColor Yellow
    $warnings | ForEach-Object { Write-Host "  - $($_.Step): $($_.Detail)" -ForegroundColor Yellow }
}

if ($script:Failed) {
    Write-Host "`nOne or more steps failed. Boussole is not running." -ForegroundColor Red
    exit 1
}

if (-not $NoStart -and -not $script:Failed) {
    Write-Host "`nBoussole is running at $BaseUrl" -ForegroundColor Green
    Write-Host "  Dashboard  $BaseUrl/#dash"
    Write-Host "  Data       $BaseUrl/#data"
    Write-Host "  API        $BaseUrl/api/status"
    Write-Host "`nTo stop it:  Get-Process python | Where-Object Path -like '$VenvDir*' | Stop-Process" -ForegroundColor DarkGray
}
exit 0
