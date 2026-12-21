# bootstrap.ps1 - Scriba first-run environment and launcher.
#
# Scriba is a local transcription app with optional GPU engines. The installer
# deliberately does not freeze PyTorch/NeMo: this bootstrap creates a per-user
# virtual environment, installs the base package plus the CUDA/NVIDIA extras
# that are appropriate, then starts the CLI or web UI.
#
# ASCII-only by rule. Run from a per-user install; no elevation is required.

[CmdletBinding()]
param(
    [switch]$Nvidia,
    [switch]$SkipInstall,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ScriptArgs
)

$ErrorActionPreference = 'Stop'

$AppName = 'Scriba'
$Root = $PSScriptRoot
$DataDir = Join-Path $env:LOCALAPPDATA 'Scriba'
$LogDir = Join-Path $DataDir 'logs'
$LogPath = Join-Path $LogDir 'bootstrap.log'
$VenvDir = Join-Path $DataDir 'venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Write-Log {
    param([string]$Message)
    $line = '{0} {1}' -f (Get-Date).ToUniversalTime().ToString('o'), $Message
    Write-Host $line
    try { Add-Content -LiteralPath $LogPath -Value $line -Encoding ASCII } catch { }
}

function Fail {
    param([string]$Message)
    Write-Log "ERROR: $Message"
    Write-Host ''
    Write-Host "Scriba failed: $Message" -ForegroundColor Red
    Write-Host "Log: $LogPath" -ForegroundColor Yellow
    exit 1
}

function Find-Python {
    foreach ($name in @('python', 'python3', 'py')) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if (-not $cmd) { continue }
        try {
            $version = & $cmd.Source --version 2>&1
            if ($version -match 'Python (\d+)\.(\d+)') {
                $major = [int]$Matches[1]
                $minor = [int]$Matches[2]
                if ($major -gt 3 -or ($major -eq 3 -and $minor -ge 11)) {
                    return $cmd.Source
                }
            }
        } catch {
            continue
        }
    }
    return $null
}

function Install-Python {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if (-not $winget) { return $false }
    Write-Log 'Python 3.11+ not found; attempting winget install of Python 3.12...'
    & $winget.Source install --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements -e --silent
    if ($LASTEXITCODE -ne 0) { return $false }
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
    return $true
}

# Single-instance guard: one bootstrap/server at a time per user.
$mutex = New-Object System.Threading.Mutex($false, 'Local\Scriba-SingleInstance')
$hasMutex = $false
try { $hasMutex = $mutex.WaitOne(0) } catch { $hasMutex = $false }
if (-not $hasMutex) {
    Write-Log 'Another Scriba instance is already running; exiting.'
    exit 0
}

try {
    $python = Find-Python
    if (-not $python) {
        if (-not (Install-Python)) { Fail 'Python 3.11+ is required and could not be installed automatically.' }
        $python = Find-Python
    }
    if (-not $python) { Fail 'Python 3.11+ was not found on PATH after installation.' }
    Write-Log "Using Python: $python"

    if (-not $SkipInstall -or -not (Test-Path -LiteralPath $VenvPython)) {
        if (-not (Test-Path -LiteralPath $VenvDir)) {
            Write-Log 'Creating per-user virtual environment...'
            & $python -m venv $VenvDir
            if ($LASTEXITCODE -ne 0) { Fail "venv creation failed with exit code $LASTEXITCODE." }
        }

        Write-Log 'Upgrading pip/wheel...'
        & $VenvPython -m pip install --upgrade pip wheel --quiet
        if ($LASTEXITCODE -ne 0) { Fail 'pip upgrade failed.' }

        $extras = @()
        if ($Nvidia) { $extras += 'nvidia' }
        $hasGpu = $false
        if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
            $hasGpu = $true
            if (-not $Nvidia -and -not ($extras -contains 'cuda')) { $extras += 'cuda' }
        }

        $extraArg = if ($extras.Count -gt 0) { ".[$($extras -join ',')]" } else { '.' }
        Write-Log "Installing Scriba from $Root (extra: $extraArg)..."
        Push-Location $Root
        try {
            & $VenvPython -m pip install -e $extraArg
            if ($LASTEXITCODE -ne 0) { Fail "pip install failed with exit code $LASTEXITCODE." }
        } finally {
            Pop-Location
        }
    }

    Write-Log 'Verifying Scriba import...'
    & $VenvPython -m scriba --version
    if ($LASTEXITCODE -ne 0) { Fail 'Scriba --version selftest failed.' }

    if ($ScriptArgs.Count -gt 0) {
        Write-Log "Running: scriba $($ScriptArgs -join ' ')"
        & $VenvPython -m scriba @ScriptArgs
        exit $LASTEXITCODE
    }

    Write-Log 'Starting Scriba web UI...'
    & $VenvPython -m scriba
    exit $LASTEXITCODE
}
finally {
    if ($hasMutex) {
        try { $mutex.ReleaseMutex() } catch { }
    }
    $mutex.Dispose()
}