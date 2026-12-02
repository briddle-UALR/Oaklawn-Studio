# Runs Oaklawn Studio on loopback. Use -NoBrowser for local smoke tests.
param([switch]$NoBrowser, [ValidateRange(1024, 65535)][int]$Port = 8501)

$ErrorActionPreference = 'Stop'
$localRoot = Join-Path $env:LOCALAPPDATA 'OaklawnTabNet'
$venv = Join-Path $localRoot 'venv'
$python = Join-Path $venv 'Scripts\python.exe'
$entry = Join-Path $PSScriptRoot 'web\app.py'
$url = "http://127.0.0.1:$port"

function Test-Studio {
    try {
        $health = Invoke-RestMethod "$url/health" -TimeoutSec 2
        return $health.ok -eq $true -and $health.app -eq 'Oaklawn Studio'
    } catch {
        return $false
    }
}

$mutex = [Threading.Mutex]::new($false, "Local\OaklawnStudio-$Port")
$ownsMutex = $false
try {
    try {
        $ownsMutex = $mutex.WaitOne([TimeSpan]::FromSeconds(120))
    } catch [Threading.AbandonedMutexException] {
        $ownsMutex = $true
    }
    if (-not $ownsMutex) { throw 'Another Studio launcher is still starting.' }

    if (-not (Test-Studio)) {
        if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
            throw "Port $port is already in use. Close the application using it before starting Studio."
        }
        if (-not (Test-Path -LiteralPath $python)) {
            if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
                throw 'Install Python 3.11 with the Windows Python launcher, then try again.'
            }
            & py -3.11 -m venv $venv
            if ($LASTEXITCODE -ne 0) { throw "Could not create the Python environment in $venv." }
            & $python -m pip install --quiet -r (Join-Path $PSScriptRoot 'requirements.txt')
            if ($LASTEXITCODE -ne 0) { throw 'Could not install the pinned Studio requirements.' }
        }

        $logDir = Join-Path $localRoot 'logs'
        New-Item -ItemType Directory -Path $logDir -Force | Out-Null
        $stderr = Join-Path $logDir "studio.$Port.stderr.log"
        $stdout = Join-Path $logDir "studio.$Port.stdout.log"
        $env:OAKLAWN_STUDIO_PORT = [string]$port
        $env:PYTHONDONTWRITEBYTECODE = '1'
        $server = Start-Process -FilePath $python -ArgumentList ('"{0}"' -f $entry) -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru -RedirectStandardError $stderr -RedirectStandardOutput $stdout
        $ready = $false
        foreach ($attempt in 1..30) {
            if (Test-Studio) { $ready = $true; break }
            if ($server.HasExited) { break }
            Start-Sleep -Seconds 1
        }
        if (-not $ready) { throw "Studio did not start. Check $stderr for the error." }
    }
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}

Write-Host "Oaklawn Studio is ready at $url"
if (-not $NoBrowser) { Start-Process $url }
