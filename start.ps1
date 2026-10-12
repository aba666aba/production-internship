# =====================================================================
#  start.ps1 - one-click launcher for the paper-QA assistant
#              (Ollama backend + Streamlit frontend)
#
#  Usage (open PowerShell in the folder containing this file):
#     .\start.ps1                  # default port 8501
#     .\start.ps1 -Port 8600       # use another port
#     .\start.ps1 -Warmup 7b       # warm up qwen2.5:7b so the first ask is fast
#     .\start.ps1 -NoOllama        # skip Ollama (already running elsewhere)
#     .\start.ps1 -Restart         # free the port first, then start
#
#  If the shell blocks the script, run once:
#     Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#
#  This file is intentionally PURE ASCII: Windows PowerShell 5.1 reads .ps1
#  files as ANSI/GBK, which mangles non-ASCII text and breaks parsing.
# =====================================================================

[CmdletBinding()]
param(
    [int]$Port = 0,
    [string]$Warmup = '',
    [switch]$NoOllama,
    [switch]$Restart,
    [string]$Python = ''
)

$ErrorActionPreference = 'Continue'

# ---------- 0. Work from the folder that contains this script ----------
# NOTE: use $PSCommandPath, not $PSScriptRoot / $MyInvocation.MyCommand.Path.
#   - $PSScriptRoot is shadowed by the numeric parameter $Port ("PSS<port>"),
#     which silently becomes $null in Windows PowerShell 5.1.
#   - $MyInvocation.MyCommand.Path is also unreliable when launched with -File.
$Root = if ($PSCommandPath) {
    Split-Path -Parent $PSCommandPath
} elseif ($PSScriptRoot) {
    $PSScriptRoot
} else {
    (Get-Location).Path
}

function Say([string]$m)  { Write-Host $m }
function Ok([string]$m)   { Write-Host $m -ForegroundColor Green }
function Warn([string]$m) { Write-Host $m -ForegroundColor Yellow }
function Fail([string]$m) { Write-Host $m -ForegroundColor Red; exit 1 }

# ---------- 1. Locate the code folder ----------
# CRITICAL: this file must stay PURE ASCII. Windows PowerShell 5.1 reads .ps1
# files as ANSI/GBK, so any non-ASCII *literal* inside the script (e.g. a
# hard-coded Chinese folder name) is mangled and Test-Path fails on it.
# Measured on this machine: the literal 'F:\WorkSpace\<chinese>' became
# 'F:\WorkSpace\<mojibake>' and reported "exists = False", while
# Get-ChildItem listed the real name correctly.
# Therefore: never hard-code a non-ASCII path here - DISCOVER it at runtime,
# because names returned by Get-ChildItem are read from the filesystem and are
# correct regardless of the script's own encoding.

function Test-CodeRoot([string]$dir) {
    if (-not $dir) { return $false }
    return (Test-Path (Join-Path $dir 'src\frontend\app.py') -PathType Leaf)
}
function Find-CodeRootUnder([string]$base, [int]$maxDepth) {
    if (Test-CodeRoot $base) { return $base }
    if ($maxDepth -le 0) { return $null }
    foreach ($d in @(Get-ChildItem $base -Directory -ErrorAction SilentlyContinue)) {
        $name = $d.Name
        if ($name -eq '.git' -or $name -eq 'other' -or $name -like '.pytest*' -or $name -like '.*') { continue }
        $found = Find-CodeRootUnder $d.FullName ($maxDepth - 1)
        if ($found) { return $found }
    }
    return $null
}

$CodeDir = $null
if ($env:SR_CODE_DIR -and (Test-CodeRoot $env:SR_CODE_DIR)) { $CodeDir = $env:SR_CODE_DIR }
if (-not $CodeDir) {
    # Script sits next to the code folder (usual delivery layout), or inside it.
    $CodeDir = Find-CodeRootUnder $Root 3
}
if (-not $CodeDir) {
    Fail "[X] Cannot find the code folder (needs src\frontend\app.py). Searched under: $Root"
}

$AppEntry = Join-Path $CodeDir 'src\frontend\app.py'
Say "[OK] code folder: $CodeDir"

# ---------- 2. Locate a usable Python interpreter ----------
if (-not $Python) { $Python = $env:SR_PYTHON }
if (-not $Python -or -not (Test-Path $Python)) {
    $cands = @()
    $cands += (Join-Path $CodeDir '.venv\Scripts\python.exe')
    $cands += 'D:\Python\python.exe'
    $found = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($found) { $cands += $found.Source }
    $cands = $cands | Where-Object { $_ -and (Test-Path $_) } | Select-Object -Unique
    foreach ($c in $cands) {
        $probe = & $c -c "import streamlit, torch; print('ok')" 2>&1
        if ($probe -match 'ok') { $Python = $c; break }
    }
}
if (-not $Python -or -not (Test-Path $Python)) {
    Fail "[X] No usable Python found (must have requirements.txt installed). Use -Python <path> or set SR_PYTHON."
}
$pyVer = (& $Python -c "import sys;print(sys.version.split()[0])")
Say "[OK] python: $Python ($pyVer)"

# ---------- 3. Resolve the port and make sure it is free ----------
if ($Port -le 0) { $Port = [int]($env:SR_FRONTEND_PORT); if ($Port -le 0) { $Port = 8501 } }

function Get-ListeningPid([int]$p) {
    $conn = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
    if ($conn) { return ($conn | Select-Object -ExpandProperty OwningProcess -Unique) }
    return $null
}

if ($Restart) {
    $busy = Get-ListeningPid $Port
    if ($busy) {
        foreach ($procId in $busy) {
            $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
            Warn "[!] -Restart: killing PID $procId ($($proc.ProcessName)) on port $Port"
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Seconds 2
    }
}

# Returns the process command line, or "" when unavailable.
function Get-CmdLine([int]$procId) {
    try {
        $p = Get-CimInstance Win32_Process -Filter "ProcessId=$procId" -ErrorAction Stop
        if ($p -and $p.CommandLine) { return [string]$p.CommandLine }
    } catch { }
    return ""
}

# True when the given process is THIS app: a Streamlit run of our own entry point.
# Matching the entry path (not just the process name) is what makes it safe to
# take the port over - we never terminate an unrelated program that merely
# happens to hold the port.
function Test-IsOurApp([int]$procId, [string]$entryPath) {
    $cl = Get-CmdLine $procId
    if (-not $cl) { return $false }
    if ($cl -notmatch 'streamlit') { return $false }
    return ($cl -like "*$entryPath*") -or ($cl -match 'frontend[\\/]app\.py')
}

$busyNow = Get-ListeningPid $Port
if ($null -ne $busyNow -and -not $Restart) {
    # Auto-takeover: by far the most common cause is a previous instance that was
    # never shut down, so restarting it automatically avoids needless friction.
    # The decision is deliberately NON-interactive (no Read-Host): Read-Host
    # behaves inconsistently when stdin is redirected or the window is hidden,
    # which once made the launcher silently choose "cancel".
    $holderIds = @($busyNow)
    $ours = @()
    foreach ($procId in $holderIds) {
        if (Test-IsOurApp $procId $AppEntry) { $ours += $procId }
    }

    if ($ours.Count -gt 0 -and $ours.Count -eq $holderIds.Count) {
        Warn "[!] A previous instance of this app is still running on port $Port (PID $($ours -join ','))."
        Warn "    Stopping it automatically to start a fresh instance."
        foreach ($procId in $ours) {
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
        }

        # Poll until the port is really free.
        # NOTE: never test this with `@(Get-ListeningPid $p).Count -eq 0` - a
        # function that executes `return $null` yields @($null) whose Count is 1,
        # so the count test reported "still occupied" even when the port was free
        # and the launcher spun for the whole timeout. Compare against $null.
        $freed = $false
        for ($i = 0; $i -lt 40; $i++) {
            if ($null -eq (Get-ListeningPid $Port)) { $freed = $true; break }
            Start-Sleep -Milliseconds 500
        }
        if (-not $freed) {
            Fail "[X] Port $Port is still occupied after stopping the old instance."
        }
        Ok "[OK] previous instance stopped, port $Port is free"
    } else {
        # Unknown holder: refuse rather than risk killing someone else's process.
        $names = ($holderIds | ForEach-Object { "PID $_ (" + (Get-Process -Id $_ -ErrorAction SilentlyContinue).ProcessName + ")" }) -join ', '
        Fail "[X] Port $Port is held by $names, which is not this app. Not touching it. Use -Port, or -Restart to force."
    }
}

# The in-app stop button uses this to identify its own process.
$env:SR_FRONTEND_PORT = "$Port"

# ---------- 4. Start Ollama if needed ----------
$OllamaUrl  = if ($env:OLLAMA_BASE_URL) { $env:OLLAMA_BASE_URL } else { 'http://127.0.0.1:11434' }

function Test-Ollama {
    try {
        $r = Invoke-RestMethod ($OllamaUrl.TrimEnd('/') + '/api/tags') -TimeoutSec 3
        return ($null -ne $r)
    } catch { return $false }
}

if (-not $NoOllama) {
    if (Test-Ollama) {
        Ok "[OK] Ollama already running: $OllamaUrl"
    } else {
        $exe = (Get-Command ollama -ErrorAction SilentlyContinue).Source
        if (-not $exe) {
            foreach ($c in @("$env:LOCALAPPDATA\Programs\Ollama\ollama.exe", 'C:\Program Files\Ollama\ollama.exe')) {
                if (Test-Path $c) { $exe = $c; break }
            }
        }
        if (-not $exe) {
            Warn "[!] ollama.exe not found; skipping. Add -NoOllama to silence this."
        } else {
            $logDir = Join-Path $CodeDir 'data\logs'
            New-Item -ItemType Directory -Force -Path $logDir | Out-Null
            Say "[..] starting Ollama ..."
            Start-Process -FilePath $exe -ArgumentList 'serve' -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $logDir 'ollama.log') `
                -RedirectStandardError  (Join-Path $logDir 'ollama.err.log')
            $ready = $false
            for ($i = 0; $i -lt 30; $i++) {
                Start-Sleep -Milliseconds 500
                if (Test-Ollama) { $ready = $true; break }
            }
            if ($ready) { Ok "[OK] Ollama ready: $OllamaUrl" }
            else { Warn "[!] Ollama did not respond within 15s; the app will degrade to offline retrieval." }
        }
    }
} else {
    Say "[--] Ollama start skipped (-NoOllama)"
}

# ---------- 5. Optional model warm-up ----------
if ($Warmup) {
    $model = switch ($Warmup.ToLower()) {
        '7b'    { 'qwen2.5:7b' }
        '1.5b'  { 'qwen2.5:1.5b' }
        default { $Warmup }
    }
    Say "[..] warming up model $model ..."
    try {
        $body = @{ model = $model; prompt = 'hi'; stream = $false; options = @{ num_predict = 4 } } | ConvertTo-Json -Depth 5
        $t0 = Get-Date
        Invoke-RestMethod -Uri ($OllamaUrl.TrimEnd('/') + '/api/generate') -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 300 | Out-Null
        $secs = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
        Ok "[OK] warm-up done in $secs s"
    } catch {
        Warn "[!] warm-up failed (harmless): $($_.Exception.Message)"
    }
}

# ---------- 6. Start the frontend in the foreground (Ctrl+C to stop) ----------
Say ""
Ok  "======================================================"
Ok  "   URL:     http://127.0.0.1:$Port"
Ok  "   Stop:    left panel button 'stop system' (in the UI)"
Ok  "            or press Ctrl+C in this window"
Ok  "======================================================"
Say ""

Set-Location $CodeDir
try {
    & $Python -m streamlit run $AppEntry `
        --server.port $Port `
        --server.headless true `
        --browser.gatherUsageStats false
} finally {
    Say ""
    if (-not $NoOllama) {
        $left = Get-Process -Name ollama -ErrorAction SilentlyContinue
        if ($left) {
            $ids = ($left | ForEach-Object { $_.Id }) -join ','
            Warn "[!] frontend exited, but Ollama is still running (PID $ids)."
            Warn "    To stop it as well:  Stop-Process -Name ollama -Force"
        } else {
            Say "[OK] frontend and Ollama both exited."
        }
    }
}
