# DSH Web silent start / stop helper (Windows PowerShell 5.1 compatible).
#
# Usage:
#   .\dsh_web.ps1 start  [-Port 3080]
#   .\dsh_web.ps1 stop
#   .\dsh_web.ps1 restart
#   .\dsh_web.ps1 status
#
# Why a PID file instead of a port lookup:
#   "npx dsh web" only launches the real server. npx exits right away, while
#   "node .../@deepseek-ai/dsh/lib/bin.js web" keeps running. So we start that
#   node process ourselves and remember its PID in %USERPROFILE%\.dsh-web\web.pid.
#
# Silent means: --no-open (no browser), hidden window, stdout/stderr redirected
#   to %USERPROFILE%\.dsh-web\web.log and web.err.log.
#
# Shutdown on Windows (important):
#   DSH itself handles SIGTERM as a graceful shutdown (dispose plugins, exit 0;
#   forced exit after PROCESS_SHUTDOWN_TIMEOUT_MS = 5000) and SIGINT as exit 130.
#   Those handlers only fire for a signal delivered to the process itself
#   (e.g. Ctrl+C in its own console).
#
#   From another process on Windows the graceful path is NOT reachable:
#   Node maps process.kill(pid, 'SIGTERM') to TerminateProcess, which kills the
#   process without running JS handlers. So this script uses Stop-Process, whose
#   effect is identical to what a SIGTERM would do anyway on Windows.
#   On Linux/macOS `kill -TERM <pid>` does reach the graceful path.

param(
    [Parameter(Position = 0)]
    [ValidateSet('start', 'stop', 'restart', 'status')]
    [string] $Action = 'status',
    [int] $Port = 3080,
    [string] $BindHost = '127.0.0.1',
    [int] $StopTimeoutSec = 20
)

$ErrorActionPreference = 'Stop'

$StateDir = Join-Path $env:USERPROFILE '.dsh-web'
$PidFile = Join-Path $StateDir 'web.pid'
$LogFile = Join-Path $StateDir 'web.log'
$ErrFile = Join-Path $StateDir 'web.err.log'

function Get-DshBinPath {
    $candidates = @(
        (Join-Path $env:APPDATA 'npm\node_modules\@deepseek-ai\dsh\lib\bin.js'),
        (Join-Path $env:ProgramFiles 'nodejs\node_modules\@deepseek-ai\dsh\lib\bin.js')
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) { return $candidate }
    }
    throw 'dsh not found. Install it first: npm i -g @deepseek-ai/dsh'
}

function Read-PidRecord {
    if (-not (Test-Path -LiteralPath $PidFile)) { return $null }
    $raw = Get-Content -LiteralPath $PidFile -Raw
    if ([string]::IsNullOrWhiteSpace($raw)) { return $null }
    try { return ($raw | ConvertFrom-Json) } catch { return $null }
}

function Test-NodeAlive {
    param([int] $ProcessId)
    if ($ProcessId -le 0) { return $false }
    $proc = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    if (-not $proc) { return $false }
    if ($proc.ProcessName -ne 'node') { return $false }
    return $true
}

function Save-PidRecord {
    param([int] $ProcessId)
    $record = [pscustomobject]@{
        pid       = $ProcessId
        port      = $Port
        host      = $BindHost
        startedAt = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss')
        logFile   = $LogFile
    }
    $record | ConvertTo-Json | Set-Content -LiteralPath $PidFile -Encoding UTF8
}

function Show-DshStatus {
    $record = Read-PidRecord
    if ($record -eq $null) {
        Write-Host 'state: not running (no pid record)'
        return
    }
    $alive = Test-NodeAlive -ProcessId ([int] $record.pid)
    if ($alive) {
        $proc = Get-Process -Id $record.pid
        $memMb = [math]::Round($proc.WorkingSet64 / 1MB, 1)
        Write-Host 'state: running'
        Write-Host ('  pid   : ' + $record.pid)
        Write-Host ('  url   : http://' + $record.host + ':' + $record.port)
        Write-Host ('  since : ' + $record.startedAt)
        Write-Host ('  memory: ' + $memMb + ' MB')
        Write-Host ('  log   : ' + $LogFile)
    }
    else {
        Write-Host ('state: stopped (pid ' + $record.pid + ' is gone)')
    }
}

function Stop-DshWebServer {
    $record = Read-PidRecord
    if ($record -eq $null) {
        Write-Host 'nothing to stop (no pid record)'
        return
    }
    $targetPid = [int] $record.pid
    if (-not (Test-NodeAlive -ProcessId $targetPid)) {
        Write-Host ('pid ' + $targetPid + ' already gone; cleaning state file')
        Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
        return
    }

    Write-Host ('stopping pid ' + $targetPid + ' ...')
    Stop-Process -Id $targetPid -Force -ErrorAction SilentlyContinue

    $deadline = (Get-Date).AddSeconds($StopTimeoutSec)
    while ((Get-Date) -lt $deadline) {
        $still = Get-Process -Id $targetPid -ErrorAction SilentlyContinue
        if (-not $still) { break }
        Start-Sleep -Milliseconds 250
    }

    $still = Get-Process -Id $targetPid -ErrorAction SilentlyContinue
    if ($still) {
        throw ('failed to stop pid ' + $targetPid)
    }
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    Write-Host 'stopped'
}

function Start-DshWebServer {
    $record = Read-PidRecord
    if ($record -ne $null) {
        if (Test-NodeAlive -ProcessId ([int] $record.pid)) {
            Write-Host ('already running: pid ' + $record.pid + ', port ' + $record.port)
            return
        }
    }

    New-Item -ItemType Directory -Path $StateDir -Force | Out-Null
    $binPath = Get-DshBinPath
    $nodePath = (Get-Command node).Source

    $nodeArgs = @($binPath, 'web', '--no-open', '--host', $BindHost, '--port', "$Port")
    Write-Host ('starting: node bin.js web --no-open --host ' + $BindHost + ' --port ' + $Port)

    $proc = Start-Process -FilePath $nodePath -ArgumentList $nodeArgs -WindowStyle Hidden -PassThru -RedirectStandardOutput $LogFile -RedirectStandardError $ErrFile
    Save-PidRecord -ProcessId $proc.Id

    Write-Host -NoNewline 'waiting for port'
    $deadline = (Get-Date).AddSeconds(30)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        $alive = Get-Process -Id $proc.Id -ErrorAction SilentlyContinue
        if (-not $alive) {
            Write-Host ''
            Write-Host 'process exited early; stderr tail:'
            $tail = Get-Content -LiteralPath $ErrFile -Tail 20 -ErrorAction SilentlyContinue
            if ($tail) { $tail | ForEach-Object { Write-Host ('  ' + $_) } }
            return
        }
        $listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
        if ($listener) { $ready = $true; break }
        Write-Host -NoNewline '.'
        Start-Sleep -Milliseconds 500
    }
    Write-Host ''

    if ($ready) {
        Write-Host ('ready: http://' + $BindHost + ':' + $Port + ' (pid ' + $proc.Id + ')')
        Write-Host ('log: ' + $LogFile)
    }
    else {
        Write-Host ('port not ready within 30s, but pid ' + $proc.Id + ' is alive')
    }
}

if ($Action -eq 'start') { Start-DshWebServer }
elseif ($Action -eq 'stop') { Stop-DshWebServer }
elseif ($Action -eq 'restart') {
    Stop-DshWebServer
    Start-Sleep -Seconds 2
    Start-DshWebServer
}
else { Show-DshStatus }
