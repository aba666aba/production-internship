@echo off
rem ===================================================================
rem  start.bat - double-click launcher for start.ps1
rem
rem  Why this file exists: on many Windows machines the .ps1 extension has
rem  no program associated with it, so double-clicking start.ps1 does
rem  nothing. A .bat file always runs, needs no association and is not
rem  subject to the PowerShell execution policy.
rem
rem  Keep this file PURE ASCII and use CRLF line endings.
rem  Any arguments you pass are forwarded to start.ps1, for example:
rem      start.bat -Warmup 1.5b
rem ===================================================================

setlocal

if not exist "%~dp0start.ps1" (
    echo [X] start.ps1 not found next to this launcher.
    echo     Expected: %~dp0start.ps1
    echo.
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
set RC=%ERRORLEVEL%

if not "%RC%"=="0" (
    echo.
    echo [X] Launcher exited with code %RC%.
    echo.
    pause
)

exit /b %RC%
