@echo off
setlocal
where pwsh.exe >nul 2>&1
if errorlevel 1 (
    echo PowerShell 7 is required. Install it or open this file from a terminal where pwsh is available.
    if /i not "%~1"=="--check" pause
    exit /b 1
)
if "%~1"=="" goto demo
if /i "%~1"=="--demo" goto demo
if /i "%~1"=="--app" goto app
if /i "%~1"=="--check" goto check
if /i "%~1"=="--live" goto live
echo Usage: Run GP.bat [--demo ^| --app ^| --check ^| --live]
exit /b 2

:demo
pwsh.exe -NoProfile -STA -File "%~dp0offline-web.ps1" -Demo
goto finished

:app
pwsh.exe -NoProfile -STA -File "%~dp0offline-web.ps1"
goto finished

:live
pwsh.exe -NoProfile -File "%~dp0start.ps1" -Live -OpenBrowser
goto finished

:check
pwsh.exe -NoProfile -STA -File "%~dp0offline-web.ps1" -SelfTest

:finished
set "result=%errorlevel%"
if not "%result%"=="0" if /i not "%~1"=="--check" pause
exit /b %result%
