@echo off
setlocal
cd /d "%~dp0"
echo Starting WinterCheck. Keep this window open while using the project.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" -Live -OpenBrowser
set "wintercheckExit=%ERRORLEVEL%"
if not "%wintercheckExit%"=="0" (
    echo WinterCheck could not start. The error is shown above.
    pause
)
exit /b %wintercheckExit%
