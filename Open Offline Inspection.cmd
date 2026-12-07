@echo off
pwsh -NoProfile -STA -File "%~dp0offline-web.ps1"
if errorlevel 1 pause
