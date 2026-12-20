@echo off
setlocal
cd /d "%~dp0"

rem Demande les droits administrateur si besoin (une fenetre UAC s'ouvre)
powershell.exe -NoProfile -Command "if (([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { exit 0 } else { exit 1 }"
if errorlevel 1 (
    echo Demande des droits administrateur a Windows...
    powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b 0
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0set_pagefile.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%
