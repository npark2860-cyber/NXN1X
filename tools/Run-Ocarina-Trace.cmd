@echo off
setlocal
title NXN1X Ocarina flash trace
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-OcarinaFlashTrace.ps1" -Executable "%~dp0NXN1X.exe" -OutputDirectory "%~dp0captures" %*
pause
