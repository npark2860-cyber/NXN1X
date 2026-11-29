@echo off
setlocal
title NXN1X exposure test A - meter fix off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-ExposureCapture.ps1" -Executable "%~dp0NXN1X.exe" -Mode A -Scene manual -ExposureTrace -OutputDirectory "%~dp0captures" %*
pause
