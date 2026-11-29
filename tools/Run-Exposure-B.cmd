@echo off
setlocal
title NXN1X exposure test B - meter fix on
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-ExposureCapture.ps1" -Executable "%~dp0NXN1X.exe" -Mode B -Scene manual -ExposureTrace -OutputDirectory "%~dp0captures" %*
pause
