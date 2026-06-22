@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"

set "LOG_DIR=%~dp0logs"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
set "SHORT_LOG=%LOG_DIR%\run_synth_baseline_last.txt"

for /f "delims=" %%t in ('powershell -NoProfile -Command "Get-Date -Format o"') do set "TS_LINE=%%t"
>> "%SHORT_LOG%" echo [!TS_LINE!] run_synth_baseline_ptbr.bat START

echo ========== Qween-TTS: baseline PT synth ==========
echo Marco: "%SHORT_LOG%"
echo.

where docker >nul 2>&1
if errorlevel 1 ( echo ERROR: docker nao encontrado & goto :fail )

docker info >nul 2>&1
if errorlevel 1 ( echo ERROR: Docker nao respondeu & goto :fail )

set "EXISTING="
for /f "delims=" %%i in ('docker ps -q -f name^=qweentts-synth-baseline 2^>nul') do set "EXISTING=%%i"
if defined EXISTING (
  echo ERROR: container qweentts-synth-baseline rodando.
  goto :fail
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\run_synth_baseline_docker.ps1"
set PS_EXIT=!errorlevel!

if not "!PS_EXIT!"=="0" (
  echo ERROR: exit=!PS_EXIT!
  goto :fail
)

echo OK: WAVs em output\
endlocal
exit /b 0

:fail
pause
endlocal
exit /b 1
