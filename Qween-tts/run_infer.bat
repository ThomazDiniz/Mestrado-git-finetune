@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"

set "LOG_DIR=%~dp0logs"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
set "SHORT_LOG=%LOG_DIR%\run_infer_last.txt"

for /f "delims=" %%t in ('powershell -NoProfile -Command "Get-Date -Format o"') do set "TS_LINE=%%t"
>> "%SHORT_LOG%" echo.
>> "%SHORT_LOG%" echo [!TS_LINE!] run_infer.bat START RUN_NAME=%RUN_NAME%

if "%RUN_NAME%"=="" (
  echo ERROR: defina RUN_NAME ^(ex.: set RUN_NAME=pb_001^)
  >> "%SHORT_LOG%" echo ERROR missing RUN_NAME
  goto :fail
)

echo ========== Qween-TTS: infer ==========
echo RUN_NAME=%RUN_NAME%
echo Marco: "%SHORT_LOG%"
echo.

where docker >nul 2>&1
if errorlevel 1 ( echo ERROR: docker nao encontrado & goto :fail )

docker info >nul 2>&1
if errorlevel 1 ( echo ERROR: Docker nao respondeu & goto :fail )

set "EXISTING="
for /f "delims=" %%i in ('docker ps -q -f name^=qweentts-infer 2^>nul') do set "EXISTING=%%i"
if defined EXISTING (
  echo ERROR: container qweentts-infer rodando. docker stop qweentts-infer
  goto :fail
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\run_infer_docker.ps1"
set PS_EXIT=!errorlevel!

if not "!PS_EXIT!"=="0" (
  echo ERROR: infer PowerShell exit=!PS_EXIT!
  goto :fail
)

echo OK: inferencia em experiments\%RUN_NAME%\inference\
endlocal
exit /b 0

:fail
pause
endlocal
exit /b 1
