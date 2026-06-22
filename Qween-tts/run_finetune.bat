@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"

set "LOG_DIR=%~dp0logs"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
set "SHORT_LOG=%LOG_DIR%\run_finetune_last.txt"

for /f "delims=" %%t in ('powershell -NoProfile -Command "Get-Date -Format o"') do set "TS_LINE=%%t"
>> "%SHORT_LOG%" echo.
>> "%SHORT_LOG%" echo ============================================================
>> "%SHORT_LOG%" echo [!TS_LINE!] run_finetune.bat START cwd=%cd%

echo.
echo ========== Qween-TTS: finetune ==========
echo Repo: %cd%
echo Atalho de marcos: "%SHORT_LOG%"
echo Log completo Windows: "%LOG_DIR%\finetune_windows_*" ^(gerado pelo PowerShell^)
echo.

where docker >nul 2>&1
if errorlevel 1 (
  echo ERROR: comando "docker" nao encontrado no PATH.
  >> "%SHORT_LOG%" echo [!TS_LINE!] FAIL docker not in PATH
  goto :fail
)

docker info >nul 2>&1
if errorlevel 1 (
  echo ERROR: Docker nao respondeu.
  >> "%SHORT_LOG%" echo [!TS_LINE!] FAIL docker info
  goto :fail
)

set "EXISTING="
for /f "delims=" %%i in ('docker ps -q -f name^=qweentts-finetune 2^>nul') do set "EXISTING=%%i"
if defined EXISTING (
  echo ERROR: container qweentts-finetune ja rodando. Pare: docker stop qweentts-finetune
  >> "%SHORT_LOG%" echo [!TS_LINE!] FAIL container already running
  goto :fail
)

if "%RUN_NAME%"=="" (
  for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "RUN_NAME=run_%%t"
)

echo RUN_NAME=!RUN_NAME!
>> "%SHORT_LOG%" echo [!TS_LINE!] RUN_NAME=!RUN_NAME!

REM Defaults do projeto: 1 epoca, checkpoint a cada 5000 steps + fim da epoca
if not defined NUM_EPOCHS set NUM_EPOCHS=1
if not defined SAVE_EVERY_STEPS set SAVE_EVERY_STEPS=5000
if not defined SAVE_TOP_K set SAVE_TOP_K=6
if not defined RUN_NAME set RUN_NAME=pb_001
if not defined INIT_MODEL_PATH set INIT_MODEL_PATH=Qwen/Qwen3-TTS-12Hz-1.7B-Base
if not defined BATCH_SIZE set BATCH_SIZE=2

echo NUM_EPOCHS=!NUM_EPOCHS! SAVE_EVERY_STEPS=!SAVE_EVERY_STEPS! SAVE_TOP_K=!SAVE_TOP_K!

REM Se ja existe prep completo neste RUN_NAME, reutiliza pasta (sem precisar lembrar do env)
if /i not "!RESUME_EXPERIMENT!"=="0" (
  if exist "%~dp0experiments\!RUN_NAME!\prep\train_with_codes.jsonl" (
    if not "!RESUME_EXPERIMENT!"=="1" (
      echo.
      echo [auto] Pasta experiments\!RUN_NAME! ja existe com train_with_codes.jsonl
      echo        Ativando RESUME_EXPERIMENT=1 ^(pula prep, treino do INIT_MODEL_PATH^).
      echo        Treino do zero com mesmo nome: apague experiments\!RUN_NAME! ou use outro RUN_NAME.
      echo        Para bloquear e ver o erro antigo: set RESUME_EXPERIMENT=0
      echo.
      set RESUME_EXPERIMENT=1
    )
  )
)

echo RESUME_EXPERIMENT=!RESUME_EXPERIMENT!
echo Opcional: FORCE_DOCKER_BUILD=1 ^(rebuild^) ou SKIP_DOCKER_BUILD=1 ^(pula build se imagem existe^)
echo.

echo.
echo Normalizando scripts .sh para LF ^(evita erro pipefail no Docker^)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\Normalize-ShellScripts.ps1"
if errorlevel 1 goto :fail

echo.
echo Preflight no Docker ^(checagens rapidas antes do treino^)...
docker run --rm --gpus all ^
  -e RUN_NAME=!RUN_NAME! ^
  -e RESUME_EXPERIMENT=!RESUME_EXPERIMENT! ^
  -e INIT_MODEL_PATH=!INIT_MODEL_PATH! ^
  -e BATCH_SIZE=!BATCH_SIZE! ^
  -e NUM_EPOCHS=!NUM_EPOCHS! ^
  -e SAVE_EVERY_STEPS=!SAVE_EVERY_STEPS! ^
  -e SAVE_TOP_K=!SAVE_TOP_K! ^
  -v "%~dp0:/workspace" ^
  qweentts:latest ^
  bash /workspace/scripts/preflight_finetune.sh
if errorlevel 1 goto :fail

echo.
echo Chamando scripts\windows\run_finetune_docker.ps1 ^(build + run com transcript em logs^) ...
>> "%SHORT_LOG%" echo [!TS_LINE!] invoking PowerShell docker driver

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\run_finetune_docker.ps1"
set PS_EXIT=!errorlevel!

if not "!PS_EXIT!"=="0" (
  echo.
  echo ERROR: PowerShell/docker terminou com codigo !PS_EXIT!.
  for /f "delims=" %%t in ('powershell -NoProfile -Command "Get-Date -Format o"') do set "TS_LINE=%%t"
  >> "%SHORT_LOG%" echo [!TS_LINE!] FAIL exit=!PS_EXIT!
  goto :fail
)

for /f "delims=" %%t in ('powershell -NoProfile -Command "Get-Date -Format o"') do set "TS_LINE=%%t"
>> "%SHORT_LOG%" echo [!TS_LINE!] OK finished RUN_NAME=!RUN_NAME!

echo.
echo OK: treino finalizado. Container: experiments\!RUN_NAME!\
echo.
endlocal
exit /b 0

:fail
for /f "delims=" %%t in ('powershell -NoProfile -Command "Get-Date -Format o"') do set "TS_LINE=%%t"
>> "%SHORT_LOG%" echo [!TS_LINE!] run_finetune.bat FAILED ^(see messages above^)
echo.
pause
endlocal
exit /b 1
