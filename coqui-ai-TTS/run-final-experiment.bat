@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem ============================================================================
rem  Experimento final perceptual — 100 sentenças x 3 variações x 2 modelos
rem  Usa o env Conda coqui-xtts (NAO use "python" do sistema).
rem
rem  Uso:
rem    run-final-experiment.bat
rem    run-final-experiment.bat --overwrite
rem    run-final-experiment.bat --overwrite --seeds 42,123,456
rem    run-final-experiment.bat --dry-run
rem
rem  Saida: outputs_final_experiment\original\v1..v3\  e  ajustado\v1..v3\
rem  Log:    outputs_final_experiment\generation_run.log
rem ============================================================================

chcp 65001 >nul 2>&1
set "PYTHONUNBUFFERED=1"
set "PYTHONIOENCODING=utf-8"

cd /d "%~dp0"
title XTTS — experimento final (geracao em massa)

set "ENV_NAME=coqui-xtts"
if not "%~1"=="" if /i "%~1"=="--env" (
  set "ENV_NAME=%~2"
  shift
  shift
)

if not exist "%~dp0generate_final_experiment.py" (
  echo [ERRO] Falta generate_final_experiment.py na raiz do repo.
  goto :fail
)
if not exist "%~dp0sentencas.txt" if not exist "%~dp0sentenças.txt" (
  echo [ERRO] Falta sentencas.txt / sentencas.txt na raiz do repo.
  goto :fail
)
if not exist "%~dp0refs" (
  echo [ERRO] Falta pasta refs\ na raiz do repo.
  goto :fail
)

set "MISSING_REFS="
for /L %%i in (1,1,10) do (
  if not exist "%~dp0refs\%%i.wav" set "MISSING_REFS=!MISSING_REFS! %%i"
)
if defined MISSING_REFS (
  echo [AVISO] Referencias ausentes em refs\:!MISSING_REFS!
  echo         O script tentara a referencia valida mais proxima.
)

where conda >nul 2>&1
if errorlevel 1 (
  echo [ERRO] conda nao encontrado no PATH.
  echo        Abra o "Anaconda Prompt" ou instale Miniconda/Anaconda.
  goto :fail
)

echo.
echo ================================================================
echo   XTTS — experimento final de avaliacao perceptual
echo ================================================================
echo   Repo:     %~dp0
echo   Conda env: %ENV_NAME%
echo   Args:     %*
echo   Saida:    outputs_final_experiment\
echo ================================================================
echo.

conda run -n "%ENV_NAME%" --no-capture-output python "%~dp0generate_final_experiment.py" %*
set "EC=%ERRORLEVEL%"

echo.
if not "%EC%"=="0" (
  echo [ERRO] Codigo de saida: %EC%
  echo Log: %~dp0outputs_final_experiment\generation_run.log
  goto :fail
)

echo [OK] Geracao concluida.
echo Log CSV: %~dp0outputs_final_experiment\generation_log.csv
echo.
pause
exit /b 0

:fail
echo.
pause
exit /b 1
