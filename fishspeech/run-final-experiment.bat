@echo off

setlocal EnableExtensions



rem Experimento final perceptual — 600 WAVs (original vs ajustado Paraíba)

rem Requisitos: Docker + GPU, imagem fishspeech-paraiba:1.5.0, sentenças.txt, refs/

rem Uso: run-final-experiment.bat [--dry-run] [--overwrite] [--seeds 42,123,456]



set "ROOT=%~dp0"

if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set IMAGE=fishspeech-paraiba:1.5.0



if not exist "%ROOT%\sentenças.txt" (

  echo ERRO: sentenças.txt nao encontrado em %ROOT%

  pause

  exit /b 1

)

if not exist "%ROOT%\generate_final_experiment.py" (

  echo ERRO: generate_final_experiment.py nao encontrado

  pause

  exit /b 1

)



rem refs/ pode ser criado pelo script (bootstrap a partir do corpus)

if not exist "%ROOT%\refs" mkdir "%ROOT%\refs"



echo [1/2] Validacao dry-run...

docker run --rm --gpus all --shm-size=8g ^

  -e PROJECT_ROOT=/workspace/project ^

  -e FISH_ROOT=/opt/fish-speech ^

  -e PYTHONUNBUFFERED=1 ^

  -v "%ROOT%:/workspace/project" ^

  "%IMAGE%" ^

  python /workspace/project/generate_final_experiment.py --dry-run

if errorlevel 1 (

  echo ERRO na validacao dry-run.

  pause

  exit /b 1

)



echo.

echo [2/2] Geracao completa (600 inferencias — pode levar varias horas)...

echo Logs: outputs_final_experiment\generation_run.log

docker run --rm -i --gpus all --shm-size=8g ^

  -e PROJECT_ROOT=/workspace/project ^

  -e FISH_ROOT=/opt/fish-speech ^

  -e PYTHONUNBUFFERED=1 ^

  -v "%ROOT%:/workspace/project" ^

  "%IMAGE%" ^

  python /workspace/project/generate_final_experiment.py %*

set EXITCODE=%ERRORLEVEL%



if %EXITCODE% neq 0 (

  echo Concluido com erros parciais ou falha ^(codigo %EXITCODE%^).

  pause

  exit /b %EXITCODE%

)



echo Concluido com sucesso. Saidas em outputs_final_experiment\

pause

endlocal

