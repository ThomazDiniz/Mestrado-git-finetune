@echo off
setlocal enabledelayedexpansion

if "%RUN_NAME%"=="" set RUN_NAME=infer_%DATE:~-4%%DATE:~3,2%%DATE:~0,2%_%TIME:~0,2%%TIME:~3,2%%TIME:~6,2%
set RUN_NAME=%RUN_NAME: =0%

if "%BASE_MODEL%"=="" set BASE_MODEL=freds0/parler-tts-mini-v1.1-ptbr
if "%DESCRIPTION_TEXT%"=="" set DESCRIPTION_TEXT=Voz brasileira natural, com sotaque paraibano.

if "%INFER_OUTPUT_DIR%"=="" set INFER_OUTPUT_DIR=/workspace/outputs
if "%INFER_STEP_TAG%"=="" set INFER_STEP_TAG=baseline
if "%INFER_MAX_LENGTH%"=="" set INFER_MAX_LENGTH=900

set IMAGE_NAME=parler-tts-pb:latest

mkdir outputs 2>nul
mkdir "experiments\%RUN_NAME%" >nul 2>nul

echo Baseline inference -^> outputs\ (%INFER_OUTPUT_DIR% in container maps to .\outputs)

powershell -NoProfile -Command "$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[System.Text.UTF8Encoding]::new(); $OutputEncoding=[System.Text.UTF8Encoding]::new(); $ws=(Resolve-Path '.').Path; docker run --rm -t --gpus all -v ($ws + ':/workspace') -e PYTHONUTF8=1 -e PYTHONIOENCODING=utf-8 -e MODE=infer_baseline -e RUN_NAME='%RUN_NAME%' -e BASE_MODEL='%BASE_MODEL%' -e DESCRIPTION_TEXT='%DESCRIPTION_TEXT%' -e INFER_OUTPUT_DIR='%INFER_OUTPUT_DIR%' -e INFER_STEP_TAG='%INFER_STEP_TAG%' -e INFER_MAX_LENGTH='%INFER_MAX_LENGTH%' %IMAGE_NAME%"

exit /b %ERRORLEVEL%

