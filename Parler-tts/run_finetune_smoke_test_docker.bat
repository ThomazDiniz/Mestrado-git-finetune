@echo off
setlocal enabledelayedexpansion

REM Smoke test: preprocess (subset) + 1 train step + checkpoint save.
REM Verifies the full Docker pipeline without a long finetune.

if "%RUN_NAME%"=="" set RUN_NAME=pb_smoke_%DATE:~-4%%DATE:~3,2%%DATE:~0,2%_%TIME:~0,2%%TIME:~3,2%%TIME:~6,2%
set RUN_NAME=%RUN_NAME: =0%

set BASE_MODEL=freds0/parler-tts-mini-v1.1-ptbr
set DESCRIPTION_TEXT=Voz brasileira natural, com sotaque paraibano.

set MAX_STEPS=1
set NUM_EPOCHS=1
set BATCH_SIZE=1
set ACCUM=1
set LR=1e-5
set LOG_EVERY=1
set SAVE_STRATEGY=steps
set SAVE_STEPS=1
set EVAL_STEPS=9999
set SAVE_TOP_K=1
REM 1 worker: datasets requires num_proc>0; 2+ can hang on EnCodec in Docker/WSL.
set NUM_WORKERS=1
set SAVE_CODEC_STEPS=8
set CODEC_POSTPROCESS_NUM_WORKERS=1
set DTYPE=float16

REM Small subset so preprocess + encode finish in minutes.
set MAX_TRAIN_SAMPLES=16
set MAX_EVAL_SAMPLES=8

set SKIP_PREPROCESS=0
set SKIP_TRAIN=0
set SKIP_INFER=1
set REPORT_TO=none

echo ============================================================
echo Parler finetune SMOKE TEST
echo RUN_NAME=%RUN_NAME%
echo MAX_STEPS=1 SAVE_STEPS=1 MAX_TRAIN_SAMPLES=%MAX_TRAIN_SAMPLES%
echo Log: experiments\%RUN_NAME%\train.log
echo ============================================================

if exist "experiments\%RUN_NAME%" (
  echo Removing previous smoke run: experiments\%RUN_NAME%
  rmdir /s /q "experiments\%RUN_NAME%"
)

call "%~dp0run_finetune_docker.bat"
set PIPE_EXIT=%ERRORLEVEL%
if not "%PIPE_EXIT%"=="0" (
  echo SMOKE TEST FAILED: pipeline exit code %PIPE_EXIT%
  exit /b %PIPE_EXIT%
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\verify_smoke_finetune.ps1" -RunName "%RUN_NAME%"
set VERIFY_EXIT=%ERRORLEVEL%
if not "%VERIFY_EXIT%"=="0" (
  echo SMOKE TEST FAILED: verification exit code %VERIFY_EXIT%
  exit /b %VERIFY_EXIT%
)

echo ============================================================
echo SMOKE TEST OK: experiments\%RUN_NAME%
echo ============================================================
exit /b 0
