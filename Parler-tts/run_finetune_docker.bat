@echo off
setlocal enabledelayedexpansion

REM ============ User-editable defaults ============
if "%RUN_NAME%"=="" set RUN_NAME=pb_%DATE:~-4%%DATE:~3,2%%DATE:~0,2%_%TIME:~0,2%%TIME:~3,2%%TIME:~6,2%
set RUN_NAME=%RUN_NAME: =0%

if "%BASE_MODEL%"=="" set BASE_MODEL=freds0/parler-tts-mini-v1.1-ptbr
if "%DESCRIPTION_TEXT%"=="" set DESCRIPTION_TEXT=Voz brasileira natural, com sotaque paraibano.

if "%BATCH_SIZE%"=="" set BATCH_SIZE=1
if "%ACCUM%"=="" set ACCUM=8
if "%LR%"=="" set LR=1e-5
if "%NUM_EPOCHS%"=="" set NUM_EPOCHS=3
if "%MAX_STEPS%"=="" set MAX_STEPS=

if "%LOG_EVERY%"=="" set LOG_EVERY=5
REM Parler upstream usa (cur_step %% save_steps)==0 para checkpoint; o CLI mapeia SAVE_STRATEGY=epoch para steps_per_epoch (nao era passado --save_steps antes -> default 500 e stall no primeiro save).
if "%SAVE_STRATEGY%"=="" set SAVE_STRATEGY=epoch
if "%SAVE_STEPS%"=="" set SAVE_STEPS=200
if "%EVAL_STEPS%"=="" set EVAL_STEPS=200
if "%SAVE_TOP_K%"=="" set SAVE_TOP_K=3
REM 1 evita hang no map do checkpoint EnCodec (Docker/WSL); filter/preprocess HF ainda usa num_proc>0.
if "%NUM_WORKERS%"=="" set NUM_WORKERS=1
if "%SAVE_CODEC_STEPS%"=="" set SAVE_CODEC_STEPS=2000
if "%CODEC_POSTPROCESS_NUM_WORKERS%"=="" set CODEC_POSTPROCESS_NUM_WORKERS=1
if "%DTYPE%"=="" set DTYPE=float16

if "%SKIP_PREPROCESS%"=="" set SKIP_PREPROCESS=0
if "%SKIP_TRAIN%"=="" set SKIP_TRAIN=0
if "%SKIP_INFER%"=="" set SKIP_INFER=0
if "%REPORT_TO%"=="" set REPORT_TO=tensorboard
if "%MAX_TRAIN_SAMPLES%"=="" set MAX_TRAIN_SAMPLES=
if "%MAX_EVAL_SAMPLES%"=="" set MAX_EVAL_SAMPLES=

REM Debug dataset: add to docker run below, e.g. -e PB_DATASET_LOG_EVERY=1 -e PB_DATASET_LOG_WAV_BYTES=1
REM about_to_yield = antes do yield; hf_consumed = HF ja processou esse wav. Parou entre os dois = suspeita nesse ficheiro.
REM Logging: default TensorBoard em experiments\RUN_NAME\run — tensorboard --logdir experiments\RUN_NAME\run
REM Preprocess usa --report_to none; treino usa REPORT_TO (default tensorboard). Sem TB no treino: -e REPORT_TO=none
REM Cache de dataset_stats em .cache/parler_finetune (evita load_dataset na 2a run com mesmos dados). Forcar recalculo: -e DATASET_STATS_CACHE=0
REM EnCodec: barra N/Total no log = preprocess (nao treino). INICIO/FIM codec checkpoint no train.log.
REM Monta docker/parler_training_data.py e docker/run_parler_tts_training.py no container (fixes + logs) sem rebuild obrigatorio.

REM ============ Safety: don't overwrite run ============
if exist "experiments\%RUN_NAME%\train.log" (
  echo ERROR: experiment already exists: experiments\%RUN_NAME%
  exit /b 2
)

mkdir "experiments\%RUN_NAME%" >nul 2>nul

REM ============ Docker image ============
REM Scripts src and datasets are mounted into /workspace; edits apply without rebuild.
REM Rebuild image only when Dockerfile or system deps change: run build_docker.bat or FORCE_DOCKER_BUILD=1.
set IMAGE_NAME=parler-tts-pb:latest
if "%FORCE_DOCKER_BUILD%"=="1" (
  echo FORCE_DOCKER_BUILD=1: rebuilding %IMAGE_NAME% ...
  docker build -t %IMAGE_NAME% .
  if errorlevel 1 exit /b 1
) else (
  docker image inspect %IMAGE_NAME% >nul 2>nul
  if errorlevel 1 (
    echo Image %IMAGE_NAME% not found; building once ...
    docker build -t %IMAGE_NAME% .
    if errorlevel 1 exit /b 1
  ) else (
    echo Using existing image %IMAGE_NAME% ^(run build_docker.bat or set FORCE_DOCKER_BUILD=1 to rebuild^)
  )
)

REM ============ Run with GPU if available ============
echo Starting finetune pipeline. Logging to experiments\%RUN_NAME%\train.log

powershell -NoProfile -Command "$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[System.Text.UTF8Encoding]::new(); $OutputEncoding=[System.Text.UTF8Encoding]::new(); $ws=(Resolve-Path '.').Path; $wsUnix=$ws -replace '\\','/'; $dataFix=$wsUnix + '/docker/parler_training_data.py'; $trainFix=$wsUnix + '/docker/run_parler_tts_training.py'; $logPath='experiments\%RUN_NAME%\train.log'; docker run --rm -t --gpus all -v ($ws + ':/workspace') -v ($dataFix + ':/opt/parler-tts/training/data.py:ro') -v ($trainFix + ':/opt/parler-tts/training/run_parler_tts_training.py:ro') -e PYTHONUTF8=1 -e PYTHONIOENCODING=utf-8 -e HF_HOME=/workspace/.cache/huggingface -e PB_PARLER_WORKSPACE=/workspace -e MODE=pipeline -e RUN_NAME='%RUN_NAME%' -e BASE_MODEL='%BASE_MODEL%' -e DESCRIPTION_TEXT='%DESCRIPTION_TEXT%' -e BATCH_SIZE='%BATCH_SIZE%' -e ACCUM='%ACCUM%' -e LR='%LR%' -e NUM_EPOCHS='%NUM_EPOCHS%' -e MAX_STEPS='%MAX_STEPS%' -e LOG_EVERY='%LOG_EVERY%' -e SAVE_STRATEGY='%SAVE_STRATEGY%' -e SAVE_STEPS='%SAVE_STEPS%' -e EVAL_STEPS='%EVAL_STEPS%' -e SAVE_TOP_K='%SAVE_TOP_K%' -e NUM_WORKERS='%NUM_WORKERS%' -e DTYPE='%DTYPE%' -e SKIP_PREPROCESS='%SKIP_PREPROCESS%' -e SKIP_TRAIN='%SKIP_TRAIN%' -e SKIP_INFER='%SKIP_INFER%' -e REPORT_TO='%REPORT_TO%' -e MAX_TRAIN_SAMPLES='%MAX_TRAIN_SAMPLES%' -e MAX_EVAL_SAMPLES='%MAX_EVAL_SAMPLES%' -e SAVE_CODEC_STEPS='%SAVE_CODEC_STEPS%' -e CODEC_POSTPROCESS_NUM_WORKERS='%CODEC_POSTPROCESS_NUM_WORKERS%' %IMAGE_NAME% 2>&1 | Tee-Object -FilePath $logPath"

exit /b %ERRORLEVEL%

