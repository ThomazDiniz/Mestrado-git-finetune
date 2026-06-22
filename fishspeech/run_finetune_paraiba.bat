@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem Fine-tune Fish Speech v1.5 para sotaque paraibano (dataset em filtered_char).
rem Artefactos e logs: ver EXPERIMENTO_DIRETIVAS.md na raiz do projeto.
rem Pré-requisitos: Docker Desktop + NVIDIA GPU + suporte NVIDIA Container Toolkit no WSL2/backend Linux.
rem O modelo fish-speech-1.5 no Hugging Face pode ser gated — aceite a licença no site e defina HF_TOKEN se necessário.
rem Opcional: set RUN_NAME=meu_experimento
rem Opcional: set BATCH_SIZE=2 set ACCUM=2 set HF_TOKEN=hf_***
rem Treino = 1 época sintética por defeito (MAX_STEPS = NUM_TRAIN_EPOCHS x STEPS_PER_EPOCH no container).
rem Mais épocas: set NUM_TRAIN_EPOCHS=3 (variável já vai pro Docker abaixo). Passos fixos: -e MAX_STEPS=N no docker run manual.
rem Detecção de preprocessamento: ver scripts\detect_preprocess_skip.ps1
rem   SKIP_PREPROCESS não definido — tenta reutilizar último experiments\paraiba_* com prep pronto.
rem   set SKIP_PREPROCESS=1 — pula prep (RUN_NAME deve indicar a pasta com dados).
rem   set SKIP_PREPROCESS=0 — força conversão + VQ + protobuf de novo.
rem Treino visível no train.log: set LOG_EVERY=5 (defeito) ou 1 para quase cada step. NUM_WORKERS=0 (defeito) destrava bind-mount Windows; suba se I/O for rápido.

rem %~dp0 termina em \ — dentro de aspas isso escapa a aspas finais e quebra o Docker ("...\fishspeech\"").
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set IMAGE=fishspeech-paraiba:1.5.0

if not defined GPU_COUNT set GPU_COUNT=1
if not defined LOG_EVERY set LOG_EVERY=5
if not defined NUM_WORKERS set NUM_WORKERS=0
if not defined NUM_TRAIN_EPOCHS set NUM_TRAIN_EPOCHS=1

for /f "tokens=1,* delims=|" %%A in ('powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\scripts\detect_preprocess_skip.ps1" "%ROOT%"') do (
  set "SKIP_PREPROCESS=%%A"
  if "%%B"=="" (set "RUN_NAME=") else set "RUN_NAME=%%~B"
)

echo [0/2] Detecção preprocessamento: SKIP_PREPROCESS=!SKIP_PREPROCESS! RUN_NAME=!RUN_NAME! LOG_EVERY=!LOG_EVERY! NUM_WORKERS=!NUM_WORKERS! NUM_TRAIN_EPOCHS=!NUM_TRAIN_EPOCHS!

echo [1/2] Construindo imagem Docker %IMAGE% ...
docker build -t "%IMAGE%" -f "%ROOT%\docker\Dockerfile" "%ROOT%"
if errorlevel 1 exit /b 1

echo [2/2] Executando treino dentro do container (console + experiments\RUN_NAME\train.log)...
rem -it = TTY: Lightning/tqdm mandam progresso para o console de verdade; o tee dentro do script duplica tudo para train.log
rem Não juntar -e numa única variável (CMD quebra argv); valores entre aspas por segurança.
docker run --rm -it --gpus all --shm-size=8g ^
  -e "SKIP_PREPROCESS=!SKIP_PREPROCESS!" ^
  -e "GPU_COUNT=!GPU_COUNT!" ^
  -e "HF_TOKEN=!HF_TOKEN!" ^
  -e "RUN_NAME=!RUN_NAME!" ^
  -e "LOG_EVERY=!LOG_EVERY!" ^
  -e "NUM_WORKERS=!NUM_WORKERS!" ^
  -e "NUM_TRAIN_EPOCHS=!NUM_TRAIN_EPOCHS!" ^
  -e PYTHONUNBUFFERED=1 ^
  -v "%ROOT%:/workspace/project" ^
  "%IMAGE%" ^
  bash "/workspace/project/scripts/run_inside_container.sh"

endlocal
