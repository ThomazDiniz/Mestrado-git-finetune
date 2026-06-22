@echo off
setlocal EnableExtensions

rem Inferência Fish Speech 1.5 na GPU -- 5 frases pt-BR em output\synthesized_speech_phrase_01.wav … _05.wav
rem Resultados em output\ + reference_audio.wav + inference_phrases_ptbr.txt
rem Requisitos: imagem já construída (ex.: rode run_finetune_paraiba.bat até acabar o build, ou apenas docker build -f docker\Dockerfile .).
rem GPU obrigatória. Aceite a licença no HF; use set HF_TOKEN=... se precisar.
rem Outro falante de referência: defina REF_STEM antes e adicione ao docker: -e REF_STEM=...

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set IMAGE=fishspeech-paraiba:1.5.0

if not exist "%ROOT%\output" mkdir "%ROOT%\output"

docker run --rm --gpus all --shm-size=4g ^
  -e HF_TOKEN=%HF_TOKEN% ^
  -e OUTPUT_DIR=/workspace/project/output ^
  -v "%ROOT%:/workspace/project" ^
  "%IMAGE%" ^
  bash "/workspace/project/scripts/inference_demo.sh"

endlocal
