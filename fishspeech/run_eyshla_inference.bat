@echo off

setlocal EnableExtensions

set "ROOT=%~dp0"

if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set IMAGE=fishspeech-paraiba:1.5.0



echo Eyshla: 2 frases com pb_0991.wav + checkpoint paraiba_20260510_031412

echo Saidas: experiments\eyshla_experiment\frase_1.wav/.mp3 e frase_2.wav/.mp3



docker run --rm --gpus all --shm-size=4g -e PYTHONUNBUFFERED=1 -v "%ROOT%:/workspace/project" "%IMAGE%" bash "/workspace/project/scripts/infer_eyshla.sh"



if exist "%ROOT%\experiments\eyshla_experiment\frase_1.wav" (

  where ffmpeg >nul 2>&1

  if not errorlevel 1 (

    ffmpeg -y -i "%ROOT%\experiments\eyshla_experiment\frase_1.wav" -codec:a libmp3lame -qscale:a 2 "%ROOT%\experiments\eyshla_experiment\frase_1.mp3" -loglevel error

    ffmpeg -y -i "%ROOT%\experiments\eyshla_experiment\frase_2.wav" -codec:a libmp3lame -qscale:a 2 "%ROOT%\experiments\eyshla_experiment\frase_2.mp3" -loglevel error

    echo MP3 gerados no host.

  )

)

endlocal

