@echo off
setlocal
REM Full image rebuild when Dockerfile or pip and apt deps change. Takes about 10 minutes.
REM Scripts under .\datasets, .\src etc. are mounted at run time; no rebuild for those.
REM Dockerfile copies docker/parler_training_data.py over Parler training/data.py (local dataset fixes).

set IMAGE_NAME=parler-tts-pb:latest
echo Building %IMAGE_NAME% ...
docker build -t %IMAGE_NAME% .
exit /b %ERRORLEVEL%
