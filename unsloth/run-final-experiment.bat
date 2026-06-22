@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "ROOT=%~dp0"
set "SCRIPT=%ROOT%generate_final_experiment.py"
set "SENTENCES=%ROOT%sentenças.txt"
set "REFS=%ROOT%refs"
set "ENV_NAME=unsloth-infer"

where conda >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Conda nao encontrado no PATH.
    exit /b 1
)

if not exist "%SCRIPT%" (
    echo [ERRO] Script nao encontrado: "%SCRIPT%"
    pause
    exit /b 1
)

if not exist "%SENTENCES%" (
    echo [ERRO] Arquivo de sentencas nao encontrado: "%SENTENCES%"
    pause
    exit /b 1
)

if not exist "%REFS%" (
    echo [ERRO] Pasta de referencias nao encontrada: "%REFS%"
    pause
    exit /b 1
)

conda env list | findstr /R /C:"^%ENV_NAME% " >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Ambiente Conda "%ENV_NAME%" nao encontrado.
    echo Crie com setup_and_run_inference.bat ou: conda create -n %ENV_NAME% python=3.10
    pause
    exit /b 1
)

echo [INFO] Ambiente: %ENV_NAME%
echo [INFO] Script: %SCRIPT%
echo.

conda run -n %ENV_NAME% --no-capture-output python "%SCRIPT%" %*
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if "%EXIT_CODE%"=="0" (
    echo [OK] Geracao finalizada.
) else (
    echo [ERRO] Geracao terminou com codigo %EXIT_CODE%.
    pause
    exit /b %EXIT_CODE%
)

exit /b 0
