@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "ENV_NAME=unsloth-infer"
set "ACCESS_OK=1"

echo [INFO] Hugging Face access helper
echo [INFO] Pasta: "%SCRIPT_DIR%"
echo.

where conda >nul 2>&1
if errorlevel 1 goto no_conda

for /f "delims=" %%i in ('conda info --base') do set "CONDA_BASE=%%i"
if not defined CONDA_BASE goto no_conda_base

if exist "%SCRIPT_DIR%.env" call :load_env
if not defined HF_TOKEN if defined HUGGINGFACEHUB_API_TOKEN set "HF_TOKEN=%HUGGINGFACEHUB_API_TOKEN%"

call "%CONDA_BASE%\condabin\conda.bat" activate "%ENV_NAME%"
if errorlevel 1 goto activate_error

echo [INFO] Garantindo dependencias minimas...
python -m pip install --quiet huggingface_hub
if errorlevel 1 goto pip_error

if defined HF_TOKEN goto login_with_token
echo [AVISO] HF_TOKEN nao definido no .env.
echo [AVISO] Vou seguir com o token ja salvo localmente (se houver).
goto check_access

:login_with_token
echo [INFO] Fazendo login com token do ambiente...
hf auth login --token "%HF_TOKEN%"
if errorlevel 1 goto auth_error

:check_access
echo.
echo [INFO] Verificando acesso aos modelos/adapters...
call :check_file "lgris/orpheusTTS-BRSpeech" "checkpoint-100000/adapter_config.json"
call :check_file "ArtooDtoo/Orpheus_PTBR_FT_Unsloth_Chk-1800" "adapter_config.json"
call :check_file "unsloth/orpheus-3b-0.1-ft-unsloth-bnb-4bit" "config.json"
call :check_file "canopylabs/3b-es_it-ft-research_release" "config.json"

echo.
if "%ACCESS_OK%"=="1" (
    echo [OK] Acesso confirmado para todos os repositorios necessarios.
) else (
    echo [AVISO] Ainda faltam permissoes para um ou mais repositorios.
    echo [INFO] Abrindo paginas para solicitar/confirmar acesso...
    start "" "https://huggingface.co/unsloth/orpheus-3b-0.1-ft-unsloth-bnb-4bit"
    start "" "https://huggingface.co/canopylabs/3b-es_it-ft-research_release"
    start "" "https://huggingface.co/ArtooDtoo/Orpheus_PTBR_FT_Unsloth_Chk-1800"
    echo [INFO] Depois de aprovado, rode este .bat novamente.
)
exit /b 0

:load_env
echo [INFO] Carregando variaveis de "%SCRIPT_DIR%.env"...
for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%SCRIPT_DIR%.env") do (
    if /i "%%A"=="HF_TOKEN" set "HF_TOKEN=%%B"
    if /i "%%A"=="HUGGINGFACEHUB_API_TOKEN" set "HUGGINGFACEHUB_API_TOKEN=%%B"
)
exit /b 0

:check_file
set "REPO_ID=%~1"
set "FILE_NAME=%~2"
echo [CHECK] %REPO_ID% -^> %FILE_NAME%
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id=r'%REPO_ID%', filename=r'%FILE_NAME%', repo_type='model'); print('OK')"
if errorlevel 1 (
    echo [FALHA] Sem acesso ou arquivo indisponivel: %REPO_ID%
    set "ACCESS_OK=0"
) else (
    echo [OK] Acesso confirmado: %REPO_ID%
)
echo.
exit /b 0

:no_conda
echo [ERRO] Conda nao encontrado no PATH.
echo Use o Anaconda Prompt ou ajuste o PATH.
exit /b 1

:no_conda_base
echo [ERRO] Nao foi possivel localizar o base do Conda.
exit /b 1

:activate_error
echo [ERRO] Falha ao ativar ambiente "%ENV_NAME%".
exit /b 1

:pip_error
echo [ERRO] Falha ao instalar huggingface_hub.
exit /b 1

:auth_error
echo [ERRO] Nao foi possivel autenticar com o token informado.
exit /b 1
