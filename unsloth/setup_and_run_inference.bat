@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
goto :main

:ensure_torch
echo [INFO] Verificando suporte de GPU (NVIDIA)...
where nvidia-smi >nul 2>&1
if errorlevel 1 goto :ensure_torch_cpu
goto :ensure_torch_gpu

:ensure_torch_gpu
echo [INFO] GPU NVIDIA detectada. Validando se o PyTorch ja esta com CUDA...
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 goto :install_torch_gpu
echo [INFO] PyTorch com CUDA ja esta funcionando. Pulando reinstalacao.
exit /b 0

:install_torch_gpu
echo [INFO] CUDA indisponivel no ambiente. Instalando PyTorch CUDA cu124...
python -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 (
    echo [ERRO] Falha ao instalar PyTorch CUDA.
    exit /b 1
)
exit /b 0

:ensure_torch_cpu
echo [INFO] GPU NVIDIA nao detectada. Validando PyTorch CPU...
python -c "import torch"
if errorlevel 1 goto :install_torch_cpu
echo [INFO] PyTorch ja instalado. Pulando reinstalacao.
exit /b 0

:install_torch_cpu
echo [INFO] PyTorch nao encontrado. Instalando versao CPU...
python -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo [ERRO] Falha ao instalar PyTorch CPU.
    exit /b 1
)
exit /b 0

:main

set "ENV_NAME=unsloth-infer"
set "PYTHON_VERSION=3.10"
set "SCRIPT_PATH=%~dp0simple_inference_unsloth.py"
set "PROMPTS_FILE=%~dp0prompts_ptbr.txt"
set "DEFAULT_PROMPT=campina grande e uma cidade realmente muito grande"
set "PHRASE1=hoje eu acordei cedo e fui caminhar na praia com um amigo"
set "PHRASE2=o vento estava forte mas o dia estava bonito e tranquilo"

where conda >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Conda nao encontrado no PATH.
    echo Abra o Anaconda Prompt, ou adicione Conda ao PATH e rode novamente.
    exit /b 1
)

for /f "delims=" %%i in ('conda info --base') do set "CONDA_BASE=%%i"
if not defined CONDA_BASE (
    echo [ERRO] Nao foi possivel identificar o base do Conda.
    exit /b 1
)

call "%CONDA_BASE%\condabin\conda.bat" activate base

conda env list | findstr /R /C:"^%ENV_NAME% " >nul 2>&1
if errorlevel 1 (
    echo [INFO] Criando ambiente "%ENV_NAME%" com Python %PYTHON_VERSION%...
    conda create -y -n "%ENV_NAME%" python=%PYTHON_VERSION%
    if errorlevel 1 (
        echo [ERRO] Falha ao criar o ambiente Conda.
        exit /b 1
    )
)

call "%CONDA_BASE%\condabin\conda.bat" activate "%ENV_NAME%"

echo [INFO] Atualizando pip...
python -m pip install --upgrade pip
if errorlevel 1 (
    echo [ERRO] Falha ao atualizar pip.
    exit /b 1
)

call :ensure_torch
if errorlevel 1 exit /b 1

echo [INFO] Instalando dependencias de inferencia TTS...
python -m pip install "transformers==4.56.2" "peft==0.15.2" accelerate sentencepiece safetensors huggingface_hub scipy snac bitsandbytes
if errorlevel 1 (
    echo [ERRO] Falha ao instalar dependencias.
    exit /b 1
)

echo [INFO] Removendo pacotes opcionais que causam conflito (se existirem)...
python -m pip uninstall -y torchao triton triton-windows xformers unsloth unsloth_zoo >nul 2>&1

if not exist "%SCRIPT_PATH%" (
    echo [ERRO] Script de inferencia nao encontrado: "%SCRIPT_PATH%"
    exit /b 1
)

echo.
echo [INFO] Detectando GPU no ambiente...
python -c "import torch; print('cuda_available=', torch.cuda.is_available()); print('cuda_device_count=', torch.cuda.device_count()); print('cuda_device=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'); print('torch_version=', torch.__version__)"

echo.
echo [INFO] Rodando inferencia TTS nos dois modelos...
echo [INFO] Uso: setup_and_run_inference.bat
echo [INFO]   Sem argumentos: usa arquivo UTF-8 de frases (prompts_ptbr.txt).
echo [INFO] Uso: setup_and_run_inference.bat "frase 1" "frase 2" ...
echo [INFO]   Com argumentos: sintetiza cada frase entre aspas.
echo [INFO] Uso: setup_and_run_inference.bat --file "caminho\frases.txt"
echo [INFO]   Arquivo de frases: uma frase por linha (UTF-8).
if "%~1"=="" (
    if exist "%PROMPTS_FILE%" (
        echo [INFO] Modo default: arquivo de frases UTF-8.
        python "%SCRIPT_PATH%" --backend transformers --model all --prompts-file "%PROMPTS_FILE%" --max-audio-tokens 800 --max-time 900
    ) else (
        echo [AVISO] prompts_ptbr.txt nao encontrado. Usando fallback em linha de comando.
        python "%SCRIPT_PATH%" --backend transformers --model all --prompts "%PHRASE1%" "%PHRASE2%" --max-audio-tokens 800 --max-time 900
    )
) else if /I "%~1"=="--file" (
    if "%~2"=="" (
        echo [ERRO] Informe o caminho do arquivo apos --file
        exit /b 1
    )
    echo [INFO] Modo arquivo customizado: %~2
    python "%SCRIPT_PATH%" --backend transformers --model all --prompts-file "%~2" --max-audio-tokens 800 --max-time 900
) else (
    echo [INFO] Modo parametrizado: frases da linha de comando.
    python "%SCRIPT_PATH%" --backend transformers --model all --prompts %* --max-audio-tokens 800 --max-time 900
)
set "RUN_EXIT=%ERRORLEVEL%"

echo.
if "%RUN_EXIT%"=="0" (
    echo [OK] Execucao finalizada.
) else (
    echo [AVISO] A execucao terminou com erro em um ou mais modelos.
)

echo.
echo [INFO] Ambiente ativo: %ENV_NAME%
echo [INFO] Para rodar manualmente depois:
echo        conda activate %ENV_NAME%
echo        python "%SCRIPT_PATH%" --backend transformers --model all --prompts-file "%PROMPTS_FILE%" --max-audio-tokens 800 --max-time 900
echo        python "%SCRIPT_PATH%" --backend transformers --model all --prompts "%PHRASE1%" "%PHRASE2%" --max-audio-tokens 800 --max-time 900
echo        python "%SCRIPT_PATH%" --backend transformers --model all --prompts "frase um" "frase dois" --max-audio-tokens 800 --max-time 900
echo        python "%SCRIPT_PATH%" --backend transformers --model lgris --prompt "%DEFAULT_PROMPT%" --max-audio-tokens 500 --max-time 900
echo [INFO] Se o modelo Artoo falhar com acesso, faca login no Hugging Face:
echo        pip install "huggingface_hub[cli]"
echo        hf auth login

exit /b %RUN_EXIT%
