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

:pin_torch_stack
where nvidia-smi >nul 2>&1
if errorlevel 1 goto :pin_torch_cpu
goto :pin_torch_gpu

:pin_torch_gpu
echo [INFO] Fixando stack torch CUDA (2.6.0 cu124)...
python -m pip install --upgrade --no-deps torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 (
    echo [ERRO] Falha ao fixar stack torch CUDA.
    exit /b 1
)
exit /b 0

:pin_torch_cpu
echo [INFO] Fixando stack torch CPU (2.6.0)...
python -m pip install --upgrade --no-deps torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo [ERRO] Falha ao fixar stack torch CPU.
    exit /b 1
)
exit /b 0

:main
set "DEPS_ONLY=0"
if /I "%~1"=="--deps-only" set "DEPS_ONLY=1"

set "ENV_NAME=unsloth-finetune"
set "PYTHON_VERSION=3.10"
set "SCRIPT_DIR=%~dp0"
set "PREP_SCRIPT=%SCRIPT_DIR%prepare_unsloth_tts_dataset.py"
set "TRAIN_SCRIPT=%SCRIPT_DIR%train_unsloth_tts_from_checkpoint.py"
set "MANIFEST_CSV=%SCRIPT_DIR%data\cuts_manifest.csv"
set "AUDIO_ROOT=%SCRIPT_DIR%data"
set "READY_DIR=%SCRIPT_DIR%data\unsloth_tts_ready"
set "TRAIN_JSONL=%READY_DIR%\train.jsonl"
set "VALID_JSONL=%READY_DIR%\valid.jsonl"
set "PROMPTS_FILE=%READY_DIR%\smoke_prompts.txt"
set "ADAPTER_REPO=ArtooDtoo/Orpheus_PTBR_FT_Unsloth_Chk-1800"
set "RUN_NAME=artoodtoo_ft_e3"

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

echo [INFO] Instalando dependencias de fine-tune TTS...
python -m pip install --upgrade ^
  "transformers==4.56.2" "trl==0.22.2" ^
  "datasets>=3.4.1,<4.0.0" accelerate peft bitsandbytes ^
  snac scipy soundfile matplotlib sentencepiece "huggingface_hub<1.0"
if errorlevel 1 (
    echo [ERRO] Falha ao instalar dependencias.
    exit /b 1
)
echo [INFO] Ajustando stack Unsloth sem quebrar CUDA...
python -m pip install --upgrade --no-deps unsloth unsloth_zoo triton-windows==3.2.0.post21
if errorlevel 1 (
    echo [ERRO] Falha ao instalar stack Unsloth.
    exit /b 1
)
python -m pip uninstall -y torchao triton xformers >nul 2>&1
echo [INFO] Dependencias OK.
python -c "import torch, torchvision, unsloth; print('[INFO] torch=', torch.__version__); print('[INFO] torchvision=', torchvision.__version__); print('[INFO] unsloth ok')"
if errorlevel 1 (
    echo [ERRO] Falha ao validar stack de treino TTS ^(torch/torchvision/unsloth^).
    exit /b 1
)
if "%DEPS_ONLY%"=="1" (
    echo [OK] Modo --deps-only concluido - ArtooDtoo.
    exit /b 0
)

if not exist "%PREP_SCRIPT%" (
    echo [ERRO] Script de preparo nao encontrado: "%PREP_SCRIPT%"
    exit /b 1
)
if not exist "%TRAIN_SCRIPT%" (
    echo [ERRO] Script de treino nao encontrado: "%TRAIN_SCRIPT%"
    exit /b 1
)

echo.
echo [INFO] Preparando dataset local para treino...
python "%PREP_SCRIPT%" --manifest-csv "%MANIFEST_CSV%" --audio-root "%AUDIO_ROOT%" --output-dir "%READY_DIR%"
if errorlevel 1 (
    echo [ERRO] Falha ao preparar dataset.
    exit /b 1
)

echo.
echo [INFO] Iniciando fine-tune (1 epoca) do checkpoint ArtooDtoo...
python "%TRAIN_SCRIPT%" ^
  --adapter-repo "%ADAPTER_REPO%" ^
  --run-name "%RUN_NAME%" ^
  --train-jsonl "%TRAIN_JSONL%" ^
  --valid-jsonl "%VALID_JSONL%" ^
  --output-root "%SCRIPT_DIR%outputs\finetune" ^
  --epochs 1 ^
  --max-seq-length 1024 ^
  --prompts-file "%PROMPTS_FILE%" ^
  --inference-max-prompts 3 ^
  --inference-max-audio-tokens 500 ^
  --inference-max-time 900
set "RUN_EXIT=%ERRORLEVEL%"

echo.
if "%RUN_EXIT%"=="0" (
    echo [OK] Fine-tune ArtooDtoo finalizado.
    echo [OK] Verifique: "%SCRIPT_DIR%outputs\finetune\%RUN_NAME%"
) else (
    echo [AVISO] Fine-tune terminou com erro.
)

echo [INFO] Se precisar autenticar no HF:
echo        pip install "huggingface_hub[cli]"
echo        hf auth login
exit /b %RUN_EXIT%
