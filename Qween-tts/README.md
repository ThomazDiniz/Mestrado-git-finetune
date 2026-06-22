## Qween-TTS — Fine-tune de sotaque (Qwen3-TTS)

Este repositório padroniza **finetune reprodutível em Docker** do **Qwen3-TTS** para **ajuste fino de sotaque PT-BR** (ex.: sotaque paraibano), usando o dataset em `filtered_char/`.

As regras do experimento estão em `DIRECTIVAS_EXPERIMENTO.md`.

### Pré-requisitos
- Windows + Docker Desktop com suporte a GPU (`--gpus all`)
- NVIDIA driver instalado

### Estrutura por execução
Cada run cria:

```
experiments/<RUN_NAME>/
  train.log
  prep/
  run/
  artifacts/
  inference/
```

### Rodar finetune (Docker)
No PowerShell (ou CMD), na raiz do repo:

```bat
set RUN_NAME=pb_001
set INIT_MODEL_PATH=Qwen/Qwen3-TTS-12Hz-1.7B-Base
set TOKENIZER_MODEL_PATH=Qwen/Qwen3-TTS-Tokenizer-12Hz
set SPEAKER_NAME=pb_sotaque
set NUM_EPOCHS=3
set BATCH_SIZE=2
set ACCUM=4
set LR=2e-6
set NUM_WORKERS=2
set LOG_EVERY=10
set ATTN_IMPL=sdpa
set PRECISION=bf16
set SAVE_TOP_K=3

run_finetune.bat
```

### Rodar inferência (baseline + checkpoints)

```bat
set RUN_NAME=pb_001
set INIT_MODEL_PATH=Qwen/Qwen3-TTS-12Hz-1.7B-Base
set SPEAKER_NAME=pb_sotaque
set DEVICE=cuda:0
set PRECISION=bf16
set ATTN_IMPL=sdpa

run_infer.bat
```

Os WAVs ficam em `experiments/<RUN_NAME>/inference/`:
- `baseline_case_01.wav` ... `baseline_case_05.wav`
- `checkpoint-epoch-000_case_01.wav` ... etc.

### Observações importantes
- O Qwen3-TTS **já suporta Português**, então o finetune aqui é focado em **sotaque** (não “aprender idioma do zero”).
- O `prep/` gera uma cópia **24kHz mono** em `prep/wavs_24k/` (recomendação do pipeline do Qwen3-TTS).
- Por padrão são **3 épocas**; ao **fim de cada época** é gravado um diretório `run/checkpoint-epoch-000`, `001`, `002`, … Mantenha `SAVE_TOP_K >= NUM_EPOCHS` para não apagar checkpoints antigos.
- **Queda de energia / retomar o mesmo `RUN_NAME`:** com `prep/` íntegro (`dataset_stats.json` + `train_with_codes.jsonl`), use `set RESUME_EXPERIMENT=1` antes do `run_finetune.bat`. O **prep é reaproveitado**; o **treino recomeça do modelo base** (não há restauração do progresso no meio da época).

### Docker: evitar rebuild de ~10 min a cada run
- Há um **`.dockerignore`** para o contexto de build não incluir `filtered_char/`, `experiments/`, etc. (só o que o `Dockerfile` precisa). Assim o `docker build` costuma ficar **rápido** quando o cache acerta.
- **`scripts/windows/Ensure-DockerImage.ps1`** pula o `docker build` se a imagem `qweentts:latest` já existir e **`docker/Dockerfile` + `docker/requirements.txt`** não mudaram desde o último build (marca em `.docker/build_inputs.sha256`).
- **Forçar rebuild:** `set FORCE_DOCKER_BUILD=1` antes do `.bat`, ou apague `.docker\build_inputs.sha256`.
- **Nunca buildar** (só se imagem já existir): `set SKIP_DOCKER_BUILD=1` — se não houver imagem, o script ainda builda.

### Onde estão os logs (erros / auditoria)
- **Dentro do experimento (Linux/container):** `experiments/<RUN_NAME>/train.log` (stdout/stderr do pipeline) e `experiments/<RUN_NAME>/pipeline_errors.log` (tracebacks Python + marcos `FAILED:` do shell).
- **No Windows (host):** pasta `logs/` — transcript completo de `docker build` + `docker run` em `finetune_windows_<RUN_NAME>_<timestamp>.log` (e equivalentes para infer/synth); marcos curtos em `logs/run_finetune_last.txt`, `run_infer_last.txt`, `run_synth_baseline_last.txt`.

