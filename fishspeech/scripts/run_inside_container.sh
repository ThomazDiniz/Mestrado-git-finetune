#!/usr/bin/env bash
# Orquestra preparação, download do fish-speech-1.5, VQ extract, protobuf, treino LoRA,
# gráficos/métricas e inferência por checkpoint. Tudo espelhado em train.log (tee).
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/project}"
FISH_ROOT="${FISH_ROOT:-/opt/fish-speech}"
SCRIPTS_DIR="${PROJECT_ROOT}/scripts"
RUN_NAME="${RUN_NAME:-paraiba_$(date +%Y%m%d_%H%M%S)}"
EXPERIMENT_DIR="${PROJECT_ROOT}/experiments/${RUN_NAME}"
PREP_DIR="${EXPERIMENT_DIR}/prep"
DATASET_STATS="${PREP_DIR}/data/dataset_stats.json"
RUN_DIR="${EXPERIMENT_DIR}/run"
ART_DIR="${EXPERIMENT_DIR}/artifacts"
LOGFILE="${EXPERIMENT_DIR}/train.log"

GPU_COUNT="${GPU_COUNT:-1}"
# Épocas sintéticas (ver STEPS_PER_EPOCH abaixo). Com -e MAX_STEPS=N fixa passos e ignora este cálculo.
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
MAX_STEPS="${MAX_STEPS:-}"
BATCH_SIZE="${BATCH_SIZE:-4}"
ACCUM="${ACCUM:-1}"
LR="${LR:-1e-4}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
# NUM_WORKERS=0 evita subprocessos do DataLoader (com bind-mount Windows costuma destravar o 1º batch).
# Suba para 2–4 só se I/O for rápido e estável.
NUM_WORKERS="${NUM_WORKERS:-0}"
VQ_BATCH="${VQ_BATCH:-8}"
VQ_WORKERS="${VQ_WORKERS:-4}"
BUILD_WORKERS="${BUILD_WORKERS:-16}"
LORA_CONFIG="${LORA_CONFIG:-r_8_alpha_16}"
LIMIT_VAL_BATCHES="${LIMIT_VAL_BATCHES:-32}"
# Métricas Lightning/TensorBoard + linhas no train.log (valores baixos = mais linhas no arquivo)
LOG_EVERY="${LOG_EVERY:-5}"

SKIP_PREPROCESS="${SKIP_PREPROCESS:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_POST="${SKIP_POST:-0}"
SKIP_INFER="${SKIP_INFER:-0}"
INFER_BASELINE="${INFER_BASELINE:-1}"
INFER_EVERY_N_CHECKPOINTS="${INFER_EVERY_N_CHECKPOINTS:-1}"

HF_MODEL_ID="${HF_MODEL_ID:-fishaudio/fish-speech-1.5}"
HF_LOCAL_DIR="${HF_LOCAL_DIR:-${PROJECT_ROOT}/.cache/fish-models/fish-speech-1.5}"
VQ_CONFIG="${VQ_CONFIG:-firefly_gan_vq}"
SPEAKER_ID="${SPEAKER_ID:-PB_PARAIBA}"

# Cinco frases pt-BR para inferência de avaliação (editável).
INFER_PHRASES_FILE="${INFER_PHRASES_FILE:-${PROJECT_ROOT}/scripts/inference_phrases_ptbr.txt}"

LISTEN_ART="${ART_DIR}/listening_comparison"
mkdir -p "${EXPERIMENT_DIR}" "${PREP_DIR}" "${ART_DIR}" "${LISTEN_ART}"
touch "${LOGFILE}"
cp -f "${INFER_PHRASES_FILE}" "${LISTEN_ART}/synthesis_phrases_ptbr.txt"

# tee com stdout/stderr linha-a-linha → tanto o console (Docker) como train.log atualizam juntos
if command -v stdbuf >/dev/null 2>&1; then
  exec > >(stdbuf -oL -eL tee -a "${LOGFILE}") 2>&1
else
  exec > >(tee -a "${LOGFILE}") 2>&1
fi

section() {
  echo ""
  echo "===================================================================="
  echo "$*"
  echo "===================================================================="
}

# Heartbeat com UTC para não parecer travado durante passos longos (I/O, HF, VQGAN, treino).
log_ts() {
  echo "[$(date -u +"%Y-%m-%dT%H:%M:%SZ")] $*"
}

log_ts "Pipeline iniciado | RUN_NAME=${RUN_NAME} | EXPERIMENT_DIR=${EXPERIMENT_DIR}"
log_ts "STDOUT+STDERR → tee → ${LOGFILE}"

section "Conformidade com EXPERIMENTO_DIRETIVAS.md"
echo "Este run segue as diretivas do ficheiro EXPERIMENTO_DIRETIVAS.md na raiz do projeto:"
echo "  artefactos 1–7, logs em train.log (tee), eval por época sintética, inferência por checkpoint guardado."
echo "train.log=${LOGFILE}"

section "Checklist final (ver rodapé) + logs duplicados: terminal e ${LOGFILE}"

section "Identificação do experimento"
echo "run_name=${RUN_NAME}"
echo "checkpoint_hub=${HF_MODEL_ID}"
echo "local_checkpoint_dir=${HF_LOCAL_DIR}"
echo "Fish Speech código: github.com/fishaudio/fish-speech (tag v1.5.0 no Docker)"
echo "modelo_base=fish-speech-1.5 (LLAMA + VQGAN Firefly)"

section "Fine-tuning para português do Brasil (pt-BR)"
echo "Todos os dados de texto usados como alvo (*.lab produzidas a partir do metadata.csv) estão em português brasileiro (corpus Paraíba / filtered_char)."
echo "As frases de síntese para testes de áudio estão em pt-BR (ver artifacts/listening_comparison/synthesis_phrases_ptbr.txt)."
echo "O modelo fish-speech-1.5 é multimodal multilingual e inclui português nos idiomas suportados (card oficial no Hugging Face)."

section "Perfil da máquina / ambiente (dissertação / relatório)"
log_ts "collect_machine_stats.py (nvidia-smi / PyTorch pode demorar alguns segundos)…"
python "${SCRIPTS_DIR}/collect_machine_stats.py" --out-json "${ART_DIR}/machine_profile.json"
log_ts "collect_machine_stats.py terminou."

section "Hiperparâmetros principais"
echo "NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS} (padrão; MAX_STEPS = épocas × steps/época se MAX_STEPS vazio)"
echo "trainer.max_steps=${MAX_STEPS:-<calculado após tamanho do dataset>}"
echo "data.batch_size=${BATCH_SIZE}"
echo "trainer.accumulate_grad_batches=${ACCUM}"
echo "model.optimizer.lr=${LR}"
echo "max_length (max seq semantic tokens/text bundle)=${MAX_LENGTH}"
echo "data.num_workers=${NUM_WORKERS}"
echo "trainer.log_every_n_steps=${LOG_EVERY}"
echo "trainer.limit_val_batches=${LIMIT_VAL_BATCHES}"
echo "GPU_COUNT(assumido)=${GPU_COUNT}"
echo "INFER_BASELINE=${INFER_BASELINE} INFER_EVERY_N_CHECKPOINTS=${INFER_EVERY_N_CHECKPOINTS}"
echo "INFER_PHRASES_FILE=${INFER_PHRASES_FILE}"

section "Verificação GPU (treino e inferência em CUDA)"
python3 <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit(
        "ERRO: CUDA indisponível no contentor. Use Docker --gpus all e GPU NVIDIA no host."
    )
print("GPU:", torch.cuda.get_device_name(0))
PY
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true

section "Configuração TTS / codec (diretiva: repo, device, sample rate, máscara de loss — Fish Speech 1.5, não SNAC)"
echo "tts_stack=Fish Speech 1.5 + VQGAN Firefly (não utiliza repositório SNAC)"
echo "modelo_hf_repo=${HF_MODEL_ID}"
echo "pesos_locais=${HF_LOCAL_DIR}"
echo "decoder_config_hydra=${VQ_CONFIG}"
echo "vqgan_checkpoint=${HF_LOCAL_DIR}/firefly-gan-vq-fsq-8x1024-21hz-generator.pth"
echo "dispositivo_treino_inferencia=cuda (obrigatório neste pipeline; ver secção GPU)"
echo "sample_rate=definido pelo spec_transform do VQGAN no código fish-speech v1.5.0 (consultar configs oficiais se precisar do valor numérico)"
echo "tokenizer=${HF_LOCAL_DIR}/tokenizer.tiktoken"
echo "máscara_loss_textual=TextToSemantic + dataset semântico (proto); sem flags extra neste wrapper — ver fish_speech/configs/text2semantic_finetune.yaml"

if [[ "${SKIP_PREPROCESS}" != "1" ]]; then
  section "Preparar dataset a partir de filtered_char"
  log_ts "A criar .lab + symlinks para ~todos os segmentos (demora: I/O em disco; ver linhas [prepare_dataset])."
  python "${SCRIPTS_DIR}/prepare_filtered_char_dataset.py" \
    --metadata "${PROJECT_ROOT}/filtered_char/metadata.csv" \
    --wav-dir "${PROJECT_ROOT}/filtered_char/wavs" \
    --output-data-dir "${PREP_DIR}/data/${SPEAKER_ID}" \
    --speaker-id "${SPEAKER_ID}"
  log_ts "prepare_filtered_char_dataset.py terminou."

  log_ts "A gravar cópia legível de dataset_stats em dataset_log_summary.txt…"
  cat "${DATASET_STATS}" | tee "${PREP_DIR}/dataset_log_summary.txt"
else
  section "SKIP_PREPROCESS=1 — pulando conversão filtered_char"
  log_ts "SKIP_PREPROCESS=1 — a usar dados já existentes em prep/data (se houver)."
fi

if [[ ! -f "${DATASET_STATS}" ]]; then
  echo "ERRO: ${DATASET_STATS} não encontrado. Rode com SKIP_PREPROCESS=0."
  exit 1
fi

log_ts "A ler dataset_stats.json (accepted_segments / discard)…"
ACCEPTED="$(jq -r '.accepted_segments' "${DATASET_STATS}")"
READLINES="$(jq -r '.lines_read' "${DATASET_STATS}")"
DISC_JSON="$(jq -c '.discarded' "${DATASET_STATS}")"

section "Estatísticas de dataset"
echo "total_lido_linhas_metadata=${READLINES}"
echo "total_aproveitado_segmentos=${ACCEPTED}"
echo "total_descartado=$(jq -r '.total_discarded' "${DATASET_STATS}") motivos=${DISC_JSON}"

section "Estatísticas extras do texto (corpus pt-BR)"
log_ts "dataset_extended_stats.py (varre metadata + existência de .wav)…"
python "${SCRIPTS_DIR}/dataset_extended_stats.py" \
  --metadata "${PROJECT_ROOT}/filtered_char/metadata.csv" \
  --wav-dir "${PROJECT_ROOT}/filtered_char/wavs" \
  --duration-json "${PROJECT_ROOT}/filtered_char/duration.json" \
  --dataset-stats-json "${DATASET_STATS}" \
  --out-json "${ART_DIR}/dataset_text_stats.json"
log_ts "dataset_extended_stats.py terminou."

EFFECTIVE=$(( BATCH_SIZE * ACCUM * GPU_COUNT ))
STEPS_PER_EPOCH=$(( (ACCEPTED + EFFECTIVE - 1) / EFFECTIVE ))
if [[ "${STEPS_PER_EPOCH}" -lt 1 ]]; then STEPS_PER_EPOCH=1; fi

if [[ -z "${MAX_STEPS}" ]]; then
  MAX_STEPS=$(( NUM_TRAIN_EPOCHS * STEPS_PER_EPOCH ))
fi

VAL_INTERVAL="${VAL_INTERVAL:-${STEPS_PER_EPOCH}}"
# Checkpoint apenas no fim de cada época sintética (não há guardas intra-época).
CKPT_EVERY="${STEPS_PER_EPOCH}"
# Mantém só os últimos NUM_TRAIN_EPOCHS checkpoints (= um por época, ex. 3 épocas → 3 .ckpt).
SAVE_TOP_K="${SAVE_TOP_K:-${NUM_TRAIN_EPOCHS}}"

echo "época_sintética_steps=${STEPS_PER_EPOCH} (ceil(accepted / (batch*accum*gpus)))"
echo "NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS} -> trainer.max_steps=${MAX_STEPS} (${NUM_TRAIN_EPOCHS} × ${STEPS_PER_EPOCH})"
echo "trainer.val_check_interval=${VAL_INTERVAL} (= STEPS_PER_EPOCH por defeito → uma validação / eval_loss por época sintética)"
echo "callbacks.model_checkpoint.every_n_train_steps=${CKPT_EVERY} (fixo: uma gravação por época sintética)"
echo "callbacks.model_checkpoint.save_top_k=${SAVE_TOP_K} (default = NUM_TRAIN_EPOCHS; últimos checkpoints por step)"
log_ts "STEPS_PER_EPOCH=${STEPS_PER_EPOCH} MAX_STEPS=${MAX_STEPS} definidos; próximo passo: pesos Hugging Face."

section "Download pesos Hugging Face (requer licença / token se o hub exigir)"
log_ts "hf download ${HF_MODEL_ID} → ${HF_LOCAL_DIR} (rede; pode demorar vários minutos se vazio)…"
mkdir -p "${HF_LOCAL_DIR}"
if [[ -n "${HF_TOKEN:-}" ]]; then
  export HF_TOKEN
fi
hf download "${HF_MODEL_ID}" --local-dir "${HF_LOCAL_DIR}"
log_ts "Download Hugging Face concluído (ou já estava em cache)."

mkdir -p "${FISH_ROOT}/checkpoints"
ln -sfn "${HF_LOCAL_DIR}" "${FISH_ROOT}/checkpoints/fish-speech-1.5"

VQ_FULL="${HF_LOCAL_DIR}/firefly-gan-vq-fsq-8x1024-21hz-generator.pth"

section "Ligar data/ do Fish Speech ao experimento"
log_ts "Symlink data: ${PREP_DIR}/data → ${FISH_ROOT}/data"
ln -sfn "${PREP_DIR}/data" "${FISH_ROOT}/data"

log_ts "cd ${FISH_ROOT} (código Fish Speech)"
cd "${FISH_ROOT}"

if [[ "${SKIP_PREPROCESS}" != "1" ]]; then
  section "Extração de tokens semânticos (VQGAN)"
  log_ts "extract_vq.py em todos os .wav (GPU/CPU pesado; barras de progresso do script abaixo)…"
  python tools/vqgan/extract_vq.py data \
    --num-workers "${VQ_WORKERS}" \
    --batch-size "${VQ_BATCH}" \
    --config-name "${VQ_CONFIG}" \
    --checkpoint-path "${VQ_FULL}"
  log_ts "extract_vq.py terminou."

  section "Empacotar protobuf"
  log_ts "build_dataset.py (protobuf)…"
  python tools/llama/build_dataset.py \
    --input "data" \
    --output "data/protos" \
    --text-extension .lab \
    --num-workers "${BUILD_WORKERS}"
  log_ts "build_dataset.py terminou."
else
  section "SKIP_PREPROCESS=1 — assumindo .npy e protos já presentes em ${PREP_DIR}/data"
  log_ts "Sem extract_vq/build_dataset neste run (SKIP_PREPROCESS=1)."
fi

if [[ "${SKIP_TRAIN}" != "1" ]]; then
  section "Treino LoRA (text2semantic_finetune, accelerator=gpu)"
  export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
  # TTY (-t no docker) + barra tqdm; mantém progress visível no console e no tee
  export PL_DISABLE_PROGRESS_BAR="${PL_DISABLE_PROGRESS_BAR:-0}"
  export TQDM_MININTERVAL="${TQDM_MININTERVAL:-0.5}"
  export TQDM_DISABLE="${TQDM_DISABLE:-0}"
  log_ts "Treino: log_every_n_steps=${LOG_EVERY} (métricas no console + train.log; TensorBoard em ${RUN_DIR}/tensorboard). NUM_WORKERS=${NUM_WORKERS}"
  log_ts "Se o log parar após \"Read total … groups\" por muito tempo: use NUM_WORKERS=0 (defeito agora) ou disco Linux/WSL."
  log_ts "Início fish_speech/train.py | max_steps=${MAX_STEPS} | ~${NUM_TRAIN_EPOCHS} épocas sintéticas — saída Lightning abaixo."
  if command -v stdbuf >/dev/null 2>&1; then
    TRAIN_PREFIX=(stdbuf -oL -eL)
  else
    TRAIN_PREFIX=()
  fi
  "${TRAIN_PREFIX[@]}" python fish_speech/train.py --config-name text2semantic_finetune \
    project="${RUN_NAME}" \
    pretrained_ckpt_path="${HF_LOCAL_DIR}" \
    paths.run_dir="${RUN_DIR}" \
    max_length="${MAX_LENGTH}" \
    "+lora@model.model.lora_config=${LORA_CONFIG}" \
    trainer.accelerator=gpu \
    trainer.devices="${GPU_COUNT}" \
    trainer.max_steps="${MAX_STEPS}" \
    trainer.val_check_interval="${VAL_INTERVAL}" \
    trainer.limit_val_batches="${LIMIT_VAL_BATCHES}" \
    "+trainer.log_every_n_steps=${LOG_EVERY}" \
    "+trainer.enable_progress_bar=true" \
    trainer.accumulate_grad_batches="${ACCUM}" \
    data.batch_size="${BATCH_SIZE}" \
    data.num_workers="${NUM_WORKERS}" \
    model.optimizer.lr="${LR}" \
    callbacks.model_checkpoint.every_n_train_steps="${CKPT_EVERY}" \
    callbacks.model_checkpoint.save_top_k="${SAVE_TOP_K}" \
    "+callbacks.model_checkpoint.verbose=true"
  log_ts "Treino Lightning terminou."
else
  section "SKIP_TRAIN=1 — pulando treino"
  log_ts "SKIP_TRAIN=1 — sem fish_speech/train.py neste run."
fi

if [[ "${SKIP_POST}" != "1" ]]; then
  section "Tempos médios por step / por época sintética + perdas por step/época (métricas e gráficos)"
  log_ts "synthesize_artifacts.py (TensorBoard → CSV/PNG)…"
  python "${SCRIPTS_DIR}/synthesize_artifacts.py" \
    --run-root "${RUN_DIR}" \
    --out-dir "${ART_DIR}" \
    --steps-per-epoch "${STEPS_PER_EPOCH}"

  section "Resumo eval_loss por época sintética (diretiva 7 — também nos logs do Trainer acima)"
  if [[ -f "${ART_DIR}/metrics/eval_loss_synthetic_epoch.csv" ]]; then
    cat "${ART_DIR}/metrics/eval_loss_synthetic_epoch.csv"
  else
    echo "AVISO: eval_loss_synthetic_epoch.csv ausente (sem métricas val no TensorBoard ou nomes de tags diferentes)."
  fi
  section "Tempos exportados (treino — diretivas 2 e 3)"
  if [[ -f "${ART_DIR}/metrics/timing_summary.json" ]]; then
    cat "${ART_DIR}/metrics/timing_summary.json"
  fi
  log_ts "synthesize_artifacts.py e resumos de métricas concluídos."
else
  section "SKIP_POST=1 — pulando gráficos"
  log_ts "SKIP_POST=1 — sem synthesize_artifacts / CSV de métricas."
fi

if [[ "${SKIP_INFER}" != "1" ]]; then
  # shellcheck source=infer_five_phrases_lib.sh
  source "${SCRIPTS_DIR}/infer_five_phrases_lib.sh"

  section "Prompt de referência (.wav real ou segment_*.npy do extract_vq)"
  log_ts "Inferência: preparar prompt semântico (VQGAN: wav→tokens, ou reutilizar segment_*.npy)…"
  # WAVs com 0 bytes (ex.: placeholder OneDrive) não aparecem no find do Linux no bind-mount; tokens .npy costumam estar presentes.
  PROMPT_DIR="${EXPERIMENT_DIR}/_prompt_cache"
  mkdir -p "${PROMPT_DIR}"
  mapfile -t _wavs < <(find "${PREP_DIR}/data" -type f -name '*.wav' -size +0c 2>/dev/null | sort | head -n 1)
  REF_WAV="${_wavs[0]:-}"
  if [[ -n "${REF_WAV}" ]]; then
    REF_LAB="${REF_WAV%.wav}.lab"
    REF_TEXT="$(tr -d '\r' < "${REF_LAB}" | head -n 1)"
    echo "reference_wav=${REF_WAV}"
    cp -f "${REF_WAV}" "${LISTEN_ART}/reference_prompt.wav"
    printf '%s\n' "${REF_TEXT}" > "${LISTEN_ART}/reference_prompt_transcript.txt"
    log_ts "VQGAN: codificar áudio de referência em tokens (${REF_WAV})…"
    python tools/vqgan/inference.py \
      -i "${REF_WAV}" \
      -o "${PROMPT_DIR}/ref.wav" \
      --config-name "${VQ_CONFIG}" \
      --checkpoint-path "${VQ_FULL}" \
      --device cuda
    PROMPT_NPY="${PROMPT_DIR}/ref.npy"
  else
    mapfile -t _npys < <(find "${PREP_DIR}/data" -type f -name 'segment_*.npy' -size +0c 2>/dev/null | sort | head -n 1)
    PROMPT_NPY="${_npys[0]:-}"
    if [[ -z "${PROMPT_NPY}" ]]; then
      echo "ERRO: nenhum .wav (>0 bytes) nem segment_*.npy (>0 bytes) em ${PREP_DIR}/data"
      echo "      Dica: sincronize os WAVs no disco (evite ficheiros só na nuvem) ou regenere .npy com SKIP_PREPROCESS=0."
      exit 1
    fi
    REF_LAB="${PROMPT_NPY%.npy}.lab"
    if [[ ! -f "${REF_LAB}" ]]; then
      echo "ERRO: ${REF_LAB} não encontrado (esperado ao lado de ${PROMPT_NPY})"
      exit 1
    fi
    REF_TEXT="$(tr -d '\r' < "${REF_LAB}" | head -n 1)"
    echo "reference_prompt_tokens=${PROMPT_NPY}"
    printf '%s\n' "${REF_TEXT}" > "${LISTEN_ART}/reference_prompt_transcript.txt"
    log_ts "VQGAN: decodificar tokens de referência em áudio (${PROMPT_NPY})…"
    python tools/vqgan/inference.py \
      -i "${PROMPT_NPY}" \
      -o "${LISTEN_ART}/reference_prompt.wav" \
      --config-name "${VQ_CONFIG}" \
      --checkpoint-path "${VQ_FULL}" \
      --device cuda
  fi
  if [[ ! -f "${PROMPT_NPY}" ]]; then
    echo "ERRO: ${PROMPT_NPY} não existe ou não foi gerado"
    exit 1
  fi
  log_ts "Prompt .npy pronto; iniciando sínteses por checkpoint."

  if [[ "${INFER_BASELINE}" == "1" ]]; then
    section "Áudio de comparação: baseline pré‑treino (5 frases pt-BR, CUDA)"
    log_ts "Baseline pré-treino: 5 frases…"
    BASE_WORK="/tmp/fs_baseline_infer_${RUN_NAME}"
    rm -rf "${BASE_WORK}"
    mkdir -p "${BASE_WORK}"
    _IF_FISH="${FISH_ROOT}"
    _IF_MODEL="${HF_LOCAL_DIR}"
    _IF_OUT_PREFIX="${LISTEN_ART}/baseline"
    _IF_WORK_PARENT="${BASE_WORK}"
    _IF_PHRASES="${INFER_PHRASES_FILE}"
    _IF_VQ="${VQ_FULL}"
    _IF_VQCFG="${VQ_CONFIG}"
    _IF_PROMPTTXT="${REF_TEXT}"
    _IF_PROMPTNP="${PROMPT_NPY}"
    infer_five_phrases_run
    rm -rf "${BASE_WORK}"
    log_ts "Baseline (5 frases) concluído."
  fi

  section "Inferência para checkpoints salvos (amostragem a cada N; INFER_EVERY_N_CHECKPOINTS=${INFER_EVERY_N_CHECKPOINTS})"
  INFER_OUT="${EXPERIMENT_DIR}/inference_audio"
  MERGE_ROOT="${EXPERIMENT_DIR}/inference_merged"
  mkdir -p "${INFER_OUT}" "${MERGE_ROOT}"
  shopt -s nullglob
  mapfile -t CKPTS < <(ls -1v "${RUN_DIR}/checkpoints"/step_*.ckpt 2>/dev/null || true)
  if [[ "${#CKPTS[@]}" -eq 0 ]]; then
    echo "AVISO: nenhum step_*.ckpt encontrado em ${RUN_DIR}/checkpoints"
  fi
  log_ts "Checkpoints para inferência: ${#CKPTS[@]} ficheiro(s) step_*.ckpt."
  ic=0
  for CKPT in "${CKPTS[@]}"; do
    ic=$((ic + 1))
    if (( (ic - 1) % INFER_EVERY_N_CHECKPOINTS != 0 )); then
      echo "---- pulando infer ${CKPT} (INFER_EVERY_N_CHECKPOINTS=${INFER_EVERY_N_CHECKPOINTS}) ----"
      continue
    fi
    base="$(basename "${CKPT}" .ckpt)"
    merged="${MERGE_ROOT}/${base}"
    log_ts "Checkpoint ${ic}/${#CKPTS[@]}: merge LoRA + 5 frases → ${base}"
    echo "---- merge + infer 5 frases ${base} (CUDA) ----"
    log_ts "merge_lora.py a fundir ${base}…"
    python tools/llama/merge_lora.py \
      --lora-config "${LORA_CONFIG}" \
      --base-weight "${HF_LOCAL_DIR}" \
      --lora-weight "${CKPT}" \
      --output "${merged}"
    log_ts "merge_lora.py ${base} concluído; generate + VQGAN decode (5 frases)."
    WORK="/tmp/infer_${RUN_NAME}_${base}_$$"
    rm -rf "${WORK}"
    mkdir -p "${WORK}"
    _IF_FISH="${FISH_ROOT}"
    _IF_MODEL="${merged}"
    _IF_OUT_PREFIX="${INFER_OUT}/${base}"
    _IF_WORK_PARENT="${WORK}"
    _IF_PHRASES="${INFER_PHRASES_FILE}"
    _IF_VQ="${VQ_FULL}"
    _IF_VQCFG="${VQ_CONFIG}"
    _IF_PROMPTTXT="${REF_TEXT}"
    _IF_PROMPTNP="${PROMPT_NPY}"
    infer_five_phrases_run
    rm -rf "${WORK}"
    log_ts "Inferência ${base} concluída."
  done

  section "Manifesto de audição (referência / baseline / inferidos)"
  log_ts "build_listening_manifest.py…"
  MAN_ARGS=(
    --reference-wav "${LISTEN_ART}/reference_prompt.wav"
    --reference-transcript-path "${LISTEN_ART}/reference_prompt_transcript.txt"
    --inference-dir "${INFER_OUT}"
    --synth-text-path "${LISTEN_ART}/synthesis_phrases_ptbr.txt"
    --baseline-dir "${LISTEN_ART}"
    --out-json "${LISTEN_ART}/listening_comparison_manifest.json"
  )
  python "${SCRIPTS_DIR}/build_listening_manifest.py" "${MAN_ARGS[@]}"
  log_ts "listening_comparison_manifest.json gravado."

  section "Merge final (último checkpoint disponível)"
  last_ckpt="${CKPTS[-1]:-}"
  if [[ -n "${last_ckpt}" ]]; then
    log_ts "merge_lora.py (pesos finais fundidos)…"
    FINAL_MERGED="${EXPERIMENT_DIR}/final_merged_llama"
    python tools/llama/merge_lora.py \
      --lora-config "${LORA_CONFIG}" \
      --base-weight "${HF_LOCAL_DIR}" \
      --lora-weight "${last_ckpt}" \
      --output "${FINAL_MERGED}"
    echo "final_merged_llama=${FINAL_MERGED}"
    echo "final_lora_ckpt=${last_ckpt}"
    log_ts "Merge final concluído."
  else
    echo "AVISO: sem checkpoint para merge final"
  fi
else
  section "SKIP_INFER=1 — pulando inferência por checkpoint"
  log_ts "SKIP_INFER=1 — sem áudios por checkpoint nem baseline."
fi

section "Checklist final — EXPERIMENTO_DIRETIVAS.md (presente/ausente)"
log_ts "Checklist de artefactos…"
check() {
  local label="$1"
  local path="$2"
  if [[ -e "${path}" ]]; then
    echo "[presente] ${label} -> ${path}"
  else
    echo "[ausente]  ${label} -> ${path}"
  fi
}

check "[log] train.log" "${LOGFILE}"
check "[meta] dataset_stats.json" "${DATASET_STATS}"
check "[dir] tensorboard / run" "${RUN_DIR}"

echo "--- Artefactos numerados (diretivas) ---"
shopt -s nullglob
_ckpts=( "${RUN_DIR}/checkpoints"/step_*.ckpt )
if [[ "${#_ckpts[@]}" -gt 0 ]]; then
  echo "[presente] [1] adaptadores LoRA (step_*.ckpt) -> ${RUN_DIR}/checkpoints (${#_ckpts[@]} ficheiros)"
else
  echo "[ausente]  [1] adaptadores LoRA (step_*.ckpt) -> ${RUN_DIR}/checkpoints"
fi
check "[1b] merge final LLaMA (pesos fundidos)" "${EXPERIMENT_DIR}/final_merged_llama"

check "[2][3] tempo época/step (JSON)" "${ART_DIR}/metrics/timing_summary.json"
check "[2][3] tempo entre logs step (CSV)" "${ART_DIR}/metrics/training_wall_time_between_logged_steps.csv"
check "[2] tempo por época sintética (CSV)" "${ART_DIR}/metrics/estimated_train_wall_seconds_per_synthetic_epoch.csv"

check "[4][5] gráficos PNG (plots/)" "${ART_DIR}/plots"

_inf=( "${EXPERIMENT_DIR}/inference_audio"/step_*_phrase_01.wav )
if [[ "${#_inf[@]}" -gt 0 ]]; then
  echo "[presente] [6] inferência por checkpoint (ex.: step_*_phrase_01.wav) -> ${EXPERIMENT_DIR}/inference_audio"
else
  echo "[ausente]  [6] inferência por checkpoint -> ${EXPERIMENT_DIR}/inference_audio"
fi

check "[7] eval_loss agregado por época (CSV)" "${ART_DIR}/metrics/eval_loss_synthetic_epoch.csv"

echo "--- Outros artefactos do projeto ---"
check "machine_profile" "${ART_DIR}/machine_profile.json"
check "dataset_text_stats" "${ART_DIR}/dataset_text_stats.json"
check "listening_comparison_manifest" "${LISTEN_ART}/listening_comparison_manifest.json"
check "train_loss_by_step_csv" "${ART_DIR}/metrics/train_loss_by_step.csv"
check "timing_and_tags_compat" "${ART_DIR}/timing_and_tags.json"
check "audios_ref_baseline_listen" "${LISTEN_ART}"

echo ""
log_ts "Pipeline COMPLETO | run_name=${RUN_NAME} | ${EXPERIMENT_DIR}"
echo "Experimentos concluídos para run_name=${RUN_NAME}. Diretório: ${EXPERIMENT_DIR}"
