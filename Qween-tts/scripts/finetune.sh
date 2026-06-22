#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

RUN_NAME="${RUN_NAME:-run_$(date +%Y%m%d_%H%M%S)}"
DATASET_DIR="${DATASET_DIR:-/workspace/filtered_char}"

INIT_MODEL_PATH="${INIT_MODEL_PATH:-Qwen/Qwen3-TTS-12Hz-1.7B-Base}"
TOKENIZER_MODEL_PATH="${TOKENIZER_MODEL_PATH:-Qwen/Qwen3-TTS-Tokenizer-12Hz}"
SPEAKER_NAME="${SPEAKER_NAME:-pb_sotaque}"

NUM_EPOCHS="${NUM_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-2}"
ACCUM="${ACCUM:-4}"
LR="${LR:-2e-6}"
NUM_WORKERS="${NUM_WORKERS:-2}"
LOG_EVERY="${LOG_EVERY:-10}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
PRECISION="${PRECISION:-bf16}"

# Mid-epoch + end-of-epoch checkpoints; retention keeps the last SAVE_TOP_K dirs.
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-5000}"
SAVE_TOP_K="${SAVE_TOP_K:-6}"

SKIP_PREPROCESS="${SKIP_PREPROCESS:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_INFER="${SKIP_INFER:-0}"

DEVICE="${DEVICE:-cuda:0}"

EXP_DIR="/workspace/experiments/${RUN_NAME}"
PREP_DIR="${EXP_DIR}/prep"
RUN_DIR="${EXP_DIR}/run"
ART_DIR="${EXP_DIR}/artifacts"
INF_DIR="${EXP_DIR}/inference"

RAW_JSONL="${PREP_DIR}/train_raw.jsonl"
CODES_JSONL="${PREP_DIR}/train_with_codes.jsonl"
RESUME_EXPERIMENT="${RESUME_EXPERIMENT:-0}"

if [[ "${RESUME_EXPERIMENT}" == "1" ]]; then
  echo "[$(ts)] RESUME_EXPERIMENT=1: reusing folder ${EXP_DIR}"
  if [[ ! -d "${EXP_DIR}" ]]; then
    echo "ERROR: RESUME_EXPERIMENT=1 but ${EXP_DIR} does not exist."
    exit 1
  fi
  if [[ ! -f "${PREP_DIR}/dataset_stats.json" ]] || [[ ! -s "${CODES_JSONL}" ]]; then
    echo "ERROR: RESUME needs complete prep: ${PREP_DIR}/dataset_stats.json + non-empty ${CODES_JSONL}"
    exit 1
  fi
  SKIP_PREPROCESS="1"
  mkdir -p "${PREP_DIR}" "${RUN_DIR}" "${ART_DIR}" "${INF_DIR}"
  LOG_FILE="${EXP_DIR}/train.log"
  export PIPELINE_ERROR_LOG="${EXP_DIR}/pipeline_errors.log"
  {
    echo ""
    echo "[$(ts)] ========== RESUME session (same RUN_NAME) =========="
    echo "[$(ts)] Prep reused (SKIP_PREPROCESS=1). Training still starts from INIT_MODEL_PATH (no mid-run weight restore)."
    echo "[$(ts)] pipeline_errors.log=${PIPELINE_ERROR_LOG}"
    echo "[$(ts)] train.log=${LOG_FILE} (appending)"
  } >> "${PIPELINE_ERROR_LOG}"
elif [[ -d "${EXP_DIR}" ]] && [[ "$(ls -A "${EXP_DIR}" 2>/dev/null | wc -l)" -gt 0 ]]; then
  echo "ERROR: experiment directory already exists and is not empty: ${EXP_DIR}"
  echo "Refusing to overwrite. Use a new RUN_NAME, or set RESUME_EXPERIMENT=1 if prep is complete and you want to re-run train."
  exit 1
else
  mkdir -p "${PREP_DIR}" "${RUN_DIR}" "${ART_DIR}" "${INF_DIR}"
  LOG_FILE="${EXP_DIR}/train.log"
  export PIPELINE_ERROR_LOG="${EXP_DIR}/pipeline_errors.log"
  : > "${PIPELINE_ERROR_LOG}"
  {
    echo "[$(ts)] pipeline_errors.log=${PIPELINE_ERROR_LOG}"
    echo "[$(ts)] train.log=${LOG_FILE}"
  } >> "${PIPELINE_ERROR_LOG}"
fi

set -o errtrace
trap '_ts="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"; echo "[$_ts] BASH ERR exit=$? line=$LINENO cmd=${BASH_COMMAND}" >> "${PIPELINE_ERROR_LOG}"' ERR

# Pipe everything to console + train.log
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[$(ts)] === Qween-TTS finetune ==="
echo "RUN_NAME=${RUN_NAME}"
echo "EXP_DIR=${EXP_DIR}"
echo "DATASET_DIR=${DATASET_DIR}"
echo
echo "ENV (resolved)"
echo "  INIT_MODEL_PATH=${INIT_MODEL_PATH}"
echo "  TOKENIZER_MODEL_PATH=${TOKENIZER_MODEL_PATH}"
echo "  SPEAKER_NAME=${SPEAKER_NAME}"
echo "  DEVICE=${DEVICE}"
echo "  NUM_EPOCHS=${NUM_EPOCHS}"
echo "  BATCH_SIZE=${BATCH_SIZE}"
echo "  ACCUM=${ACCUM}"
echo "  LR=${LR}"
echo "  NUM_WORKERS=${NUM_WORKERS}"
echo "  LOG_EVERY=${LOG_EVERY}"
echo "  ATTN_IMPL=${ATTN_IMPL}"
echo "  PRECISION=${PRECISION}"
echo "  SAVE_EVERY_STEPS=${SAVE_EVERY_STEPS}"
echo "  SAVE_TOP_K=${SAVE_TOP_K}"
echo "  SKIP_PREPROCESS=${SKIP_PREPROCESS}"
echo "  SKIP_TRAIN=${SKIP_TRAIN}"
echo "  SKIP_INFER=${SKIP_INFER}"
echo "  RESUME_EXPERIMENT=${RESUME_EXPERIMENT}"
echo
echo "[$(ts)] Log file (this run): ${LOG_FILE}"
if [[ "${RESUME_EXPERIMENT}" == "1" ]]; then
  echo "[$(ts)] WARNING: RESUME re-trains from base weights; previous partial epoch progress is NOT continued."
fi
echo

python /workspace/scripts/system_info.py || true
python /workspace/scripts/write_run_manifest.py \
  --exp_dir "${EXP_DIR}" \
  --dataset_dir "${DATASET_DIR}" \
  --init_model_path "${INIT_MODEL_PATH}" \
  --tokenizer_model_path "${TOKENIZER_MODEL_PATH}" \
  --speaker_name "${SPEAKER_NAME}" \
  --device "${DEVICE}" \
  --num_epochs "${NUM_EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --accum "${ACCUM}" \
  --lr "${LR}" \
  --num_workers "${NUM_WORKERS}" \
  --log_every "${LOG_EVERY}" \
  --attn_impl "${ATTN_IMPL}" \
  --precision "${PRECISION}" \
  --save_top_k "${SAVE_TOP_K}" \
  --save_every_steps "${SAVE_EVERY_STEPS}" \
  || { echo "[$(ts)] FAILED: write_run_manifest.py (exit=$?)" | tee -a "${PIPELINE_ERROR_LOG}"; exit 1; }

if [[ "${SKIP_PREPROCESS}" != "1" ]]; then
  echo
  echo "[$(ts)] ========== PREPROCESS (dataset + codes) =========="
  python /workspace/scripts/prepare_dataset.py \
    --dataset_dir "${DATASET_DIR}" \
    --prep_dir "${PREP_DIR}" \
    --raw_jsonl "${RAW_JSONL}" \
    || { echo "[$(ts)] FAILED: prepare_dataset.py (exit=$?)" | tee -a "${PIPELINE_ERROR_LOG}"; exit 1; }

  python /workspace/scripts/prepare_codes.py \
    --device "${DEVICE}" \
    --tokenizer_model_path "${TOKENIZER_MODEL_PATH}" \
    --input_jsonl "${RAW_JSONL}" \
    --output_jsonl "${CODES_JSONL}" \
    || { echo "[$(ts)] FAILED: prepare_codes.py (exit=$?)" | tee -a "${PIPELINE_ERROR_LOG}"; exit 1; }
  echo "[$(ts)] PREPROCESS done."
else
  echo
  echo "[$(ts)] ========== PREPROCESS (skipped) =========="
  echo "Expecting existing: ${PREP_DIR}/dataset_stats.json and ${CODES_JSONL}"
  if [[ ! -f "${PREP_DIR}/dataset_stats.json" ]] || [[ ! -s "${CODES_JSONL}" ]]; then
    echo "ERROR: SKIP_PREPROCESS=1 but prep sentinel missing or empty: ${CODES_JSONL}"
    exit 1
  fi
  echo "Sentinels OK - continuing."
fi

if [[ "${SKIP_TRAIN}" != "1" ]]; then
  echo
  echo "[$(ts)] ========== TRAIN =========="
  set +e
  python /workspace/scripts/sft_12hz_train.py \
    --init_model_path "${INIT_MODEL_PATH}" \
    --output_model_path "${RUN_DIR}" \
    --train_jsonl "${CODES_JSONL}" \
    --batch_size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --num_epochs "${NUM_EPOCHS}" \
    --speaker_name "${SPEAKER_NAME}" \
    --grad_accum "${ACCUM}" \
    --num_workers "${NUM_WORKERS}" \
    --log_every "${LOG_EVERY}" \
    --attn_implementation "${ATTN_IMPL}" \
    --precision "${PRECISION}" \
    --save_top_k "${SAVE_TOP_K}" \
    --save_every_steps "${SAVE_EVERY_STEPS}"
  train_rc=$?
  set -e
  if [[ "${train_rc}" -ne 0 ]]; then
    echo "[$(ts)] FAILED: sft_12hz_train.py (exit=${train_rc})" | tee -a "${PIPELINE_ERROR_LOG}"
    exit "${train_rc}"
  fi

  echo "[$(ts)] TRAIN script finished; building artifacts from log…"
  python /workspace/scripts/parse_train_log.py \
    --log_file "${LOG_FILE}" \
    --out_dir "${ART_DIR}" || true
  python /workspace/scripts/build_clean_train_log.py \
    --log_file "${LOG_FILE}" \
    --out_file "${EXP_DIR}/train_clean_through_step15000.log" \
    --through_checkpoint_step 15000 || true
  python /workspace/scripts/parse_train_log.py \
    --log_file "${EXP_DIR}/train_clean_through_step15000.log" \
    --out_dir "${ART_DIR}" || true
  python /workspace/scripts/build_experiment_report.py \
    --exp_dir "${EXP_DIR}" \
    --through_checkpoint_step 15000 || true
  echo "[$(ts)] ARTIFACTS (metrics/plot/report) done."
else
  echo
  echo "[$(ts)] ========== TRAIN (skipped) =========="
fi

if [[ "${SKIP_INFER}" != "1" ]]; then
  echo
  echo "[$(ts)] ========== INFERENCE =========="
  python /workspace/scripts/infer.py \
    --device "${DEVICE}" \
    --dtype "${PRECISION}" \
    --attn_implementation "${ATTN_IMPL}" \
    --speaker "${SPEAKER_NAME}" \
    --baseline_model "${INIT_MODEL_PATH}" \
    --run_dir "${RUN_DIR}" \
    --out_dir "${INF_DIR}" \
    || { echo "[$(ts)] FAILED: infer.py (exit=$?)" | tee -a "${PIPELINE_ERROR_LOG}"; exit 1; }
  echo "[$(ts)] INFERENCE done."
else
  echo
  echo "[$(ts)] ========== INFERENCE (skipped) =========="
fi

echo "[$(ts)] ========== FINAL MANIFEST =========="
python /workspace/scripts/final_manifest.py \
  --exp_dir "${EXP_DIR}" \
  --run_dir "${RUN_DIR}" \
  --prep_dir "${PREP_DIR}" \
  --artifacts_dir "${ART_DIR}" \
  --inference_dir "${INF_DIR}" || true

echo
echo "[$(ts)] === DONE ==="
echo "Experiment: ${EXP_DIR}"

