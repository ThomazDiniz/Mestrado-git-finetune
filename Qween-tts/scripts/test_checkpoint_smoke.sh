#!/usr/bin/env bash
# Smoke: HF copytree + checkpoint-step-* + checkpoint-epoch-*.
set -euo pipefail

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

SMOKE_DIR="/workspace/experiments/_checkpoint_smoke"
PREP="${SMOKE_DIR}/prep"
RUN="${SMOKE_DIR}/run"
TINY="${PREP}/tiny.jsonl"
SRC="/workspace/experiments/pb_001/prep/train_with_codes.jsonl"

if [[ ! -f "${SRC}" ]]; then
  echo "[$(ts)] ERROR: need ${SRC} (run preprocess on pb_001 first)"
  exit 1
fi

mkdir -p "${PREP}"
head -n 4 "${SRC}" > "${TINY}"
rm -rf "${RUN}"

echo "[$(ts)] SMOKE A: 2 steps, save_every_steps=1 (mid-epoch checkpoints)"
python /workspace/scripts/sft_12hz_train.py \
  --init_model_path "Qwen/Qwen3-TTS-12Hz-1.7B-Base" \
  --output_model_path "${RUN}" \
  --train_jsonl "${TINY}" \
  --batch_size 2 \
  --num_epochs 1 \
  --speaker_name smoke_test \
  --grad_accum 1 \
  --num_workers 0 \
  --log_every 1 \
  --save_every_steps 1 \
  --save_top_k 5

for ck in \
  "${RUN}/checkpoint-step-000001/model.safetensors" \
  "${RUN}/checkpoint-step-000002/model.safetensors" \
  "${RUN}/checkpoint-epoch-000/model.safetensors"; do
  if [[ ! -f "${ck}" ]]; then
    echo "[$(ts)] SMOKE FAILED: missing ${ck}"
    exit 1
  fi
  echo "[$(ts)] SMOKE OK: ${ck}"
done

echo "[$(ts)] SMOKE: all checks passed"
