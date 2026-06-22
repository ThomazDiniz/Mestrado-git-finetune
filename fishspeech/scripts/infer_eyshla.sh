#!/usr/bin/env bash
# Síntese Eyshla: 2 frases com pb_0991.wav como referência → frase_1/2.wav + .mp3
set -euo pipefail

PROJECT="${PROJECT_ROOT:-/workspace/project}"
FISH="${FISH_ROOT:-/opt/fish-speech}"
SCRIPTS="${PROJECT}/scripts"
EXP_DIR="${PROJECT}/experiments/eyshla_experiment"
HF_LOCAL="${HF_LOCAL_DIR:-${PROJECT}/.cache/fish-models/fish-speech-1.5}"
VQ_CKPT="${HF_LOCAL}/firefly-gan-vq-fsq-8x1024-21hz-generator.pth"
MERGED="${MERGED_MODEL:-${PROJECT}/experiments/paraiba_20260510_031412/final_merged_llama}"
PHRASES="${EXP_DIR}/frases.txt"

REF_WAV="${REF_WAV:-${EXP_DIR}/pb_0991.wav}"
REF_TEXT_FILE="${EXP_DIR}/reference_transcript.txt"

mkdir -p "${EXP_DIR}"

# Referência: pb_0991.wav (cópia de PB_0991.wav na raiz, se necessário)
if [[ ! -f "${REF_WAV}" ]]; then
  for cand in "${PROJECT}/PB_0991.wav" "${PROJECT}/pb_0991.wav"; do
    if [[ -f "${cand}" ]]; then
      cp -f "${cand}" "${REF_WAV}"
      echo "Copiado referência: ${cand} → ${REF_WAV}"
      break
    fi
  done
fi
if [[ ! -f "${REF_WAV}" ]]; then
  echo "ERRO: coloque pb_0991.wav em ${EXP_DIR} ou PB_0991.wav na raiz do projeto."
  exit 1
fi

if [[ ! -f "${PHRASES}" ]]; then
  echo "ERRO: ${PHRASES} não encontrado."
  exit 1
fi

python3 <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("ERRO: CUDA indisponível (use docker --gpus all).")
print("GPU:", torch.cuda.get_device_name(0))
PY

mkdir -p "${HF_LOCAL}"
if [[ ! -f "${VQ_CKPT}" ]] || [[ ! -f "${HF_LOCAL}/tokenizer.tiktoken" ]]; then
  if [[ -n "${HF_TOKEN:-}" ]]; then export HF_TOKEN; fi
  hf download "${HF_MODEL_ID:-fishaudio/fish-speech-1.5}" --local-dir "${HF_LOCAL}"
fi

if [[ ! -f "${MERGED}/model.pth" ]]; then
  echo "ERRO: modelo fundido não encontrado: ${MERGED}/model.pth"
  exit 1
fi

# Transcrição do prompt de referência
if [[ -f "${REF_TEXT_FILE}" ]]; then
  REF_TEXT="$(tr -d '\r' < "${REF_TEXT_FILE}" | head -n 1)"
  echo "Transcrição de referência: ${REF_TEXT_FILE}"
else
  echo "A gerar transcrição do áudio de referência (Whisper base, pt)…"
  pip install -q openai-whisper 2>/dev/null || true
  REF_TEXT="$(python3 -c "
import whisper
m = whisper.load_model('base')
r = m.transcribe('${REF_WAV}', language='pt')
print(r['text'].strip())
")"
  printf '%s\n' "${REF_TEXT}" > "${REF_TEXT_FILE}"
  echo "Gravado: ${REF_TEXT_FILE}"
fi
if [[ -z "${REF_TEXT// }" ]]; then
  echo "ERRO: transcrição de referência vazia."
  exit 1
fi
echo "reference_transcript (início): ${REF_TEXT:0:120}…"

WORKDIR="${EXP_DIR}/_work"
mkdir -p "${WORKDIR}"
cd "${FISH}"

PROMPT_NPY="${WORKDIR}/ref.npy"
if [[ -f "${PROMPT_NPY}" ]]; then
  echo "Reutilizando tokens de referência: ${PROMPT_NPY}"
else
  python tools/vqgan/inference.py \
    -i "${REF_WAV}" \
    -o "${WORKDIR}/ref.wav" \
    --config-name firefly_gan_vq \
    --checkpoint-path "${VQ_CKPT}" \
    --device cuda
  [[ -f "${PROMPT_NPY}" ]] || { echo "ERRO: ${PROMPT_NPY} não gerado"; exit 1; }
fi
echo "Modelo fine-tuned (merge LoRA step_000010488): ${MERGED}"

cp -f "${REF_WAV}" "${EXP_DIR}/pb_0991_copia.wav" 2>/dev/null || true

idx=0
while IFS= read -r phrase || [[ -n "${phrase}" ]]; do
  phrase="${phrase//$'\r'/}"
  [[ -z "${phrase// }" ]] && continue
  idx=$((idx + 1))
  out_wav="${EXP_DIR}/frase_${idx}.wav"
  echo ""
  echo "=== Frase ${idx} ==="
  echo "${phrase:0:100}$([[ ${#phrase} -gt 100 ]] && echo …)"
  w="${WORKDIR}/gen_${idx}"
  rm -rf "${w}"
  mkdir -p "${w}"
  (
    set -e
    cd "${w}"
    python "${FISH}/tools/llama/generate.py" \
      --text "${phrase}" \
      --prompt-text "${REF_TEXT}" \
      --prompt-tokens "${PROMPT_NPY}" \
      --checkpoint-path "${MERGED}" \
      --num-samples 1 \
      --no-compile \
      --device cuda \
      --max-new-tokens 0
    python "${FISH}/tools/vqgan/inference.py" \
      -i codes_0.npy \
      -o "${out_wav}" \
      --config-name firefly_gan_vq \
      --checkpoint-path "${VQ_CKPT}" \
      --device cuda
  )
  echo "OK: ${out_wav}"
  if command -v ffmpeg >/dev/null 2>&1; then
    ffmpeg -y -i "${out_wav}" -codec:a libmp3lame -qscale:a 2 "${EXP_DIR}/frase_${idx}.mp3" -loglevel error
    echo "OK: ${EXP_DIR}/frase_${idx}.mp3"
  else
    echo "AVISO: ffmpeg ausente — .mp3 não gerado para frase ${idx}"
  fi
done < "${PHRASES}"

rm -rf "${WORKDIR}"
echo ""
echo "Concluído. Saídas em: ${EXP_DIR}"
ls -la "${EXP_DIR}"/frase_*.wav "${EXP_DIR}"/frase_*.mp3 2>/dev/null || true
