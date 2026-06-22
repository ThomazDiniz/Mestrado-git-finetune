#!/usr/bin/env bash
# Demo Fish Speech 1.5 — referência + síntese das 5 frases pt-BR (GPU obrigatória).
set -euo pipefail

PROJECT="${PROJECT_ROOT:-/workspace/project}"
FISH="${FISH_ROOT:-/opt/fish-speech}"
SCRIPTS="${PROJECT}/scripts"
HF_LOCAL="${HF_LOCAL_DIR:-${PROJECT}/.cache/fish-models/fish-speech-1.5}"
VQ_CKPT="${HF_LOCAL}/firefly-gan-vq-fsq-8x1024-21hz-generator.pth"
META="${PROJECT}/filtered_char/metadata.csv"

REF_STEM="${REF_STEM:-segment_1}"
OUTDIR="${OUTPUT_DIR:-${PROJECT}/output}"
PHRASES_FILE="${INFER_PHRASES_FILE:-${SCRIPTS}/inference_phrases_ptbr.txt}"

mkdir -p "${OUTDIR}"

section() { echo ""; echo "=== $* ==="; }

section "Verificação GPU (inferência só em CUDA)"
python3 <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit(
        "ERRO: CUDA indisponível. Confirme Docker com --gpus all, drivers NVIDIA e uma GPU visível no contentor."
    )
print("GPU:", torch.cuda.get_device_name(0))
PY
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true

if [[ ! -f "${PHRASES_FILE}" ]]; then
  echo "ERRO: ficheiro de frases não encontrado: ${PHRASES_FILE}"
  exit 1
fi

if [[ ! -f "${META}" ]]; then
  echo "ERRO: ${META} não encontrado."
  exit 1
fi

REF_WAV="${PROJECT}/filtered_char/wavs/${REF_STEM}.wav"
if [[ ! -f "${REF_WAV}" ]]; then
  echo "ERRO: ${REF_WAV} não existe. Use outro REF_STEM ou verifique wavs."
  exit 1
fi

mkdir -p "${HF_LOCAL}"
if [[ ! -f "${VQ_CKPT}" ]] || [[ ! -f "${HF_LOCAL}/tokenizer.tiktoken" ]]; then
  echo "Downloading ${HF_MODEL_ID:-fishaudio/fish-speech-1.5} ..."
  if [[ -n "${HF_TOKEN:-}" ]]; then
    export HF_TOKEN
  fi
  hf download "${HF_MODEL_ID:-fishaudio/fish-speech-1.5}" --local-dir "${HF_LOCAL}"
fi

REF_TEXT="$(python3 -c "import pathlib; stem='${REF_STEM}'; p=pathlib.Path(r'${META}');
for ln in p.read_text(encoding='utf-8', errors='replace').splitlines():
  if ln.startswith(stem+'|'):
    print(ln.split('|',1)[1].strip()); break")"

if [[ -z "${REF_TEXT}" ]]; then
  echo "ERRO: não há transcrição para ${REF_STEM} em metadata.csv."
  exit 1
fi

# shellcheck source=infer_five_phrases_lib.sh
source "${SCRIPTS}/infer_five_phrases_lib.sh"

WORKDIR="${OUTDIR}/_work"
rm -rf "${WORKDIR}"
mkdir -p "${WORKDIR}"

cd "${FISH}"
rm -f codes_*.npy

python tools/vqgan/inference.py \
  -i "${REF_WAV}" \
  -o "${WORKDIR}/ref.wav" \
  --config-name firefly_gan_vq \
  --checkpoint-path "${VQ_CKPT}" \
  --device cuda

PROMPT_NPY="${WORKDIR}/ref.npy"
if [[ ! -f "${PROMPT_NPY}" ]]; then
  echo "ERRO: ${PROMPT_NPY} não foi gerado."
  exit 1
fi

section "Síntese das 5 frases (device=cuda)"
_IF_FISH="${FISH}"
_IF_MODEL="${HF_LOCAL}"
_IF_OUT_PREFIX="${OUTDIR}/synthesized_speech"
_IF_WORK_PARENT="${WORKDIR}"
_IF_PHRASES="${PHRASES_FILE}"
_IF_VQ="${VQ_CKPT}"
_IF_VQCFG="firefly_gan_vq"
_IF_PROMPTTXT="${REF_TEXT}"
_IF_PROMPTNP="${PROMPT_NPY}"
infer_five_phrases_run

cp -f "${REF_WAV}" "${OUTDIR}/reference_audio.wav" 2>/dev/null || true
cp -f "${PHRASES_FILE}" "${OUTDIR}/inference_phrases_ptbr.txt"
{
  echo "language=pt-BR"
  echo "device_inference=cuda"
  echo "reference_wav=${REF_WAV}"
  echo "phrases_file=${PHRASES_FILE}"
  echo "outputs=synthesized_speech_phrase_01.wav … phrase_05.wav"
  echo "model=${HF_MODEL_ID:-fishaudio/fish-speech-1.5}"
} > "${OUTDIR}/inference_info.txt"

echo ""
echo "Saída em: ${OUTDIR}"
echo "  Áudios: synthesized_speech_phrase_01.wav … phrase_05.wav"
echo "  Referência: reference_audio.wav"
echo "  Frases: inference_phrases_ptbr.txt"
