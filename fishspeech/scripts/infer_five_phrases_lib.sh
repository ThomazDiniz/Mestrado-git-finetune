#!/usr/bin/env bash
# Biblioteca: gera 5 (ou N) áudios na GPU a partir de inference_phrases_ptbr.txt.
# Defina as variáveis abaixo antes de chamar infer_five_phrases_run:
#   _IF_FISH          raiz do Fish Speech (ex.: /opt/fish-speech)
#   _IF_MODEL         checkpoint LLaMA (pasta ou merged)
#   _IF_OUT_PREFIX    prefixo dos .wav: produz ${prefix}_phrase_01.wav ...
#   _IF_WORK_PARENT   diretório pai para pastas temporárias de geração
#   _IF_PHRASES       ficheiro texto, uma frase por linha (UTF-8)
#   _IF_VQ            caminho .pth do VQGAN
#   _IF_VQCFG         nome config hydra (ex.: firefly_gan_vq)
#   _IF_PROMPTTXT     texto do prompt de referência (transcrição do .wav)
#   _IF_PROMPTNP      caminho para ref.npy (tokens do prompt)

infer_five_phrases_run() {
  local idx=0
  echo "[infer_phrases] prefixo_saída=${_IF_OUT_PREFIX} (cada frase = generate + VQGAN decode)"
  while IFS= read -r phrase || [[ -n "$phrase" ]]; do
    phrase="${phrase//$'\r'/}"
    [[ -z "${phrase// }" ]] && continue
    idx=$((idx + 1))
    echo "[infer_phrases] frase ${idx}: ${phrase:0:72}$([[ ${#phrase} -gt 72 ]] && echo …)"
    local w="${_IF_WORK_PARENT}/gen_${idx}_$$"
    rm -rf "${w}"
    mkdir -p "${w}"
    (
      set -e
      cd "${w}"
      python "${_IF_FISH}/tools/llama/generate.py" \
        --text "${phrase}" \
        --prompt-text "${_IF_PROMPTTXT}" \
        --prompt-tokens "${_IF_PROMPTNP}" \
        --checkpoint-path "${_IF_MODEL}" \
        --num-samples 1 \
        --no-compile \
        --device cuda \
        --max-new-tokens 0
      [[ -f codes_0.npy ]]
      python "${_IF_FISH}/tools/vqgan/inference.py" \
        -i codes_0.npy \
        -o "${_IF_OUT_PREFIX}_phrase_$(printf '%02d' "${idx}").wav" \
        --config-name "${_IF_VQCFG}" \
        --checkpoint-path "${_IF_VQ}" \
        --device cuda
    )
    echo "[infer_phrases] frase ${idx} OK → ${_IF_OUT_PREFIX}_phrase_$(printf '%02d' "${idx}").wav"
    rm -rf "${w}"
  done < "${_IF_PHRASES}"
}
