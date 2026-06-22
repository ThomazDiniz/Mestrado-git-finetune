# Diretivas Permanentes - Projeto Unsloth TTS

## Objetivo principal (obrigatorio)

Este projeto existe para **fine-tune de TTS** com Unsloth/Orpheus.

Nao devemos desviar para treino textual de LLM como objetivo final.

## Regras de implementacao (obrigatorias)

1. O treino deve seguir o fluxo oficial de **Unsloth TTS**.
2. O dataset de treino deve incluir **texto + audio** (e opcionalmente `source`/`speaker`).
3. O pipeline de treino deve usar metodos/arquitetura alinhados com a documentacao e notebook oficial.
4. Evitar scripts cujo loss seja apenas textual para o fluxo principal de treino.
5. Qualquer fallback textual deve ser explicitamente marcado como **nao-TTS-completo**.
6. O caminho padrao para rodar treino no projeto deve apontar para o treino TTS correto.
7. Os experimentos devem usar os checkpoints PT-BR definidos neste projeto como pontos de partida.

## Checkpoints PT-BR obrigatorios

Os dois checkpoints listados abaixo devem ser mantidos como referencia principal para os experimentos:

1. `lgris/orpheusTTS-BRSpeech`
2. `ArtooDtoo/Orpheus_PTBR_FT_Unsloth_Chk-1800`

Regra pratica:
- Sempre que aplicavel, executar experimentos comparaveis iniciando de ambos os checkpoints acima.
- Se um experimento rodar apenas com um deles, registrar justificativa explicita no relatorio do experimento.

## Criterios de aceitacao para treino TTS

- Dados de audio em taxa esperada (Orpheus: 24 kHz).
- Treino com estrutura/objetivo de TTS (nao apenas LM textual).
- Logs e artefatos claros para validacao (losses, tempos, inferencias de smoke test).
- Comparacao com checkpoint original via inferencia A/B.

## Artefatos obrigatorios por experimento

Para **cada experimento de treino** executado neste projeto, os artefatos esperados sao obrigatorios:

1. Checkpoint/adaptador final apos o fine-tune.
2. Tempo medio por epoca.
3. Tempo medio por step.
4. Grafico de perda por epoca.
5. Grafico de perda por step.
6. Inferencia para cada checkpoint salvo durante o treino.

Se qualquer item acima nao for gerado, o experimento deve ser marcado como incompleto.

## Logs relevantes obrigatorios por experimento

Cada execucao de treino deve registrar em `train.log`, no minimo:

1. Identificacao do experimento (`run_name`, checkpoint base, modelo base).
2. Hiperparametros principais (epocas/steps, LR, batch, grad accumulation, max seq len).
3. Configuracao TTS ativa (SNAC repo/device, sample rate, mascara de loss textual).
4. Estatisticas de dataset (total lido, total aproveitado, total descartado e motivo).
5. Progresso do treino e avaliacoes (logs do Trainer com `loss` / `eval_loss`).
6. Checklist final dos artefatos esperados (presente/ausente).

Regra de emissao de logs:
- Todo log relevante deve aparecer **na tela** e tambem ser persistido em **arquivo** (`train.log`).
- Nao manter logs importantes apenas no terminal ou apenas em arquivo.

## Fontes oficiais a seguir

1. Unsloth TTS Fine-tuning Guide  
   https://unsloth.ai/docs/basics/text-to-speech-tts-fine-tuning

2. Notebook oficial Orpheus (3B) TTS (GitHub)  
   https://github.com/unslothai/notebooks/blob/main/nb/Orpheus_(3B)-TTS.ipynb

3. Notebook oficial Orpheus (3B) TTS (raw)  
   https://raw.githubusercontent.com/unslothai/notebooks/refs/heads/main/nb/Orpheus_(3B)-TTS.ipynb

## Observacao de governanca tecnica

Se houver conflito entre "rodar a qualquer custo" e "treino TTS correto", priorizar:

1) preservar o objetivo TTS oficial,  
2) reduzir escopo (ex.: menos samples/steps),  
3) ajustar ambiente/dependencias,  
em vez de trocar para treino textual como padrao.
