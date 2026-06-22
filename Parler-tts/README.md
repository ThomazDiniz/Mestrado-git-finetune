## Parler-TTS pt-BR finetune (sotaque paraibano)

Este repositório prepara um pipeline reprodutível (via Docker) para finetunar o modelo base pt-BR:
- `freds0/parler-tts-mini-v1.1-ptbr`

Os dados esperados já estão em `filtered_char/`:
- `filtered_char/metadata.csv` (pipe: `segment_id|texto`)
- `filtered_char/wavs/segment_<N>.wav`

As regras do experimento estão em `DIRECTIVAS_EXPERIMENTOS.md`.

### Rodar inferência baseline (checkpoint do Hugging Face)

```bash
run_infer_baseline_docker.bat
```

Saída em `experiments/<RUN_NAME>/inference/step_baseline_case_01.wav` ... `case_05.wav`.

### Rodar finetune (prep + treino + inferência)

```bash
run_finetune_docker.bat
```

Tudo vai para `experiments/<RUN_NAME>/train.log` e os artefatos seguem a estrutura:
- `experiments/<RUN_NAME>/prep/`
- `experiments/<RUN_NAME>/run/`
- `experiments/<RUN_NAME>/artifacts/`
- `experiments/<RUN_NAME>/inference/`

### Variáveis de ambiente (principais)
- `RUN_NAME`
- `BASE_MODEL` (default: `freds0/parler-tts-mini-v1.1-ptbr`)
- `DESCRIPTION_TEXT` (descrição fixa para “puxar” sotaque)
- `BATCH_SIZE`, `ACCUM`, `LR`
- `NUM_EPOCHS` ou `MAX_STEPS`
- `DTYPE` (`float16`/`bfloat16`/`float32`)
- `SKIP_PREPROCESS`, `SKIP_TRAIN`, `SKIP_INFER`

