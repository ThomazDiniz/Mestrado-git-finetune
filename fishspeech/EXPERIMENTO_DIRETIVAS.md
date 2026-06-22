# Diretivas de experimento de fine-tuning (Fish Speech / corpus Paraíba)

Estas regras aplicam-se **a cada execução de treino** neste repositório. O pipeline principal é `scripts/run_inside_container.sh` (invocado por `run_finetune_paraiba.bat`), com log único em **`experiments/<run_name>/train.log`** (mesmo conteúdo no terminal e no ficheiro, via `tee`).

## Contexto técnico (não é SNAC)

Este projeto usa **Fish Speech v1.5** (`fishaudio/fish-speech-1.5`): **codec VQGAN Firefly** (`firefly_gan_vq`), não SNAC. Treino e inferência usam **GPU (CUDA)** quando o Docker corre com `--gpus all`. Taxa de amostragem efetiva vem do `spec_transform` do VQGAN no repositório oficial.

---

## Artefactos obrigatórios por experimento

| # | Requisito | Onde é produzido |
|---|-----------|------------------|
| 1 | Checkpoint / adaptador **final** após fine-tune | LoRA: `experiments/<run>/run/checkpoints/step_*.ckpt`; pesos LLaMA fundidos: `experiments/<run>/final_merged_llama/` |
| 2 | Tempo médio por **época** (sintética) | `artifacts/metrics/timing_summary.json`, `estimated_train_wall_seconds_per_synthetic_epoch.csv` |
| 3 | Tempo médio por **step** | `artifacts/metrics/training_wall_time_between_logged_steps.csv`, `timing_summary.json` |
| 4 | Gráfico de perda por **época** | `artifacts/plots/*_by_epoch.png` |
| 5 | Gráfico de perda por **step** | `artifacts/plots/*_by_step.png` |
| 6 | **Inferência** para **cada** checkpoint guardado no treino | `experiments/<run>/inference_audio/step_*_phrase_*.wav` (5 frases pt-BR por checkpoint, por defeito) |
| 7 | **eval_loss** por época (alinhado à época sintética) | Validação Lightning com `trainer.val_check_interval = STEPS_PER_EPOCH`; agregação em `artifacts/metrics/eval_loss_synthetic_epoch.csv`; cópia resumida no fim de `train.log` |

**Época sintética:** \( \texttt{STEPS\_PER\_EPOCH} = \lceil \texttt{accepted\_segments} / (\texttt{batch} \times \texttt{accum} \times \texttt{GPUs}) \rceil \).  
**Duração do treino:** por defeito `NUM_TRAIN_EPOCHS=1` ⇒ `MAX_STEPS = 1 × STEPS_PER_EPOCH` (sobrescrever com `-e MAX_STEPS=N` ou `-e NUM_TRAIN_EPOCHS=k`).

**Checkpoints:** gravação **apenas no fim de cada época sintética** (`every_n_train_steps = STEPS_PER_EPOCH`). Por defeito `SAVE_TOP_K = NUM_TRAIN_EPOCHS` (ex.: 1 época → mantém 1 ficheiro `step_*.ckpt`). Para manter mais histórico: `-e SAVE_TOP_K=10`.

---

## Logs obrigatórios em `train.log`

1. **Identificação:** `run_name`, checkpoint base (Hub + pasta local), modelo base (Fish Speech 1.5).
2. **Hiperparâmetros:** épocas sintéticas (`NUM_TRAIN_EPOCHS`), `trainer.max_steps`, LR, batch, gradient accumulation, `max_length` (seq. máx.).
3. **TTS ativo:** modelo/repo HF, config Hydra do decoder (`firefly_gan_vq`), caminho do `.pth`, dispositivo **cuda**, nota sobre sample rate e pipeline de loss textual (TextToSemantic / dataset semântico).
4. **Dataset:** totais lidos, aproveitados, descartados e motivos (`prep/data/dataset_stats.json` + eco no log).
5. **Progresso:** saída do Lightning Trainer (`loss`, `eval_loss` quando existir); resumo CSV de **eval por época sintética** no final da fase de artefactos.
6. **Checklist final:** cada artefacto obrigatório marcado presente/ausente.

## Regra de emissão de logs

- Todo o fluxo relevante após `exec` deve ir para **terminal e** `train.log` (sem logs só num dos lados).

---

## Variáveis úteis (Docker `-e`)

| Variável | Significado |
|----------|-------------|
| `RUN_NAME` | Nome da pasta `experiments/<RUN_NAME>` |
| `NUM_TRAIN_EPOCHS` | Épocas sintéticas (default `1`) |
| `MAX_STEPS` | Se definido, fixa passos e ignora o produto épocas×steps |
| `SAVE_TOP_K` | Default = `NUM_TRAIN_EPOCHS` (ex. 1); inteiro ≥1 para mais cópias no disco |
| `SKIP_TRAIN` / `SKIP_POST` / `SKIP_INFER` | `1` para pular fases |

---

## Ficheiros de referência no repositório

- `scripts/run_inside_container.sh` — orquestração
- `scripts/synthesize_artifacts.py` — métricas, CSVs, gráficos
- `scripts/infer_five_phrases_lib.sh` — inferência por checkpoint (GPU)
