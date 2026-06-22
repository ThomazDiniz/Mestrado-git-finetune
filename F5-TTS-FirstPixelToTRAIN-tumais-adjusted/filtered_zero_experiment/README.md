# Treino do zero — `filtered_char` (F5-TTS, pesos aleatórios)

Experimento separado do fine-tune em `ckpts/filtered/`. Usa o mesmo dataset em `data/filtered_char/`, mas checkpoints e relatórios ficam em **`ckpts/filtered_zero_experiment/`** (não sobrescreve o ajuste fino anterior).

## Estratégia recomendada (retomar + ~100 épocas)

| Aspecto | Recomendação |
|--------|----------------|
| **Inicialização** | Sem `--finetune` → DiT/CFM com pesos aleatórios (PyTorch default). Não usar checkpoint FirstPixel nem F5 base. |
| **Pasta de checkpoints** | `ckpts/filtered_zero_experiment/` via **Checkpoint project** no Gradio |
| **Dados** | Projeto Gradio: `filtered_char` → CLI `--dataset_name filtered` + vocab `data/filtered_char/vocab.txt` |
| **Épocas** | **100** na primeira corrida; para continuar, aumente **Epochs** (ex.: 100 → 150) e clique **Start Training** de novo |
| **Retomada** | Automática: se existir `model_last.pt` (ou `model_*.pt`) em `ckpts/filtered_zero_experiment/`, o Trainer carrega step/optimizer/scheduler |
| **Salvar** | **Save every N epochs = 1** → checkpoint numerado + amostra `samples/step_*_{gen,ref}.wav` por época (`diretivas.md`) |
| **Eval** | `eval_loss` ao fim de cada época (já integrado no Trainer) |
| **Logs/artefatos** | `train.log`, `experiment_report/`, `graphics/` — mesmas regras de `diretivas.md` |

### Continuar depois

1. Mesmo **Checkpoint project**: `filtered_zero_experiment`
2. Mesmo projeto de dados: `filtered_char`
3. **Train from scratch** pode ficar marcado ou não; o que importa é **não** passar `--pretrain` e existir checkpoint na pasta do experimento
4. Aumente **Epochs** para o total desejado (ex.: já rodou 40, quer mais 60 → coloque **100** no total, não 60)
5. Se aparecer *"No training steps left"*, o step salvo já passou do `epochs × batches`; aumente épocas ou use checkpoint mais antigo

### Primeira execução (pasta vazia)

Garanta que **`ckpts/filtered_zero_experiment/`** não tenha `.pt` antigos de outro teste, senão o treino **retoma** esses pesos em vez de começar aleatório.

## Como rodar (Gradio — preferido)

```bat
run_docker_finetune.bat
```

Abra **http://localhost:7861** → aba **Train Data**:

1. **Project**: `filtered_char`
2. Marque **Train from scratch (random F5-TTS weights…)**
   - Preenche preset: 100 épocas, LR ~7.5e-5, save a cada época, checkpoint `filtered_zero_experiment`, vocab custom
3. **Tokenizer File**: `/workspace/F5-TTS/data/filtered_char/vocab.txt`
4. **Finetune**: desmarcado (automático)
5. **Auto Settings** (opcional) para batch conforme GPU
6. **Start Training**

Logs na tela e em `ckpts/filtered_zero_experiment/train.log`.

## CLI equivalente (Docker)

```bash
accelerate launch --num_processes 1 --num_machines 1 --mixed_precision=no --dynamo_backend no \
  /workspace/F5-TTS/src/f5_tts/train/finetune_cli.py \
  --exp_name F5TTS_Base \
  --dataset_name filtered \
  --checkpoint_project filtered_zero_experiment \
  --tokenizer custom \
  --tokenizer_path /workspace/F5-TTS/data/filtered_char/vocab.txt \
  --epochs 100 \
  --learning_rate 7.5e-5 \
  --save_every_epochs 1 \
  --save_per_updates 0 \
  --last_per_steps 0 \
  --log_samples
```

Sem `--finetune` e sem `--pretrain`.

## Onde ficam os gráficos

- `ckpts/filtered_zero_experiment/graphics/loss.png`, `loss_by_epoch.png`
- `ckpts/filtered_zero_experiment/experiment_report/` (CSV + PNG espelhados)

## Inferência pós-treino

Na aba **Test Model**, use **Checkpoint project** alinhado (`filtered_zero_experiment`) e atualize a lista de checkpoints, ou aponte o caminho manualmente para `ckpts/filtered_zero_experiment/model_last.pt`.
