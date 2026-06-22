## Diretivas genéricas de experimento (template reaproveitável)

### Objetivo
Ter experimentos reprodutíveis, com artefatos mínimos obrigatórios, logs completos, e uma forma padrão de comparar checkpoints sem “achismo”.

### Escopo deste repositório
- **Execução em Docker (obrigatório)**: treino e inferência devem rodar em container para reduzir variação de ambiente.
- **Dataset local**: dados estão em `filtered_char/` (inclui `metadata.csv`, `wavs/`, `duration.json`). Se for necessário alterar áudio/manifest, criar cópia dentro de `experiments/<RUN_NAME>/prep/` (não alterar o dataset original).

---

### 1) Estrutura de pastas por experimento
Para cada execução, criar um diretório único:

```
experiments/<RUN_NAME>/
  train.log                (log único; tudo aqui)
  prep/                    (pré-processamento cacheável/reutilizável)
  run/                     (saída do trainer: checkpoints, tensorboard, configs resolvidas)
  artifacts/               (gráficos, métricas agregadas, relatórios)
  inference/               (áudios/textos gerados por checkpoint)
```

**Regra:** nunca sobrescrever experimentos antigos; novos runs → novo `RUN_NAME`.

---

### 2) Princípios de logging (não negociável)
**Um log principal**: todo stdout/stderr do pipeline vai para console e `train.log` (ex.: via `tee`).

Logar no começo:
- commit/hash do código (se tiver git)
- nome do experimento e config base
- hardware (GPU, VRAM, CPU, RAM), versões (torch/cuda/driver)

Logar os hiperparâmetros efetivos (os que realmente valem):
- steps/epochs, batch, accum, lr, max_length/context, precision, num_workers
- caminhos (dataset, checkpoints, `run_dir`)

Garantir visibilidade:
- `PYTHONUNBUFFERED=1`
- `log_every_n_steps` baixo o bastante pra não ficar “mudo” por horas (ex.: 1–10) — quando aplicável ao trainer

---

### 3) Pré-processamento: separar “caro” do “barato”
Classificar etapas:

- **Caro / demorado (cacheável)**: tokenização, extração de features, VQ/codec, shards, embeddings.
- **Barato / rápido**: validação de paths, stats, sanity checks.

Diretiva:
- Se `prep/` estiver completo, permitir `SKIP_PREPROCESS=1`.
- Definir “prep completo” por sentinelas (ex.: `dataset_stats.json` + pasta de saídas não vazia).

---

### 4) Checkpointing: previsível e comparável
Decidir quando salvar:
- por steps (ex.: a cada X steps) ou
- **por época** (se época fizer sentido)

Definir retenção:
- `SAVE_TOP_K` (quantos checkpoints manter)

**Regra:** checkpoint deve ter nome determinístico (ex.: `step_000010488.ckpt`) para facilitar comparação.

---

### 5) Avaliação: sempre no mesmo intervalo
Fixar um “intervalo de avaliação”:
- ex.: `val_check_interval = STEPS_PER_EPOCH` (se você quer 1 validação por “época sintética”)

Sempre exportar métricas em formato simples:
- CSV/JSON com `step`, `train_loss`, `val_loss`, `timestamp`

---

### 6) Inferência por checkpoint (prova auditiva/visual)
Definir um conjunto fixo de prompts de avaliação (ex.: 5 frases) e rodar:
- baseline (modelo original) +
- cada checkpoint salvo

Salvar outputs em `inference/` com nomes padronizados:
- `step_<N>_case_<k>.<ext>`

Isso evita “testar frases diferentes” e confundir progresso com sorte.

---

### 7) Artefatos obrigatórios (mínimo)
No final do run, gerar:
- resumo do dataset (tamanho, filtragens, duração média etc.)
- curvas de treino/val (por step e/ou por época)
- tempo estimado (segundos/step, segundos/época) e tempo total
- manifesto de outputs (lista do que foi gerado e onde)

---

### 8) Variáveis/padrões que valem para qualquer modelo
Definir variáveis ambientais (ou flags CLI) consistentes:
- `RUN_NAME`
- `SKIP_PREPROCESS`, `SKIP_TRAIN`, `SKIP_EVAL`, `SKIP_INFER`
- `NUM_EPOCHS` ou `MAX_STEPS`
- `BATCH_SIZE`, `ACCUM`, `LR`
- `NUM_WORKERS`
- `LOG_EVERY`
- `SAVE_TOP_K`

**Regra:** o log deve imprimir todas elas (com defaults resolvidos).

---

### 9) Regras de segurança operacional
- Não iniciar um novo treino se já existe container/processo rodando (verificar antes).
- Não escrever em `run/` de um treino antigo sem intenção explícita (risco de corromper/mesclar logs).

