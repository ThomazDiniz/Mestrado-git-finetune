## Diretivas genéricas de experimento (template reaproveitável)

### Objetivo
Ter experimentos reprodutíveis, com artefatos mínimos obrigatórios, logs completos, e uma forma padrão de comparar checkpoints sem “achismo”.

### Contexto do projeto
- **Modelo base**: `freds0/parler-tts-mini-v1.1-ptbr` (pt-BR) — objetivo é **capturar sotaque** (não treinar “uma nova linguagem”).
- **Dados**: ficam em `filtered_char/` (já contém metadados); qualquer alteração necessária deve ser feita em **cópia** para o finetune dentro do run.
- **Execução**: tudo deve rodar em **Docker** para simplificar e padronizar ambiente.

---

### 1) Estrutura de pastas por experimento
Para cada execução, crie um diretório único:

- `experiments/<RUN_NAME>/`
  - `train.log` (log único, tudo aqui)
  - `prep/` (pré-processamento cacheável/reutilizável)
  - `run/` (saída do trainer: checkpoints, tensorboard, configs resolvidas)
  - `artifacts/` (gráficos, métricas agregadas, relatórios)
  - `inference/` (áudios/textos gerados por checkpoint)

**Regra**: nunca sobrescrever experimentos antigos; novos runs → novo `RUN_NAME`.

---

### 2) Princípios de logging (não negociável)
Um log principal: todo stdout/stderr do pipeline vai para console e `train.log` (ex.: via tee).

Logue no começo:
- commit/hash do código (se tiver git)
- nome do experimento e config base
- hardware (GPU, VRAM, CPU, RAM), versões (torch/cuda/driver)

Logue os hiperparâmetros efetivos (os que realmente valem):
- steps/epochs, batch, accum, lr, max_length/context, precision, num_workers
- caminhos (dataset, checkpoints, `run_dir`)

Garanta visibilidade:
- `PYTHONUNBUFFERED=1`
- `log_every_n_steps` baixo o bastante pra não ficar “mudo” por horas (ex.: 1–10)

---

### 3) Pré-processamento: separar “caro” do “barato”
Classifique etapas:

- **Caro / demorado (cacheável)**: tokenização, extração de features, VQ/codec, shards, embeddings.
- **Barato / rápido**: validação de paths, stats, sanity checks.

Diretiva:
- Se `prep/` estiver completo, permitir `SKIP_PREPROCESS=1`.
- Defina “prep completo” por sentinelas (ex.: `prep/dataset_stats.json` + pasta de dataset vetorizado não vazia).

---

### 4) Checkpointing: previsível e comparável
Decida quando salvar:
- por steps (ex.: a cada X steps) ou
- “por época” (se época fizer sentido)

Defina retenção:
- `SAVE_TOP_K` (quantos checkpoints manter)

Regra:
- checkpoint deve ter nome determinístico (ex.: `step_000010488`) para facilitar comparação.
- se o trainer salvar com outro padrão, gerar um **manifesto de mapeamento** em `artifacts/` (ex.: `checkpoints_manifest.json`) com `step -> path`.

---

### 5) Avaliação: sempre no mesmo intervalo
Fixe um “intervalo de avaliação” (ex.: validação a cada N steps).

Sempre exporte métricas em formato simples:
- CSV/JSON com `step`, `train_loss`, `val_loss`, `timestamp`

---

### 6) Inferência por checkpoint (prova auditiva/visual)
Defina um conjunto fixo de prompts de avaliação (ex.: 5 frases) e rode:

- baseline (modelo original) +
- cada checkpoint salvo

Salve outputs em `inference/` com nomes padronizados:
- `step_<N>_case_<k>.wav`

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
Defina variáveis ambientais (ou flags CLI) consistentes:

- `RUN_NAME`
- `SKIP_PREPROCESS`, `SKIP_TRAIN`, `SKIP_EVAL`, `SKIP_INFER`
- `NUM_EPOCHS` ou `MAX_STEPS`
- `BATCH_SIZE`, `ACCUM`, `LR`
- `NUM_WORKERS`
- `LOG_EVERY`
- `SAVE_TOP_K`

**Regra**: o log deve imprimir todas elas (com defaults resolvidos).

---

### 9) Regras de segurança operacional
- Não iniciar um novo treino se já existe container/processo rodando (verifique antes).
- Não escrever em `run/` de um treino antigo sem intenção explícita (risco de corromper/mesclar logs).

