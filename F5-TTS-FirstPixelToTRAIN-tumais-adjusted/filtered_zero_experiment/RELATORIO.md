# Relatório de experimentos F5-TTS — dataset `filtered_char`

Documento de referência para inclusão em relatório técnico. Resume dois treinos sobre o mesmo corpus de áudio em português, com abordagens distintas: **ajuste fino** a partir do modelo FirstPixel PT-BR e **treino do zero** com pesos aleatórios do F5-TTS.

---

## 1. Visão geral

| Item | Experimento A (finetune) | Experimento B (do zero) |
|------|--------------------------|-------------------------|
| **Nome / pasta** | `ckpts/filtered/` | `ckpts/filtered_zero_experiment/` |
| **Objetivo** | Adaptar sotaque/voz sobre base já treinada | Treinar F5-TTS do zero no mesmo corpus |
| **Checkpoint base** | `firstpixelptbr/model_last.pt` | Pesos aleatórios (sem pré-treino) |
| **Épocas concluídas** | 6 | 150 |
| **Status** | Concluído | Concluído |

**Modelo:** F5-TTS (`F5TTS_Base`, arquitetura DiT: dim=1024, depth=22, heads=16).

**Ambiente de treino:**
- Docker (`firstpixel-f5tts:local`), WSL2 / Linux
- GPU: **NVIDIA GeForce RTX 4060 Ti** (1× GPU)
- PyTorch 2.4.0 + CUDA 12.4
- Vocoder: Vocos (mel 24 kHz)

---
## 3. Hiperparâmetros

### 3.1 Experimento A — ajuste fino (`filtered`)

| Parâmetro | Valor |
|-----------|-------|
| Learning rate | **1×10⁻⁵** |
| Batch size (por GPU) | 1000 frames |
| Batch size type | frame |
| Max samples / batch | 64 |
| Grad accumulation | 1 |
| Max grad norm | 1,0 |
| Épocas | 6 |
| Warmup updates | 2 |
| Save every N epochs | 1 |
| Mixed precision | none |
| Finetune | sim |
| Checkpoint base | `/workspace/F5-TTS/ckpts/firstpixelptbr/model_last.pt` |

### 3.2 Experimento B — do zero (`filtered_zero_experiment`)

| Parâmetro | Valor |
|-----------|-------|
| Learning rate | **7,5×10⁻⁵** |
| Batch size (por GPU) | 1000 frames |
| Batch size type | frame |
| Max samples / batch | 64 |
| Grad accumulation | 1 |
| Max grad norm | 1,0 |
| Épocas | 150 |
| Warmup updates | 2 |
| Save every N epochs | 15 |
| Mixed precision | none |
| Finetune | não (inicialização aleatória) |
| Vocab | `/workspace/F5-TTS/data/filtered_char/vocab.txt` |

**Observação:** LR maior no treino do zero é prática usual (ajuste fino usa passos menores sobre pesos já convergentes).

---


### 4.2 Experimento B — do zero (150 épocas)

| Métrica | Valor |
|---------|-------|
| **Tempo total (wall clock)** | **243,7 h** (~10,2 dias) |
| **Tempo médio por época** | ~1 h 37 min (~5 825 s) |
| **Tempo médio por step** | ~0,33 s |
| **Steps totais** | 2 646 300 |

As primeiras épocas ficaram em ~1 h 45 min; a partir da ~20ª época estabilizou em ~1 h 33 min por época.

---

## 5. Estimativa de custo energético

Estimativa **indicativa** (hardware local, sem cloud). Premissas: consumo médio do sistema sob carga ~**250 W** (GPU + CPU + resto do host).

| Experimento | Horas | Energia (kWh) | Custo @ R$ 0,90/kWh* |
|-------------|-------|---------------|----------------------|
| Finetune (6 ép.) | 4,45 h | ~1,1 kWh | ~**R$ 1,00** |
| Do zero (150 ép.) | 243,7 h | ~61 kWh | ~**R$ 55** |
| **Total aproximado** | 248 h | ~62 kWh | ~**R$ 56** |

\* Substituir pela tarifa local. Não inclui depreciação de hardware, internet ou licenças.

**Custo em cloud (referência):** na mesma GPU dedicada (~US$ 0,30–0,50/h), 243 h ≈ **US$ 73–120** só para o experimento do zero.

---

## 6. Métricas de treino e avaliação

### 6.1 Experimento A — finetune

| Métrica | Valor |
|---------|-------|
| Loss final (step) | 0,585 |
| Loss média final (época) | 0,871 |
| Melhor loss média (época) | 0,865 (época 4) |
| **Eval loss final** | **0,801** (época 6) |
| Melhor eval loss | 0,801 (época 6) |

**Eval loss por época (últimas registradas):**

| Época | Eval loss |
|-------|-----------|
| 4 | 0,888 |
| 5 | 0,911 |
| 6 | **0,801** |

**Pós-avaliação objetiva (5 frases, áudio gerado vs. checkpoint original FirstPixel):**

| Checkpoint | Correlação média | MSE média |
|------------|------------------|-----------|
| `model_17642.pt` (ép. 1) | 0,971 | 0,00040 |
| `model_35284.pt` (ép. 2) | 0,984 | 0,00021 |
| `model_52926.pt` (ép. 3) | 0,947 | 0,00071 |

Referência de inferência: `PB_0991.wav` (raiz do repositório).

### 6.2 Experimento B — do zero

| Métrica | Valor |
|---------|-------|
| Loss final (step) | 0,435 |
| Loss média final (época 150) | 0,649 |
| Melhor loss média (época) | 0,645 (época 149) |
| **Eval loss final** | **0,644** (época 150) |
| **Melhor eval loss** | **0,590** (época 136) |

**Evolução resumida do eval loss:**

| Marco | Eval loss |
|-------|-----------|
| Época 1 | 0,790 |
| Época 15 | 0,698 |
| Época 50 | 0,700 |
| Época 100 | 0,646 |
| Época 136 (melhor) | **0,590** |
| Época 150 (final) | 0,644 |

---

## 7. Checkpoints e artefatos gerados

Conforme `diretivas.md` do projeto:

| Artefato | Finetune | Do zero |
|----------|----------|---------|
| `model_last.pt` | sim | sim |
| Checkpoints numerados | 6 (`model_*.pt`) | 10 mantidos (save a cada 15 ép.) |
| `train.log` | sim | sim (~375 MB) |
| `experiment_report/` (CSVs, JSON) | sim | sim |
| `graphics/` (loss por step/época) | sim | sim |
| `samples/step_*_{gen,ref}.wav` | sim | sim |
| Eval por época (`eval_by_epoch.csv`) | sim (ép. 4–6) | sim (150 épocas) |

**Pastas de gráficos:**
- `ckpts/filtered/graphics/` e `experiment_report/`
- `ckpts/filtered_zero_experiment/graphics/` e `experiment_report/`

---

## 8. Inferência de validação (5 frases)

Frases utilizadas (PT-BR, texto acentuado):

1. Hoje acordei cedo, preparei um café forte e organizei a mesa para estudar com calma.
2. Enquanto o trem passava devagar, uma criança sorria e apontava para as nuvens alaranjadas.
3. O pesquisador analisou os dados, escreveu um relatório objetivo e compartilhou as conclusões com a equipe.
4. Estamos construindo uma rotina mais saudável, caminhando no bairro e cozinhando alimentos frescos todos os dias.
5. A bibliotecária catalogou romances, dicionários e biografias, mantendo cada prateleira limpa e bem sinalizada.

**Configuração comum de síntese:**
- Referência: `PB_0991.wav`
- Texto de referência: *"Fabiana hesitou, resmungou como fazia sempre que ele dirigia uma palavra."*
- NFE steps: 32 | Speed: 1,0 | Seed: 1234 + índice da frase

| Saída | Local |
|-------|-------|
| Finetune (últimos 3 ckpt + original) | `ckpts/filtered/outputs/report_last3/` |
| Do zero (`model_last.pt`) | `ckpts/filtered_zero_experiment/output/` |

Arquivos do experimento do zero: `zero_model_last_line01.wav` … `line05.wav`, CSV `inferencias_5_frases.csv`, cópia `PB_0991_ref.wav`.

---

## 9. Retomada de treino

Ambos os experimentos suportam **continuação automática** a partir de `model_last.pt` (optimizer, scheduler e step preservados).

Para o experimento do zero:
- Manter **Checkpoint project** = `filtered_zero_experiment`
- Aumentar o **total de épocas** desejado (não apenas “épocas restantes”)
- Garantir pasta sem `.pt` apenas se quiser **reiniciar do zero**

---

## 10. Conclusões para o relatório

1. **Mesmo corpus (~45 h, 41k amostras)** foi usado nos dois cenários, permitindo comparação direta entre adaptação e treino completo.
2. **Ajuste fino (6 épocas, ~4,5 h)** convergiu rapidamente com eval loss **0,801**, adequado para adaptação de sotaque sobre base FirstPixel já forte.
3. **Treino do zero (150 épocas, ~244 h)** reduziu loss e eval loss de forma consistente; melhor eval **0,590** (época 136), final **0,644** — indica aprendizado substancial, com possível leve overfit/flutuação nas últimas épocas.
4. **Custo energético local** do treino longo ficou na ordem de **~R$ 55** (estimativa), frente a **~R$ 1** do finetune curto.
5. **Inferências objetivas** no finetune mostraram alta correlação com o baseline FirstPixel nas primeiras épocas; no do zero, a validação perceptiva das 5 frases sintetizadas está em `output/` para escuta subjetiva.

---

## 11. Referências de arquivos no repositório

| Recurso | Caminho |
|---------|---------|
| Diretivas de treino | `diretivas.md` |
| Config finetune | `ckpts/filtered/setting.json` |
| Config do zero | `ckpts/filtered_zero_experiment/setting.json` |
| Estatísticas finetune | `ckpts/filtered/experiment_report/statistics_summary.json` |
| Estatísticas do zero | `ckpts/filtered_zero_experiment/experiment_report/statistics_summary.json` |
| Script inferência (zero) | `scripts/synthesize_zero_experiment_last_checkpoint.py` |
| README experimento zero | `filtered_zero_experiment/README.md` |

---

*Relatório gerado a partir dos logs e artefatos em `ckpts/filtered/` e `ckpts/filtered_zero_experiment/` (maio/2026).*
