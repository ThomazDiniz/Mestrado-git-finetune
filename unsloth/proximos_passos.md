# Proximos Passos - Analise da Degradacao (run `artoodtoo_ft_e3`)

## Resumo executivo

A degradacao alta de qualidade no audio e **esperada** para o run atual, porque o treino foi feito no script manual com objetivo de perda textual (sem tokens de audio SNAC no loss), por muitos steps e com learning rate agressivo para continuidade de adapter ja especializado.

Em outras palavras: o modelo pode ter "melhorado" no objetivo textual do treino, mas piorado na geracao de fala.

---

## Evidencias observadas no run

Arquivos analisados:

- `outputs/finetune/artoodtoo_ft_e3/training_stats.json`
- `outputs/finetune/artoodtoo_ft_e3/training_stats.txt`
- `outputs/finetune/artoodtoo_ft_e3/training_report.json`
- `outputs/finetune/artoodtoo_ft_e3/train.log`
- `outputs/finetune/artoodtoo_ft_e3/losses.csv`

Pontos relevantes:

1. Script usado:
   - `script: train_unsloth_tts_from_checkpoint_manual.py`
2. Hiperparametros chave:
   - `learning_rate: 0.0002`
   - `epochs: 1.0`
   - `global_optimizer_steps: 3351`
3. Tempo:
   - `total_experiment_wall_seconds: ~4480s`
   - `epoch_seconds: ~4385s`
4. Ultimos losses:
   - `last_logged_train_loss: 18.6399`
   - `last_eval_loss: 4.4405`

---

## Causa provavel (ordem de impacto)

## 1) Objetivo de treino inadequado para TTS (principal)

O run foi com `train_unsloth_tts_from_checkpoint_manual.py`, que otimiza o objetivo textual do modelo (cadeia causal de texto), sem incluir sequencia de tokens SNAC de audio no loss.

Efeito pratico:

- o gradiente nao reforca a parte de fala;
- os pesos LoRA (mesmo sem full finetune) ainda alteram representacoes compartilhadas;
- a naturalidade/estabilidade da voz tende a degradar.

## 2) Numero de updates alto para esse objetivo (3351 steps)

Mesmo com "1 epoca", o total de updates foi grande para um adapter ja afinado.

Efeito pratico:

- acelera esquecimento da distribuicao de fala original do checkpoint;
- aumenta chance de drift de estilo/voz.

## 3) Learning rate alto para continuidade conservadora

`2e-4` e relativamente agressivo para "preservar" um adapter TTS existente.

Efeito pratico:

- mudanca rapida do adapter;
- maior risco de colapso perceptual de audio quando o alvo de treino nao inclui fala.

## 4) Eval loss nao mede naturalidade de voz nesse pipeline

`eval_loss=4.44` no run nao garante melhora de TTS perceptivo.

Efeito pratico:

- possivel cair loss textual e piorar audio;
- metrica de validacao fica desalinhada com objetivo real (qualidade de fala).

---

## O que NAO significa

- Nao parece problema de formato de dataset:
  - audio em `audio_24k` existe;
  - paths no JSONL estao validos;
  - sample rate esperado foi validado no processo.

Logo, o problema mais provavel e **objetivo/hiperparametros de treino**, nao preparo de dados.

---

## Plano recomendado (pratico e de baixo risco)

## Passo 1 - Nao continuar do adapter degradado

Reiniciar a partir de checkpoint original:

- `ArtooDtoo/Orpheus_PTBR_FT_Unsloth_Chk-1800`, ou
- `lgris/orpheusTTS-BRSpeech`.

## Passo 2 - Treinar com objetivo SNAC

Usar:

- `train_unsloth_tts_from_checkpoint.py`
- `--tts-objective orpheus-snac`

Esse caminho alinha com guia/notebook Orpheus (texto + tokens de fala no objetivo).

## Passo 3 - Rodada curta e conservadora

Comecar com:

- `--learning-rate 1e-5` (ou `5e-5` no maximo no primeiro teste)
- `--max-train-samples 100~500`
- `--epochs 1`

Objetivo: validar direcao sem destruir qualidade base.

## Passo 4 - Validacao A/B obrigatoria

Comparar sempre:

1. adapter original
2. adapter novo

com os mesmos prompts (`smoke_prompts.txt`) e mesmos parametros de inferencia.

---

## Comando sugerido (experimento conservador)

```bat
conda activate unsloth-finetune
cd /d E:\git\unsloth
python train_unsloth_tts_from_checkpoint.py ^
  --adapter-repo "ArtooDtoo/Orpheus_PTBR_FT_Unsloth_Chk-1800" ^
  --run-name "artoo_snac_safe_lr1e5_s300" ^
  --train-jsonl "E:\git\unsloth\data\unsloth_tts_ready\train.jsonl" ^
  --valid-jsonl "E:\git\unsloth\data\unsloth_tts_ready\valid.jsonl" ^
  --output-root "E:\git\unsloth\outputs\finetune" ^
  --tts-objective orpheus-snac ^
  --learning-rate 1e-5 ^
  --max-train-samples 300 ^
  --max-valid-samples 80 ^
  --epochs 1 ^
  --inference-max-prompts 3 ^
  --inference-max-audio-tokens 500
```

Depois, rodar inferencia A/B com os mesmos prompts para comparar naturalidade e estabilidade.

---

## Checklist de decisao para proxima iteracao

- [ ] Qualidade de voz melhorou vs baseline?
- [ ] Prosodia e pronuncia estao estaveis?
- [ ] Ha artefatos (metalico, truncamento, repeticao)?
- [ ] `training_stats.json` mostra tempos aceitaveis?
- [ ] `loss_curve_by_epoch.png` e `loss_curve_by_step.png` estao coerentes?

Se falhar em qualidade, nao aumentar epocas: primeiro reduzir LR/steps e revisar objetivo.
