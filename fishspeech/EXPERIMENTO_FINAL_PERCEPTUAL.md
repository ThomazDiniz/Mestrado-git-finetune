# Experimento final de avaliação perceptual (mestrado)

Compara **Fish Speech 1.5 original** vs **fine-tune Paraíba** (`paraiba_20260510_031412`) em 100 sentenças × 3 seeds × 2 modelos = **600 WAVs**.

## Execução (Windows + Docker)

```bat
run-final-experiment.bat
```

Ou retomar manualmente (pula WAVs já existentes):

```bat
docker run --rm -i --gpus all --shm-size=8g -v "%CD%:/workspace/project" fishspeech-paraiba:1.5.0 python /workspace/project/generate_final_experiment.py
```

## Colab

Abra `generate_final_experiment_colab.ipynb`.

## Entradas

| Arquivo | Requisito |
|---------|-----------|
| `sentenças.txt` | 100 linhas (validado) |
| `refs/1.wav` … `refs/10.wav` | Referência de voz por bloco de 10 sentenças |

## Saídas

```
outputs_final_experiment/
  original/v{1,2,3}/001.wav … 100.wav
  ajustado/v{1,2,3}/001.wav … 100.wav
  generation_log.csv
  generation_run.log
  model_selection.json
```

## Modelo ajustado selecionado

- **Experimento:** `paraiba_20260510_031412`
- **Checkpoint:** `step_000010488.ckpt` → `final_merged_llama/`
- **Critério:** validação perceptiva (listening_comparison, Eyshla), único checkpoint com menor eval_loss (8.963)

Detalhes em `outputs_final_experiment/model_selection.json`.

## Seeds

Padrão: `42`, `123`, `456` (v1, v2, v3).

## Tempo estimado

~60–90 s por áudio no RTX 4060 Ti → **várias horas** para 600 inferências. A execução **retoma** automaticamente se interrompida.
