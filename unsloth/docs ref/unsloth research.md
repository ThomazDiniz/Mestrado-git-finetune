# Estado da arte e guia prático: fine-tune TTS em pt-BR com UNSLOTH em abril de 2026

## Resumo executivo

Existe pelo menos um checkpoint público, explicitamente descrito como um fine-tune de TTS em português brasileiro (pt-BR) feito com UNSLOTH: o repositório de adaptadores (LoRA/PEFT) **ArtooDtoo/Orpheus_PTBR_FT_Unsloth_Chk-1800**, publicado no Hub e descrito como resultado do checkpoint 1800 do fine-tune de um modelo Orpheus 3B (es/it) em um dataset pt-BR (BRSpeech) usando o notebook oficial de UNSLOTH. citeturn25search4turn8view2

Esse checkpoint, porém, vem com um alerta importante no próprio card: o autor afirma que “os resultados ainda não estão entregando a naturalidade/precisão pretendidas” e recomenda continuar o treino e testar via provedores de inferência baratos antes de investir muito em compute. citeturn25search4

No lado de “como fazer”, há documentação e notebook oficiais de UNSLOTH para TTS que são diretamente reaproveitáveis para um fine-tune pt-BR com baixo custo: (a) o guia de fine-tuning TTS (com exemplo completo de `Trainer` e hiperparâmetros), (b) o notebook Orpheus 3B TTS, que declara rodar em instância gratuita de GPU Tesla T4 no Google Colab, e (c) recomendações práticas como usar LoRA, `adamw_8bit`, batch pequeno com `gradient_accumulation_steps` e `use_gradient_checkpointing="unsloth"` (indicando economia de VRAM e possibilidade de batch maior). citeturn26view3turn28view0turn33view0turn35view0turn34view0

Em custo, há caminhos “quase zero” (Colab gratuito) e alternativas baratas em nuvem/marketplace: exemplos públicos citam RTX 4090 em marketplace a partir de cerca de US$ 0,29/h e T4 em RunPod em torno de US$ 0,000225/s (cerca de US$ 0,81/h, conforme “snapshot” publicado), além de preços de referência para instâncias GPU na AWS (g5.xlarge) na casa de US$ 1,006/h em us-east-1. Para conversão BRL, uma referência oficial do entity["organization","Banco Central do Brasil","central bank, br"] mostra PTAX em 10/04/2026 com 1 USD ≈ 5,0228994 BRL, o que permite estimativas em reais. citeturn38search1turn38search4turn38search11turn39search8

## Metodologia de busca e critérios de inclusão

A busca foi conduzida com foco estrito em ocorrências que mencionassem simultaneamente UNSLOTH e português (pt, pt-br, Portuguese, Brazilian Portuguese) no contexto de TTS, cobrindo: páginas do Hub (modelos/adapters/datasets), repositórios, docs e blog oficiais, e threads comunitárias. Recursos apenas “TTS em pt-BR” sem menção a UNSLOTH foram excluídos por escopo. citeturn25search4turn26view1turn28view0turn30view0

Como critério de “existência”, contei como evidência forte qualquer model card ou README que declarasse explicitamente: (a) idioma pt-BR/Portuguese e (b) treinamento/fine-tune com notebook/script de UNSLOTH, ou dependência direta do pacote UNSLOTH. citeturn25search4turn33view0

## O que UNSLOTH oferece para TTS hoje

O suporte de TTS no ecossistema de UNSLOTH está documentado publicamente desde pelo menos maio de 2025, com um post oficial declarando que agora é possível treinar modelos TTS, oferecendo notebooks para treinar, rodar e salvar modelos “de graça” no Colab, e alegando ganhos médios de cerca de 1,5× em velocidade de treino com cerca de 50% menos VRAM em relação a outras configurações com FA2. citeturn28view0turn38search0

A documentação oficial de TTS lista notebooks de fine-tuning para múltiplos modelos (incluindo Orpheus-TTS 3B), discute tradeoffs entre começar de um modelo “base” versus um modelo já “fine-tuned”, e traz detalhes operacionais relevantes para reduzir custo, como preferir modelos abaixo de 3B para latência e praticidade. citeturn26view1turn37search1

Há dois pontos técnicos que afetam diretamente um fine-tune pt-BR barato:

1) A docs de UNSLOTH explicitam que, para o caso do Orpheus, o tokenizer já inclui tokens especiais de áudio e que não é necessário um vocoder separado, pois o modelo gera tokens de áudio que podem ser decodificados para waveform. Isso simplifica o pipeline e reduz dependências e custo operacional. citeturn26view1

2) O notebook oficial Orpheus 3B TTS explicita o uso de LoRA e sugere `use_gradient_checkpointing="unsloth"`, comentando que isso usa menos VRAM e permite batches maiores. citeturn35view0

image_group{"layout":"carousel","aspect_ratio":"16:9","query":["Unsloth TTS fine tuning guide screenshot","Unsloth Orpheus (3B) TTS notebook","Orpheus TTS Llama-based speech LLM diagram","Unsloth get_peft_model use_gradient_checkpointing unsloth 30% less VRAM"],"num_per_query":1}

```mermaid
flowchart TD
  A[Definir objetivo do fine-tune pt-BR] --> B[Escolher modelo TTS suportado no UNSLOTH]
  B --> C[Montar dataset: áudio + transcrição]
  C --> D[Normalizar: taxa de amostragem esperada e consistência textual]
  D --> E[Configurar LoRA + checkpointing "unsloth" + batch pequeno]
  E --> F[Treinar: passos curtos para validação de viabilidade]
  F --> G[Avaliar: naturalidade, pronúncia pt-BR, estabilidade]
  G --> H[Continuar treino ou ajustar dataset/hyperparams]
  H --> I[Salvar e publicar adaptadores LoRA]
```

## Evidências de modelos ou checkpoints TTS em pt-BR feitos com UNSLOTH

### Evidência forte: um checkpoint pt-BR explicitamente documentado

O repositório **ArtooDtoo/Orpheus_PTBR_FT_Unsloth_Chk-1800** descreve explicitamente que os arquivos são adaptadores LoRA (PEFT) do checkpoint 1800 de um fine-tune de um modelo Orpheus 3B (es/it) em um dataset brasileiro (BRSpeech) “usando o notebook de UNSLOTH”. citeturn25search4

Esse repositório também expõe o `adapter_config.json`, permitindo recuperar detalhes técnicos do LoRA (por exemplo `r=64`, `lora_alpha=64`, `lora_dropout=0.0`, e os módulos alvo como `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). citeturn8view2

O mesmo card afirma que a licença do checkpoint não foi preenchida (“More Information Needed”), o que implica que reutilização e redistribuição devem ser tratadas com cautela até o autor esclarecer licença do adapter e compatibilidade com a licença do modelo base. citeturn25search4

### Evidência fraca: um repositório “BRSpeech” com poucos metadados

Há também o modelo **lgris/orpheusTTS-BRSpeech**, que hospeda múltiplos checkpoints com LoRA (`adapter_config.json`) cujo `base_model_name_or_path` é um Orpheus 3B derivado do namespace “unsloth/…”. citeturn17view1turn17view0

Contudo, os READMEs internos de checkpoint não declaram idioma, dataset, licença ou hiperparâmetros (apenas placeholders “More Information Needed”), e o model card principal aparece como inexistente (“No model card”). Portanto, isso não atende com rigor ao requisito “explicitamente mencionar pt-BR/Portuguese + UNSLOTH”, servindo no máximo como pista para investigação manual adicional. citeturn21view0turn25search0

### Exemplo de dataset pt-BR usado em fine-tune com UNSLOTH

O dataset citado no checkpoint pt-BR acima, **freds0/BRSpeech-TTS-Leni**, aparece no Hub com split de treino (~38,8k linhas) e teste (400 linhas), com colunas como `audio`, `text` e `speaker_id`, e estatísticas de duração de áudio que vão de frações de segundo até dezenas de segundos por amostra (conforme viewer). citeturn4view1

### Tabela comparativa dos recursos encontrados (pt-BR e/ou “Portuguese” com menção a UNSLOTH)

| source | type | language | model size | checkpoint link | license | notes |
|---|---|---|---|---|---|---|
| ArtooDtoo | LoRA/PEFT adapters (checkpoint 1800) | pt-BR (declarado no card) | 3B (família Orpheus) | `https://huggingface.co/ArtooDtoo/Orpheus_PTBR_FT_Unsloth_Chk-1800` | não especificada no adapter | Card diz que resultados ainda não atingem naturalidade pretendida; treinado com notebook UNSLOTH e dataset BRSpeech. citeturn25search4turn8view2 |
| lgris | checkpoints LoRA/PEFT (vários) | não declarado | 3B (base “unsloth/orpheus…”) | `https://huggingface.co/lgris/orpheusTTS-BRSpeech` | não declarado | Repositório sem model card e com slots de metadados vazios nos checkpoints; não confirma pt-BR explicitamente. citeturn21view0turn17view1turn25search0 |

## Guia prático de baixo custo para fine-tune pt-BR usando apenas UNSLOTH

### Escolha do ponto de partida

A própria documentação de UNSLOTH sugere, para TTS, considerar que começar de um modelo já fine-tuned pode exigir menos compute do que começar de um modelo base, e comenta que modelos menores são preferíveis quando o objetivo inclui latência e praticidade. citeturn26view1turn37search1

Para pt-BR especificamente, a evidência pública encontrada usa como base um Orpheus “3b-es_it-ft…”, e depois aplica LoRA em dados pt-BR via notebook de UNSLOTH. citeturn25search4

### Dataset: formato mínimo e normalização

A docs de UNSLOTH definem que, no mínimo, um dataset de fine-tune TTS precisa de clipes de áudio e suas transcrições. No exemplo, o dataset é carregado via `datasets`, e o áudio é convertido para a taxa de amostragem esperada (24 kHz no caso citado para Orpheus). citeturn26view3

O notebook oficial Orpheus 3B TTS também explicita o formato esperado como **text, audio** para single-speaker e **source, text, audio** para multi-speaker. citeturn33view0

Além disso, a doc enfatiza que a prioridade deve ser um dataset bem anotado e normalizado (não apenas “tom/cadência/pitch”), o que tem impacto direto na qualidade final. citeturn27view0

### Estratégia de baixo custo: começar pequeno e iterar

Mesmo que você tenha um dataset grande, um caminho de menor risco financeiro é:

1) Separar um subconjunto pequeno e controlado (por exemplo, 300 a 2.000 amostras) para validar pronúncia pt-BR, estabilidade e “voz alvo” sem gastar horas de GPU em dados ruidosos ou inconsistentes.

2) Só depois escalar para mais dados, e apenas se a avaliação qualitativa melhorar de forma previsível.

O próprio guia de UNSLOTH dá um referencial de tempo para um dataset de cerca de 3 horas: em uma GPU Colab Tesla T4, “algumas épocas” podem levar algo como 1 a 2 horas, variando conforme a GPU e o tamanho do treino. Isso é útil como baseline para estimar custo e planejar incrementos. citeturn27view2

### Configuração recomendada (LoRA + batch pequeno + acumulação)

O exemplo oficial (docs e notebook) usa:

- `per_device_train_batch_size=1`
- `gradient_accumulation_steps=4`
- `warmup_steps=5`
- `max_steps=60` (para um teste rápido)
- `learning_rate=2e-4`
- `optim="adamw_8bit"`
- scheduler linear
- seed fixa

Isso casa bem com a meta “baixo custo”, porque permite rodar ciclos curtos e comparar versões. citeturn26view3turn34view0

Para reduzir VRAM e permitir batches um pouco maiores (ou sequências mais longas), o notebook recomenda `use_gradient_checkpointing="unsloth"`, comentando economia de VRAM e possibilidade de batch maior. citeturn35view0

### Script mínimo (baseado no notebook oficial UNSLOTH)

O notebook oficial declara explicitamente o objetivo de rodar em uma instância gratuita Tesla T4 no Colab e traz um conjunto de installs e versões (incluindo `unsloth`, `unsloth_zoo`, `bitsandbytes`, `accelerate`, `peft`, `trl`, `snac`, `torchcodec`, e versões fixas de `transformers` e `trl`). citeturn33view0

Abaixo está um esqueleto “mínimo viável” que segue a lógica do notebook e da documentação. Ajuste `model_name` e o carregamento do dataset para o seu caso pt-BR:

```python
# Instalação (ambiente limpo, semelhante ao notebook oficial)
# pip install unsloth unsloth_zoo bitsandbytes accelerate peft trl triton
# pip install transformers==4.56.2 trl==0.22.2
# pip install snac torchcodec "datasets>=3.4.1,<4.0.0"

import torch
from datasets import load_dataset, Audio
from transformers import TrainingArguments, Trainer
from unsloth import FastLanguageModel

# 1) Carregar modelo suportado
model_name = "unsloth/orpheus-3b-0.1-ft"
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=False,
)

# 2) Habilitar LoRA (parâmetros típicos do notebook)
model = FastLanguageModel.get_peft_model(
    model,
    r=64,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    lora_alpha=64,
    lora_dropout=0.0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

# 3) Dataset pt-BR: exemplo com HF dataset
dataset = load_dataset("freds0/BRSpeech-TTS-Leni", split="train")

# 4) Normalizar áudio para a taxa esperada pelo pipeline
# (o guia oficial usa 24kHz como referência no exemplo)
dataset = dataset.cast_column("audio", Audio(sampling_rate=24000))

# 5) Pré-processamento mínimo (depende do formato exato do modelo/dataset)
def preprocess(ex):
    # Exemplo simplificado: tokenizar texto
    t = tokenizer(ex["text"], return_tensors="pt")
    input_ids = t["input_ids"].squeeze(0)
    return {"input_ids": input_ids, "labels": input_ids}

train_data = dataset.map(preprocess, remove_columns=dataset.column_names)

# 6) Treino curto para validação
args = TrainingArguments(
    output_dir="outputs_ptbr_lora",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    warmup_steps=5,
    max_steps=60,
    learning_rate=2e-4,
    logging_steps=1,
    optim="adamw_8bit",
    weight_decay=0.001,
    lr_scheduler_type="linear",
    report_to="none",
)

trainer = Trainer(model=model, train_dataset=train_data, args=args)
trainer.train()

# 7) Salvar apenas o LoRA adapter
model.save_pretrained("ptbr_lora_adapter")
tokenizer.save_pretrained("ptbr_lora_adapter")
```

Para referência direta, os links mais úteis (oficiais e públicos) ficam em:

```text
Guia TTS oficial (UNSLOTH):
https://unsloth.ai/docs/basics/text-to-speech-tts-fine-tuning

Notebook Orpheus 3B TTS (raw):
https://raw.githubusercontent.com/unslothai/notebooks/refs/heads/main/nb/Orpheus_(3B)-TTS.ipynb

Checkpoint pt-BR (LoRA) encontrado:
https://huggingface.co/ArtooDtoo/Orpheus_PTBR_FT_Unsloth_Chk-1800

Dataset pt-BR citado no checkpoint:
https://huggingface.co/datasets/freds0/BRSpeech-TTS-Leni
```

Os hiperparâmetros e escolhas acima refletem diretamente o exemplo de treino rápido (60 passos) presente na doc e no notebook, e são adequados para “primeiro ciclo barato” de validação. citeturn26view3turn34view0turn33view0

### Dicas práticas de baixo custo (sem trocar de arquitetura)

Em termos de “táticas” que permanecem dentro do setup de UNSLOTH:

- Preferir LoRA/PEFT em vez de full fine-tuning quando a meta é custo e iteração rápida, como ilustrado no notebook (que adiciona adaptadores LoRA e treina só uma fração dos parâmetros). citeturn33view0turn35view0
- Reduzir VRAM via `use_gradient_checkpointing="unsloth"` conforme sugerido no notebook (com comentário explícito sobre economia de VRAM e batch maior). citeturn35view0
- Manter `per_device_train_batch_size=1` e usar `gradient_accumulation_steps` para simular batch maior, como nos exemplos oficiais. citeturn26view3turn34view0
- Em dataset pt-BR, manter transcrição “precisa com pontuação” e consistência de tags quando aplicável: isso aparece como recomendação prática em thread comunitária que aponta diretamente para o notebook de UNSLOTH e descreve um workflow simples via `metadata.csv`. citeturn30view0

## Custos e requisitos de hardware

### Hardware mínimo prático (com evidências públicas)

O notebook oficial é apresentado como executável em GPU Tesla T4 “gratuita” no Colab, indicando viabilidade em 16 GB de VRAM para ciclos curtos de LoRA. citeturn33view0turn27view2

Como evidência comunitária, há relato de adaptação para rodar localmente em uma GTX 1080 Ti, junto com observações práticas sobre `metadata.csv` e transcrições, embora isso não seja uma especificação oficial de treino nem garanta que todo cenário de dataset/seq length caiba. citeturn30view0

Também há comentários comunitários sugerindo que certas configurações podem exigir GPUs grandes (como A100) por OOM, o que reforça a importância de começar com passos curtos, batch pequeno e checkpointing para medir consumo real antes de escalar. citeturn29view1turn35view0

### Custos por hora e conversão BRL

Para estimar custos em reais, usei a conversão oficial do entity["organization","Banco Central do Brasil","central bank, br"], que mostra PTAX em 10/04/2026 com 1 USD ≈ 5,0228994 BRL (último dia útil exibido no conversor). citeturn39search8

Abaixo, valores de referência (compute apenas, sem storage/egress), com fontes públicas:

- RTX 4090 em entity["company","Vast.ai","gpu marketplace, us"]: “from $0.29/hr” (página de pricing da GPU). citeturn38search1turn38search5
- T4 em entity["company","RunPod","gpu cloud, us"]: snapshot publicado como ~$0.000225/sec (aprox. $0.81/h). citeturn38search4turn38search17
- g5.xlarge em entity["company","Amazon Web Services","cloud provider, us"]: referência pública indicando “starting at $1.006 per hour” em us-east-1. citeturn38search11turn38search7

Com USD→BRL ≈ 5,0229, isso vira aproximadamente:

- US$ 0,29/h ≈ R$ 1,46/h
- US$ 0,81/h ≈ R$ 4,07/h
- US$ 1,006/h ≈ R$ 5,05/h citeturn39search8turn38search1turn38search4turn38search11

### Cenários de custo total (estimativas)

Como baseline de tempo, a doc de UNSLOTH afirma que “algumas épocas” em cerca de 3 horas de dados podem levar 1 a 2 horas em uma GPU Colab T4. Isso não é linearmente exato para qualquer dataset, mas serve para planejar orçamento por iteração. citeturn27view2

Usando os preços acima, custos aproximados (compute) ficam:

| cenário | 2 h | 10 h | 50 h |
|---|---:|---:|---:|
| Vast.ai RTX 4090 (US$ 0,29/h) | US$ 0,58 (R$ 2,91) | US$ 2,90 (R$ 14,57) | US$ 14,50 (R$ 72,83) |
| RunPod T4 (US$ 0,81/h) | US$ 1,62 (R$ 8,14) | US$ 8,10 (R$ 40,69) | US$ 40,50 (R$ 203,43) |
| AWS g5.xlarge (US$ 1,006/h) | US$ 2,01 (R$ 10,11) | US$ 10,06 (R$ 50,53) | US$ 50,30 (R$ 252,65) |

As conversões usam a PTAX de 10/04/2026 do entity["organization","Banco Central do Brasil","central bank, br"]. citeturn39search8turn38search1turn38search4turn38search11

O ponto crítico, para dataset pt-BR grande (como o BRSpeech citado, com dezenas de milhares de amostras), é que o custo real depende fortemente de: duração média dos áudios, tokenizer/representação usada, `max_seq_length`, e quantos passos/épocas você precisa para obter pronúncia natural e prosódia em pt-BR, o que o checkpoint público encontrado ainda não atingiu plenamente. citeturn4view1turn25search4turn34view0

## Conclusões e lacunas

Há evidência pública e explícita de que já existe pelo menos um fine-tune TTS em pt-BR feito com UNSLOTH (publicado como adaptadores LoRA/PEFT), mas ele é apresentado como ainda imaturo em termos de naturalidade e não documenta hiperparâmetros completos, compute utilizado, nem licença do adapter. citeturn25search4turn8view2

Do ponto de vista prático, a disponibilidade de guia e notebook oficiais de UNSLOTH para TTS reduz muito a barreira de entrada para um fine-tune pt-BR barato: o caminho recomendado é reproduzir o pipeline com LoRA, batch micro de 1 com acumulação, `adamw_8bit`, e `use_gradient_checkpointing="unsloth"`, validando primeiro com treinos curtos (ex. 60 passos) antes de escalar. citeturn26view3turn35view0turn34view0turn27view2

A maior lacuna, especificamente para pt-BR, é a ausência de uma receita pública completa (tamanho do dataset em horas, sampling rates reais do corpus, loss/objective detalhado, vocoder ou decodificador efetivo no runtime, e custos) para um modelo final “pronto para produção” em pt-BR usando UNSLOTH. O que existe hoje é suficiente para prototipagem e iteração, mas não para replicação científica rigorosa sem trabalho adicional de engenharia e documentação. citeturn25search4turn4view1turn26view1turn28view0