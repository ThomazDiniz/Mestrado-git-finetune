Texto de apoio para artigo: experimento de fine-tuning TTS com foco em sotaque paraibano

Contexto
Trabalhamos com um repositório local de áudio fala espontânea (CoLing PB / recortes) em português da Paraíba, com três fones por informante, segmentados em clipes de duração controlada, com transcrição alinhada em CSV (arquivo de manifesto) e ficheiros `.wav` por corte. O objetivo declarado do experimento é afinar modelos TTS (família Orpheus, vias checkpoints públicos `lgris` e `ArtooDtoo`) de modo a aproximar a síntese do padrão acústico e prosódico associado a esse corpus paraibano, em contraste com vozes “neutras” de pt-BR.

Dados
O ponto de partida em disco é a pasta de dados, contendo ficheiros de onda e o manifesto `data/cuts_manifest.csv`, com colunas de texto, metadados sociolinguísticos, traços de corte e o caminho do recorte (campo de saída do pipeline de cortes). O script `prepare_unsloth_tts_dataset.py` lê o CSV, normaliza o texto mínimo (espaços, reticências), filtra duração útil, resolve o caminho do ficheiro de áudio e gera ficheiros JSONL por linha, no formato alinhado com tutoriais Hugging Face e Unsloth TTS, ou seja, pelo menos:
- `text`: transcrição;
- `audio`: caminho absoluto para o ficheiro de áudio;
- `source` e `speaker_id`: identificador do ficheiro/condição de fala, para modelos multilocutor, quando existir.

A esteira de preparação e qualidade
1. `prepare_unsloth_tts_dataset.py` gera `train.jsonl` e `valid.jsonl` com split reprodutível.
2. `validate_tts_dataset.py` verifica existência de ficheiros, lê metadados com `soundfile`, apresenta distribuição de canais, taxa de amostragem e duração, gera `validation_report.json` e pode, em modo estrito, exigir 24 kHz.
3. `resample_jsonl_to_24k.py` (quando desejado) cria versão 24 kHz mono PCM16 dos áudios referenciados e novos JSONL, porque o ecossistema Orpheus + SNAC assume tipicamente 24 kHz em exemplos oficiais. Nos dados brutos, os cortes usados neste projeto tinham, em amostra, 22,05 kHz, pelo que a reamostragem é recomendada antes de qualquer finetune que use codificador de áudio alinhado a 24 kHz.

O que a documentação pública (Unsloth, notebook Orpheus) descreve para treino
Os materiais oficiais descrevem pares fala transcrição, com carga de áudio via `datasets` e, para Orpheus, menção a que o treino corre com sequências que conectam parte textual a tokens de áudio produzidos pelo codec (SNAC), e não treino puro de linguagem em texto. Por isso, a qualidade final depende de o loop de otimização incluir a parte de fala, não só o texto do prompt.

O que o repositório implementa hoje
O ficheiro `train_unsloth_tts_from_checkpoint_manual.py` carrega o modelo base e continua a treinar o adapter PEFT/LoRA já existente (`PeftModel.from_pretrained(..., is_trainable=True)`), com sequências derivadas do campo `text` e especiais de borda, mas sem incorporar, nesta versão, a sequência de tokens de saída do SNAC a partir de cada ficheiro `audio` no cálculo da perda. Isto explica trocas limitadas de qualidade percetível na síntese, mesmo com dados bons, porque a cabeça do modelo quase não vê a função alvo de som que o TTS deveria aprender.

Ficheiros e métricas de sessão
Cada sessão de treino guarda `train.log`, curvas e CSV de perda, tempos por época e passo, inferências de prova e checkpoints do adapter, para reprodutibilidade e para descrever no artigo o protocolo, hardware e duração.

Síntese para o leitor
O corpus em `data` está adequado ao propósito de estudo de variação paraibana em fala espontânea, com cadeia de validação e opção de reamostragem. O desenho de fine-tune LoRA a partir de checkpoints comunitários enquadra-se na literatura. Para resultados TTS muito fortes, o passo em falta, face aos notebooks públicos, é o acoplamento do caminho de áudio (codificador SNAC e empacotamento de tokens) ao entrenador; isso fica assinalado no código e neste documento como extensão natural do experimento, não como falha de dados, mas de cobertura do objetivo de otimização.
