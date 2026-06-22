# Fine-tuning de TTS para o sotaque paraibano: literatura, dados, experimentos, avaliação e plano de 3 meses

## Resumo executivo

A adaptação de sistemas modernos de Text-to-Speech (TTS) para um sotaque regional como o paraibano é viável tecnicamente, mas hoje é limitada principalmente por (a) disponibilidade de fala **lida** (read speech) com transcrição de alta qualidade e (b) licenças adequadas para treinar e, se desejado, redistribuir modelos e amostras. Em termos de disponibilidade pública, o recurso mais diretamente ligado à Paraíba é o CoLingPB, com centenas de entrevistas e cerca de 142 horas de áudio, mas é fala predominantemente espontânea/entrevistada, gravada fora de estúdio e com licença **CC BY-NC-ND** (restritiva para usos derivados como treinamento e redistribuição de modelos). citeturn11view2turn11view3turn12view0

Para construir um TTS “paraibano” com qualidade comparável a sistemas atuais, a estratégia mais robusta é combinar (a) **transfer learning** a partir de modelos e corpora grandes de português (por exemplo, datasets recentes em escala de milhares de horas, que incluem pt-BR majoritariamente) com (b) um **conjunto novo** de gravações controladas no sotaque alvo (idealmente fala lida, com padrão de gravação e termos de consentimento explícitos para TTS). Como ponto de partida prático, arquiteturas e toolkits com pipelines maduros para fine-tuning incluem VITS, Glow-TTS, FastSpeech2/FastPitch e Tacotron2, com implementações e receitas em toolkits open source amplamente usados. citeturn19search0turn19search1turn19search2turn19search7turn29search23turn29search4turn29search3

Em literatura recente de “accented TTS”, há um movimento consistente para separar e controlar **timbre de locutor** e **características de sotaque** por meio de embeddings e objetivos auxiliares (classificadores de sotaque, perdas adversariais, VAE/VQ, modelagem multi-escala). Isso torna possível: (1) um único locutor paraibano (single-speaker) com alta naturalidade; (2) multi-locutor paraibano com generalização a diferentes vozes; (3) controle explícito de “intensidade” de sotaque e até transferência de sotaque entre locutores. citeturn18search0turn18search2turn18search6turn30search1turn18search13

A avaliação recomendada precisa cobrir: naturalidade e inteligibilidade (MOS e CER/WER via ASR), fidelidade de prosódia (medidas de F0, duração e energia) e, de forma central aqui, **fidelidade de sotaque** com testes perceptivos (identificação de sotaque, ABX) e validação com protocolos que evitem “leakage” de locutor (um risco que aparece claramente em trabalhos de classificação de sotaque em pt-BR). citeturn27view0turn30search3turn30search2turn30search5

## Literatura sobre adaptação de sotaques em TTS

A literatura pode ser organizada em quatro trilhas complementares: arquiteturas base de neural TTS, mecanismos clássicos de adaptação (fine-tuning/embeddings), controle de prosódia (parte do que os usuários percebem como sotaque) e trabalhos recentes específicos de “accented TTS”.

Arquiteturas base relevantes (as que você explicitou) têm propriedades diferentes para adaptação:

Tacotron 2 (sequência para sequência com atenção) é um marco por popularizar um pipeline end-to-end (texto para mel-espectrograma) seguido de vocoder (WaveNet no paper original), e é frequentemente usado como baseline para adaptações por fine-tuning, sobretudo em cenários de dados limitados. citeturn19search0turn19search28

FastSpeech 2 é um modelo não-autoregressivo que incorpora explicitamente variações de fala via condicionamento em duração, pitch (F0) e energia, o que faz dele um candidato natural quando o objetivo é controlar sistematicamente aspectos de prosódia que se misturam à percepção de sotaque. citeturn19search1

Glow-TTS introduz alinhamento monotônico interno (MAS) e modelagem por flows para TTS paralelo, sendo atrativo para robustez em alinhamento e para cenários de adaptação em que instabilidades de atenção (no estilo Tacotron) podem piorar com dados ruidosos ou heterogêneos. citeturn19search7turn19search3

VITS integra acústico e vocoder em um só treinamento end-to-end, usando VAE, flows e adversarial training, e inclui um preditor estocástico de duração, característica útil para modelar a relação “um texto, várias realizações”, fortemente ligada a ritmo e entoação (componentes perceptivos relevantes para sotaque). citeturn19search2turn19search26

Na camada de “adaptação”, a prática mais comum em TTS industrial e acadêmico é condicionar o modelo com representações de locutor (speaker embeddings) e/ou adaptar parâmetros por fine-tuning a partir de um modelo treinado em grande escala. Um exemplo brasileiro importante é o SC-GlowTTS, que combina GlowTTS com um encoder externo de locutor para viabilizar generalização para locutores não vistos (zero-shot multi-speaker), uma formulação diretamente reutilizável para “multi-speaker paraibano” se você conseguir dados de vários falares. citeturn19search27turn28view0

Para controle de estilo e prosódia (essencial porque parte do que chamamos “sotaque” é entoação e ritmo), Global Style Tokens (GST) é uma referência clássica para aprender embeddings de estilo sem rótulos explícitos, possibilitando transferência e controle de variação expressiva. citeturn18search3turn18search11

Nos trabalhos recentes de “accented TTS” e “accent transfer”, a tendência é a **desvinculação explícita** entre sotaque e identidade do locutor. Entre os exemplos:

Accent-VITS propõe decompor o mapeamento texto-para-onda em texto-para-acento e acento-para-onda e usar estruturas hierárquicas (CVAE) para tornar mais estável o disentanglement de timbre e sotaque. citeturn18search0turn18search12

Multi-Scale Accent Modeling trabalha com sotaque em duas escalas, global (nível de enunciado) e local (nível de fonema), supervisionadas por classificadores de sotaque, e usa estratégias de disentanglement (inclusive adversarial com classificador de locutor) para controlar sotaque e voz separadamente. citeturn18search2turn18search1

DART (Disentanglement of Accent and Speaker Representation) usa multi-level VAE e vector quantization para separar representações, visando permitir combinações flexíveis de sotaque e locutor. citeturn18search6

AccentBox discute limites de generalização (sotaques/locutores não vistos) e descreve o espaço de técnicas modernas para TTS com sotaque (front-ends multi-accent, VAE, difusão, representações em nível de fonema e enunciado). citeturn30search1

Em cenário brasileiro, há um histórico recente de criação de recursos e modelos para PB via projetos acadêmico-industriais, incluindo datasets e documentação técnica sobre síntese e ASR. O capítulo “Recursos para o processamento de fala” descreve o contexto de escassez e o surgimento de iniciativas como o projeto TaRSila, incluindo um conjunto de recursos e ênfase em síntese multilocutor expressiva. citeturn20view1turn20view2

Por fim, o “sotaque paraibano” em si é um alvo linguístico com evidências descritivas úteis para especificar o que você quer preservar/produzir. Por exemplo, trabalhos baseados em corpora de João Pessoa apontam variação relevante da fricativa coronal /S/ em coda (alveolar predominante, mas com presença não desprezível de palatalização), e indicam que alguns processos (como palatalização de oclusivas dentais /t, d/) têm taxas relativamente baixas em João Pessoa em comparação a outras variedades do Brasil. citeturn17search0turn17search6turn17search7

## Dados e corpora relevantes

A tabela abaixo separa recursos em três categorias: (A) diretamente ligados à Paraíba (ou com metadados que incluem PB), (B) Nordeste e variação regional útil, (C) recursos grandes de português usados como base para pré-treino ou adaptação. A coluna “adequação para TTS” considera a combinação de fala lida, qualidade acústica, transcrição e permissões práticas de uso (licença).

| Recurso | Cobertura regional | Tipo de fala | Tamanho / escala | Condições de gravação e formato | Licença declarada | Adequação para TTS com sotaque paraibano | Acesso |
|---|---|---|---|---|---|---|---|
| CoLingPB (Corpus Linguístico da Paraíba) | Paraíba (26 municípios; urbano/rural; estratos sociolinguísticos) | Entrevistas (predominantemente espontânea) com transcrição ortográfica + PDF + TRS | 319 entrevistas, ~142 horas | Captura audiovisual; microfone ultracardioide; áudio extraído e reamostrado de 44.1 kHz para 22.05 kHz; não estúdio (ruído variável) | CC BY-NC-ND 3.0 BR (acesso aberto) | Muito forte como referência de sotaque e variação; fraco para TTS “limpo” e crítico em licença (ND) | citeturn11view2turn11view3turn12view0turn12view1 |
| VALPB (Projeto Variação Linguística no Estado da Paraíba) | Paraíba | Entrevistas sociolinguísticas | Site descreve 3 corpora (1993: 60 informantes; 2015: 6; 2018: 36) | Descrito como gravado, transcrito e com armazenagem eletrônica | Não confirmado no site (verificar) | Muito útil para estudos fonético-fonológicos e curadoria de fenômenos; para treino de TTS depende de acesso e licenciamento | citeturn3view0turn17search21 |
| MuPe-Diversidades (subset do CORAA MuPe) | Inclui amostras por estado, explicitando PB entre as origens | Entrevistas de “histórias de vida” (espontânea) com transcrição + segmentação prosódica | Aproxim. 10 min por estado; aprox. 5 min por falante do estado; dados anonimizados (versão 0) e versão 1 sem cortes | Áudios e transcrições; anotação de segmentação prosódica; metadados de origem (estado/cidade, etc.) | CC BY-NC-ND 4.0 | Excelente como referência multiestado (inclui PB) e para avaliação/treino auxiliar; licença ND limita usos derivados e redistribuição | citeturn32view0turn34view0 |
| CORAA ASR (v1.1) | Inclui NURC-Recife e vários corpora acadêmicos; útil para variação e sotaques | Espontânea e preparada (segmentada e validada) | 290.77 h (pt-BR) + pequena porção pt-PT no artigo original | Segmentos áudio-transcrição validados; mistura de condições | CC BY-NC-ND 4.0 | Bom como base de alinhamento, prosódia e sotaques diversos; não é corpus TTS “limpo”; licença ND é limitante | citeturn31search0turn31search1 |
| NURC Digital (portal) | Recife (NURC/Recife) | Materiais do NURC digitalizados | Portal de disponibilização (escala não resumida na página de entrada) | Digitalização seguindo recomendações de arquivamento (IASA/OAIS) | Não inferido aqui (ver no portal e materiais) | Útil como fonte com sotaque recifense (Nordeste) e para estudos; para TTS depende de curadoria | citeturn31search2 |
| TAGARELA | Dialeto explicitado: pt-BR ~91% e pt-PT ~9% | Podcast (espontânea); inclui subset “clean-speech” para TTS | 8,972+ horas total; subset “clean-speech” 2,800 h (TTS); 13,368 speakers | Pipeline padroniza para FLAC 16 kHz mono; diarização e filtragens; transcrições pseudo-rotuladas com controle de qualidade; inclui denoise | CC BY-NC-SA 4.0 | Excelente como pré-treino/robustez e como base de pt-BR “em escala”; sotaque não rotulado por estado; NC limita uso comercial | citeturn23view0turn21view0 |
| CML-TTS (subset português) | Português em audiobooks (derivado do MLS; variante pode ser mista) | Fala lida (audiobook) com pontuação reconstruída | ~69.35 h no subset português (somas por split e gênero) | WAV 24 kHz; segmentação 1–22 s; validação com ASR; mantém splits do MLS | CC BY 4.0 | Boa base para TTS em português com áudio 24 kHz e fala lida; sem rótulo de sotaque regional; útil para pré-treino | citeturn24view0turn26view0 |
| TTS-Portuguese Corpus | PB (um locutor) | Fala lida | ~10h28m; 3,632 arquivos WAV; 48 kHz | Gravado fora de estúdio; uso de supressão de ruído (RNNoise) descrito | CC BY 4.0 | Base clássica de TTS em PB para baselines e fine-tuning; sotaque do locutor não é “paraibano por construção” | citeturn15view0turn14view0 |
| Mozilla Common Voice (pt) | Multipaís/multirregião; potencialmente inclui PB (sem garantia de rotulagem) | Majoritariamente fala lida (e evolução para espontânea em roadmap) | Releases em larga escala; licenciado como CC0 | Crowdsourcing; condições heterogêneas | CC0 (dedicação a domínio público) | Muito útil para pré-treino e diversidade; sem garantia de sotaque paraibano rotulado; qualidade varia | citeturn35search7turn35search2turn35search0 |
| Spoltech (LDC) | Português (descrição não indica recorte de PB por estado nesta fonte) | Frases curtas + respostas a perguntas | ~4 h; 8,080 wav; 657 falantes | 44.1 kHz; gravações não controladas (ruído de ambiente) | Comercial (LDC) | Potencial fonte comercial multi-falante; exige verificação de licença e metadados regionais | citeturn9view0turn10view0 |

### Sugestões práticas para coletar um novo dataset “paraibano” para TTS (protocolo completo)

A coleta nova é, na prática, o caminho mais direto para um TTS paraibano com controle de qualidade e direitos de uso. Abaixo está um protocolo orientado a produzir um corpus que funcione tanto para single-speaker (alta naturalidade) quanto para multi-speaker (variação intra-sotaque), inspirado em princípios sociolinguísticos já usados na seleção do CoLingPB (estratificação por município, urbano/rural, idade e gênero). citeturn11view1turn11view2

**Especificação de objetivo (antes de gravar)**  
Defina explicitamente qual definição operacional de “sotaque paraibano” você quer modelar: por exemplo, “variedade urbana de João Pessoa”, “Agreste/Borborema com Campina Grande como referência”, ou um modelo “Paraíba-estado” que preserve variação microregional. O CoLingPB disponibiliza material em múltiplos municípios e zonas (urbana/rural), o que pode servir como referência qualitativa para esse recorte. citeturn12view1turn11view2

**Seleção de falantes (duas opções compatíveis)**  
1) **Single-speaker premium**: 1 falante principal (voz do produto/modelo), com forte estabilidade vocal, dicção consistente e disponibilidade para 10 a 20 horas de gravação.  
2) **Multi-speaker para robustez**: 8 a 20 falantes, com 1 a 3 horas por falante (comece com 8 falantes × 2h para um primeiro ciclo). Para reduzir viés, estratifique por: microregião, gênero, faixa etária (adolescente/adulto/idoso) e urbano/rural, refletindo a lógica documentada pelo CoLingPB (inclusive faixas etárias e equilíbrio de gênero). citeturn11view1

**Condições e especificação de gravação (para TTS moderno)**  
1) Ambiente: sala silenciosa com absorção (cortinas, tapetes, espuma) e ruído de fundo estável; evitar ventilador e reverberação. O próprio CoLingPB relata dificuldades quando não há isolamento acústico, o que se reflete em ruído e variabilidade. citeturn11view3  
2) Microfone: cardioide/hipercardioide ou headset de qualidade; distância constante (15 a 20 cm) e pop filter.  
3) Captura: 48 kHz, 24-bit, mono PCM (ou 48 kHz/16-bit como mínimo).  
4) Segmentação: gravar “takes” curtos (ideal: 5 a 15 s por sentença) para facilitar alinhamento, controle de erros e regravações.  
5) Metadados: registrar idade (ou faixa), gênero, município de origem, local de criação, escolaridade, e se o falante viveu longos períodos fora da Paraíba.

**Desenho de prompts (textos) para maximizar cobertura de sotaque**  
Monte um conjunto de frases que combine quatro blocos, pois isso reduz risco de o modelo soar “neutro” demais:

1) **Cobertura fonética e alofônica**: frases escolhidas para forçar contextos onde o sotaque difere perceptivelmente. Exemplos de fenômenos mapeáveis em João Pessoa incluem a variação /S/ em coda (alveolar vs palatal) e padrões de palatalização (inclusive baixa taxa em certos estudos), então inclua muitas ocorrências de /s/ em coda medial e final (“pasta”, “casca”, “depois”, “jamais”) e sequências com /ti/ e /di/ controladas (“tia”, “dia”) para capturar escolhas locais. citeturn17search0turn17search6turn17search7  
2) **Prosódia e pragmática**: pares mínimos de modalidade (afirmação vs pergunta; pedido vs pergunta), já que diferenças entoacionais são parte do sotaque percebido. Há trabalho recente descrevendo características melódicas na variedade de João Pessoa em atos de fala (pedido/pergunta), útil como inspiração para prompts. citeturn17search25  
3) **Léxico regional**: inclua um bloco de frases com palavras e construções locais (sem estereótipos ofensivos), incluindo toponímia local e itens culturais, para garantir que o front-end (G2P/lexicon) e o modelo aprendam pronúncias usuais.  
4) **Domínio do produto**: textinhos do tipo que seu TTS vai falar (assistente, notícias, educação), pois prosódia de leitura varia por domínio.

Um desenho inicial eficiente é criar 6 a 10 mil sentenças totais, com alta diversidade lexical e pontuação rica, e distribuir em “lotes” para regravações. Como referência de práticas de dataset para TTS em português, TTS-Portuguese Corpus foi construído com milhares de arquivos de áudio curtos e textos de domínio público, resultando em ~10h28m de fala lida para um locutor. citeturn15view0turn14view0

**Controle de qualidade e regravações**  
1) Faça QA contínuo: taxa de erro de leitura, clipping, ruído.  
2) Regravação direcionada: mantenha lista de frases “difíceis” e recicle com instruções claras.  
3) Normalização textual: padronize números, abreviações, siglas, e marque prosódia via pontuação consistente.

**Consentimento e termos de uso (o ponto crítico)**  
Seu termo deve explicitar: uso para treinamento e avaliação de TTS, permissão para gerar derivados (modelo, embeddings, amostras), política de redistribuição (open/fechado), possibilidade de uso comercial e revogação. Essa clareza evita problemas comuns com licenças ND (NoDerivatives) presentes em vários corpora acadêmicos de fala no Brasil. citeturn12view0turn31search0turn34view0

## Desenhos experimentais de fine-tuning

O objetivo aqui é dar desenhos que você consiga executar de forma incremental, começando por um baseline “adaptado paraibano” e avançando para controle explícito de sotaque e prosódia. Em todos os desenhos abaixo, recomendo manter duas “linhas” paralelas: uma com TTS “limpo” (fala lida gravada por você) e uma com dados espontâneos (Paraíba e Nordeste) como sinal auxiliar (ex.: para treinar embeddings de sotaque, avaliadores, ou prosódia).

### Preparação comum (antes do treino)

**Representação textual**  
1) Grapheme-only vs phoneme-based: para sotaque, uma representação fonética controlada geralmente facilita capturar alofonia e pronúncia. Você pode usar G2P pt-BR e/ou um léxico customizado para itens regionais.  
2) Normalize pontuação: modelos como FastSpeech2 usam pitch/duration explicitamente, mas ainda dependem de pontuação coerente para pausas e entoação. citeturn19search1

**Alinhamento e segmentação**  
Mesmo em modelos que aprendem alinhamento (Glow-TTS/VITS), segmentação consistente (5–15 s) reduz instabilidade, especialmente em dados pequenos. Glow-TTS enfatiza alinhamento monotônico interno (MAS) para robustez. citeturn19search7turn19search3

**Splits recomendados (para evitar falsas conclusões)**  
1) Single-speaker: dividir por sentenças (por exemplo, 90% treino, 5% dev, 5% teste), garantindo que o teste contenha estruturas fonéticas relevantes ao sotaque.  
2) Multi-speaker: dividir por **falante** (out-of-speaker) sempre que o objetivo incluir generalização. Em tarefas de sotaque, há evidência de que leakage de falante pode inflar resultados; use a mesma disciplina aqui. citeturn27view0

### Tabela de experimentos priorizados

Os experimentos abaixo são organizados para um programa de 3 meses: começar com modelos mais fáceis de estabilizar em poucos dados e evoluir para disentanglement sotaque/voz.

| Experimento | Objetivo técnico | Modelo/stack | Dados mínimos recomendados | Estratégia de transferência e controles | Hiperparâmetros iniciais a explorar |
|---|---|---|---|---|---|
| E1 Baseline single-speaker “paraibano” | Gerar uma voz paraibana natural e estável | VITS + vocoder integrado | 6 a 12 h de fala lida do falante alvo (ideal); mínimo viável 2 a 4 h | Começar de checkpoint pt (ou multilingue), fazer fine-tune somente nos módulos acústicos primeiro e depois liberar vocoder; manter taxa de amostragem consistente | LR 1e-4 a 2e-5; batch efetivo 32–128 (via grad accum); warmup curto; early stopping por dev loss e MOS rápido |
| E2 Glow-TTS para estabilidade de alinhamento | Melhorar robustez a frases longas e reduzir falhas de atenção | Glow-TTS + HiFi-GAN | 6 a 12 h (single-speaker) | Pré-treino geral e fine-tuning; usar MAS e validar durações; muito útil se seu texto tiver frases longas | LR 1e-4; clip grad 1.0; batch 16–64; validação frequente de alinhamento |
| E3 FastSpeech2/FastPitch para prosódia controlável | Separar controle de duração/pitch/energia; calibrar sotaque via ritmo/entoação | FastSpeech2 (ou FastPitch em NeMo) + vocoder | 8 a 20 h (melhor); mínimo 3 a 5 h | Treinar com extratores de duração e F0; na inferência, permitir “escala” de pitch/tempo e comparações “sotaque mais/menos marcado” | LR 1e-4; batch 32–128; perdas ponderadas (dur, F0, energy); tuning de variância |
| E4 Multi-speaker “Paraíba” com embeddings | Modelar variação intra-sotaque com múltiplas vozes | SC-GlowTTS ou VITS multi-speaker | 8 falantes × 1–2 h (início); ideal 20 falantes × 2 h | Speaker encoder externo (d-vector) ou embedding aprendida; split por falante; opcionalmente adaptar vocoder por domain | LR 1e-4; congelar encoder de falante no início; regularização para evitar colapso |
| E5 Embedding de sotaque “PB” separado de voz | Controlar sotaque independentemente do timbre (mesma voz com sotaque PB vs neutro) | Multi-Scale Accent Modeling ou DART (ideia/replicação) | Necessita rótulos de sotaque (mínimo: PB vs não-PB) e multi-speaker | Treinar classificador de sotaque e usar adversarial para remover locutor do embedding de sotaque; usar embedding local por fonema para captar alofonia | LR 1e-4; pesos de perdas adversariais; tamanho embedding sotaque 64–256 |
| E6 Accent transfer (sotaque de referência) | Transferir “PB” de uma referência para um locutor alvo | Accent-VITS (ou adaptação conceitual) | Precisa pares/condições multi-acento | Separar texto-para-acento e acento-para-onda; usar referência de sotaque; avaliar fidelidade | Ajuste de KL em CVAE; pesos de perdas de sotaque; estabilidade do reference encoder |

As escolhas de arquitetura são ancoradas em papers e descrições técnicas: VITS (VAE+flow+GAN) com preditor estocástico de duração, Glow-TTS com MAS, FastSpeech2 com modelagem explícita de pitch/duração/energia, e Tacotron2 como baseline autoregressivo. citeturn19search2turn19search7turn19search1turn19search0  
Para sotaque especificamente, Accent-VITS, Multi-Scale Accent Modeling e DART representam linhas atuais de disentanglement e controle. citeturn18search0turn18search2turn18search6

### Augmentations e estratégias de robustez (com cautela)

Aumentação para TTS precisa ser conservadora, porque distorce o “alvo” de prosódia. Recomendações práticas:

1) **Ruído e reverberação**: use apenas se você espera uso em ambiente ruidoso; caso contrário, pode diluir sotaque e clareza.  
2) **Speed perturbation leve (0.95–1.05)**: pode ajudar em robustez de duração, mas altera ritmo; para sotaque (ritmo) isso pode ser confusor.  
3) **Equalização/padronização**: preferível padronizar cadeia de gravação do que aumentar agressivamente.

Quando você quiser usar corpora espontâneos (como CoLingPB, CORAA, MuPe), uma estratégia melhor é treinar componentes auxiliares (classificador/encoder de sotaque, segmentador prosódico, avaliador) do que treinar diretamente um TTS “limpo” em cima de áudio não controlado. Isso se alinha à diferença entre fala lida e espontânea documentada em recursos brasileiros e ao foco do TaRSila em alinhar e validar corpora para múltiplas tarefas. citeturn20view1turn20view2turn11view3

## Avaliação e análise estatística

Uma avaliação confiável para “TTS com sotaque” precisa responder a três perguntas separadas: (1) soa natural? (2) fala o texto certo? (3) soa paraibano?

### Métricas objetivas (automáticas)

| Dimensão | Métrica | O que mede | Observações e riscos |
|---|---|---|---|
| Similaridade espectral | MCD (Mel-Cepstral Distance) | Distância entre coeficientes cepstrais em escala mel | Métrica clássica para comparar espectro médio; não captura plenamente percepção; origem do conceito em Kubichek (1993) citeturn30search2 |
| Pitch/prosódia | F0 RMSE, correlação de F0, erro de duração por fonema | Diferenças de entoação e ritmo | Importante para sotaque, mas depende de extrator de pitch e alinhamento confiável |
| Inteligibilidade | CER/WER via ASR | Erro de transcrição automática do áudio gerado | Útil para checar degradação fonética; TAGARELA reporta CER/WER+MOS em benchmarks de TTS no subset clean-speech citeturn23view0 |
| Robustez de alinhamento | Taxa de falhas (truncamento, repetições), métricas de duração | Instabilidades de alinhamento | Glow-TTS foi proposto em parte para resolver problemas de alinhamento sem aligner externo citeturn19search7turn19search3 |

### Testes perceptivos (humanos)

**MOS (Mean Opinion Score) para naturalidade**  
1) Use MOS com instruções claras e amostras curtas (por exemplo, 5 a 12 segundos) e múltiplos avaliadores por item.  
2) Para escala, crowdMOS é uma referência consolidada para estudar MOS via crowdsourcing com controle estatístico e filtragem de respostas ruidosas. citeturn30search3  
3) Reporte média e intervalo de confiança (bootstrap) e, idealmente, modelo de efeitos mistos (avaliador como efeito aleatório).

**ABX e identificação de sotaque**  
Para sotaque, recomendo dois testes complementares:

1) **ABX “triangular”**: Dado A (referência do sotaque paraibano, fala real), B (fala real de outro sotaque ou fala sintetizada alternativa), X (fala sintetizada), o avaliador escolhe se X parece mais com A ou B. ABX é usado historicamente em avaliação de tarefas relacionadas a acento (e.g., conversão de sotaque) e é apropriado para medir similaridade percebida sem exigir que o avaliador “nomeie” o sotaque. citeturn30search5turn30search13  
2) **Identificação “forçada”**: o avaliador escolhe a opção de sotaque em um conjunto pequeno (por exemplo: “Paraíba”, “Pernambuco”, “São Paulo/neutralizado”, “não sei”). A utilidade aumenta se você treinar avaliadores ou usar avaliadores locais.

**Teste de preferência pareada (A/B)**  
Quando você tiver dois modelos (ex.: VITS vs Glow-TTS), use preferência A/B com randomização de ordens e múltiplos itens. Esse teste costuma ter maior sensibilidade do que MOS em diferenças pequenas.

### Análise estatística e desenho experimental

1) **Separação por falante**: para métricas de sotaque e generalização, reporte resultados em cenários out-of-speaker. Evidências em classificação de sotaque pt-BR mostram que leakage de falante pode invalidar conclusões e que validação deve incluir cenários cross-dataset. citeturn27view0  
2) **Intervalos de confiança**: use bootstrap por sentença (e por avaliador, quando aplicável).  
3) **Significância**: para MOS e preferência pareada, use testes não paramétricos quando a distribuição for claramente não normal, ou modelos mistos.  
4) **Tamanho de amostra humano**: como regra prática, prefira muitos itens curtos e 10+ avaliadores por item em crowd setups, seguindo orientações de estudos de MOS em crowd. citeturn30search3

## Engenharia prática e roadmap

Esta seção é um “como começar amanhã” com foco em reprodutibilidade, checkpoints, ferramentas e um plano de execução de 3 meses.

### Tooling recomendado e checkpoints

Para execução pragmática (fine-tuning e experimentos), três ecossistemas cobrem a maior parte do que você pede:

1) **entity["company","Coqui","tts toolkit company"] TTS**: biblioteca com implementações e documentação de fine-tuning, incluindo modelos como VITS e variantes multi-speaker. A documentação explicitamente mira fine-tuning com poucas horas como cenário típico, mas alerta que qualidade depende de dados e hiperparâmetros. citeturn29search11turn29search23turn19search34  
2) **entity["organization","ESPnet","speech processing toolkit"] / ESPnet-TTS**: toolkit com receitas reprodutíveis e suporte a vários modelos de TTS; existe paper dedicado ao módulo de TTS, enfatizando reprodutibilidade e integração com ASR (útil para avaliação). citeturn29search0turn29search4  
3) **entity["company","NVIDIA","gpu company"] NeMo**: toolkit open source com modelos de TTS como FastPitch (condicionado em contornos de F0) e guias explícitos para finetuning/scripts, além de checkpoints no catálogo NGC. citeturn29search10turn29search3turn29search18turn29search5

Para bases de dados e pré-treino em português, use preferencialmente corpora com: fala lida, taxa de amostragem ≥ 22 kHz, transcrições com pontuação e licença permissiva para derivados. CML-TTS (CC BY 4.0) e TTS-Portuguese Corpus (CC BY 4.0) se encaixam melhor nesse requisito. citeturn24view0turn26view0turn15view0  
Para escala massiva e diversidade (pt-BR majoritário), TAGARELA oferece 2,800 h “clean-speech” para TTS sob CC BY-NC-SA 4.0, com pipeline documentado e padronização para 16 kHz. citeturn23view0

### Fluxo de trabalho recomendado

```mermaid
flowchart TD
  A[Definir recorte do sotaque alvo] --> B[Coletar ou selecionar dados]
  B --> C[Normalizar texto e metadados]
  C --> D[Triagem e QA de audio]
  D --> E[Segmentacao e alinhamento]
  E --> F[Escolher checkpoint base]
  F --> G[Fine-tuning por experimento]
  G --> H[Avaliacao objetiva]
  H --> I[Avaliacao perceptiva]
  I --> J[Analise estatistica e ablations]
  J --> K[Empacotar modelo, logs, seeds, configs]
```

### Passo a passo inicial (primeiras 2 semanas)

1) **Baselines e dados mínimos**  
Escolha um objetivo inicial: “single-speaker paraibano”. Prepare 2 a 4 horas de gravação lida (se você ainda não tem 10h), com texto bem pontuado e segmentação curta.

2) **Repositório e reprodutibilidade**  
Estruture o projeto com:
   1. `data/` (não versionar áudio pesado no Git principal)  
   2. `configs/` (yaml)  
   3. `src/` (pré-processamento, treino, avaliação)  
   4. `runs/` (logs, checkpoints)  
   5. `docs/` (datasheets, decisões)  

3) **Versionamento de dados**  
Use DVC, git-annex ou equivalentes para reproduzir splits e versões. A comunidade brasileira já usa DVC para baixar e organizar corpora em pt-BR em repositórios públicos, o que sugere um padrão prático para replicabilidade e distribuição. citeturn10view0turn16search0

4) **Primeiro fine-tune**  
Aplique E1 (VITS) ou E2 (Glow-TTS) com um checkpoint base e faça 3 execuções com seeds diferentes para medir variância.

5) **Primeira avaliação**  
Gere um set fixo de 200 frases de teste, incluindo frases “de sotaque” (com /s/ em coda, /ti/ e /di/, interrogativas, etc.) e rode: CER/WER via ASR, erros de F0, e um mini MOS interno (5 avaliadores). Use isso para decidir se o gargalo é dado, alinhamento, vocoder ou front-end (G2P/lexicon).

### Plano experimental de 3 meses (milestones e recursos)

Estimativas abaixo assumem 1 GPU de 24 GB ou mais (por exemplo, RTX 4090, A5000/A6000, A100) e um time pequeno (1 pessoa ML full-time + apoio parcial para gravação/QA). Ajuste proporcionalmente.

```mermaid
gantt
  title Plano de 3 meses para TTS com sotaque paraibano
  dateFormat  YYYY-MM-DD
  axisFormat  %d/%m

  section Dados
  Definir recorte do sotaque e prompts          :a1, 2026-04-15, 10d
  Gravar 2 a 4h piloto + QA + regravacoes       :a2, after a1, 14d
  Fechar v0 do dataset (splits e metadados)     :a3, after a2, 7d

  section Baselines
  Fine-tune VITS (E1) e Glow-TTS (E2)           :b1, 2026-05-15, 14d
  Avaliacao objetiva + mini MOS interno         :b2, after b1, 7d

  section Iteracao de qualidade
  Expandir para 8 a 12h single-speaker          :c1, 2026-06-05, 21d
  Fine-tune final + ajuste de front-end         :c2, after c1, 14d
  MOS ampliado + ABX sotaque                    :c3, after c2, 10d

  section Controle e generalizacao
  Piloto multi-speaker (E4) ou embedding sotaque (E5) :d1, 2026-07-01, 14d
  Relatorio final + reproducibilidade + pacote  :d2, after d1, 7d
```

**Milestones mensais (priorizados)**  
Mês 1: dataset piloto com áudio lido e baseline funcionando (E1 ou E2) com qualidade audível e sem falhas graves de alinhamento.  
Mês 2: escala do dataset single-speaker para 8 a 12 horas, ajuste de front-end (pronúncias locais) e primeira rodada séria de MOS + identificação de sotaque.  
Mês 3: iniciar multi-speaker ou embedding de sotaque, construir avaliação comparativa robusta (incluindo ABX), e consolidar pipeline reprodutível.

## Pesquisadores e grupos relevantes

Abaixo está uma lista de grupos e projetos que, segundo fontes primárias, trabalham com processamento de fala, TTS, corpora e/ou variação regional no português, incluindo iniciativas com foco explícito em PB e (quando disponível) material relevante para Nordeste e Paraíba.

| Grupo/projeto | Foco | Evidência em fonte primária (o que fazem) | Links |
|---|---|---|---|
| TaRSila, no âmbito do entity["organization","C4AI","center for ai usp"] da entity["organization","Universidade de São Paulo","sao paulo, sp, br"] | Crescimento de datasets de fala em PB e pesquisa em ASR/TTS multi-speaker | Descreve objetivos explícitos de ASR e síntese multi-speaker; validação de corpora como NURC-Recife, SP2010, ALIP e C-ORAL Brasil; cita publicações e recursos | citeturn28view0turn20view1turn20view2 |
| entity["organization","NILC","nlp lab usp"] (repositórios `nilc-nlp`) | Publicação e manutenção de corpora (CORAA, NURC-SP, MuPe etc.) | CORAA ASR e NURC-SP Audio Corpus disponibilizados publicamente; MuPe-Diversidades inclui amostras por estado, incluindo PB; licenças restritivas (BY-NC-ND) em alguns repos | citeturn31search1turn31search3turn32view0turn34view0 |
| entity["organization","Universidade Federal de Goiás","goiania, go, br"] (CEIA/UFG, conforme descrito em OpenSLR) | Datasets e modelos TTS multilíngues e em português | CML-TTS (OpenSLR SLR146) com subset português e licença CC BY 4.0; TAGARELA com escala de milhares de horas pt-BR e subset para TTS | citeturn24view0turn23view0turn25search13 |
| entity["organization","Universidade Federal da Paraíba","joao pessoa, pb, br"] (CoLingPB/CoLingPB no repositório institucional) | Corpus linguístico do estado, com estratificação sociolinguística | CoLingPB com 319 entrevistas, ~142h, transcritas; documentação de metodologia e processo de gravação; licença CC BY-NC-ND 3.0 BR | citeturn11view2turn11view1turn11view3turn12view0 |
| Projeto VALPB (Paraíba) | Variação linguística no estado; corpora em diferentes períodos | Site descreve corpora (1993, 2015, 2018) e objetivos | citeturn3view0turn17search21 |
| entity["organization","Universidade Federal de Alagoas","maceio, al, br"] (NURC Digital) | Digitalização e disseminação do NURC/Recife | Portal declara disponibilização dos dados do NURC/Recife, digitalizados com recomendações IASA/OAIS | citeturn31search2 |

### Pesquisadores (pontos de entrada)

Em vez de uma lista exaustiva, esta lista privilegia pessoas que aparecem como autores em recursos/datasets do ecossistema acima (TTS/recursos de fala e corpora) e que são bons “pontos de entrada” para colaboração ou leitura ampla:

1) entity["people","Edresson Casanova","speech tts brazil"] (aparece em TTS-Portuguese Corpus, TaRSila e trabalhos relacionados; também em CML-TTS/TAGARELA) citeturn14view0turn20view0turn25search13turn21view0  
2) entity["people","Arnaldo Candido Junior","speech datasets brazil"] (CORAA, TaRSila, CML-TTS e estudos relacionados) citeturn31search0turn28view0turn25search13  
3) entity["people","Sandra Maria Aluísio","nlp usp"] (TaRSila, recursos de fala e pesquisas associadas) citeturn20view0turn14view0turn28view0  
4) entity["people","Frederico Santos de Oliveira","speech datasets tagarela"] (CML-TTS, TAGARELA e ecossistema de datasets) citeturn25search13turn21view0turn23view0  
5) entity["people","Lucas Rafael Stefanel Gris","speech asr brazil"] (TaRSila, datasets e modelos; presença em TAGARELA) citeturn28view0turn21view0  
6) entity["people","Cirineu Cecote Stein","colingpb methodology"] (documentação e itens do CoLingPB no repositório da UFPB) citeturn12view0turn13view0  
7) entity["people","Dermeval da Hora","linguistics joao pessoa"] (linha de pesquisa citada em trabalhos de variação no falar pessoense, baseados no VALPB) citeturn17search3turn17search21  
8) entity["people","Miguel Oliveira Jr.","nurc digital"] (NURC Digital e NURC-Recife, citado como parte do ecossistema CORAA) citeturn31search2turn31search1turn28view0  
9) entity["people","Ariadne Nascimento Matos","accent classification ptbr"] (classificação de sotaques pt-BR e protocolo; útil para avaliação de fidelidade de sotaque) citeturn27view0  
10) entity["people","Julio Cesar Galdino","prosody evaluation review"] (trabalho de revisão sistemática de avaliação de prosódia em síntese; útil para desenho de avaliação) citeturn30search0turn30search8

## Riscos, ética e conformidade

### Licenças e direitos autorais

Para TTS, a questão central não é apenas “posso baixar os áudios?”, mas se você pode **criar e distribuir derivados**, incluindo modelos e amostras, e se pode operar em ambiente comercial.

Vários recursos acadêmicos brasileiros relevantes para variação e sotaques estão sob licenças com cláusula **NoDerivatives (ND)**, como CoLingPB (CC BY-NC-ND 3.0 BR), CORAA ASR (CC BY-NC-ND 4.0) e MuPe-Diversidades (CC BY-NC-ND 4.0). Essas licenças são restritivas e podem conflitar com treinamento, compartilhamento de checkpoints e uso em produtos. citeturn12view0turn31search0turn34view0

TAGARELA é CC BY-NC-SA 4.0: permite derivados, mas restringe uso comercial e exige ShareAlike. Isso pode inviabilizar produto comercial e também “contaminar” redistribuição de modelos derivados, dependendo da interpretação jurídica. citeturn23view0

Mozilla Common Voice é explicitamente disponibilizado como CC0 segundo os termos legais e comunicações oficiais de release, o que reduz fricção de licenciamento, mas não resolve por si só questões de privacidade e uso ético de voz (ver a seguir). citeturn35search7turn35search2turn35search0

### Consentimento, privacidade e risco de reidentificação

Mesmo com licenças permissivas, corpora de fala podem embutir dados pessoais. Em entrevistas (por exemplo, histórias de vida), há risco de vazamento de informações sensíveis. MuPe-Diversidades menciona explicitamente áudio anonimizado em versões e origem de falantes por estado/cidade, o que reforça a necessidade de processos de anonimização e governança. citeturn32view0

O risco aumenta com TTS moderno por permitir clonagem de voz e síntese convincente. Portanto, na coleta própria, obtenha consentimento específico para treinamento de TTS, geração de derivados, e delimite claramente usos proibidos (impersonation, desinformação). Em datasets CC0 (como Common Voice), ainda é recomendável adotar políticas internas de “não reidentificar pessoas” e “não gerar vozes de indivíduos reais sem consentimento explícito”, mesmo que a licença do dataset permita usos amplos. citeturn35search5turn35search7

### Viés e representatividade

Um único locutor “paraibano” pode virar um sotaque “proxy” e cristalizar uma visão estreita (urbano, escolarizado, faixa etária específica). A própria construção socioestratificada do CoLingPB ilustra como a variação intraestado existe e é relevante. citeturn11view1turn11view2  
Se seu objetivo é “Paraíba ampla”, o caminho técnico e ético é multi-speaker com metadados e avaliação por subgrupos.

### Segurança e dual use

Modelos de voz podem ser usados para golpes e deepfakes. A existência de datasets de deepfake em português e a literatura de detecção reforçam que o ecossistema já considera esse risco uma realidade. citeturn25search7  
Mitigações práticas incluem: watermarking (quando aplicável), rate limiting, logs de geração em aplicações e termos de uso rígidos.

## Próximos passos priorizados

A sequência abaixo é deliberadamente “executável” e minimiza risco de você investir 2 meses e descobrir depois que o gargalo era licença, dado ou definição de sotaque.

1) **Decidir o recorte operacional do sotaque paraibano** (1 dia). Ex.: “João Pessoa urbano” vs “Paraíba multi-mesorregião”. Use CoLingPB e estudos do falar pessoense para ancorar o recorte. citeturn11view2turn17search0turn17search7  
2) **Definir política de licenciamento e distribuição do modelo** (2 a 4 dias). Se houver intenção comercial, evite treinar em CC BY-NC ou qualquer ND. citeturn23view0turn34view0turn35search7  
3) **Coletar dataset piloto próprio (2 a 4 horas) com termo de consentimento adequado** (2 semanas).  
4) **Rodar dois baselines comparáveis (VITS e Glow-TTS) com logs reprodutíveis** (2 semanas). citeturn19search2turn19search7turn29search23  
5) **Construir um kit de avaliação de sotaque**: 200 frases fixas + 2 testes perceptivos (MOS e ABX) + um classificador de sotaque (pode começar com um modelo treinado em datasets anotados/protocolos existentes). citeturn27view0turn30search3turn30search5  
6) **Escalar gravação para 8 a 12 horas single-speaker** e repetir avaliação; só então partir para multi-speaker/controle explícito de sotaque.  
7) **Se o objetivo final exigir “sotaque-controlável”** (mesmo locutor com sotaque PB vs outro), avance para E5/E6 com embeddings de sotaque e treinamento adversarial/variacional. citeturn18search2turn18search6turn18search0