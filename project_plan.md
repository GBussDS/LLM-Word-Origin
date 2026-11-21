# Descoberta de Origens Etimológicas de Palavras Portuguesas via Deep Learning

## Visão Geral

Projeto para descobrir a provável origem etimológica de palavras do português brasileiro cuja etimologia é desconhecida, combinando **similaridade fonética** e **similaridade semântica** (via embeddings de LLMs multilíngues).

### Pipeline em Alto Nível

```mermaid
graph LR
    A["Dataset PT\n(palavras sem origem)"] --> C["Comparação\nFonética"]
    B["Dataset Estrangeiro\n(palavras + língua)"] --> C
    C --> D["Top 10\ncandidatas por fonética"]
    D --> E["Comparação Semântica\n(Embeddings LLM)"]
    E --> F["Dataset Final\n(palavra PT + match estrangeiro\n+ norma + fonéticas)"]
```

---

## Fontes de Dados Confirmadas

### Fonte Principal: Kaikki.org (Wiktextract)

> [!TIP]
> O projeto **Kaikki.org** disponibiliza dumps do Wiktionary já processados em formato **JSONL** pela ferramenta Wiktextract. Os dados são gratuitos, estruturados, e separados em campos específicos para **etimologia**, **significados** e **pronúncia IPA**.
> Download: [kaikki.org/dictionary/rawdata.html](https://kaikki.org/dictionary/rawdata.html)

**Para o Dataset 1 (Palavras PT sem origem conhecida):**
- Baixar o arquivo JSONL do dicionário de Português
- Ler linha a linha, filtrar registros com termos como `"desconhecida"`, `"obscura"`, `"incerta"` na chave de etimologia
- Mapear as chaves: `word` (palavra) e `sounds` → IPA (fonética)
- Exportar para CSV: `palavra, fonetica_ipa, definicao`

**Para o Dataset 2 (Línguas estrangeiras):**
- Baixar o dump **global** (todos os idiomas)
- Filtrar pela chave `language` usando o escopo de línguas relevantes (Yorubá, Kimbundu, Espanhol, Francês, etc.)
- Extrair: `word`, `sounds` → IPA, `language`
- Exportar para CSV: `palavra, fonetica_ipa, lingua_origem`

> [!NOTE]
> O Dicionário Houaiss **não** possui dataset digital aberto. A API comercial (houaiss.online) serve para consultas pontuais, não extração em massa. O Wiktionary via Kaikki é a via mais adequada e legal.

### Ferramentas Fonéticas Complementares

| Ferramenta | Uso no Projeto |
|---|---|
| **Kaikki/Wiktextract** (JSONL) | Fonte primária de IPA — já incluso nos dumps |
| **Epitran** (biblioteca Python) | Fallback: converte grafema→fonema (~80 línguas) para palavras sem IPA no dump |
| **PanPhon** (biblioteca Python) | Cálculo de distância fonética entre transcrições IPA |

---

## Modelos de Embeddings Confirmados

A pesquisa confirmou que as línguas Bantu mais relevantes **estão cobertas** por modelos existentes.

### Modelos Encoder (Extração de Embeddings) — Uso Principal

| Modelo | Tipo | Cobertura Relevante | Uso no Projeto |
|--------|------|---------------------|----------------|
| **XLM-RoBERTa (large)** | Encoder | PT, ES, FR, IT, DE, NL, EN, AR, Latim, Yorubá | Línguas europeias + Yorubá |
| **AfroXLMR (`Davlan/afro-xlmr-large`)** | Encoder | Kimbundu (kmb), Kikongo, Yorubá, Swahili, Shona, Zulu + 11 outras africanas | Línguas africanas principais |
| **Serengeti (`UBC-NLP/serengeti`)** | Encoder | **517 línguas africanas** — confirmado: Kimbundu, Umbundu, Chokwe | Línguas Bantu de baixo recurso |

### Modelos Alternativos (Geração / Alinhamento Cross-Lingual)

| Modelo | Tipo | Cobertura | Possível Uso |
|--------|------|-----------|-------------|
| **Aya 23 / Aya 101** (Cohere) | Generativo multilíngue | PT + diversas africanas | Geração de definições, validação cruzada |
| **Glot500** | Encoder (500+ línguas) | PT + Kimbundu + baixo recurso | Alternativa ao Serengeti para embeddings |
| **NLLB / SeamlessM4T** (Meta) | Tradução | Kimbundu ↔ PT alinhados no mesmo espaço vetorial | Embeddings "by proxy" via alinhamento de tradução |

> [!IMPORTANT]
> **Estratégia multi-modelo confirmada:** Usaremos o modelo mais adequado conforme a família linguística da palavra candidata:
> - **Europeias** → `xlm-roberta-large`
> - **Africanas (Yorubá, Hausa, etc.)** → `Davlan/afro-xlmr-large`
> - **Bantu (Kimbundu, Umbundu, Kikongo, etc.)** → `UBC-NLP/serengeti`
> - **Fallback/validação** → `Glot500` ou `NLLB` (embeddings via encoder de tradução)

---

## Línguas-Alvo para o Dataset Estrangeiro

Baseado na formação histórica do Brasil, as línguas que devem compor o dataset estrangeiro são:

### Matriz Europeia
| Língua | Influência | Modelo para Embeddings | Cobertura |
|--------|-----------|------------------------|----------|
| Latim | Base do português, muitas palavras "sem origem" podem ser latim vulgar | `xlm-roberta-large` | ✅ Boa |
| Espanhol | Fronteira e colonização | `xlm-roberta-large` | ✅ Excelente |
| Árabe | Via português medieval | `xlm-roberta-large` | ✅ Boa |
| Francês | Influência cultural séc. XIX | `xlm-roberta-large` | ✅ Excelente |
| Holandês | Invasão holandesa (Nordeste) | `xlm-roberta-large` | ✅ Boa |
| Italiano | Imigração séc. XIX-XX | `xlm-roberta-large` | ✅ Excelente |
| Alemão | Imigração Sul do Brasil | `xlm-roberta-large` | ✅ Excelente |
| Inglês | Influência moderna | `xlm-roberta-large` | ✅ Excelente |

### Matriz Africana
| Língua | Influência | Modelo para Embeddings | Cobertura |
|--------|-----------|------------------------|----------|
| **Yorubá** | Candomblé, culinária, cultura (Bahia) | `AfroXLMR` | ✅ Confirmada |
| **Kimbundu** | Maior influência Bantu no PT-BR | `AfroXLMR` / `Serengeti` | ✅ Confirmada |
| **Umbundu** | Influência Bantu (Angola) | `Serengeti` | ✅ Confirmada |
| **Kikongo** | Influência Bantu | `AfroXLMR` / `Serengeti` | ✅ Confirmada |
| **Chokwe** | Influência Bantu | `Serengeti` | ✅ Confirmada |
| **Fon/Ewe** | Influência cultural (religiosa) | `AfroXLMR` (se coberto) / `Serengeti` | ⚠️ Verificar |

> [!NOTE]
> **Tupi e Guarani** foram **excluídos** deste escopo por falta de cobertura em LLMs. Podem ser adicionados em uma fase futura do projeto.

---

## Proposta de Arquitetura Técnica

### Fase 1: Coleta e Preparação de Dados (Kaikki.org JSONL)

#### [NEW] [data_collection.py](file:///c:/Users/guibu/OneDrive%20-%20Fundacao%20Getulio%20Vargas%20-%20FGV/8o%20PERIODO/Deep%20Learning/src/data_collection.py)
- Baixar dump JSONL do Português de [kaikki.org/dictionary/rawdata.html](https://kaikki.org/dictionary/rawdata.html)
- Ler arquivo JSONL linha por linha com `json.loads()`
- Filtrar registros onde o campo de etimologia contém: `"desconhecida"`, `"incerta"`, `"obscura"`, `"origem desconhecida"`, `"etimologia obscura"`
- Extrair: `word` → palavra, `sounds` → IPA, `senses` → definição
- Usar **Epitran** como fallback para gerar IPA quando o campo `sounds` estiver vazio
- Salvar como CSV: `palavra, fonetica_ipa, definicao`

```python
# Exemplo de processamento do JSONL do Kaikki
import json

FILTER_TERMS = ["desconhecida", "obscura", "incerta", "origem incerta", "etimologia desconhecida"]

def extract_unknown_origin_words(jsonl_path: str) -> list[dict]:
    results = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            entry = json.loads(line)
            etymology = entry.get('etymology_text', '')
            if any(term in etymology.lower() for term in FILTER_TERMS):
                ipa = ''
                sounds = entry.get('sounds', [])
                for s in sounds:
                    if 'ipa' in s:
                        ipa = s['ipa']
                        break
                results.append({
                    'palavra': entry.get('word', ''),
                    'fonetica_ipa': ipa,
                    'definicao': '; '.join(
                        g.get('glosses', [''])[0]
                        for s in entry.get('senses', [])
                        for g in [s]
                    )
                })
    return results
```

#### [NEW] [foreign_dataset_builder.py](file:///c:/Users/guibu/OneDrive%20-%20Fundacao%20Getulio%20Vargas%20-%20FGV/8o%20PERIODO/Deep%20Learning/src/foreign_dataset_builder.py)
- Baixar dump **global** (todos os idiomas) do Kaikki.org
- Filtrar pela chave `language` usando o escopo predefinido de línguas-alvo
- Extrair: `word` → palavra, `sounds` → IPA, `language` → língua de origem
- Usar **Epitran** como fallback para gerar IPA quando não disponível no dump
- Salvar como CSV: `palavra, fonetica_ipa, lingua_origem`

```python
# Línguas-alvo para filtro no dump global
TARGET_LANGUAGES = {
    # Europeias
    'Latin', 'Spanish', 'Arabic', 'French', 'Dutch', 'Italian', 'German', 'English',
    # Africanas
    'Yoruba', 'Kimbundu', 'Umbundu', 'Kikongo', 'Chokwe', 'Fon', 'Ewe',
}
```

---

### Fase 2: Comparação Fonética

#### [NEW] [phonetic_comparison.py](file:///c:/Users/guibu/OneDrive%20-%20Fundacao%20Getulio%20Vargas%20-%20FGV/8o%20PERIODO/Deep%20Learning/phonetic_comparison.py)

**Algoritmo proposto para similaridade fonética:**

```python
# Abordagem 1: Distância de Levenshtein sobre fonemas IPA
# Simples, mas não captura similaridade entre fonemas parecidos

# Abordagem 2 (RECOMENDADA): PanPhon Feature Distance
# Usa vetores de features fonéticas (26 dimensões) para cada fonema
# A distância entre fonemas é calculada no espaço de features
# Muito mais linguisticamente informada

import panphon
ft = panphon.FeatureTable()

def phonetic_similarity(ipa_word1: str, ipa_word2: str) -> float:
    """
    Calcula similaridade fonética usando distância de features PanPhon.
    Menor valor = mais similar.
    """
    return ft.feature_edit_distance(ipa_word1, ipa_word2)
```

**Pipeline:**
1. Para cada palavra PT sem origem → calcular `feature_edit_distance` contra todas as palavras estrangeiras
2. Selecionar Top-10 candidatas com menor distância
3. Salvar ranking intermediário

> [!TIP]
> A biblioteca **PanPhon** é ideal aqui porque ela não trata fonemas como caracteres discretos — ela decompõe cada fonema em 26 features articulatórias (vozeamento, ponto de articulação, etc.), resultando numa comparação muito mais linguisticamente sofisticada que Levenshtein simples.

---

### Fase 3: Comparação Semântica via Embeddings

#### [NEW] [semantic_comparison.py](file:///c:/Users/guibu/OneDrive%20-%20Fundacao%20Getulio%20Vargas%20-%20FGV/8o%20PERIODO/Deep%20Learning/semantic_comparison.py)

**Estratégia de Embeddings (Multi-Modelo Confirmada):**

```python
from transformers import AutoModel, AutoTokenizer
import torch

# Estratégia multi-modelo: cada família linguística usa o modelo com melhor cobertura
MODELS = {
    "european": "xlm-roberta-large",        # PT, ES, FR, IT, DE, NL, EN, AR, Latim
    "african_main": "Davlan/afro-xlmr-large", # Yorubá, Kimbundu (kmb), Kikongo, etc.
    "african_bantu": "UBC-NLP/serengeti",    # Kimbundu, Umbundu, Chokwe (517 línguas)
}

# Mapeamento língua → modelo
LANGUAGE_TO_MODEL = {
    'Latin': 'european', 'Spanish': 'european', 'Arabic': 'european',
    'French': 'european', 'Dutch': 'european', 'Italian': 'european',
    'German': 'european', 'English': 'european',
    'Yoruba': 'african_main', 'Kimbundu': 'african_main',
    'Kikongo': 'african_main',
    'Umbundu': 'african_bantu', 'Chokwe': 'african_bantu',
    'Fon': 'african_bantu', 'Ewe': 'african_bantu',
}

def get_word_embedding(word: str, model, tokenizer) -> torch.Tensor:
    """
    Extrai embedding de uma palavra.
    Estratégia: usar a média dos embeddings dos sub-tokens
    da última camada hidden do encoder.
    """
    inputs = tokenizer(word, return_tensors="pt", add_special_tokens=True)
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Média dos hidden states (excluindo [CLS] e [SEP])
    hidden_states = outputs.last_hidden_state[0, 1:-1, :]
    word_embedding = hidden_states.mean(dim=0)
    return word_embedding

def semantic_similarity(emb1: torch.Tensor, emb2: torch.Tensor) -> float:
    """
    Similaridade cosseno entre dois embeddings.
    Valor entre -1 e 1. Maior = mais similar.
    """
    return torch.nn.functional.cosine_similarity(
        emb1.unsqueeze(0), emb2.unsqueeze(0)
    ).item()
```

> [!TIP]
> **Decisão confirmada: Similaridade Cosseno.** Mede a direção dos vetores (= significado), ignorando magnitude (= frequência). É o padrão em NLP para comparação semântica.

**Pipeline:**
1. Para cada palavra PT → pegar suas Top-10 candidatas fonéticas
2. Obter embedding da palavra PT e de cada candidata (usando o modelo adequado à língua)
3. Calcular similaridade cosseno entre a palavra PT e cada candidata
4. Selecionar a candidata com maior similaridade semântica (score combinado disponível mas desativado por padrão)
5. Registrar no dataset final

---

### Fase 4: Montagem do Dataset Final

#### [NEW] [build_final_dataset.py](file:///c:/Users/guibu/OneDrive%20-%20Fundacao%20Getulio%20Vargas%20-%20FGV/8o%20PERIODO/Deep%20Learning/build_final_dataset.py)

**Colunas do dataset final:**

| Coluna | Descrição |
|--------|-----------|
| `palavra_pt` | Palavra em português brasileiro |
| `fonetica_pt` | Transcrição IPA da palavra PT |
| `definicao_pt` | Definição/significado da palavra PT |
| `palavra_estrangeira` | Melhor match estrangeiro |
| `fonetica_estrangeira` | Transcrição IPA da palavra estrangeira |
| `lingua_origem` | Língua de origem da palavra estrangeira |
| `distancia_fonetica` | Distância fonética (PanPhon) |
| `similaridade_semantica` | Similaridade cosseno dos embeddings |
| `score_combinado` | *(desativado por padrão)* Score ponderado: `α * fon + β * sem` — pode ser ativado via flag |
| `top10_candidatas` | JSON com as 10 candidatas fonéticas e seus scores |

---

### Fase 5: Análise e Visualização

#### [NEW] [analysis.py](file:///c:/Users/guibu/OneDrive%20-%20Fundacao%20Getulio%20Vargas%20-%20FGV/8o%20PERIODO/Deep%20Learning/analysis.py)
- Distribuição de origens encontradas (pie chart por língua)
- Scatter plot: distância fonética vs. similaridade semântica
- Análise de clusters por campo semântico (comida, religião, fauna, etc.)
- Exportação para Excel/CSV final

---

## Estrutura do Projeto

```
Deep Learning/
├── README.md
├── requirements.txt
├── config.py                    # Configurações (paths, modelos, hiperparâmetros)
├── data/
│   ├── raw/                     # Dados brutos baixados
│   ├── processed/               # Dados limpos e processados
│   └── final/                   # Dataset final
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_phonetic_analysis.ipynb
│   ├── 03_embedding_analysis.ipynb
│   └── 04_results_visualization.ipynb
├── src/
│   ├── data_collection.py       # Coleta de dados
│   ├── foreign_dataset_builder.py
│   ├── phonetic_comparison.py   # Comparação fonética
│   ├── semantic_comparison.py   # Comparação semântica (embeddings)
│   ├── build_final_dataset.py   # Pipeline completo
│   └── analysis.py              # Análise e visualização
└── models/                      # Cache de modelos baixados
```

---

## Dependências Principais

```txt
# Core
torch>=2.0
transformers>=4.30

# Fonética
epitran>=1.24          # Grafema → IPA (fallback quando Kaikki não tem IPA)
panphon>=0.20          # Distância fonética por features articulatórias

# Dados
pandas>=2.0
requests               # Download dos dumps Kaikki.org

# Visualização
matplotlib>=3.7
seaborn>=0.12
plotly>=5.15

# Utilitários
tqdm                   # Barras de progresso
numpy>=1.24
```

> [!NOTE]
> Não precisamos de `lxml` ou `beautifulsoup4` — os dumps do Kaikki.org já vêm em JSONL processado, bastando `json.loads()` nativo do Python.

> [!WARNING]
> **Hardware: GTX 1650 (4GB VRAM)**
> A VRAM é limitada para modelos `large` (~560M params, ~2.2GB em FP16). Estratégia:
> - Usar versões **`base`** dos modelos por padrão (~280M params, ~1.1GB em FP16) ✅
> - Processar **um modelo por vez** (nunca dois na VRAM simultaneamente)
> - Opcionalmente usar `large` com `torch.float16` e batch size 1 se a qualidade `base` não for suficiente
> - Pre-computar e cachear todos os embeddings em disco (`.pt` files) para não precisar recarregar modelos

---

## Verificação e Validação

### Validação Manual
- Selecionar ~50 palavras PT-BR de origem **conhecida** (ex: "samba" ← Kimbundu, "acarajé" ← Yorubá, "moleque" ← Kimbundu)
- Rodar o pipeline completo nessas palavras
- Verificar se o sistema identifica corretamente a língua de origem
- Calcular **precision** e **recall** nesse subset de validação

### Métricas
- **Accuracy@1**: % de palavras onde a Top-1 candidata é a origem correta
- **Accuracy@5**: % de palavras onde a origem correta está no Top-5
- **Accuracy@10**: % de palavras onde a origem correta está no Top-10

### Testes Automatizados
```bash
python -m pytest tests/ -v
python src/build_final_dataset.py --validate-only  # Roda só no subset de validação
```

---

## Cronograma Sugerido

| Semana | Fase | Entregável |
|--------|------|-----------|
| 1 | Setup + Download | Ambiente configurado, dumps Kaikki.org baixados |
| 2 | Dataset PT | Script `data_collection.py` pronto, CSV de palavras sem origem |
| 3 | Dataset Estrangeiro | Script `foreign_dataset_builder.py` pronto, CSV multilíngue |
| 4 | Comparação Fonética | `phonetic_comparison.py` — Top-10 candidatas para cada palavra |
| 5-6 | Comparação Semântica | `semantic_comparison.py` — Pipeline multi-modelo funcionando |
| 7 | Integração + Validação | Dataset final + métricas no subset de validação (~50 palavras conhecidas) |
| 8 | Análise + Relatório | Visualizações, relatório final, apresentação |

---

## Decisões Finalizadas

| # | Decisão | Resolução |
|---|---------|----------|
| 1 | **Tupi** | ❌ Excluído do escopo atual. Pode ser adicionado em fase futura. |
| 2 | **Métrica semântica** | ✅ **Similaridade cosseno** confirmada. |
| 3 | **Score combinado** | ⏸️ Implementado mas **desativado por padrão** (`USE_COMBINED_SCORE = False`). Ranking usa apenas similaridade semântica; fonética serve para filtrar Top-10. Flag disponível para ativar e calibrar α/β. |
| 4 | **Hardware** | 🖥️ **GTX 1650 (4GB VRAM)** — modelos `base` por padrão, `large` opcional com FP16 + batch 1. |
