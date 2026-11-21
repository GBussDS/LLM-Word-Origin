# Descoberta de Origens Etimológicas via Deep Learning

Projeto para descobrir a provável origem etimológica de palavras do português brasileiro cuja etimologia é desconhecida, combinando **similaridade fonética** (PanPhon) e **similaridade semântica** (embeddings de LLMs multilíngues).

## Pipeline

```
Palavras PT (origem desconhecida)
        │
        ├── Kaikki.org JSONL → filtro por etimologia "desconhecida/obscura/incerta"
        │
        ▼
Comparação Fonética (PanPhon)
        │
        ├── Top-10 candidatas por feature edit distance (26 dim articulatórias)
        │
        ▼
Comparação Semântica (Embeddings)
        │
        ├── Re-ranking por cosine similarity usando modelo adequado à língua:
        │   ├── Europeias → xlm-roberta-base
        │   ├── Africanas → Davlan/afro-xlmr-base
        │   └── Bantu    → UBC-NLP/serengeti
        │
        ▼
Dataset Final (CSV / XLSX)
```

## Estrutura

```
├── config.py                    # Configurações centrais
├── requirements.txt             # Dependências
├── src/
│   ├── data_collection.py       # Fase 1a: palavras PT sem origem
│   ├── foreign_dataset_builder.py # Fase 1b: dataset estrangeiro
│   ├── phonetic_comparison.py   # Fase 2: PanPhon
│   ├── semantic_comparison.py   # Fase 3: embeddings multilíngues
│   ├── build_final_dataset.py   # Fase 4: pipeline completo
│   └── analysis.py              # Fase 5: visualizações
├── data/
│   ├── raw/                     # Dumps JSONL
│   ├── processed/               # CSVs intermediários
│   └── final/                   # Dataset final + gráficos
├── models/                      # Cache de modelos HuggingFace
└── tests/                       # Testes
```

## Setup

```bash
# Instalar dependências
pip install -r requirements.txt

# (Opcional) Criar ambiente virtual
py -m venv .venv
.venv\Scripts\activate  # Windows
```

## Aquisição dos Dados

Os diretórios `data/` (dumps brutos do Kaikki.org, CSVs intermediários, cache de embeddings `.pt` e resultados finais) e `models/` (cache dos modelos HuggingFace) contêm arquivos grandes e/ou gerados automaticamente e não precisam ser versionados no Git.

Caso eles não estejam presentes ao clonar o repositório, todos os dados e modelos são obtidos automaticamente ao executar o pipeline:

1. **Via pipeline completo (recomendado):**
   ```bash
   py -m src.build_final_dataset
   ```
   Na primeira execução, o script:
   - Baixa o dump JSONL de Português do [Kaikki.org](https://kaikki.org/dictionary/Portuguese/) para `data/raw/kaikki_portuguese.jsonl` e gera `data/processed/pt_unknown_origin.csv`.
   - Baixa os dumps das línguas estrangeiras configuradas em `config.py` (`TARGET_LANGUAGES`) usando a estratégia `per-language` (mais leve) para `data/raw/kaikki_<lingua>.jsonl` e gera `data/processed/foreign_words.csv`.
   - Baixa automaticamente os modelos do HuggingFace (`xlm-roberta-base`, `Davlan/afro-xlmr-base`, `UBC-NLP/serengeti`) para `models/` durante a Fase 3.

2. **Apenas a coleta e preparação dos dados (Fases 1a e 1b):**
   ```bash
   # 1a. Baixar e extrair palavras PT de origem desconhecida
   py -m src.data_collection

   # 1b. Baixar e extrair palavras estrangeiras (por língua — recomendado)
   py -m src.foreign_dataset_builder --strategy per-language

   # Alternativa 1b: baixar o dump global completo (~10+ GB)
   py -m src.foreign_dataset_builder --strategy global-dump
   ```

> **Nota:** Se os arquivos já existirem em `data/raw/` ou `data/processed/`, use `--skip-download` para evitar baixar novamente.

## Uso

### Pipeline completo (ponta a ponta)

```bash
py -m src.build_final_dataset
```

### Fase por fase

```bash
# 1a. Baixar e processar palavras PT
py -m src.data_collection

# 1b. Baixar e processar palavras estrangeiras
py -m src.foreign_dataset_builder --strategy per-language

# 2. Comparação fonética
$env:PYTHONUTF8 = "1"
py -m src.phonetic_comparison

# 3. Comparação semântica
py -m src.semantic_comparison

# 4. Montar dataset final (sem re-executar fases anteriores)
py -m src.build_final_dataset --skip-download --skip-phonetic --skip-semantic

# 5. Análise e visualizações
py -m src.analysis
```

### Flags úteis

| Flag | Descrição |
|------|-----------|
| `--skip-download` | Usa dados locais (não baixa do Kaikki.org) |
| `--skip-phonetic` | Usa resultados fonéticos salvos |
| `--skip-semantic` | Usa resultados semânticos salvos |
| `--validate-only` | Roda apenas no subset de validação (~20 palavras com origem conhecida) |
| `--no-epitran` | Não usa Epitran como fallback de IPA |
| `--top-k N` | Número de candidatas fonéticas (padrão: 10) |

## Hardware

Testado com **GTX 1650 (4GB VRAM)**:
- Modelos `base` por padrão (~280M params, ~1.1GB FP16)
- Um modelo por vez na VRAM
- Embeddings cacheados em disco (`.pt`)

Para usar modelos `large`, edite `config.py`:
```python
USE_LARGE_MODELS = True
```

## Línguas Cobertas

### Europeias
Latim, Espanhol, Árabe, Francês, Holandês, Italiano, Alemão, Inglês

### Africanas
Yorubá, Kimbundu, Umbundu, Kikongo, Chokwe, Fon, Ewe

## Licença

Projeto acadêmico — FGV, 8º Período, Deep Learning.
