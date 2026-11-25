# Descoberta de Origens Etimológicas do Português via Deep Learning

Pipeline multimodal de **Descoberta de Origens Etimológicas** para palavras do português classificadas como de origem desconhecida/obscura no Wiktionary/Kaikki.org, combinando recuperação estratificada multi-visão (articulatória via **PanPhon**, classes de **Dolgopolsky**, esqueleto consonantal e distância ortográfica/stem), codificação semântica contrastiva sobre glosas em inglês com **`intfloat/multilingual-e5-base`** e um **Reranker Neural Cross-Modal em PyTorch** com calibração de confiança.

> Registro cronológico detalhado de diagnósticos, correções, experimentos iterativos e resultados em [`LOG_ACOES.md`](LOG_ACOES.md).

---

## Arquitetura do Pipeline (3 Estágios)

```
  Palavra em Português + IPA + Glosa (EN)
                    │
                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Estágio 1: Recuperação Fonético-Ortográfica Estratificada            │
│   1a. Filtro grosso multi-visão (220/língua, 11 línguas ativas):     │
│       Dolgopolsky + remoção de 'al-' árabe + esqueleto consonantal   │
│       + Levenshtein de radical (stem) + distância IPA                │
│   1b. Scoring articulatório fino via PanPhon (26 features) ->        │
│       Top-25 por língua (até 275 candidatas/consulta; oracle 74,4%)  │
└──────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Estágio 2: Codificação Semântica Contrastiva sobre Glosas            │
│   Modelo único: intfloat/multilingual-e5-base (768-dim, L2-norm)     │
│   • Elimina anisotropia (cos aleatório XLM-R 0,991 -> E5 0,822)      │
│   • Remove viés cross-modelo (XLM-R vs AfroXLMR Δ≈+0,09)             │
│   • Habilita línguas sem pré-treino em LLMs (ex.: Tupi Antigo)       │
│   • Cache com hash SHA-1 (imune a colisões NTFS case-insensitive)    │
└──────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Estágio 3: Reranker Neural PyTorch + Calibração de Confiança         │
│   • 22 features escalares (sem ID de língua, evitando viés prévio)   │
│   • Gargalo residual low-rank (1536 -> 16, dropout 0.45, alpha_gate) │
│   • Ensemble de 3 seeds (42, 123, 777) + Temperature Scaling (T=1.1) │
│   • Calibrador logístico 5D -> Alta (>=0,376) / Média / Baixa (<0,296)│
└──────────────────────────────────────────────────────────────────────┘
```

### Por que usar um Reranker Neural e `multilingual-e5-base` sobre glosas?
1. **Reranker Neural Cross-Modal (`EtymologyRerankerNet`)**: Um score linear fixo (`α·sem - β·fon`) não captura interações não-lineares entre alinhamento consonantal, prefixo articulatório, classe gramatical (`pos_match`), imputação para escritas não latinas (ex.: árabe) e competição entre candidatas da mesma consulta. O reranker aprende uma distribuição sobre as candidatas via perda listwise (`CrossEntropy`), utilizando um ramo escalar de 22 features e uma projeção residual low-rank (`1536 -> 16`, controlada por `alpha_gate`) dos embeddings E5. Nenhuma feature explícita de idioma é passada ao modelo, garantindo julgamento por evidência linguística e não por frequência de classe.
2. **Anisotropia e Tupi Antigo via E5 em Glosas**: Medições diretas mostraram que embeddings brutos de `xlm-roberta-base` em palavras isoladas colapsam em um cone estreito (similaridade cosseno média entre pares aleatórios = `0,9914`) e operam em escala diferente do `afro-xlmr-base` (`0,9016`). Codificando as glosas/definições em inglês do Wiktionary com `intfloat/multilingual-e5-base` (modelo único contrastivo), o espaço torna-se bem calibrado (`similaridade_definicao` média `0,823`, distribuição em sino `0,71–0,95`) e dispensa pré-treino específico para línguas sub-representadas como o **Tupi Antigo**.

---

## Inventário de Línguas e Volumes de Dados

| Língua | Família | Lemas Limpos (`foreign_words.csv`) | Com IPA Válido | Status no Pipeline |
| :--- | :--- | :---: | :---: | :--- |
| `English` | Germanic | 534.953 | 73.516 | Ativa (100% com glosa EN) |
| `Italian` | Romance | 134.191 | 48.333 | Ativa (100% com glosa EN) |
| `Spanish` | Romance | 87.885 | 61.056 | Ativa (100% com glosa EN) |
| `German` | Germanic | 83.433 | 52.333 | Ativa (100% com glosa EN) |
| `French` | Romance | 67.691 | 49.076 | Ativa (100% com glosa EN) |
| `Dutch` | Germanic | 53.845 | 37.617 | Ativa (100% com glosa EN) |
| `Latin` | Romance / Origem | 41.112 | 28.242 | Ativa (100% com glosa EN) |
| `Arabic` | Semitic | 17.930 | 12.659 | Ativa (imputação não-latina) |
| `Yoruba` | Niger-Congo | 3.471 | 3.229 | Ativa |
| `Old Tupi` | Indigenous (Tupi) | 1.077 | 1.077 | Ativa (G2P determinístico + E5) |
| `Ewe` | Niger-Congo | 422 | 203 | Ativa |
| **Total Base Estrangeira** | **11 línguas ativas** | **1.026.018** | **367.341** | Limpeza estrita de flexões/glossários |

> **Nota sobre línguas Bantu/Gbe adicionais**: Tentativas automatizadas de download para *Kimbundu*, *Umbundu*, *Kikongo/Kongo*, *Chokwe* e *Fon* retornaram HTTP 404 na API de dumps do Kaikki.org (ausência de dump dedicado por língua). A lista `TARGET_LANGUAGES` em [`config.py`](config.py) mantém suporte extensível caso novas fontes lexicográficas sejam adicionadas.

- **Corpus de Consulta (`data/processed/pt_unknown_clean.csv`)**: **600** lemas do português de origem obscura/desconhecida (`595` com IPA Kaikki + `5` via G2P determinístico, `100%` com definição em inglês). O arquivo manual original foi preservado em `data/processed/pt_unknown_origin_manual_backup.csv`.
- **Benchmark Estratificado (`benchmark_known_origin.csv`)**: **616** palavras com étimo documentado no Kaikki (`train=367`, `val=124`, `test=125`) em 10 línguas-fonte + **60 controles negativos** fora do inventário (`benchmark_negatives.csv`: Grego Antigo 47, Japonês 5, Sânscrito 5, Hebraico 2, Russo 1).

---

## Resultados Quantitativos (Holdout Test, `n = 125`)

Comparação controlada entre baselines unimodais, o pipeline legado e o reranker neural final (`data/final/experiments/ablation_results.csv`):

| Experimento / Modelo | Lang Acc@1 | Lang Acc@5 | Lang Acc@10 | Etymon R@1 | Etymon R@5 | MRR | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Random Baseline | 8,8% | 8,8% | 8,8% | 0,0% | 0,0% | 0,0000 | 0,0798 |
| 2. Ortográfico Puro (Levenshtein) | 18,4% | 66,4% | 86,4% | 15,2% | 52,0% | 0,3015 | 0,1099 |
| 3. Fonético Puro (PanPhon 26-dim) | 20,0% | 49,6% | 69,6% | 5,6% | 12,8% | 0,0974 | 0,1967 |
| 4. Semântico Puro (E5 Definições) | 22,4% | 63,2% | 83,2% | 14,4% | 44,0% | 0,2691 | 0,1727 |
| 5. Legado (Top-10 Global + XLM-R Palavra) | 20,8% | 51,2% | 51,2% | 7,2% | 12,0% | 0,0950 | 0,1796 |
| 6. PanPhon Estratificado + XLM-R Centrado | 16,8% | 52,0% | 75,2% | 11,2% | 30,4% | 0,1957 | 0,0879 |
| 7. Score Combinado Calibrado (`0.7/0.35/0.15`) | 18,4% | 60,0% | 80,8% | 14,4% | 48,0% | 0,2909 | 0,1302 |
| 8. Reranker Neural PyTorch (Features-Only) | **28,0%** | 72,8% | 88,8% | 22,4% | 58,4% | 0,3763 | 0,1946 |
| **9. Reranker Neural PyTorch (Fused Cross-Modal)** | 27,2% | **77,6%** | **89,6%** | **23,2%** | **61,6%** | **0,3921** | **0,2010** |

### Ganhos Qualitativos e Calibração
- **Salto sobre o legado**: `MRR` aumentou **4,1x** (`0,0950 -> 0,3921`), `Etymon R@5` **5,1x** (`12,0% -> 61,6%`) e `Etymon R@1` **3,2x** (`7,2% -> 23,2%`).
- **Desempenho por família (`Fused Cross-Modal`)**: `Arabic` avançou de `0%` (antes da imputação não-latina) para `33,3%` precisão / `20,0%` recall (`F1=0,250`); `Old Tupi` e `Latin` atingiram `100,0%` precisão (`F1=0,250` e `0,154`); `Spanish` alcançou `54,2%` `Etymon R@1` (`F1=0,421`); `German` `33,3%` `Etymon R@1` (`F1=0,250`).
- **Calibração e Abstenção**: Nos acertos de teste, a confiança mediana é `0,412` vs. `0,309` nos erros (**+0,103** de separação) e `0,307` nos 60 controles negativos (`66,7%` dos negativos ficam abaixo de `conf_high = 0,376`).

---

## Descobertas nas 600 Palavras Desconhecidas

A inferência final (`data/final/etymology_final_dataset.csv` e `.xlsx`, 600 linhas e 16 colunas) previu hipóteses em **todas as 11 línguas**: `Spanish` (258), `Arabic` (109), `Italian` (62), `French` (45), `Latin` (35), `English` (34), `Old Tupi` (17), `Dutch` (16), `Yoruba` (12), `German` (11), `Ewe` (1), com **227** predições de confiança `Alta`, **66** `Média` e **307** `Baixa (Incerta)`.

Exemplos observados com alta coerência fonético-semântica:
- **Árabe**: *eiva* $\rightarrow$ `عيبة` (*'ayba*, `"defect/blemish"`, conf `0,664` Alta); *fajuto* $\rightarrow$ `فاسد` (`0,663` Alta); *xará* $\rightarrow$ `زار` (`0,497` Alta).
- **Tupi Antigo**: *ata* $\rightarrow$ `atã` (`dist=0,042`, `sim=0,769`, conf `0,671` Alta); *tipoia* $\rightarrow$ `tipoîa` (`dist=0,146`, `sim=0,775`, conf `0,670` Alta).
- **Yoruba / Neerlandês**: *gogó* $\rightarrow$ `gọgọ` (`dist=0,010`, conf `0,530` Alta); *larápio* $\rightarrow$ `barawo` (`sim=0,898`, ambos `"thief"`, conf `0,332` Média); *lorpa* $\rightarrow$ `lomp` (`"stupid/boorish"`, conf `0,509` Alta).
- **Abstenção em prováveis falsos amigos / empréstimos externos**: *manjericão* $\rightarrow$ `basilico` (`Italian`, conf `0,025` `Baixa` — origem greco-latina *basilicum*); *cafajeste* $\rightarrow$ `alakpatɔ` (`Ewe`, `0,060` `Baixa`). Empréstimos bidirecionais modernos no Wiktionary (ex.: *cachaça* em português e inglês) também são exibidos para transparência via coluna `top10_candidatas`.

---

## Estrutura do Projeto

```
Deep Learning/
├── config.py                        # Caminhos, 11 línguas ativas, hiperparâmetros e device
├── requirements.txt                 # Dependências fixadas
├── pytest.ini                       # Configuração pytest (evita colisão DLL no Windows)
├── LOG_ACOES.md                     # Diário completo de auditoria, decisões e métricas
├── references.bib                   # Referências BibTeX
├── relatorio.tex / apresentacao.tex # Relatório técnico (NeurIPS) e slides (Beamer)
├── src/
│   ├── data_collection.py           # Coleta/filtragem estrita PT + G2P fallback determinístico
│   ├── foreign_dataset_builder.py   # Parse Kaikki 11 línguas -> 1,02M lemas limpos
│   ├── build_benchmark.py           # Benchmark estratificado (616 conhecidas + 60 negativos)
│   ├── phonetic_comparison.py       # Recuperação 2 estágios (Dolgopolsky/Stem + PanPhon 26-dim)
│   ├── semantic_comparison.py       # E5 glosas em inglês + cache SHA-1 + batching GPU FP16
│   ├── train_reranker.py            # Reranker PyTorch (Features + Fused) + Calibrador 5D
│   ├── evaluate_experiments.py      # Ablation study completo (9 modelos) + curvas e matrizes
│   ├── build_final_dataset.py       # Orquestrador CLI para inferência em CSV/XLSX
│   └── analysis.py                  # Clusters semânticos (11 categorias), gráficos e dashboard.html
├── tests/
│   ├── conftest.py                  # Pre-import sentencepiece para compatibilidade Windows
│   └── test_pipeline.py             # 31 testes unitários e de integração
├── notebooks/
│   └── visualizacao_interativa.ipynb# Exploração interativa de descobertas e ablação
└── data/                            # Raw, processed (benchmarks, foreign_words) e final (HTML/PNG/CSV)
```

---

## Como Executar

### 1. Instalação de Dependências e Testes
```bash
pip install -r requirements.txt
py -m pytest -v
```
> *Nota Windows*: O arquivo [`pytest.ini`](pytest.ini) e [`tests/conftest.py`](tests/conftest.py) garantem que `sentencepiece` seja carregado antes de bibliotecas C/Pandas para evitar conflitos de DLL no Windows. Todos os scripts de `src/` já aplicam o mesmo guard no início do arquivo.

### 2. Reproduzir Benchmark, Treino do Reranker e Ablação
```bash
py -m src.build_benchmark --train-frac 0.6 --val-frac 0.2 --test-frac 0.2
py -m src.train_reranker --epochs 40 --seeds 42 123 777
py -m src.evaluate_experiments
```

### 3. Executar Inferência nas Palavras Desconhecidas e Gerar Dashboard
```bash
py -m src.build_final_dataset --skip-download --use-reranker --pt-csv data/processed/pt_unknown_clean.csv --mode all
py -m src.analysis
```
Principais saídas geradas em `data/final/`:
- [`etymology_final_dataset.csv`](data/final/etymology_final_dataset.csv) e `etymology_final_dataset.xlsx`
- [`dashboard.html`](data/final/dashboard.html) (painel interativo com busca, filtros por língua/confiança e visualização do Top-10)
- `ablation_comparacao.png`, `matriz_confusao_linguas.png`, `reranker_training_curve.png`, `calibracao_confianca.png`, `fonetica_vs_semantica.png`, `clusters_semanticos_heatmap.png`

---

## Hardware e Fallbacks
- **Ambiente validado**: GPU NVIDIA GeForce GTX 1650 (4 GB VRAM, FP16 automático com `batch_size=64` e ordenação por comprimento de sequência em `src/semantic_comparison.py`).
- **Fallback automático**: Sem CUDA disponível, o código chaveia automaticamente para `cpu` mantendo inferência e treinamento reprodutíveis.
