# Descoberta de Origens Etimológicas do Português via Deep Learning

Pipeline multimodal de **Descoberta de Origens Etimológicas** para palavras do português classificadas como de origem desconhecida/obscura no Wiktionary/Kaikki.org, combinando recuperação estratificada multi-visão (articulatória via **PanPhon**, classes de **Dolgopolsky**, esqueleto consonantal, distância ortográfica/stem e índice invertido lexical de glosas), codificação semântica contrastiva sobre glosas em inglês com **`intfloat/multilingual-e5-base`** e um **Reranker Neural Cross-Modal com Self-Attention em PyTorch** com calibração de confiança 6D.

> Registro cronológico detalhado de diagnósticos, correções, experimentos iterativos (Iterações 0–4) e resultados em [`LOG_ACOES.md`](LOG_ACOES.md). Relatório técnico completo compilado em [`latex/relatorio.pdf`](latex/relatorio.pdf) (13 páginas, código-fonte [`latex/relatorio.tex`](latex/relatorio.tex)).

---

## Arquitetura do Pipeline (3 Estágios)

```
  Palavra em Português + IPA + Glosa (EN) + POS
                    │
                    ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ Estágio 1: Recuperação Fonético-Ortográfica-Lexical Estratificada         │
│   1a. Filtro grosso multi-visão (260/língua + cota lexical, 11 línguas):  │
│       Dolgopolsky + remoção de 'al-' árabe + esqueleto consonantal        │
│       + Levenshtein de radical + distância IPA + índice invertido E5/glosa│
│   1b. Scoring articulatório fino via PanPhon (26 features + africadas     │
│       unificadas) -> Top-30 por língua (até 330/consulta; oracle 80,65%) │
└───────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ Estágio 2: Codificação Semântica Contrastiva sobre Glosas                 │
│   Modelo único: intfloat/multilingual-e5-base (768-dim, L2-norm)          │
│   • Elimina anisotropia (cos aleatório XLM-R 0,991 -> E5 μ=0,8302)        │
│   • Remove viés cross-modelo (XLM-R vs AfroXLMR Δ≈+0,09)                  │
│   • Habilita línguas sem pré-treino em LLMs (ex.: Tupi Antigo)            │
│   • Cache com hash SHA-1 (imune a colisões NTFS case-insensitive)         │
└───────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ Estágio 3: Reranker Neural PyTorch (Self-Attention) + Calibração 6D       │
│   • 26 features escalares (sem ID de língua, evitando viés prévio)        │
│   • Bloco residual Cross-Candidate Self-Attention (TransformerEncoderLayer)│
│   • Gargalo residual low-rank (1536 -> 16, dropout 0.45, alpha_gate)      │
│   • Ensemble de 3 seeds (42, 123, 777) + Temperature Scaling (T=1,00)     │
│   • Calibrador logístico 6D -> Alta (>=0,440) / Média / Baixa (<0,269)    │
└───────────────────────────────────────────────────────────────────────────┘
```

### Por que usar Reranker Neural com Self-Attention e `multilingual-e5-base` sobre glosas?
1. **Reranker Neural Cross-Modal com Self-Attention (`EtymologyRerankerNet`)**: Um score linear fixo (`α·sem - β·fon`) não captura interações não-lineares entre alinhamento consonantal, distância articulatória de prefixo, sobreposição lexical de glosas (`gloss_jaccard`), polissemia (`log_num_senses_foreign`), classe gramatical (`pos_match`), imputação para escritas não latinas (ex.: árabe) e competição simultânea entre candidatas. O reranker aprende uma distribuição *listwise* sobre até ~330 candidatas utilizando 26 *features* sem identidade de idioma, um bloco residual de *Cross-Candidate Self-Attention* (`nn.TransformerEncoderLayer`) e uma projeção semântica *low-rank* (`1536 -> 16`).
2. **Anisotropia e Tupi Antigo via E5 em Glosas**: Medições diretas mostraram que embeddings brutos de `xlm-roberta-base` em palavras isoladas colapsam em um cone estreito (similaridade cosseno média entre pares aleatórios = `0,9914`) e operam em escala diferente do `afro-xlmr-base` (`0,9016`). Codificando as glosas em inglês do Wiktionary com `intfloat/multilingual-e5-base` (modelo único contrastivo), o espaço torna-se bem calibrado (`similaridade_definicao` média `0,8302`, mediana `0,8271` no dataset final) e dispensa pré-treino específico para línguas sub-representadas como o **Tupi Antigo**.

---

## Inventário de Línguas e Volumes de Dados (Iteração 4)

Todos os dados estrangeiros passam por filtragem estrita incluindo remoção de flexões (`form_of`), redirecionamentos gráticos (`alt_of`) e **filtro causal anti-loop (`_is_borrowed_from_portuguese`)** que remove ~584 reempréstimos imediatos originados *do* português:

| Língua | Família | Lemas Limpos (`foreign_words.csv`) | Com IPA Válido | Status no Pipeline |
| :--- | :--- | :---: | :---: | :--- |
| `English` | Germanic | 449.211 | 70.647 | Ativa (100% com glosa EN) |
| `Italian` | Romance | 127.724 | 45.991 | Ativa (100% com glosa EN) |
| `Spanish` | Romance | 83.525 | 58.719 | Ativa (100% com glosa EN) |
| `German` | Germanic | 77.552 | 50.975 | Ativa (100% com glosa EN) |
| `French` | Romance | 64.764 | 47.716 | Ativa (100% com glosa EN) |
| `Dutch` | Germanic | 51.418 | 36.849 | Ativa (100% com glosa EN) |
| `Latin` | Italic / Base | 36.316 | 25.852 | Ativa (100% com glosa EN) |
| `Arabic` | Semitic | 17.214 | 12.256 | Ativa (imputação não-latina + remoção `al-`) |
| `Yoruba` | Niger-Congo | 3.233 | 3.004 | Ativa |
| `Old Tupi` | Indigenous (Tupi) | 961 | 961 | Ativa (G2P determinístico 100% + E5) |
| `Ewe` | Niger-Congo | 418 | 200 | Ativa |
| **Total Base Estrangeira** | **11 línguas ativas** | **912.341** | **353.170** | Limpeza estrita + filtro causal PT/`alt_of` |

> **Nota sobre línguas Bantu/Gbe adicionais**: Tentativas automatizadas de download para *Kimbundu*, *Umbundu*, *Kikongo/Kongo*, *Chokwe* e *Fon* retornaram HTTP 404 na API de dumps do Kaikki.org (ausência de dump dedicado por língua). A lista `TARGET_LANGUAGES` em [`config.py`](config.py) mantém suporte extensível caso novas fontes lexicográficas sejam adicionadas.

- **Corpus de Consulta (`data/processed/pt_unknown_clean.csv`)**: **592** lemas do português de origem obscura/desconhecida (`8` redirecionamentos `alt_of` removidos na Iteração 4; `100%` com IPA e definição em inglês).
- **Benchmark Estratificado (`benchmark_known_origin.csv`)**: **621** palavras com étimo documentado no Kaikki (`train=374`, `val=123`, `test=124`; cobertura real do étimo no dataset = `595/621 = 95,8%`) em 10 línguas-fonte + **60 controles negativos** fora do inventário (`benchmark_negatives.csv`: Ancient Greek 45, Japanese 7, Sanskrit 5, Hebrew 2, Russian 1).

---

## Resultados Quantitativos (Holdout Test, `n = 124`)

Comparação controlada entre baselines unimodais, o pipeline legado e as variantes do reranker neural (`data/final/experiments/ablation_results.csv`):

| Experimento / Modelo | Lang Acc@1 | Lang Acc@5 | Lang Acc@10 | Etymon R@1 | Etymon R@5 | Etymon R@10 | MRR | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Random Baseline | 8,06% | 8,06% | 8,06% | 0,00% | 0,00% | 0,00% | 0,0000 | 0,0671 |
| 2. Ortográfico Puro (Levenshtein) | 20,97% | 63,71% | 77,42% | 18,55% | 50,81% | 62,90% | 0,3304 | 0,0917 |
| 3. Fonético Puro (PanPhon 26-dim) | 18,55% | 52,42% | 63,71% | 5,65% | 15,32% | 17,74% | 0,1127 | 0,1513 |
| 4. Semântico Puro (E5 Definições) | 20,16% | 58,87% | 75,81% | 9,68% | 33,06% | 39,52% | 0,2018 | 0,1511 |
| 5. Legado (Top-10 Global + XLM-R Palavra) | 18,55% | 51,61% | 62,90% | 8,06% | 14,52% | 16,94% | 0,1104 | 0,1379 |
| 6. PanPhon Estratificado + XLM-R Centrado | 20,97% | 54,84% | 67,74% | 11,29% | 29,84% | 31,45% | 0,2050 | 0,1383 |
| 7. Score Combinado Calibrado (`0.7/0.35/0.35`) | 22,58% | 69,35% | 80,65% | 20,16% | 54,03% | 63,71% | 0,3460 | 0,1093 |
| **8. Reranker Neural PyTorch (Features-Only)** | **38,71%** | **79,03%** | 85,48% | **34,68%** | **66,94%** | 71,77% | **0,4791** | **0,2811** |
| 9. Reranker Neural PyTorch (Fused Cross-Modal) | 34,68% | 75,00% | 87,10% | 29,03% | 63,71% | 73,39% | 0,4342 | 0,2540 |
| **10. Reranker Neural (Self-Attention + Fused)\*** | 34,68% | 75,81% | **88,71%** | 26,61% | 64,52% | **74,19%** | 0,4284 | 0,2457 |

*\*Nota sobre seleção em validação*: O modelo `#10 Self-Attention + Fused` foi o vencedor no split de validação (`val_score = 0,4030`, `Acc@1 = 40,65%`, `F1 = 0,3411`, `MRR = 0,4871` vs `#9 Fused` `0,3924` e `#8 Features-Only` `0,3860`) e obteve o maior `Lang Acc@10` (`88,71%`) e `Etymon R@10` (`74,19%`) no teste cego, enquanto `#8 Features-Only` exibiu menor variância Top-1 no teste (`MRR = 0,4791`).

### Ganhos Qualitativos e Calibração
- **Salto no Pool e sobre o Legado**: O *Oracle Recall* do conjunto candidato saltou de **`16,94%`** (legado) para **`80,65%`** (e em `Arabic` de `10,0%` para **`44,4%`** `4/9`; `Spanish` e `Italian` `100,0%`; `Latin` `91,7%`; `Yoruba` `100,0%`). O `MRR` subiu **`3,9x–4,3x`** (`0,1104 -> 0,4284 / 0,4791`) e o `Etymon R@5` até **`4,6x`** (`14,52% -> 66,94%`).
- **Calibração e Abstenção 6D**: Nos acertos de teste, a confiança mediana é `0,398` vs. `0,303` nos erros e `0,313` nos 60 controles negativos fora do inventário (`61,7%` dos negativos ficam abaixo de `conf_high = 0,440`).

---

## Descobertas nas 592 Palavras Desconhecidas

A inferência final (`data/final/etymology_final_dataset.csv` e `.xlsx`, 592 linhas e 16 colunas) previu hipóteses em **todas as 11 línguas**: `Spanish` (228), `Arabic` (156), `Italian` (66), `French` (43), `English` (25), `Latin` (24), `Old Tupi` (16), `German` (13), `Dutch` (11), `Yoruba` (9) e `Ewe` (1), com **262** predições de confiança `Alta`, **103** `Média` e **227** `Baixa (Incerta)` (`média 0,4124`, `mediana 0,3775`, intervalo `0,0222–0,9522`).

Destaques observados em `etymology_final_dataset.csv`:
- **Tupi Antigo**: *tubarão* $\rightarrow$ `yperu` (`"shark"`, fon `0,319`, sem `0,922`, conf `0,849` Alta); *toca* $\rightarrow$ `oka` (`0,255`, `0,916`, `0,709` Alta); *tacape* $\rightarrow$ `itaîngapema` (`"warclub"`, `0,426`, `0,868`, `0,685` Alta); *tipoia* $\rightarrow$ `tipoîa` (`0,170`, `0,775`, `0,418` Média).
- **Árabe**: *eiva* $\rightarrow$ `عيب` (*'ayb*, `"defect"`, conf `0,781` Alta); *fajuto* $\rightarrow$ `فاسد` (`0,512` Alta); *guizo* $\rightarrow$ `شخشيخة` (`"rattle"`, `0,934` Alta); *frincha* $\rightarrow$ `فرجة` (`"crack, fissure"`, `0,892` Alta); *quizumba* $\rightarrow$ `عشواء` (`0,905` Alta).
- **Yoruba / Neerlandês / Alemão / Latim**: *banzo* $\rightarrow$ `ibanujẹ` (`"sadness, depression"`, conf `0,919` Alta); *pru* $\rightarrow$ `fere` (`"flute"`, `0,503` Alta); *lorpa* $\rightarrow$ `lomp` (`"coarse, rude"`, `0,512` Alta); *brucutu* $\rightarrow$ `bruut` (`0,829` Alta); *engodo* $\rightarrow$ `Köder` (`"bait"`, `0,872` Alta); *patusco* $\rightarrow$ `petulcus` (`0,882` Alta); *espatifar* $\rightarrow$ `exspatior` (`0,852` Alta).
- **Redução de ruído e abstenção**: Empréstimos diretos modernos de `pt` como *farofa* caíram para `Baixa` (`aroma`, Dutch, conf `0,1545`), *bode* foi rebaixado para `Média` (`0,3950`, vs `0,7020` anterior), e prováveis falsos cognatos como *carango* (`0,0406` Baixa) e *zanaga* (`0,0222` Baixa) foram devidamente sinalizados como incertos. Cadeias multi-etapas no Wiktionary (ex.: *capoeira*/*abacaxi* via inglês) permanecem documentadas como limitação conhecida (detalhada em [`latex/relatorio.pdf`](latex/relatorio.pdf)).

---

## Estrutura do Projeto

```
Deep Learning/
├── config.py                        # Caminhos, 11 línguas ativas, TOP_K=30, COARSE=260 e device
├── requirements.txt                 # Dependências fixadas
├── pytest.ini                       # Configuração pytest (evita colisão DLL no Windows)
├── LOG_ACOES.md                     # Diário completo de auditoria, decisões e métricas (Iter 0–4)
├── latex/                           # Relatório (relatorio.tex/pdf), slides (apresentacao.tex) e references.bib
├── src/
│   ├── data_collection.py           # Coleta/filtragem estrita PT + alt_of + G2P fallback
│   ├── foreign_dataset_builder.py   # Parse Kaikki 11 línguas + filtro causal PT -> 912.341 lemas
│   ├── build_benchmark.py           # Benchmark estratificado (621 conhecidas + 60 negativos) + CLI
│   ├── phonetic_comparison.py       # Recuperação 4 visões (Dolgopolsky/Stem/GlossIndex/PanPhon)
│   ├── semantic_comparison.py       # E5 glosas em inglês + cache SHA-1 + batching GPU FP16
│   ├── train_reranker.py            # Reranker 26 features + Self-Attention + Calibrador 6D + CLI
│   ├── evaluate_experiments.py      # Ablation study completo (10 modelos) + validação + gráficos
│   ├── build_final_dataset.py       # Orquestrador CLI para inferência em CSV/XLSX
│   └── analysis.py                  # Clusters semânticos (11 categorias), gráficos e dashboard.html
├── tests/
│   ├── conftest.py                  # Pre-import sentencepiece para compatibilidade Windows
│   └── test_pipeline.py             # 35 testes unitários e de integração aprovados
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
py -m src.train_reranker --epochs 45 --seeds 42 123 777
py -m src.evaluate_experiments
```

### 3. Executar Inferência nas Palavras Desconhecidas e Gerar Dashboard
```bash
py -m src.build_final_dataset --skip-download --use-reranker --pt-csv data/processed/pt_unknown_clean.csv --mode all
py -m src.analysis
```
Principais saídas geradas em `data/final/`:
- [`etymology_final_dataset.csv`](data/final/etymology_final_dataset.csv) e `etymology_final_dataset.xlsx`
- [`dashboard.html`](data/final/dashboard.html) (painel interativo com escape XSS, busca e filtros por língua/confiança)
- `ablation_comparacao.png`, `matriz_confusao_linguas.png`, `reranker_training_curve.png`, `calibracao_confianca.png`, `fonetica_vs_semantica.png`, `clusters_semanticos_heatmap.png`

---

## Hardware e Fallbacks
- **Ambiente validado**: GPU NVIDIA GeForce GTX 1650 (4 GB VRAM, FP16 automático com `batch_size=64` e ordenação por comprimento de sequência em `src/semantic_comparison.py`).
- **Fallback automático**: Sem CUDA disponível, o código chaveia automaticamente para `cpu` mantendo inferência e treinamento reprodutíveis.
