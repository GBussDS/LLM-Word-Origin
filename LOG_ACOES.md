# Log de Ações — Descoberta de Origens Etimológicas via Deep Learning

Registro cronológico de auditoria, correções de bugs, coleta de dados, experimentos iterativos, análises e atualizações de documentação.

---

## Diagnóstico Inicial (Estado Encontrado na Auditoria)

Antes das correções, o repositório apresentava os seguintes problemas técnicos e metodológicos:

1. **Testes quebrando no Windows:** `py -m pytest -v` falhava com `Windows fatal exception: access violation` porque `tests/test_pipeline.py` importava `pandas` antes de `config.py` (que importa `sentencepiece`). Com pré-import manual de `sentencepiece`, 25/25 testes passavam.
2. **Artefatos finais defasados:** `data/final/etymology_final_dataset.csv` e `dashboard.html` eram de 15/09/2026 (anteriores à correção de 21/09/2026 em `config.py` e `semantic_comparison.py`), mantendo scores cross-space inválidos (`european/cuca` vs `african_main/kuki` = `0.2675`).
3. **Colisão de cache no NTFS (Windows):** `semantic_comparison.py` salvava embeddings como `{safe_word}.pt`; palavras como `Acre` e `acre` ou `moita` e `Moita` sobrescreviam o mesmo arquivo, gerando similaridade artificial `1.0000`.
4. **Colapso por anisotropia semântica:** O uso de `xlm-roberta-base` sem pooling contrastivo nem definições produzia similaridade média de `0.9914` entre palavras aleatórias (`0.9913`–`1.0000` nas 26 predições finais) e viés de ~`+0.09` sobre `afro-xlmr-base` (`0.9016`), eliminando candidatas africanas.
5. **Desperdício de definições e ruído no dataset estrangeiro:** `foreign_dataset_builder.py` descartava glosas e `pos` do Kaikki e incluía 18,6%–53,5% de formas flexionadas (`form_of`), além de nomes próprios e locuções.
6. **Línguas africanas/Bantu ausentes e filtro PT restrito:** `Kimbundu`, `Umbundu`, `Kikongo`, `Chokwe` e `Fon` estavam comentados em `config.py`; das 149 linhas em `pt_unknown_origin.csv`, 121 tinham origem imediata conhecida, restando apenas 28 entradas reais (com 2 sem IPA: `espoucar`, `fazer vista grossa`).
7. **Bugs funcionais:** `build_final_dataset(use_combined_score=True)` não reordenava candidatas pelo score combinado; `analysis.py` buscava categorias semânticas em português sobre definições em inglês (24/26 caíam em `"Outros"`); `epitran` não estava instalado e era reinstanciado por palavra; `--download-strategy` era ignorado na CLI.
8. **Falta de validação quantitativa e modelagem treinável:** Não havia benchmark automatizado, ablação, treino supervisionado nem calibração de confiança.

---

## Fase 1 — Estabilização, Correção de Bugs e Refatoração Base (2026-11-21)

### Ações Executadas e Verificações (Fase 1)
- **[1.1]** Criado `LOG_ACOES.md` para catalogar todas as etapas, métricas e decisões.
- **[1.2]** Criados `tests/conftest.py` e `pytest.ini` (`addopts = -p no:dash`), eliminando o crash de Access Violation com `sentencepiece` no Windows (`py -m pytest -v`: **25/25 PASSED** em 24,96s).
- **[1.3]** Atualizado `config.py`: adicionados `CONTRASTIVE_SEMANTIC_MODEL = "intfloat/multilingual-e5-base"`, `SKIP_POS`, mapeamentos de línguas normalizados (`Old Tupi`, latim medieval/vulgar, francês antigo), `EMBEDDING_BATCH_SIZE = 64` e paths de benchmark/reranker/experimentos.
- **[1.4]** Corrigido `src/data_collection.py`: cache `@lru_cache` do Epitran + aviso único, G2P determinístico fallback para PT (`_rule_based_ipa_pt`), reconhecimento de template `{{unk}}` e modo `--strict` separando origem imediata desconhecida de étimo remoto incerto.
- **[1.5]** Corrigido `src/foreign_dataset_builder.py`: extração de `definicao` (até 3 glosas EN), `pos` e `ipa_source`; remoção de flexões `form_of`, nomes próprios e compostos; G2P fonêmico para `Old Tupi` e línguas Bantu; deduplicação priorizando IPA real do Kaikki.
- **[1.6]** Corrigido `src/build_final_dataset.py`: reordenação real das candidatas quando `use_combined_score=True`, suporte às colunas novas (`definicao_estrangeira`, `similaridade_definicao`, `score_reranker`, `confianca`, `status_confianca`) e flags CLI conectadas (`--download-strategy`, `--use-reranker`, etc.).
- **[1.7]** Corrigido `src/analysis.py`: `SEMANTIC_CATEGORIES` atualizado com regex em EN+PT (10 campos semânticos) e função reproduzível `generate_dashboard_html`.
- **Commit 1:** `e9fe932` — `fix: corrigir bugs iniciais de coleta, cache, score combinado, testes e analise`.

---

## Fase 2 — Aquisição de Baixo Recurso e Reconstrução das Bases (2026-11-21)

### Verificação de Disponibilidade e Downloads
- Backup criado: `data/processed/pt_unknown_origin_manual_backup.csv` (preserva curadoria manual de `origem_imediata`).
- **Kaikki.org:**
  - `Old Tupi`: **disponível e baixado** (`data/raw/kaikki_old_tupi.jsonl`, 5,57 MB, 1.563 linhas).
  - `Kimbundu`, `Kongo`, `Kikongo`, `Umbundu`, `Fon`: **HTTP 404** no Kaikki.org (sem dumps dedicados).
  - `TARGET_LANGUAGES` consolidado para **11 línguas ativas**: 8 europeias (`Latin`, `Spanish`, `Arabic`, `French`, `Dutch`, `Italian`, `German`, `English`), 2 africanas (`Yoruba`, `Ewe`) e 1 indígena (`Old Tupi`).
- **HuggingFace:** baixado `intfloat/multilingual-e5-base` (`hidden_size=768`) para `models/`.

### Bases Limpas Geradas
- **`data/processed/foreign_words.csv`:** reduzido de 4.541.523 entradas ruidosas para **1.026.018 lemas limpos** (100% com glosas em inglês; **367.341 com IPA**):
  - Arabic: 17.930 (12.659 IPA) | Dutch: 53.845 (37.617 IPA) | English: 534.953 (73.516 IPA)
  - Ewe: 422 (203 IPA) | French: 67.691 (49.076 IPA) | German: 83.433 (52.333 IPA)
  - Italian: 134.191 (48.333 IPA) | Latin: 41.112 (28.242 IPA) | Old Tupi: 1.077 (1.077 IPA via Kaikki + G2P)
  - Spanish: 87.885 (61.056 IPA) | Yoruba: 3.471 (3.229 IPA)
- **`data/processed/pt_unknown_clean.csv`:** **600 lemas PT** de origem imediata genuinamente desconhecida (595 IPA Kaikki + 5 G2P determinístico; 100% com definição).

---

## Fase 3 — Benchmark Gold-Standard e Arquitetura de Modelagem (2026-11-21)

### Benchmark Extraído (`src/build_benchmark.py`)
- **`data/processed/benchmark_known_origin.csv`:** **623 palavras PT** com étimo conhecido (`train=371`, `val=125`, `test=127`) cobrindo 10 línguas-alvo (`Latin 120`, `Spanish 120`, `French 120`, `English 89`, `Italian 65`, `Arabic 48`, `Old Tupi 43`, `German 14`, `Yoruba 3`, `Dutch 1`).
- **`data/processed/benchmark_negative_controls.csv`:** **60 palavras** de línguas fora do escopo (`Ancient Greek 45`, `Japanese 9`, `Sanskrit 4`, `Russian 1`, `Hebrew 1`) para calibração de abstenção/confiança.

### Upgrades Implementados
- **`src/phonetic_comparison.py`:** normalização IPA + poda 2 estágios (`editdistance` sobre IPA e esqueleto articulatório estilo Dolgopolsky + PanPhon 26-dim exato) com seleção estratificada (`Top-10 por língua`) preservando `definicao_estrangeira` e `pos_estrangeira`.
- **`src/semantic_comparison.py`:** cache SHA-1 sem colisão NTFS, batching em GPU (FP16) agrupado por modelo e 3 modos comparáveis (`contrastive_def`, `centered_word`, `legacy_word`).
- **`src/train_reranker.py`:** `EtymologyRerankerNet` (PyTorch Listwise Cross-Entropy, 14 features linguísticas/intra-query sem language-ID + ramo opcional de interação semântica `[|e_pt - e_f|, e_pt * e_f]`, balanceamento por língua, calibração por temperatura e limiar de confiança).
- **`src/evaluate_experiments.py`:** suite completa com 9 baselines/modelos em holdout `test`, análise de erros em `val` e geração de gráficos.
- **Commit 2:** `c1df689` — `feat: adicionar fonetica estratificada, E5 sobre definicoes, benchmark e reranker neural`.

---

## Fase 4 — Experimentos Iterativos e Otimização (2026-11-21)

### Iteração 1 (Baseline Estruturado: `top_k_per_lang=10`, PanPhon puro no estágio 2a/2b)
- **Correções durante a execução:**
  - `ModelManager` atualizado com fast-path `local_files_only=True` (evita retentativas HTTP 403 no sandbox) e fallback automático de VRAM (`CUDA OOM` → CPU). Em execução isolada, `multilingual-e5-base` FP16 aloca 564,1 MB na GTX 1650.
  - Baseline Legado otimizado derivando o Top-10 global diretamente do pool estratificado via `distancia_fonetica_raw[:10]`.
- **Resultados no Holdout Test (`n = 127`):**
  - `1. Random Baseline`: Lang Acc@1 `8.7%` | Etymon R@1 `0.0%` | MRR `0.000` | Macro-F1 `0.079`
  - `2. Ortográfico Puro`: Lang Acc@1 `15.8%` | Etymon R@1 `7.1%` | MRR `0.131` | Macro-F1 `0.180`
  - `3. Fonético Puro (PanPhon)`: Lang Acc@1 `20.5%` | Etymon R@1 `7.1%` | MRR `0.108` | Macro-F1 `0.151`
  - `4. Semântico Puro (E5 Def)`: Lang Acc@1 `11.8%` | Etymon R@1 `6.3%` | MRR `0.110` | Macro-F1 `0.086`
  - `5. Legado (Top-10 Global + XLM-R)`: Lang Acc@1 `24.4%` | Etymon R@1 `7.1%` | MRR `0.099` | Macro-F1 `0.141`
  - `6. PanPhon + XLM-R Centrado`: Lang Acc@1 `15.8%` | Etymon R@1 `8.7%` | MRR `0.106` | Macro-F1 `0.133`
  - `7. Score Combinado (0.3/0.4)`: Lang Acc@1 `18.1%` | Etymon R@1 `7.9%` | MRR `0.134` | Macro-F1 `0.140`
  - `8. Reranker Neural (Features-Only)`: Lang Acc@1 `22.8%` | Etymon R@1 `12.6%` | MRR `0.157` | Macro-F1 `0.151`
  - `9. Reranker Neural (Fused Cross-Modal)`: Lang Acc@1 `22.8%` | Etymon R@1 **`12.6%`** | MRR **`0.163`** | Macro-F1 **`0.172`**
  - Destaque: `Old Tupi` alcançou F1 `0.462` (precision `75.0%`) usando o E5 sobre definições + PanPhon.
- **Diagnóstico de erros no split `val` (`error_analysis_val.csv`):**
  1. **Gargalo crítico de revocação na etapa fonética (`etymon_pool_oracle = 22.8%` no Test / `27.9%` geral):** com `top_k_per_lang=10` puramente por IPA em vocabulários de 50k–134k palavras, 72% dos étimos verdadeiros eram cortados antes da semântica (`Arabic 6.2%`, `English 13.5%`, `French 15.0%`, `Latin 32.5%`). Diagnóstico direto em 120 pares mostrou: `IPA_lev <= 10` = `35.0%` vs `Ortho_lev <= 10` = `88.3%` (`<=100` = `95.8%`), devido a sufixos morfológicos (`-us/-is/-ar`), palatalizações PT (`tʃi`/`dʒi`) e prefixo árabe `al-`.
  2. **Cognatos românicos intermediários:** quando o étimo verdadeiro era podado do pool (ex.: `albarda ← Arabic بَرْدَعَة`, `xiita ← Arabic شِيعَة`, `cineasta ← French cinéaste`), o modelo escolhia cognatos irmãos em Espanhol/Italiano com mesma definição (`albarda`, `sciita`, `cineasta`).
  3. **Ruído de template no benchmark:** entrada `garoupa` com `etimo_real = "-"` (corrigir em `build_benchmark.py`).
  4. **Controles negativos:** palavras de Grego Antigo (`filosofia`, etc.) existem como cognatos idênticos em Espanhol/Latim/Francês, inflando a mediana dos controles negativos se calibrados apenas por softmax relativo.

### Iteração 2 (Recuperação Multi-Visão + 19 Features + Calibrador Logístico)
- **Mudanças aplicadas:**
  - `build_benchmark.py`: filtragem de `etymon == "-"` / `< 2` chars → `616` palavras (`train=367`, `val=124`, `test=125`) + `60` controles negativos.
  - `phonetic_comparison.py`: `top_k_per_lang=25`, `coarse_per_lang=220` unindo visão fonética (IPA + Dolgopolsky + esqueleto consonantal + remoção de prefixo `al-` para Árabe) e visão ortográfica/radical (`strip_common_suffix`).
  - `semantic_comparison.py`: ordenação por tamanho nos lotes de GPU (`max_length=128` com reuso total do cache SHA-1).
  - `train_reranker.py`: expansão para 19 features linguísticas + calibrador logístico 5D.
- **Resultados no Holdout Test (`n = 125`):**
  - `etymon_pool_oracle`: **`22.8%` → `74.4%`** (3,26x maior revocação no filtro de candidatos).
  - `Etymon Recall@1`: `12.6%` → **`24.8%`** | `Etymon Recall@5`: `21.3%` → **`59.2%`** (`Etymon R@10 = 67.2%`).
  - `MRR`: `0.1626` → **`0.4001`** (4,2x sobre o Legado `0.0950`).
  - `Lang Acc@1`: `22.8%` → **`28.0%`** (Features-Only) / **`27.2%`** (Fused); `Lang Acc@5 = 72.0%`.
  - Calibração: `98.3%` dos controles negativos abaixo de `conf_high` (`0.485`), porém `Acertos Test (0.452)` e `Erros (0.436)` ficaram comprimidos entre `[0.35, 0.50]`.
- **Diagnóstico de erros em `val` (`task-247`):**
  1. **Bug não-latino (`Arabic = 0%`):** `fold_ascii("قافلة")` retornava `""`, atribuindo `dist_ortho = 1.0` e penalizando Árabe mesmo com `dist_panphon = 0.021` e `sim_def = 0.867`.
  2. **Overfitting no ramo `1536 → 48` do `Fused Cross-Modal`:** 73k parâmetros em 287 queries causavam subida de `Val Loss` após a época 15.
  3. **Compressão do calibrador logístico:** features de confiança em escalas distintas comprimiam probabilidades em `[0.35, 0.50]`.

### Iteração 3 (Imputação Não-Latina + Low-Rank Gate + Ensemble 3 Seeds + Calibração Padronizada)
- **Mudanças aplicadas (`src/train_reranker.py`, `src/evaluate_experiments.py`):**
  - Imputação fonética (`0.5 * dist_panphon + 0.5 * dist_cons`) para `dist_ortho` e `dist_ortho_stem` quando `fold_ascii == ""`, mantendo ausência de language-ID, mais 3 z-scores intra-query (total **22 features escalares**).
  - Ramo de interação semântica substituído por projeção low-rank (`1536 → 16`, dropout `0.45`) com **gate residual aprendível** (`logit = scalar_logit + alpha_gate * emb_logit`) e **ensemble por média de logits de 3 seeds (`42, 123, 777`)**.
  - Seleção de modelo baseada exclusivamente na métrica composta de validação (`0.50*Acc@1 + 0.30*Macro-F1 + 0.20*MRR`).
  - Padronização z-score no calibrador logístico 5D de confiança (`cal_mean`, `cal_std`), ampliando separação entre acertos e erros.
- **Resultados Finais no Holdout Test (`n = 125`, `epochs = 40`):**
  - `1. Random Baseline`: Lang Acc@1 `8.8%` | Etymon R@1 `0.0%` | MRR `0.000` | Macro-F1 `0.080`
  - `2. Ortográfico Puro`: Lang Acc@1 `18.4%` | Etymon R@1 `15.2%` | MRR `0.302` | Macro-F1 `0.110`
  - `3. Fonético Puro (PanPhon)`: Lang Acc@1 `20.0%` | Etymon R@1 `5.6%` | MRR `0.097` | Macro-F1 `0.197`
  - `4. Semântico Puro (E5 Def)`: Lang Acc@1 `22.4%` | Etymon R@1 `14.4%` | MRR `0.269` | Macro-F1 `0.173`
  - `5. Legado (Top-10 Global + XLM-R)`: Lang Acc@1 `20.8%` | Etymon R@1 `7.2%` | MRR `0.095` | Macro-F1 `0.180`
  - `6. PanPhon + XLM-R Centrado`: Lang Acc@1 `16.8%` | Etymon R@1 `11.2%` | MRR `0.196` | Macro-F1 `0.088`
  - `7. Score Combinado (0.7/0.35/0.15)`: Lang Acc@1 `18.4%` | Etymon R@1 `14.4%` | MRR `0.291` | Macro-F1 `0.130`
  - `8. Reranker Neural (Features-Only)`: Lang Acc@1 **`28.0%`** | Etymon R@1 `22.4%` | MRR `0.376` | Macro-F1 `0.195`
  - `9. Reranker Neural (Fused Cross-Modal)`: Lang Acc@1 `27.2%` | Lang Acc@5 **`77.6%`** | Etymon R@1 **`23.2%`** | Etymon R@5 **`61.6%`** | MRR **`0.3921`** | Macro-F1 **`0.2010`** (vencedor na validação: `score=0.3488` vs `0.3440`, `val_acc1=36.3%`).
  - Destaque por língua (`Fused Cross-Modal`): `Arabic` saltou de `0%` para `33.3%` precisão / `20.0%` recall (`F1=0.250`), `Latin` e `Old Tupi` atingiram **`100.0%` precisão**, `German` **`33.3%` Etymon R@1** e `Spanish` **`54.2%` Etymon R@1**.
  - Calibração: `Acertos Test mediana = 0.412` vs `Erros Test = 0.309` (**+0.103** de separação) e `Negativos = 0.307`.





### Fase 6a — Inferência Final (600 palavras), Visualizações, Notebook e Testes Expandidos
- **Inferência nas 600 palavras desconhecidas (`pt_unknown_clean.csv`)** via `src.build_final_dataset --skip-download --use-reranker --pt-csv data/processed/pt_unknown_clean.csv --mode all`:
  - Gerados `data/final/etymology_final_dataset.csv` e `.xlsx` (**600 linhas, 16 colunas**).
  - Cobertura de todas as **11 línguas ativas**: `Spanish` (258), `Arabic` (109), `Italian` (62), `French` (45), `Latin` (35), `English` (34), `Old Tupi` (17), `Dutch` (16), `Yoruba` (12), `German` (11), `Ewe` (1).
  - Distribuição calibrada de confiança: **Alta: 227** | **Média: 66** | **Baixa (Incerta): 307** (média `0.3387`, intervalo `0.0247–0.8625`), evitando sobreconfiança em prováveis falsos cognatos e origens externas ao inventário (ex.: *manjericão* -> *basilico* com confiança `0.025`, origem real greco-latina *basilicum*).
  - Métricas modais saudáveis: distância fonética PanPhon média `0.150` / mediana `0.159`; similaridade semântica E5 (`similaridade_definicao`) média `0.8230` / mediana `0.8219` (distribuição em sino entre `0.71–0.95`, sem colapso isotrópico).
  - Destaques qualitativos observados: *eiva -> عيبة* (`Arabic`, conf `0.664` Alta), *fajuto -> فاسد* (`Arabic`, `0.663` Alta), *ata -> atã* (`Old Tupi`, `0.671` Alta), *tipoia -> tipoîa* (`Old Tupi`, `0.670` Alta), *gogó -> gọgọ* (`Yoruba`, `0.530` Alta), *larápio -> barawo* (`Yoruba`, sim `0.898`, ambos `"thief"`), *lorpa -> lomp* (`Dutch`, `0.509` Alta), *sebo -> sebo* (`Spanish`, `0.717` Alta), *sarda -> sarda* (`Latin`, `0.820` Alta).
- **Análise visual e clusters semânticos (`src.analysis`)**:
  - Gerado `data/final/dashboard.html` e gráficos de ablação, matriz de confusão, curva de treinamento, calibração de confiança, dispersão fonética vs. semântica e distribuição de línguas/scores.
  - Corrigido o colapso do heatmap semântico (`clusters_semanticos_heatmap.png`): palavras distribuídas nas **11 categorias** (`Outros` caiu para `196/600` vs. `24/26` no legado; `Pessoas/Sociedade` `119`, `Fauna/Flora` `62`, `Qualidades/Abstratos` `44`, `Corpo/Saúde` `36`, `Culinária/Alimentos` `35`, `Casa/Objetos/Vestuário` `28`, `Música/Dança/Arte` `24`, `Natureza/Geografia` `21`, `Ações/Movimento` `19`, `Religião/Cultura` `6`).
- **Atualização de infraestrutura, referências e testes**:
  - Atualizados `requirements.txt`, `notebooks/visualizacao_interativa.ipynb` e `references.bib` (incluindo `wang2024multilingual` para `multilingual-e5-base`).
  - Expandido `tests/test_pipeline.py` para **31 testes unitários e de integração**.
  - Execução completa (`py -m pytest -v`): **31 passed in 54.62s**.


### Fase 6b — Documentação Final e Síntese Executiva

#### Comparativo Executivo: Antes vs. Depois
| Dimensão | Estado Inicial (Antes) | Estado Final (Depois) |
| :--- | :--- | :--- |
| **Testes automatizados (`pytest`)** | Falha na coleta no Windows (`pytest_dash` + `pandas`/`sentencepiece` DLL) | **`31 passed`** via `pytest.ini` + `tests/conftest.py` |
| **Qualidade dos dados estrangeiros** | `4,54M` linhas ruidosas (flexões `form_of`, verbetes sem definição) | **`1.026.018` lemas limpos** (`100%` com glosa EN, `367.341` IPA) |
| **Cobertura linguística e Tupi Antigo** | 9 línguas efetivas; Bantu ausente; Tupi bloqueado em LLMs | **11 línguas ativas** incluindo **`Old Tupi` (`1.077` lemas + G2P + E5)** |
| **Oracle Recall do estágio fonético** | `22,8%` (Top-10 global dominado por inglês/italiano) | **`74,4%`** (multi-visão estratificado: Dolgopolsky + stem + PanPhon) |
| **Espaço semântico e cache NTFS** | Anisotropia severa (`0,9914` XLM-R vs `0,9016` AfroXLMR); colisão NTFS | **`intfloat/multilingual-e5-base`** em glosas (`μ=0,823`); **cache SHA-1** |
| **Línguas de escrita não latina (`Arabic`)** | `0,0%` (transliteração ASCII vazia penalizava distância ortográfica) | **`33,3%` precisão / `20,0%` recall (`F1=0,250`)** com imputação |
| **Desempenho no Benchmark (`n=125`)** | Legado: `Acc@1 20,8%`, `EtyR@1 7,2%`, `EtyR@5 12,0%`, `MRR 0,0950` | **Fused Reranker: `Acc@5 77,6%`, `Acc@10 89,6%`, `EtyR@1 23,2%`, `EtyR@5 61,6%`, `MRR 0,3921`** |
| **Calibração e Abstenção** | Sem calibração nem separação de origens externas | Mediana acertos **`0,412`** vs erros **`0,309`** e negativos **`0,307`** |
| **Clusters semânticos (`analysis.py`)** | `24/26` palavras presas em `Outros` (dicionário só PT sobre glosa EN) | **11 categorias populadas** (`Outros` caiu para `196/600 = 32,7%`) |

#### Catálogo de Arquivos Criados / Atualizados
- **Configuração e testes**: `config.py`, `pytest.ini`, `requirements.txt`, `tests/conftest.py`, `tests/test_pipeline.py`
- **Pipeline e modelagem (`src/`)**: `data_collection.py`, `foreign_dataset_builder.py`, `build_benchmark.py`, `phonetic_comparison.py`, `semantic_comparison.py`, `train_reranker.py`, `evaluate_experiments.py`, `build_final_dataset.py`, `analysis.py`
- **Documentação e exploração**: `LOG_ACOES.md`, `README.md`, `relatorio.tex`, `apresentacao.tex`, `references.bib`, `notebooks/visualizacao_interativa.ipynb`

#### Histórico de Commits Incrementais (Local)
1. `e9fe932` — `fix: corrigir bugs iniciais de coleta, cache, score combinado, testes e analise`
2. `c1df689` — `feat: adicionar fonetica estratificada, E5 sobre definicoes, benchmark e reranker neural`
3. `39e2395` — `perf: iteracoes 2 e 3 com recuperacao multi-visao, correcao arabe e reranker ensemble calibrado`
4. `17e32e0` — `test: expandir testes unitarios, atualizar notebook, referencias e inferencia final`
5. *(Commit 5)* — `docs: atualizar README, relatorio, apresentacao e log final com resultados`


---

### Iteração 4 — Auditoria Causal, Índice Lexical de Glosas, Self-Attention e Exportação em PDF (`relatorio.pdf`)
- **Diagnóstico de fechamento e melhorias arquiteturais implementadas**:
  - **Limpeza causal nos datasets (`src/data_collection.py`, `src/foreign_dataset_builder.py`)**: adicionado descarte de redirecionamentos `alt_of`/`alt-of` em `_is_form_of_entry`, remoção de ~584 reempréstimos diretos do português (`_is_borrowed_from_portuguese`) e extração de polissemia (`num_senses`).
  - **Normalização unificada e CLI (`src/build_benchmark.py`)**: função `normalize_etymon` (NFKD + remoção de diacríticos/apóstrofos), reativação do fallback `_rule_based_ipa_pt` e adição de CLI via `argparse`.
  - **Recuperação em 4 visões e segurança de memória no Windows (`config.py`, `src/phonetic_comparison.py`)**: `PHONETIC_TOP_K_PER_LANG = 30`, `PHONETIC_COARSE_PER_LANG = 260`, unificação de africadas (`d͡ʒ`/`dʒ`->`ʤ`, `t͡ʃ`/`tʃ`->`ʧ`), propagação da poda `al-` árabe nas distâncias de Dolgopolsky/consonantais/ponderadas, e adição de índice invertido lexical sobre glosas com estruturas compactas (`array('H')`/`array('I')`) e metadados mantidos no processo pai (`workers=min(2)`), eliminando `MemoryError` no `spawn` do Windows.
  - **Reranker 26-features + Cross-Candidate Self-Attention + Calibrador 6D (`src/train_reranker.py`, `src/evaluate_experiments.py`)**: expansão para 26 *features* escalares (adicionando `gloss_jaccard`, `log_num_senses_foreign`, `sim_def_gap_top5`, `dist_panphon_gap_top5`), bloco residual `nn.TransformerEncoderLayer` (`use_self_attention=True`), calibrador logístico 6D (removendo incentivo a homógrafos vazios via `-ent5` e `sim_z_top10`) e inclusão do Experimento #10 selecionado estritamente por validação.
  - **Dashboard e Testes (`src/analysis.py`, `notebooks/visualizacao_interativa.ipynb`, `tests/test_pipeline.py`)**: escape XSS `esc(s)`, filtros `<select>` por língua/confiança e integração de gráficos no `dashboard.html`; expansão da suíte para **35 testes** (`py -m pytest -v`: **`35 passed, 1 warning in 32.18s`**).
- **Reexecução completa do pipeline (Iteração 4)**:
  - **Corpus e Benchmark**: `592` lemas PT limpos (`pt_unknown_clean.csv`); `912.341` lemas estrangeiros (`353.170` com IPA válido; `Old Tupi 961`, `Arabic 17.214`); benchmark estratificado de `621` palavras (`train=374`, `val=123`, `test=124`; cobertura de étimo `95,8%`) + `60` negativos.
  - **Estudo de Ablação (10 modelos, Holdout Test `n=124`)**:
    - *Oracle Recall* do pool: **`80,65%`** (`Arabic` saltou de `10,0%` para **`44,4%`**, `Spanish`/`Italian` `100,0%`, `Latin` `91,7%`, `Yoruba` `100,0%`; vs legado `16,94%`).
    - Vencedor em validação: `#10 Self-Attention + Fused` (`val_score = 0,4030`, `Acc@1 = 40,65%`, `F1 = 0,3411`, `MRR = 0,4871`, `T = 1,00`, `high >= 0,440`, `low < 0,269`). No teste cego: `Acc@1 = 34,68%`, `Acc@5 = 75,81%`, **`Acc@10 = 88,71%`**, **`Etymon R@10 = 74,19%`**, `MRR = 0,4284`, `Macro-F1 = 0,2457`.
    - `#8 Features-Only` no teste cego: **`Acc@1 = 38,71%`**, **`Acc@5 = 79,03%`**, **`Etymon R@1 = 34,68%`**, **`Etymon R@5 = 66,94%`**, **`MRR = 0,4791`**, **`Macro-F1 = 0,2811`** (vs Legado `MRR = 0,1104`).
    - Calibração 6D: acertos mediana `0,398` vs erros `0,303` vs negativos `0,313` (`61,7%` dos negativos `< 0,440`).
  - **Inferência Final (`592` palavras)**: `262 Alta`, `103 Média`, `227 Baixa (Incerta)` (`média 0,4124`, `mediana 0,3775`), 11 línguas ativas e 11 campos semânticos populados (`Outros = 176`).
- **Relatório Técnico LaTeX e Exportação PDF**:
  - Reescrito `relatorio.tex` completo com metodologia, equações, 10 experimentos e estudos de caso da Iteração 4.
  - Compilado localmente com MiKTeX (`pdflatex` + `bibtex` + `pdflatex` x2) após corrigir separador `\AuthorBreak`, opção `expansion=false` em `microtype` e tipografia em tabelas: **`relatorio.pdf` gerado com 13 páginas (1.523.882 bytes), zero erros fatais e zero citações/referências indefinidas**.
- **Organização LaTeX e versionamento**:
  - Os arquivos LaTeX (`latex/relatorio.tex`, `latex/relatorio.pdf`, `latex/apresentacao.tex`, `latex/references.bib` e `latex/relatorio_template.txt`) foram organizados na pasta `latex/` e versionados em `master` juntamente com `LOG_ACOES.md`, mantendo no `.gitignore` apenas os arquivos auxiliares de compilação (`*.aux`, `*.bbl`, `*.blg`, `*.log`, `*.out`, `*.toc`).
  