"""
Fase 4 — Pipeline completo: da coleta ao dataset final.

Orquestra todas as fases:
1. Coleta de dados (PT e estrangeiro)
2. Comparação fonética (Top-K candidatas)
3. Comparação semântica (re-rankeamento por embeddings / definições / reranker neural)
4. Montagem do dataset final com todas as colunas e métricas de validação
"""

import sentencepiece  # noqa: F401  # Deve vir antes de pandas/torch no Windows
import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    PT_WORDS_CSV,
    PT_UNKNOWN_CLEAN_CSV,
    FOREIGN_WORDS_CSV,
    PHONETIC_RESULTS_CSV,
    SEMANTIC_RESULTS_CSV,
    FINAL_DATASET_CSV,
    FINAL_DATASET_XLSX,
    PHONETIC_TOP_K,
    USE_COMBINED_SCORE,
    ALPHA,
    BETA,
    VALIDATION_WORDS,
    normalize_language_name,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Score Combinado
# ─────────────────────────────────────────────────────────────────────────────

def compute_combined_score(
    distancia_fonetica: float,
    similaridade_semantica: float,
    max_distancia_fonetica: float = 50.0,
    alpha: float = ALPHA,
    beta: float = BETA,
) -> float:
    """
    Score combinado: α * (1 - dist_fon_norm) + β * sim_sem

    A distância fonética é normalizada para [0, 1] dividindo pelo max observado.
    A similaridade semântica em [-1, 1] é mapeada para [0, 1].
    Resultado: valor entre 0 e (alpha + beta) (maior = melhor candidata).
    """
    if distancia_fonetica == float("inf"):
        fon_norm = 0.0
    else:
        denom = max_distancia_fonetica if max_distancia_fonetica > 0 else 1.0
        fon_norm = 1.0 - min(float(distancia_fonetica) / denom, 1.0)

    sem_norm = (float(similaridade_semantica) + 1.0) / 2.0
    return alpha * fon_norm + beta * sem_norm


# ─────────────────────────────────────────────────────────────────────────────
# Carregamento e Seleção de Palavras PT
# ─────────────────────────────────────────────────────────────────────────────

def load_pt_words(
    csv_path: Path = PT_WORDS_CSV,
    mode: str = "real",
) -> pd.DataFrame:
    """
    Carrega o dataset de palavras PT e filtra conforme o objetivo:
    - 'test': palavras COM 'origem_imediata' definida, para testar/validar o pipeline.
    - 'real': palavras SEM 'origem_imediata' (origem desconhecida de verdade).
    - 'all': todas as palavras do CSV sem filtro.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    df["fonetica_ipa"] = df["fonetica_ipa"].fillna("")

    total_words = len(df)
    if "origem_imediata" not in df.columns:
        logger.info(f"Carregadas {total_words} palavras de {csv_path} (sem coluna 'origem_imediata').")
        return df

    origem_clean = df["origem_imediata"].fillna("").astype(str).str.strip()
    is_defined = origem_clean != ""

    if mode == "test":
        filtered_df = df[is_defined].copy()
        logger.info(
            f"[MODO TESTE/VALIDAÇÃO] Selecionadas {len(filtered_df)}/{total_words} palavras "
            "com 'origem_imediata' definida."
        )
        return filtered_df
    elif mode == "real":
        filtered_df = df[~is_defined].copy()
        logger.info(
            f"[MODO PROCESSAMENTO REAL] Selecionadas {len(filtered_df)}/{total_words} palavras "
            "sem 'origem_imediata'."
        )
        return filtered_df
    elif mode == "all":
        logger.info(f"[MODO TODAS] Usando todas as {total_words} palavras do CSV.")
        return df
    else:
        raise ValueError(f"Modo inválido: '{mode}'. Use 'real', 'test' ou 'all'.")


# ─────────────────────────────────────────────────────────────────────────────
# Montagem do Dataset Final
# ─────────────────────────────────────────────────────────────────────────────

def build_final_dataset(
    semantic_results: list[dict],
    pt_words_df: pd.DataFrame,
    use_combined_score: bool = USE_COMBINED_SCORE,
    alpha: float = ALPHA,
    beta: float = BETA,
    top_n_json: int = 10,
) -> pd.DataFrame:
    """
    Monta o dataset final a partir dos resultados semânticos/reranker + dados PT originais.

    Quando `use_combined_score=True`, calcula o score combinado para TODAS as
    candidatas e reordena antes de selecionar a melhor (Top-1).
    """
    pt_definitions = {}
    pt_origens = {}
    pt_pos = {}
    if "definicao" in pt_words_df.columns:
        for _, row in pt_words_df.iterrows():
            pt_definitions[row["palavra"]] = "" if pd.isna(row.get("definicao")) else str(row.get("definicao", ""))
    if "pos" in pt_words_df.columns:
        for _, row in pt_words_df.iterrows():
            pt_pos[row["palavra"]] = "" if pd.isna(row.get("pos")) else str(row.get("pos", ""))
    has_origem_col = ("origem_imediata" in pt_words_df.columns) or any("origem_imediata" in e for e in semantic_results)
    if "origem_imediata" in pt_words_df.columns:
        for _, row in pt_words_df.iterrows():
            orig = row.get("origem_imediata", "")
            pt_origens[row["palavra"]] = "" if pd.isna(orig) else str(orig).strip()

    all_distances = []
    for entry in semantic_results:
        for cand in entry.get("candidatas_semanticas", []):
            d = cand.get("distancia_fonetica", float("inf"))
            if d != float("inf") and pd.notna(d):
                all_distances.append(float(d))
    max_dist = max(all_distances) if all_distances else 1.0

    has_def_estrangeira = any(
        "definicao_estrangeira" in c
        for e in semantic_results
        for c in e.get("candidatas_semanticas", [])
    )
    has_sim_def = any(
        "similaridade_definicao" in c
        for e in semantic_results
        for c in e.get("candidatas_semanticas", [])
    )
    has_reranker = any(
        "score_reranker" in c
        for e in semantic_results
        for c in e.get("candidatas_semanticas", [])
    )
    has_confianca = any("confianca" in e for e in semantic_results)

    rows = []
    for entry in semantic_results:
        pt_word = entry["palavra_pt"]
        pt_ipa = entry.get("fonetica_pt", "")
        candidates = [dict(c) for c in entry.get("candidatas_semanticas", [])]

        if use_combined_score and candidates:
            for cand in candidates:
                sim_val = cand.get("similaridade_definicao", cand.get("similaridade_semantica", 0.0))
                dist_val = cand.get("distancia_fonetica", float("inf"))
                cand["score_combinado"] = round(
                    compute_combined_score(
                        dist_val,
                        sim_val,
                        max_distancia_fonetica=max_dist,
                        alpha=alpha,
                        beta=beta,
                    ),
                    4,
                )
            candidates.sort(key=lambda x: x["score_combinado"], reverse=True)

        best = candidates[0] if candidates else {}

        row = {
            "palavra_pt": pt_word,
            "fonetica_pt": pt_ipa,
            "definicao_pt": pt_definitions.get(pt_word, entry.get("definicao_pt", "")),
            "palavra_estrangeira": best.get("palavra_estrangeira", ""),
            "fonetica_estrangeira": best.get("fonetica_estrangeira", ""),
            "lingua_origem": best.get("lingua_origem", ""),
            "distancia_fonetica": best.get("distancia_fonetica", ""),
            "similaridade_semantica": best.get("similaridade_semantica", ""),
        }

        if has_def_estrangeira:
            row["definicao_estrangeira"] = best.get("definicao_estrangeira", "")
        if pt_pos or "pos_pt" in entry:
            row["pos_pt"] = pt_pos.get(pt_word, entry.get("pos_pt", ""))
            row["pos_estrangeira"] = best.get("pos_estrangeira", "")
        if has_sim_def:
            row["similaridade_definicao"] = best.get("similaridade_definicao", "")
        if has_reranker:
            row["score_reranker"] = best.get("score_reranker", "")
        if has_confianca:
            row["confianca"] = entry.get("confianca", "")
            row["status_confianca"] = entry.get("status_confianca", "")
        if has_origem_col:
            row["origem_imediata"] = pt_origens.get(pt_word, entry.get("origem_imediata", ""))
        if use_combined_score and best:
            row["score_combinado"] = best["score_combinado"]

        clean_top10 = [
            {k: v for k, v in c.items() if not k.startswith("_")}
            for c in candidates[:top_n_json]
        ]
        row["top10_candidatas"] = json.dumps(clean_top10, ensure_ascii=False)
        rows.append(row)

    df = pd.DataFrame(rows)
    logger.info(f"Dataset final montado: {len(df)} linhas, {len(df.columns)} colunas")
    return df


def save_final_dataset(
    df: pd.DataFrame,
    csv_path: Path = FINAL_DATASET_CSV,
    xlsx_path: Optional[Path] = FINAL_DATASET_XLSX,
) -> tuple[Path, Optional[Path]]:
    """Salva o dataset final em CSV e opcionalmente XLSX."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(csv_path, index=False, encoding="utf-8")
    logger.info(f"CSV final salvo: {csv_path}")

    xlsx_out = None
    if xlsx_path:
        try:
            df.to_excel(xlsx_path, index=False, engine="openpyxl")
            xlsx_out = xlsx_path
            logger.info(f"Excel final salvo: {xlsx_path}")
        except ImportError:
            logger.warning("openpyxl não instalado — pulando exportação XLSX.")

    return csv_path, xlsx_out


# ─────────────────────────────────────────────────────────────────────────────
# Validação
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_on_validation_set(
    df: pd.DataFrame,
    validation_words: Optional[dict] = None,
) -> dict:
    """
    Avalia o pipeline no subset de validação (via 'origem_imediata' ou dicionário explícito).
    Calcula Accuracy@1, @5 e @10.
    """
    has_origem_col = "origem_imediata" in df.columns
    test_rows = (
        df[df["origem_imediata"].notna() & (df["origem_imediata"].astype(str).str.strip() != "")]
        if has_origem_col
        else pd.DataFrame()
    )

    if not test_rows.empty and validation_words is None:
        total = 0
        correct_at_1 = 0
        correct_at_5 = 0
        correct_at_10 = 0
        details = []

        for _, row in test_rows.iterrows():
            word = row["palavra_pt"]
            expected_raw = str(row["origem_imediata"]).strip()
            expected_canonical = normalize_language_name(expected_raw)

            total += 1
            top1_raw = str(row.get("lingua_origem", "")).strip()
            top1_canonical = normalize_language_name(top1_raw)

            candidates_json = row.get("top10_candidatas", "[]")
            try:
                candidates = json.loads(candidates_json)
            except (json.JSONDecodeError, TypeError):
                candidates = []

            candidate_langs = [
                normalize_language_name(c.get("lingua_origem", ""))
                for c in candidates
            ]

            match_1 = (top1_canonical == expected_canonical) and (expected_canonical != "")
            match_5 = (expected_canonical in candidate_langs[:5]) and (expected_canonical != "")
            match_10 = (expected_canonical in candidate_langs[:10]) and (expected_canonical != "")

            if match_1:
                correct_at_1 += 1
            if match_5:
                correct_at_5 += 1
            if match_10:
                correct_at_10 += 1

            details.append({
                "palavra": word,
                "origem_imediata_esperada": expected_raw,
                "top1_previsto": top1_raw,
                "acertou_top1": match_1,
                "acertou_top5": match_5,
                "acertou_top10": match_10,
            })

        metrics = {
            "total_validation_words": total,
            "accuracy_at_1": correct_at_1 / total if total > 0 else 0.0,
            "accuracy_at_5": correct_at_5 / total if total > 0 else 0.0,
            "accuracy_at_10": correct_at_10 / total if total > 0 else 0.0,
            "correct_at_1": correct_at_1,
            "correct_at_5": correct_at_5,
            "correct_at_10": correct_at_10,
            "fonte_validacao": "origem_imediata",
            "detalhes": details,
        }

        logger.info("=== Resultados de Validação (via 'origem_imediata') ===")
        logger.info(f"  Total palavras avaliadas: {total}")
        logger.info(f"  Accuracy@1:  {metrics['accuracy_at_1']:.1%}  ({correct_at_1}/{total})")
        logger.info(f"  Accuracy@5:  {metrics['accuracy_at_5']:.1%}  ({correct_at_5}/{total})")
        logger.info(f"  Accuracy@10: {metrics['accuracy_at_10']:.1%}  ({correct_at_10}/{total})")
        return metrics

    val_dict = validation_words if validation_words is not None else VALIDATION_WORDS

    if validation_words is None and not any(w in df["palavra_pt"].values for w in val_dict):
        logger.info("Nenhuma palavra de validação encontrada no dataset (modo inferência real). Validação pulada.")
        return {
            "total_validation_words": 0,
            "accuracy_at_1": 0.0,
            "accuracy_at_5": 0.0,
            "accuracy_at_10": 0.0,
            "correct_at_1": 0,
            "correct_at_5": 0,
            "correct_at_10": 0,
            "fonte_validacao": "none (real_inference_mode)",
            "detalhes": [],
        }

    total = 0
    correct_at_1 = 0
    correct_at_5 = 0
    correct_at_10 = 0

    for word, expected in val_dict.items():
        row = df[df["palavra_pt"] == word]
        if row.empty:
            logger.warning(f"Palavra de validação '{word}' não encontrada no dataset.")
            continue

        total += 1
        expected_lang = normalize_language_name(expected["origin"])
        top1_lang = normalize_language_name(row.iloc[0].get("lingua_origem", ""))
        if top1_lang == expected_lang:
            correct_at_1 += 1

        candidates_json = row.iloc[0].get("top10_candidatas", "[]")
        try:
            candidates = json.loads(candidates_json)
        except (json.JSONDecodeError, TypeError):
            candidates = []

        candidate_langs = [normalize_language_name(c.get("lingua_origem", "")) for c in candidates]
        if expected_lang in candidate_langs[:5]:
            correct_at_5 += 1
        if expected_lang in candidate_langs[:10]:
            correct_at_10 += 1

    metrics = {
        "total_validation_words": total,
        "accuracy_at_1": correct_at_1 / total if total > 0 else 0.0,
        "accuracy_at_5": correct_at_5 / total if total > 0 else 0.0,
        "accuracy_at_10": correct_at_10 / total if total > 0 else 0.0,
        "correct_at_1": correct_at_1,
        "correct_at_5": correct_at_5,
        "correct_at_10": correct_at_10,
        "fonte_validacao": "validation_words_dict",
    }

    logger.info("=== Resultados de Validação ===")
    logger.info(f"  Total palavras avaliadas: {total}")
    logger.info(f"  Accuracy@1:  {metrics['accuracy_at_1']:.1%}  ({correct_at_1}/{total})")
    logger.info(f"  Accuracy@5:  {metrics['accuracy_at_5']:.1%}  ({correct_at_5}/{total})")
    logger.info(f"  Accuracy@10: {metrics['accuracy_at_10']:.1%}  ({correct_at_10}/{total})")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Completo
# ─────────────────────────────────────────────────────────────────────────────

def run_full_pipeline(
    skip_download: bool = False,
    skip_phonetic: bool = False,
    skip_semantic: bool = False,
    validate_only: bool = False,
    mode: Optional[str] = None,
    download_strategy: str = "per-language",
    use_combined_score: bool = USE_COMBINED_SCORE,
    alpha: float = ALPHA,
    beta: float = BETA,
    top_k: int = PHONETIC_TOP_K,
    semantic_method: str = "contrastive_def",
    use_reranker: bool = False,
    reranker_path: Optional[Path] = None,
    pt_csv_path: Optional[Path] = None,
    strict_unknown: bool = True,
):
    """
    Executa o pipeline completo de ponta a ponta.
    """
    from config import PHONETIC_COARSE_PER_LANG, PHONETIC_TOP_K_PER_LANG, RERANKER_MODEL_PATH
    from src.data_collection import (
        download_kaikki_pt,
        extract_unknown_origin_words,
        save_pt_words_csv,
    )
    from src.foreign_dataset_builder import (
        download_kaikki_all,
        download_kaikki_by_language,
        extract_foreign_words_from_file,
        extract_foreign_words_from_global_dump,
        save_foreign_words_csv,
    )
    from src.phonetic_comparison import (
        compute_phonetic_candidates_stratified,
        compute_phonetic_top_k,
        load_phonetic_results,
        save_phonetic_results,
    )
    from src.semantic_comparison import (
        ModelManager,
        rerank_candidates_semantic,
        save_semantic_results,
    )

    if mode is None:
        mode = "test" if validate_only else "real"

    target_pt_csv = pt_csv_path or (PT_UNKNOWN_CLEAN_CSV if (strict_unknown and PT_UNKNOWN_CLEAN_CSV.exists()) else PT_WORDS_CSV)

    # ── Fase 1a: Dataset PT ──
    print("\n" + "=" * 60)
    print("FASE 1a: Coleta e seleção de palavras PT")
    print("=" * 60)

    if not target_pt_csv.exists() or not skip_download:
        if not skip_download:
            download_kaikki_pt()
        pt_words = extract_unknown_origin_words(strict_unknown=strict_unknown)
        save_pt_words_csv(pt_words, output_path=target_pt_csv)

    pt_words_df = load_pt_words(target_pt_csv, mode=mode)
    print(f"  → {len(pt_words_df)} palavras PT selecionadas (modo '{mode}') de {target_pt_csv.name}")

    # ── Fase 1b: Dataset Estrangeiro ──
    print("\n" + "=" * 60)
    print("FASE 1b: Construção do dataset estrangeiro")
    print("=" * 60)

    if FOREIGN_WORDS_CSV.exists() and skip_download:
        logger.info(f"Usando CSV estrangeiro existente: {FOREIGN_WORDS_CSV}")
        foreign_df = pd.read_csv(FOREIGN_WORDS_CSV, encoding="utf-8")
    else:
        from config import TARGET_LANGUAGES, RAW_DIR

        if download_strategy == "global-dump":
            if not skip_download:
                download_kaikki_all()
            all_foreign = extract_foreign_words_from_global_dump(target_languages=TARGET_LANGUAGES)
        else:
            all_foreign = []
            for lang in sorted(TARGET_LANGUAGES):
                if not skip_download:
                    jsonl_path = download_kaikki_by_language(lang)
                    if jsonl_path is None:
                        continue
                else:
                    jsonl_path = RAW_DIR / f"kaikki_{lang.lower().replace(' ', '_')}.jsonl"
                    if not jsonl_path.exists():
                        continue
                all_foreign.extend(extract_foreign_words_from_file(jsonl_path, lang))

        save_foreign_words_csv(all_foreign)
        foreign_df = pd.read_csv(FOREIGN_WORDS_CSV, encoding="utf-8")

    foreign_df["fonetica_ipa"] = foreign_df["fonetica_ipa"].fillna("")
    print(f"  → {len(foreign_df)} palavras estrangeiras")

    # ── Fase 2: Comparação Fonética ──
    print("\n" + "=" * 60)
    print("FASE 2: Comparação fonética (PanPhon)")
    print("=" * 60)

    if skip_phonetic and PHONETIC_RESULTS_CSV.exists():
        logger.info(f"Usando resultados fonéticos existentes: {PHONETIC_RESULTS_CSV}")
        phonetic_results = load_phonetic_results()
    else:
        if use_reranker or semantic_method == "contrastive_def":
            phonetic_results = compute_phonetic_candidates_stratified(
                pt_words_df,
                foreign_df,
                top_k_per_lang=PHONETIC_TOP_K_PER_LANG,
                coarse_per_lang=PHONETIC_COARSE_PER_LANG,
            )
        else:
            phonetic_results = compute_phonetic_top_k(pt_words_df, foreign_df, top_k=top_k)
        save_phonetic_results(phonetic_results)

    print(f"  → {len(phonetic_results)} palavras com candidatas fonéticas")

    # ── Fase 3: Comparação Semântica (+ Reranker Neural opcional) ──
    print("\n" + "=" * 60)
    print("FASE 3: Comparação semântica (Embeddings)")
    print("=" * 60)

    if skip_semantic and SEMANTIC_RESULTS_CSV.exists() and not use_reranker:
        logger.info(f"Usando resultados semânticos existentes: {SEMANTIC_RESULTS_CSV}")
        semantic_df = pd.read_csv(SEMANTIC_RESULTS_CSV, encoding="utf-8")
        semantic_results = []
        for _, row in semantic_df.iterrows():
            cands = json.loads(row.get("candidatas_json", "[]"))
            item = {
                "palavra_pt": row["palavra_pt"],
                "fonetica_pt": row.get("fonetica_pt", ""),
                "candidatas_semanticas": cands,
            }
            if "origem_imediata" in row and pd.notna(row["origem_imediata"]):
                item["origem_imediata"] = str(row["origem_imediata"]).strip()
            semantic_results.append(item)
    else:
        mm = ModelManager()
        semantic_results = rerank_candidates_semantic(
            phonetic_results,
            model_manager=mm,
            method=semantic_method,
            return_embeddings=use_reranker,
        )
        if use_reranker:
            from src.train_reranker import apply_reranker, load_reranker_bundle
            ckpt_path = reranker_path or RERANKER_MODEL_PATH
            logger.info(f"Aplicando Reranker Neural treinado: {ckpt_path}")
            bundle = load_reranker_bundle(ckpt_path)
            semantic_results = apply_reranker(semantic_results, bundle)
        save_semantic_results(semantic_results)

    print(f"  → {len(semantic_results)} palavras com candidatas semânticas")

    # ── Fase 4: Dataset Final ──
    print("\n" + "=" * 60)
    print("FASE 4: Montagem do dataset final")
    print("=" * 60)

    final_df = build_final_dataset(
        semantic_results,
        pt_words_df,
        use_combined_score=use_combined_score,
        alpha=alpha,
        beta=beta,
    )
    csv_path, xlsx_path = save_final_dataset(final_df)

    print(f"  → Dataset final: {csv_path}")
    if xlsx_path:
        print(f"  → Excel: {xlsx_path}")

    # ── Validação ──
    print("\n" + "=" * 60)
    print("VALIDAÇÃO")
    print("=" * 60)

    metrics = evaluate_on_validation_set(final_df)
    print("\n" + "=" * 60)
    print("✅ PIPELINE CONCLUÍDO COM SUCESSO")
    print("=" * 60)

    return final_df, metrics


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Pipeline completo de descoberta etimológica")
    parser.add_argument("--skip-download", action="store_true", help="Pular download de dados")
    parser.add_argument("--skip-phonetic", action="store_true", help="Usar resultados fonéticos salvos")
    parser.add_argument("--skip-semantic", action="store_true", help="Usar resultados semânticos salvos")
    parser.add_argument("--validate-only", action="store_true", help="Rodar apenas no subset de validação")
    parser.add_argument("--mode", choices=["real", "test", "all"], default=None)
    parser.add_argument("--all-words", action="store_true", help="Equivalente a --mode all")
    parser.add_argument("--download-strategy", choices=["per-language", "global-dump"], default="per-language")
    parser.add_argument("--use-combined-score", action="store_true", help="Reordenar pelo score combinado fonético + semântico")
    parser.add_argument("--alpha", type=float, default=ALPHA, help="Peso fonético do score combinado")
    parser.add_argument("--beta", type=float, default=BETA, help="Peso semântico do score combinado")
    parser.add_argument("--top-k", type=int, default=PHONETIC_TOP_K, help="Número de candidatas fonéticas")
    parser.add_argument("--semantic-method", choices=["contrastive_def", "centered_word", "legacy_word"], default="contrastive_def")
    parser.add_argument("--use-reranker", action="store_true", help="Aplicar Reranker Neural PyTorch calibrado")
    parser.add_argument("--reranker-path", type=str, default=None, help="Caminho para checkpoint do reranker")
    parser.add_argument("--pt-csv", type=str, default=None, help="Caminho customizado do CSV de palavras PT")
    args = parser.parse_args()

    mode = "all" if args.all_words else args.mode
    run_full_pipeline(
        skip_download=args.skip_download,
        skip_phonetic=args.skip_phonetic,
        skip_semantic=args.skip_semantic,
        validate_only=args.validate_only,
        mode=mode,
        download_strategy=args.download_strategy,
        use_combined_score=args.use_combined_score,
        alpha=args.alpha,
        beta=args.beta,
        top_k=args.top_k,
        semantic_method=args.semantic_method,
        use_reranker=args.use_reranker,
        reranker_path=Path(args.reranker_path) if args.reranker_path else None,
        pt_csv_path=Path(args.pt_csv) if args.pt_csv else None,
    )


if __name__ == "__main__":
    main()
