"""
Fase 5b — Suite de Avaliação, Ablation Study, Análise de Erros e Calibração.

Executa de forma reproduzível:
- Comparação fonética estratificada sobre o benchmark gold-standard e controles negativos.
- Avaliação de todos os baselines e variantes (Random, Ortográfico, PanPhon Puro,
  Semântico Puro, Legado XLM-R, XLM-R/AfroXLMR Centrado, E5 Definições, Score
  Combinado Calibrado, Reranker Neural Features-Only e Reranker Neural Fused).
- Métricas completas em holdout `test`: Lang Acc@1/@5/@10, Etymon Recall@1/@5/@10,
  MRR e Macro-F1 por língua.
- Calibração de confiança (positivos vs. erros vs. controles negativos fora do escopo).
- Exportação de tabelas (`ablation_results.csv`, `per_language_metrics.csv`,
  `error_analysis_val.csv`) e gráficos (`ablation_comparacao.png`,
  `matriz_confusao_linguas.png`, `calibracao_confianca.png`).
"""

import sentencepiece  # noqa: F401  # Deve vir antes de pandas/torch no Windows
import json
import logging
import random
from pathlib import Path
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    BENCHMARK_CSV,
    BENCHMARK_NEG_CSV,
    EXPERIMENTS_DIR,
    FINAL_DIR,
    FOREIGN_WORDS_CSV,
    MODELS_DIR,
    PHONETIC_COARSE_PER_LANG,
    PHONETIC_TOP_K_PER_LANG,
    PROCESSED_DIR,
    RERANKER_MODEL_PATH,
)
from src.build_benchmark import normalize_etymon
from src.phonetic_comparison import (
    compute_phonetic_candidates_stratified,
    load_phonetic_results,
    save_phonetic_results,
)
from src.semantic_comparison import (
    ModelManager,
    rerank_candidates_semantic,
)
from src.train_reranker import (
    _imputed_ortho,
    _plot_training_curve,
    apply_reranker,
    find_target_candidate_index,
    train_reranker_ensemble,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Métricas de Avaliação
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_predictions(
    entries: list[dict],
    method_name: str,
    candidate_key: str = "candidatas_semanticas",
) -> tuple[dict, pd.DataFrame, list[dict]]:
    """
    Avalia uma lista de entradas preditas contra `lingua_origem_real` e `etimo_real`.
    Retorna (resumo_dict, df_por_lingua, lista_detalhes).
    """
    total = 0
    l1 = l5 = l10 = 0
    e1 = e5 = e10 = 0
    rr_sum = 0.0
    pool_ety_hits = 0

    y_true = []
    y_pred = []
    details = []

    for entry in entries:
        cands = entry.get(candidate_key, entry.get("top_k_candidatas", []))
        real_lang = str(entry.get("lingua_origem_real", "")).strip()
        real_ety = normalize_etymon(str(entry.get("etimo_real", "")))
        if not real_lang:
            continue

        total += 1
        y_true.append(real_lang)

        if not cands:
            y_pred.append("NONE")
            details.append({
                "palavra_pt": entry["palavra_pt"],
                "lingua_real": real_lang,
                "etimo_real": entry.get("etimo_real", ""),
                "pred_word": "",
                "pred_lang": "",
                "acertou_lang1": False,
                "acertou_etimo1": False,
                "etimo_no_pool": False,
                "definicao_pt": entry.get("definicao_pt", ""),
                "definicao_pred": "",
                "confianca": 0.0,
            })
            continue

        langs = [str(c.get("lingua_origem", "")).strip() for c in cands]
        etys = [normalize_etymon(str(c.get("palavra_estrangeira", ""))) for c in cands]

        pred_lang = langs[0]
        pred_ety = etys[0]
        y_pred.append(pred_lang)

        hit_l1 = pred_lang == real_lang
        hit_l5 = real_lang in langs[:5]
        hit_l10 = real_lang in langs[:10]
        l1 += int(hit_l1)
        l5 += int(hit_l5)
        l10 += int(hit_l10)

        exact_ranks = [
            rank for rank, (lg, et) in enumerate(zip(langs, etys), start=1)
            if lg == real_lang and et == real_ety
        ]
        if exact_ranks:
            pool_ety_hits += 1
            best_rank = exact_ranks[0]
            rr_sum += 1.0 / best_rank
            if best_rank == 1:
                e1 += 1
            if best_rank <= 5:
                e5 += 1
            if best_rank <= 10:
                e10 += 1

        details.append({
            "palavra_pt": entry["palavra_pt"],
            "lingua_real": real_lang,
            "etimo_real": entry.get("etimo_real", ""),
            "pred_word": cands[0].get("palavra_estrangeira", ""),
            "pred_lang": pred_lang,
            "acertou_lang1": hit_l1,
            "acertou_etimo1": bool(exact_ranks and exact_ranks[0] == 1),
            "etimo_no_pool": bool(exact_ranks),
            "etimo_rank_pool": exact_ranks[0] if exact_ranks else -1,
            "dist_fonetica": cands[0].get("distancia_fonetica", None),
            "sim_def": cands[0].get("similaridade_definicao", cands[0].get("similaridade_semantica", None)),
            "definicao_pt": entry.get("definicao_pt", ""),
            "definicao_pred": cands[0].get("definicao_estrangeira", ""),
            "confianca": entry.get("confianca", cands[0].get("prob_reranker", None)),
        })

    # Métricas por língua e Macro-F1
    all_langs = sorted(set(y_true))
    per_lang_rows = []
    f1_vals = []
    for lang in all_langs:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lang and p == lang)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lang and p == lang)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lang and p != lang)
        sup = sum(1 for t in y_true if t == lang)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_vals.append(f1)

        lang_details = [d for d in details if d["lingua_real"] == lang]
        ety_r1_l = sum(1 for d in lang_details if d["acertou_etimo1"]) / max(len(lang_details), 1)
        per_lang_rows.append({
            "metodo": method_name,
            "lingua": lang,
            "suporte": sup,
            "precision": round(prec, 4),
            "recall_acc1": round(rec, 4),
            "f1": round(f1, 4),
            "etymon_r1": round(ety_r1_l, 4),
        })

    summary = {
        "metodo": method_name,
        "total": total,
        "lang_acc_at_1": round(l1 / total, 4) if total else 0.0,
        "lang_acc_at_5": round(l5 / total, 4) if total else 0.0,
        "lang_acc_at_10": round(l10 / total, 4) if total else 0.0,
        "etymon_recall_at_1": round(e1 / total, 4) if total else 0.0,
        "etymon_recall_at_5": round(e5 / total, 4) if total else 0.0,
        "etymon_recall_at_10": round(e10 / total, 4) if total else 0.0,
        "etymon_pool_oracle": round(pool_ety_hits / total, 4) if total else 0.0,
        "mrr": round(rr_sum / total, 4) if total else 0.0,
        "macro_f1": round(float(np.mean(f1_vals)) if f1_vals else 0.0, 4),
    }

    return summary, pd.DataFrame(per_lang_rows), details


def _rerank_with_scorer(entries: list[dict], score_fn: Callable[[dict, dict], float]) -> list[dict]:
    """Reordena candidatas de cada entrada segundo `score_fn(entry, cand)` descendente."""
    out = []
    for entry in entries:
        cands = [dict(c) for c in entry.get("candidatas_semanticas", entry.get("top_k_candidatas", []))]
        cands.sort(key=lambda c: score_fn(entry, c), reverse=True)
        item = dict(entry)
        item["candidatas_semanticas"] = cands
        out.append(item)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Gráficos dos Experimentos
# ─────────────────────────────────────────────────────────────────────────────

def plot_ablation_comparison(ablation_df: pd.DataFrame, output_path: Path):
    """Gráfico comparativo de Lang Acc@1, Etymon R@1 e Macro-F1 entre métodos."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_p = ablation_df.copy()
    fig, ax = plt.subplots(figsize=(14, 7))

    y = np.arange(len(df_p))
    h = 0.25
    ax.barh(y + h, df_p["lang_acc_at_1"], height=h, label="Lang Acc@1", color="#4C72B0")
    ax.barh(y, df_p["etymon_recall_at_1"], height=h, label="Etymon Recall@1", color="#10B981")
    ax.barh(y - h, df_p["macro_f1"], height=h, label="Macro-F1", color="#DD8452")

    ax.set_yticks(y)
    ax.set_yticklabels(df_p["metodo"], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score (0.0 — 1.0)")
    ax.set_title("Ablation Study no Holdout Test — Evolução do Pipeline", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    for idx, row in df_p.iterrows():
        ax.text(row["lang_acc_at_1"] + 0.01, idx + h, f"{row['lang_acc_at_1']:.1%}", va="center", fontsize=8)
        ax.text(row["etymon_recall_at_1"] + 0.01, idx, f"{row['etymon_recall_at_1']:.1%}", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_confusion_matrix(details: list[dict], output_path: Path, title: str):
    """Gera matriz de confusão normalizada (língua real vs. língua predita)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_d = pd.DataFrame(details)
    if df_d.empty:
        return
    ct = pd.crosstab(df_d["lingua_real"], df_d["pred_lang"], normalize="index")
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(ct, annot=True, fmt=".2f", cmap="Blues", linewidths=0.4, ax=ax)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Língua Predita (Top-1)")
    ax.set_ylabel("Língua Real")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_confidence_calibration(
    test_details: list[dict],
    neg_entries: list[dict],
    conf_high: float,
    conf_low: float,
    output_path: Path,
):
    """Compara distribuição de confiança entre acertos, erros e controles negativos."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    acc_confs = [d["confianca"] for d in test_details if d["acertou_lang1"] and d["confianca"] is not None]
    err_confs = [d["confianca"] for d in test_details if (not d["acertou_lang1"]) and d["confianca"] is not None]
    neg_confs = [float(e.get("confianca", 0.0)) for e in neg_entries]

    fig, ax = plt.subplots(figsize=(11, 6))
    bins = np.linspace(0.0, 1.0, 25)
    if acc_confs:
        ax.hist(acc_confs, bins=bins, alpha=0.65, label=f"Acertos Test (n={len(acc_confs)}, med={np.median(acc_confs):.2f})", color="#10B981", density=True)
    if err_confs:
        ax.hist(err_confs, bins=bins, alpha=0.55, label=f"Erros Test (n={len(err_confs)}, med={np.median(err_confs):.2f})", color="#F59E0B", density=True)
    if neg_confs:
        ax.hist(neg_confs, bins=bins, alpha=0.55, label=f"Fora do Escopo / Negativos (n={len(neg_confs)}, med={np.median(neg_confs):.2f})", color="#EF4444", density=True)

    ax.axvline(conf_high, color="#059669", linestyle="--", linewidth=2, label=f"Limiar Alta ({conf_high:.2f})")
    ax.axvline(conf_low, color="#DC2626", linestyle=":", linewidth=2, label=f"Limiar Baixa ({conf_low:.2f})")
    ax.set_xlabel("Confiança Calibrada (Softmax / Temperatura)")
    ax.set_ylabel("Densidade")
    ax.set_title("Calibração de Confiança: Acertos vs. Erros vs. Controles Negativos", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Experimental Completo
# ─────────────────────────────────────────────────────────────────────────────

def run_experiments(
    benchmark_csv: Path = BENCHMARK_CSV,
    neg_csv: Path = BENCHMARK_NEG_CSV,
    foreign_csv: Path = FOREIGN_WORDS_CSV,
    phonetic_cache_csv: Path = PROCESSED_DIR / "benchmark_phonetic_stratified.csv",
    neg_phonetic_cache_csv: Path = PROCESSED_DIR / "benchmark_neg_phonetic.csv",
    skip_phonetic: bool = True,
    top_k_per_lang: int = PHONETIC_TOP_K_PER_LANG,
    coarse_per_lang: int = PHONETIC_COARSE_PER_LANG,
    epochs: int = 50,
):
    """Executa todo o ablation study e treina/avalia o Reranker Neural."""
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    bench_df = pd.read_csv(benchmark_csv, encoding="utf-8")
    neg_df = pd.read_csv(neg_csv, encoding="utf-8") if neg_csv.exists() else pd.DataFrame()
    foreign_df = pd.read_csv(foreign_csv, encoding="utf-8")
    foreign_df["fonetica_ipa"] = foreign_df["fonetica_ipa"].fillna("")

    # 1. Comparação fonética estratificada no benchmark (com cache intermediário)
    if skip_phonetic and phonetic_cache_csv.exists():
        logger.info(f"Carregando cache fonético do benchmark: {phonetic_cache_csv}")
        phonetic_all = load_phonetic_results(phonetic_cache_csv)
    else:
        phonetic_all = compute_phonetic_candidates_stratified(
            bench_df,
            foreign_df,
            top_k_per_lang=top_k_per_lang,
            coarse_per_lang=coarse_per_lang,
        )
        save_phonetic_results(phonetic_all, phonetic_cache_csv)

    if not neg_df.empty:
        if skip_phonetic and neg_phonetic_cache_csv.exists():
            neg_phonetic = load_phonetic_results(neg_phonetic_cache_csv)
        else:
            neg_phonetic = compute_phonetic_candidates_stratified(
                neg_df,
                foreign_df,
                top_k_per_lang=top_k_per_lang,
                coarse_per_lang=coarse_per_lang,
            )
            save_phonetic_results(neg_phonetic, neg_phonetic_cache_csv)
    else:
        neg_phonetic = []

    # 2. Enriquecimento semântico com E5 sobre definições (e captura dos embeddings para o reranker)
    mm = ModelManager()
    e5_all = rerank_candidates_semantic(
        phonetic_all,
        model_manager=mm,
        method="contrastive_def",
        return_embeddings=True,
    )
    neg_e5 = (
        rerank_candidates_semantic(neg_phonetic, model_manager=mm, method="contrastive_def", return_embeddings=True)
        if neg_phonetic
        else []
    )

    train_entries = [e for e in e5_all if e.get("split") == "train"]
    val_entries = [e for e in e5_all if e.get("split") == "val"]
    test_entries = [e for e in e5_all if e.get("split") == "test"]
    test_phonetic_only = [e for e in phonetic_all if e.get("split") == "test"]
    test_df = bench_df[bench_df["split"] == "test"].copy()

    logger.info(f"Splits do benchmark: train={len(train_entries)}, val={len(val_entries)}, test={len(test_entries)}")

    ablation_rows = []
    per_lang_dfs = []

    # Baseline 1: Random
    rng = random.Random(42)
    active_langs = sorted(foreign_df["lingua_origem"].dropna().unique())
    rand_entries = []
    for e in test_entries:
        rand_lang = rng.choice(active_langs)
        rand_entries.append({
            **e,
            "candidatas_semanticas": [{"palavra_estrangeira": "", "lingua_origem": rand_lang}],
        })
    s_rand, pl_rand, _ = evaluate_predictions(rand_entries, "1. Random Baseline")
    ablation_rows.append(s_rand)
    per_lang_dfs.append(pl_rand)

    # Baseline 2: Ortográfico Puro (Levenshtein)
    ortho_entries = _rerank_with_scorer(test_entries, lambda e, c: -float(c.get("distancia_ortografica", 1.0)))
    s_ort, pl_ort, _ = evaluate_predictions(ortho_entries, "2. Ortográfico Puro (Levenshtein)")
    ablation_rows.append(s_ort)
    per_lang_dfs.append(pl_ort)

    # Baseline 3: Fonético Puro (PanPhon)
    phon_entries = _rerank_with_scorer(test_entries, lambda e, c: -float(c.get("distancia_fonetica", 1.0)))
    s_fon, pl_fon, _ = evaluate_predictions(phon_entries, "3. Fonético Puro (PanPhon 26-dim)")
    ablation_rows.append(s_fon)
    per_lang_dfs.append(pl_fon)

    # Baseline 4: Semântico Puro (E5 Definições)
    s_sem, pl_sem, _ = evaluate_predictions(test_entries, "4. Semântico Puro (E5 Definições)")
    ablation_rows.append(s_sem)
    per_lang_dfs.append(pl_sem)

    # Baseline 5: Legado (PanPhon Top-10 Global + XLM-R/AfroXLMR palavra isolada)
    # Derivado exatamente do pool estratificado ordenando por distancia_fonetica_raw [:10] (sem brute-force)
    test_classic_ph = []
    for item in test_phonetic_only:
        cands_raw = sorted(
            item.get("top_k_candidatas", []),
            key=lambda c: float(c.get("distancia_fonetica_raw", c.get("distancia_fonetica", 999.0))),
        )
        test_classic_ph.append({
            **item,
            "top_k_candidatas": [dict(c) for c in cands_raw[:10]],
        })

    legacy_test = rerank_candidates_semantic(test_classic_ph, model_manager=mm, method="legacy_word")
    s_leg, pl_leg, _ = evaluate_predictions(legacy_test, "5. Legado (Top-10 Global + XLM-R Palavra)")
    ablation_rows.append(s_leg)
    per_lang_dfs.append(pl_leg)

    # Baseline 6: PanPhon Estratificado + XLM-R/AfroXLMR Centrado (palavra isolada)
    centered_test = rerank_candidates_semantic(test_phonetic_only, model_manager=mm, method="centered_word")
    s_cen, pl_cen, _ = evaluate_predictions(centered_test, "6. PanPhon Estratificado + XLM-R Centrado")
    ablation_rows.append(s_cen)
    per_lang_dfs.append(pl_cen)

    # Método 7: Score Combinado Calibrado via Grid Search em Validation (com imputação não-latina)
    best_weights = (0.5, 0.5, 0.25, 0.05)
    best_val_obj = -1.0
    for w_sem in (0.35, 0.5, 0.7):
        for w_fon in (0.35, 0.5, 0.75):
            for w_ort in (0.15, 0.35, 0.55):
                for w_pos in (0.0, 0.05):
                    val_comb = _rerank_with_scorer(
                        val_entries,
                        lambda e, c, ws=w_sem, wf=w_fon, wo=w_ort, wp=w_pos: (
                            ws * float(c.get("similaridade_definicao", 0.0))
                            + 0.15 * float(c.get("similaridade_palavra_def", 0.0))
                            - wf * float(c.get("distancia_fonetica", 1.0))
                            - wo * _imputed_ortho(c)[1]
                            + wp * float(c.get("pos_match", 0.0))
                        ),
                    )
                    sv, _, _ = evaluate_predictions(val_comb, "tmp")
                    obj = 0.5 * sv["mrr"] + 0.5 * sv["lang_acc_at_1"]
                    if obj > best_val_obj:
                        best_val_obj = obj
                        best_weights = (w_sem, w_fon, w_ort, w_pos)

    ws, wf, wo, wp = best_weights
    logger.info(f"Melhores pesos combinados na validação: w_sem={ws}, w_fon={wf}, w_ort={wo}, w_pos={wp}")
    comb_test = _rerank_with_scorer(
        test_entries,
        lambda e, c: (
            ws * float(c.get("similaridade_definicao", 0.0))
            + 0.15 * float(c.get("similaridade_palavra_def", 0.0))
            - wf * float(c.get("distancia_fonetica", 1.0))
            - wo * _imputed_ortho(c)[1]
            + wp * float(c.get("pos_match", 0.0))
        ),
    )
    s_comb, pl_comb, _ = evaluate_predictions(comb_test, f"7. Score Combinado Calibrado ({ws}/{wf}/{wo})")
    ablation_rows.append(s_comb)
    per_lang_dfs.append(pl_comb)

    # Método 8: Reranker Neural PyTorch (Features-Only, Ensemble 3 seeds)
    bundle_feat = train_reranker_ensemble(
        train_entries,
        val_entries,
        seeds=(42, 123, 777),
        use_emb_interaction=False,
        use_self_attention=False,
        weight_decay=5e-2,
        epochs=epochs,
        save_path=MODELS_DIR / "etymology_reranker_features_only.pt",
        plot_path=None,
    )
    feat_test = apply_reranker(test_entries, bundle_feat)
    s_rfeat, pl_rfeat, details_rfeat = evaluate_predictions(feat_test, "8. Reranker Neural PyTorch (Features-Only)")
    ablation_rows.append(s_rfeat)
    per_lang_dfs.append(pl_rfeat)

    # Método 9: Reranker Neural PyTorch (Fused Cross-Modal Low-Rank Gate, Ensemble 3 seeds)
    bundle_fused = train_reranker_ensemble(
        train_entries,
        val_entries,
        seeds=(42, 123, 777),
        use_emb_interaction=True,
        use_self_attention=False,
        weight_decay=5e-2,
        epochs=epochs,
        save_path=MODELS_DIR / "etymology_reranker_fused.pt",
        plot_path=None,
    )
    fused_test = apply_reranker(test_entries, bundle_fused)
    s_rfused, pl_rfused, details_rfused = evaluate_predictions(fused_test, "9. Reranker Neural PyTorch (Fused Cross-Modal)")
    ablation_rows.append(s_rfused)
    per_lang_dfs.append(pl_rfused)

    # Método 10: Reranker Neural PyTorch (Self-Attention + Fused Cross-Modal, Ensemble 3 seeds)
    bundle_attn = train_reranker_ensemble(
        train_entries,
        val_entries,
        seeds=(42, 123, 777),
        use_emb_interaction=True,
        use_self_attention=True,
        weight_decay=5e-2,
        epochs=epochs,
        save_path=MODELS_DIR / "etymology_reranker_attn_fused.pt",
        plot_path=None,
    )
    attn_test = apply_reranker(test_entries, bundle_attn)
    s_rattn, pl_rattn, details_rattn = evaluate_predictions(attn_test, "10. Reranker Neural PyTorch (Self-Attention + Fused)")
    ablation_rows.append(s_rattn)
    per_lang_dfs.append(pl_rattn)

    # Seleciona melhor modelo neural EXCLUSIVAMENTE pela métrica composta de validação
    # (priorizando Top-1 accuracy e equilíbrio Macro-F1 entre línguas, sem vazamento do Test)
    candidates_neural = [
        ("Features-Only", bundle_feat, pl_rfeat, details_rfeat),
        ("Fused Cross-Modal", bundle_fused, pl_rfused, details_rfused),
        ("Self-Attention + Fused", bundle_attn, pl_rattn, details_rattn),
    ]
    best_name, best_bundle, best_pl, best_test_details = None, None, None, None
    best_sel_score = -1e9
    for cname, cbundle, cpl, cdet in candidates_neural:
        vm = cbundle["val_metrics"]
        sel_sc = 0.50 * vm["lang_acc1"] + 0.30 * vm["macro_f1"] + 0.20 * vm["mrr"]
        logger.info(
            f"Val [{cname}]: score={sel_sc:.4f} "
            f"(acc1={vm['lang_acc1']:.4f}, f1={vm['macro_f1']:.4f}, mrr={vm['mrr']:.4f})"
        )
        if sel_sc > best_sel_score:
            best_sel_score = sel_sc
            best_name, best_bundle, best_pl, best_test_details = cname, cbundle, cpl, cdet

    import torch
    RERANKER_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v for k, v in best_bundle.items() if k not in ("model", "models")}, RERANKER_MODEL_PATH)
    _plot_training_curve(best_bundle["history"], FINAL_DIR / "reranker_training_curve.png")
    logger.info(f"Modelo vencedor salvo em {RERANKER_MODEL_PATH}: {best_name} (val_score={best_sel_score:.4f})")

    best_val_preds = apply_reranker(val_entries, best_bundle)
    _, _, val_details = evaluate_predictions(best_val_preds, f"Val ({best_name})")
    val_errors = [d for d in val_details if not d["acertou_lang1"]]
    pd.DataFrame(val_errors).to_csv(EXPERIMENTS_DIR / "error_analysis_val.csv", index=False, encoding="utf-8")

    neg_preds = apply_reranker(neg_e5, best_bundle) if neg_e5 else []
    if neg_preds:
        neg_confs = [float(e.get("confianca", 0.0)) for e in neg_preds]
        non_greek_confs = [float(e.get("confianca", 0.0)) for e in neg_preds if e.get("lingua_origem_real") != "Ancient Greek"]
        acc_confs = [d["confianca"] for d in best_test_details if d["acertou_lang1"] and d["confianca"] is not None]
        err_confs = [d["confianca"] for d in best_test_details if (not d["acertou_lang1"]) and d["confianca"] is not None]
        logger.info(
            f"Calibração: Acertos Test mediana={np.median(acc_confs):.3f} | "
            f"Erros Test mediana={np.median(err_confs) if err_confs else 0.0:.3f} | "
            f"Negativos (todos) mediana={np.median(neg_confs):.3f} | "
            f"Negativos (não-Grego) mediana={np.median(non_greek_confs) if non_greek_confs else 0.0:.3f} "
            f"(% abaixo de conf_high={best_bundle['conf_high']:.3f}: {np.mean(np.array(neg_confs) < best_bundle['conf_high']):.1%})"
        )

    # Salva tabelas consolidadas
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(EXPERIMENTS_DIR / "ablation_results.csv", index=False, encoding="utf-8")
    per_lang_df = pd.concat(per_lang_dfs, ignore_index=True)
    per_lang_df.to_csv(EXPERIMENTS_DIR / "per_language_metrics.csv", index=False, encoding="utf-8")
    pd.DataFrame(best_test_details).to_csv(EXPERIMENTS_DIR / "test_predictions_best.csv", index=False, encoding="utf-8")

    # Salva gráficos
    plot_ablation_comparison(ablation_df, FINAL_DIR / "ablation_comparacao.png")
    plot_confusion_matrix(best_test_details, FINAL_DIR / "matriz_confusao_linguas.png", f"Matriz de Confusão no Teste — Reranker ({best_name})")
    plot_confidence_calibration(
        best_test_details,
        neg_preds,
        conf_high=best_bundle["conf_high"],
        conf_low=best_bundle["conf_low"],
        output_path=FINAL_DIR / "calibracao_confianca.png",
    )

    print("\n=== TABELA DE ABLATION (HOLDOUT TEST) ===")
    print(ablation_df[["metodo", "total", "lang_acc_at_1", "lang_acc_at_5", "etymon_recall_at_1", "etymon_recall_at_5", "etymon_pool_oracle", "mrr", "macro_f1"]].to_string(index=False))

    print(f"\n=== MÉTRICAS POR LÍNGUA ({best_name}) ===")
    print(best_pl.to_string(index=False))
    return ablation_df, best_bundle


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Roda suite completa de experimentos e ablation")
    parser.add_argument("--recompute-phonetic", action="store_true", help="Recalcular PanPhon mesmo se cache existir")
    parser.add_argument("--top-k-per-lang", type=int, default=PHONETIC_TOP_K_PER_LANG)
    parser.add_argument("--coarse-per-lang", type=int, default=PHONETIC_COARSE_PER_LANG)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    run_experiments(
        skip_phonetic=not args.recompute_phonetic,
        top_k_per_lang=args.top_k_per_lang,
        coarse_per_lang=args.coarse_per_lang,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
