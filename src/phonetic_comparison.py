"""
Fase 2 — Comparação fonética entre palavras PT e palavras estrangeiras.

Usa PanPhon (feature edit distance) para calcular a distância fonética
entre transcrições IPA, produzindo um ranking de Top-K candidatas
para cada palavra portuguesa de origem desconhecida.
"""

import sentencepiece  # Deve ser importado antes do torch/pandas no Windows para evitar Access Violation
import csv
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    PT_WORDS_CSV,
    FOREIGN_WORDS_CSV,
    PHONETIC_RESULTS_CSV,
    PHONETIC_TOP_K,
    PHONETIC_BATCH_SIZE,
    PROCESSED_DIR,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# PanPhon Distance
# ─────────────────────────────────────────────────────────────────────────────

class PhoneticComparator:
    """
    Encapsula a comparação fonética usando PanPhon.

    PanPhon decompõe cada fonema IPA em 26 features articulatórias
    (vozeamento, ponto de articulação, modo, etc.) e calcula a distância
    de edição no espaço de features — muito mais linguisticamente informada
    que uma simples Levenshtein sobre caracteres IPA.
    """

    def __init__(self):
        import builtins
        _orig_open = builtins.open
        _orig_path_open = Path.open

        def _compat_open(file, *args, **kwargs):
            if isinstance(file, (str, Path)) and "panphon" in str(file) and "encoding" not in kwargs:
                mode = args[0] if args else kwargs.get("mode", "r")
                if "b" not in str(mode):
                    kwargs["encoding"] = "utf-8"
            return _orig_open(file, *args, **kwargs)

        def _compat_path_open(self, *args, **kwargs):
            if "encoding" not in kwargs:
                mode = args[0] if args else kwargs.get("mode", "r")
                if "b" not in str(mode):
                    kwargs["encoding"] = "utf-8"
            return _orig_path_open(self, *args, **kwargs)

        builtins.open = _compat_open
        Path.open = _compat_path_open
        try:
            from panphon.distance import Distance
            self.dst = Distance()
        finally:
            builtins.open = _orig_open
            Path.open = _orig_path_open

        logger.info("PanPhon Distance inicializada.")

    def feature_edit_distance(self, ipa1: str, ipa2: str) -> float:
        """
        Calcula feature edit distance entre duas strings IPA.
        Menor valor = mais similar foneticamente.

        Retorna float >= 0. Retorna inf se uma das strings for vazia.
        """
        if not ipa1 or not ipa2:
            return float("inf")

        try:
            return self.dst.feature_edit_distance(ipa1, ipa2)
        except Exception as e:
            logger.debug(f"Erro PanPhon entre '{ipa1}' e '{ipa2}': {e}")
            return float("inf")

    def normalized_distance(self, ipa1: str, ipa2: str) -> float:
        """
        Distância normalizada pelo comprimento máximo das strings.
        Retorna valor entre 0 e 1 (0 = idênticas, 1 = máxima diferença).
        """
        raw = self.feature_edit_distance(ipa1, ipa2)
        if raw == float("inf"):
            return 1.0
        max_len = max(len(ipa1), len(ipa2))
        if max_len == 0:
            return 1.0
        return min(raw / max_len, 1.0)

    def similarity(self, ipa1: str, ipa2: str) -> float:
        """
        Similaridade fonética: 1 - distância normalizada.
        Retorna valor entre 0 e 1 (1 = idênticas).
        """
        return 1.0 - self.normalized_distance(ipa1, ipa2)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline: Top-K candidatas fonéticas
# ─────────────────────────────────────────────────────────────────────────────

import os
from multiprocessing import Pool

_SHARED_FOREIGN_IPAS = None
_SHARED_FOREIGN_PALAVRAS = None
_SHARED_FOREIGN_LINGUAS = None
_SHARED_TOP_K = None
_SHARED_COMPARATOR = None


def _init_worker(ipas, palavras, linguas, top_k):
    global _SHARED_FOREIGN_IPAS, _SHARED_FOREIGN_PALAVRAS, _SHARED_FOREIGN_LINGUAS, _SHARED_TOP_K, _SHARED_COMPARATOR
    _SHARED_FOREIGN_IPAS = ipas
    _SHARED_FOREIGN_PALAVRAS = palavras
    _SHARED_FOREIGN_LINGUAS = linguas
    _SHARED_TOP_K = top_k
    _SHARED_COMPARATOR = PhoneticComparator()


def _worker_task(item):
    pt_word, pt_ipa, origem = item
    if not pt_ipa:
        res = {
            "palavra_pt": pt_word,
            "fonetica_pt": "",
            "top_k_candidatas": [],
        }
        if origem:
            res["origem_imediata"] = origem
        return res

    pt_len = len(pt_ipa)
    max_len_diff = 4
    distances = []
    for i, f_ipa in enumerate(_SHARED_FOREIGN_IPAS):
        if abs(len(f_ipa) - pt_len) <= max_len_diff:
            dist = _SHARED_COMPARATOR.feature_edit_distance(pt_ipa, f_ipa)
            distances.append((i, dist))

    if len(distances) < _SHARED_TOP_K:
        distances = []
        for i, f_ipa in enumerate(_SHARED_FOREIGN_IPAS):
            dist = _SHARED_COMPARATOR.feature_edit_distance(pt_ipa, f_ipa)
            distances.append((i, dist))

    distances.sort(key=lambda x: x[1])
    top_candidates = []
    for idx, dist in distances[:_SHARED_TOP_K]:
        top_candidates.append({
            "palavra_estrangeira": _SHARED_FOREIGN_PALAVRAS[idx],
            "fonetica_estrangeira": _SHARED_FOREIGN_IPAS[idx],
            "lingua_origem": _SHARED_FOREIGN_LINGUAS[idx],
            "distancia_fonetica": round(dist, 4),
        })

    res = {
        "palavra_pt": pt_word,
        "fonetica_pt": pt_ipa,
        "top_k_candidatas": top_candidates,
    }
    if origem:
        res["origem_imediata"] = origem
    return res


def compute_phonetic_top_k(
    pt_words: pd.DataFrame,
    foreign_words: pd.DataFrame,
    top_k: int = PHONETIC_TOP_K,
) -> list[dict]:
    """
    Para cada palavra PT, encontra as Top-K palavras estrangeiras mais
    foneticamente similares usando paralelismo multicore e poda de comprimento.

    Args:
        pt_words: DataFrame com colunas [palavra, fonetica_ipa, ...]
        foreign_words: DataFrame com colunas [palavra, fonetica_ipa, lingua_origem]
        top_k: Número de candidatas a retornar por palavra PT

    Returns:
        Lista de dicts, um por palavra PT, contendo a palavra e suas Top-K
        candidatas com scores.
    """
    # Pré-filtra palavras estrangeiras sem IPA (não são comparáveis)
    foreign_with_ipa = foreign_words[foreign_words["fonetica_ipa"].str.len() > 0].copy()
    logger.info(
        f"Palavras estrangeiras com IPA: {len(foreign_with_ipa)}/{len(foreign_words)}"
    )

    foreign_ipas = foreign_with_ipa["fonetica_ipa"].tolist()
    foreign_palavras = foreign_with_ipa["palavra"].tolist()
    foreign_linguas = foreign_with_ipa["lingua_origem"].tolist()

    tasks = []
    for _, pt_row in pt_words.iterrows():
        origem = pt_row.get("origem_imediata", "")
        origem_val = str(origem).strip() if pd.notna(origem) and str(origem).strip() != "" else ""
        tasks.append((pt_row["palavra"], pt_row.get("fonetica_ipa", ""), origem_val))

    num_workers = min(os.cpu_count() or 4, 4)
    logger.info(f"Executando comparação fonética com {num_workers} processos paralelos...")

    with Pool(processes=num_workers, initializer=_init_worker, initargs=(foreign_ipas, foreign_palavras, foreign_linguas, top_k)) as pool:
        results = list(tqdm(pool.imap(_worker_task, tasks), total=len(tasks), desc="Comparação Fonética"))

    logger.info(f"Comparação fonética concluída para {len(results)} palavras PT.")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Salvar resultados
# ─────────────────────────────────────────────────────────────────────────────

def save_phonetic_results(
    results: list[dict],
    output_path: Path = PHONETIC_RESULTS_CSV,
) -> Path:
    """
    Salva os resultados da comparação fonética.
    Cada linha contém a palavra PT, sua IPA, e as Top-K candidatas como JSON.
    Preserva a coluna 'origem_imediata' se presente nos resultados.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in results:
        row = {
            "palavra_pt": r["palavra_pt"],
            "fonetica_pt": r["fonetica_pt"],
            "top_k_candidatas_json": json.dumps(r["top_k_candidatas"], ensure_ascii=False),
            "melhor_candidata": r["top_k_candidatas"][0]["palavra_estrangeira"] if r["top_k_candidatas"] else "",
            "melhor_lingua": r["top_k_candidatas"][0]["lingua_origem"] if r["top_k_candidatas"] else "",
            "melhor_distancia": r["top_k_candidatas"][0]["distancia_fonetica"] if r["top_k_candidatas"] else "",
        }
        if "origem_imediata" in r:
            row["origem_imediata"] = r["origem_imediata"]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8")
    logger.info(f"Resultados fonéticos salvos: {output_path}  ({len(rows)} linhas)")
    return output_path


def load_phonetic_results(input_path: Path = PHONETIC_RESULTS_CSV) -> list[dict]:
    """Carrega resultados fonéticos do CSV."""
    df = pd.read_csv(input_path, encoding="utf-8")
    results = []
    for _, row in df.iterrows():
        candidates = json.loads(row["top_k_candidatas_json"]) if pd.notna(row["top_k_candidatas_json"]) else []
        item = {
            "palavra_pt": row["palavra_pt"],
            "fonetica_pt": row["fonetica_pt"],
            "top_k_candidatas": candidates,
        }
        if "origem_imediata" in row and pd.notna(row["origem_imediata"]):
            item["origem_imediata"] = str(row["origem_imediata"]).strip()
        results.append(item)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Comparação fonética: Top-K candidatas para palavras PT")
    parser.add_argument("--pt-csv", type=str, default=None, help="CSV de palavras PT")
    parser.add_argument("--foreign-csv", type=str, default=None, help="CSV de palavras estrangeiras")
    parser.add_argument("--output", type=str, default=None, help="CSV de saída")
    parser.add_argument("--top-k", type=int, default=PHONETIC_TOP_K, help=f"Número de candidatas (padrão: {PHONETIC_TOP_K})")
    parser.add_argument(
        "--validate-only", action="store_true",
        help="Rodar apenas no subset de validação (palavras com 'origem_imediata' definida para testar o pipeline)"
    )
    parser.add_argument(
        "--mode", choices=["real", "test", "all"], default=None,
        help="Modo de seleção de palavras PT: 'test' (com origem_imediata para validação), 'real' (sem origem_imediata para processamento de verdade), 'all' (todas)"
    )
    parser.add_argument(
        "--all-words", action="store_true",
        help="Processar todas as palavras sem filtro (equivalente a --mode all)"
    )
    args = parser.parse_args()

    mode = "all" if args.all_words else ("test" if args.validate_only else (args.mode or "real"))

    pt_csv = Path(args.pt_csv) if args.pt_csv else PT_WORDS_CSV
    foreign_csv = Path(args.foreign_csv) if args.foreign_csv else FOREIGN_WORDS_CSV
    output_path = Path(args.output) if args.output else PHONETIC_RESULTS_CSV

    # Carregar dados
    from src.build_final_dataset import load_pt_words
    logger.info(f"Carregando PT words (modo '{mode}'): {pt_csv}")
    pt_words = load_pt_words(pt_csv, mode=mode)

    logger.info(f"Carregando foreign words: {foreign_csv}")
    foreign_words = pd.read_csv(foreign_csv, encoding="utf-8")
    foreign_words["fonetica_ipa"] = foreign_words["fonetica_ipa"].fillna("")

    # Comparar
    results = compute_phonetic_top_k(pt_words, foreign_words, top_k=args.top_k)

    # Salvar
    save_phonetic_results(results, output_path)

    print(f"\n[OK] Comparacao fonetica concluida ({len(results)} palavras, modo '{mode}') -> {output_path}")


if __name__ == "__main__":
    main()
