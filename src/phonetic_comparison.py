"""
Fase 2 — Comparação fonética entre palavras PT e palavras estrangeiras.

Combina dois estágios para máxima velocidade e revocação sem viés de língua:
- Estágio 2a: Poda ultra-rápida via Edit Distance (IPA normalizado + esqueleto
  articulatório estilo Dolgopolsky) por língua.
- Estágio 2b: Distância PanPhon exata em 26 dimensões articulatórias
  (normalizada, ponderada, prefixo e ortográfica), com seleção estratificada
  por língua (`Top-K por língua`) para não sufocar línguas de baixo recurso.
"""

import sentencepiece  # noqa: F401  # Deve vir antes de torch/pandas no Windows
import json
import logging
import os
import re
import unicodedata
from multiprocessing import Pool
from pathlib import Path
from typing import Optional

import editdistance
import pandas as pd
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    PT_WORDS_CSV,
    FOREIGN_WORDS_CSV,
    PHONETIC_RESULTS_CSV,
    PHONETIC_TOP_K,
    PHONETIC_TOP_K_PER_LANG,
    PHONETIC_COARSE_PER_LANG,
)

logger = logging.getLogger(__name__)

# Caracteres prosódicos/suprassegmentais removidos na normalização IPA
_IPA_STRIP_RE = re.compile(r"[/\[\]().ˈˌːˑ‿͜͡\s]+")

# Esqueleto articulatório compacto (inspirado em Dolgopolsky) para poda 2a rápida
_SKELETON_MAP = str.maketrans({
    # Vogais
    "a": "V", "e": "V", "i": "V", "o": "V", "u": "V", "y": "V",
    "ɛ": "V", "ɔ": "V", "æ": "V", "ɑ": "V", "ɒ": "V", "ə": "V",
    "ɜ": "V", "ɪ": "V", "ʊ": "V", "ʌ": "V", "ø": "V", "œ": "V",
    "ɐ": "V", "ɨ": "V", "ɯ": "V", "ʉ": "V", "ɵ": "V", "ɶ": "V",
    # Labiais
    "p": "P", "b": "P", "f": "P", "v": "P", "ɸ": "P", "β": "P", "w": "P", "ʋ": "P",
    # Coronais oclusivas/fricativas interdentais
    "t": "T", "d": "T", "θ": "T", "ð": "T", "ʈ": "T", "ɖ": "T",
    # Sibilantes / africadas / palatais
    "s": "S", "z": "S", "ʃ": "S", "ʒ": "S", "ʧ": "S", "ʤ": "S",
    "ç": "S", "ʝ": "S", "ɕ": "S", "ʑ": "S", "ʂ": "S", "ʐ": "S",
    # Velares / uvulares / glotais
    "k": "K", "ɡ": "K", "g": "K", "x": "K", "ɣ": "K", "q": "K",
    "χ": "K", "ħ": "K", "ʕ": "K", "h": "K", "ɦ": "K", "ʔ": "K",
    # Nasais
    "m": "M", "n": "N", "ɲ": "N", "ŋ": "N", "ɳ": "N", "ɴ": "N",
    # Líquidas
    "r": "R", "ɾ": "R", "ʁ": "R", "ʀ": "R", "ɽ": "R", "l": "R", "ʎ": "R", "ɭ": "R", "ɫ": "R",
    # Glides
    "j": "J", "ɥ": "J",
})

_SPECIAL_LATIN = str.maketrans({
    "ł": "l", "ø": "o", "ð": "d", "þ": "th", "đ": "d", "ħ": "h",
    "ā": "a", "ă": "a", "ē": "e", "ĕ": "e", "ī": "i", "ĭ": "i",
    "ō": "o", "ŏ": "o", "ū": "u", "ŭ": "u", "ȳ": "y", "ỹ": "y",
    "ß": "ss", "æ": "ae", "œ": "oe", "’": "'",
})


def normalize_ipa(ipa: str) -> str:
    """Remove delimitadores, marcas de sílaba/acento, alongamento e parênteses."""
    if not isinstance(ipa, str):
        return ""
    cleaned = _IPA_STRIP_RE.sub("", ipa.strip())
    # Remove diacrítico de nasalização combinante apenas para contagem estável no esqueleto
    return cleaned


def fold_ascii(text: str) -> str:
    """Normaliza grafia para comparação ortográfica tolerante a diacríticos."""
    if not isinstance(text, str):
        return ""
    s = text.strip().lower().translate(_SPECIAL_LATIN)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]", "", s)


def ipa_to_skeleton(clean_ipa: str) -> str:
    """Converte IPA normalizado em sequência de classes articulatórias amplas."""
    s = unicodedata.normalize("NFKD", clean_ipa)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.translate(_SKELETON_MAP)


# ─────────────────────────────────────────────────────────────────────────────
# PanPhon Distance
# ─────────────────────────────────────────────────────────────────────────────

class PhoneticComparator:
    """
    Encapsula a comparação fonética usando PanPhon (26 features articulatórias).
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
        """Feature edit distance bruta entre duas strings IPA."""
        if not ipa1 or not ipa2:
            return float("inf")
        try:
            return float(self.dst.feature_edit_distance(ipa1, ipa2))
        except Exception as e:
            logger.debug(f"Erro PanPhon entre '{ipa1}' e '{ipa2}': {e}")
            return float("inf")

    def feature_edit_distance_norm(self, ipa1: str, ipa2: str) -> float:
        """Feature edit distance dividida pelo comprimento máximo em segmentos."""
        if not ipa1 or not ipa2:
            return 1.0
        try:
            return float(min(self.dst.feature_edit_distance_div_maxlen(ipa1, ipa2), 1.0))
        except Exception:
            return 1.0

    def weighted_feature_edit_distance_norm(self, ipa1: str, ipa2: str) -> float:
        """Weighted feature edit distance dividida pelo comprimento máximo."""
        if not ipa1 or not ipa2:
            return 1.0
        try:
            return float(min(self.dst.weighted_feature_edit_distance_div_maxlen(ipa1, ipa2), 1.0))
        except Exception:
            return 1.0

    def normalized_distance(self, ipa1: str, ipa2: str) -> float:
        """Distância normalizada pelo comprimento máximo das strings (compatibilidade)."""
        raw = self.feature_edit_distance(ipa1, ipa2)
        if raw == float("inf"):
            return 1.0
        max_len = max(len(ipa1), len(ipa2))
        if max_len == 0:
            return 1.0
        return min(raw / max_len, 1.0)

    def similarity(self, ipa1: str, ipa2: str) -> float:
        """Similaridade fonética em [0, 1] (1 = idênticas)."""
        return 1.0 - self.normalized_distance(ipa1, ipa2)

    def prefix_distance_norm(self, ipa1: str, ipa2: str, max_chars: int = 4) -> float:
        """Distância PanPhon normalizada na raiz/prefixo fonológico inicial."""
        p1, p2 = ipa1[:max_chars], ipa2[:max_chars]
        if not p1 or not p2:
            return 1.0
        return self.feature_edit_distance_norm(p1, p2)


# ─────────────────────────────────────────────────────────────────────────────
# Pool workers — Modo Clássico (compatível com testes)
# ─────────────────────────────────────────────────────────────────────────────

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
        res = {"palavra_pt": pt_word, "fonetica_pt": "", "top_k_candidatas": []}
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
    top_candidates = [
        {
            "palavra_estrangeira": _SHARED_FOREIGN_PALAVRAS[idx],
            "fonetica_estrangeira": _SHARED_FOREIGN_IPAS[idx],
            "lingua_origem": _SHARED_FOREIGN_LINGUAS[idx],
            "distancia_fonetica": round(dist, 4),
        }
        for idx, dist in distances[:_SHARED_TOP_K]
    ]

    res = {"palavra_pt": pt_word, "fonetica_pt": pt_ipa, "top_k_candidatas": top_candidates}
    if origem:
        res["origem_imediata"] = origem
    return res


def compute_phonetic_top_k(
    pt_words: pd.DataFrame,
    foreign_words: pd.DataFrame,
    top_k: int = PHONETIC_TOP_K,
) -> list[dict]:
    """
    Calcula Top-K global por feature edit distance (mantido para compatibilidade).
    """
    foreign_with_ipa = foreign_words[foreign_words["fonetica_ipa"].str.len() > 0].copy()
    logger.info(f"Palavras estrangeiras com IPA: {len(foreign_with_ipa)}/{len(foreign_words)}")

    foreign_ipas = foreign_with_ipa["fonetica_ipa"].tolist()
    foreign_palavras = foreign_with_ipa["palavra"].tolist()
    foreign_linguas = foreign_with_ipa["lingua_origem"].tolist()

    tasks = []
    for _, pt_row in pt_words.iterrows():
        origem = pt_row.get("origem_imediata", "")
        origem_val = str(origem).strip() if pd.notna(origem) and str(origem).strip() != "" else ""
        tasks.append((pt_row["palavra"], pt_row.get("fonetica_ipa", ""), origem_val))

    num_workers = min(os.cpu_count() or 4, 4)
    with Pool(processes=num_workers, initializer=_init_worker, initargs=(foreign_ipas, foreign_palavras, foreign_linguas, top_k)) as pool:
        results = list(tqdm(pool.imap(_worker_task, tasks), total=len(tasks), desc="Comparação Fonética"))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Pool workers — Modo Estratificado 2 Estágios (Recomendado)
# ─────────────────────────────────────────────────────────────────────────────

_STRAT_DATA = None
_STRAT_PARAMS = None
_STRAT_COMP = None


def _init_strat_worker(lang_buckets, top_k_per_lang, coarse_per_lang):
    global _STRAT_DATA, _STRAT_PARAMS, _STRAT_COMP
    _STRAT_DATA = lang_buckets
    _STRAT_PARAMS = (top_k_per_lang, coarse_per_lang)
    _STRAT_COMP = PhoneticComparator()


def _strat_worker_task(item):
    pt_word = item["palavra"]
    raw_pt_ipa = item["fonetica_ipa"]
    clean_pt = normalize_ipa(raw_pt_ipa)
    skel_pt = ipa_to_skeleton(clean_pt)
    ascii_pt = fold_ascii(pt_word)
    top_k_per_lang, coarse_per_lang = _STRAT_PARAMS

    if not clean_pt:
        out = dict(item)
        out["palavra_pt"] = pt_word
        out["fonetica_pt"] = raw_pt_ipa
        out["top_k_candidatas"] = []
        return out

    pt_len = len(clean_pt)
    max_diff = max(3, int(round(0.6 * pt_len)))
    all_candidates = []

    for lang, bucket in _STRAT_DATA.items():
        words = bucket["palavra"]
        raw_ipas = bucket["raw_ipa"]
        clean_ipas = bucket["clean_ipa"]
        skels = bucket["skel"]
        asciis = bucket["ascii"]
        defs = bucket["definicao"]
        poss = bucket["pos"]

        # Estágio 2a: Poda ultra-rápida via editdistance (IPA + esqueleto articulatório)
        coarse_scored = []
        for idx, f_clean in enumerate(clean_ipas):
            f_len = len(f_clean)
            if abs(f_len - pt_len) > max_diff:
                continue
            denom = pt_len if pt_len > f_len else f_len
            ed_ipa = editdistance.eval(clean_pt, f_clean) / denom
            f_skel = skels[idx]
            denom_s = max(len(skel_pt), len(f_skel), 1)
            ed_skel = editdistance.eval(skel_pt, f_skel) / denom_s
            coarse_score = 0.65 * ed_ipa + 0.35 * ed_skel
            coarse_scored.append((coarse_score, idx))

        # Fallback se poda de comprimento foi estrita demais (línguas pequenas)
        if len(coarse_scored) < top_k_per_lang:
            coarse_scored = []
            for idx, f_clean in enumerate(clean_ipas):
                denom = max(pt_len, len(f_clean), 1)
                ed_ipa = editdistance.eval(clean_pt, f_clean) / denom
                f_skel = skels[idx]
                denom_s = max(len(skel_pt), len(f_skel), 1)
                ed_skel = editdistance.eval(skel_pt, f_skel) / denom_s
                coarse_scored.append((0.65 * ed_ipa + 0.35 * ed_skel, idx))

        coarse_scored.sort(key=lambda x: x[0])
        shortlist = coarse_scored[:coarse_per_lang]

        # Estágio 2b: PanPhon exato em 26 features articulatórias
        lang_candidates = []
        for coarse_s, idx in shortlist:
            f_clean = clean_ipas[idx]
            dist_norm = _STRAT_COMP.feature_edit_distance_norm(clean_pt, f_clean)
            dist_weighted = _STRAT_COMP.weighted_feature_edit_distance_norm(clean_pt, f_clean)
            dist_raw = _STRAT_COMP.feature_edit_distance(clean_pt, f_clean)
            dist_prefix = _STRAT_COMP.prefix_distance_norm(clean_pt, f_clean, max_chars=4)

            f_skel = skels[idx]
            dist_dolgo = editdistance.eval(skel_pt, f_skel) / max(len(skel_pt), len(f_skel), 1)

            f_ascii = asciis[idx]
            if ascii_pt and f_ascii:
                dist_ortho = editdistance.eval(ascii_pt, f_ascii) / max(len(ascii_pt), len(f_ascii), 1)
            else:
                dist_ortho = 1.0

            len_ratio = min(pt_len, len(f_clean)) / max(pt_len, len(f_clean), 1)

            lang_candidates.append({
                "palavra_estrangeira": words[idx],
                "fonetica_estrangeira": raw_ipas[idx],
                "lingua_origem": lang,
                "definicao_estrangeira": defs[idx],
                "pos_estrangeira": poss[idx],
                "distancia_fonetica": round(dist_norm, 4),
                "distancia_fonetica_raw": round(dist_raw, 4) if dist_raw != float("inf") else 999.0,
                "distancia_fonetica_weighted": round(dist_weighted, 4),
                "distancia_prefixo": round(dist_prefix, 4),
                "distancia_dolgo": round(dist_dolgo, 4),
                "distancia_ortografica": round(dist_ortho, 4),
                "len_ratio": round(len_ratio, 4),
            })

        lang_candidates.sort(key=lambda c: (c["distancia_fonetica"], c["distancia_fonetica_weighted"], c["distancia_ortografica"]))
        all_candidates.extend(lang_candidates[:top_k_per_lang])

    all_candidates.sort(key=lambda c: (c["distancia_fonetica"], c["distancia_fonetica_weighted"]))
    out = dict(item)
    out["palavra_pt"] = pt_word
    out["fonetica_pt"] = raw_pt_ipa
    out["top_k_candidatas"] = all_candidates
    return out


def compute_phonetic_candidates_stratified(
    pt_words: pd.DataFrame,
    foreign_words: pd.DataFrame,
    top_k_per_lang: int = PHONETIC_TOP_K_PER_LANG,
    coarse_per_lang: int = PHONETIC_COARSE_PER_LANG,
    num_workers: Optional[int] = None,
) -> list[dict]:
    """
    Para cada palavra PT, seleciona as Top-K candidatas fonéticas POR LÍNGUA
    (2 estágios: poda rápida Dolgopolsky/IPA + PanPhon exato 26-dim), preservando
    definição e POS para a etapa semântica / reranker.
    """
    fw = foreign_words.copy()
    fw["fonetica_ipa"] = fw["fonetica_ipa"].fillna("").astype(str)
    fw["clean_ipa"] = fw["fonetica_ipa"].apply(normalize_ipa)
    fw = fw[fw["clean_ipa"].str.len() > 0].copy()

    if "definicao" not in fw.columns:
        fw["definicao"] = ""
    else:
        fw["definicao"] = fw["definicao"].fillna("").astype(str)

    if "pos" not in fw.columns:
        fw["pos"] = ""
    else:
        fw["pos"] = fw["pos"].fillna("").astype(str)

    logger.info(f"Pré-indexando {len(fw)} palavras estrangeiras com IPA normalizado por língua...")
    lang_buckets = {}
    for lang, grp in fw.groupby("lingua_origem"):
        clean_list = grp["clean_ipa"].tolist()
        word_list = grp["palavra"].astype(str).tolist()
        lang_buckets[lang] = {
            "palavra": word_list,
            "raw_ipa": grp["fonetica_ipa"].tolist(),
            "clean_ipa": clean_list,
            "skel": [ipa_to_skeleton(c) for c in clean_list],
            "ascii": [fold_ascii(w) for w in word_list],
            "definicao": grp["definicao"].tolist(),
            "pos": grp["pos"].tolist(),
        }

    tasks = []
    for _, row in pt_words.iterrows():
        task = {
            "palavra": str(row["palavra"]),
            "fonetica_ipa": "" if pd.isna(row.get("fonetica_ipa")) else str(row.get("fonetica_ipa", "")),
            "definicao_pt": "" if pd.isna(row.get("definicao")) else str(row.get("definicao", "")),
            "pos_pt": "" if pd.isna(row.get("pos")) else str(row.get("pos", "")),
        }
        for extra in ("origem_imediata", "lingua_origem_real", "etimo_real", "split", "etimo_no_dataset"):
            if extra in row and pd.notna(row[extra]) and str(row[extra]).strip() != "":
                task[extra] = row[extra] if isinstance(row[extra], bool) else str(row[extra]).strip()
        tasks.append(task)

    workers = num_workers or min(os.cpu_count() or 4, 4)
    logger.info(
        f"Executando comparação fonética estratificada ({len(tasks)} palavras PT × "
        f"{len(lang_buckets)} línguas, top_k_per_lang={top_k_per_lang}, coarse={coarse_per_lang}) "
        f"com {workers} workers..."
    )

    with Pool(
        processes=workers,
        initializer=_init_strat_worker,
        initargs=(lang_buckets, top_k_per_lang, coarse_per_lang),
    ) as pool:
        results = list(tqdm(pool.imap(_strat_worker_task, tasks, chunksize=4), total=len(tasks), desc="Fonética Estratificada"))

    logger.info(f"Comparação fonética estratificada concluída ({len(results)} palavras).")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Salvar / Carregar resultados
# ─────────────────────────────────────────────────────────────────────────────

def save_phonetic_results(
    results: list[dict],
    output_path: Path = PHONETIC_RESULTS_CSV,
) -> Path:
    """Salva os resultados da comparação fonética em CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in results:
        cands = r.get("top_k_candidatas", [])
        row = {
            "palavra_pt": r["palavra_pt"],
            "fonetica_pt": r.get("fonetica_pt", ""),
            "top_k_candidatas_json": json.dumps(cands, ensure_ascii=False),
            "melhor_candidata": cands[0]["palavra_estrangeira"] if cands else "",
            "melhor_lingua": cands[0]["lingua_origem"] if cands else "",
            "melhor_distancia": cands[0]["distancia_fonetica"] if cands else "",
        }
        for extra in ("definicao_pt", "pos_pt", "origem_imediata", "lingua_origem_real", "etimo_real", "split", "etimo_no_dataset"):
            if extra in r:
                row[extra] = r[extra]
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
            "fonetica_pt": "" if pd.isna(row.get("fonetica_pt")) else str(row["fonetica_pt"]),
            "top_k_candidatas": candidates,
        }
        for extra in ("definicao_pt", "pos_pt", "origem_imediata", "lingua_origem_real", "etimo_real", "split", "etimo_no_dataset"):
            if extra in row and pd.notna(row[extra]):
                val = row[extra]
                item[extra] = bool(val) if extra == "etimo_no_dataset" else str(val).strip()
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
    parser.add_argument("--top-k", type=int, default=PHONETIC_TOP_K, help=f"Candidatas no modo clássico (padrão: {PHONETIC_TOP_K})")
    parser.add_argument("--top-k-per-lang", type=int, default=PHONETIC_TOP_K_PER_LANG)
    parser.add_argument("--coarse-per-lang", type=int, default=PHONETIC_COARSE_PER_LANG)
    parser.add_argument("--classic", action="store_true", help="Usar busca global clássica em vez de estratificada")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--mode", choices=["real", "test", "all"], default=None)
    parser.add_argument("--all-words", action="store_true")
    args = parser.parse_args()

    mode = "all" if args.all_words else ("test" if args.validate_only else (args.mode or "real"))
    pt_csv = Path(args.pt_csv) if args.pt_csv else PT_WORDS_CSV
    foreign_csv = Path(args.foreign_csv) if args.foreign_csv else FOREIGN_WORDS_CSV
    output_path = Path(args.output) if args.output else PHONETIC_RESULTS_CSV

    from src.build_final_dataset import load_pt_words
    pt_words = load_pt_words(pt_csv, mode=mode)
    foreign_words = pd.read_csv(foreign_csv, encoding="utf-8")
    foreign_words["fonetica_ipa"] = foreign_words["fonetica_ipa"].fillna("")

    if args.classic:
        results = compute_phonetic_top_k(pt_words, foreign_words, top_k=args.top_k)
    else:
        results = compute_phonetic_candidates_stratified(
            pt_words,
            foreign_words,
            top_k_per_lang=args.top_k_per_lang,
            coarse_per_lang=args.coarse_per_lang,
        )

    save_phonetic_results(results, output_path)
    print(f"\n[OK] Comparação fonética concluída ({len(results)} palavras) -> {output_path}")


if __name__ == "__main__":
    main()
