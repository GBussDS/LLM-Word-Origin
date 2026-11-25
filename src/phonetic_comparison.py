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
from array import array
from collections import Counter
import gc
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
    """Remove delimitadores, marcas de sílaba/acento, alongamento e unifica africadas."""
    if not isinstance(ipa, str):
        return ""
    s = ipa.strip()
    s = s.replace("d͡ʒ", "ʤ").replace("dʒ", "ʤ")
    s = s.replace("t͡ʃ", "ʧ").replace("tʃ", "ʧ")
    return _IPA_STRIP_RE.sub("", s)


_GLOSS_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "onto", "over", "under",
    "also", "used", "type", "kind", "form", "very", "more", "most", "some", "such", "only",
    "having", "being", "make", "made", "one", "two", "three", "person", "thing", "something",
    "someone", "especially", "chiefly", "usually", "often", "relating", "pertaining", "called",
    "brazil", "portugal", "informal", "colloquial", "slang", "obsolete", "archaic", "dated",
    "rare", "transitive", "intransitive", "reflexive", "pronominal", "uncountable", "countable",
    "plural", "singular", "figurative", "figuratively", "literal", "literally", "derogatory",
    "humorous", "regional", "nonstandard", "alternative", "synonym", "ellipsis", "diminutive",
    "augmentative", "feminine", "masculine", "latin", "america", "spain", "france", "england",
    "italy", "germany", "netherlands", "arabic", "spanish", "french", "italian", "portuguese",
    "german", "dutch", "english", "tupi", "yoruba", "ewe", "any", "all", "are", "was", "were",
    "has", "had", "have", "can", "may", "not", "but", "out", "off", "who", "whom", "whose",
    "which", "when", "where", "how", "like", "than", "then", "there", "their", "them", "they",
    "its", "his", "her", "other", "small", "large", "great", "little", "way", "part", "made",
})


def _gloss_tokens(text: str) -> set[str]:
    """Extrai tokens lexicais informativos em inglês (comprimento >= 3, sem stopwords)."""
    if not isinstance(text, str) or not text:
        return set()
    return {t for t in re.findall(r"[a-z]{3,}", text.lower()) if t not in _GLOSS_STOPWORDS}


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


def ipa_consonants_only(clean_ipa: str) -> str:
    """Extrai esqueleto consonantal removendo vogais (útil para Árabe e alternâncias vocálicas)."""
    skel = ipa_to_skeleton(clean_ipa)
    return "".join(ch for ch in skel if ch != "V")


_COMMON_SUFFIXES = (
    "mento", "mente", "amento", "imento", "isation", "ization",
    "acao", "icao", "sion", "tion", "sao", "cao",
    "idade", "tate", "tas", "bilis", "ivel", "ible", "avel", "able",
    "ario", "aria", "aire", "arius", "orium", "orio",
    "ismo", "isme", "ista", "iste", "izar", "iser", "ize",
    "ear", "iar", "uar", "ar", "er", "ir", "re",
    "us", "um", "is", "os", "as", "es", "en", "on", "o", "a", "e", "y",
)


def strip_common_suffix(ascii_word: str) -> str:
    """Remove sufixo morfológico frequente preservando radical mínimo de 3 caracteres."""
    if not ascii_word or len(ascii_word) <= 4:
        return ascii_word
    for suf in _COMMON_SUFFIXES:
        if ascii_word.endswith(suf) and (len(ascii_word) - len(suf)) >= 3:
            return ascii_word[: -len(suf)]
    return ascii_word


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
    cons_pt = ipa_consonants_only(clean_pt)
    ascii_pt = fold_ascii(pt_word)
    stem_pt = strip_common_suffix(ascii_pt)
    clean_pt_no_al = clean_pt[2:] if (len(clean_pt) >= 5 and clean_pt.startswith(("al", "aw", "aʁ", "as", "az"))) else ""
    skel_no_al = ipa_to_skeleton(clean_pt_no_al) if clean_pt_no_al else ""
    cons_no_al = ipa_consonants_only(clean_pt_no_al) if clean_pt_no_al else ""
    pt_toks = _gloss_tokens(item.get("definicao_pt", ""))
    n_pt_toks = len(pt_toks)
    top_k_per_lang, coarse_per_lang = _STRAT_PARAMS

    if not clean_pt:
        out = dict(item)
        out["palavra_pt"] = pt_word
        out["fonetica_pt"] = raw_pt_ipa
        out["top_k_candidatas"] = []
        return out

    pt_len = len(clean_pt)
    pt_al_len = len(clean_pt_no_al)
    pt_ascii_len = len(ascii_pt)
    pt_stem_len = len(stem_pt)
    max_diff = max(4, int(round(0.65 * pt_len)))
    all_candidates = []

    half_coarse = max(top_k_per_lang * 2, coarse_per_lang // 2)
    gloss_quota = min(60, max(20, coarse_per_lang // 4))

    for lang, bucket in _STRAT_DATA.items():
        clean_ipas = bucket["clean_ipa"]
        skels = bucket["skel"]
        conss = bucket["cons"]
        asciis = bucket["ascii"]
        stems = bucket["stem"]
        gloss_len_b = bucket["gloss_len"]
        tok_to_idx = bucket["tok_to_idx"]

        is_arabic = (lang == "Arabic")
        phon_scored = []
        ortho_scored = []
        coarse_phon_map = {}

        def _coarse_phon(idx: int) -> float:
            fc = clean_ipas[idx]
            f_len = len(fc)
            f_sk = skels[idx]
            f_cn = conss[idx]
            ed_i = editdistance.eval(clean_pt, fc) / max(pt_len, f_len, 1)
            ed_s = editdistance.eval(skel_pt, f_sk) / max(len(skel_pt), len(f_sk), 1)
            ed_c = editdistance.eval(cons_pt, f_cn) / max(len(cons_pt), len(f_cn), 1)
            ps = 0.55 * ed_i + 0.25 * ed_s + 0.20 * ed_c
            if is_arabic and pt_al_len > 0:
                ed_ia = editdistance.eval(clean_pt_no_al, fc) / max(pt_al_len, f_len, 1)
                ed_sa = editdistance.eval(skel_no_al, f_sk) / max(len(skel_no_al), len(f_sk), 1)
                ed_ca = editdistance.eval(cons_no_al, f_cn) / max(len(cons_no_al), len(f_cn), 1)
                psa = 0.55 * ed_ia + 0.25 * ed_sa + 0.20 * ed_ca
                if psa < ps:
                    ps = psa
            return ps

        # Estágio 2a: Poda multi-visão (fonética IPA+esqueleto+consoantes E ortográfica/stem)
        for idx, f_clean in enumerate(clean_ipas):
            f_len = len(f_clean)
            ok_len = abs(f_len - pt_len) <= max_diff or (is_arabic and pt_al_len > 0 and abs(f_len - pt_al_len) <= max_diff)
            if ok_len:
                p_score = _coarse_phon(idx)
                coarse_phon_map[idx] = p_score
                phon_scored.append((p_score, idx))

            # Visão ortográfica/radical (para línguas de escrita latina)
            if not is_arabic and pt_ascii_len > 0:
                f_ascii = asciis[idx]
                if f_ascii and abs(len(f_ascii) - pt_ascii_len) <= max_diff:
                    ed_asc = editdistance.eval(ascii_pt, f_ascii) / max(pt_ascii_len, len(f_ascii), 1)
                    f_stem = stems[idx]
                    ed_stm = editdistance.eval(stem_pt, f_stem) / max(pt_stem_len, len(f_stem), 1)
                    ortho_scored.append((0.55 * ed_asc + 0.45 * ed_stm, idx))

        # 3ª Visão: índice invertido compacto de sobreposição lexical em glosas
        gloss_info = {}
        gloss_scored = []
        if pt_toks and tok_to_idx:
            hit_counts = Counter()
            for tok in pt_toks:
                postings = tok_to_idx.get(tok)
                if postings:
                    for idx in postings:
                        hit_counts[idx] += 1
            for idx, inter in hit_counts.items():
                union_sz = n_pt_toks + int(gloss_len_b[idx]) - inter
                jacc = inter / max(union_sz, 1)
                ps = coarse_phon_map.get(idx)
                if ps is None:
                    ps = _coarse_phon(idx)
                    coarse_phon_map[idx] = ps
                g_score = 0.50 * ps + 0.50 * (1.0 - jacc)
                gloss_info[idx] = (jacc, inter)
                gloss_scored.append((g_score, idx))

        if len(phon_scored) < top_k_per_lang:
            phon_scored = []
            for i in range(len(clean_ipas)):
                ps = _coarse_phon(i)
                coarse_phon_map[i] = ps
                phon_scored.append((ps, i))

        phon_scored.sort(key=lambda x: x[0])
        seen_idx = set()
        shortlist_indices = []
        if is_arabic or not ortho_scored:
            for _, idx in phon_scored[:coarse_per_lang]:
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    shortlist_indices.append(idx)
        else:
            ortho_scored.sort(key=lambda x: x[0])
            for _, idx in phon_scored[:half_coarse]:
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    shortlist_indices.append(idx)
            for _, idx in ortho_scored[:half_coarse]:
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    shortlist_indices.append(idx)

        if gloss_scored:
            gloss_scored.sort(key=lambda x: x[0])
            for _, idx in gloss_scored[:gloss_quota]:
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    shortlist_indices.append(idx)

        # Estágio 2b: PanPhon 26-dim na shortlist
        lang_candidates = []
        for idx in shortlist_indices:
            f_clean = clean_ipas[idx]
            dist_norm = _STRAT_COMP.feature_edit_distance_norm(clean_pt, f_clean)
            dist_raw = _STRAT_COMP.feature_edit_distance(clean_pt, f_clean)
            dist_prefix = _STRAT_COMP.prefix_distance_norm(clean_pt, f_clean, max_chars=4)

            active_pt_clean = clean_pt
            active_skel = skel_pt
            active_cons = cons_pt
            active_len = pt_len

            if is_arabic and clean_pt_no_al:
                d_no_al = _STRAT_COMP.feature_edit_distance_norm(clean_pt_no_al, f_clean)
                if d_no_al < dist_norm:
                    dist_norm = d_no_al
                    dist_raw = _STRAT_COMP.feature_edit_distance(clean_pt_no_al, f_clean)
                    dist_prefix = _STRAT_COMP.prefix_distance_norm(clean_pt_no_al, f_clean, max_chars=4)
                    active_pt_clean = clean_pt_no_al
                    active_skel = skel_no_al
                    active_cons = cons_no_al
                    active_len = pt_al_len

            f_skel = skels[idx]
            dist_dolgo = editdistance.eval(active_skel, f_skel) / max(len(active_skel), len(f_skel), 1)
            f_cons = conss[idx]
            dist_cons = editdistance.eval(active_cons, f_cons) / max(len(active_cons), len(f_cons), 1)

            f_ascii = asciis[idx]
            f_stem = stems[idx]
            if ascii_pt and f_ascii:
                dist_ortho = editdistance.eval(ascii_pt, f_ascii) / max(pt_ascii_len, len(f_ascii), 1)
                dist_ortho_stem = editdistance.eval(stem_pt, f_stem) / max(pt_stem_len, len(f_stem), 1)
                eff_stem = dist_ortho_stem
            else:
                dist_ortho = 1.0
                dist_ortho_stem = 1.0
                eff_stem = 0.5 * dist_norm + 0.5 * dist_cons

            len_ratio = min(active_len, len(f_clean)) / max(active_len, len(f_clean), 1)
            hybrid_rank = 0.45 * dist_norm + 0.35 * eff_stem + 0.20 * dist_cons
            coarse_rank_val = coarse_phon_map.get(idx)
            if coarse_rank_val is None:
                coarse_rank_val = _coarse_phon(idx)

            jacc, overlap_cnt = gloss_info.get(idx, (0.0, 0))
            gloss_rank_val = (0.45 * dist_norm + 0.55 * (1.0 - jacc)) if overlap_cnt > 0 else (10.0 + dist_norm)

            lang_candidates.append({
                "_idx": idx,
                "_pt_cmp": active_pt_clean,
                "_hybrid": hybrid_rank,
                "_coarse": coarse_rank_val,
                "_gloss": gloss_rank_val,
                "lingua_origem": lang,
                "distancia_fonetica": round(dist_norm, 4),
                "distancia_fonetica_raw": round(dist_raw, 4) if dist_raw != float("inf") else 999.0,
                "distancia_prefixo": round(dist_prefix, 4),
                "distancia_dolgo": round(dist_dolgo, 4),
                "distancia_consoantes": round(dist_cons, 4),
                "distancia_ortografica": round(dist_ortho, 4),
                "distancia_ortografica_stem": round(dist_ortho_stem, 4),
                "len_ratio": round(len_ratio, 4),
                "gloss_jaccard": round(jacc, 4),
                "gloss_overlap_cnt": int(overlap_cnt),
            })

        # União diversa em 4 visões: PanPhon (40%) + Híbrido (30%) + Coarse 2a (10%) + Glosa Lexical (20%)
        by_phon = sorted(lang_candidates, key=lambda c: (c["distancia_fonetica"], c["distancia_prefixo"]))
        by_hyb = sorted(lang_candidates, key=lambda c: (c["_hybrid"], c["distancia_fonetica"]))
        by_coarse = sorted(lang_candidates, key=lambda c: (c["_coarse"], c["distancia_fonetica"]))
        by_gloss = sorted(lang_candidates, key=lambda c: (c["_gloss"], c["distancia_fonetica"]))

        q_phon = max(1, round(0.40 * top_k_per_lang))
        q_hyb = max(1, round(0.30 * top_k_per_lang))
        q_coarse = max(1, round(0.10 * top_k_per_lang))
        q_gloss = max(1, top_k_per_lang - q_phon - q_hyb - q_coarse)

        chosen_lang = []
        seen_words = set()

        def _take(src_list, max_new):
            taken = 0
            for cand in src_list:
                if len(chosen_lang) >= top_k_per_lang or taken >= max_new:
                    break
                k_id = cand["_idx"]
                if k_id not in seen_words:
                    seen_words.add(k_id)
                    chosen_lang.append(cand)
                    taken += 1

        _take(by_phon, q_phon)
        _take(by_hyb, q_hyb)
        _take(by_coarse, q_coarse)
        _take([c for c in by_gloss if c["gloss_overlap_cnt"] > 0], q_gloss)
        _take(by_hyb, top_k_per_lang)
        _take(by_phon, top_k_per_lang)

        # Calcula distância ponderada PanPhon apenas nos <= top_k_per_lang selecionados
        for cand in chosen_lang:
            f_clean = clean_ipas[cand["_idx"]]
            cand["distancia_fonetica_weighted"] = round(
                _STRAT_COMP.weighted_feature_edit_distance_norm(cand["_pt_cmp"], f_clean), 4
            )
            cand.pop("_pt_cmp", None)
            cand.pop("_hybrid", None)
            cand.pop("_coarse", None)
            cand.pop("_gloss", None)

        all_candidates.extend(chosen_lang)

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
    (2 estágios: poda multi-visão Dolgopolsky/IPA/stem/glosa + PanPhon exato 26-dim),
    preservando definição, POS e número de sentidos no processo pai (baixo uso de RAM).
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

    if "num_senses" not in fw.columns:
        fw["num_senses"] = 1
    else:
        fw["num_senses"] = pd.to_numeric(fw["num_senses"], errors="coerce").fillna(1).astype(int)

    logger.info(f"Pré-indexando {len(fw)} palavras estrangeiras (modo compacto) e índice de glosas...")
    worker_buckets = {}
    meta_buckets = {}
    for lang, grp in fw.groupby("lingua_origem"):
        clean_list = grp["clean_ipa"].tolist()
        word_list = grp["palavra"].astype(str).tolist()
        ascii_list = [fold_ascii(w) for w in word_list]
        def_list = grp["definicao"].tolist()
        gloss_toks_list = [_gloss_tokens(d) for d in def_list]

        tok_counts: dict[str, int] = {}
        for toks in gloss_toks_list:
            for t in toks:
                tok_counts[t] = tok_counts.get(t, 0) + 1
        max_df = max(250, int(0.03 * len(gloss_toks_list)))
        tok_to_idx_raw: dict[str, list[int]] = {}
        for i, toks in enumerate(gloss_toks_list):
            for t in toks:
                if tok_counts[t] <= max_df:
                    tok_to_idx_raw.setdefault(t, []).append(i)

        tok_to_idx = {t: array("I", idxs) for t, idxs in tok_to_idx_raw.items()}
        gloss_len = array("H", (min(len(t), 65535) for t in gloss_toks_list))
        del gloss_toks_list, tok_to_idx_raw, tok_counts

        meta_buckets[lang] = {
            "palavra": word_list,
            "raw_ipa": grp["fonetica_ipa"].tolist(),
            "definicao": def_list,
            "pos": grp["pos"].tolist(),
            "num_senses": grp["num_senses"].tolist(),
        }
        worker_buckets[lang] = {
            "clean_ipa": clean_list,
            "skel": [ipa_to_skeleton(c) for c in clean_list],
            "cons": [ipa_consonants_only(c) for c in clean_list],
            "ascii": ascii_list,
            "stem": [strip_common_suffix(a) for a in ascii_list],
            "gloss_len": gloss_len,
            "tok_to_idx": tok_to_idx,
        }

    del fw
    gc.collect()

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

    workers = num_workers if num_workers is not None else (1 if len(tasks) <= 20 else min(os.cpu_count() or 2, 2))
    logger.info(
        f"Executando comparação fonética estratificada ({len(tasks)} palavras PT × "
        f"{len(worker_buckets)} línguas, top_k_per_lang={top_k_per_lang}, coarse={coarse_per_lang}) "
        f"com {workers} worker(s)..."
    )

    if workers <= 1:
        _init_strat_worker(worker_buckets, top_k_per_lang, coarse_per_lang)
        results = [_strat_worker_task(t) for t in tqdm(tasks, desc="Fonética Estratificada")]
    else:
        with Pool(
            processes=workers,
            initializer=_init_strat_worker,
            initargs=(worker_buckets, top_k_per_lang, coarse_per_lang),
        ) as pool:
            results = list(
                tqdm(
                    pool.imap(_strat_worker_task, tasks, chunksize=8),
                    total=len(tasks),
                    desc="Fonética Estratificada",
                )
            )

    # Hidrata metadados pesados apenas no processo pai
    for r in results:
        for cand in r.get("top_k_candidatas", []):
            lang = cand["lingua_origem"]
            idx = cand.pop("_idx")
            mb = meta_buckets[lang]
            cand["palavra_estrangeira"] = mb["palavra"][idx]
            cand["fonetica_estrangeira"] = mb["raw_ipa"][idx]
            cand["definicao_estrangeira"] = mb["definicao"][idx]
            cand["pos_estrangeira"] = mb["pos"][idx]
            cand["num_senses_foreign"] = int(mb["num_senses"][idx])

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
