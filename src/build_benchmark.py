"""
Fase 3 auxiliar — Construção automática de benchmark gold-standard estratificado.

Extrai de `data/raw/kaikki_portuguese.jsonl` pares documentados
`(palavra_pt, lingua_origem_real, etimo_real)` cobrindo todas as línguas-alvo
presentes em `foreign_words.csv`, com split estratificado `train / val / test`
sem vazamento de palavras e conjunto de controles negativos fora do escopo.
"""

import sentencepiece  # noqa: F401  # Deve vir antes de pandas/torch no Windows
import json
import logging
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    BENCHMARK_CSV,
    BENCHMARK_NEG_CSV,
    FOREIGN_WORDS_CSV,
    KAIKKI_PT_FILE,
    SKIP_POS,
    TARGET_LANGUAGES,
)
from src.data_collection import _extract_definition, _extract_ipa_from_sounds, _is_form_of_entry, _rule_based_ipa_pt

logger = logging.getLogger(__name__)

# Mapeamento de códigos Wiktionary → línguas canônicas de TARGET_LANGUAGES
LANG_CODE_TO_TARGET = {
    "la": "Latin", "la-vul": "Latin", "la-lat": "Latin", "la-med": "Latin", "la-new": "Latin", "la-ecc": "Latin",
    "es": "Spanish", "osp": "Spanish",
    "ar": "Arabic", "xaa": "Arabic",
    "fr": "French", "fro": "French", "frm": "French",
    "nl": "Dutch", "dum": "Dutch",
    "it": "Italian",
    "de": "German",
    "en": "English",
    "yo": "Yoruba",
    "ee": "Ewe",
    "tpw": "Old Tupi",
}

# Códigos fora do escopo para controles negativos
OUT_OF_SCOPE_CODES = {
    "grc": "Ancient Greek",
    "ja": "Japanese",
    "he": "Hebrew",
    "ru": "Russian",
    "sa": "Sanskrit",
    "zh": "Chinese",
}

_ORIGIN_TEMPLATES = {"bor", "lbor", "ubor", "slbor", "der", "inh"}
_LATIN_MACRONS = str.maketrans({
    "ā": "a", "ă": "a", "ē": "e", "ĕ": "e", "ī": "i", "ĭ": "i",
    "ō": "o", "ŏ": "o", "ū": "u", "ŭ": "u", "ȳ": "y", "ỹ": "y",
    "Ā": "A", "Ē": "E", "Ī": "I", "Ō": "O", "Ū": "U",
})
_ARABIC_HARAKAT_RE = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")


def normalize_etymon(text: str) -> str:
    """
    Normaliza étimos para comparação entre template PT e `foreign_words.csv`:
    remove mácrons latinos, harakat árabes, marcas combinantes (NFKD), prefixos '*'
    e apóstrofos/crases.
    """
    if not isinstance(text, str):
        return ""
    s = text.strip().lstrip("*-").rstrip("-")
    s = s.translate(_LATIN_MACRONS)
    s = _ARABIC_HARAKAT_RE.sub("", s)
    # Normaliza alif variantes em Árabe
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا")
    # Remove marcas combinantes (tremas/tons/diacríticos) preservando consistência
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"['’`]", "", s)
    return s.lower().strip()


def _load_foreign_lookup(foreign_csv: Path) -> tuple[dict[tuple[str, str], str], set[str]]:
    """Constrói lookup {(norm_word, lang): original_word} e conjunto de línguas presentes."""
    df = pd.read_csv(foreign_csv, usecols=["palavra", "fonetica_ipa", "lingua_origem"], encoding="utf-8")
    df = df[df["fonetica_ipa"].fillna("").astype(str).str.len() > 0]
    lookup: dict[tuple[str, str], str] = {}
    langs = set(df["lingua_origem"].dropna().unique())
    for w, lang in zip(df["palavra"].astype(str), df["lingua_origem"].astype(str)):
        nw = normalize_etymon(w)
        if nw and (nw, lang) not in lookup:
            lookup[(nw, lang)] = w
    return lookup, langs


def build_benchmark_datasets(
    kaikki_pt_file: Path = KAIKKI_PT_FILE,
    foreign_csv: Path = FOREIGN_WORDS_CSV,
    out_benchmark: Path = BENCHMARK_CSV,
    out_negatives: Path = BENCHMARK_NEG_CSV,
    max_per_lang: int = 120,
    max_negatives: int = 60,
    seed: int = 42,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    test_frac: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Constrói benchmark estratificado de origem conhecida (train/val/test)
    e conjunto de controles negativos fora do escopo.
    """
    rng = random.Random(seed)
    foreign_lookup, active_langs = _load_foreign_lookup(foreign_csv)
    valid_targets = set(TARGET_LANGUAGES) & active_langs

    logger.info(f"Construindo benchmark para línguas ativas: {sorted(valid_targets)}")

    candidates_by_lang: dict[str, list[dict]] = {lang: [] for lang in valid_targets}
    negatives_pool: list[dict] = []
    seen_pt: set[str] = set()
    seen_neg: set[str] = set()

    with open(kaikki_pt_file, "r", encoding="utf-8") as fh:
        for line in fh:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            word = entry.get("word", "").strip()
            pos = entry.get("pos", "")
            if not word or pos in SKIP_POS or pos == "name" or " " in word or "-" in word:
                continue

            senses = entry.get("senses", [])
            if not senses or _is_form_of_entry(senses):
                continue

            ipa = _extract_ipa_from_sounds(entry.get("sounds", []))
            if not ipa:
                ipa = _rule_based_ipa_pt(word)
            if not ipa:
                continue

            defn = _extract_definition(senses, max_glosses=3)
            if not defn:
                continue

            templates = entry.get("etymology_templates", [])
            if not templates:
                continue

            # Apenas o primeiro template define a origem imediata real
            t0 = templates[0]
            if t0.get("name") not in _ORIGIN_TEMPLATES:
                continue

            args = t0.get("args", {})
            code = args.get("2", "").strip()
            etymon = args.get("3", "").strip()

            # Evita símbolos vazios/hífen isolado ou reconstruções hipotéticas '*'
            if not etymon or etymon in ("-", "–", "—") or len(etymon) < 2 or etymon.startswith("*") or " " in etymon:
                continue

            tgt_lang = LANG_CODE_TO_TARGET.get(code)
            if tgt_lang and tgt_lang in valid_targets:
                if word in seen_pt:
                    continue
                norm_e = normalize_etymon(etymon)
                matched_foreign = foreign_lookup.get((norm_e, tgt_lang), "")
                if not matched_foreign:
                    # Tenta sem acentos gerais
                    norm_plain = "".join(
                        ch for ch in unicodedata.normalize("NFKD", norm_e)
                        if unicodedata.category(ch) != "Mn"
                    )
                    matched_foreign = foreign_lookup.get((norm_plain, tgt_lang), "")

                seen_pt.add(word)
                candidates_by_lang[tgt_lang].append({
                    "palavra": word,
                    "fonetica_ipa": ipa,
                    "definicao": defn,
                    "pos": pos,
                    "lingua_origem_real": tgt_lang,
                    "etimo_real": etymon,
                    "etimo_matched_foreign": matched_foreign,
                    "etimo_no_dataset": bool(matched_foreign),
                    "template_tipo": t0.get("name"),
                })

            elif code in OUT_OF_SCOPE_CODES and word not in seen_neg:
                seen_neg.add(word)
                negatives_pool.append({
                    "palavra": word,
                    "fonetica_ipa": ipa,
                    "definicao": defn,
                    "pos": pos,
                    "lingua_origem_real": OUT_OF_SCOPE_CODES[code],
                    "etimo_real": etymon,
                })

    # Amostragem estratificada priorizando pares cujo étimo está no dataset estrangeiro
    selected_rows = []
    for lang in sorted(valid_targets):
        pool = candidates_by_lang[lang]
        in_ds = [r for r in pool if r["etimo_no_dataset"]]
        out_ds = [r for r in pool if not r["etimo_no_dataset"]]
        rng.shuffle(in_ds)
        rng.shuffle(out_ds)

        # Prioriza fortemente palavras cujo étimo existe em foreign_words.csv (garante avaliabilidade real)
        chosen = in_ds[:max_per_lang]
        if len(chosen) < min(max_per_lang, 25) and out_ds:
            need = min(max_per_lang, len(in_ds) + len(out_ds)) - len(chosen)
            chosen.extend(out_ds[:need])

        # Split estratificado 60% train / 20% val / 20% test
        rng.shuffle(chosen)
        n = len(chosen)
        if n == 0:
            continue
        elif n == 1:
            splits = ["test"]
        elif n == 2:
            splits = ["train", "test"]
        elif n == 3:
            splits = ["train", "val", "test"]
        elif n == 4:
            splits = ["train", "train", "val", "test"]
        else:
            total_frac = max(train_frac + val_frac + test_frac, 1e-6)
            n_test = max(1, round((test_frac / total_frac) * n))
            n_val = max(1, round((val_frac / total_frac) * n))
            n_train = n - n_val - n_test
            if n_train < 1:
                n_train = 1
                n_test = max(1, (n - 1) // 2)
                n_val = max(1, n - n_train - n_test)
            splits = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test

        for row, sp in zip(chosen, splits):
            row["split"] = sp
            selected_rows.append(row)

    bench_df = pd.DataFrame(selected_rows)
    out_benchmark.parent.mkdir(parents=True, exist_ok=True)
    bench_df.to_csv(out_benchmark, index=False, encoding="utf-8")

    rng.shuffle(negatives_pool)
    neg_df = pd.DataFrame(negatives_pool[:max_negatives])
    neg_df.to_csv(out_negatives, index=False, encoding="utf-8")

    logger.info(f"Benchmark salvo: {out_benchmark} ({len(bench_df)} palavras)")
    logger.info(f"Controles negativos salvos: {out_negatives} ({len(neg_df)} palavras)")
    return bench_df, neg_df


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Constrói benchmark estratificado de origem conhecida")
    parser.add_argument("--max-per-lang", type=int, default=120)
    parser.add_argument("--max-negatives", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--test-frac", type=float, default=0.2)
    args = parser.parse_args()

    bench_df, neg_df = build_benchmark_datasets(
        max_per_lang=args.max_per_lang,
        max_negatives=args.max_negatives,
        seed=args.seed,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
    )
    print(f"\n=== Benchmark construído: {len(bench_df)} palavras ===")
    print(bench_df.groupby(["lingua_origem_real", "split"]).size().unstack(fill_value=0).to_string())
    print("\nCobertura etimo_no_dataset por língua:")
    print(bench_df.groupby("lingua_origem_real")["etimo_no_dataset"].agg(["count", "sum", "mean"]).to_string())
    print(f"\n=== Controles negativos: {len(neg_df)} palavras ===")
    if not neg_df.empty:
        print(neg_df["lingua_origem_real"].value_counts().to_string())


if __name__ == "__main__":
    main()
