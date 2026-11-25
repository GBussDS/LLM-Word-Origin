"""
Fase 1a — Coleta de palavras portuguesas com etimologia desconhecida.

Processa o dump JSONL do Kaikki.org (Wiktionary Português) para extrair
palavras cuja etimologia é descrita como "desconhecida", "obscura" ou "incerta".
Gera IPA via Epitran (ou fallback fonêmico determinístico) quando o dump não
fornece transcrição fonética.
"""

import sentencepiece  # noqa: F401  # Deve vir antes de libs C no Windows
import csv
import json
import logging
import re
from functools import lru_cache
from pathlib import Path

import requests
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    KAIKKI_PT_URL,
    KAIKKI_PT_FILE,
    PT_WORDS_CSV,
    PT_UNKNOWN_CLEAN_CSV,
    ETYMOLOGY_FILTER_TERMS,
    EPITRAN_LANG_CODES,
    SKIP_POS,
)

logger = logging.getLogger(__name__)

_EPITRAN_WARNED = False
_UNKNOWN_START_RE = re.compile(
    r"^(?:of\s+)?(?:unknown|uncertain|obscure|unclear|disputed)\b", re.IGNORECASE
)
_KNOWN_START_RE = re.compile(
    r"^(?:from|borrowed\s+from|inherited\s+from|derived\s+from|"
    r"learned\s+borrowing|unadapted\s+borrowing|semi-learned|calque\s+of)\b",
    re.IGNORECASE,
)
_KNOWN_ORIGIN_TEMPLATES = {
    "bor", "lbor", "ubor", "slbor", "inh", "der",
    "af", "suffix", "prefix", "compound", "blend", "calque", "psm",
}


# ─────────────────────────────────────────────────────────────────────────────
# Download
# ─────────────────────────────────────────────────────────────────────────────

def download_kaikki_pt(url: str = KAIKKI_PT_URL, dest: Path = KAIKKI_PT_FILE, force: bool = False) -> Path:
    """
    Baixa o dump JSONL do Wiktionary Português via Kaikki.org.
    Se o arquivo já existe e `force=False`, pula o download.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        logger.info(f"Arquivo já existe: {dest}  (use force=True para re-baixar)")
        return dest

    logger.info(f"Baixando dump PT de {url} ...")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        total=total_size, unit="B", unit_scale=True, desc="Download PT"
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))

    logger.info(f"Download concluído: {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


# ─────────────────────────────────────────────────────────────────────────────
# Extração de IPA
# ─────────────────────────────────────────────────────────────────────────────

def _extract_ipa_from_sounds(sounds: list[dict]) -> str:
    """
    Extrai a primeira transcrição IPA disponível do campo 'sounds' do Kaikki.
    Prefere pronúncia brasileira quando marcada, senão a primeira válida.
    """
    first_ipa = ""
    for s in sounds:
        ipa = s.get("ipa", "")
        if not ipa:
            continue
        cleaned = ipa.strip("/").strip("[]").strip()
        if not cleaned:
            continue
        tags = [t.lower() for t in s.get("tags", [])]
        if any("brazil" in t for t in tags):
            return cleaned
        if not first_ipa:
            first_ipa = cleaned
    return first_ipa


@lru_cache(maxsize=16)
def _get_epitran_instance(lang_code: str):
    """Instancia e cacheia Epitran por código de língua."""
    import epitran
    return epitran.Epitran(lang_code)


def _get_epitran_ipa(word: str, lang_code: str = "por-Latn") -> str:
    """Fallback: gera IPA a partir da grafia usando Epitran cacheado."""
    global _EPITRAN_WARNED
    try:
        epi = _get_epitran_instance(lang_code)
        return epi.transliterate(word)
    except Exception as e:
        if not _EPITRAN_WARNED:
            logger.warning(f"Epitran indisponível ({lang_code}): {e}. Usando G2P determinístico.")
            _EPITRAN_WARNED = True
        return ""


def _rule_based_ipa_pt(word: str) -> str:
    """
    Fallback G2P determinístico leve para português brasileiro quando nem
    Kaikki nem Epitran fornecem IPA (evita strings vazias em PanPhon).
    """
    w = word.strip().lower()
    if not w:
        return ""
    # Normaliza dígrafos e vogais nasais básicas
    vowels = set("aeiouáàâãéêíóôõú")
    out = []
    i = 0
    n = len(w)
    while i < n:
        ch = w[i]
        nxt = w[i + 1] if i + 1 < n else ""
        prv = w[i - 1] if i > 0 else ""

        # Dígrafos consonantais
        if w[i:i + 2] == "ch":
            out.append("ʃ")
            i += 2
            continue
        if w[i:i + 2] == "lh":
            out.append("ʎ")
            i += 2
            continue
        if w[i:i + 2] == "nh":
            out.append("ɲ")
            i += 2
            continue
        if w[i:i + 2] == "rr":
            out.append("ʁ")
            i += 2
            continue
        if w[i:i + 2] == "ss":
            out.append("s")
            i += 2
            continue
        if w[i:i + 2] == "qu":
            if i + 2 < n and w[i + 2] in ("e", "i", "é", "ê", "í"):
                out.append("k")
            else:
                out.append("kw")
            i += 2
            continue
        if w[i:i + 2] == "gu":
            if i + 2 < n and w[i + 2] in ("e", "i", "é", "ê", "í"):
                out.append("ɡ")
            else:
                out.append("ɡw")
            i += 2
            continue
        if w[i:i + 2] in ("sc", "xc") and i + 2 < n and w[i + 2] in ("e", "i", "é", "ê", "í"):
            out.append("s")
            i += 2
            continue

        # Consoantes contextuais
        if ch == "ç":
            out.append("s")
        elif ch == "c":
            out.append("s" if nxt in ("e", "i", "é", "ê", "í") else "k")
        elif ch == "g":
            out.append("ʒ" if nxt in ("e", "i", "é", "ê", "í") else "ɡ")
        elif ch == "j":
            out.append("ʒ")
        elif ch == "h":
            pass  # mudo no início/meio
        elif ch == "r":
            if i == 0 or i == n - 1 or prv in ("n", "l", "s"):
                out.append("ʁ")
            else:
                out.append("ɾ")
        elif ch == "s":
            if prv in vowels and nxt in vowels:
                out.append("z")
            else:
                out.append("s")
        elif ch == "x":
            out.append("ʃ")
        elif ch == "z":
            out.append("s" if i == n - 1 else "z")
        elif ch == "l":
            if i == n - 1 or nxt not in vowels:
                out.append("w")
            else:
                out.append("l")
        elif ch in ("m", "n") and (i == n - 1 or nxt not in vowels) and prv in vowels:
            # Nasalização simples da vogal anterior
            if out:
                out[-1] = out[-1] + "\u0303"
        elif ch == "ã":
            out.append("ɐ\u0303")
        elif ch == "õ":
            out.append("õ")
        elif ch in ("á", "à"):
            out.append("a")
        elif ch == "â":
            out.append("ɐ")
        elif ch in ("é",):
            out.append("ɛ")
        elif ch in ("ê", "e"):
            out.append("i" if i == n - 1 else "e")
        elif ch in ("í", "i"):
            out.append("i")
        elif ch == "ó":
            out.append("ɔ")
        elif ch in ("ô", "o"):
            out.append("u" if i == n - 1 else "o")
        elif ch in ("ú", "u"):
            out.append("u")
        elif ch == "v":
            out.append("v")
        elif ch in ("b", "d", "f", "k", "m", "n", "p", "t"):
            out.append(ch)
        elif ch == "w":
            out.append("w")
        elif ch == "y":
            out.append("i")
        i += 1
    return "".join(out)


# ─────────────────────────────────────────────────────────────────────────────
# Extração de definição e filtros etimológicos
# ─────────────────────────────────────────────────────────────────────────────

def _extract_definition(senses: list[dict], max_glosses: int = 4) -> str:
    """Junta as glosas únicas dos senses numa string separada por '; '."""
    glosses = []
    seen = set()
    for sense in senses:
        raw_glosses = sense.get("raw_glosses", [])
        gs = sense.get("glosses", [])
        text = raw_glosses[0] if raw_glosses else (gs[0] if gs else "")
        text = str(text).strip()
        if text and text not in seen:
            seen.add(text)
            glosses.append(text)
            if len(glosses) >= max_glosses:
                break
    return "; ".join(glosses) if glosses else ""


def _is_form_of_entry(senses: list[dict]) -> bool:
    """Retorna True se todos os senses da entrada são flexões ou redirecionamentos (form_of / alt_of)."""
    if not senses:
        return True
    return all(
        (
            "form_of" in s
            or "form-of" in s.get("tags", [])
            or "alt_of" in s
            or "alt-of" in s.get("tags", [])
        )
        for s in senses
    )


def _has_unknown_etymology(entry: dict, strict: bool = False) -> bool:
    """
    Retorna True se a etimologia do registro indica origem desconhecida/obscura/incerta.

    Quando `strict=True`, exige que a origem IMEDIATA seja desconhecida (descarta
    palavras cuja origem imediata é conhecida, ex. "Borrowed from Spanish X, of uncertain origin").
    """
    etymology = entry.get("etymology_text", "").strip()
    etymology_lower = etymology.lower()
    templates = entry.get("etymology_templates", [])

    if strict:
        # Descarta se existe template de empréstimo/derivação conhecida antes de unk
        first_tpl_name = templates[0].get("name", "") if templates else ""
        if first_tpl_name in _KNOWN_ORIGIN_TEMPLATES:
            return False
        if _KNOWN_START_RE.match(etymology_lower) and not _UNKNOWN_START_RE.match(etymology_lower):
            return False

        has_unk_tpl = any(t.get("name") == "unk" for t in templates)
        has_unk_start = bool(_UNKNOWN_START_RE.match(etymology_lower))
        has_pt_term = any(term in etymology_lower for term in ETYMOLOGY_FILTER_TERMS[:10])
        return has_unk_tpl or has_unk_start or has_pt_term

    # Modo retrocompatível
    if not etymology_lower:
        for t in templates:
            if t.get("name") == "unk":
                return True
            expansion = t.get("expansion", "").lower()
            if any(term in expansion for term in ETYMOLOGY_FILTER_TERMS):
                return True
        return False

    if any(t.get("name") == "unk" for t in templates):
        return True
    if _UNKNOWN_START_RE.match(etymology_lower):
        return True
    return any(term in etymology_lower for term in ETYMOLOGY_FILTER_TERMS)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline principal
# ─────────────────────────────────────────────────────────────────────────────

def extract_unknown_origin_words(
    jsonl_path: Path = KAIKKI_PT_FILE,
    use_epitran_fallback: bool = True,
    strict_unknown: bool = False,
    use_rule_fallback: bool = True,
) -> list[dict]:
    """
    Lê o dump JSONL do Kaikki/Wiktionary PT e retorna as palavras
    cuja etimologia é desconhecida/obscura/incerta.

    Args:
        jsonl_path: Caminho para o JSONL PT do Kaikki.
        use_epitran_fallback: Usa Epitran quando não há IPA no dump.
        strict_unknown: Filtra apenas lemas simples (non-name, non-form_of)
            com origem IMEDIATA realmente desconhecida.
        use_rule_fallback: Usa G2P determinístico para PT caso Epitran falhe/ausente.
    """
    by_word: dict[str, dict] = {}
    order: list[str] = []

    logger.info(f"Processando {jsonl_path} (strict_unknown={strict_unknown}) ...")
    total_lines = sum(1 for _ in open(jsonl_path, "r", encoding="utf-8"))

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=total_lines, desc="Filtrando PT"):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            if not _has_unknown_etymology(entry, strict=strict_unknown):
                continue

            word = entry.get("word", "").strip()
            if not word:
                continue

            pos = entry.get("pos", "")
            senses = entry.get("senses", [])

            if strict_unknown:
                if pos in SKIP_POS or pos == "name":
                    continue
                if " " in word or "-" in word:
                    continue
                if _is_form_of_entry(senses):
                    continue

            definition = _extract_definition(senses)
            if strict_unknown and not definition:
                continue

            # IPA
            ipa = _extract_ipa_from_sounds(entry.get("sounds", []))
            ipa_source = "kaikki" if ipa else ""
            if not ipa and use_epitran_fallback:
                ipa = _get_epitran_ipa(word, EPITRAN_LANG_CODES.get("Portuguese", "por-Latn"))
                if ipa:
                    ipa_source = "epitran"
            if not ipa and use_rule_fallback and (use_epitran_fallback or strict_unknown):
                ipa = _rule_based_ipa_pt(word)
                if ipa:
                    ipa_source = "rule_g2p"

            etymology_raw = entry.get("etymology_text", "")
            record = {
                "palavra": word,
                "fonetica_ipa": ipa,
                "definicao": definition,
                "etimologia_raw": etymology_raw,
                "pos": pos,
                "ipa_source": ipa_source,
            }

            if word not in by_word:
                by_word[word] = record
                order.append(word)
            elif strict_unknown:
                # Atualiza se a nova entrada tiver IPA melhor (kaikki > epitran > rule_g2p)
                prev_src = by_word[word].get("ipa_source", "")
                if ipa_source == "kaikki" and prev_src != "kaikki":
                    by_word[word] = record

    results = [by_word[w] for w in order]
    logger.info(f"Encontradas {len(results)} palavras PT com etimologia desconhecida.")
    return results


def save_pt_words_csv(
    words: list[dict],
    output_path: Path = PT_WORDS_CSV,
) -> Path:
    """
    Salva a lista de palavras PT em CSV.
    Preserva colunas opcionais ('origem_imediata', 'pos', 'ipa_source') se presentes.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["palavra", "fonetica_ipa", "definicao", "etimologia_raw"]
    for opt_col in ("origem_imediata", "pos", "ipa_source"):
        if any(opt_col in w for w in words):
            fieldnames.append(opt_col)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(words)

    logger.info(f"CSV salvo: {output_path}  ({len(words)} linhas)")
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """Ponto de entrada CLI: download + extração + CSV."""
    import argparse

    parser = argparse.ArgumentParser(description="Coleta palavras PT de origem desconhecida do Kaikki.org")
    parser.add_argument("--skip-download", action="store_true", help="Pular download (usar arquivo local)")
    parser.add_argument("--no-epitran", action="store_true", help="Não usar Epitran como fallback de IPA")
    parser.add_argument("--strict", action="store_true", help="Filtrar apenas lemas limpos de origem imediata desconhecida")
    parser.add_argument("--input", type=str, default=None, help="Caminho do JSONL (sobrepõe padrão)")
    parser.add_argument("--output", type=str, default=None, help="Caminho do CSV de saída")
    args = parser.parse_args()

    jsonl_path = Path(args.input) if args.input else KAIKKI_PT_FILE
    default_out = PT_UNKNOWN_CLEAN_CSV if args.strict else PT_WORDS_CSV
    output_path = Path(args.output) if args.output else default_out

    if not args.skip_download:
        download_kaikki_pt()

    words = extract_unknown_origin_words(
        jsonl_path=jsonl_path,
        use_epitran_fallback=not args.no_epitran,
        strict_unknown=args.strict,
    )

    save_pt_words_csv(words, output_path)
    print(f"\n[OK] {len(words)} palavras extraídas -> {output_path}")


if __name__ == "__main__":
    main()
