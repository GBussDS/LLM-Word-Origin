"""
Fase 1b — Construção do dataset de palavras estrangeiras.

Processa dumps JSONL do Kaikki.org por língua (ou global) para extrair lemas
limpos das línguas-alvo com transcrições IPA, definições (glosas em inglês) e
classe gramatical (POS).
"""

import sentencepiece  # noqa: F401  # Deve ser importado antes de libs C no Windows
import csv
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    KAIKKI_ALL_URL,
    KAIKKI_ALL_FILE,
    FOREIGN_WORDS_CSV,
    TARGET_LANGUAGES,
    RAW_DIR,
    EPITRAN_LANG_CODES,
    SKIP_POS,
)

logger = logging.getLogger(__name__)

_EPITRAN_WARNED = False

# Línguas com ortografia altamente fonêmica onde G2P determinístico é útil
_PHONEMIC_G2P_LANGUAGES = {"Old Tupi", "Kimbundu", "Kongo", "Kikongo", "Umbundu", "Fon"}


# ─────────────────────────────────────────────────────────────────────────────
# Download
# ─────────────────────────────────────────────────────────────────────────────

def download_kaikki_all(url: str = KAIKKI_ALL_URL, dest: Path = KAIKKI_ALL_FILE, force: bool = False) -> Path:
    """
    Baixa o dump JSONL global (todos os idiomas) do Kaikki.org.
    ATENÇÃO: Este arquivo é muito grande (~10+ GB). O download pode demorar.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        logger.info(f"Arquivo já existe: {dest}  (use force=True para re-baixar)")
        return dest

    logger.info(f"Baixando dump global de {url} ...")
    logger.warning("⚠️  Este arquivo é muito grande (~10+ GB). O download pode demorar.")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        total=total_size, unit="B", unit_scale=True, desc="Download Global"
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))

    logger.info(f"Download concluído: {dest}  ({dest.stat().st_size / 1e9:.2f} GB)")
    return dest


def download_kaikki_by_language(language: str, dest_dir: Path = RAW_DIR, force: bool = False) -> Optional[Path]:
    """
    Baixa o JSONL de uma língua específica do Kaikki.org, tentando variantes de URL
    (útil para línguas com espaço no nome, como "Old Tupi").
    """
    dest = dest_dir / f"kaikki_{language.lower().replace(' ', '_')}.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force and dest.stat().st_size > 0:
        logger.info(f"[{language}] Já existe: {dest}")
        return dest

    dir_variants = [language.replace(" ", "%20")]
    file_variants = [
        language.replace(" ", "%20"),
        language.replace(" ", ""),
    ]

    candidate_urls = []
    for d_name in dir_variants:
        for f_name in file_variants:
            candidate_urls.append(
                f"https://kaikki.org/dictionary/{d_name}/kaikki.org-dictionary-{f_name}.jsonl"
            )

    for url in candidate_urls:
        logger.info(f"[{language}] Tentando baixar de {url} ...")
        try:
            response = requests.get(url, stream=True, timeout=60)
            if response.status_code == 404:
                continue
            response.raise_for_status()

            content_type = response.headers.get("content-type", "").lower()
            if "text/html" in content_type:
                continue

            total_size = int(response.headers.get("content-length", 0))
            with open(dest, "wb") as f, tqdm(
                total=total_size, unit="B", unit_scale=True, desc=f"Download {language}"
            ) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))

            if dest.stat().st_size == 0:
                dest.unlink(missing_ok=True)
                continue

            logger.info(f"[{language}] Download concluído: {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")
            return dest
        except requests.RequestException as e:
            logger.warning(f"[{language}] Falha em {url}: {e}")

    logger.warning(f"[{language}] Dump não disponível em nenhuma URL candidata.")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Extração de IPA, Definição e POS
# ─────────────────────────────────────────────────────────────────────────────

def _extract_ipa_from_sounds(sounds: list[dict]) -> str:
    """Extrai a primeira transcrição IPA válida do campo 'sounds'."""
    for s in sounds:
        ipa = s.get("ipa", "")
        if ipa:
            cleaned = ipa.strip("/").strip("[]").strip()
            if cleaned:
                return cleaned
    return ""


def _extract_definition(senses: list[dict], max_glosses: int = 3) -> str:
    """Extrai até `max_glosses` glosas únicas em inglês separadas por '; '."""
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
    return "; ".join(glosses)


_PT_BORROWING_TEMPLATES = {"bor", "lbor", "ubor", "slbor", "der", "inh"}
_PT_BORROWING_PREFIXES = (
    "borrowed from portuguese",
    "from portuguese",
    "unadapted borrowing from portuguese",
    "learned borrowing from portuguese",
)


def _is_form_of_entry(senses: list[dict]) -> bool:
    """Retorna True se todos os senses são apenas flexões/variantes ou redirecionamentos (form_of / alt_of)."""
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


def _is_borrowed_from_portuguese(entry: dict) -> bool:
    """
    Filtro causal: identifica verbetes estrangeiros cuja origem imediata registrada
    no Kaikki/Wiktionary é um empréstimo DO português (evita loops circulares de direção).
    """
    tpls = entry.get("etymology_templates") or []
    if tpls:
        t0 = tpls[0]
        if (
            t0.get("name") in _PT_BORROWING_TEMPLATES
            and str((t0.get("args") or {}).get("2", "")).strip().lower() == "pt"
        ):
            return True

    etym_text = str(entry.get("etymology_text", "") or "").strip().lower()
    return etym_text.startswith(_PT_BORROWING_PREFIXES)


@lru_cache(maxsize=16)
def _get_epitran_instance(lang_code: str):
    """Instancia e cacheia Epitran por código de língua."""
    import epitran
    return epitran.Epitran(lang_code)


def _get_epitran_ipa(word: str, lang_code: str) -> str:
    """Fallback: gera IPA via Epitran cacheado."""
    global _EPITRAN_WARNED
    try:
        epi = _get_epitran_instance(lang_code)
        return epi.transliterate(word)
    except Exception as e:
        if not _EPITRAN_WARNED:
            logger.warning(f"Epitran indisponível ({lang_code}): {e}. Seguindo sem Epitran.")
            _EPITRAN_WARNED = True
        return ""


def _rule_based_ipa_foreign(word: str, language: str) -> str:
    """
    G2P fonêmico leve e documentado para línguas de baixo recurso com ortografia
    quase 1-para-1 fonêmica (Old Tupi, Kimbundu, Kongo/Kikongo, Umbundu, Fon).
    """
    if language not in _PHONEMIC_G2P_LANGUAGES:
        return ""

    w = word.strip().lower()
    if not w:
        return ""

    # Mapeamento especial de ortografia do Tupi Antigo (Navarro / Wiktionary)
    if language == "Old Tupi":
        out = []
        i = 0
        n = len(w)
        while i < n:
            if w[i:i + 2] == "nh":
                out.append("ɲ")
                i += 2
                continue
            if w[i:i + 2] in ("tx", "ch"):
                out.append("tʃ")
                i += 2
                continue
            if w[i:i + 2] == "qu":
                out.append("k" if (i + 2 < n and w[i + 2] in "eiéêí") else "kw")
                i += 2
                continue
            if w[i:i + 2] == "gu":
                out.append("ɡ" if (i + 2 < n and w[i + 2] in "eiéêí") else "ɡw")
                i += 2
                continue
            ch = w[i]
            tupi_map = {
                "î": "j", "y": "ɨ", "ŷ": "ɨ", "û": "w",
                "ã": "a\u0303", "ẽ": "e\u0303", "ĩ": "i\u0303",
                "õ": "o\u0303", "ũ": "u\u0303", "ỹ": "ɨ\u0303",
                "á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u",
                "r": "ɾ", "x": "ʃ", "g": "ɡ", "c": "k", "'": "ʔ", "’": "ʔ",
            }
            out.append(tupi_map.get(ch, ch))
            i += 1
        return "".join(out)

    # Ortografias Bantu / Gbe (Kimbundu, Kongo, Umbundu, Fon)
    out = []
    i = 0
    n = len(w)
    while i < n:
        digraph = w[i:i + 2]
        if digraph == "ny":
            out.append("ɲ")
            i += 2
            continue
        if digraph == "ng":
            out.append("ŋɡ")
            i += 2
            continue
        if digraph == "sh" or digraph == "ch":
            out.append("ʃ")
            i += 2
            continue
        ch = w[i]
        bantu_map = {
            "c": "tʃ", "j": "ʒ", "g": "ɡ", "r": "ɾ", "x": "ʃ", "y": "j",
            "ɛ": "ɛ", "ɔ": "ɔ", "ɖ": "ɖ", "gb": "ɡb",
            "á": "a", "à": "a", "é": "e", "è": "e", "í": "i", "ì": "i",
            "ó": "o", "ò": "o", "ú": "u", "ù": "u",
        }
        out.append(bantu_map.get(ch, ch))
        i += 1
    return "".join(out)


def _ipa_priority(ipa_source: str) -> int:
    """Prioridade de fonte IPA para deduplicação (maior = melhor)."""
    return {"kaikki": 3, "epitran": 2, "rule_g2p": 1}.get(ipa_source, 0)


# ─────────────────────────────────────────────────────────────────────────────
# Streaming e extração limpa
# ─────────────────────────────────────────────────────────────────────────────

def iter_foreign_words_from_file(
    jsonl_path: Path,
    language: str,
    use_epitran_fallback: bool = True,
    clean_only: bool = True,
):
    """
    Gera palavras de uma língua específica a partir de um JSONL do Kaikki.

    Quando `clean_only=True`:
    - Remove entradas puramente flexionadas (`form_of`).
    - Remove classes ruidosas (`SKIP_POS`, `name` / nomes próprios), compostos com espaço/hífen e entradas sem glosa.
    - Deduplica por palavra priorizando entradas que possuem IPA nativo do Kaikki.
    """
    # Guarda apenas tupla compacta por palavra durante a varredura da língua
    # word -> (ipa, definicao, pos, ipa_source, num_senses)
    best_by_word: dict[str, tuple[str, str, str, str, int]] = {}
    order: list[str] = []

    logger.info(f"[{language}] Processando {jsonl_path.name} (clean_only={clean_only}) ...")

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            entry_lang = entry.get("lang", "")
            if entry_lang and entry_lang != language:
                continue

            word = entry.get("word", "").strip()
            if not word:
                continue

            pos = entry.get("pos", "")
            senses = entry.get("senses", [])
            if not senses:
                continue

            if clean_only:
                if pos in SKIP_POS or pos == "name":
                    continue
                if " " in word or "-" in word:
                    continue
                if _is_form_of_entry(senses):
                    continue
                if _is_borrowed_from_portuguese(entry):
                    continue

            definicao = _extract_definition(senses)
            if clean_only and not definicao:
                continue

            num_senses = max(1, len(senses))
            ipa = _extract_ipa_from_sounds(entry.get("sounds", []))
            ipa_source = "kaikki" if ipa else ""

            if not ipa and use_epitran_fallback:
                epitran_code = EPITRAN_LANG_CODES.get(language)
                if epitran_code:
                    ipa = _get_epitran_ipa(word, epitran_code)
                    if ipa:
                        ipa_source = "epitran"

            if not ipa:
                ipa = _rule_based_ipa_foreign(word, language)
                if ipa:
                    ipa_source = "rule_g2p"

            if word not in best_by_word:
                best_by_word[word] = (ipa, definicao, pos, ipa_source, num_senses)
                order.append(word)
            else:
                prev_ipa, prev_def, prev_pos, prev_src, prev_senses = best_by_word[word]
                merged_senses = max(prev_senses, num_senses)
                if _ipa_priority(ipa_source) > _ipa_priority(prev_src):
                    best_by_word[word] = (ipa, definicao or prev_def, pos or prev_pos, ipa_source, merged_senses)
                else:
                    best_by_word[word] = (prev_ipa, prev_def, prev_pos, prev_src, merged_senses)

    for word in order:
        ipa, definicao, pos, ipa_source, num_senses = best_by_word[word]
        yield {
            "palavra": word,
            "fonetica_ipa": ipa,
            "lingua_origem": language,
            "definicao": definicao,
            "pos": pos,
            "ipa_source": ipa_source,
            "num_senses": num_senses,
        }

    logger.info(f"[{language}] {len(order)} palavras extraídas.")


def extract_foreign_words_from_file(
    jsonl_path: Path,
    language: str,
    use_epitran_fallback: bool = True,
    clean_only: bool = True,
) -> list[dict]:
    """Compatibilidade retroativa: retorna lista de palavras extraídas."""
    return list(
        iter_foreign_words_from_file(
            jsonl_path=jsonl_path,
            language=language,
            use_epitran_fallback=use_epitran_fallback,
            clean_only=clean_only,
        )
    )


def extract_foreign_words_from_global_dump(
    jsonl_path: Path = KAIKKI_ALL_FILE,
    target_languages: set[str] = TARGET_LANGUAGES,
    use_epitran_fallback: bool = True,
    clean_only: bool = True,
) -> list[dict]:
    """Extrai palavras limpas de todas as línguas-alvo do dump JSONL global."""
    best_by_key: dict[tuple[str, str], tuple[str, str, str, str, int]] = {}
    order: list[tuple[str, str]] = []
    lang_counts = {lang: 0 for lang in target_languages}

    logger.info(f"Processando dump global: {jsonl_path}")
    logger.info(f"Línguas-alvo: {sorted(target_languages)}")

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Filtrando Global"):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            lang = entry.get("lang", "")
            if lang not in target_languages:
                continue

            word = entry.get("word", "").strip()
            if not word:
                continue

            pos = entry.get("pos", "")
            senses = entry.get("senses", [])
            if not senses:
                continue

            if clean_only:
                if pos in SKIP_POS or pos == "name":
                    continue
                if " " in word or "-" in word:
                    continue
                if _is_form_of_entry(senses):
                    continue
                if _is_borrowed_from_portuguese(entry):
                    continue

            definicao = _extract_definition(senses)
            if clean_only and not definicao:
                continue

            num_senses = max(1, len(senses))
            ipa = _extract_ipa_from_sounds(entry.get("sounds", []))
            ipa_source = "kaikki" if ipa else ""
            if not ipa and use_epitran_fallback:
                epitran_code = EPITRAN_LANG_CODES.get(lang)
                if epitran_code:
                    ipa = _get_epitran_ipa(word, epitran_code)
                    if ipa:
                        ipa_source = "epitran"
            if not ipa:
                ipa = _rule_based_ipa_foreign(word, lang)
                if ipa:
                    ipa_source = "rule_g2p"

            key = (word, lang)
            if key not in best_by_key:
                best_by_key[key] = (ipa, definicao, pos, ipa_source, num_senses)
                order.append(key)
                lang_counts[lang] += 1
            else:
                prev_ipa, prev_def, prev_pos, prev_src, prev_senses = best_by_key[key]
                merged_senses = max(prev_senses, num_senses)
                if _ipa_priority(ipa_source) > _ipa_priority(prev_src):
                    best_by_key[key] = (ipa, definicao or prev_def, pos or prev_pos, ipa_source, merged_senses)
                else:
                    best_by_key[key] = (prev_ipa, prev_def, prev_pos, prev_src, merged_senses)

    results = []
    for word, lang in order:
        ipa, definicao, pos, ipa_source, num_senses = best_by_key[(word, lang)]
        results.append({
            "palavra": word,
            "fonetica_ipa": ipa,
            "lingua_origem": lang,
            "definicao": definicao,
            "pos": pos,
            "ipa_source": ipa_source,
            "num_senses": num_senses,
        })

    logger.info("Palavras extraídas por língua:")
    for lang, count in sorted(lang_counts.items(), key=lambda x: -x[1]):
        if count > 0:
            logger.info(f"  {lang}: {count}")

    logger.info(f"Total: {len(results)} palavras estrangeiras.")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Salvar CSV
# ─────────────────────────────────────────────────────────────────────────────

def save_foreign_words_csv(
    words: list[dict],
    output_path: Path = FOREIGN_WORDS_CSV,
) -> Path:
    """Salva o dataset de palavras estrangeiras em CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["palavra", "fonetica_ipa", "lingua_origem"]
    for opt_col in ("definicao", "pos", "ipa_source", "num_senses"):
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
    """Ponto de entrada CLI."""
    import argparse

    parser = argparse.ArgumentParser(description="Constrói dataset de palavras estrangeiras via Kaikki.org")
    parser.add_argument(
        "--strategy", choices=["per-language", "global-dump"], default="per-language",
        help="Estratégia de download: 'per-language' (recomendado) ou 'global-dump'"
    )
    parser.add_argument("--skip-download", action="store_true", help="Pular download")
    parser.add_argument("--no-epitran", action="store_true", help="Não usar Epitran como fallback")
    parser.add_argument("--include-forms", action="store_true", help="Incluir flexões form_of, nomes próprios e compostos")
    parser.add_argument("--output", type=str, default=None, help="Caminho do CSV de saída")
    parser.add_argument(
        "--languages", nargs="+", default=None,
        help="Lista de línguas (sobrepõe TARGET_LANGUAGES)"
    )
    args = parser.parse_args()

    output_path = Path(args.output) if args.output else FOREIGN_WORDS_CSV
    target_langs = set(args.languages) if args.languages else TARGET_LANGUAGES
    clean_only = not args.include_forms

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["palavra", "fonetica_ipa", "lingua_origem", "definicao", "pos", "ipa_source", "num_senses"]
    total = 0

    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()

        if args.strategy == "per-language":
            for lang in sorted(target_langs):
                if not args.skip_download:
                    jsonl_path = download_kaikki_by_language(lang)
                    if jsonl_path is None:
                        logger.warning(f"[{lang}] Pulando — download falhou.")
                        continue
                else:
                    jsonl_path = RAW_DIR / f"kaikki_{lang.lower().replace(' ', '_')}.jsonl"
                    if not jsonl_path.exists():
                        logger.warning(f"[{lang}] Pulando — arquivo não encontrado: {jsonl_path}")
                        continue

                for row in iter_foreign_words_from_file(
                    jsonl_path=jsonl_path,
                    language=lang,
                    use_epitran_fallback=not args.no_epitran,
                    clean_only=clean_only,
                ):
                    writer.writerow(row)
                    total += 1

        else:
            if not args.skip_download:
                download_kaikki_all()

            all_words = extract_foreign_words_from_global_dump(
                target_languages=target_langs,
                use_epitran_fallback=not args.no_epitran,
                clean_only=clean_only,
            )
            writer.writerows(all_words)
            total = len(all_words)

    logger.info(f"CSV salvo: {output_path}  ({total} linhas)")
    print(f"\n[OK] {total} palavras estrangeiras -> {output_path}")


if __name__ == "__main__":
    main()
