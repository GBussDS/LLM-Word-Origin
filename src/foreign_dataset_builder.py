"""
Fase 1b — Construção do dataset de palavras estrangeiras.

Processa o dump JSONL global do Kaikki.org (todos os idiomas do Wiktionary)
para extrair palavras das línguas-alvo (europeias + africanas) com suas
transcrições IPA.
"""

import sentencepiece  # Deve ser importado antes de qualquer outra lib no Windows para evitar Access Violation
import json
import csv
import logging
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
    PROCESSED_DIR,
    EPITRAN_LANG_CODES,
)

logger = logging.getLogger(__name__)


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
    Alternativa ao dump global: baixa o JSONL de uma língua específica.
    Formato da URL: https://kaikki.org/dictionary/{Language}/kaikki.org-dictionary-{Language}.jsonl

    Muito mais leve que o dump global — recomendado para desenvolvimento.
    """
    # Normaliza o nome da língua para formato URL do Kaikki
    lang_url_name = language.replace(" ", "%20")
    url = f"https://kaikki.org/dictionary/{lang_url_name}/kaikki.org-dictionary-{lang_url_name}.jsonl"
    dest = dest_dir / f"kaikki_{language.lower().replace(' ', '_')}.jsonl"

    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        logger.info(f"[{language}] Já existe: {dest}")
        return dest

    logger.info(f"[{language}] Baixando de {url} ...")
    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
    except requests.RequestException as e:
        logger.warning(f"[{language}] Falha no download: {e}")
        return None

    total_size = int(response.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        total=total_size, unit="B", unit_scale=True, desc=f"Download {language}"
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))

    logger.info(f"[{language}] Download concluído: {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


# ─────────────────────────────────────────────────────────────────────────────
# Extração
# ─────────────────────────────────────────────────────────────────────────────

def _extract_ipa_from_sounds(sounds: list[dict]) -> str:
    """Extrai a primeira transcrição IPA do campo 'sounds'."""
    for s in sounds:
        ipa = s.get("ipa", "")
        if ipa:
            return ipa.strip("/").strip("[]")
    return ""


def _get_epitran_ipa(word: str, lang_code: str) -> str:
    """Fallback: gera IPA via Epitran."""
    try:
        import epitran
        epi = epitran.Epitran(lang_code)
        return epi.transliterate(word)
    except Exception as e:
        logger.debug(f"Epitran falhou para '{word}' ({lang_code}): {e}")
        return ""


def iter_foreign_words_from_file(
    jsonl_path: Path,
    language: str,
    use_epitran_fallback: bool = True,
):
    """
    Gera (yield) palavras de uma língua específica a partir de um arquivo JSONL do Kaikki.

    Versão streaming: processa linha a linha sem acumular na memória.
    Para dumps por-língua, todos os registros são da mesma língua.
    Para o dump global, filtra pela chave 'lang'.
    """
    seen_words: set[str] = set()
    count = 0

    logger.info(f"[{language}] Processando {jsonl_path.name} ...")

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Filtra pela língua se for dump global
            entry_lang = entry.get("lang", "")
            if entry_lang and entry_lang != language:
                continue

            word = entry.get("word", "").strip()
            if not word or word in seen_words:
                continue

            # Pula entradas sem significado real (redirects, etc.)
            senses = entry.get("senses", [])
            if not senses:
                continue

            seen_words.add(word)

            # IPA
            ipa = _extract_ipa_from_sounds(entry.get("sounds", []))
            if not ipa and use_epitran_fallback:
                epitran_code = EPITRAN_LANG_CODES.get(language)
                if epitran_code:
                    ipa = _get_epitran_ipa(word, epitran_code)

            count += 1
            yield {
                "palavra": word,
                "fonetica_ipa": ipa,
                "lingua_origem": language,
            }

    logger.info(f"[{language}] {count} palavras extraídas.")


def extract_foreign_words_from_file(
    jsonl_path: Path,
    language: str,
    use_epitran_fallback: bool = True,
) -> list[dict]:
    """Compatibilidade retroativa: retorna lista (usa streaming internamente)."""
    return list(iter_foreign_words_from_file(jsonl_path, language, use_epitran_fallback))


def extract_foreign_words_from_global_dump(
    jsonl_path: Path = KAIKKI_ALL_FILE,
    target_languages: set[str] = TARGET_LANGUAGES,
    use_epitran_fallback: bool = True,
) -> list[dict]:
    """
    Extrai palavras de todas as línguas-alvo do dump JSONL global.
    Para arquivos muito grandes, processa em streaming (linha por linha).
    """
    results = []
    seen = {}  # {(word, lang): True}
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
            if not word or (word, lang) in seen:
                continue

            senses = entry.get("senses", [])
            if not senses:
                continue

            seen[(word, lang)] = True

            # IPA
            ipa = _extract_ipa_from_sounds(entry.get("sounds", []))
            if not ipa and use_epitran_fallback:
                epitran_code = EPITRAN_LANG_CODES.get(lang)
                if epitran_code:
                    ipa = _get_epitran_ipa(word, epitran_code)

            results.append({
                "palavra": word,
                "fonetica_ipa": ipa,
                "lingua_origem": lang,
            })
            lang_counts[lang] += 1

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
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(words)

    logger.info(f"CSV salvo: {output_path}  ({len(words)} linhas)")
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """
    Ponto de entrada CLI.

    Duas estratégias de download:
    - --per-language: Baixa um JSONL por língua (mais leve, recomendado)
    - --global-dump: Baixa o dump global e filtra (mais pesado, mas garante completude)
    """
    import argparse

    parser = argparse.ArgumentParser(description="Constrói dataset de palavras estrangeiras via Kaikki.org")
    parser.add_argument(
        "--strategy", choices=["per-language", "global-dump"], default="per-language",
        help="Estratégia de download: 'per-language' (recomendado) ou 'global-dump'"
    )
    parser.add_argument("--skip-download", action="store_true", help="Pular download")
    parser.add_argument("--no-epitran", action="store_true", help="Não usar Epitran como fallback")
    parser.add_argument("--output", type=str, default=None, help="Caminho do CSV de saída")
    parser.add_argument(
        "--languages", nargs="+", default=None,
        help="Lista de línguas (sobrepõe TARGET_LANGUAGES)"
    )
    args = parser.parse_args()

    output_path = Path(args.output) if args.output else FOREIGN_WORDS_CSV
    target_langs = set(args.languages) if args.languages else TARGET_LANGUAGES

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["palavra", "fonetica_ipa", "lingua_origem"]
    total = 0

    # Abre o CSV uma única vez e escreve em streaming — sem acumular na RAM
    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        if args.strategy == "per-language":
            # Baixa e processa cada língua individualmente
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

                # Streaming: escreve linha a linha sem carregar tudo na RAM
                for row in iter_foreign_words_from_file(
                    jsonl_path=jsonl_path,
                    language=lang,
                    use_epitran_fallback=not args.no_epitran,
                ):
                    writer.writerow(row)
                    total += 1

        else:
            # Baixa o dump global e filtra tudo de uma vez
            if not args.skip_download:
                download_kaikki_all()

            all_words = extract_foreign_words_from_global_dump(
                target_languages=target_langs,
                use_epitran_fallback=not args.no_epitran,
            )
            writer.writerows(all_words)
            total = len(all_words)

    logger.info(f"CSV salvo: {output_path}  ({total} linhas)")
    print(f"\n[OK] {total} palavras estrangeiras -> {output_path}")


if __name__ == "__main__":
    main()
