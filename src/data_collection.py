"""
Fase 1a — Coleta de palavras portuguesas com etimologia desconhecida.

Processa o dump JSONL do Kaikki.org (Wiktionary Português) para extrair
palavras cuja etimologia é descrita como "desconhecida", "obscura" ou "incerta".
Gera IPA via Epitran como fallback quando o dump não fornece transcrição fonética.
"""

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
    KAIKKI_PT_URL,
    KAIKKI_PT_FILE,
    PT_WORDS_CSV,
    ETYMOLOGY_FILTER_TERMS,
    RAW_DIR,
    PROCESSED_DIR,
    EPITRAN_LANG_CODES,
)

logger = logging.getLogger(__name__)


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
    O campo é uma lista de dicts; cada dict pode ter chave 'ipa'.
    """
    for s in sounds:
        ipa = s.get("ipa", "")
        if ipa:
            return ipa.strip("/").strip("[]")
    return ""


def _get_epitran_ipa(word: str, lang_code: str = "por-Latn") -> str:
    """
    Fallback: gera IPA a partir da grafia usando Epitran.
    Importa epitran apenas quando necessário (pode ser pesado).
    """
    try:
        import epitran
        epi = epitran.Epitran(lang_code)
        return epi.transliterate(word)
    except Exception as e:
        logger.warning(f"Epitran fallback falhou para '{word}': {e}")
        return ""


# ─────────────────────────────────────────────────────────────────────────────
# Extração de definição
# ─────────────────────────────────────────────────────────────────────────────

def _extract_definition(senses: list[dict]) -> str:
    """
    Junta as glosas de todos os senses numa string separada por '; '.
    """
    glosses = []
    for sense in senses:
        raw_glosses = sense.get("raw_glosses", [])
        if raw_glosses:
            glosses.append(raw_glosses[0])
        else:
            gs = sense.get("glosses", [])
            if gs:
                glosses.append(gs[0])
    return "; ".join(glosses) if glosses else ""


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline principal
# ─────────────────────────────────────────────────────────────────────────────

def _has_unknown_etymology(entry: dict) -> bool:
    """
    Retorna True se a etimologia do registro contém algum dos termos indicativos
    de origem desconhecida/obscura/incerta.
    """
    etymology = entry.get("etymology_text", "").lower()

    # Também checa 'etymology_templates' para capturar links/metadados
    if not etymology:
        templates = entry.get("etymology_templates", [])
        for t in templates:
            expansion = t.get("expansion", "").lower()
            if any(term in expansion for term in ETYMOLOGY_FILTER_TERMS):
                return True
        return False

    return any(term in etymology for term in ETYMOLOGY_FILTER_TERMS)


def extract_unknown_origin_words(
    jsonl_path: Path = KAIKKI_PT_FILE,
    use_epitran_fallback: bool = True,
) -> list[dict]:
    """
    Lê o dump JSONL do Kaikki/Wiktionary PT e retorna apenas as palavras
    cuja etimologia é desconhecida/obscura/incerta.

    Returns:
        Lista de dicts com chaves: palavra, fonetica_ipa, definicao, etimologia_raw
    """
    results = []
    seen_words = set()  # Evitar duplicatas

    logger.info(f"Processando {jsonl_path} ...")
    total_lines = sum(1 for _ in open(jsonl_path, "r", encoding="utf-8"))

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=total_lines, desc="Filtrando PT"):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            if not _has_unknown_etymology(entry):
                continue

            word = entry.get("word", "").strip()
            if not word or word in seen_words:
                continue
            seen_words.add(word)

            # IPA
            ipa = _extract_ipa_from_sounds(entry.get("sounds", []))
            if not ipa and use_epitran_fallback:
                ipa = _get_epitran_ipa(word, EPITRAN_LANG_CODES.get("Portuguese", "por-Latn"))

            # Definição
            definition = _extract_definition(entry.get("senses", []))

            # Etimologia raw (para inspeção)
            etymology_raw = entry.get("etymology_text", "")

            results.append({
                "palavra": word,
                "fonetica_ipa": ipa,
                "definicao": definition,
                "etimologia_raw": etymology_raw,
            })

    logger.info(f"Encontradas {len(results)} palavras PT com etimologia desconhecida.")
    return results


def save_pt_words_csv(
    words: list[dict],
    output_path: Path = PT_WORDS_CSV,
) -> Path:
    """
    Salva a lista de palavras PT em CSV.
    Preserva a coluna 'origem_imediata' caso esteja presente nos registros.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    has_origem = any("origem_imediata" in w for w in words)
    fieldnames = ["palavra", "fonetica_ipa", "definicao", "etimologia_raw"]
    if has_origem:
        fieldnames.append("origem_imediata")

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
    parser.add_argument("--input", type=str, default=None, help="Caminho do JSONL (sobrepõe padrão)")
    parser.add_argument("--output", type=str, default=None, help="Caminho do CSV de saída")
    args = parser.parse_args()

    jsonl_path = Path(args.input) if args.input else KAIKKI_PT_FILE
    output_path = Path(args.output) if args.output else PT_WORDS_CSV

    # 1. Download
    if not args.skip_download:
        download_kaikki_pt()

    # 2. Extrair palavras
    words = extract_unknown_origin_words(
        jsonl_path=jsonl_path,
        use_epitran_fallback=not args.no_epitran,
    )

    # 3. Salvar CSV
    save_pt_words_csv(words, output_path)

    print(f"\n✅ {len(words)} palavras extraídas → {output_path}")


if __name__ == "__main__":
    main()
