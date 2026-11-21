"""
Fase 3 — Comparação semântica via embeddings de LLMs multilíngues.

Estratégia multi-modelo: cada família linguística usa o encoder com
melhor cobertura (XLM-RoBERTa para europeias, AfroXLMR para africanas
principais, Serengeti para Bantu).

Embeddings são cacheados em disco (.pt) para evitar recarregar modelos.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import sentencepiece
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast
from huggingface_hub import hf_hub_download

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    EMBEDDING_MODELS,
    EMBEDDING_MODELS_LARGE,
    USE_LARGE_MODELS,
    LANGUAGE_FAMILIES,
    DEVICE,
    USE_FP16,
    EMBEDDING_BATCH_SIZE,
    EMBEDDINGS_CACHE_DIR,
    PHONETIC_RESULTS_CSV,
    SEMANTIC_RESULTS_CSV,
    MODELS_DIR,
    PROCESSED_DIR,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Model Manager (carrega/descarrega modelos para economizar VRAM)
# ─────────────────────────────────────────────────────────────────────────────

class ModelManager:
    """
    Gerencia o carregamento de modelos de embeddings.

    Como a GTX 1650 tem apenas 4GB de VRAM, mantemos no máximo um modelo
    carregado por vez. Ao trocar de modelo, o anterior é descarregado.
    """

    def __init__(self, device: str = DEVICE, use_fp16: bool = USE_FP16):
        self.device = device
        self.use_fp16 = use_fp16
        self._current_model_name: Optional[str] = None
        self._model = None
        self._tokenizer = None

    def get_model_and_tokenizer(self, model_name: str):
        """
        Retorna (model, tokenizer) para o modelo solicitado.
        Descarrega o modelo anterior se for diferente.
        """
        if model_name == self._current_model_name:
            return self._model, self._tokenizer

        # Descarregar modelo anterior
        self._unload()

        logger.info(f"Carregando modelo: {model_name} -> {self.device}")

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                cache_dir=str(MODELS_DIR),
            )
        except Exception:
            tok_json = hf_hub_download(model_name, "tokenizer.json", cache_dir=str(MODELS_DIR))
            self._tokenizer = PreTrainedTokenizerFast(tokenizer_file=tok_json)

        dtype = torch.float16 if (self.use_fp16 and self.device == "cuda") else torch.float32
        self._model = AutoModel.from_pretrained(
            model_name,
            cache_dir=str(MODELS_DIR),
            dtype=dtype,
        ).to(self.device)
        self._model.eval()

        self._current_model_name = model_name
        logger.info(f"Modelo carregado: {model_name}  (dtype={dtype}, device={self.device})")

        return self._model, self._tokenizer

    def _unload(self):
        """Descarrega o modelo atual para liberar VRAM."""
        if self._model is not None:
            logger.info(f"Descarregando modelo: {self._current_model_name}")
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None
            self._current_model_name = None

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def __del__(self):
        self._unload()


# Instância global
_model_manager = ModelManager()


# ─────────────────────────────────────────────────────────────────────────────
# Extração de Embeddings
# ─────────────────────────────────────────────────────────────────────────────

def get_word_embedding(
    word: str,
    model_family: str = "european",
    model_manager: Optional[ModelManager] = None,
) -> torch.Tensor:
    """
    Extrai o embedding de uma palavra usando o modelo adequado.

    Estratégia: média dos hidden states da última camada (excluindo tokens especiais).
    Retorna tensor 1D no CPU.
    """
    if model_manager is None:
        model_manager = _model_manager

    models = EMBEDDING_MODELS_LARGE if USE_LARGE_MODELS else EMBEDDING_MODELS
    model_name = models[model_family]

    model, tokenizer = model_manager.get_model_and_tokenizer(model_name)

    inputs = tokenizer(word, return_tensors="pt", add_special_tokens=True, truncation=True, max_length=64)
    inputs = {k: v.to(model_manager.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    # Média dos hidden states (excluindo [CLS] e [SEP])
    hidden_states = outputs.last_hidden_state[0, 1:-1, :]
    if hidden_states.shape[0] == 0:
        # Palavra virou apenas tokens especiais — usa [CLS]
        word_embedding = outputs.last_hidden_state[0, 0, :]
    else:
        word_embedding = hidden_states.mean(dim=0)

    return word_embedding.cpu().float()


def get_batch_embeddings(
    words: list[str],
    model_family: str = "european",
    model_manager: Optional[ModelManager] = None,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> dict[str, torch.Tensor]:
    """
    Extrai embeddings para uma lista de palavras em lotes.
    Retorna dict {word: embedding_tensor}.
    """
    if model_manager is None:
        model_manager = _model_manager

    models = EMBEDDING_MODELS_LARGE if USE_LARGE_MODELS else EMBEDDING_MODELS
    model_name = models[model_family]

    model, tokenizer = model_manager.get_model_and_tokenizer(model_name)

    embeddings = {}

    for i in range(0, len(words), batch_size):
        batch = words[i : i + batch_size]

        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=64,
            add_special_tokens=True,
        )
        inputs = {k: v.to(model_manager.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        # Attention mask para ignorar padding na média
        attention_mask = inputs["attention_mask"]

        for j, word in enumerate(batch):
            # Máscara: 1 para tokens reais (excluindo CLS e SEP), 0 para padding
            mask = attention_mask[j].clone()
            mask[0] = 0   # [CLS]
            # Encontra o último token não-padding e zera (é o [SEP])
            real_tokens = mask.sum().item()
            if real_tokens > 0:
                last_real = mask.nonzero()[-1].item()
                mask[last_real] = 0

            hidden = outputs.last_hidden_state[j]  # (seq_len, hidden_dim)
            masked = hidden * mask.unsqueeze(-1).float()

            denom = mask.sum().float()
            if denom > 0:
                emb = masked.sum(dim=0) / denom
            else:
                emb = hidden[0]  # Fallback: [CLS]

            embeddings[word] = emb.cpu().float()

    return embeddings


# ─────────────────────────────────────────────────────────────────────────────
# Similaridade Cosseno
# ─────────────────────────────────────────────────────────────────────────────

def cosine_similarity(emb1: torch.Tensor, emb2: torch.Tensor) -> float:
    """
    Similaridade cosseno entre dois embeddings.
    Retorna valor entre -1 e 1 (maior = mais similar).
    """
    return F.cosine_similarity(
        emb1.unsqueeze(0), emb2.unsqueeze(0)
    ).item()


# ─────────────────────────────────────────────────────────────────────────────
# Cache de Embeddings
# ─────────────────────────────────────────────────────────────────────────────

def _cache_path(word: str, model_family: str) -> Path:
    """Gera o path de cache para um embedding."""
    safe_word = word.replace("/", "_").replace("\\", "_").replace(":", "_")
    return EMBEDDINGS_CACHE_DIR / model_family / f"{safe_word}.pt"


def save_embedding_cache(word: str, model_family: str, embedding: torch.Tensor):
    """Salva um embedding no cache."""
    path = _cache_path(word, model_family)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embedding, path)


def load_embedding_cache(word: str, model_family: str) -> Optional[torch.Tensor]:
    """Carrega um embedding do cache, se existir."""
    path = _cache_path(word, model_family)
    if path.exists():
        return torch.load(path, weights_only=True)
    return None


def get_cached_or_compute_embedding(
    word: str,
    model_family: str = "european",
    model_manager: Optional[ModelManager] = None,
) -> torch.Tensor:
    """Tenta carregar do cache; se não existir, computa e salva."""
    cached = load_embedding_cache(word, model_family)
    if cached is not None:
        return cached

    emb = get_word_embedding(word, model_family, model_manager)
    save_embedding_cache(word, model_family, emb)
    return emb


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Semântico: re-rankear candidatas fonéticas
# ─────────────────────────────────────────────────────────────────────────────

def rerank_candidates_semantic(
    phonetic_results: list[dict],
    model_manager: Optional[ModelManager] = None,
) -> list[dict]:
    """
    Re-rankeia as candidatas fonéticas usando similaridade semântica.

    IMPORTANTE: Para cada candidata, usamos o MESMO modelo para gerar
    os embeddings de ambos os lados (PT e estrangeiro). Isso garante
    que os vetores estejam no mesmo espaço e a cosine similarity faça
    sentido. O modelo é selecionado pela família linguística da candidata:
    - Europeias → XLM-RoBERTa (cobre PT nativamente)
    - Africanas → AfroXLMR (fine-tuned do XLM-R, ainda entende PT)

    Returns:
        Lista de dicts com as candidatas re-rankeadas por similaridade semântica.
    """
    if model_manager is None:
        model_manager = _model_manager

    results = []

    for entry in tqdm(phonetic_results, desc="Comparação Semântica"):
        pt_word = entry["palavra_pt"]
        candidates = entry.get("top_k_candidatas", [])

        if not candidates:
            results.append({
                "palavra_pt": pt_word,
                "fonetica_pt": entry.get("fonetica_pt", ""),
                "candidatas_semanticas": [],
            })
            continue

        # Cache de embeddings PT por família (evita recomputar para cada candidata)
        pt_emb_by_family: dict[str, torch.Tensor] = {}

        enriched_candidates = []
        for cand in candidates:
            foreign_word = cand["palavra_estrangeira"]
            foreign_lang = cand["lingua_origem"]
            model_family = LANGUAGE_FAMILIES.get(foreign_lang, "european")

            # Embedding da palavra PT usando o MESMO modelo da candidata
            if model_family not in pt_emb_by_family:
                pt_emb_by_family[model_family] = get_cached_or_compute_embedding(
                    pt_word, model_family, model_manager
                )
            pt_emb = pt_emb_by_family[model_family]

            # Embedding da candidata estrangeira (mesmo modelo)
            foreign_emb = get_cached_or_compute_embedding(foreign_word, model_family, model_manager)

            sim = cosine_similarity(pt_emb, foreign_emb)

            enriched_candidates.append({
                **cand,
                "similaridade_semantica": round(sim, 4),
                "modelo_usado": model_family,
            })

        # Ordena por similaridade semântica (maior primeiro)
        enriched_candidates.sort(key=lambda x: x["similaridade_semantica"], reverse=True)

        res_item = {
            "palavra_pt": pt_word,
            "fonetica_pt": entry.get("fonetica_pt", ""),
            "candidatas_semanticas": enriched_candidates,
        }
        if "origem_imediata" in entry:
            res_item["origem_imediata"] = entry["origem_imediata"]

        results.append(res_item)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Salvar / Carregar
# ─────────────────────────────────────────────────────────────────────────────

def save_semantic_results(
    results: list[dict],
    output_path: Path = SEMANTIC_RESULTS_CSV,
) -> Path:
    """Salva os resultados da comparação semântica."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in results:
        cands = r.get("candidatas_semanticas", [])
        best = cands[0] if cands else {}
        row = {
            "palavra_pt": r["palavra_pt"],
            "fonetica_pt": r.get("fonetica_pt", ""),
            "melhor_candidata": best.get("palavra_estrangeira", ""),
            "melhor_lingua": best.get("lingua_origem", ""),
            "melhor_distancia_fonetica": best.get("distancia_fonetica", ""),
            "melhor_similaridade_semantica": best.get("similaridade_semantica", ""),
            "candidatas_json": json.dumps(cands, ensure_ascii=False),
        }
        if "origem_imediata" in r:
            row["origem_imediata"] = r["origem_imediata"]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8")
    logger.info(f"Resultados semânticos salvos: {output_path}  ({len(rows)} linhas)")
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Re-rankeamento semântico das candidatas fonéticas")
    parser.add_argument("--phonetic-csv", type=str, default=None, help="CSV com resultados fonéticos")
    parser.add_argument("--output", type=str, default=None, help="CSV de saída")
    args = parser.parse_args()

    phonetic_csv = Path(args.phonetic_csv) if args.phonetic_csv else PHONETIC_RESULTS_CSV
    output_path = Path(args.output) if args.output else SEMANTIC_RESULTS_CSV

    # Carregar resultados fonéticos
    from src.phonetic_comparison import load_phonetic_results
    phonetic_results = load_phonetic_results(phonetic_csv)

    # Re-rankear semanticamente
    mm = ModelManager()
    semantic_results = rerank_candidates_semantic(phonetic_results, model_manager=mm)

    # Salvar
    save_semantic_results(semantic_results, output_path)

    print(f"\n[OK] Comparacao semantica concluida -> {output_path}")


if __name__ == "__main__":
    main()
