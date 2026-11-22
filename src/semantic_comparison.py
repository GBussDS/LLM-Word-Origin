"""
Fase 3 — Comparação semântica via embeddings multilíngues e definições.

Implementa três estratégias comparáveis no estudo de ablação:
1. `legacy_word`: XLM-RoBERTa / AfroXLMR sobre palavra isolada (baseline histórico).
2. `centered_word`: XLM-RoBERTa / AfroXLMR sobre palavra isolada com mean-centering +
   L2 norm + z-score por modelo (remove anisotropia e viés entre encoders).
3. `contrastive_def` (padrão): Encoder contrastivo unificado (`intfloat/multilingual-e5-base`)
   sobre as definições (glosas em inglês do Kaikki), calculando tanto `similaridade_definicao`
   (glosa PT vs. glosa estrangeira) quanto `similaridade_palavra_def` (`palavra: glosa`).

Correções incluídas:
- Cache por hash SHA-1 de `(model_name, texto)` em dicionário `.pt` único por modelo
  (elimina colisão case-insensitive no NTFS do Windows, como `Acre` vs. `acre`).
- Batching em GPU agrupado por modelo (carrega cada modelo no máximo 1 vez).
"""

import sentencepiece  # noqa: F401  # Deve vir antes de torch/pandas no Windows
import hashlib
import json
import logging
from pathlib import Path
from typing import Optional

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
    CONTRASTIVE_SEMANTIC_MODEL,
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
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Model Manager (carrega/descarrega modelos para economizar VRAM)
# ─────────────────────────────────────────────────────────────────────────────

class ModelManager:
    """
    Gerencia o carregamento de modelos de embeddings (máximo 1 na VRAM por vez).
    """

    def __init__(self, device: str = DEVICE, use_fp16: bool = USE_FP16):
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.use_fp16 = use_fp16
        self._current_model_name: Optional[str] = None
        self._model = None
        self._tokenizer = None

    def get_model_and_tokenizer(self, model_name: str):
        """Retorna (model, tokenizer), descarregando o anterior se diferente."""
        if model_name == self._current_model_name:
            return self._model, self._tokenizer

        self._unload()
        logger.info(f"Carregando modelo: {model_name} -> {self.device}")

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                cache_dir=str(MODELS_DIR),
                local_files_only=True,
            )
        except Exception:
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    model_name,
                    cache_dir=str(MODELS_DIR),
                )
            except Exception:
                tok_json = hf_hub_download(model_name, "tokenizer.json", cache_dir=str(MODELS_DIR))
                self._tokenizer = PreTrainedTokenizerFast(tokenizer_file=tok_json)

        use_cuda = (self.device == "cuda") and torch.cuda.is_available()
        if use_cuda:
            try:
                free_bytes, _ = torch.cuda.mem_get_info()
                if free_bytes < 1.2 * (1024 ** 3):
                    logger.warning(f"VRAM livre insuficiente ({free_bytes / 1e9:.2f} GB < 1.2 GB). Usando CPU.")
                    use_cuda = False
            except Exception:
                pass

        target_device = "cuda" if use_cuda else "cpu"
        dtype = torch.float16 if (self.use_fp16 and target_device == "cuda") else torch.float32

        try:
            model = AutoModel.from_pretrained(
                model_name,
                cache_dir=str(MODELS_DIR),
                dtype=dtype,
                local_files_only=True,
            )
        except Exception:
            model = AutoModel.from_pretrained(
                model_name,
                cache_dir=str(MODELS_DIR),
                dtype=dtype,
            )

        try:
            self._model = model.to(target_device)
            self.device = target_device
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and target_device == "cuda":
                logger.warning(f"CUDA OOM ao carregar {model_name}; fazendo fallback automático para CPU (FP32).")
                del model
                torch.cuda.empty_cache()
                self.device = "cpu"
                dtype = torch.float32
                self._model = AutoModel.from_pretrained(
                    model_name,
                    cache_dir=str(MODELS_DIR),
                    dtype=dtype,
                    local_files_only=True,
                ).to("cpu")
            else:
                raise

        self._model.eval()
        self._current_model_name = model_name
        logger.info(f"Modelo carregado: {model_name} (dtype={dtype}, device={self.device})")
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


_model_manager = ModelManager()


# ─────────────────────────────────────────────────────────────────────────────
# Cache seguro por SHA-1 (sem colisão case-insensitive no Windows)
# ─────────────────────────────────────────────────────────────────────────────

def _text_hash(model_key: str, text: str) -> str:
    """Hash SHA-1 determinístico sensível a maiúsculas/minúsculas e modelo."""
    payload = f"{model_key}\x00{text}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def _cache_path(word: str, model_family: str) -> Path:
    """Gera path seguro por hash SHA-1 para um embedding individual."""
    digest = _text_hash(model_family, word)
    return EMBEDDINGS_CACHE_DIR / model_family / f"{digest}.pt"


def save_embedding_cache(word: str, model_family: str, embedding: torch.Tensor):
    """Salva um embedding individual em disco (chave SHA-1)."""
    path = _cache_path(word, model_family)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embedding, path)


def load_embedding_cache(word: str, model_family: str) -> Optional[torch.Tensor]:
    """Carrega um embedding individual do cache, se existir."""
    path = _cache_path(word, model_family)
    if path.exists():
        return torch.load(path, weights_only=True)
    return None


def _bundle_cache_path(model_name: str) -> Path:
    """Arquivo único .pt por modelo para batch lookup rápido."""
    safe_name = model_name.replace("/", "__").replace(":", "_")
    return EMBEDDINGS_CACHE_DIR / "bundles" / f"{safe_name}.pt"


def _load_bundle_cache(model_name: str) -> dict[str, torch.Tensor]:
    p = _bundle_cache_path(model_name)
    if p.exists():
        try:
            data = torch.load(p, weights_only=True)
            if isinstance(data, dict):
                return data
        except Exception as e:
            logger.warning(f"Falha ao ler cache bundle {p}: {e}")
    return {}


def _save_bundle_cache(model_name: str, store: dict[str, torch.Tensor]):
    p = _bundle_cache_path(model_name)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(store, p)


# ─────────────────────────────────────────────────────────────────────────────
# Extração de Embeddings em Batch
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_model_name(model_family_or_name: str) -> str:
    """Aceita nome de família ('european', 'african', 'contrastive') ou ID HuggingFace."""
    if model_family_or_name == "contrastive":
        return CONTRASTIVE_SEMANTIC_MODEL
    models = EMBEDDING_MODELS_LARGE if USE_LARGE_MODELS else EMBEDDING_MODELS
    return models.get(model_family_or_name, model_family_or_name)


def _mean_pool_embeddings(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    exclude_special: bool = False,
) -> torch.Tensor:
    """Mean pooling ponderado pela attention_mask (padrão E5 / SentenceTransformers)."""
    mask = attention_mask.clone().float()
    if exclude_special:
        mask[:, 0] = 0.0
        for j in range(mask.shape[0]):
            nz = mask[j].nonzero(as_tuple=False)
            if nz.numel() > 0:
                mask[j, nz[-1].item()] = 0.0
    denom = mask.sum(dim=1, keepdim=True).clamp(min=1e-9)
    pooled = (last_hidden_state.float() * mask.unsqueeze(-1)).sum(dim=1) / denom
    # Fallback para [CLS] caso todos os tokens tenham sido zerados
    empty_rows = (mask.sum(dim=1) == 0)
    if empty_rows.any():
        pooled[empty_rows] = last_hidden_state[empty_rows, 0, :].float()
    return pooled


def encode_texts_batch(
    texts: list[str],
    model_name: str,
    model_manager: Optional[ModelManager] = None,
    batch_size: int = EMBEDDING_BATCH_SIZE,
    max_length: int = 128,
    exclude_special: bool = False,
    l2_normalize: bool = True,
    use_bundle_cache: bool = True,
) -> dict[str, torch.Tensor]:
    """
    Codifica uma lista de textos únicos usando um único carregamento do modelo,
    com cache persistente em bundle `.pt` por SHA-1.
    """
    if model_manager is None:
        model_manager = _model_manager

    unique_texts = list(dict.fromkeys(texts))
    if not unique_texts:
        return {}

    cache_key_ns = f"{model_name}|ex={int(exclude_special)}|norm={int(l2_normalize)}|ml={max_length}"
    store = _load_bundle_cache(model_name) if use_bundle_cache else {}

    result: dict[str, torch.Tensor] = {}
    missing: list[str] = []
    for t in unique_texts:
        h = _text_hash(cache_key_ns, t)
        if h in store:
            result[t] = store[h].float()
        else:
            missing.append(t)

    if missing:
        # Ordena por comprimento para evitar que um texto longo force padding em todo o lote
        missing.sort(key=len)
        model, tokenizer = model_manager.get_model_and_tokenizer(model_name)
        iterator = range(0, len(missing), batch_size)
        if len(missing) > batch_size:
            iterator = tqdm(iterator, desc=f"Embeddings ({model_name.split('/')[-1]})", leave=False)

        for i in iterator:
            batch = missing[i : i + batch_size]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=True,
            )
            inputs = {k: v.to(model_manager.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                embs = _mean_pool_embeddings(
                    outputs.last_hidden_state,
                    inputs["attention_mask"],
                    exclude_special=exclude_special,
                )
                if l2_normalize:
                    embs = F.normalize(embs, p=2, dim=-1)

            embs_cpu = embs.cpu()
            for t, vec in zip(batch, embs_cpu):
                vec_f = vec.float()
                result[t] = vec_f
                if use_bundle_cache:
                    store[_text_hash(cache_key_ns, t)] = vec_f.half()

        if use_bundle_cache:
            _save_bundle_cache(model_name, store)

    return result


def get_word_embedding(
    word: str,
    model_family: str = "european",
    model_manager: Optional[ModelManager] = None,
) -> torch.Tensor:
    """Extrai o embedding de uma única palavra (compatibilidade)."""
    model_name = _resolve_model_name(model_family)
    res = encode_texts_batch(
        [word],
        model_name=model_name,
        model_manager=model_manager,
        max_length=64,
        exclude_special=True,
        l2_normalize=False,
        use_bundle_cache=False,
    )
    return res[word]


def get_batch_embeddings(
    words: list[str],
    model_family: str = "european",
    model_manager: Optional[ModelManager] = None,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> dict[str, torch.Tensor]:
    """Extrai embeddings em lote para lista de palavras (compatibilidade)."""
    model_name = _resolve_model_name(model_family)
    return encode_texts_batch(
        words,
        model_name=model_name,
        model_manager=model_manager,
        batch_size=batch_size,
        max_length=64,
        exclude_special=True,
        l2_normalize=False,
        use_bundle_cache=False,
    )


def get_cached_or_compute_embedding(
    word: str,
    model_family: str = "european",
    model_manager: Optional[ModelManager] = None,
) -> torch.Tensor:
    """Tenta carregar do cache SHA-1; se não existir, computa e salva."""
    cached = load_embedding_cache(word, model_family)
    if cached is not None:
        return cached
    emb = get_word_embedding(word, model_family, model_manager)
    save_embedding_cache(word, model_family, emb)
    return emb


def cosine_similarity(emb1: torch.Tensor, emb2: torch.Tensor) -> float:
    """Similaridade cosseno entre dois vetores 1D."""
    return float(F.cosine_similarity(emb1.unsqueeze(0), emb2.unsqueeze(0)).item())


# ─────────────────────────────────────────────────────────────────────────────
# Re-rankeamento Semântico (3 métodos: contrastive_def, centered_word, legacy_word)
# ─────────────────────────────────────────────────────────────────────────────

def _clean_definition_for_e5(text: str) -> str:
    """Limpa glosas vazias ou muito longas preservando sentido principal."""
    if not isinstance(text, str):
        return ""
    return " ".join(text.strip().split())[:280]


def rerank_candidates_semantic(
    phonetic_results: list[dict],
    model_manager: Optional[ModelManager] = None,
    method: str = "contrastive_def",
    return_embeddings: bool = False,
) -> list[dict]:
    """
    Re-rankeia as candidatas fonéticas usando similaridade semântica.

    Métodos suportados:
    - `contrastive_def` (padrão): Usa `intfloat/multilingual-e5-base` sobre as
      definições (`query: <def_pt>` vs `passage: <def_f>`) e `palavra: definição`.
    - `centered_word`: Usa XLM-R / AfroXLMR em palavra isolada com mean-centering
      e z-score por modelo (remove anisotropia e viés entre encoders).
    - `legacy_word`: Baseline histórico sem centragem (palavra isolada).
    """
    if model_manager is None:
        model_manager = _model_manager

    if method == "contrastive_def":
        return _rerank_contrastive_def(phonetic_results, model_manager, return_embeddings=return_embeddings)
    elif method in ("centered_word", "legacy_word"):
        return _rerank_word_encoders(phonetic_results, model_manager, centered=(method == "centered_word"))
    else:
        raise ValueError(f"Método semântico desconhecido: {method}")


def _rerank_contrastive_def(
    phonetic_results: list[dict],
    model_manager: ModelManager,
    return_embeddings: bool = False,
) -> list[dict]:
    """Re-rankeamento unificado sobre definições com multilingual-e5-base."""
    model_name = CONTRASTIVE_SEMANTIC_MODEL

    pt_def_queries: list[str] = []
    pt_wd_queries: list[str] = []
    f_def_passages: list[str] = []
    f_wd_passages: list[str] = []

    for entry in phonetic_results:
        pt_w = str(entry["palavra_pt"])
        pt_d = _clean_definition_for_e5(entry.get("definicao_pt", ""))
        pt_def_text = f"query: {pt_d or pt_w}"
        pt_wd_text = f"query: {pt_w}: {pt_d}" if pt_d else f"query: {pt_w}"
        pt_def_queries.append(pt_def_text)
        pt_wd_queries.append(pt_wd_text)

        for cand in entry.get("top_k_candidatas", []):
            fw = str(cand["palavra_estrangeira"])
            fd = _clean_definition_for_e5(cand.get("definicao_estrangeira", ""))
            f_def_passages.append(f"passage: {fd or fw}")
            f_wd_passages.append(f"passage: {fw}: {fd}" if fd else f"passage: {fw}")

    all_texts = pt_def_queries + pt_wd_queries + f_def_passages + f_wd_passages
    emb_map = encode_texts_batch(
        all_texts,
        model_name=model_name,
        model_manager=model_manager,
        max_length=128,
        exclude_special=False,
        l2_normalize=True,
    )

    results = []
    for entry in phonetic_results:
        pt_w = str(entry["palavra_pt"])
        pt_d = _clean_definition_for_e5(entry.get("definicao_pt", ""))
        pos_pt = str(entry.get("pos_pt", "")).strip()
        cands = entry.get("top_k_candidatas", [])

        if not cands:
            res_item = {
                "palavra_pt": pt_w,
                "fonetica_pt": entry.get("fonetica_pt", ""),
                "definicao_pt": pt_d,
                "candidatas_semanticas": [],
            }
            for extra in ("pos_pt", "origem_imediata", "lingua_origem_real", "etimo_real", "split", "etimo_no_dataset"):
                if extra in entry:
                    res_item[extra] = entry[extra]
            results.append(res_item)
            continue

        e_pt_def = emb_map[f"query: {pt_d or pt_w}"]
        e_pt_wd = emb_map[f"query: {pt_w}: {pt_d}" if pt_d else f"query: {pt_w}"]

        enriched = []
        for cand in cands:
            fw = str(cand["palavra_estrangeira"])
            fd = _clean_definition_for_e5(cand.get("definicao_estrangeira", ""))
            pos_f = str(cand.get("pos_estrangeira", "")).strip()

            e_f_def = emb_map[f"passage: {fd or fw}"]
            e_f_wd = emb_map[f"passage: {fw}: {fd}" if fd else f"passage: {fw}"]

            sim_def = float(torch.dot(e_pt_def, e_f_def).item())
            sim_wd = float(torch.dot(e_pt_wd, e_f_wd).item())
            pos_match = 1.0 if (pos_pt and pos_f and pos_pt == pos_f) else 0.0

            item_cand = {
                **cand,
                "similaridade_definicao": round(sim_def, 4),
                "similaridade_palavra_def": round(sim_wd, 4),
                "similaridade_semantica": round(sim_def, 4),
                "pos_match": pos_match,
                "modelo_usado": model_name,
            }
            if return_embeddings:
                item_cand["_emb_pt_def"] = e_pt_def
                item_cand["_emb_f_def"] = e_f_def
            enriched.append(item_cand)

        enriched.sort(key=lambda x: x["similaridade_semantica"], reverse=True)
        res_item = {
            "palavra_pt": pt_w,
            "fonetica_pt": entry.get("fonetica_pt", ""),
            "definicao_pt": pt_d,
            "candidatas_semanticas": enriched,
        }
        for extra in ("pos_pt", "origem_imediata", "lingua_origem_real", "etimo_real", "split", "etimo_no_dataset"):
            if extra in entry:
                res_item[extra] = entry[extra]
        results.append(res_item)

    return results


def _rerank_word_encoders(
    phonetic_results: list[dict],
    model_manager: ModelManager,
    centered: bool = True,
) -> list[dict]:
    """
    Re-rankeamento sobre palavras isoladas usando XLM-R / AfroXLMR, agrupando por
    modelo (1 carga por modelo). Quando `centered=True`, aplica mean-centering +
    L2 norm + z-score por modelo para mitigar anisotropia e viés entre encoders.
    """
    texts_by_family: dict[str, set[str]] = {}
    for entry in phonetic_results:
        pt_w = str(entry["palavra_pt"])
        for cand in entry.get("top_k_candidatas", []):
            lang = cand["lingua_origem"]
            fam = LANGUAGE_FAMILIES.get(lang, "european")
            if fam == "indigenous":
                fam = "european"
            texts_by_family.setdefault(fam, set()).add(pt_w)
            texts_by_family[fam].add(str(cand["palavra_estrangeira"]))

    embs_by_family: dict[str, dict[str, torch.Tensor]] = {}
    for fam, words in sorted(texts_by_family.items()):
        model_name = _resolve_model_name(fam)
        raw_map = encode_texts_batch(
            sorted(words),
            model_name=model_name,
            model_manager=model_manager,
            max_length=64,
            exclude_special=True,
            l2_normalize=False,
        )
        if centered and len(raw_map) > 1:
            mat = torch.stack(list(raw_map.values()), dim=0)
            mean_vec = mat.mean(dim=0, keepdim=True)
            mat_centered = F.normalize(mat - mean_vec, p=2, dim=-1)
            raw_map = {k: mat_centered[i] for i, k in enumerate(raw_map.keys())}
        embs_by_family[fam] = raw_map

    # Estatísticas para z-score por família quando centered=True
    pair_sims_by_fam: dict[str, list[float]] = {}
    if centered:
        for entry in phonetic_results:
            pt_w = str(entry["palavra_pt"])
            for cand in entry.get("top_k_candidatas", []):
                fam = LANGUAGE_FAMILIES.get(cand["lingua_origem"], "european")
                if fam == "indigenous":
                    fam = "european"
                sim = cosine_similarity(
                    embs_by_family[fam][pt_w],
                    embs_by_family[fam][str(cand["palavra_estrangeira"])],
                )
                pair_sims_by_fam.setdefault(fam, []).append(sim)

    fam_stats: dict[str, tuple[float, float]] = {}
    for fam, vals in pair_sims_by_fam.items():
        arr = np.array(vals, dtype=np.float32)
        mu = float(arr.mean())
        sd = float(arr.std()) if float(arr.std()) > 1e-6 else 1.0
        fam_stats[fam] = (mu, sd)

    results = []
    for entry in phonetic_results:
        pt_w = str(entry["palavra_pt"])
        cands = entry.get("top_k_candidatas", [])
        enriched = []
        for cand in cands:
            fam = LANGUAGE_FAMILIES.get(cand["lingua_origem"], "european")
            if fam == "indigenous":
                fam = "european"
            sim = cosine_similarity(
                embs_by_family[fam][pt_w],
                embs_by_family[fam][str(cand["palavra_estrangeira"])],
            )
            if centered and fam in fam_stats:
                mu, sd = fam_stats[fam]
                score_val = (sim - mu) / sd
            else:
                score_val = sim
            enriched.append({
                **cand,
                "similaridade_semantica": round(score_val, 4),
                "similaridade_cosseno_bruta": round(sim, 4),
                "modelo_usado": f"{fam}{'_centered' if centered else '_legacy'}",
            })

        enriched.sort(key=lambda x: x["similaridade_semantica"], reverse=True)
        res_item = {
            "palavra_pt": pt_w,
            "fonetica_pt": entry.get("fonetica_pt", ""),
            "candidatas_semanticas": enriched,
        }
        for extra in ("definicao_pt", "pos_pt", "origem_imediata", "lingua_origem_real", "etimo_real", "split", "etimo_no_dataset"):
            if extra in entry:
                res_item[extra] = entry[extra]
        results.append(res_item)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Salvar Resultados
# ─────────────────────────────────────────────────────────────────────────────

def save_semantic_results(
    results: list[dict],
    output_path: Path = SEMANTIC_RESULTS_CSV,
) -> Path:
    """Salva os resultados da comparação semântica em CSV (descarta tensores em memória)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in results:
        cands_clean = [
            {k: v for k, v in c.items() if not k.startswith("_")}
            for c in r.get("candidatas_semanticas", [])
        ]
        best = cands_clean[0] if cands_clean else {}
        row = {
            "palavra_pt": r["palavra_pt"],
            "fonetica_pt": r.get("fonetica_pt", ""),
            "melhor_candidata": best.get("palavra_estrangeira", ""),
            "melhor_lingua": best.get("lingua_origem", ""),
            "melhor_distancia_fonetica": best.get("distancia_fonetica", ""),
            "melhor_similaridade_semantica": best.get("similaridade_semantica", ""),
            "candidatas_json": json.dumps(cands_clean, ensure_ascii=False),
        }
        for extra in ("definicao_pt", "pos_pt", "origem_imediata", "lingua_origem_real", "etimo_real", "split", "etimo_no_dataset"):
            if extra in r:
                row[extra] = r[extra]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8")
    logger.info(f"Resultados semânticos salvos: {output_path}  ({len(rows)} linhas)")
    return output_path


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Re-rankeamento semântico das candidatas fonéticas")
    parser.add_argument("--phonetic-csv", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--method", choices=["contrastive_def", "centered_word", "legacy_word"], default="contrastive_def")
    args = parser.parse_args()

    phonetic_csv = Path(args.phonetic_csv) if args.phonetic_csv else PHONETIC_RESULTS_CSV
    output_path = Path(args.output) if args.output else SEMANTIC_RESULTS_CSV

    from src.phonetic_comparison import load_phonetic_results
    phonetic_results = load_phonetic_results(phonetic_csv)

    mm = ModelManager()
    semantic_results = rerank_candidates_semantic(phonetic_results, model_manager=mm, method=args.method)
    save_semantic_results(semantic_results, output_path)
    print(f"\n[OK] Comparação semântica ({args.method}) concluída -> {output_path}")


if __name__ == "__main__":
    main()
