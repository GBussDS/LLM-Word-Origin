"""
Fase 5a — Cross-Modal Etymology Reranker (PyTorch).

Modelo neural supervisionado (Listwise Reranker) que combina evidências
fonéticas (PanPhon 26-dim, prefixo, Dolgopolsky), ortográficas, morfossintáticas
(compatibilidade de POS) e semânticas (embeddings contrastivos E5 sobre
definições) para ranquear o étimo verdadeiro dentre as candidatas fonéticas.

Importante:
- NÃO utiliza o ID da língua como feature, evitando memorização de priors de
  frequência das línguas no corpus.
- O scaler de padronização e a calibração de temperatura são ajustados
  exclusivamente no split de treino/validação (zero vazamento para o teste).
"""

import sentencepiece  # noqa: F401  # Deve vir antes de torch/pandas no Windows
import logging
import math
import random
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DEVICE, FINAL_DIR, RERANKER_MODEL_PATH
from src.build_benchmark import normalize_etymon
from src.phonetic_comparison import fold_ascii

logger = logging.getLogger(__name__)

SCALAR_FEATURE_NAMES = [
    "dist_panphon_norm",
    "dist_panphon_weighted",
    "dist_prefix_panphon",
    "dist_dolgo_norm",
    "dist_ortho_norm",
    "len_ratio",
    "sim_def_e5",
    "sim_word_def_e5",
    "sim_def_z_query",
    "dist_panphon_z_query",
    "sim_def_rank_pct",
    "dist_panphon_rank_pct",
    "pos_match",
    "is_exact_homograph",
]


# ─────────────────────────────────────────────────────────────────────────────
# Arquitetura Neural
# ─────────────────────────────────────────────────────────────────────────────

class EtymologyRerankerNet(nn.Module):
    """
    Rede neural Listwise para re-ranqueamento etimológico cross-modal.

    - Ramo A (Tabular Linguístico, dim=14): features fonéticas, ortográficas,
      morfossintáticas e z-scores intra-query.
    - Ramo B (Interação Semântica Opcional, dim=2*D): projeta [|e_pt - e_f|, e_pt * e_f]
      dos embeddings L2-normalizados das definições.
    """

    def __init__(
        self,
        num_scalar_features: int = len(SCALAR_FEATURE_NAMES),
        emb_dim: int = 768,
        use_emb_interaction: bool = True,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.num_scalar_features = num_scalar_features
        self.emb_dim = emb_dim
        self.use_emb_interaction = use_emb_interaction

        self.scalar_net = nn.Sequential(
            nn.Linear(num_scalar_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        fusion_in = 32
        if use_emb_interaction:
            self.emb_net = nn.Sequential(
                nn.Dropout(min(dropout + 0.05, 0.5)),
                nn.Linear(emb_dim * 2, 48),
                nn.LayerNorm(48),
                nn.GELU(),
                nn.Dropout(min(dropout + 0.10, 0.5)),
            )
            fusion_in += 48
        else:
            self.emb_net = None

        self.head = nn.Sequential(
            nn.Linear(fusion_in, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        scalar_feats: torch.Tensor,
        emb_inter: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            scalar_feats: Tensor (..., num_scalar_features)
            emb_inter: Tensor opcional (..., 2 * emb_dim)
        Returns:
            Logits (...,) — um score escalar por candidata.
        """
        h = self.scalar_net(scalar_feats)
        if self.use_emb_interaction:
            if emb_inter is None:
                raise ValueError("emb_inter é obrigatório quando use_emb_interaction=True.")
            h_emb = self.emb_net(emb_inter)
            h = torch.cat([h, h_emb], dim=-1)
        return self.head(h).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────────────
# Extração de Features Cross-Modais por Query
# ─────────────────────────────────────────────────────────────────────────────

def _rank_pct(values: np.ndarray, higher_is_better: bool) -> np.ndarray:
    """Retorna posto percentil em [0, 1] onde 1.0 é o melhor candidato na query."""
    n = len(values)
    if n <= 1:
        return np.ones(n, dtype=np.float32)
    order = np.argsort(values if higher_is_better else -values)
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, n)
    return ranks


def build_query_tensors(
    entry: dict,
    include_emb_interaction: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Constrói matriz de features escalares (K, 14) e opcionalmente vetor de
    interação semântica (K, 2*D) para todas as K candidatas de uma palavra PT.
    """
    cands = entry.get("candidatas_semanticas", entry.get("top_k_candidatas", []))
    k = len(cands)
    if k == 0:
        return torch.zeros((0, len(SCALAR_FEATURE_NAMES)), dtype=torch.float32), None

    pt_ascii = fold_ascii(str(entry.get("palavra_pt", "")))
    sim_defs = np.array([float(c.get("similaridade_definicao", c.get("similaridade_semantica", 0.0))) for c in cands], dtype=np.float32)
    dists_pan = np.array([float(c.get("distancia_fonetica", 1.0)) for c in cands], dtype=np.float32)

    sim_mu, sim_sd = float(sim_defs.mean()), max(float(sim_defs.std()), 1e-4)
    dist_mu, dist_sd = float(dists_pan.mean()), max(float(dists_pan.std()), 1e-4)

    sim_ranks = _rank_pct(sim_defs, higher_is_better=True)
    dist_ranks = _rank_pct(dists_pan, higher_is_better=False)

    rows = []
    emb_inters = []
    for idx, c in enumerate(cands):
        f_ascii = fold_ascii(str(c.get("palavra_estrangeira", "")))
        is_homo = 1.0 if (pt_ascii and f_ascii and pt_ascii == f_ascii) else 0.0

        row = [
            float(c.get("distancia_fonetica", 1.0)),
            float(c.get("distancia_fonetica_weighted", c.get("distancia_fonetica", 1.0))),
            float(c.get("distancia_prefixo", c.get("distancia_fonetica", 1.0))),
            float(c.get("distancia_dolgo", c.get("distancia_fonetica", 1.0))),
            float(c.get("distancia_ortografica", 1.0)),
            float(c.get("len_ratio", 0.5)),
            float(sim_defs[idx]),
            float(c.get("similaridade_palavra_def", sim_defs[idx])),
            float((sim_defs[idx] - sim_mu) / sim_sd),
            float((dists_pan[idx] - dist_mu) / dist_sd),
            float(sim_ranks[idx]),
            float(dist_ranks[idx]),
            float(c.get("pos_match", 0.0)),
            is_homo,
        ]
        rows.append(row)

        if include_emb_interaction:
            e_pt = c.get("_emb_pt_def")
            e_f = c.get("_emb_f_def")
            if e_pt is not None and e_f is not None:
                emb_inters.append(torch.cat([torch.abs(e_pt - e_f), e_pt * e_f], dim=-1))

    scalar_t = torch.tensor(rows, dtype=torch.float32)
    emb_t = torch.stack(emb_inters, dim=0).float() if (include_emb_interaction and len(emb_inters) == k) else None
    return scalar_t, emb_t


def find_target_candidate_index(entry: dict) -> int:
    """
    Retorna o índice da candidata exata (mesma língua e étimo normalizado) na
    lista de candidatas; retorna -1 se o étimo real não estiver presente.
    """
    real_lang = str(entry.get("lingua_origem_real", "")).strip()
    real_etymon = normalize_etymon(str(entry.get("etimo_real", "")))
    if not real_lang or not real_etymon:
        return -1

    cands = entry.get("candidatas_semanticas", entry.get("top_k_candidatas", []))
    for idx, c in enumerate(cands):
        if str(c.get("lingua_origem", "")).strip() != real_lang:
            continue
        if normalize_etymon(str(c.get("palavra_estrangeira", ""))) == real_etymon:
            return idx
    return -1


# ─────────────────────────────────────────────────────────────────────────────
# Treinamento Listwise, Calibração e Inferência
# ─────────────────────────────────────────────────────────────────────────────

def _compute_metrics_from_predictions(entries: list[dict], probs_list: list[np.ndarray]) -> dict:
    """Calcula Lang Acc@1, Etymon Recall@1, MRR e Macro-F1 em validação."""
    total = 0
    lang_hits = 0
    ety_hits = 0
    rr_sum = 0.0
    per_lang_tp: dict[str, int] = {}
    per_lang_fp: dict[str, int] = {}
    per_lang_fn: dict[str, int] = {}

    for entry, probs in zip(entries, probs_list):
        cands = entry.get("candidatas_semanticas", [])
        if not cands or len(probs) == 0:
            continue
        real_lang = str(entry.get("lingua_origem_real", "")).strip()
        real_ety = normalize_etymon(str(entry.get("etimo_real", "")))

        order = np.argsort(-probs)
        pred_lang = str(cands[order[0]].get("lingua_origem", "")).strip()
        pred_ety = normalize_etymon(str(cands[order[0]].get("palavra_estrangeira", "")))

        total += 1
        if pred_lang == real_lang:
            lang_hits += 1
            per_lang_tp[real_lang] = per_lang_tp.get(real_lang, 0) + 1
        else:
            per_lang_fp[pred_lang] = per_lang_fp.get(pred_lang, 0) + 1
            per_lang_fn[real_lang] = per_lang_fn.get(real_lang, 0) + 1

        if pred_lang == real_lang and pred_ety == real_ety:
            ety_hits += 1

        for rank, idx in enumerate(order, start=1):
            c = cands[idx]
            if str(c.get("lingua_origem", "")).strip() == real_lang and normalize_etymon(str(c.get("palavra_estrangeira", ""))) == real_ety:
                rr_sum += 1.0 / rank
                break

    langs = set(per_lang_tp) | set(per_lang_fn)
    f1s = []
    for l in langs:
        tp = per_lang_tp.get(l, 0)
        fp = per_lang_fp.get(l, 0)
        fn = per_lang_fn.get(l, 0)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)

    return {
        "lang_acc1": lang_hits / total if total else 0.0,
        "etymon_r1": ety_hits / total if total else 0.0,
        "mrr": rr_sum / total if total else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
    }


def _calibrate_temperature(val_logits: list[torch.Tensor], val_targets: list[int]) -> float:
    """Ajusta temperatura T > 0 no split de validação minimizando NLL."""
    valid_pairs = [(lg, tgt) for lg, tgt in zip(val_logits, val_targets) if tgt >= 0]
    if not valid_pairs:
        return 1.0

    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.3, 4.0, 75):
        nll = 0.0
        for lg, tgt in valid_pairs:
            log_probs = F.log_softmax(lg / float(t), dim=0)
            nll -= float(log_probs[tgt].item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t


def train_reranker(
    train_entries: list[dict],
    val_entries: list[dict],
    use_emb_interaction: bool = True,
    hidden_dim: int = 64,
    dropout: float = 0.25,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    epochs: int = 45,
    seed: int = 42,
    save_path: Optional[Path] = RERANKER_MODEL_PATH,
    plot_path: Optional[Path] = FINAL_DIR / "reranker_training_curve.png",
) -> dict:
    """
    Treina `EtymologyRerankerNet` com Listwise Cross-Entropy Loss balanceada por língua,
    early stopping no split de validação e calibração de temperatura.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = DEVICE if (DEVICE != "cuda" or torch.cuda.is_available()) else "cpu"

    # Constrói amostras de treino onde o étimo alvo está presente no pool
    train_items = []
    lang_counts: dict[str, int] = {}
    all_scalar_train = []

    for entry in train_entries:
        tgt = find_target_candidate_index(entry)
        sc, em = build_query_tensors(entry, include_emb_interaction=use_emb_interaction)
        if sc.shape[0] == 0:
            continue
        all_scalar_train.append(sc)
        if tgt >= 0:
            lang = str(entry.get("lingua_origem_real", ""))
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
            train_items.append((sc, em, tgt, lang))

    if not train_items:
        raise ValueError("Nenhuma palavra de treino contém o étimo alvo no pool de candidatas!")

    cat_train = torch.cat(all_scalar_train, dim=0)
    scaler_mean = cat_train.mean(dim=0)
    scaler_std = cat_train.std(dim=0).clamp(min=1e-5)

    # Pesos inversos à raiz da frequência da língua (normalizados para média 1)
    raw_weights = {l: 1.0 / math.sqrt(max(c, 1)) for l, c in lang_counts.items()}
    mean_w = float(np.mean(list(raw_weights.values())))
    lang_weights = {l: w / mean_w for l, w in raw_weights.items()}

    # Prepara validação
    val_items = []
    for entry in val_entries:
        sc, em = build_query_tensors(entry, include_emb_interaction=use_emb_interaction)
        if sc.shape[0] > 0:
            tgt = find_target_candidate_index(entry)
            val_items.append((entry, sc, em, tgt))

    emb_dim = 768
    if use_emb_interaction and train_items[0][1] is not None:
        emb_dim = train_items[0][1].shape[-1] // 2

    model = EtymologyRerankerNet(
        num_scalar_features=len(SCALAR_FEATURE_NAMES),
        emb_dim=emb_dim,
        use_emb_interaction=use_emb_interaction,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    mean_dev = scaler_mean.to(device)
    std_dev = scaler_std.to(device)

    best_score = -1.0
    best_state = None
    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_lang_acc1": [], "val_ety_r1": [], "val_mrr": [], "val_macro_f1": []}

    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_items)
        total_loss = 0.0

        # Mini-lotes acumulados de 16 queries
        optimizer.zero_grad()
        batch_loss = torch.tensor(0.0, device=device)
        batch_cnt = 0
        for step_idx, (sc, em, tgt, lang) in enumerate(train_items, start=1):
            sc_n = ((sc.to(device) - mean_dev) / std_dev)
            em_d = em.to(device) if (use_emb_interaction and em is not None) else None
            logits = model(sc_n, em_d)
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt], device=device))
            loss = loss * lang_weights.get(lang, 1.0)
            batch_loss = batch_loss + loss
            batch_cnt += 1
            total_loss += float(loss.item())

            if batch_cnt == 16 or step_idx == len(train_items):
                (batch_loss / batch_cnt).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad()
                batch_loss = torch.tensor(0.0, device=device)
                batch_cnt = 0

        scheduler.step()
        avg_train_loss = total_loss / len(train_items)

        # Avaliação em validação
        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        val_probs_list = []
        val_entries_eval = []
        with torch.no_grad():
            for entry, sc, em, tgt in val_items:
                sc_n = ((sc.to(device) - mean_dev) / std_dev)
                em_d = em.to(device) if (use_emb_interaction and em is not None) else None
                logits = model(sc_n, em_d)
                if tgt >= 0:
                    val_loss_sum += float(F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt], device=device)).item())
                    val_n += 1
                probs = F.softmax(logits, dim=0).cpu().numpy()
                val_probs_list.append(probs)
                val_entries_eval.append(entry)

        val_metrics = _compute_metrics_from_predictions(val_entries_eval, val_probs_list)
        avg_val_loss = val_loss_sum / max(val_n, 1)
        composite = 0.40 * val_metrics["mrr"] + 0.35 * val_metrics["lang_acc1"] + 0.25 * val_metrics["macro_f1"]

        history["epoch"].append(epoch)
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_lang_acc1"].append(val_metrics["lang_acc1"])
        history["val_ety_r1"].append(val_metrics["etymon_r1"])
        history["val_mrr"].append(val_metrics["mrr"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])

        if composite > best_score:
            best_score = composite
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Calibração de temperatura no split de validação
    val_logits = []
    val_targets = []
    with torch.no_grad():
        for _, sc, em, tgt in val_items:
            sc_n = ((sc.to(device) - mean_dev) / std_dev)
            em_d = em.to(device) if (use_emb_interaction and em is not None) else None
            val_logits.append(model(sc_n, em_d).cpu())
            val_targets.append(tgt)
    temperature = _calibrate_temperature(val_logits, val_targets)

    # Calibração de limiares de confiança via quantis das corretas vs erradas em val
    correct_confs = []
    wrong_confs = []
    for (entry, _, _, _), lg in zip(val_items, val_logits):
        probs = F.softmax(lg / temperature, dim=0).numpy()
        top_idx = int(np.argmax(probs))
        conf = float(probs[top_idx])
        cands = entry.get("candidatas_semanticas", [])
        pred_lang = str(cands[top_idx].get("lingua_origem", "")).strip() if cands else ""
        real_lang = str(entry.get("lingua_origem_real", "")).strip()
        if pred_lang == real_lang:
            correct_confs.append(conf)
        else:
            wrong_confs.append(conf)

    conf_high = float(np.quantile(correct_confs, 0.40)) if correct_confs else 0.35
    conf_low = float(np.median(wrong_confs)) if wrong_confs else 0.12
    conf_high = max(conf_high, conf_low + 0.05)

    bundle = {
        "model": model.cpu(),
        "state_dict": model.cpu().state_dict(),
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
        "feature_names": SCALAR_FEATURE_NAMES,
        "use_emb_interaction": use_emb_interaction,
        "emb_dim": emb_dim,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "temperature": temperature,
        "conf_high": conf_high,
        "conf_low": conf_low,
        "history": history,
        "train_queries": len(train_items),
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {k: v for k, v in bundle.items() if k != "model"},
            save_path,
        )
        logger.info(f"Reranker checkpoint salvo: {save_path} (T={temperature:.2f}, high>={conf_high:.3f}, low<{conf_low:.3f})")

    if plot_path is not None:
        _plot_training_curve(history, plot_path)

    return bundle


def _plot_training_curve(history: dict, output_path: Path):
    """Salva gráfico de loss e métricas de validação ao longo das épocas."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(history["epoch"], history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(history["epoch"], history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Listwise Cross-Entropy Loss")
    axes[0].set_title("Curva de Treinamento do Reranker Neural", fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history["epoch"], history["val_lang_acc1"], label="Val Lang Acc@1", linewidth=2)
    axes[1].plot(history["epoch"], history["val_ety_r1"], label="Val Etymon R@1", linewidth=2)
    axes[1].plot(history["epoch"], history["val_mrr"], label="Val MRR", linewidth=2)
    axes[1].plot(history["epoch"], history["val_macro_f1"], label="Val Macro-F1", linewidth=2)
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Métricas no Split de Validação", fontweight="bold")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Curva de treinamento salva: {output_path}")


def load_reranker_bundle(model_path: Path = RERANKER_MODEL_PATH) -> dict:
    """Carrega checkpoint treinado do `EtymologyRerankerNet`."""
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    model = EtymologyRerankerNet(
        num_scalar_features=len(ckpt["feature_names"]),
        emb_dim=ckpt["emb_dim"],
        use_emb_interaction=ckpt["use_emb_interaction"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt.get("dropout", 0.25),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    ckpt["model"] = model
    return ckpt


def apply_reranker(entries: list[dict], bundle: dict) -> list[dict]:
    """
    Aplica o reranker treinado sobre uma lista de entradas enriquecidas semanticamente,
    reordenando as candidatas e adicionando `score_reranker`, `confianca` e `status_confianca`.
    """
    model: EtymologyRerankerNet = bundle["model"]
    model.eval()
    mean = bundle["scaler_mean"]
    std = bundle["scaler_std"]
    use_emb = bundle["use_emb_interaction"]
    temp = float(bundle.get("temperature", 1.0))
    conf_high = float(bundle.get("conf_high", 0.35))
    conf_low = float(bundle.get("conf_low", 0.12))

    out_entries = []
    with torch.no_grad():
        for entry in entries:
            cands = [dict(c) for c in entry.get("candidatas_semanticas", [])]
            if not cands:
                res = dict(entry)
                res["confianca"] = 0.0
                res["status_confianca"] = "Baixa (Sem IPA/Candidatas)"
                out_entries.append(res)
                continue

            sc, em = build_query_tensors(entry, include_emb_interaction=use_emb)
            sc_n = (sc - mean) / std
            logits = model(sc_n, em if use_emb else None)
            probs = F.softmax(logits / temp, dim=0).numpy()

            for idx, cand in enumerate(cands):
                cand["score_reranker"] = round(float(logits[idx].item()), 4)
                cand["prob_reranker"] = round(float(probs[idx]), 4)

            cands.sort(key=lambda c: c["score_reranker"], reverse=True)
            top_conf = float(cands[0]["prob_reranker"])
            if top_conf >= conf_high:
                status = "Alta"
            elif top_conf >= conf_low:
                status = "Média"
            else:
                status = "Baixa (Incerta)"

            res = dict(entry)
            res["candidatas_semanticas"] = cands
            res["confianca"] = round(top_conf, 4)
            res["status_confianca"] = status
            out_entries.append(res)

    return out_entries
