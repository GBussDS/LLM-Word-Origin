"""
Fase 5a — Cross-Modal Etymology Reranker (PyTorch).

Modelo neural supervisionado (Listwise Reranker) que combina evidências
fonéticas (PanPhon 26-dim, prefixo, Dolgopolsky, esqueleto consonantal),
ortográficas (completa e com radical/sufixo, com imputação para scripts
não-latinos como Árabe), morfossintáticas (compatibilidade de POS) e
semânticas (embeddings contrastivos E5 sobre definições) para ranquear o
étimo verdadeiro dentre as candidatas fonéticas.

Importante:
- NÃO utiliza o ID da língua nem indicador de script como feature, evitando
  memorização de priors de frequência das línguas no corpus.
- O ramo opcional de interação de embeddings (`[|e_pt - e_f|, e_pt * e_f]`)
  utiliza projeção low-rank com gate residual (`alpha_gate`) para refinar o
  ranking sem sobreajustar às ~300 queries de treino.
- Suporta ensemble por média de logits entre múltiplas seeds, além de scaler,
  temperature scaling e calibrador logístico padronizado ajustados apenas no
  treino/validação (zero vazamento para o teste).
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
from src.phonetic_comparison import _gloss_tokens, fold_ascii

logger = logging.getLogger(__name__)

SCALAR_FEATURE_NAMES = [
    "dist_panphon_norm",
    "dist_panphon_weighted",
    "dist_prefix_panphon",
    "dist_dolgo_norm",
    "dist_cons_norm",
    "dist_ortho_norm",
    "dist_ortho_stem_norm",
    "len_ratio",
    "sim_def_e5",
    "sim_word_def_e5",
    "sim_def_z_query",
    "sim_wd_z_query",
    "dist_panphon_z_query",
    "dist_ortho_stem_z_query",
    "dist_cons_z_query",
    "sim_def_gap_from_best",
    "dist_panphon_gap_from_best",
    "sim_def_rank_pct",
    "dist_panphon_rank_pct",
    "pos_match",
    "is_exact_homograph",
    "is_boilerplate_def",
    "gloss_jaccard",
    "log_num_senses_foreign",
    "sim_def_gap_top5",
    "dist_panphon_gap_top5",
]

_BOILERPLATE_PREFIXES = (
    "alternative form of",
    "alternative spelling of",
    "synonym of",
    "obsolete form of",
    "archaic form of",
    "dated form of",
)


# ─────────────────────────────────────────────────────────────────────────────
# Arquitetura Neural
# ─────────────────────────────────────────────────────────────────────────────

class EtymologyRerankerNet(nn.Module):
    """
    Rede neural Listwise para re-ranqueamento etimológico cross-modal.

    - Ramo A (Tabular Linguístico, dim=26): MLP regularizado ou codificador com
      Cross-Candidate Self-Attention (`use_self_attention=True`) permitindo que as
      candidatas da consulta comparem suas evidências mutuamente antes do score.
    - Ramo B (Interação Semântica Low-Rank Opcional, dim=2*D): projeta [|e_pt - e_f|, e_pt * e_f]
      para dim=16 com dropout forte e soma via gate residual aprendível `alpha_gate`.
    """

    def __init__(
        self,
        num_scalar_features: int = len(SCALAR_FEATURE_NAMES),
        emb_dim: int = 768,
        use_emb_interaction: bool = True,
        use_self_attention: bool = False,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.num_scalar_features = num_scalar_features
        self.emb_dim = emb_dim
        self.use_emb_interaction = use_emb_interaction
        self.use_self_attention = use_self_attention

        if use_self_attention:
            self.scalar_proj = nn.Sequential(
                nn.Linear(num_scalar_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.cand_attn = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.attn_gate = nn.Parameter(torch.tensor(0.20))
            self.scalar_out = nn.Sequential(
                nn.Linear(hidden_dim, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(32, 1),
            )
            self.scalar_head = None
        else:
            self.scalar_head = nn.Sequential(
                nn.Linear(num_scalar_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(32, 1),
            )

        if use_emb_interaction:
            self.emb_head = nn.Sequential(
                nn.Dropout(0.45),
                nn.Linear(emb_dim * 2, 16),
                nn.LayerNorm(16),
                nn.GELU(),
                nn.Dropout(0.45),
                nn.Linear(16, 1),
            )
            self.alpha_gate = nn.Parameter(torch.tensor(0.10))
        else:
            self.emb_head = None
            self.alpha_gate = None

    def forward(
        self,
        scalar_feats: torch.Tensor,
        emb_inter: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.use_self_attention:
            h = self.scalar_proj(scalar_feats)
            h_ctx = self.cand_attn(h.unsqueeze(0)).squeeze(0)
            logit = self.scalar_out(h + self.attn_gate * h_ctx).squeeze(-1)
        else:
            logit = self.scalar_head(scalar_feats).squeeze(-1)
        if self.use_emb_interaction:
            if emb_inter is None:
                raise ValueError("emb_inter é obrigatório quando use_emb_interaction=True.")
            emb_logit = self.emb_head(emb_inter).squeeze(-1)
            logit = logit + self.alpha_gate * emb_logit
        return logit


# ─────────────────────────────────────────────────────────────────────────────
# Extração de Features Cross-Modais por Query
# ─────────────────────────────────────────────────────────────────────────────

def _rank_pct(values: np.ndarray, higher_is_better: bool) -> np.ndarray:
    n = len(values)
    if n <= 1:
        return np.ones(n, dtype=np.float32)
    order = np.argsort(values if higher_is_better else -values)
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, n)
    return ranks


def _is_boilerplate(defn: str) -> float:
    s = str(defn or "").strip().lower()
    return 1.0 if s.startswith(_BOILERPLATE_PREFIXES) else 0.0


def _imputed_ortho(c: dict) -> tuple[float, float, str]:
    """
    Retorna (dist_ortho, dist_ortho_stem, f_ascii) com imputação fonética para
    scripts não-latinos (ex.: Árabe), onde `fold_ascii` resulta vazio.
    """
    f_ascii = fold_ascii(str(c.get("palavra_estrangeira", "")))
    dist_pan = float(c.get("distancia_fonetica", 1.0))
    dist_cons = float(c.get("distancia_consoantes", c.get("distancia_dolgo", dist_pan)))
    if not f_ascii:
        fallback = 0.5 * dist_pan + 0.5 * dist_cons
        return fallback, fallback, ""
    d_ort = float(c.get("distancia_ortografica", 1.0))
    d_stm = float(c.get("distancia_ortografica_stem", d_ort))
    return d_ort, d_stm, f_ascii


def build_query_tensors(
    entry: dict,
    include_emb_interaction: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Constrói matriz de features escalares (K, 26) e opcionalmente vetor de
    interação semântica (K, 2*D) para todas as K candidatas de uma palavra PT.
    """
    cands = entry.get("candidatas_semanticas", entry.get("top_k_candidatas", []))
    k = len(cands)
    if k == 0:
        return torch.zeros((0, len(SCALAR_FEATURE_NAMES)), dtype=torch.float32), None

    pt_ascii = fold_ascii(str(entry.get("palavra_pt", "")))
    pt_toks = _gloss_tokens(entry.get("definicao_pt", ""))
    sim_defs = np.array([float(c.get("similaridade_definicao", c.get("similaridade_semantica", 0.0))) for c in cands], dtype=np.float32)
    sim_wds = np.array([float(c.get("similaridade_palavra_def", sim_defs[i])) for i, c in enumerate(cands)], dtype=np.float32)
    dists_pan = np.array([float(c.get("distancia_fonetica", 1.0)) for c in cands], dtype=np.float32)
    dists_cons = np.array([float(c.get("distancia_consoantes", c.get("distancia_dolgo", dists_pan[i]))) for i, c in enumerate(cands)], dtype=np.float32)

    imputed = [_imputed_ortho(c) for c in cands]
    dists_ort = np.array([x[0] for x in imputed], dtype=np.float32)
    dists_stm = np.array([x[1] for x in imputed], dtype=np.float32)
    f_asciis = [x[2] for x in imputed]

    sim_mu, sim_sd = float(sim_defs.mean()), max(float(sim_defs.std()), 1e-4)
    wd_mu, wd_sd = float(sim_wds.mean()), max(float(sim_wds.std()), 1e-4)
    pan_mu, pan_sd = float(dists_pan.mean()), max(float(dists_pan.std()), 1e-4)
    stm_mu, stm_sd = float(dists_stm.mean()), max(float(dists_stm.std()), 1e-4)
    con_mu, con_sd = float(dists_cons.mean()), max(float(dists_cons.std()), 1e-4)

    sim_max = float(sim_defs.max())
    pan_min = float(dists_pan.min())

    top5_idx = np.argsort(-sim_defs)[: min(5, k)]
    top5_sim_mean = float(sim_defs[top5_idx].mean())
    top5_pan_mean = float(dists_pan[top5_idx].mean())

    sim_ranks = _rank_pct(sim_defs, higher_is_better=True)
    pan_ranks = _rank_pct(dists_pan, higher_is_better=False)

    rows = []
    emb_inters = []
    for idx, c in enumerate(cands):
        f_ascii = f_asciis[idx]
        is_homo = 1.0 if (pt_ascii and f_ascii and pt_ascii == f_ascii) else 0.0

        if "gloss_jaccard" in c:
            jacc = float(c["gloss_jaccard"])
        elif pt_toks:
            f_toks = _gloss_tokens(c.get("definicao_estrangeira", ""))
            jacc = (len(pt_toks & f_toks) / max(len(pt_toks | f_toks), 1)) if f_toks else 0.0
        else:
            jacc = 0.0

        n_senses = max(1, int(c.get("num_senses_foreign", 1) or 1))
        log_senses = math.log1p(n_senses)

        row = [
            float(dists_pan[idx]),
            float(c.get("distancia_fonetica_weighted", dists_pan[idx])),
            float(c.get("distancia_prefixo", dists_pan[idx])),
            float(c.get("distancia_dolgo", dists_pan[idx])),
            float(dists_cons[idx]),
            float(dists_ort[idx]),
            float(dists_stm[idx]),
            float(c.get("len_ratio", 0.5)),
            float(sim_defs[idx]),
            float(sim_wds[idx]),
            float((sim_defs[idx] - sim_mu) / sim_sd),
            float((sim_wds[idx] - wd_mu) / wd_sd),
            float((dists_pan[idx] - pan_mu) / pan_sd),
            float((dists_stm[idx] - stm_mu) / stm_sd),
            float((dists_cons[idx] - con_mu) / con_sd),
            float(sim_max - sim_defs[idx]),
            float(dists_pan[idx] - pan_min),
            float(sim_ranks[idx]),
            float(pan_ranks[idx]),
            float(c.get("pos_match", 0.0)),
            is_homo,
            _is_boilerplate(c.get("definicao_estrangeira", "")),
            float(jacc),
            float(log_senses),
            float(sim_defs[idx] - top5_sim_mean),
            float(dists_pan[idx] - top5_pan_mean),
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
    """Retorna índice da candidata exata (língua e étimo normalizado) ou -1."""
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
# Métricas, Temperatura e Calibrador Logístico Padronizado
# ─────────────────────────────────────────────────────────────────────────────

def _compute_metrics_from_predictions(entries: list[dict], probs_list: list[np.ndarray]) -> dict:
    total = lang_hits = ety_hits = 0
    rr_sum = 0.0
    per_lang_tp, per_lang_fp, per_lang_fn = {}, {}, {}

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


def _extract_confidence_vec(entry: dict, logits: torch.Tensor, temperature: float, dim: int = 6) -> list[float]:
    cands = entry.get("candidatas_semanticas", [])
    sorted_lg, sorted_idx = torch.sort(logits, descending=True)
    top_idx = int(sorted_idx[0].item())
    top_cand = cands[top_idx]
    probs = F.softmax(logits / temperature, dim=0)
    top_prob = float(probs[top_idx].item())
    margin = float((sorted_lg[0] - sorted_lg[1]).item()) if len(sorted_lg) > 1 else float(sorted_lg[0].item())
    sim_def = float(top_cand.get("similaridade_definicao", top_cand.get("similaridade_semantica", 0.0)))
    dist_fon = float(top_cand.get("distancia_fonetica", 1.0))

    if dim == 5:
        _, dist_ort_imp, _ = _imputed_ortho(top_cand)
        return [top_prob, margin, sim_def, 1.0 - dist_fon, 1.0 - dist_ort_imp]

    top10_k = min(10, len(cands))
    top10_sims = [
        float(cands[int(i.item())].get("similaridade_definicao", cands[int(i.item())].get("similaridade_semantica", 0.0)))
        for i in sorted_idx[:top10_k]
    ]
    sim_z_top10 = (sim_def - float(np.mean(top10_sims))) / max(float(np.std(top10_sims)), 1e-4)

    top5_p = probs[sorted_idx[: min(5, len(cands))]]
    p5 = top5_p / top5_p.sum().clamp(min=1e-9)
    ent5 = float(-(p5 * p5.clamp(min=1e-9).log()).sum().item() / math.log(len(p5))) if len(p5) > 1 else 0.0
    return [top_prob, margin, sim_def, sim_z_top10, 1.0 - dist_fon, -ent5]


def _fit_confidence_calibrator(
    val_items: list[tuple],
    val_logits: list[torch.Tensor],
    temperature: float,
) -> tuple[list[float], float, list[float], list[float], float, float]:
    """
    Ajusta regressão logística 6D padronizada (z-score no split `val`) para estimar
    P(predição correta) em faixa bem distribuída, incorporando z-score semântico
    local nas Top-10 e entropia nas Top-5 (sem privilegiar homógrafos vazios).
    """
    xs, ys = [], []
    for (entry, _, _, _), lg in zip(val_items, val_logits):
        cands = entry.get("candidatas_semanticas", [])
        if not cands:
            continue
        top_idx = int(torch.argmax(lg).item())
        pred_lang = str(cands[top_idx].get("lingua_origem", "")).strip()
        real_lang = str(entry.get("lingua_origem_real", "")).strip()
        xs.append(_extract_confidence_vec(entry, lg, temperature, dim=6))
        ys.append(1.0 if pred_lang == real_lang else 0.0)

    if len(xs) < 10 or len(set(ys)) < 2:
        return [1.0, 0.5, 0.5, 0.3, 0.4, 0.3], 0.0, [0.0] * 6, [1.0] * 6, 0.55, 0.30

    X = torch.tensor(xs, dtype=torch.float32)
    cal_mean = X.mean(dim=0)
    cal_std = X.std(dim=0).clamp(min=1e-4)
    X_n = (X - cal_mean) / cal_std
    Y = torch.tensor(ys, dtype=torch.float32)

    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05, weight_decay=1e-3)
    for _ in range(400):
        opt.zero_grad()
        pred = X_n @ w + b
        loss = F.binary_cross_entropy_with_logits(pred, Y)
        loss.backward()
        opt.step()

    with torch.no_grad():
        confs = torch.sigmoid(X_n @ w + b).numpy()
    acc_confs = confs[np.array(ys) > 0.5]
    err_confs = confs[np.array(ys) < 0.5]
    conf_high = float(np.quantile(acc_confs, 0.35)) if len(acc_confs) else 0.55
    conf_low = float(np.quantile(err_confs, 0.50)) if len(err_confs) else 0.30
    conf_high = max(conf_high, conf_low + 0.08)

    return (
        w.detach().tolist(),
        float(b.detach().item()),
        cal_mean.tolist(),
        cal_std.tolist(),
        conf_high,
        conf_low,
    )


def _predict_calibrated_conf(
    entry: dict,
    logits: torch.Tensor,
    temperature: float,
    w: list[float],
    b: float,
    cal_mean: list[float],
    cal_std: list[float],
) -> float:
    dim = 5 if len(w) == 5 else 6
    x = torch.tensor(_extract_confidence_vec(entry, logits, temperature, dim=dim), dtype=torch.float32)
    mu = torch.tensor(cal_mean[:dim], dtype=torch.float32)
    sd = torch.tensor(cal_std[:dim], dtype=torch.float32)
    x_n = (x - mu) / sd
    wt = torch.tensor(w[:dim], dtype=torch.float32)
    return float(torch.sigmoid(torch.dot(x_n, wt) + b).item())


# ─────────────────────────────────────────────────────────────────────────────
# Treinamento Listwise (Single e Ensemble) + Inferência
# ─────────────────────────────────────────────────────────────────────────────

def _train_single_seed(
    train_items: list[tuple],
    val_items: list[tuple],
    scaler_mean: torch.Tensor,
    scaler_std: torch.Tensor,
    lang_weights: dict[str, float],
    emb_dim: int,
    use_emb_interaction: bool,
    use_self_attention: bool,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    epochs: int,
    seed: int,
    device: str,
) -> tuple[dict, dict, float]:
    """Treina uma seed de `EtymologyRerankerNet` e retorna (best_state, history, best_val_composite)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = EtymologyRerankerNet(
        num_scalar_features=len(SCALAR_FEATURE_NAMES),
        emb_dim=emb_dim,
        use_emb_interaction=use_emb_interaction,
        use_self_attention=use_self_attention,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    mean_dev = scaler_mean.to(device)
    std_dev = scaler_std.to(device)

    best_score = -1e9
    best_state = None
    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_lang_acc1": [], "val_ety_r1": [], "val_mrr": [], "val_macro_f1": []}

    for epoch in range(1, epochs + 1):
        model.train()
        order_idx = list(range(len(train_items)))
        random.shuffle(order_idx)
        total_loss = 0.0

        optimizer.zero_grad()
        batch_loss = torch.tensor(0.0, device=device)
        batch_cnt = 0
        for step_idx, item_i in enumerate(order_idx, start=1):
            sc, em, tgt, lang = train_items[item_i]
            sc_n = (sc.to(device) - mean_dev) / std_dev
            em_d = em.to(device) if (use_emb_interaction and em is not None) else None
            logits = model(sc_n, em_d)
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt], device=device))
            loss = loss * lang_weights.get(lang, 1.0)
            batch_loss = batch_loss + loss
            batch_cnt += 1
            total_loss += float(loss.item())

            if batch_cnt == 16 or step_idx == len(order_idx):
                (batch_loss / batch_cnt).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad()
                batch_loss = torch.tensor(0.0, device=device)
                batch_cnt = 0

        scheduler.step()
        avg_train_loss = total_loss / len(train_items)

        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        val_probs_list = []
        val_entries_eval = []
        with torch.no_grad():
            for entry, sc, em, tgt in val_items:
                sc_n = (sc.to(device) - mean_dev) / std_dev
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
        composite = 0.45 * val_metrics["mrr"] + 0.30 * val_metrics["lang_acc1"] + 0.25 * val_metrics["macro_f1"] - 0.10 * avg_val_loss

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

    return best_state, history, best_score


def _prepare_data_and_scaler(train_entries: list[dict], val_entries: list[dict], use_emb_interaction: bool):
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

    raw_weights = {l: 1.0 / math.sqrt(max(c, 1)) for l, c in lang_counts.items()}
    mean_w = float(np.mean(list(raw_weights.values())))
    lang_weights = {l: w / mean_w for l, w in raw_weights.items()}

    val_items = []
    for entry in val_entries:
        sc, em = build_query_tensors(entry, include_emb_interaction=use_emb_interaction)
        if sc.shape[0] > 0:
            tgt = find_target_candidate_index(entry)
            val_items.append((entry, sc, em, tgt))

    emb_dim = 768
    if use_emb_interaction and train_items[0][1] is not None:
        emb_dim = train_items[0][1].shape[-1] // 2

    return train_items, val_items, scaler_mean, scaler_std, lang_weights, emb_dim


def train_reranker(
    train_entries: list[dict],
    val_entries: list[dict],
    use_emb_interaction: bool = True,
    use_self_attention: bool = False,
    hidden_dim: int = 64,
    dropout: float = 0.30,
    lr: float = 1.2e-3,
    weight_decay: float = 5e-2,
    epochs: int = 50,
    seed: int = 42,
    save_path: Optional[Path] = RERANKER_MODEL_PATH,
    plot_path: Optional[Path] = FINAL_DIR / "reranker_training_curve.png",
) -> dict:
    """Treina uma única seed de `EtymologyRerankerNet` (compatibilidade)."""
    return train_reranker_ensemble(
        train_entries=train_entries,
        val_entries=val_entries,
        seeds=(seed,),
        use_emb_interaction=use_emb_interaction,
        use_self_attention=use_self_attention,
        hidden_dim=hidden_dim,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        epochs=epochs,
        save_path=save_path,
        plot_path=plot_path,
    )


def train_reranker_ensemble(
    train_entries: list[dict],
    val_entries: list[dict],
    seeds: tuple[int, ...] = (42, 123, 777),
    use_emb_interaction: bool = True,
    use_self_attention: bool = False,
    hidden_dim: int = 64,
    dropout: float = 0.30,
    lr: float = 1.2e-3,
    weight_decay: float = 5e-2,
    epochs: int = 50,
    save_path: Optional[Path] = RERANKER_MODEL_PATH,
    plot_path: Optional[Path] = FINAL_DIR / "reranker_training_curve.png",
) -> dict:
    """
    Treina um ensemble de `EtymologyRerankerNet` sobre múltiplas seeds, tirando a
    média dos logits na validação e inferência para reduzir variância.
    """
    device = DEVICE if (DEVICE != "cuda" or torch.cuda.is_available()) else "cpu"
    train_items, val_items, scaler_mean, scaler_std, lang_weights, emb_dim = _prepare_data_and_scaler(
        train_entries, val_entries, use_emb_interaction
    )

    state_dicts = []
    models_cpu = []
    histories = []
    for seed in seeds:
        st, hist, _ = _train_single_seed(
            train_items, val_items, scaler_mean, scaler_std, lang_weights,
            emb_dim, use_emb_interaction, use_self_attention, hidden_dim, dropout, lr, weight_decay, epochs, seed, device,
        )
        state_dicts.append(st)
        histories.append(hist)
        m = EtymologyRerankerNet(
            num_scalar_features=len(SCALAR_FEATURE_NAMES),
            emb_dim=emb_dim,
            use_emb_interaction=use_emb_interaction,
            use_self_attention=use_self_attention,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        m.load_state_dict(st)
        m.eval()
        models_cpu.append(m)

    # Avaliação do ensemble na validação para calibração e métricas
    val_logits = []
    val_targets = []
    val_probs_list = []
    val_entries_eval = []
    with torch.no_grad():
        for entry, sc, em, tgt in val_items:
            sc_n = (sc - scaler_mean) / scaler_std
            em_d = em if (use_emb_interaction and em is not None) else None
            avg_lg = sum(m(sc_n, em_d) for m in models_cpu) / len(models_cpu)
            val_logits.append(avg_lg)
            val_targets.append(tgt)
            val_probs_list.append(F.softmax(avg_lg, dim=0).numpy())
            val_entries_eval.append(entry)

    val_metrics = _compute_metrics_from_predictions(val_entries_eval, val_probs_list)
    temperature = _calibrate_temperature(val_logits, val_targets)
    cal_w, cal_b, cal_mean, cal_std, conf_high, conf_low = _fit_confidence_calibrator(
        val_items, val_logits, temperature
    )

    bundle = {
        "models": models_cpu,
        "model": models_cpu[0],
        "state_dicts": state_dicts,
        "state_dict": state_dicts[0],
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
        "feature_names": SCALAR_FEATURE_NAMES,
        "use_emb_interaction": use_emb_interaction,
        "use_self_attention": use_self_attention,
        "emb_dim": emb_dim,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "temperature": temperature,
        "cal_dim": len(cal_w),
        "cal_w": cal_w,
        "cal_b": cal_b,
        "cal_mean": cal_mean,
        "cal_std": cal_std,
        "conf_high": conf_high,
        "conf_low": conf_low,
        "history": histories[0],
        "val_metrics": val_metrics,
        "train_queries": len(train_items),
        "seeds": list(seeds),
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v for k, v in bundle.items() if k not in ("model", "models")}, save_path)
        logger.info(
            f"Reranker checkpoint salvo: {save_path} "
            f"(seeds={list(seeds)}, val_mrr={val_metrics['mrr']:.4f}, val_acc1={val_metrics['lang_acc1']:.4f}, "
            f"T={temperature:.2f}, high>={conf_high:.3f}, low<{conf_low:.3f})"
        )

    if plot_path is not None:
        _plot_training_curve(histories[0], plot_path)

    return bundle


def _plot_training_curve(history: dict, output_path: Path):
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


def load_reranker_bundle(model_path: Path = RERANKER_MODEL_PATH) -> dict:
    """Carrega checkpoint treinado (modelo único ou ensemble) do `EtymologyRerankerNet`."""
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    state_list = ckpt.get("state_dicts") or [ckpt["state_dict"]]
    models = []
    for st in state_list:
        m = EtymologyRerankerNet(
            num_scalar_features=len(ckpt["feature_names"]),
            emb_dim=ckpt["emb_dim"],
            use_emb_interaction=ckpt["use_emb_interaction"],
            use_self_attention=bool(ckpt.get("use_self_attention", False)),
            hidden_dim=ckpt["hidden_dim"],
            dropout=ckpt.get("dropout", 0.30),
        )
        m.load_state_dict(st)
        m.eval()
        models.append(m)
    ckpt["models"] = models
    ckpt["model"] = models[0]
    return ckpt


def apply_reranker(entries: list[dict], bundle: dict) -> list[dict]:
    """Aplica o reranker (ou ensemble) e retorna predições com confiança calibrada."""
    models = bundle.get("models") or [bundle["model"]]
    for m in models:
        m.eval()

    mean = bundle["scaler_mean"]
    std = bundle["scaler_std"]
    expected_dim = len(bundle.get("feature_names", SCALAR_FEATURE_NAMES))
    use_emb = bundle["use_emb_interaction"]
    temp = float(bundle.get("temperature", 1.0))
    cal_w = bundle.get("cal_w", [1.0, 0.5, 0.5, 0.3, 0.4, 0.3])
    cal_b = float(bundle.get("cal_b", 0.0))
    cal_dim = len(cal_w)
    cal_mean = bundle.get("cal_mean", [0.0] * cal_dim)
    cal_std = bundle.get("cal_std", [1.0] * cal_dim)
    conf_high = float(bundle.get("conf_high", 0.55))
    conf_low = float(bundle.get("conf_low", 0.30))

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
            sc = sc[:, :expected_dim]
            sc_n = (sc - mean[:expected_dim]) / std[:expected_dim]
            em_d = em if use_emb else None
            logits = sum(m(sc_n, em_d) for m in models) / len(models)
            probs = F.softmax(logits / temp, dim=0).numpy()
            top_conf = _predict_calibrated_conf(entry, logits, temp, cal_w, cal_b, cal_mean, cal_std)

            for idx, cand in enumerate(cands):
                cand["score_reranker"] = round(float(logits[idx].item()), 4)
                cand["prob_reranker"] = round(float(probs[idx]), 4)

            cands.sort(key=lambda c: c["score_reranker"], reverse=True)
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


def main():
    import argparse
    import pandas as pd
    from config import BENCHMARK_CSV, FOREIGN_WORDS_CSV, PHONETIC_COARSE_PER_LANG, PHONETIC_TOP_K_PER_LANG, PROCESSED_DIR
    from src.phonetic_comparison import compute_phonetic_candidates_stratified, load_phonetic_results, save_phonetic_results
    from src.semantic_comparison import ModelManager, rerank_candidates_semantic

    parser = argparse.ArgumentParser(description="Treina ensemble do Reranker Neural PyTorch")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    parser.add_argument("--use-self-attention", action="store_true", help="Ativar Cross-Candidate Self-Attention")
    parser.add_argument("--no-emb-interaction", action="store_true", help="Treinar apenas com features escalares")
    parser.add_argument("--recompute-phonetic", action="store_true")
    parser.add_argument("--output", type=str, default=str(RERANKER_MODEL_PATH))
    args = parser.parse_args()

    phonetic_cache = PROCESSED_DIR / "benchmark_phonetic_stratified.csv"
    if not args.recompute_phonetic and phonetic_cache.exists():
        phonetic_all = load_phonetic_results(phonetic_cache)
    else:
        bench_df = pd.read_csv(BENCHMARK_CSV, encoding="utf-8")
        foreign_df = pd.read_csv(FOREIGN_WORDS_CSV, encoding="utf-8")
        foreign_df["fonetica_ipa"] = foreign_df["fonetica_ipa"].fillna("")
        phonetic_all = compute_phonetic_candidates_stratified(
            bench_df, foreign_df, top_k_per_lang=PHONETIC_TOP_K_PER_LANG, coarse_per_lang=PHONETIC_COARSE_PER_LANG
        )
        save_phonetic_results(phonetic_all, phonetic_cache)

    mm = ModelManager()
    use_emb = not args.no_emb_interaction
    e5_all = rerank_candidates_semantic(phonetic_all, model_manager=mm, method="contrastive_def", return_embeddings=use_emb)
    train_entries = [e for e in e5_all if e.get("split") == "train"]
    val_entries = [e for e in e5_all if e.get("split") == "val"]

    bundle = train_reranker_ensemble(
        train_entries=train_entries,
        val_entries=val_entries,
        seeds=tuple(args.seeds),
        use_emb_interaction=use_emb,
        use_self_attention=args.use_self_attention,
        epochs=args.epochs,
        save_path=Path(args.output),
    )
    vm = bundle["val_metrics"]
    print(
        f"[OK] Reranker salvo em {args.output} | val_acc1={vm['lang_acc1']:.2%} "
        f"| val_ety_r1={vm['etymon_r1']:.2%} | val_mrr={vm['mrr']:.4f} | val_f1={vm['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
