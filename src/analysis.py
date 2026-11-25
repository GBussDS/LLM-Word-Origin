"""
Fase 5 — Análise, visualização e geração reproduzível do dashboard HTML.

Gera:
- Distribuição de origens encontradas (pie chart e bar chart por língua)
- Scatter plot: distância fonética vs. similaridade semântica
- Análise por campo semântico (heatmap em EN+PT com word boundaries)
- Distribuição de scores (histogramas) e níveis de confiança
- Top palavras por língua
- Dashboard HTML interativo (`data/final/dashboard.html`)
"""

import sentencepiece  # noqa: F401  # Deve vir antes de pandas/torch no Windows
import html
import json
import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    EXPERIMENTS_DIR,
    FINAL_DATASET_CSV,
    FINAL_DIR,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Configuração visual
# ─────────────────────────────────────────────────────────────────────────────

sns.set_theme(style="whitegrid", palette="deep", font_scale=1.05)
rcParams["figure.figsize"] = (12, 7)
rcParams["figure.dpi"] = 150
rcParams["savefig.dpi"] = 150
rcParams["font.family"] = "sans-serif"

LANGUAGE_COLORS = {
    # Europeias
    "Latin": "#4C72B0",
    "Spanish": "#DD8452",
    "Arabic": "#55A868",
    "French": "#C44E52",
    "Dutch": "#8172B3",
    "Italian": "#937860",
    "German": "#DA8BC3",
    "English": "#8C8C8C",
    # Africanas
    "Yoruba": "#E6550D",
    "Kimbundu": "#31A354",
    "Umbundu": "#756BB1",
    "Kikongo": "#E7298A",
    "Kongo": "#E7298A",
    "Chokwe": "#66A61E",
    "Fon": "#E7BA52",
    "Ewe": "#A6761D",
    # Indígenas
    "Old Tupi": "#17BECF",
}


# ─────────────────────────────────────────────────────────────────────────────
# Carregar dataset
# ─────────────────────────────────────────────────────────────────────────────

def load_final_dataset(path: Path = FINAL_DATASET_CSV) -> pd.DataFrame:
    """Carrega o dataset final."""
    df = pd.read_csv(path, encoding="utf-8")
    logger.info(f"Dataset carregado: {path}  ({len(df)} linhas)")
    return df


def _get_semantic_col(df: pd.DataFrame) -> str:
    """Seleciona a coluna semântica mais informativa disponível no DataFrame."""
    if "similaridade_definicao" in df.columns and pd.to_numeric(df["similaridade_definicao"], errors="coerce").notna().any():
        return "similaridade_definicao"
    return "similaridade_semantica"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Distribuição de línguas de origem
# ─────────────────────────────────────────────────────────────────────────────

def plot_language_distribution(df: pd.DataFrame, output_dir: Path = FINAL_DIR):
    """Pie chart e bar chart da distribuição de línguas de origem."""
    output_dir.mkdir(parents=True, exist_ok=True)
    valid = df[df["lingua_origem"].notna() & (df["lingua_origem"].astype(str).str.strip() != "")]
    if valid.empty:
        logger.warning("Sem dados de língua para plotar.")
        return

    lang_counts = valid["lingua_origem"].value_counts()
    colors = [LANGUAGE_COLORS.get(lang, "#999999") for lang in lang_counts.index]

    # Pie Chart
    fig, ax = plt.subplots(figsize=(10, 10))
    _, _, autotexts = ax.pie(
        lang_counts.values,
        labels=lang_counts.index,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        pctdistance=0.82,
    )
    for text in autotexts:
        text.set_fontsize(9)
    ax.set_title("Distribuição das Línguas de Origem Identificadas", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "distribuicao_linguas_pie.png")
    plt.close()

    # Bar Chart
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(lang_counts.index[::-1], lang_counts.values[::-1], color=colors[::-1])
    ax.set_xlabel("Número de Palavras")
    ax.set_title("Palavras PT por Língua de Origem Identificada", fontsize=14, fontweight="bold")
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.4, bar.get_y() + bar.get_height() / 2, f"{int(width)}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_dir / "distribuicao_linguas_bar.png")
    plt.close()
    logger.info("Salvos: distribuicao_linguas_pie.png e distribuicao_linguas_bar.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Scatter: distância fonética vs. similaridade semântica
# ─────────────────────────────────────────────────────────────────────────────

def plot_phonetic_vs_semantic(df: pd.DataFrame, output_dir: Path = FINAL_DIR):
    """Scatter plot: distância fonética (x) vs similaridade semântica (y)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sem_col = _get_semantic_col(df)

    plot_df = df.dropna(subset=["distancia_fonetica", sem_col]).copy()
    plot_df["distancia_fonetica"] = pd.to_numeric(plot_df["distancia_fonetica"], errors="coerce")
    plot_df[sem_col] = pd.to_numeric(plot_df[sem_col], errors="coerce")
    plot_df = plot_df.dropna(subset=["distancia_fonetica", sem_col])

    if plot_df.empty:
        logger.warning("Sem dados válidos para scatter plot.")
        return

    fig, ax = plt.subplots(figsize=(14, 8))
    for lang in sorted(plot_df["lingua_origem"].dropna().unique()):
        lang_data = plot_df[plot_df["lingua_origem"] == lang]
        color = LANGUAGE_COLORS.get(lang, "#999999")
        ax.scatter(
            lang_data["distancia_fonetica"],
            lang_data[sem_col],
            c=color,
            label=f"{lang} ({len(lang_data)})",
            alpha=0.65,
            edgecolors="white",
            s=55,
        )

    ax.set_xlabel("Distância Fonética Normalizada (PanPhon)", fontsize=12)
    ylabel = (
        "Similaridade Semântica de Definições (Cosseno E5)"
        if sem_col == "similaridade_definicao"
        else "Similaridade Semântica (Cosseno)"
    )
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title("Relação entre Proximidade Fonética e Semântica das Candidatas", fontsize=14, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, fontsize=9)

    med_y = plot_df[sem_col].median()
    ax.axhline(y=med_y, color="gray", linestyle="--", alpha=0.4, label=f"Mediana semântica: {med_y:.3f}")
    plt.tight_layout()
    plt.savefig(output_dir / "fonetica_vs_semantica.png", bbox_inches="tight")
    plt.close()
    logger.info("Salvo: fonetica_vs_semantica.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Análise de clusters por campo semântico (EN + PT)
# ─────────────────────────────────────────────────────────────────────────────

SEMANTIC_CATEGORIES = {
    "Fauna / Flora": [
        "animal", "planta", "árvore", "peixe", "pássaro", "ave", "inseto", "bicho",
        "flor", "folha", "raiz", "semente", "cobra", "macaco", "baleia", "cachalote",
        "bird", "fish", "tree", "plant", "flower", "leaf", "root", "seed", "snake",
        "insect", "beetle", "mammal", "dolphin", "whale", "deer", "fox", "worm",
        "mushroom", "grass", "herb", "shrub", "genus", "species", "botany", "zoology",
        "frog", "toad", "monkey", "spider", "ant", "bee", "wasp", "shark", "crab",
    ],
    "Culinária / Alimentos": [
        "comida", "alimento", "fruto", "fruta", "prato", "cozinha", "culinária",
        "comer", "beber", "doce", "salgado", "tempero", "farinha", "óleo", "azeite",
        "mandioca", "milho", "feijão", "arroz", "carne", "pão", "bolo", "bebida",
        "food", "dish", "fruit", "vegetable", "bread", "cake", "flour", "soup",
        "stew", "sauce", "spice", "sugar", "salt", "honey", "milk", "butter", "cheese",
        "wine", "beer", "spirit", "liquor", "drink", "meal", "cooking", "eat", "edible",
        "sweet", "bitter", "bean", "corn", "maize", "cassava", "meat", "pork", "beef",
    ],
    "Religião / Cultura": [
        "orixá", "candomblé", "terreiro", "religião", "ritual", "santo", "sagrado",
        "espírito", "deus", "deusa", "oferenda", "umbanda", "axé", "divindade", "mito",
        "religion", "religious", "ritual", "sacred", "spirit", "god", "goddess",
        "deity", "priest", "prayer", "church", "temple", "magic", "witch", "demon",
        "myth", "folklore", "ceremony", "festival", "feast", "carnival", "custom",
    ],
    "Corpo / Saúde": [
        "corpo", "saúde", "doença", "dor", "remédio", "cura", "pele", "olho", "mão",
        "pé", "cabeça", "boca", "nariz", "orelha", "sangue", "osso",
        "body", "health", "disease", "illness", "pain", "ache", "medicine", "cure",
        "skin", "eye", "hand", "foot", "head", "mouth", "nose", "ear", "blood", "bone",
        "hair", "face", "lip", "tooth", "leg", "arm", "belly", "wound", "ulcer",
        "fever", "cough", "anatomy", "pathology", "medical", "sore", "swelling",
    ],
    "Música / Dança / Arte": [
        "música", "dança", "instrumento", "ritmo", "batuque", "samba", "tocar",
        "cantar", "percussão", "tambor", "teatro", "jogo", "brincadeira",
        "music", "musical", "dance", "instrument", "rhythm", "drum", "song", "sing",
        "play", "game", "toy", "sport", "art", "paint", "drawing", "sound", "noise",
        "melody", "percussion", "flute", "guitar", "clown", "comedy",
    ],
    "Casa / Objetos / Vestuário": [
        "casa", "moradia", "utensílio", "objeto", "ferramenta", "roupa", "pano",
        "tecido", "panela", "esteira", "sapato", "chapéu", "bolsa", "cesto",
        "house", "home", "building", "room", "tool", "utensil", "vessel", "container",
        "pot", "pan", "basket", "bag", "sack", "cloth", "fabric", "garment", "clothing",
        "coat", "shirt", "shoe", "boot", "hat", "cap", "furniture", "table", "chair",
        "bed", "knife", "stick", "rope", "cord", "blade", "needle", "hanger", "jail",
    ],
    "Natureza / Geografia": [
        "rio", "mar", "terra", "pedra", "vento", "chuva", "fogo", "água", "monte",
        "river", "sea", "ocean", "lake", "stream", "mountain", "hill", "rock", "stone",
        "sand", "mud", "clay", "earth", "soil", "wind", "rain", "storm", "fire",
        "water", "sun", "moon", "star", "sky", "forest", "woods", "thicket", "island",
        "coast", "valley", "cave", "weather", "climate",
    ],
    "Ações / Movimento": [
        "andar", "correr", "bater", "cortar", "pegar", "puxar", "empurrar", "falar",
        "gritar", "olhar", "quebrar", "jogar", "soltar", "agarrar",
        "to walk", "to run", "to hit", "to strike", "to beat", "to cut", "to pull",
        "to push", "to grab", "to seize", "to catch", "to throw", "to break", "to burst",
        "to move", "to shake", "to wave", "to speak", "to shout", "to cry", "to look",
        "to work", "to make", "to do", "to fight", "to flee", "to jump", "to fall",
        "to cheat", "to deceive", "to trick", "to mock", "to protest", "to complain",
    ],
    "Pessoas / Sociedade": [
        "homem", "mulher", "criança", "menino", "menina", "pessoa", "povo", "rei",
        "person", "people", "man", "woman", "child", "boy", "girl", "baby", "youth",
        "friend", "enemy", "fool", "rogue", "rascal", "scoundrel", "bastard", "thief",
        "worker", "servant", "soldier", "sailor", "king", "leader", "family", "crowd",
        "group", "gang", "stranger", "companion", "slang", "colloquial", "derogatory",
    ],
    "Qualidades / Abstratos": [
        "grande", "pequeno", "bom", "mau", "novo", "velho", "forte", "fraco", "louco",
        "large", "big", "small", "little", "good", "bad", "old", "new", "strong",
        "weak", "crazy", "mad", "foolish", "silly", "stupid", "lazy", "idle", "slow",
        "quick", "fast", "ugly", "pretty", "beautiful", "dirty", "clean", "heavy",
        "light", "hard", "soft", "rough", "smooth", "hot", "cold", "loud", "quiet",
        "anger", "fear", "luck", "trouble", "problem", "trick", "hoax", "fraud", "scam",
    ],
}

_CATEGORY_PATTERNS = {
    cat: re.compile(
        r"\b(?:" + "|".join(re.escape(kw) for kw in keywords) + r")\b",
        re.IGNORECASE,
    )
    for cat, keywords in SEMANTIC_CATEGORIES.items()
}


def categorize_word(definition: str) -> str:
    """Categoriza uma palavra por campo semântico usando glosas em EN ou PT."""
    if not isinstance(definition, str) or not definition.strip():
        return "Outros"

    best_cat = "Outros"
    best_hits = 0
    for category, pattern in _CATEGORY_PATTERNS.items():
        hits = len(pattern.findall(definition))
        if hits > best_hits:
            best_hits = hits
            best_cat = category
    return best_cat


def plot_semantic_clusters(df: pd.DataFrame, output_dir: Path = FINAL_DIR):
    """Heatmap: campo semântico vs. língua de origem."""
    output_dir.mkdir(parents=True, exist_ok=True)
    valid = df[df["lingua_origem"].notna() & (df["lingua_origem"].astype(str).str.strip() != "")].copy()
    if valid.empty:
        logger.warning("Sem dados válidos para heatmap de clusters.")
        return

    valid["campo_semantico"] = valid["definicao_pt"].apply(categorize_word)
    ct = pd.crosstab(valid["campo_semantico"], valid["lingua_origem"])
    if ct.empty:
        logger.warning("Sem dados para heatmap de clusters.")
        return

    fig, ax = plt.subplots(figsize=(14, 8))
    sns.heatmap(
        ct,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Distribuição de Origens por Campo Semântico", fontsize=14, fontweight="bold")
    ax.set_xlabel("Língua de Origem")
    ax.set_ylabel("Campo Semântico")
    plt.tight_layout()
    plt.savefig(output_dir / "clusters_semanticos_heatmap.png")
    plt.close()

    ct.to_csv(output_dir / "clusters_semanticos_tabela.csv", encoding="utf-8")
    logger.info("Salvos: clusters_semanticos_heatmap.png e clusters_semanticos_tabela.csv")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Top palavras por língua
# ─────────────────────────────────────────────────────────────────────────────

def show_top_words_per_language(df: pd.DataFrame, top_n: int = 10, output_dir: Path = FINAL_DIR):
    """Para cada língua, lista as Top-N palavras com melhor score disponível."""
    output_dir.mkdir(parents=True, exist_ok=True)

    sem_col = _get_semantic_col(df)
    rank_col = "confianca" if ("confianca" in df.columns and pd.to_numeric(df["confianca"], errors="coerce").notna().any()) else sem_col

    df_valid = df.dropna(subset=[rank_col, "lingua_origem"]).copy()
    df_valid[rank_col] = pd.to_numeric(df_valid[rank_col], errors="coerce")
    df_valid = df_valid.dropna(subset=[rank_col])

    results = {}
    cols_to_show = [c for c in ["palavra_pt", "palavra_estrangeira", sem_col, "distancia_fonetica", "confianca", "status_confianca"] if c in df_valid.columns]
    for lang in sorted(df_valid["lingua_origem"].unique()):
        lang_df = df_valid[df_valid["lingua_origem"] == lang]
        results[lang] = lang_df.nlargest(top_n, rank_col)[cols_to_show]

    all_tops = []
    for lang, top_df in results.items():
        top_copy = top_df.copy()
        top_copy.insert(0, "lingua_origem", lang)
        all_tops.append(top_copy)

    if all_tops:
        combined = pd.concat(all_tops, ignore_index=True)
        combined.to_csv(output_dir / "top_palavras_por_lingua.csv", index=False, encoding="utf-8")
        logger.info(f"Salvo: top_palavras_por_lingua.csv  ({len(combined)} linhas)")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 5. Histogramas de scores
# ─────────────────────────────────────────────────────────────────────────────

def plot_score_distributions(df: pd.DataFrame, output_dir: Path = FINAL_DIR):
    """Histogramas da distribuição de distância fonética e similaridade semântica."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sem_col = _get_semantic_col(df)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    fon = pd.to_numeric(df["distancia_fonetica"], errors="coerce").dropna()
    if len(fon) > 0:
        axes[0].hist(fon, bins=35, color="#4C72B0", edgecolor="white", alpha=0.85)
        axes[0].set_xlabel("Distância Fonética (PanPhon)")
        axes[0].set_ylabel("Frequência")
        axes[0].set_title("Distribuição das Distâncias Fonéticas", fontweight="bold")
        axes[0].axvline(fon.median(), color="red", linestyle="--", label=f"Mediana: {fon.median():.3f}")
        axes[0].legend()

    sem = pd.to_numeric(df[sem_col], errors="coerce").dropna()
    if len(sem) > 0:
        axes[1].hist(sem, bins=35, color="#DD8452", edgecolor="white", alpha=0.85)
        axes[1].set_xlabel("Similaridade Semântica (Cosseno)")
        axes[1].set_ylabel("Frequência")
        axes[1].set_title("Distribuição das Similaridades Semânticas", fontweight="bold")
        axes[1].axvline(sem.median(), color="red", linestyle="--", label=f"Mediana: {sem.median():.4f}")
        axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_dir / "distribuicao_scores.png")
    plt.close()
    logger.info("Salvo: distribuicao_scores.png")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Dashboard HTML reproduzível
# ─────────────────────────────────────────────────────────────────────────────

def generate_dashboard_html(
    df: pd.DataFrame,
    output_path: Path = FINAL_DIR / "dashboard.html",
    ablation_df: Optional[pd.DataFrame] = None,
) -> Path:
    """Gera dashboard HTML interativo completo a partir do dataset final e tabela de ablação."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sem_col = _get_semantic_col(df)
    fon = pd.to_numeric(df["distancia_fonetica"], errors="coerce").dropna()
    sem = pd.to_numeric(df[sem_col], errors="coerce").dropna()
    valid_langs = df["lingua_origem"].dropna()
    top_lang = valid_langs.value_counts().index[0] if not valid_langs.empty else "-"
    top_lang_pct = (valid_langs.value_counts().iloc[0] / len(df) * 100) if not valid_langs.empty else 0.0

    high_conf_count = 0
    if "status_confianca" in df.columns:
        high_conf_count = int((df["status_confianca"].astype(str).str.lower() == "alta").sum())

    records = []
    for _, r in df.iterrows():
        cands = []
        try:
            cands = json.loads(r.get("top10_candidatas", "[]")) if pd.notna(r.get("top10_candidatas")) else []
        except Exception:
            cands = []
        sim_val = r.get(sem_col, r.get("similaridade_semantica", ""))
        records.append({
            "palavra_pt": "" if pd.isna(r.get("palavra_pt")) else str(r.get("palavra_pt")),
            "fonetica_pt": "" if pd.isna(r.get("fonetica_pt")) else str(r.get("fonetica_pt")),
            "definicao_pt": "" if pd.isna(r.get("definicao_pt")) else str(r.get("definicao_pt")),
            "palavra_estrangeira": "" if pd.isna(r.get("palavra_estrangeira")) else str(r.get("palavra_estrangeira")),
            "fonetica_estrangeira": "" if pd.isna(r.get("fonetica_estrangeira")) else str(r.get("fonetica_estrangeira")),
            "definicao_estrangeira": "" if pd.isna(r.get("definicao_estrangeira")) else str(r.get("definicao_estrangeira")),
            "lingua_origem": "" if pd.isna(r.get("lingua_origem")) else str(r.get("lingua_origem")),
            "distancia_fonetica": None if pd.isna(r.get("distancia_fonetica")) or r.get("distancia_fonetica") == "" else float(r.get("distancia_fonetica")),
            "similaridade_semantica": None if pd.isna(sim_val) or sim_val == "" else float(sim_val),
            "confianca": None if "confianca" not in r or pd.isna(r.get("confianca")) or r.get("confianca") == "" else float(r.get("confianca")),
            "status_confianca": "" if "status_confianca" not in r or pd.isna(r.get("status_confianca")) else str(r.get("status_confianca")),
            "top10": cands,
        })

    ablation_html = ""
    if ablation_df is not None and not ablation_df.empty:
        ab_rows = []
        for _, row in ablation_df.iterrows():
            ab_rows.append(
                f"<tr><td>{html.escape(str(row.get('metodo', '')))}</td>"
                f"<td>{float(row.get('lang_acc_at_1', 0)):.1%}</td>"
                f"<td>{float(row.get('lang_acc_at_5', 0)):.1%}</td>"
                f"<td>{float(row.get('etymon_recall_at_1', 0)):.1%}</td>"
                f"<td>{float(row.get('mrr', 0)):.3f}</td>"
                f"<td>{float(row.get('macro_f1', 0)):.3f}</td></tr>"
            )
        ablation_html = f"""
        <div class="section-title">&#127942; Benchmark &amp; Ablation (Split Test)</div>
        <div class="table-container" style="margin-bottom: 2.5rem;">
            <table>
                <thead>
                    <tr><th>M&eacute;todo</th><th>Lang Acc@1</th><th>Lang Acc@5</th><th>Etymon R@1</th><th>MRR</th><th>Macro-F1</th></tr>
                </thead>
                <tbody>{''.join(ab_rows)}</tbody>
            </table>
        </div>
        """

    extra_charts = ""
    if (output_path.parent / "ablation_comparacao.png").exists():
        extra_charts += """
        <div class="chart-card">
            <div class="chart-card-header">Compara&ccedil;&atilde;o dos M&eacute;todos (Ablation Study)</div>
            <div class="chart-img-wrap"><img src="ablation_comparacao.png" alt="Ablation"></div>
        </div>
        """
    if (output_path.parent / "matriz_confusao_linguas.png").exists():
        extra_charts += """
        <div class="chart-card">
            <div class="chart-card-header">Matriz de Confus&atilde;o por L&iacute;ngua (Teste)</div>
            <div class="chart-img-wrap"><img src="matriz_confusao_linguas.png" alt="Matriz de Confusão"></div>
        </div>
        """
    if (output_path.parent / "reranker_training_curve.png").exists():
        extra_charts += """
        <div class="chart-card">
            <div class="chart-card-header">Curva de Treinamento (Reranker Neural)</div>
            <div class="chart-img-wrap"><img src="reranker_training_curve.png" alt="Curva de Treinamento"></div>
        </div>
        """
    if (output_path.parent / "calibracao_confianca.png").exists():
        extra_charts += """
        <div class="chart-card">
            <div class="chart-card-header">Calibra&ccedil;&atilde;o de Confian&ccedil;a e Controles Negativos</div>
            <div class="chart-img-wrap"><img src="calibracao_confianca.png" alt="Calibração de Confiança"></div>
        </div>
        """

    lang_options = "".join(
        f'<option value="{html.escape(str(lg))}">{html.escape(str(lg))}</option>'
        for lg in sorted(valid_langs.astype(str).unique())
    )
    conf_options = ""
    if "status_confianca" in df.columns:
        conf_vals = sorted({str(v) for v in df["status_confianca"].dropna() if str(v).strip()})
        conf_options = "".join(
            f'<option value="{html.escape(st)}">{html.escape(st)}</option>'
            for st in conf_vals
        )

    dataset_json = json.dumps(records, ensure_ascii=False)
    med_fon = f"{fon.median():.3f}" if len(fon) else "-"
    med_sem = f"{sem.median():.4f}" if len(sem) else "-"

    html_content = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Descoberta de Origens Etimológicas via Deep Learning</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg: #0b0f19; --surface: #131b2e; --surface-hover: #1c2744; --border: #233152;
            --accent: #6366f1; --accent-light: #818cf8; --success: #10b981; --warning: #f59e0b;
            --danger: #ef4444; --text: #f1f5f9; --text-muted: #94a3b8;
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ background: var(--bg); color: var(--text); font-family: 'Outfit', sans-serif; padding: 2.5rem; min-height: 100vh; }}
        .header {{ margin-bottom: 2rem; border-bottom: 1px solid var(--border); padding-bottom: 1.5rem; display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 1rem; }}
        .header h1 {{ font-size: 2.1rem; font-weight: 700; }}
        .header p {{ color: var(--text-muted); margin-top: 0.4rem; }}
        .badge {{ display: inline-block; background: rgba(99,102,241,0.15); border: 1px solid var(--accent); color: var(--accent-light); padding: 0.35rem 0.8rem; border-radius: 9999px; font-size: 0.85rem; font-weight: 600; }}
        .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1.2rem; margin-bottom: 2rem; }}
        .kpi-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 1rem; padding: 1.3rem; }}
        .kpi-title {{ font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); margin-bottom: 0.4rem; }}
        .kpi-value {{ font-size: 1.7rem; font-weight: 700; }}
        .kpi-sub {{ font-size: 0.85rem; color: var(--accent-light); margin-top: 0.3rem; }}
        .section-title {{ font-size: 1.35rem; font-weight: 600; margin: 2rem 0 1rem; }}
        .charts-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 1.5rem; margin-bottom: 2.5rem; }}
        .chart-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 1rem; overflow: hidden; }}
        .chart-card-header {{ padding: 1rem 1.4rem; font-weight: 600; border-bottom: 1px solid var(--border); }}
        .chart-img-wrap {{ padding: 1rem; background: #fff; }}
        .chart-img-wrap img {{ width: 100%; height: auto; }}
        .table-controls {{ display: flex; gap: 1rem; margin-bottom: 1rem; align-items: center; flex-wrap: wrap; }}
        .search-box {{ background: var(--surface); border: 1px solid var(--border); color: var(--text); padding: 0.7rem 1rem; border-radius: 0.6rem; width: 320px; }}
        .table-controls {{ display: flex; gap: 0.85rem; margin-bottom: 1rem; align-items: center; flex-wrap: wrap; }}
        .search-box, .filter-select {{ background: var(--surface); border: 1px solid var(--border); color: var(--text); padding: 0.7rem 1rem; border-radius: 0.6rem; font-family: inherit; font-size: 0.92rem; }}
        .search-box {{ width: 320px; }}
        .table-container {{ background: var(--surface); border: 1px solid var(--border); border-radius: 1rem; overflow-x: auto; }}
        table {{ width: 100%; border-collapse: collapse; }}
        th, td {{ padding: 0.85rem 1rem; text-align: left; border-bottom: 1px solid var(--border); font-size: 0.92rem; }}
        th {{ color: var(--text-muted); font-size: 0.8rem; text-transform: uppercase; }}
        tr:hover {{ background: var(--surface-hover); }}
        .mono {{ font-family: 'JetBrains Mono', monospace; color: #a5b4fc; }}
        .btn {{ background: var(--accent); color: #fff; border: none; padding: 0.45rem 0.8rem; border-radius: 0.4rem; cursor: pointer; font-weight: 500; }}
        .pill {{ padding: 0.2rem 0.6rem; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }}
        .pill-Alta {{ background: rgba(16,185,129,0.2); color: #34d399; }}
        .pill-Média {{ background: rgba(245,158,11,0.2); color: #fbbf24; }}
        .pill-Baixa {{ background: rgba(239,68,68,0.2); color: #f87171; }}
        .modal {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.75); align-items: center; justify-content: center; padding: 1.5rem; z-index: 50; }}
        .modal.active {{ display: flex; }}
        .modal-content {{ background: var(--surface); border: 1px solid var(--border); border-radius: 1rem; max-width: 960px; width: 100%; max-height: 85vh; overflow-y: auto; padding: 1.8rem; }}
        .modal-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; }}
        .close-btn {{ background: none; border: none; color: var(--text-muted); font-size: 1.8rem; cursor: pointer; }}
    </style>
</head>
<body>
    <div class="header">
        <div>
            <h1>Descoberta de Origens Etimol&oacute;gicas via Deep Learning</h1>
            <p>PanPhon Articulat&oacute;rio + Embeddings Contrastivos de Defini&ccedil;&otilde;es (E5) + Reranker Neural PyTorch</p>
        </div>
        <div class="badge">FGV &bull; Deep Learning</div>
    </div>

    <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-title">Palavras Analisadas</div><div class="kpi-value">{len(df)}</div><div class="kpi-sub">Origem desconhecida (PT)</div></div>
        <div class="kpi-card"><div class="kpi-title">L&iacute;nguas Preditas</div><div class="kpi-value">{valid_langs.nunique()}</div><div class="kpi-sub">Top: {html.escape(str(top_lang))} ({top_lang_pct:.1f}%)</div></div>
        <div class="kpi-card"><div class="kpi-title">Alta Confian&ccedil;a</div><div class="kpi-value">{high_conf_count}</div><div class="kpi-sub">Calibra&ccedil;&atilde;o por temperatura</div></div>
        <div class="kpi-card"><div class="kpi-title">Mediana Fon&eacute;tica</div><div class="kpi-value">{med_fon}</div><div class="kpi-sub">PanPhon normalizada</div></div>
        <div class="kpi-card"><div class="kpi-title">Mediana Sem&acirc;ntica</div><div class="kpi-value">{med_sem}</div><div class="kpi-sub">Cosseno sobre defini&ccedil;&otilde;es</div></div>
    </div>

    {ablation_html}

    <div class="section-title">&#128202; Visualiza&ccedil;&otilde;es Geradas</div>
    <div class="charts-grid">
        <div class="chart-card"><div class="chart-card-header">Distribui&ccedil;&atilde;o das L&iacute;nguas</div><div class="chart-img-wrap"><img src="distribuicao_linguas_pie.png" alt="Pizza"></div></div>
        <div class="chart-card"><div class="chart-card-header">Fon&eacute;tica vs. Sem&acirc;ntica</div><div class="chart-img-wrap"><img src="fonetica_vs_semantica.png" alt="Dispersão"></div></div>
        <div class="chart-card"><div class="chart-card-header">Distribui&ccedil;&atilde;o de Scores</div><div class="chart-img-wrap"><img src="distribuicao_scores.png" alt="Scores"></div></div>
        <div class="chart-card"><div class="chart-card-header">Clusters por Campo Sem&acirc;ntico</div><div class="chart-img-wrap"><img src="clusters_semanticos_heatmap.png" alt="Clusters"></div></div>
        {extra_charts}
    </div>

    <div class="section-title">&#128269; Resultados Etimol&oacute;gicos</div>
    <div class="table-controls">
        <input type="text" id="search" class="search-box" placeholder="Filtrar palavra, candidata ou língua..." oninput="filterTable()">
        <input type="text" id="search" class="search-box" placeholder="Filtrar palavra, candidata ou definição..." oninput="filterTable()">
        <select id="langFilter" class="filter-select" onchange="filterTable()">
            <option value="">Todas as l&iacute;nguas</option>
            {lang_options}
        </select>
        <select id="confFilter" class="filter-select" onchange="filterTable()">
            <option value="">Todas as confian&ccedil;as</option>
            {conf_options}
        </select>
        <span id="rowCount" style="color: var(--text-muted); font-size: 0.9rem;">Mostrando {len(df)} palavras</span>
    </div>
    <div class="table-container">
        <table>
            <thead>
                <tr>
                    <th>Palavra (PT)</th><th>IPA (PT)</th><th>Candidata</th><th>L&iacute;ngua</th>
                    <th>Dist. Fon.</th><th>Sim. Def.</th><th>Confian&ccedil;a</th><th>A&ccedil;&otilde;es</th>
                </tr>
            </thead>
            <tbody id="tableBody"></tbody>
        </table>
    </div>

    <div id="detailModal" class="modal" onclick="if(event.target === this) closeModal()">
        <div class="modal-content">
            <div class="modal-header"><h3 id="modalTitle">Top Candidatas</h3><button class="close-btn" onclick="closeModal()">&times;</button></div>
            <p id="modalDef" style="color: var(--text-muted); margin-bottom: 1rem;"></p>
            <div class="table-container">
                <table>
                    <thead><tr><th>#</th><th>Candidata</th><th>L&iacute;ngua</th><th>Dist. Fon.</th><th>Sim. Def.</th><th>Defini&ccedil;&atilde;o Estrangeira</th></tr></thead>
                    <tbody id="modalTableBody"></tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        const dataset = {dataset_json};
        function esc(s) {{
            return String(s ?? '').replace(/[&<>"']/g, ch => ({{'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}}[ch]));
        }}
        function renderTable(rows) {{
            const tbody = document.getElementById('tableBody');
            document.getElementById('rowCount').textContent = `Mostrando ${{rows.length}} palavras`;
            tbody.innerHTML = rows.map((r, idx) => {{
            tbody.innerHTML = rows.map((r) => {{
                const status = r.status_confianca || 'Média';
                const pillCls = status.startsWith('Alta') ? 'pill-Alta' : (status.startsWith('Baixa') ? 'pill-Baixa' : 'pill-Média');
                const confStr = r.confianca !== null ? `${{(r.confianca*100).toFixed(1)}}% (${{status}})` : status;
                return `<tr>
                    <td><b>${{r.palavra_pt}}</b></td>
                    <td class="mono">${{r.fonetica_pt}}</td>
                    <td><b>${{r.palavra_estrangeira}}</b></td>
                    <td>${{r.lingua_origem}}</td>
                    <td>${{r.distancia_fonetica !== null ? r.distancia_fonetica.toFixed(3) : '-'}}</td>
                    <td>${{r.similaridade_semantica !== null ? r.similaridade_semantica.toFixed(4) : '-'}}</td>
                    <td><span class="pill ${{pillCls}}">${{confStr}}</span></td>
                    <td><b>${{esc(r.palavra_pt)}}</b></td>
                    <td class="mono">${{esc(r.fonetica_pt)}}</td>
                    <td><b>${{esc(r.palavra_estrangeira)}}</b></td>
                    <td>${{esc(r.lingua_origem)}}</td>
                    <td>${{r.distancia_fonetica !== null ? Number(r.distancia_fonetica).toFixed(3) : '-'}}</td>
                    <td>${{r.similaridade_semantica !== null ? Number(r.similaridade_semantica).toFixed(4) : '-'}}</td>
                    <td><span class="pill ${{pillCls}}">${{esc(confStr)}}</span></td>
                    <td><button class="btn" onclick="openModal(${{dataset.indexOf(r)}})">Top-10</button></td>
                </tr>`;
            }}).join('');
        }}
        function filterTable() {{
            const q = document.getElementById('search').value.toLowerCase();
            const lf = document.getElementById('langFilter').value;
            const cf = document.getElementById('confFilter').value;
            renderTable(dataset.filter(r =>
                r.palavra_pt.toLowerCase().includes(q) ||
                r.palavra_estrangeira.toLowerCase().includes(q) ||
                r.lingua_origem.toLowerCase().includes(q) ||
                r.definicao_pt.toLowerCase().includes(q)
                (!lf || r.lingua_origem === lf) &&
                (!cf || r.status_confianca === cf) &&
                (
                    r.palavra_pt.toLowerCase().includes(q) ||
                    r.palavra_estrangeira.toLowerCase().includes(q) ||
                    r.lingua_origem.toLowerCase().includes(q) ||
                    r.definicao_pt.toLowerCase().includes(q)
                )
            ));
        }}
        function openModal(idx) {{
            const r = dataset[idx];
            document.getElementById('modalTitle').textContent = `${{r.palavra_pt}} [${{r.fonetica_pt}}]`;
            document.getElementById('modalDef').textContent = `PT: ${{r.definicao_pt}}`;
            const body = document.getElementById('modalTableBody');
            body.innerHTML = (r.top10 || []).map((c, i) => {{
                const sim = c.similaridade_definicao ?? c.similaridade_semantica ?? 0;
                const dist = c.distancia_fonetica ?? 0;
                return `<tr>
                    <td>${{i+1}}</td><td><b>${{c.palavra_estrangeira || ''}}</b></td><td>${{c.lingua_origem || ''}}</td>
                    <td>${{i+1}}</td><td><b>${{esc(c.palavra_estrangeira || '')}}</b></td><td>${{esc(c.lingua_origem || '')}}</td>
                    <td>${{Number(dist).toFixed(3)}}</td><td>${{Number(sim).toFixed(4)}}</td>
                    <td>${{c.definicao_estrangeira || ''}}</td>
                    <td>${{esc(c.definicao_estrangeira || '')}}</td>
                </tr>`;
            }}).join('');
            document.getElementById('detailModal').classList.add('active');
        }}
        function closeModal() {{ document.getElementById('detailModal').classList.remove('active'); }}
        renderTable(dataset);
    </script>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    logger.info(f"Dashboard HTML salvo: {output_path}")
    return output_path


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline completo de análise
# ─────────────────────────────────────────────────────────────────────────────

def run_full_analysis(
    dataset_path: Path = FINAL_DATASET_CSV,
    output_dir: Path = FINAL_DIR,
):
    """Executa todas as análises, gera os gráficos e o dashboard HTML."""
    df = load_final_dataset(dataset_path)
    sem_col = _get_semantic_col(df)

    print("\n📊 Gerando análises e visualizações...")
    plot_language_distribution(df, output_dir)
    plot_phonetic_vs_semantic(df, output_dir)
    plot_semantic_clusters(df, output_dir)
    show_top_words_per_language(df, output_dir=output_dir)
    plot_score_distributions(df, output_dir)

    ablation_csv = EXPERIMENTS_DIR / "ablation_results.csv"
    ablation_df = pd.read_csv(ablation_csv) if ablation_csv.exists() else None
    generate_dashboard_html(df, output_path=output_dir / "dashboard.html", ablation_df=ablation_df)

    print("\n" + "=" * 60)
    print("📈 ESTATÍSTICAS RESUMIDAS")
    print("=" * 60)
    print(f"  Total de palavras PT analisadas: {len(df)}")
    print(f"  Línguas de origem identificadas: {df['lingua_origem'].nunique()}")

    fon = pd.to_numeric(df["distancia_fonetica"], errors="coerce")
    sem = pd.to_numeric(df[sem_col], errors="coerce")
    print(f"  Distância fonética — média: {fon.mean():.3f}, mediana: {fon.median():.3f}")
    print(f"  Sim. semântica ({sem_col}) — média: {sem.mean():.4f}, mediana: {sem.median():.4f}")
    print(f"\n  Gráficos e dashboard salvos em: {output_dir}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Análise e visualização dos resultados etimológicos")
    parser.add_argument("--input", type=str, default=None, help="Caminho do CSV final")
    parser.add_argument("--output-dir", type=str, default=None, help="Diretório para salvar gráficos")
    args = parser.parse_args()

    dataset_path = Path(args.input) if args.input else FINAL_DATASET_CSV
    output_dir = Path(args.output_dir) if args.output_dir else FINAL_DIR
    run_full_analysis(dataset_path, output_dir)


if __name__ == "__main__":
    main()
