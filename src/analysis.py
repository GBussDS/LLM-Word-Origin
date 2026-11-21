"""
Fase 5 — Análise e visualização dos resultados.

Gera:
- Distribuição de origens encontradas (pie chart por língua)
- Scatter plot: distância fonética vs. similaridade semântica
- Análise por campo semântico
- Heatmap de co-ocorrência língua-cluster
- Exportação final
"""

import sentencepiece  # Deve vir antes de pandas/torch no Windows
import json
import logging
from pathlib import Path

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
    FINAL_DATASET_CSV,
    FINAL_DIR,
    PROCESSED_DIR,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Configuração visual
# ─────────────────────────────────────────────────────────────────────────────

# Estilo elegante para os gráficos
sns.set_theme(style="whitegrid", palette="deep", font_scale=1.1)
rcParams["figure.figsize"] = (12, 7)
rcParams["figure.dpi"] = 150
rcParams["savefig.dpi"] = 150
rcParams["font.family"] = "sans-serif"

# Cores por família linguística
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
    "Chokwe": "#66A61E",
    "Fon": "#E7BA52",
    "Ewe": "#A6761D",
}


# ─────────────────────────────────────────────────────────────────────────────
# Carregar dataset
# ─────────────────────────────────────────────────────────────────────────────

def load_final_dataset(path: Path = FINAL_DATASET_CSV) -> pd.DataFrame:
    """Carrega o dataset final."""
    df = pd.read_csv(path, encoding="utf-8")
    logger.info(f"Dataset carregado: {path}  ({len(df)} linhas)")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 1. Distribuição de línguas de origem
# ─────────────────────────────────────────────────────────────────────────────

def plot_language_distribution(df: pd.DataFrame, output_dir: Path = FINAL_DIR):
    """Pie chart e bar chart da distribuição de línguas de origem."""
    output_dir.mkdir(parents=True, exist_ok=True)

    lang_counts = df["lingua_origem"].value_counts()

    # ── Pie Chart ──
    fig, ax = plt.subplots(figsize=(10, 10))
    colors = [LANGUAGE_COLORS.get(lang, "#999999") for lang in lang_counts.index]
    wedges, texts, autotexts = ax.pie(
        lang_counts.values,
        labels=lang_counts.index,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        pctdistance=0.85,
    )
    for text in autotexts:
        text.set_fontsize(9)
    ax.set_title("Distribuição das Línguas de Origem Identificadas", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "distribuicao_linguas_pie.png")
    plt.close()
    logger.info("Salvo: distribuicao_linguas_pie.png")

    # ── Bar Chart ──
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(lang_counts.index[::-1], lang_counts.values[::-1], color=colors[::-1])
    ax.set_xlabel("Número de Palavras")
    ax.set_title("Palavras PT-BR por Língua de Origem Identificada", fontsize=14, fontweight="bold")
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.5, bar.get_y() + bar.get_height() / 2, f"{int(width)}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_dir / "distribuicao_linguas_bar.png")
    plt.close()
    logger.info("Salvo: distribuicao_linguas_bar.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Scatter: distância fonética vs. similaridade semântica
# ─────────────────────────────────────────────────────────────────────────────

def plot_phonetic_vs_semantic(df: pd.DataFrame, output_dir: Path = FINAL_DIR):
    """Scatter plot: distância fonética (x) vs similaridade semântica (y)."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Filtra linhas com dados válidos
    plot_df = df.dropna(subset=["distancia_fonetica", "similaridade_semantica"]).copy()
    plot_df["distancia_fonetica"] = pd.to_numeric(plot_df["distancia_fonetica"], errors="coerce")
    plot_df["similaridade_semantica"] = pd.to_numeric(plot_df["similaridade_semantica"], errors="coerce")
    plot_df = plot_df.dropna(subset=["distancia_fonetica", "similaridade_semantica"])

    if plot_df.empty:
        logger.warning("Sem dados válidos para scatter plot.")
        return

    fig, ax = plt.subplots(figsize=(14, 8))

    # Cor por língua de origem
    for lang in plot_df["lingua_origem"].unique():
        lang_data = plot_df[plot_df["lingua_origem"] == lang]
        color = LANGUAGE_COLORS.get(lang, "#999999")
        ax.scatter(
            lang_data["distancia_fonetica"],
            lang_data["similaridade_semantica"],
            c=color,
            label=lang,
            alpha=0.6,
            edgecolors="white",
            s=50,
        )

    ax.set_xlabel("Distância Fonética (PanPhon Feature Distance)", fontsize=12)
    ax.set_ylabel("Similaridade Semântica (Cosseno)", fontsize=12)
    ax.set_title(
        "Relação entre Proximidade Fonética e Semântica das Candidatas",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", frameon=True, fontsize=9)

    # Região de interesse: baixa distância fonética + alta similaridade semântica
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.3)
    ax.annotate(
        "↑ Alta\nsimilaridade\nsemântica",
        xy=(0.02, 0.98),
        xycoords="axes fraction",
        fontsize=8,
        color="gray",
        va="top",
    )
    ax.annotate(
        "← Baixa distância fonética",
        xy=(0.02, 0.02),
        xycoords="axes fraction",
        fontsize=8,
        color="gray",
    )

    plt.tight_layout()
    plt.savefig(output_dir / "fonetica_vs_semantica.png", bbox_inches="tight")
    plt.close()
    logger.info("Salvo: fonetica_vs_semantica.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Análise de clusters por campo semântico
# ─────────────────────────────────────────────────────────────────────────────

# Categorias semânticas baseadas em palavras-chave na definição
SEMANTIC_CATEGORIES = {
    "Culinária / Alimentos": [
        "comida", "alimento", "fruto", "fruta", "prato", "cozinha", "culinária",
        "comer", "beber", "doce", "salgado", "tempero", "farinha", "óleo",
        "azeite", "mandioca", "milho", "feijão", "arroz", "carne",
    ],
    "Religião / Candomblé": [
        "orixá", "candomblé", "terreiro", "religião", "ritual", "santo",
        "sagrado", "espírito", "deus", "deusa", "oferenda", "macumba",
        "umbanda", "axé", "divindade",
    ],
    "Fauna / Flora": [
        "animal", "planta", "árvore", "peixe", "pássaro", "ave", "inseto",
        "bicho", "flor", "folha", "raiz", "semente", "cobra", "macaco",
    ],
    "Corpo / Saúde": [
        "corpo", "saúde", "doença", "dor", "remédio", "cura", "pele",
        "olho", "mão", "pé", "cabeça", "boca",
    ],
    "Música / Dança": [
        "música", "dança", "instrumento", "ritmo", "batuque", "samba",
        "tocar", "cantar", "percussão", "tambor",
    ],
    "Casa / Cotidiano": [
        "casa", "moradia", "lugar", "utensílio", "objeto", "ferramenta",
        "roupa", "pano", "tecido", "panela", "esteira",
    ],
}


def categorize_word(definition: str) -> str:
    """Categoriza uma palavra com base em sua definição."""
    if not isinstance(definition, str):
        return "Outros"

    definition_lower = definition.lower()
    for category, keywords in SEMANTIC_CATEGORIES.items():
        if any(kw in definition_lower for kw in keywords):
            return category
    return "Outros"


def plot_semantic_clusters(df: pd.DataFrame, output_dir: Path = FINAL_DIR):
    """Heatmap: campo semântico vs. língua de origem."""
    output_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["campo_semantico"] = df["definicao_pt"].apply(categorize_word)

    # Cross-tabulation
    ct = pd.crosstab(df["campo_semantico"], df["lingua_origem"])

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
    ax.set_title(
        "Distribuição de Origens por Campo Semântico",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Língua de Origem")
    ax.set_ylabel("Campo Semântico")
    plt.tight_layout()
    plt.savefig(output_dir / "clusters_semanticos_heatmap.png")
    plt.close()
    logger.info("Salvo: clusters_semanticos_heatmap.png")

    # Também salva a tabela cruzada como CSV
    ct.to_csv(output_dir / "clusters_semanticos_tabela.csv")
    logger.info("Salvo: clusters_semanticos_tabela.csv")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Top palavras por língua
# ─────────────────────────────────────────────────────────────────────────────

def show_top_words_per_language(df: pd.DataFrame, top_n: int = 10, output_dir: Path = FINAL_DIR):
    """Para cada língua, lista as Top-N palavras com maior similaridade semântica."""
    output_dir.mkdir(parents=True, exist_ok=True)

    df_valid = df.dropna(subset=["similaridade_semantica"]).copy()
    df_valid["similaridade_semantica"] = pd.to_numeric(df_valid["similaridade_semantica"], errors="coerce")

    results = {}
    for lang in sorted(df_valid["lingua_origem"].unique()):
        lang_df = df_valid[df_valid["lingua_origem"] == lang]
        top = lang_df.nlargest(top_n, "similaridade_semantica")[
            ["palavra_pt", "palavra_estrangeira", "similaridade_semantica", "distancia_fonetica"]
        ]
        results[lang] = top

    # Salva como CSV consolidado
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

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Distância fonética
    fon = pd.to_numeric(df["distancia_fonetica"], errors="coerce").dropna()
    if len(fon) > 0:
        axes[0].hist(fon, bins=50, color="#4C72B0", edgecolor="white", alpha=0.8)
        axes[0].set_xlabel("Distância Fonética (PanPhon)")
        axes[0].set_ylabel("Frequência")
        axes[0].set_title("Distribuição das Distâncias Fonéticas", fontweight="bold")
        axes[0].axvline(fon.median(), color="red", linestyle="--", label=f"Mediana: {fon.median():.2f}")
        axes[0].legend()

    # Similaridade semântica
    sem = pd.to_numeric(df["similaridade_semantica"], errors="coerce").dropna()
    if len(sem) > 0:
        axes[1].hist(sem, bins=50, color="#DD8452", edgecolor="white", alpha=0.8)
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
# Pipeline completo de análise
# ─────────────────────────────────────────────────────────────────────────────

def run_full_analysis(
    dataset_path: Path = FINAL_DATASET_CSV,
    output_dir: Path = FINAL_DIR,
):
    """Executa todas as análises e gera os gráficos."""
    df = load_final_dataset(dataset_path)

    print("\n📊 Gerando análises e visualizações...")

    print("  1/5 — Distribuição de línguas de origem...")
    plot_language_distribution(df, output_dir)

    print("  2/5 — Scatter: fonética vs. semântica...")
    plot_phonetic_vs_semantic(df, output_dir)

    print("  3/5 — Clusters por campo semântico...")
    plot_semantic_clusters(df, output_dir)

    print("  4/5 — Top palavras por língua...")
    top_words = show_top_words_per_language(df, output_dir=output_dir)

    print("  5/5 — Distribuição de scores...")
    plot_score_distributions(df, output_dir)

    # Estatísticas resumidas
    print("\n" + "=" * 60)
    print("📈 ESTATÍSTICAS RESUMIDAS")
    print("=" * 60)
    print(f"  Total de palavras PT analisadas: {len(df)}")
    print(f"  Línguas de origem identificadas: {df['lingua_origem'].nunique()}")

    fon = pd.to_numeric(df["distancia_fonetica"], errors="coerce")
    sem = pd.to_numeric(df["similaridade_semantica"], errors="coerce")
    print(f"  Distância fonética — média: {fon.mean():.2f}, mediana: {fon.median():.2f}")
    print(f"  Sim. semântica     — média: {sem.mean():.4f}, mediana: {sem.median():.4f}")
    print(f"  Top-3 línguas:")
    for lang, count in df["lingua_origem"].value_counts().head(3).items():
        print(f"    {lang}: {count} palavras ({count / len(df) * 100:.1f}%)")

    print(f"\n  Gráficos salvos em: {output_dir}")
    print("✅ Análise concluída.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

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
