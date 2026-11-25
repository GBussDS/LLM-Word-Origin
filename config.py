"""
Configurações centrais do projeto de Descoberta Etimológica via Deep Learning.

Todos os paths, modelos, hiperparâmetros e constantes ficam aqui
para facilitar ajustes sem mexer no código dos módulos.
"""

import sentencepiece  # Deve ser importado antes de qualquer lib C no Windows para evitar Access Violation
from pathlib import Path

# =============================================================================
# Paths
# =============================================================================

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FINAL_DIR = DATA_DIR / "final"
MODELS_DIR = PROJECT_ROOT / "models"

# Arquivos de dados intermediários
PT_WORDS_CSV = PROCESSED_DIR / "pt_unknown_origin.csv"
PT_UNKNOWN_CLEAN_CSV = PROCESSED_DIR / "pt_unknown_clean.csv"
FOREIGN_WORDS_CSV = PROCESSED_DIR / "foreign_words.csv"
PHONETIC_RESULTS_CSV = PROCESSED_DIR / "phonetic_top10.csv"
SEMANTIC_RESULTS_CSV = PROCESSED_DIR / "semantic_results.csv"
BENCHMARK_CSV = PROCESSED_DIR / "benchmark_known_origin.csv"
BENCHMARK_NEG_CSV = PROCESSED_DIR / "benchmark_negative_controls.csv"
FINAL_DATASET_CSV = FINAL_DIR / "etymology_final_dataset.csv"
FINAL_DATASET_XLSX = FINAL_DIR / "etymology_final_dataset.xlsx"
EXPERIMENTS_DIR = FINAL_DIR / "experiments"
RERANKER_MODEL_PATH = MODELS_DIR / "etymology_reranker.pt"

# Embeddings cache
EMBEDDINGS_CACHE_DIR = PROCESSED_DIR / "embeddings_cache"

# =============================================================================
# Downloads — Kaikki.org JSONL
# =============================================================================

# URL do dump de Português (Wiktionary PT processado pelo Wiktextract)
KAIKKI_PT_URL = "https://kaikki.org/dictionary/Portuguese/kaikki.org-dictionary-Portuguese.jsonl"
KAIKKI_PT_FILE = RAW_DIR / "kaikki_portuguese.jsonl"

# URL do dump global (todos os idiomas)
KAIKKI_ALL_URL = "https://kaikki.org/dictionary/raw-wiktextract-data.jsonl"
KAIKKI_ALL_FILE = RAW_DIR / "kaikki_all_languages.jsonl"

# =============================================================================
# Filtros de Etimologia (para palavras PT de origem desconhecida)
# =============================================================================

ETYMOLOGY_FILTER_TERMS = [
    "desconhecida",
    "obscura",
    "incerta",
    "origem incerta",
    "etimologia desconhecida",
    "etimologia obscura",
    "origem desconhecida",
    "origem obscura",
    "étimo obscuro",
    "étimo desconhecido",
    "unknown origin",
    "uncertain origin",
    "obscure origin",
]

# =============================================================================
# Línguas-Alvo (Dataset Estrangeiro)
# =============================================================================

TARGET_LANGUAGES = {
    # Europeias
    "Latin",
    "Spanish",
    "Arabic",
    "French",
    "Dutch",
    "Italian",
    "German",
    "English",
    # Africanas (dumps disponíveis no Kaikki.org)
    "Yoruba",
    "Ewe",
    # Indígenas (dump disponível no Kaikki.org)
    "Old Tupi",
    # Bantu adicionais sem dump dedicado no Kaikki.org (mantidas no mapeamento abaixo):
    # "Kimbundu", "Umbundu", "Kikongo", "Chokwe", "Fon"
}

# Mapeamento de línguas → família de modelo
LANGUAGE_FAMILIES = {
    # Europeias → XLM-RoBERTa
    "Latin": "european",
    "Spanish": "european",
    "Arabic": "european",
    "French": "european",
    "Dutch": "european",
    "Italian": "european",
    "German": "european",
    "English": "european",
    # Africanas → AfroXLMR (fine-tuned do XLM-R, ainda entende PT)
    "Yoruba": "african",
    "Kimbundu": "african",
    "Kikongo": "african",
    "Kongo": "african",
    "Umbundu": "african",
    "Chokwe": "african",
    "Fon": "african",
    "Ewe": "african",
    # Indígenas → encoder contrastivo unificado sobre definições
    "Old Tupi": "indigenous",
}

# Classes gramaticais ruidosas excluídas na limpeza de lemas
SKIP_POS = {
    "affix",
    "prefix",
    "suffix",
    "infix",
    "interfix",
    "circumfix",
    "character",
    "symbol",
    "punct",
    "letter",
    "phrase",
    "proverb",
    "contraction",
}

# =============================================================================
# Mapeamento e Normalização de Línguas (para validação/benchmark)
# =============================================================================

LANGUAGE_NAME_MAP = {
    # Variações em Português → Inglês Canônico (usado nos datasets Kaikki/Wiktextract)
    "espanhol": "Spanish",
    "spanish": "Spanish",
    "latim": "Latin",
    "latin": "Latin",
    "latim vulgar": "Latin",
    "latim tardio": "Latin",
    "latim medieval": "Latin",
    "árabe": "Arabic",
    "arabe": "Arabic",
    "arabic": "Arabic",
    "árabe egípcio": "Arabic",
    "arabe egipcio": "Arabic",
    "francês": "French",
    "frances": "French",
    "french": "French",
    "francês antigo": "French",
    "frances antigo": "French",
    "holandês": "Dutch",
    "holandes": "Dutch",
    "dutch": "Dutch",
    "italiano": "Italian",
    "italian": "Italian",
    "alemão": "German",
    "alemao": "German",
    "german": "German",
    "inglês": "English",
    "ingles": "English",
    "english": "English",
    "iorubá": "Yoruba",
    "ioruba": "Yoruba",
    "yoruba": "Yoruba",
    "quimbundo": "Kimbundu",
    "kimbundu": "Kimbundu",
    "umbundo": "Umbundu",
    "umbundu": "Umbundu",
    "quicongo": "Kikongo",
    "kikongo": "Kikongo",
    "kongo": "Kongo",
    "chokwe": "Chokwe",
    "fon": "Fon",
    "ewe": "Ewe",
    "old tupi": "Old Tupi",
    "tupi antigo": "Old Tupi",
    "tupi": "Old Tupi",
    "old french": "French",
    "middle french": "French",
    "old spanish": "Spanish",
    "vulgar latin": "Latin",
    "late latin": "Latin",
    "medieval latin": "Latin",
    "new latin": "Latin",
    "ecclesiastical latin": "Latin",
    "andalusian arabic": "Arabic",
    "galaico-português": "Portuguese",
    "galaico-portugues": "Portuguese",
    "português": "Portuguese",
    "portugues": "Portuguese",
    "portuguese": "Portuguese",
    "galego": "Galician",
    "galician": "Galician",
    "catalão antigo": "Catalan",
    "catalao antigo": "Catalan",
    "catalan": "Catalan",
    "somali": "Somali",
    "sámi setentrional": "Northern Sami",
    "sami setentrional": "Northern Sami",
    "northern sami": "Northern Sami",
    "nheengatu": "Nheengatu",
    "língua geral amazônica": "Nheengatu",
    "lingua geral amazonica": "Nheengatu",
    "mirandês": "Mirandese",
    "mirandes": "Mirandese",
    "mirandese": "Mirandese",
    "hebraico": "Hebrew",
    "hebrew": "Hebrew",
    "crioulo cabo-verdiano": "Cape Verdean Creole",
    "kabuverdianu": "Cape Verdean Creole",
    "oriá": "Odia",
    "oria": "Odia",
    "odia": "Odia",
}


def normalize_language_name(name: str) -> str:
    """
    Normaliza o nome de uma língua para a forma canônica (em inglês),
    facilitando a comparação entre 'origem_imediata' e 'lingua_origem'.
    """
    if not name:
        return ""
    cleaned = name.strip().lower()
    return LANGUAGE_NAME_MAP.get(cleaned, name.strip().title())


# =============================================================================
# Modelos de Embeddings
# =============================================================================

# Encoder semântico contrastivo unificado (para comparações sobre definições)
CONTRASTIVE_SEMANTIC_MODEL = "intfloat/multilingual-e5-base"

# Versões 'base' por padrão para caber na GTX 1650 (4GB VRAM)
EMBEDDING_MODELS = {
    "european": "xlm-roberta-base",
    "african": "Davlan/afro-xlmr-base",
    "indigenous": CONTRASTIVE_SEMANTIC_MODEL,
}

# Versões 'large' (opcional — usar com FP16 e batch 1)
EMBEDDING_MODELS_LARGE = {
    "european": "xlm-roberta-large",
    "african": "Davlan/afro-xlmr-large",
    "indigenous": CONTRASTIVE_SEMANTIC_MODEL,
}

# Usar modelos large? (requer FP16, batch 1)
USE_LARGE_MODELS = False

# =============================================================================
# Hardware e Performance
# =============================================================================

# Detecção automática de GPU / Hardware
DEVICE = "cuda"
USE_FP16 = True  # FP16 na GPU GTX 1650

# Batch sizes
EMBEDDING_BATCH_SIZE = 64
PHONETIC_BATCH_SIZE = 1000  # Comparações fonéticas são CPU-bound

# =============================================================================
# Fonética
# =============================================================================

# Top-K candidatas fonéticas para passar à etapa semântica
PHONETIC_TOP_K = 10
PHONETIC_TOP_K_PER_LANG = 25
PHONETIC_COARSE_PER_LANG = 220
PHONETIC_TOP_K_PER_LANG = 30
PHONETIC_COARSE_PER_LANG = 260

# =============================================================================
# Score Combinado (desativado por padrão)
# =============================================================================

USE_COMBINED_SCORE = False

# Pesos do score combinado (quando ativado)
# score = ALPHA * (1 - distancia_fonetica_normalizada) + BETA * similaridade_semantica
ALPHA = 0.5  # Peso fonético
BETA = 0.5   # Peso semântico

# =============================================================================
# Validação
# =============================================================================

# Palavras de validação com origem conhecida (para medir accuracy)
VALIDATION_WORDS = {
    "samba": {"origin": "Kimbundu", "foreign_word": "semba"},
    "moleque": {"origin": "Kimbundu", "foreign_word": "mu'leke"},
    "acarajé": {"origin": "Yoruba", "foreign_word": "àkàrà"},
    "dendê": {"origin": "Kimbundu", "foreign_word": "ndende"},
    "quitanda": {"origin": "Kimbundu", "foreign_word": "kitanda"},
    "fubá": {"origin": "Kimbundu", "foreign_word": "fuba"},
    "caçula": {"origin": "Kimbundu", "foreign_word": "kasule"},
    "mocambo": {"origin": "Kimbundu", "foreign_word": "mukambu"},
    "quiabo": {"origin": "Kimbundu", "foreign_word": "ki'ngombo"},
    "vatapá": {"origin": "Yoruba", "foreign_word": "ehba-tapa"},
    "banguela": {"origin": "Kimbundu", "foreign_word": "mbangala"},
    "cachimbo": {"origin": "Kimbundu", "foreign_word": "kixima"},
    "berimbau": {"origin": "Kimbundu", "foreign_word": "mbirimbau"},
    "marimbondo": {"origin": "Kimbundu", "foreign_word": "maribondo"},
    "cafuné": {"origin": "Kimbundu", "foreign_word": "kifumate"},
    "canjica": {"origin": "Kimbundu", "foreign_word": "kanjika"},
    "jiló": {"origin": "Kimbundu", "foreign_word": "jilóó"},
    "maxixe": {"origin": "Kimbundu", "foreign_word": "maxixi"},
    "senzala": {"origin": "Kimbundu", "foreign_word": "sanzala"},
    "farofa": {"origin": "Portuguese", "foreign_word": "farofa"},  # Controle negativo
}

# =============================================================================
# Epitran — Mapeamento de línguas para códigos Epitran
# =============================================================================

EPITRAN_LANG_CODES = {
    "Portuguese": "por-Latn",
    "Spanish": "spa-Latn",
    "French": "fra-Latn",
    "Italian": "ita-Latn",
    "German": "deu-Latn",
    "Dutch": "nld-Latn",
    "English": "eng-Latn",
    "Arabic": "ara-Arab",
    "Yoruba": "yor-Latn",
    # Kimbundu, Umbundu, Kikongo, etc. — Epitran pode não suportar diretamente.
    # Nestes casos, IPA do Kaikki é a única fonte.
}

# =============================================================================
# Logging
# =============================================================================

import logging

LOG_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
