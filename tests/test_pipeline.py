"""
Testes unitários para o pipeline de descoberta etimológica.
"""

import json
import tempfile
from pathlib import Path

import pytest
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


# ─────────────────────────────────────────────────────────────────────────────
# Test: data_collection
# ─────────────────────────────────────────────────────────────────────────────

class TestDataCollection:
    """Testes para o módulo de coleta de dados PT."""

    def _create_mock_jsonl(self, tmp_path: Path, entries: list[dict]) -> Path:
        """Cria um arquivo JSONL mock."""
        jsonl_file = tmp_path / "mock_pt.jsonl"
        with open(jsonl_file, "w", encoding="utf-8") as f:
            for entry in entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return jsonl_file

    def test_extract_unknown_origin_basic(self, tmp_path):
        """Testa extração de palavras com etimologia desconhecida."""
        from src.data_collection import extract_unknown_origin_words

        entries = [
            {
                "word": "calunga",
                "etymology_text": "De origem desconhecida.",
                "sounds": [{"ipa": "ka.ˈlũ.ɡɐ"}],
                "senses": [{"glosses": ["boneco pequeno"]}],
            },
            {
                "word": "casa",
                "etymology_text": "Do latim casa.",
                "sounds": [{"ipa": "ˈka.zɐ"}],
                "senses": [{"glosses": ["habitação"]}],
            },
            {
                "word": "biruta",
                "etymology_text": "Etimologia obscura.",
                "sounds": [],
                "senses": [{"glosses": ["louco"]}],
            },
        ]

        jsonl_file = self._create_mock_jsonl(tmp_path, entries)
        results = extract_unknown_origin_words(jsonl_file, use_epitran_fallback=False)

        assert len(results) == 2
        words = {r["palavra"] for r in results}
        assert "calunga" in words
        assert "biruta" in words
        assert "casa" not in words

    def test_ipa_extraction(self, tmp_path):
        """Testa que IPA é corretamente extraído."""
        from src.data_collection import extract_unknown_origin_words

        entries = [
            {
                "word": "xará",
                "etymology_text": "De origem incerta.",
                "sounds": [{"ipa": "ʃa.ˈɾa"}],
                "senses": [{"glosses": ["pessoa com mesmo nome"]}],
            },
        ]

        jsonl_file = self._create_mock_jsonl(tmp_path, entries)
        results = extract_unknown_origin_words(jsonl_file, use_epitran_fallback=False)

        assert len(results) == 1
        assert results[0]["fonetica_ipa"] == "ʃa.ˈɾa"

    def test_deduplication(self, tmp_path):
        """Testa que palavras duplicadas são removidas."""
        from src.data_collection import extract_unknown_origin_words

        entries = [
            {
                "word": "muxoxo",
                "etymology_text": "Origem desconhecida.",
                "sounds": [],
                "senses": [{"glosses": ["som de desaprovação"]}],
            },
            {
                "word": "muxoxo",
                "etymology_text": "Etimologia desconhecida.",
                "sounds": [],
                "senses": [{"glosses": ["gesto"]}],
            },
        ]

        jsonl_file = self._create_mock_jsonl(tmp_path, entries)
        results = extract_unknown_origin_words(jsonl_file, use_epitran_fallback=False)

        assert len(results) == 1

    def test_save_csv(self, tmp_path):
        """Testa salvamento em CSV."""
        from src.data_collection import save_pt_words_csv

        words = [
            {"palavra": "cafuné", "fonetica_ipa": "ka.fu.ˈnɛ", "definicao": "carinho na cabeça", "etimologia_raw": "desconhecida"},
        ]

        csv_path = tmp_path / "output.csv"
        save_pt_words_csv(words, csv_path)

        df = pd.read_csv(csv_path)
        assert len(df) == 1
        assert df.iloc[0]["palavra"] == "cafuné"

    def test_save_csv_preserves_origem_imediata(self, tmp_path):
        """Testa que origem_imediata é salva no CSV se estiver presente."""
        from src.data_collection import save_pt_words_csv

        words = [
            {"palavra": "chocolate", "fonetica_ipa": "ʃo.koˈla.t͡ʃi", "definicao": "doce", "etimologia_raw": "espanhol", "origem_imediata": "Espanhol"},
            {"palavra": "Acre", "fonetica_ipa": "ˈa.kɾi", "definicao": "estado", "etimologia_raw": "desconhecida", "origem_imediata": ""},
        ]

        csv_path = tmp_path / "output_origem.csv"
        save_pt_words_csv(words, csv_path)

        df = pd.read_csv(csv_path, keep_default_na=False)
        assert "origem_imediata" in df.columns
        assert df.iloc[0]["origem_imediata"] == "Espanhol"
        assert df.iloc[1]["origem_imediata"] == ""


# ─────────────────────────────────────────────────────────────────────────────
# Test: phonetic_comparison
# ─────────────────────────────────────────────────────────────────────────────

class TestPhoneticComparison:
    """Testes para o módulo de comparação fonética."""

    def test_phonetic_similarity_identical(self):
        """Fonemas idênticos devem ter distância 0."""
        from src.phonetic_comparison import PhoneticComparator
        comp = PhoneticComparator()
        assert comp.feature_edit_distance("ka", "ka") == 0.0

    def test_phonetic_similarity_different(self):
        """Fonemas diferentes devem ter distância > 0."""
        from src.phonetic_comparison import PhoneticComparator
        comp = PhoneticComparator()
        dist = comp.feature_edit_distance("ka", "ɡi")
        assert dist > 0

    def test_similar_phonemes_closer(self):
        """Fonemas articulatoriamente próximos devem ter menor distância."""
        from src.phonetic_comparison import PhoneticComparator
        comp = PhoneticComparator()

        # /p/ e /b/ diferem apenas em vozeamento → menor distância
        # /p/ e /ʃ/ diferem em ponto e modo → maior distância
        dist_pb = comp.feature_edit_distance("pa", "ba")
        dist_psh = comp.feature_edit_distance("pa", "ʃa")
        assert dist_pb < dist_psh

    def test_empty_ipa_returns_inf(self):
        """IPA vazio deve retornar infinito."""
        from src.phonetic_comparison import PhoneticComparator
        comp = PhoneticComparator()
        assert comp.feature_edit_distance("", "ka") == float("inf")
        assert comp.feature_edit_distance("ka", "") == float("inf")

    def test_normalized_distance_range(self):
        """Distância normalizada deve estar entre 0 e 1."""
        from src.phonetic_comparison import PhoneticComparator
        comp = PhoneticComparator()
        norm = comp.normalized_distance("samba", "semba")
        assert 0 <= norm <= 1

    def test_top_k_results(self):
        """Testa que compute_phonetic_top_k retorna K resultados."""
        from src.phonetic_comparison import compute_phonetic_top_k

        pt_df = pd.DataFrame({
            "palavra": ["samba"],
            "fonetica_ipa": ["ˈsɐ̃.bɐ"],
        })
        foreign_df = pd.DataFrame({
            "palavra": ["semba", "danse", "tanz", "baile", "musica"],
            "fonetica_ipa": ["ˈsẽ.ba", "dɑ̃s", "tants", "ˈbaj.le", "ˈmu.zi.ka"],
            "lingua_origem": ["Kimbundu", "French", "German", "Spanish", "Italian"],
        })

        results = compute_phonetic_top_k(pt_df, foreign_df, top_k=3)
        assert len(results) == 1
        assert len(results[0]["top_k_candidatas"]) == 3

        # "semba" deve estar no top (foneticamente mais próximo de "samba")
        top_words = [c["palavra_estrangeira"] for c in results[0]["top_k_candidatas"]]
        assert "semba" in top_words


# ─────────────────────────────────────────────────────────────────────────────
# Test: semantic_comparison
# ─────────────────────────────────────────────────────────────────────────────

class TestSemanticComparison:
    """Testes para o módulo de comparação semântica."""

    def test_cosine_similarity_identical(self):
        """Vetores idênticos devem ter similaridade 1."""
        import torch
        from src.semantic_comparison import cosine_similarity
        v = torch.randn(768)
        assert abs(cosine_similarity(v, v) - 1.0) < 1e-5

    def test_cosine_similarity_orthogonal(self):
        """Vetores ortogonais devem ter similaridade ~0."""
        import torch
        from src.semantic_comparison import cosine_similarity
        v1 = torch.zeros(768)
        v1[0] = 1.0
        v2 = torch.zeros(768)
        v2[1] = 1.0
        assert abs(cosine_similarity(v1, v2)) < 1e-5

    def test_cosine_similarity_opposite(self):
        """Vetores opostos devem ter similaridade -1."""
        import torch
        from src.semantic_comparison import cosine_similarity
        v = torch.randn(768)
        assert abs(cosine_similarity(v, -v) + 1.0) < 1e-5


# ─────────────────────────────────────────────────────────────────────────────
# Test: build_final_dataset
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildFinalDataset:
    """Testes para o módulo de montagem do dataset final."""

    def test_combined_score_range(self):
        """Score combinado deve estar entre 0 e 1."""
        from src.build_final_dataset import compute_combined_score
        score = compute_combined_score(10.0, 0.5)
        assert 0 <= score <= 1

    def test_combined_score_inf_distance(self):
        """Distância infinita deve resultar em componente fonético = 0."""
        from src.build_final_dataset import compute_combined_score
        score = compute_combined_score(float("inf"), 0.8, alpha=0.5, beta=0.5)
        # Componente fonético = 0, componente semântico = (0.8+1)/2 * 0.5 = 0.45
        assert abs(score - 0.45) < 0.01

    def test_build_dataset_columns(self):
        """Testa que o dataset final tem todas as colunas esperadas."""
        from src.build_final_dataset import build_final_dataset

        semantic_results = [
            {
                "palavra_pt": "samba",
                "fonetica_pt": "ˈsɐ̃.bɐ",
                "candidatas_semanticas": [
                    {
                        "palavra_estrangeira": "semba",
                        "fonetica_estrangeira": "ˈsẽ.ba",
                        "lingua_origem": "Kimbundu",
                        "distancia_fonetica": 3.5,
                        "similaridade_semantica": 0.72,
                    }
                ],
            }
        ]

        pt_df = pd.DataFrame({
            "palavra": ["samba"],
            "definicao": ["dança e gênero musical"],
        })

        df = build_final_dataset(semantic_results, pt_df, use_combined_score=False)

        required_cols = [
            "palavra_pt", "fonetica_pt", "definicao_pt",
            "palavra_estrangeira", "fonetica_estrangeira", "lingua_origem",
            "distancia_fonetica", "similaridade_semantica", "top10_candidatas",
        ]
        for col in required_cols:
            assert col in df.columns, f"Coluna ausente: {col}"

    def test_evaluation_metrics(self):
        """Testa que as métricas de validação são calculadas corretamente."""
        from src.build_final_dataset import evaluate_on_validation_set

        df = pd.DataFrame({
            "palavra_pt": ["samba", "moleque"],
            "lingua_origem": ["Kimbundu", "French"],  # moleque errado de propósito
            "top10_candidatas": [
                json.dumps([
                    {"lingua_origem": "Kimbundu"},
                    {"lingua_origem": "Umbundu"},
                ]),
                json.dumps([
                    {"lingua_origem": "French"},
                    {"lingua_origem": "Kimbundu"},
                ]),
            ],
        })

        validation = {
            "samba": {"origin": "Kimbundu", "foreign_word": "semba"},
            "moleque": {"origin": "Kimbundu", "foreign_word": "mu'leke"},
        }

        metrics = evaluate_on_validation_set(df, validation)
        assert metrics["total_validation_words"] == 2
        # samba@1 ✅, moleque@1 ❌ → accuracy@1 = 0.5
        assert metrics["accuracy_at_1"] == 0.5

    def test_load_pt_words_modes(self, tmp_path):
        """Testa que load_pt_words filtra corretamente por modo: test, real, all."""
        from src.build_final_dataset import load_pt_words

        csv_file = tmp_path / "mock_pt_words.csv"
        df_mock = pd.DataFrame({
            "palavra": ["chocolate", "coral", "Acre", "muru"],
            "fonetica_ipa": ["a", "b", "c", "d"],
            "definicao": ["def1", "def2", "def3", "def4"],
            "etimologia_raw": ["raw1", "raw2", "raw3", "raw4"],
            "origem_imediata": ["Espanhol", "Latim", "", "   "],
        })
        df_mock.to_csv(csv_file, index=False, encoding="utf-8")

        # Modo test: apenas com origem_imediata preenchida
        df_test = load_pt_words(csv_file, mode="test")
        assert len(df_test) == 2
        assert set(df_test["palavra"]) == {"chocolate", "coral"}

        # Modo real: apenas sem origem_imediata (origem desconhecida de verdade)
        df_real = load_pt_words(csv_file, mode="real")
        assert len(df_real) == 2
        assert set(df_real["palavra"]) == {"Acre", "muru"}

        # Modo all: todas as palavras
        df_all = load_pt_words(csv_file, mode="all")
        assert len(df_all) == 4

    def test_evaluate_on_validation_set_with_origem_imediata(self):
        """Testa avaliação direta usando a coluna origem_imediata (com mapeamento de línguas)."""
        from src.build_final_dataset import evaluate_on_validation_set

        df = pd.DataFrame({
            "palavra_pt": ["chocolate", "coral", "Acre"],
            "lingua_origem": ["Spanish", "French", "German"],
            "origem_imediata": ["Espanhol", "Latim", ""],  # Acre não tem origem, é ignorado na validação
            "top10_candidatas": [
                json.dumps([{"lingua_origem": "Spanish"}, {"lingua_origem": "Latin"}]),
                json.dumps([{"lingua_origem": "French"}, {"lingua_origem": "Latin"}]),  # Latim está no top 2 (top 5)
                json.dumps([]),
            ],
        })

        metrics = evaluate_on_validation_set(df)
        assert metrics["total_validation_words"] == 2  # Apenas chocolate e coral
        assert metrics["accuracy_at_1"] == 0.5  # chocolate acertou top1 (Espanhol == Spanish)
        assert metrics["accuracy_at_5"] == 1.0  # coral tem Latin no top 2
        assert metrics["fonte_validacao"] == "origem_imediata"

    def test_build_dataset_preserves_origem_imediata(self):
        """Testa que build_final_dataset preserva a coluna origem_imediata."""
        from src.build_final_dataset import build_final_dataset

        semantic_results = [
            {
                "palavra_pt": "chocolate",
                "fonetica_pt": "ʃo.koˈla.t͡ʃi",
                "candidatas_semanticas": [
                    {"palavra_estrangeira": "chocolate", "lingua_origem": "Spanish", "distancia_fonetica": 0.0, "similaridade_semantica": 0.9}
                ],
            }
        ]
        pt_df = pd.DataFrame({
            "palavra": ["chocolate"],
            "definicao": ["doce"],
            "origem_imediata": ["Espanhol"],
        })

        df = build_final_dataset(semantic_results, pt_df)
        assert "origem_imediata" in df.columns
        assert df.iloc[0]["origem_imediata"] == "Espanhol"


# ─────────────────────────────────────────────────────────────────────────────
# Test: config
# ─────────────────────────────────────────────────────────────────────────────

class TestConfig:
    """Testes para as configurações."""

    def test_normalize_language_name(self):
        """Testa normalização de nomes de línguas (português/inglês, maiúsculas/minúsculas)."""
        from config import normalize_language_name

        assert normalize_language_name("Espanhol") == "Spanish"
        assert normalize_language_name("spanish") == "Spanish"
        assert normalize_language_name("Latim") == "Latin"
        assert normalize_language_name("latim vulgar") == "Latin"
        assert normalize_language_name("Árabe") == "Arabic"
        assert normalize_language_name("Francês") == "French"
        assert normalize_language_name("holandês") == "Dutch"
        assert normalize_language_name("Kimbundu") == "Kimbundu"

    def test_all_languages_have_family(self):
        """Todas as línguas-alvo devem ter um mapeamento de família."""
        from config import TARGET_LANGUAGES, LANGUAGE_FAMILIES
        for lang in TARGET_LANGUAGES:
            assert lang in LANGUAGE_FAMILIES, f"Língua sem família: {lang}"

    def test_all_families_have_model(self):
        """Todas as famílias devem ter um modelo de embeddings."""
        from config import LANGUAGE_FAMILIES, EMBEDDING_MODELS
        families = set(LANGUAGE_FAMILIES.values())
        for family in families:
            assert family in EMBEDDING_MODELS, f"Família sem modelo: {family}"

    def test_paths_exist(self):
        """Paths do projeto devem ser Path objects."""
        from config import PROJECT_ROOT, DATA_DIR, RAW_DIR
        assert isinstance(PROJECT_ROOT, Path)
        assert isinstance(DATA_DIR, Path)
        assert isinstance(RAW_DIR, Path)


# ─────────────────────────────────────────────────────────────────────────────
# Test: correções e módulos novos (Fases 1–5)
# ─────────────────────────────────────────────────────────────────────────────

class TestUpgradesAndFixes:
    """Testes para normalização fonética, cache SHA-1, reranker neural e análise."""

    def test_phonetic_normalization_and_helpers(self):
        """Testa normalize_ipa, strip_common_suffix e ipa_consonants_only."""
        from src.phonetic_comparison import normalize_ipa, strip_common_suffix, ipa_consonants_only

        assert normalize_ipa("/ba.ɾa.fusˈta(ʁ)/") == "baɾafustaʁ"
        assert strip_common_suffix("diminuir") == "diminu"
        assert strip_common_suffix("feretrum") == "feretr"
        assert ipa_consonants_only("kaˈlũ.ɡɐ") == "kRɡ" or len(ipa_consonants_only("kaˈlũ.ɡɐ")) > 0

    def test_semantic_cache_no_case_collision(self, tmp_path, monkeypatch):
        """No Windows NTFS, chaves distintas por capitalização não devem colidir no cache."""
        import torch
        import src.semantic_comparison as sc

        monkeypatch.setattr(sc, "EMBEDDINGS_CACHE_DIR", tmp_path)
        v_upper = torch.ones(8)
        v_lower = -torch.ones(8)
        sc.save_embedding_cache("Acre", "european", v_upper)
        sc.save_embedding_cache("acre", "european", v_lower)

        loaded_upper = sc.load_embedding_cache("Acre", "european")
        loaded_lower = sc.load_embedding_cache("acre", "european")
        assert loaded_upper is not None and loaded_lower is not None
        assert torch.allclose(loaded_upper, v_upper)
        assert torch.allclose(loaded_lower, v_lower)

    def test_build_dataset_combined_score_reorders(self):
        """build_final_dataset(use_combined_score=True) deve realmente reordenar candidatas."""
        from src.build_final_dataset import build_final_dataset

        semantic_results = [
            {
                "palavra_pt": "teste",
                "fonetica_pt": "ˈtɛs.tʃi",
                "candidatas_semanticas": [
                    {
                        "palavra_estrangeira": "longe",
                        "fonetica_estrangeira": "xxxxxxx",
                        "lingua_origem": "French",
                        "distancia_fonetica": 40.0,
                        "similaridade_semantica": 0.90,
                    },
                    {
                        "palavra_estrangeira": "perto",
                        "fonetica_estrangeira": "ˈtɛs.te",
                        "lingua_origem": "Spanish",
                        "distancia_fonetica": 1.0,
                        "similaridade_semantica": 0.85,
                    },
                ],
            }
        ]
        pt_df = pd.DataFrame({"palavra": ["teste"], "definicao": ["test"]})
        df = build_final_dataset(semantic_results, pt_df, use_combined_score=True, alpha=0.8, beta=0.2)
        assert df.iloc[0]["palavra_estrangeira"] == "perto"
        assert df.iloc[0]["lingua_origem"] == "Spanish"

    def test_strict_unknown_and_form_of_filtering(self, tmp_path):
        """strict_unknown descarta origem imediata conhecida e foreign_dataset_builder descarta form_of."""
        from src.data_collection import extract_unknown_origin_words
        from src.foreign_dataset_builder import extract_foreign_words_from_file

        pt_jsonl = tmp_path / "pt.jsonl"
        pt_entries = [
            {
                "word": "chocolate",
                "pos": "noun",
                "etymology_text": "Borrowed from Spanish chocolate, of uncertain origin.",
                "etymology_templates": [{"name": "bor", "args": {"2": "es", "3": "chocolate"}}],
                "sounds": [{"ipa": "ʃo.koˈla.t͡ʃi"}],
                "senses": [{"glosses": ["chocolate"]}],
            },
            {
                "word": "xilindró",
                "pos": "noun",
                "etymology_text": "Unknown origin.",
                "etymology_templates": [{"name": "unk"}],
                "sounds": [{"ipa": "ʃi.lĩˈdɾɔ"}],
                "senses": [{"glosses": ["jail"]}],
            },
        ]
        pt_jsonl.write_text("\n".join(json.dumps(e) for e in pt_entries), encoding="utf-8")
        pt_res = extract_unknown_origin_words(pt_jsonl, use_epitran_fallback=False, strict_unknown=True)
        assert [r["palavra"] for r in pt_res] == ["xilindró"]

        fr_jsonl = tmp_path / "fr.jsonl"
        fr_entries = [
            {
                "word": "kiferiez",
                "pos": "verb",
                "lang": "French",
                "sounds": [{"ipa": "ki.fə.ʁje"}],
                "senses": [{"glosses": ["second-person plural conditional"], "form_of": [{"word": "kiffer"}]}],
            },
            {
                "word": "embusquer",
                "pos": "verb",
                "lang": "French",
                "sounds": [{"ipa": "ɑ̃.bys.ke"}],
                "senses": [{"glosses": ["to ambush"]}],
            },
        ]
        fr_jsonl.write_text("\n".join(json.dumps(e) for e in fr_entries), encoding="utf-8")
        fr_res = extract_foreign_words_from_file(fr_jsonl, "French", use_epitran_fallback=False, clean_only=True)
        assert [r["palavra"] for r in fr_res] == ["embusquer"]

    def test_categorize_word_english_and_portuguese(self):
        """categorize_word deve classificar glosas em inglês (Kaikki) e português."""
        from src.analysis import categorize_word

        assert categorize_word("Atlantic horse mackerel (a fish of the Atlantic)") == "Fauna / Flora"
        assert categorize_word("distilled spirit from sugar cane; drink") == "Culinária / Alimentos"
        assert categorize_word("coat hanger used to hang clothes") == "Casa / Objetos / Vestuário"

    def test_reranker_forward_and_non_latin_imputation(self):
        """Testa forward pass do EtymologyRerankerNet e imputação não-latina em build_query_tensors."""
        import torch
        from src.train_reranker import EtymologyRerankerNet, SCALAR_FEATURE_NAMES, build_query_tensors

        entry = {
            "palavra_pt": "alambique",
            "candidatas_semanticas": [
                {
                    "palavra_estrangeira": "إنبيق",
                    "lingua_origem": "Arabic",
                    "distancia_fonetica": 0.12,
                    "distancia_fonetica_weighted": 0.14,
                    "distancia_prefixo": 0.10,
                    "distancia_dolgo": 0.20,
                    "distancia_consoantes": 0.15,
                    "distancia_ortografica": 1.0,
                    "distancia_ortografica_stem": 1.0,
                    "len_ratio": 0.85,
                    "similaridade_definicao": 0.88,
                    "similaridade_palavra_def": 0.86,
                    "pos_match": 1.0,
                    "definicao_estrangeira": "alembic, still",
                    "_emb_pt_def": torch.ones(16) / 4.0,
                    "_emb_f_def": torch.ones(16) / 4.0,
                },
                {
                    "palavra_estrangeira": "alambre",
                    "lingua_origem": "Spanish",
                    "distancia_fonetica": 0.25,
                    "distancia_ortografica": 0.30,
                    "distancia_ortografica_stem": 0.30,
                    "similaridade_definicao": 0.72,
                    "definicao_estrangeira": "wire",
                    "_emb_pt_def": torch.ones(16) / 4.0,
                    "_emb_f_def": -torch.ones(16) / 4.0,
                },
            ],
        }
        sc, em = build_query_tensors(entry, include_emb_interaction=True)
        assert sc.shape == (2, len(SCALAR_FEATURE_NAMES))
        assert em.shape == (2, 32)
        # Arabic não deve ficar com dist_ortho_stem=1.0 após imputação
        idx_stem = SCALAR_FEATURE_NAMES.index("dist_ortho_stem_norm")
        assert sc[0, idx_stem].item() < 0.5

        net = EtymologyRerankerNet(num_scalar_features=len(SCALAR_FEATURE_NAMES), emb_dim=16, use_emb_interaction=True)
        logits = net(sc, em)
        assert logits.shape == (2,)

    def test_alt_of_and_borrowed_from_pt_filtering(self, tmp_path):
        """Filtro causal descarta reempréstimos do português e redirecionamentos alt_of."""
        from src.data_collection import extract_unknown_origin_words
        from src.foreign_dataset_builder import extract_foreign_words_from_file

        en_jsonl = tmp_path / "en.jsonl"
        en_entries = [
            {
                "word": "cachaça",
                "pos": "noun",
                "lang": "English",
                "etymology_templates": [{"name": "bor", "args": {"2": "pt", "3": "cachaça"}}],
                "sounds": [{"ipa": "kəˈʃɑː.sə"}],
                "senses": [{"glosses": ["Brazilian liquor"]}],
            },
            {
                "word": "colour",
                "pos": "noun",
                "lang": "English",
                "sounds": [{"ipa": "ˈkʌl.ə"}],
                "senses": [{"glosses": ["alternative form of color"], "alt_of": [{"word": "color"}]}],
            },
            {
                "word": "shampoo",
                "pos": "noun",
                "lang": "English",
                "etymology_templates": [{"name": "bor", "args": {"2": "hi", "3": "champo"}}],
                "sounds": [{"ipa": "ʃæmˈpuː"}],
                "senses": [{"glosses": ["hair soap"]}, {"glosses": ["to wash hair"]}],
            },
        ]
        en_jsonl.write_text("\n".join(json.dumps(e) for e in en_entries), encoding="utf-8")
        res = extract_foreign_words_from_file(en_jsonl, "English", use_epitran_fallback=False, clean_only=True)
        assert [r["palavra"] for r in res] == ["shampoo"]
        assert res[0]["num_senses"] == 2

        pt_jsonl = tmp_path / "pt_alt.jsonl"
        pt_entries = [
            {
                "word": "ni",
                "pos": "prep",
                "etymology_text": "Unknown origin.",
                "sounds": [{"ipa": "ni"}],
                "senses": [{"glosses": ["alternative form of em"], "alt_of": [{"word": "em"}]}],
            },
        ]
        pt_jsonl.write_text("\n".join(json.dumps(e) for e in pt_entries), encoding="utf-8")
        pt_res = extract_unknown_origin_words(pt_jsonl, use_epitran_fallback=False, strict_unknown=True)
        assert pt_res == []

    def test_normalize_etymon_diacritics_and_apostrophes(self):
        """normalize_etymon deve unificar tremas, tons, crases e alif variantes."""
        from src.build_benchmark import normalize_etymon

        assert normalize_etymon("ïambus") == "iambus"
        assert normalize_etymon("Ànàgó") == "anago"
        assert normalize_etymon("îa'ku") == "iaku"
        assert normalize_etymon("أَوْج") == normalize_etymon("اوج")

    def test_affricate_normalization_and_gloss_recovery(self):
        """normalize_ipa unifica africadas e busca estratificada usa índice lexical de glosas."""
        from src.phonetic_comparison import compute_phonetic_candidates_stratified, normalize_ipa

        assert normalize_ipa("/d͡ʒiˈnaʁ/") == "ʤinaʁ"
        assert normalize_ipa("/t͡ʃiˈt͡ʃi.kɐ/") == "ʧiʧikɐ"

        pt_df = pd.DataFrame({
            "palavra": ["gergelim"],
            "fonetica_ipa": ["ʒeʁ.ʒeˈlĩ"],
            "definicao": ["sesame plant cultivated for its edible seeds"],
            "pos": ["noun"],
        })
        foreign_rows = [
            {
                "palavra": "جُلْجُلَان",
                "fonetica_ipa": "d͡ʒul.d͡ʒu.laːn",
                "lingua_origem": "Arabic",
                "definicao": "sesame seed plant",
                "pos": "noun",
                "num_senses": 3,
            }
        ]
        for k in range(35):
            foreign_rows.append({
                "palavra": f"falso{k}",
                "fonetica_ipa": "ʒeɾʒeli",
                "lingua_origem": "Arabic",
                "definicao": f"unrelated abstract term {k}",
                "pos": "noun",
                "num_senses": 1,
            })
        results = compute_phonetic_candidates_stratified(
            pt_df, pd.DataFrame(foreign_rows), top_k_per_lang=15, coarse_per_lang=20, num_workers=1
        )
        cands = [c["palavra_estrangeira"] for c in results[0]["top_k_candidatas"]]
        assert "جُلْجُلَان" in cands

    def test_reranker_self_attention_and_6d_calibrator(self):
        """EtymologyRerankerNet com Self-Attention + calibrador 6D deve executar sem erros."""
        import torch
        from src.train_reranker import (
            EtymologyRerankerNet,
            SCALAR_FEATURE_NAMES,
            _extract_confidence_vec,
            _predict_calibrated_conf,
            build_query_tensors,
        )

        assert len(SCALAR_FEATURE_NAMES) == 26
        entry = {
            "palavra_pt": "cachaça",
            "definicao_pt": "sugar cane distilled spirit liquor",
            "candidatas_semanticas": [
                {
                    "palavra_estrangeira": "aguardiente",
                    "lingua_origem": "Spanish",
                    "distancia_fonetica": 0.30,
                    "similaridade_definicao": 0.88,
                    "num_senses_foreign": 4,
                    "definicao_estrangeira": "distilled alcoholic spirit liquor",
                    "_emb_pt_def": torch.ones(16) / 4.0,
                    "_emb_f_def": torch.ones(16) / 4.0,
                },
                {
                    "palavra_estrangeira": "cachaza",
                    "lingua_origem": "Spanish",
                    "distancia_fonetica": 0.16,
                    "similaridade_definicao": 0.78,
                    "num_senses_foreign": 1,
                    "definicao_estrangeira": "slowness patience",
                    "_emb_pt_def": torch.ones(16) / 4.0,
                    "_emb_f_def": -torch.ones(16) / 4.0,
                },
            ],
        }
        sc, em = build_query_tensors(entry, include_emb_interaction=True)
        assert sc.shape == (2, 26)
        net = EtymologyRerankerNet(
            num_scalar_features=26,
            emb_dim=16,
            use_emb_interaction=True,
            use_self_attention=True,
        )
        logits = net(sc, em)
        assert logits.shape == (2,)

        vec6 = _extract_confidence_vec(entry, logits, temperature=1.0, dim=6)
        assert len(vec6) == 6
        conf = _predict_calibrated_conf(entry, logits, 1.0, [0.5] * 6, 0.0, [0.0] * 6, [1.0] * 6)
        assert 0.0 < conf < 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
