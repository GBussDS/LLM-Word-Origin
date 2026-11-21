"""Configuração global do pytest — garante ordem segura de imports no Windows."""

import sentencepiece  # noqa: F401  # Deve vir antes de pandas/numpy/torch no Windows
