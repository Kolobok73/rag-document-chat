"""Эмбеддинги текста через локальную модель sentence-transformers."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Интерфейс эмбеддера (позволяет подменять модель в тестах)."""

    def embed(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Локальная модель эмбеддингов. torch импортируется лениво."""

    def __init__(self, model_name: str) -> None:
        # Ленивый импорт: тяжёлые зависимости (torch) подгружаются только
        # при реальном использовании, а не при импорте пакета.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,  # нормализация -> косинусная близость
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.astype("float32")
