"""Эмбеддинги текста через fastembed (ONNX) — быстро, легко, без torch."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Интерфейс эмбеддера (позволяет подменять модель в тестах)."""

    def embed(self, texts: list[str]) -> np.ndarray: ...


class FastEmbedEmbedder:
    """Локальные эмбеддинги на базе fastembed/onnxruntime.

    Не требует torch — модель скачивается один раз и работает на CPU.
    """

    def __init__(self, model_name: str) -> None:
        # Ленивый импорт, чтобы тесты на заглушках не тянули зависимость.
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(list(self.model.embed(texts)), dtype="float32")
        # Нормализуем, чтобы скалярное произведение в FAISS = косинусная близость.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).astype("float32")
