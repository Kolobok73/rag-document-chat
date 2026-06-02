"""Векторное хранилище для поиска похожих фрагментов.

По умолчанию использует FAISS (IndexFlatIP по нормализованным векторам =
косинусная близость). Если faiss не установлен, переключается на
запасную реализацию на numpy, чтобы проект всегда работал.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    import faiss  # type: ignore

    _HAS_FAISS = True
except Exception:  # pragma: no cover - зависит от окружения
    _HAS_FAISS = False


@dataclass
class Chunk:
    text: str
    source: str


@dataclass
class VectorStore:
    dim: int
    _chunks: list[Chunk] = field(default_factory=list)
    _index: object = field(default=None, init=False)
    _matrix: np.ndarray | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if _HAS_FAISS:
            self._index = faiss.IndexFlatIP(self.dim)

    def add(self, embeddings: np.ndarray, chunks: list[Chunk]) -> None:
        embeddings = np.asarray(embeddings, dtype="float32")
        if len(embeddings) != len(chunks):
            raise ValueError("Число векторов и фрагментов должно совпадать")
        self._chunks.extend(chunks)
        if _HAS_FAISS:
            self._index.add(embeddings)
        else:
            self._matrix = (
                embeddings
                if self._matrix is None
                else np.vstack([self._matrix, embeddings])
            )

    def search(self, query: np.ndarray, k: int = 4) -> list[tuple[Chunk, float]]:
        if not self._chunks:
            return []
        query = np.asarray(query, dtype="float32").reshape(1, -1)
        k = min(k, len(self._chunks))
        if _HAS_FAISS:
            scores, idx = self._index.search(query, k)
            pairs = zip(idx[0], scores[0])
        else:
            sims = (self._matrix @ query[0])
            top = np.argsort(-sims)[:k]
            pairs = ((i, sims[i]) for i in top)
        return [(self._chunks[i], float(score)) for i, score in pairs]

    def __len__(self) -> int:
        return len(self._chunks)
