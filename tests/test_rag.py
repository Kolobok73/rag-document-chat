"""Тесты RAG-пайплайна.

Не требуют ни torch, ни сети: эмбеддер и LLM подменяются заглушками,
поэтому проверяется именно логика (разбиение, индексация, поиск, сборка ответа).
"""
from __future__ import annotations

import numpy as np

from rag.chunking import chunk_text
from rag.loaders import extract_text
from rag.pipeline import RAGPipeline

# Небольшой фиксированный словарь -> детерминированные эмбеддинги (bag-of-words).
VOCAB = ["отпуск", "дней", "заявление", "питон", "модель", "данные"]


class FakeEmbedder:
    """Считает вектор по частоте ключевых слов и нормализует его."""

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            low = t.lower()
            v = np.array([low.count(w) for w in VOCAB], dtype="float32")
            norm = np.linalg.norm(v)
            if norm > 0:
                v = v / norm
            vecs.append(v)
        return np.vstack(vecs).astype("float32")


class FakeLLM:
    """Возвращает первый фрагмент контекста — достаточно, чтобы проверить связку."""

    def chat(self, system: str, user: str) -> str:
        return f"ОТВЕТ на основе контекста. {user[:60]}"


def test_chunking_splits_and_overlaps():
    text = "\n\n".join(f"Это абзац номер {i}, в нём есть текст." for i in range(20))
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)  # с учётом перекрытия


def test_extract_text_from_txt():
    data = "Привет мир".encode("utf-8")
    assert extract_text(data, "note.txt") == "Привет мир"


def test_pipeline_retrieves_relevant_chunk():
    pipe = RAGPipeline(embedder=FakeEmbedder(), llm=FakeLLM(), chunk_size=200, top_k=1)
    pipe.add_document(
        "Ежегодный отпуск составляет 28 дней. Заявление подаётся заранее.",
        source="hr.txt",
    )
    pipe.add_document(
        "Питон — язык программирования. Модель обучается на данные.",
        source="tech.txt",
    )

    hits = pipe.retrieve("Сколько дней отпуск?")
    assert hits, "Должен найтись хотя бы один фрагмент"
    best_chunk, score = hits[0]
    assert best_chunk.source == "hr.txt"
    assert score > 0


def test_pipeline_ask_returns_answer_and_sources():
    pipe = RAGPipeline(embedder=FakeEmbedder(), llm=FakeLLM(), top_k=2)
    pipe.add_document("Отпуск 28 дней. Заявление за две недели.", source="hr.txt")

    answer = pipe.ask("Когда подавать заявление на отпуск?")
    assert "ОТВЕТ" in answer.text
    assert len(answer.sources) >= 1
    assert answer.sources[0].source == "hr.txt"


def test_ask_without_documents():
    pipe = RAGPipeline(embedder=FakeEmbedder(), llm=FakeLLM())
    answer = pipe.ask("любой вопрос")
    assert answer.sources == []
