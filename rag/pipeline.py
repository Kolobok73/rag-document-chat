"""RAG-пайплайн: индексация документов и ответы на вопросы по ним."""
from __future__ import annotations

from dataclasses import dataclass

from rag.chunking import chunk_text
from rag.embeddings import Embedder
from rag.llm import LLM
from rag.vector_store import Chunk, VectorStore

SYSTEM_PROMPT = (
    "Ты — ассистент, который отвечает на вопросы СТРОГО по предоставленному "
    "контексту из документов пользователя. Отвечай на языке вопроса. "
    "Если в контексте нет ответа — честно скажи, что в документах нет этой "
    "информации, и не выдумывай факты."
)


@dataclass
class Answer:
    text: str
    sources: list[Chunk]


class RAGPipeline:
    """Связывает эмбеддер, векторное хранилище и LLM."""

    def __init__(
        self,
        embedder: Embedder,
        llm: LLM,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        top_k: int = 4,
    ) -> None:
        self.embedder = embedder
        self.llm = llm
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.store: VectorStore | None = None

    def add_document(self, text: str, source: str) -> int:
        """Разбить документ на чанки, посчитать эмбеддинги и добавить в индекс."""
        pieces = chunk_text(text, self.chunk_size, self.chunk_overlap)
        if not pieces:
            return 0
        embeddings = self.embedder.embed(pieces)
        if self.store is None:
            self.store = VectorStore(dim=embeddings.shape[1])
        chunks = [Chunk(text=p, source=source) for p in pieces]
        self.store.add(embeddings, chunks)
        return len(pieces)

    def retrieve(self, question: str) -> list[tuple[Chunk, float]]:
        if self.store is None or len(self.store) == 0:
            return []
        query_emb = self.embedder.embed([question])[0]
        return self.store.search(query_emb, self.top_k)

    def ask(self, question: str) -> Answer:
        """Найти релевантные фрагменты и сгенерировать ответ LLM."""
        hits = self.retrieve(question)
        if not hits:
            return Answer(
                text="Сначала загрузите хотя бы один документ.", sources=[]
            )

        context_blocks = []
        for i, (chunk, _score) in enumerate(hits, start=1):
            context_blocks.append(f"[Фрагмент {i}] (источник: {chunk.source})\n{chunk.text}")
        context = "\n\n".join(context_blocks)

        user_prompt = (
            f"Контекст из документов:\n\n{context}\n\n"
            f"Вопрос: {question}\n\n"
            "Ответь, опираясь только на контекст выше."
        )
        answer_text = self.llm.chat(SYSTEM_PROMPT, user_prompt)
        return Answer(text=answer_text, sources=[c for c, _ in hits])
