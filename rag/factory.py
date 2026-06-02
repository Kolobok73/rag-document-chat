"""Сборка пайплайна из настроек (.env)."""
from __future__ import annotations

from rag.config import settings
from rag.embeddings import SentenceTransformerEmbedder
from rag.llm import OpenAICompatibleLLM
from rag.pipeline import RAGPipeline


def build_pipeline() -> RAGPipeline:
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    llm = OpenAICompatibleLLM(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
    )
    return RAGPipeline(
        embedder=embedder,
        llm=llm,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        top_k=settings.top_k,
    )
