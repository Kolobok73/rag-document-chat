"""Настройки приложения (читаются из переменных окружения / .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Подгружаем .env, если он есть рядом с проектом.
load_dotenv()


@dataclass
class Settings:
    # --- LLM (любой OpenAI-совместимый endpoint) ---
    # По умолчанию — локальный Ollama (бесплатно, без ключей).
    # Для OpenAI: LLM_BASE_URL=https://api.openai.com/v1, LLM_API_KEY=sk-...
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "ollama")
    llm_model: str = os.getenv("LLM_MODEL", "llama3.2")

    # --- Эмбеддинги (локальная модель sentence-transformers) ---
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )

    # --- Разбиение текста и поиск ---
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "4"))


settings = Settings()
