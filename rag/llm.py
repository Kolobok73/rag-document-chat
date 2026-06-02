"""Клиент LLM (любой OpenAI-совместимый endpoint: OpenAI, Ollama, OpenRouter, ...)."""
from __future__ import annotations

from typing import Protocol


class LLM(Protocol):
    """Интерфейс LLM (для подмены в тестах)."""

    def chat(self, system: str, user: str) -> str: ...


class OpenAICompatibleLLM:
    """Обёртка над openai SDK с настраиваемым base_url."""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def chat(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.1,
        )
        return resp.choices[0].message.content or ""
