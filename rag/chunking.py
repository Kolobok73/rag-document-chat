"""Разбиение длинного текста на перекрывающиеся фрагменты (чанки)."""
from __future__ import annotations

import re


def _normalize(text: str) -> str:
    # Схлопываем лишние пробелы и пустые строки.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Разбить текст на фрагменты ~chunk_size символов с перекрытием overlap.

    Разбиваем по абзацам и склеиваем их в чанки, чтобы не рвать предложения
    посередине. Слишком длинные абзацы режем по символам.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap должен быть меньше chunk_size")

    text = _normalize(text)
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= chunk_size:
            current = f"{current}\n{para}".strip()
        else:
            if current:
                chunks.append(current)
            if len(para) <= chunk_size:
                current = para
            else:
                # Длинный абзац режем по символам с перекрытием.
                start = 0
                while start < len(para):
                    chunks.append(para[start : start + chunk_size])
                    start += chunk_size - overlap
                current = ""
    if current:
        chunks.append(current)

    # Добавляем перекрытие между соседними чанками (хвост предыдущего).
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-overlap:]
            overlapped.append(f"{tail} {chunks[i]}".strip())
        chunks = overlapped

    return chunks
