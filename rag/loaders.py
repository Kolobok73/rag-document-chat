"""Загрузка документов: извлечение текста из PDF и текстовых файлов."""
from __future__ import annotations

import io
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


def extract_pdf_text(data: bytes) -> str:
    """Извлечь текст из PDF (передаётся как байты)."""
    reader = PdfReader(io.BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def extract_text(data: bytes, filename: str) -> str:
    """Извлечь текст из файла по его имени (определяет тип по расширению)."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return extract_pdf_text(data)
    if suffix in {".txt", ".md"}:
        return data.decode("utf-8", errors="ignore")
    raise ValueError(
        f"Неподдерживаемый формат: {suffix}. "
        f"Поддерживаются: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
    )


def load_file(path: str | Path) -> str:
    """Загрузить документ с диска и вернуть его текст."""
    path = Path(path)
    return extract_text(path.read_bytes(), path.name)
