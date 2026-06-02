"""Веб-интерфейс RAG-чата по документам (Streamlit)."""
from __future__ import annotations

import streamlit as st

from rag.config import settings
from rag.factory import build_pipeline
from rag.loaders import extract_text

st.set_page_config(page_title="Чат по документам (RAG)", page_icon="📄")


@st.cache_resource(show_spinner="Загружаю модель эмбеддингов...")
def get_pipeline():
    """Пайплайн создаётся один раз и кэшируется между перезапусками скрипта."""
    return build_pipeline()


def main() -> None:
    st.title("📄 Чат по документам (RAG)")
    st.caption(
        "Загрузите PDF/TXT/MD, дождитесь индексации — и задавайте вопросы. "
        "Ответы строятся только по содержимому ваших документов."
    )

    pipeline = get_pipeline()

    # --- Боковая панель: загрузка документов и настройки ---
    with st.sidebar:
        st.header("Документы")
        files = st.file_uploader(
            "Загрузите файлы (PDF, TXT, MD)",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if st.button("Проиндексировать", type="primary", disabled=not files):
            indexed = st.session_state.setdefault("indexed_files", set())
            total_chunks = 0
            for f in files:
                if f.name in indexed:
                    continue
                text = extract_text(f.getvalue(), f.name)
                n = pipeline.add_document(text, source=f.name)
                total_chunks += n
                indexed.add(f.name)
            st.success(f"Готово. Добавлено фрагментов: {total_chunks}")

        if st.session_state.get("indexed_files"):
            st.write("**Проиндексировано:**")
            for name in st.session_state["indexed_files"]:
                st.write(f"• {name}")

        st.divider()
        st.caption(
            f"LLM: `{settings.llm_model}`  \n"
            f"Endpoint: `{settings.llm_base_url}`  \n"
            f"Эмбеддинги: `{settings.embedding_model.split('/')[-1]}`"
        )

    # --- История чата ---
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # --- Ввод вопроса ---
    question = st.chat_input("Спросите что-нибудь по документам...")
    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if not st.session_state.get("indexed_files"):
                answer_text = "Сначала загрузите и проиндексируйте документ слева."
                st.warning(answer_text)
            else:
                try:
                    with st.spinner("Ищу ответ в документах..."):
                        answer = pipeline.ask(question)
                    answer_text = answer.text
                    st.markdown(answer_text)
                    if answer.sources:
                        with st.expander("Источники"):
                            for i, chunk in enumerate(answer.sources, start=1):
                                st.markdown(f"**{i}. {chunk.source}**")
                                st.text(chunk.text[:500])
                except Exception as exc:  # noqa: BLE001 - показываем понятную ошибку
                    answer_text = (
                        "Не удалось получить ответ от LLM. Проверьте, что сервер "
                        "модели запущен (например, Ollama), а в .env указана модель, "
                        "которая помещается в память (например, `llama3.2:1b`).\n\n"
                        f"Детали: {exc}"
                    )
                    st.error(answer_text)
        st.session_state["messages"].append(
            {"role": "assistant", "content": answer_text}
        )


if __name__ == "__main__":
    main()
