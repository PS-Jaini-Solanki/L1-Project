import streamlit as st
from typing import Callable

from src.rag import PyDocRAG
from src.utils import load_env, setup_logging


def main() -> None:
    setup_logging()
    config = load_env()

    st.set_page_config(page_title="PyDoc AI", layout="wide")
    st.sidebar.title("PyDoc AI")
    st.sidebar.caption("Python Documentation Assistant")
    st.sidebar.markdown("### Settings")
    st.sidebar.write(f"**Model:** {config.model_name}")
    st.sidebar.write(f"**Docs path:** {config.docs_path}")

    if "history" not in st.session_state:
        st.session_state.history = []

    if st.sidebar.button("Rebuild Vector Database"):
        st.session_state["rebuild_index"] = True

    st.title("PyDoc AI")
    st.write("Ask questions about the official Python documentation.")

    with st.form(key="query_form", clear_on_submit=False):
        query = st.text_input("Your question", placeholder="What is the Python GIL?", key="query")
        submit_button = st.form_submit_button("Ask")

    if submit_button and query.strip():
        progress_bar = st.sidebar.progress(0)
        status_text = st.sidebar.empty()

        def progress_callback(progress: int, message: str) -> None:
            progress_bar.progress(progress)
            status_text.text(message)

        try:
            rag = PyDocRAG(config=config)
            response, sources, chunks, elapsed = rag.answer(
                query=query.strip(),
                rebuild=st.session_state.get("rebuild_index", False),
                progress_callback=progress_callback,
            )
            st.session_state.rebuild_index = False
            st.session_state.history.append({"role": "user", "content": query.strip()})
            st.session_state.history.append({"role": "assistant", "content": response})
            progress_bar.progress(100)
            status_text.empty()

        except Exception as error:
            progress_bar.empty()
            status_text.empty()
            st.error(str(error))
            response = ""
            sources = []
            chunks = []

    if st.session_state.history:
        st.markdown("---")
        st.subheader("Chat History")
        for entry in st.session_state.history:
            if entry["role"] == "user":
                st.markdown(f"**You:** {entry['content']}")
            else:
                st.markdown(f"**Assistant:** {entry['content']}")

    if "response" in locals() and response:
        st.markdown("---")
        st.subheader("Answer")
        st.write(response)
        st.caption(f"Response generated in {elapsed:.2f} seconds")

        if sources:
            with st.expander("Source Files"):
                unique_sources = []
                for source in sources:
                    if source not in unique_sources:
                        unique_sources.append(source)
                for source in unique_sources:
                    st.write(
                        f"- **{source['filename']}** | Folder: {source['folder']} | Chunk: {source['chunk_number']}"
                    )

        if chunks:
            with st.expander("Retrieved Chunks"):
                for idx, chunk in enumerate(chunks, start=1):
                    st.markdown(f"**Chunk {idx}**")
                    st.write(chunk.page_content)
                    st.caption(
                        f"Source: {chunk.metadata.get('filename')} | Folder: {chunk.metadata.get('folder')}"
                    )

if __name__ == "__main__":
    main()
