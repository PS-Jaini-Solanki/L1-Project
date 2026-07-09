"""PyDoc AI — Streamlit frontend with cached resources and conversation memory."""

# pyrefly: ignore [missing-import]
import streamlit as st
import logging

from src.rag import PyDocRAG
from src.embeddings import create_embeddings
from src.llm import GroqLLM
from src.utils import load_env, setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cached resource factories — each runs ONCE per Streamlit server session.
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="🧠 Loading embedding model …")
def get_embeddings():
    """Load the HuggingFace embedding model exactly once."""
    logger.info("Cache miss — creating embedding model")
    return create_embeddings()


@st.cache_resource(show_spinner="⚡ Connecting to Groq …")
def get_llm(api_key: str, model_name: str):
    """Create the Groq LLM client exactly once."""
    logger.info("Cache miss — creating Groq LLM client")
    return GroqLLM(api_key=api_key, model_name=model_name)


@st.cache_resource(show_spinner="🔧 Initializing RAG pipeline …")
def get_rag_pipeline(_embeddings, _llm, config_hash: str):
    """Build the PyDocRAG orchestrator exactly once.

    ``_embeddings`` and ``_llm`` are prefixed with ``_`` so Streamlit
    skips hashing them (they're unhashable objects).  ``config_hash``
    ensures the cache is busted when config values change.
    """
    logger.info("Cache miss — creating PyDocRAG pipeline")
    config = load_env()
    return PyDocRAG(config=config, embeddings=_embeddings, llm=_llm)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


def main() -> None:
    setup_logging()
    config = load_env()

    st.set_page_config(
        page_title="PyDoc AI",
        page_icon="🐍",
        layout="wide",
    )

    # ---- Sidebar ----
    st.sidebar.title("🐍 PyDoc AI")
    st.sidebar.caption("Python Documentation Assistant")
    st.sidebar.markdown("---")

    if st.sidebar.button("🔄 Rebuild Vector Database"):
        st.session_state["rebuild_index"] = True

    if st.sidebar.button("🗑️ Clear Chat History"):
        st.session_state["history"] = []
        st.rerun()

    # Show session stats in sidebar
    history = st.session_state.get("history", [])
    user_turns = sum(1 for h in history if h["role"] == "user")
    st.sidebar.markdown("---")
    st.sidebar.metric("Questions asked", user_turns)

    # ---- Initialize cached resources ----
    embeddings = get_embeddings()
    llm = get_llm(config.groq_api_key, config.model_name)
    config_hash = f"{config.docs_path}|{config.model_name}|{config.chunk_size}|{config.chunk_overlap}"
    rag = get_rag_pipeline(embeddings, llm, config_hash)

    # ---- Session state ----
    if "history" not in st.session_state:
        st.session_state["history"] = []

    # ---- Header ----
    st.title("🐍 PyDoc AI")
    st.write("Ask questions about the **official Python documentation**. I remember our conversation!")

    # ---- Render chat history ----
    for entry in st.session_state["history"]:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])

    # ---- Chat input ----
    query = st.chat_input("Ask a question about Python …")

    if query and query.strip():
        query = query.strip()

        # Show user message immediately
        with st.chat_message("user"):
            st.markdown(query)

        # Run the RAG pipeline
        with st.chat_message("assistant"):
            with st.spinner("Thinking …"):
                try:
                    response, sources, chunks, elapsed = rag.answer(
                        query=query,
                        rebuild=st.session_state.get("rebuild_index", False),
                        chat_history=st.session_state["history"],
                    )
                    st.session_state["rebuild_index"] = False

                    # Display answer
                    st.markdown(response)
                    st.caption(f"⏱️ Response generated in {elapsed:.2f}s")

                    # Display sources
                    if sources:
                        with st.expander("📚 Source Files"):
                            seen = set()
                            for src in sources:
                                key = (src["filename"], src["folder"])
                                if key not in seen:
                                    seen.add(key)
                                    st.write(
                                        f"- **{src['filename']}** | Folder: `{src['folder']}` | Chunk #{src['chunk_number']}"
                                    )

                    # Display retrieved chunks
                    if chunks:
                        with st.expander("🔍 Retrieved Chunks"):
                            for idx, chunk in enumerate(chunks, start=1):
                                st.markdown(f"**Chunk {idx}**")
                                st.code(chunk.page_content[:500], language="text")
                                st.caption(
                                    f"Source: {chunk.metadata.get('filename')} | "
                                    f"Folder: {chunk.metadata.get('folder')}"
                                )

                    # Update session history
                    st.session_state["history"].append({"role": "user", "content": query})
                    st.session_state["history"].append({"role": "assistant", "content": response})

                except Exception as error:
                    logger.error("RAG pipeline error: %s", error, exc_info=True)
                    st.error(f"❌ Error: {error}")


if __name__ == "__main__":
    main()
