import logging
import time
import streamlit as st

from src.rag import PyDocRAG
from src.embeddings import create_embeddings
from src.llm import GroqLLM
from src.utils import load_env, setup_logging

logger = logging.getLogger(__name__)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    * { font-family: 'Inter', -apple-system, sans-serif; }

    .stApp {
        background: linear-gradient(160deg, #dbeafe 0%, #bfdbfe 100%);
    }

    .main-header {
        text-align: center;
        padding: 1.5rem 0 0.5rem;
    }
    .main-header h1 {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #2563eb, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -1px;
    }
    .main-header .subtitle {
        color: #1e3a8a;
        font-size: 1rem;
        margin-top: 0.25rem;
    }

    .welcome-card {
        background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%);
        border: 1px solid #93c5fd;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(59, 130, 246, 0.15);
    }
    .welcome-card .logo { font-size: 4rem; margin-bottom: 0.5rem; }
    .welcome-card h2 { color: #1e3a8a; margin: 0.5rem 0; font-weight: 600; }
    .welcome-card p { color: #1e40af; margin: 0.5rem 0 1rem; font-size: 1rem; }
    .confidence-badge {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 0.5rem;
    }
    .confidence-high { background: #16a34a; color: #dcfce7; }
    .confidence-medium { background: #f59e0b; color: #fef3c7; }
    .confidence-low { background: #dc2626; color: #fee2e2; }
    .confidence-none { background: #64748b; color: #e2e8f0; }

    .source-card {
        background: #dbeafe;
        border: 1px solid #93c5fd;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin: 0.4rem 0;
        border-left: 3px solid #2563eb;
        transition: border-color 0.2s;
    }
    .source-card:hover { border-left-color: #3b82f6; }
    .source-card .src-name { color: #1d4ed8; font-weight: 500; font-size: 0.9rem; }
    .source-card .src-meta { color: #1e40af; font-size: 0.8rem; }
    .source-card .src-score { color: #2563eb; font-size: 0.75rem; }

    .stChatMessage { margin-bottom: 0.5rem !important; }

    .stChatMessage:has([data-testid="chatAvatarIcon-user"]) [data-testid="chatMessageContent"] {
        background: linear-gradient(180deg, #eff6ff 0%, #dbeafe 100%) !important;
        border: 1px solid #93c5fd !important;
        border-radius: 14px !important;
        padding: 1rem 1.25rem !important;
        color: #1e3a8a !important;
        box-shadow: 0 4px 16px rgba(59, 130, 246, 0.15) !important;
    }

    .stChatMessage:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="chatMessageContent"] {
        background: linear-gradient(180deg, #ffffff 0%, #e0f2fe 100%) !important;
        border: 1px solid #c7d2fe !important;
        border-left: 3px solid #2563eb !important;
        border-radius: 14px !important;
        padding: 1rem 1.25rem !important;
        color: #1e3a8a !important;
        box-shadow: 0 4px 16px rgba(59, 130, 246, 0.1) !important;
    }

    .stChatMessage:has([data-testid="chatAvatarIcon-user"]) [data-testid="chatMessageContent"] code,
    .stChatMessage:has([data-testid="chatAvatarIcon-user"]) [data-testid="chatMessageContent"] pre {
        color: #e2e8f0 !important;
    }
    .stChatMessage:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="chatMessageContent"] code,
    .stChatMessage:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="chatMessageContent"] pre {
        color: #1e293b !important;
    }
    .stChatMessage [data-testid="chatAvatarIcon"] {
        font-size: 1.5rem !important;
    }

    div[data-testid="InputInstructions"] { display: none !important; }

    .stChatInputContainer {
        border: 1px solid #334155 !important;
        border-radius: 12px !important;
        background: #1e293b !important;
        padding: 0.25rem !important;
    }
    .stChatInputContainer input {
        color: #e2e8f0 !important;
        background: transparent !important;
    }

    .sidebar-content { padding: 0.5rem 0; }
    .sidebar-content .model-badge {
        background: #334155;
        border-radius: 8px;
        padding: 0.5rem 0.75rem;
        margin: 0.25rem 0;
        font-size: 0.85rem;
        color: #cbd5e1;
    }
    .sidebar-content .stat-box {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.75rem;
        margin: 0.5rem 0;
        text-align: center;
    }
    .sidebar-content .stat-box .stat-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #facc15;
    }
    .sidebar-content .stat-box .stat-label {
        font-size: 0.8rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .typing-cursor { animation: blink 0.7s infinite; }
    @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0; } }

    footer { display: none !important; }
    #MainMenu { visibility: hidden; }
</style>
"""

SUGGESTIONS = [
    "What is a list comprehension?",
    "How do I use f-strings?",
    "Explain Python decorators",
    "What's the difference between a list and a tuple?",
    "How do I handle exceptions?",
]


def typewrite(text: str):
    for char in text:
        yield char
        time.sleep(0.01)


@st.cache_resource(show_spinner=False)
def get_embeddings():
    logger.info("Loading embedding model")
    return create_embeddings()


@st.cache_resource(show_spinner=False)
def get_llm(api_key: str, model_name: str):
    logger.info("Creating Groq LLM client")
    return GroqLLM(api_key=api_key, model_name=model_name)


@st.cache_resource(show_spinner=False)
def get_rag_pipeline(_embeddings, _llm, config_hash: str):
    logger.info("Creating PyDocRAG pipeline")
    config = load_env()
    return PyDocRAG(config=config, embeddings=_embeddings, llm=_llm)


def render_source_cards(sources):
    for src in sources:
        if not src.get("filename") or src.get("filename") == "unknown":
            continue
        st.markdown(
            f"""<div class="source-card">
                <div class="src-name">📄 {src['filename']}</div>
                <div class="src-meta">📁 {src.get('folder', '?')} · Chunk #{src.get('chunk_number', '?')}</div>
            </div>""",
            unsafe_allow_html=True,
        )


def main():
    setup_logging()
    config = load_env()

    st.set_page_config(
        page_title="PyDoc AI — Python Documentation Assistant",
        page_icon="🐍",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # ---- Initialize ----
    embeddings = get_embeddings()
    llm = get_llm(config.groq_api_key, config.model_name)
    config_hash = f"{config.docs_path}|{config.model_name}|{config.chunk_size}|{config.chunk_overlap}"
    rag = get_rag_pipeline(embeddings, llm, config_hash)

    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "rebuild_index" not in st.session_state:
        st.session_state["rebuild_index"] = False

    # ---- Sidebar ----
    with st.sidebar:
        st.markdown(
            """<div style="text-align:center;padding:1rem 0">
                <div style="font-size:3rem">🐍</div>
                <div style="font-size:1.3rem;font-weight:700;color:#64748b">PyDoc AI</div>
                <div style="font-size:0.8rem;color:#64748b">Python Documentation Assistant</div>
            </div>""",
            unsafe_allow_html=True,
        )

        st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Rebuild", use_container_width=True):
                st.session_state["rebuild_index"] = True
                st.rerun()
        with col2:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state["history"] = []
                st.rerun()

        st.markdown("---")

        history = st.session_state.get("history", [])
        user_turns = sum(1 for h in history if h["role"] == "user")

        st.markdown(
            f"""<div class="sidebar-content">
                <div class="stat-box">
                    <div class="stat-value">{user_turns}</div>
                    <div class="stat-label">Questions Asked</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value">{len(history) // 2}</div>
                    <div class="stat-label">Conversation Turns</div>
                </div>
            </div>""",
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown(
            f"""<div class="sidebar-content">
                <div class="model-badge">🤖 <strong>Model:</strong> {config.model_name}</div>
                <div class="model-badge">📚 <strong>Docs:</strong> Python 3.14</div>
            </div>""",
            unsafe_allow_html=True,
        )

        if config.serpapi_key:
            st.markdown(
                """<div class="model-badge" style="color:#86efac">🌐 Web Search: Active</div>""",
                unsafe_allow_html=True,
            )

    # ---- Header ----
    st.markdown(
        """<div class="main-header">
            <h1>🐍 PyDoc AI</h1>
            <div class="subtitle">Your intelligent guide to the official Python documentation</div>
        </div>""",
        unsafe_allow_html=True,
    )

    # ---- Welcome screen ----
    if not st.session_state["history"]:
        st.markdown(
            """<div class="welcome-card">
                <div class="logo">🐍</div>
                <h2>Hi, I'm PyDoc AI!</h2>
                <p>Ask me anything about Python — I'm powered by the official Python 3.14 documentation.<br>
                Try one of these to get started:</p>
            </div>""",
            unsafe_allow_html=True,
        )

        cols = st.columns(len(SUGGESTIONS))
        for i, suggestion in enumerate(SUGGESTIONS):
            with cols[i]:
                if st.button(suggestion, use_container_width=True, key=f"sug_{i}"):
                    st.session_state["pending_query"] = suggestion
                    st.rerun()

    # ---- Chat history ----
    for entry in st.session_state["history"]:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])

    # ---- Handle pending suggestion click ----
    pending = st.session_state.pop("pending_query", None)
    if pending:
        query = pending
    else:
        query = st.chat_input("Ask anything about Python ...")

    # ---- Process query ----
    if query and query.strip():
        query = query.strip()

        with st.chat_message("user", avatar="👤"):
            st.markdown(query)

        with st.chat_message("assistant", avatar="🐍"):
            placeholder = st.empty()

            try:
                response, sources, chunks, elapsed = rag.answer(
                    query=query,
                    rebuild=st.session_state.get("rebuild_index", False),
                    chat_history=st.session_state["history"],
                )
                st.session_state["rebuild_index"] = False

                confidence_data = {}
                if sources and "confidence" in sources[-1]:
                    confidence_data = sources.pop()

                # Typing effect
                placeholder.write_stream(typewrite(response))

                # Meta info row
                meta_parts = [f"⏱️ {elapsed:.2f}s"]
                if confidence_data:
                    label = confidence_data.get("confidence_label", "none")
                    meta_parts.append(
                        f'<span class="confidence-badge confidence-{label}">'
                        f"Confidence: {confidence_data.get('confidence', 0)}%</span>"
                    )
                if confidence_data.get("used_rag"):
                    meta_parts.append(
                        '<span class="confidence-badge confidence-medium">📖 RAG</span>'
                    )
                meta_html = " · ".join(meta_parts)
                st.markdown(f"<div style='font-size:0.8rem;color:#64748b;margin-top:0.5rem'>{meta_html}</div>", unsafe_allow_html=True)

                # Sources
                doc_sources = [s for s in sources if s.get("filename") and s.get("filename") != "unknown" and s.get("source_type") != "web"]
                web_sources = [s for s in sources if s.get("source_type") == "web"]

                if doc_sources:
                    with st.expander("📚 Documentation Sources", expanded=False):
                        render_source_cards(doc_sources)

                if web_sources:
                    with st.expander("🌐 Web Search Results", expanded=False):
                        render_source_cards(web_sources)

                st.session_state["history"].append({"role": "user", "content": query})
                st.session_state["history"].append({"role": "assistant", "content": response})

            except Exception as error:
                logger.error("RAG pipeline error: %s", error, exc_info=True)
                placeholder.markdown(
                    f"""<div style="color:#fca5a5;background:#7f1d1d;border:1px solid #dc2626;
                    border-radius:10px;padding:1rem;">
                    ❌ <strong>Error:</strong> {error}</div>""",
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
