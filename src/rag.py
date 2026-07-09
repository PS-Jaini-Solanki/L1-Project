import logging
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from src.utils import Config
from src.loader import load_documents
from src.splitter import split_documents
from src.embeddings import create_embeddings
from src.vector_store import FaissVectorStore
from src.retriever import DocRetriever
from src.llm import GroqLLM
from src.prompt import get_prompt_template
from src.web_search import web_search_serpapi

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, str], None]


class PyDocRAG:
    """Orchestrator for the full RAG pipeline.

    Heavy resources (embeddings, vector store wrapper, LLM client) are
    expected to be created **once** and injected here — the Streamlit
    ``@st.cache_resource`` layer handles that.
    """

    def __init__(
        self,
        config: Config,
        embeddings=None,
        llm: Optional[GroqLLM] = None,
    ):
        self.config = config
        self.embeddings = embeddings or create_embeddings()
        self.vector_store = FaissVectorStore(
            store_path=self.config.vector_store_path,
            embeddings=self.embeddings,
        )
        self.llm = llm or GroqLLM(
            api_key=self.config.groq_api_key,
            model_name=self.config.model_name,
        )
        self.prompt_template = get_prompt_template()
        logger.info("PyDocRAG initialised (model=%s)", self.config.model_name)

    # ------------------------------------------------------------------
    # FAISS management
    # ------------------------------------------------------------------

    def _build_store(
        self, progress_callback: Optional[ProgressCallback] = None
    ) -> FAISS:
        if progress_callback:
            progress_callback(10, "📄 Loading Python documentation files …")
        documents = load_documents(self.config.docs_path)
        logger.info("Loaded %d raw documents", len(documents))

        if progress_callback:
            progress_callback(30, "✂️ Splitting documents into chunks …")
        chunks = split_documents(
            documents,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        logger.info("Split into %d chunks (size=%d, overlap=%d)",
                     len(chunks), self.config.chunk_size, self.config.chunk_overlap)

        if progress_callback:
            progress_callback(60, "🧠 Encoding chunks & building FAISS index …")
        store = self.vector_store.build(chunks)

        if progress_callback:
            progress_callback(90, "✅ FAISS index built successfully")
        return store

    def _load_or_build_store(
        self,
        rebuild: bool = False,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> FAISS:
        if rebuild or not self.vector_store.exists():
            logger.info("Building FAISS index (rebuild=%s, exists=%s)",
                        rebuild, self.vector_store.exists())
            return self._build_store(progress_callback=progress_callback)

        try:
            if progress_callback:
                progress_callback(20, "📂 Loading existing FAISS index …")
            return self.vector_store.load()
        except Exception as exc:
            logger.error("Failed to load FAISS index — rebuilding. Error: %s", exc, exc_info=True)
            return self._build_store(progress_callback=progress_callback)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def answer(
        self,
        query: str,
        rebuild: bool = False,
        progress_callback: Optional[ProgressCallback] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> tuple[str, List[Dict[str, str]], List[Document], float]:
        """Run the full RAG pipeline and return (answer, sources, chunks, elapsed)."""
        start = time.time()

        # 1 — Load / build FAISS
        faiss_store = self._load_or_build_store(
            rebuild=rebuild, progress_callback=progress_callback,
        )

        # 2 — Retrieve
        if progress_callback:
            progress_callback(70, "🔍 Retrieving relevant chunks …")
        retriever = DocRetriever(vector_store=faiss_store, top_k=self.config.top_k)
        retrieved_chunks = retriever.retrieve(query)

        if not retrieved_chunks:
            logger.warning("No chunks retrieved for query: '%s'", query)
            # Try web fallback if configured
            if self.config.serpapi_key:
                logger.info("Attempting web search fallback via SerpAPI")
                web_docs = web_search_serpapi(query, api_key=self.config.serpapi_key, num_results=self.config.top_k)
                if web_docs:
                    retrieved_chunks = web_docs
                else:
                    elapsed = time.time() - start
                    return (
                        "I couldn't find this information in the provided Python documentation.",
                        [],
                        [],
                        elapsed,
                    )
            else:
                elapsed = time.time() - start
                return (
                    "I couldn't find this information in the provided Python documentation.",
                    [],
                    [],
                    elapsed,
                )

        # If we have scored results, check min_score threshold and optionally fallback
        has_score = any(isinstance(chunk.metadata.get("score", None), (int, float)) for chunk in retrieved_chunks)
        if has_score:
            best_score = max(float(chunk.metadata.get("score", 0.0)) for chunk in retrieved_chunks)
            logger.info("Best retrieval score: %s", best_score)
            if best_score < getattr(self.config, "min_score", 0.2):
                logger.info("Top score below min_score=%s — attempting web fallback if available", self.config.min_score)
                if self.config.serpapi_key:
                    web_docs = web_search_serpapi(query, api_key=self.config.serpapi_key, num_results=self.config.top_k)
                    if web_docs:
                        retrieved_chunks = web_docs
                    else:
                        elapsed = time.time() - start
                        return (
                            "I couldn't find this information in the provided Python documentation.",
                            [],
                            [],
                            elapsed,
                        )
                else:
                    elapsed = time.time() - start
                    return (
                        "I couldn't find this information in the provided Python documentation.",
                        [],
                        [],
                        elapsed,
                    )

        # 3 — Build prompt
        context = "\n\n-----\n\n".join(
            "Source: {filename} ({folder})\n{content}".format(
                filename=chunk.metadata.get('filename', 'unknown'),
                folder=chunk.metadata.get('folder', 'unknown'),
                content=chunk.page_content,
            )
            for chunk in retrieved_chunks
        )

        if chat_history:
            history_text = "\n".join(
                f"User: {turn['content']}" if turn['role'] == 'user' else f"Assistant: {turn['content']}"
                for turn in chat_history[-10:]
            )
        else:
            history_text = "(no prior conversation)"

        prompt = self.prompt_template.format(
            context=context,
            question=query,
            chat_history=history_text,
        )
        logger.info(
            "Prompt built — context_length=%d chars, history_turns=%d",
            len(context),
            len(chat_history or []),
        )

        # 4 — Generate
        if progress_callback:
            progress_callback(85, "🤖 Generating answer with Groq …")
        answer = self.llm.generate(prompt, chat_history=chat_history)

        # 5 — Prepare sources
        sources = [
            {
                "filename": chunk.metadata.get("filename", "unknown"),
                "folder": chunk.metadata.get("folder", "unknown"),
                "chunk_number": idx + 1,
            }
            for idx, chunk in enumerate(retrieved_chunks)
        ]

        elapsed = time.time() - start
        logger.info("Answer generated in %.2fs — answer_length=%d chars", elapsed, len(answer))

        if progress_callback:
            progress_callback(100, "✅ Done")

        return answer, sources, retrieved_chunks, elapsed
