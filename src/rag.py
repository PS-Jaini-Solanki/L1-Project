import logging
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from src.utils import Config
from src.loader import load_documents
from src.splitter import split_documents
from src.embeddings import create_embeddings
from src.vector_store import FaissVectorStore
from src.retriever import DocRetriever
from src.llm import GroqLLM
from src.prompt import get_rag_template, get_social_template
from src.web_search import web_search_serpapi

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, str], None]

SOCIAL_PATTERNS = [
    "hello", "hi", "hey", "greetings", "howdy",
    "good morning", "good afternoon", "good evening",
    "what's up", "sup", "how are you", "how's it going",
    "nice to meet you", "pleased to meet you",
    "thanks", "thank you", "thank you so much", "thanks a lot", "thx",
    "bye", "goodbye", "see you", "see ya", "take care",
    "good night", "later", "talk to you later",
    "who are you", "what can you do", "what are you",
    "tell me about yourself", "about yourself",
]

SOCIAL_SHORT = {"hello", "hi", "hey", "bye", "goodbye", "thanks", "thx", "howdy"}
SOCIAL_NEUTRAL = {"there", "you", "ya", "a", "so", "much", "lot", "very", "too"}


def _is_social_query(query: str) -> bool:
    q = query.lower().strip().rstrip("?!.,;:")
    words = q.split()

    for pattern in SOCIAL_PATTERNS:
        if q == pattern or q.startswith(pattern + " ") or q.startswith(pattern + "?"):
            return True

    if len(words) == 1 and words[0] in SOCIAL_SHORT:
        return True
    if len(words) == 2:
        w0, w1 = words[0], words[1]
        if w0 in SOCIAL_SHORT and w1 in SOCIAL_NEUTRAL:
            return True
        if w0 in SOCIAL_NEUTRAL and w1 in SOCIAL_SHORT:
            return True

    return False


def _compute_confidence(retrieved_chunks: List[Document]) -> Tuple[float, str]:
    if not retrieved_chunks:
        return 0.0, "none"

    scores = []
    for chunk in retrieved_chunks:
        score = chunk.metadata.get("score", None)
        if isinstance(score, (int, float)):
            scores.append(score)

    if not scores:
        return 0.0, "none"

    best = min(scores)
    confidence = max(0.0, min(100.0, (1.0 - best / 3.0) * 100.0))

    if confidence >= 70:
        label = "high"
    elif confidence >= 40:
        label = "medium"
    else:
        label = "low"

    return round(confidence, 1), label


class PyDocRAG:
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
        self.rag_template = get_rag_template()
        self.social_template = get_social_template()
        logger.info("PyDocRAG initialised (model=%s)", self.config.model_name)

    # ------------------------------------------------------------------
    # FAISS management
    # ------------------------------------------------------------------

    def _build_store(
        self, progress_callback: Optional[ProgressCallback] = None
    ) -> FAISS:
        if progress_callback:
            progress_callback(10, "📄 Loading Python documentation files ...")
        documents = load_documents(self.config.docs_path)
        logger.info("Loaded %d raw documents", len(documents))

        if progress_callback:
            progress_callback(30, "✂️ Splitting documents into chunks ...")
        chunks = split_documents(
            documents,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        logger.info("Split into %d chunks (size=%d, overlap=%d)",
                     len(chunks), self.config.chunk_size, self.config.chunk_overlap)

        if progress_callback:
            progress_callback(60, "🧠 Encoding chunks & building FAISS index ...")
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
                progress_callback(20, "📂 Loading existing FAISS index ...")
            return self.vector_store.load()
        except Exception as exc:
            logger.error("Failed to load FAISS index — rebuilding. Error: %s", exc, exc_info=True)
            return self._build_store(progress_callback=progress_callback)

    # ------------------------------------------------------------------
    # Retrieval with fallback
    # ------------------------------------------------------------------

    def _retrieve_with_fallback(self, query: str, faiss_store: FAISS) -> Tuple[List[Document], bool]:
        retriever = DocRetriever(vector_store=faiss_store, top_k=self.config.top_k)
        chunks = retriever.retrieve(query)

        if chunks:
            return chunks, False

        logger.warning("No chunks retrieved for: '%s'", query)
        if self.config.serpapi_key:
            logger.info("Trying web search fallback via SerpAPI")
            web_docs = web_search_serpapi(query, api_key=self.config.serpapi_key, num_results=self.config.top_k)
            if web_docs:
                return web_docs, True

        return [], False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def answer(
        self,
        query: str,
        rebuild: bool = False,
        progress_callback: Optional[ProgressCallback] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[str, List[Dict[str, str]], List[Document], float]:
        start = time.time()
        confidence = 0.0
        confidence_label = "none"
        used_rag = False

        # ---- SOCIAL QUICK-PATH ----
        if _is_social_query(query):
            logger.info("Social query detected — skipping RAG: '%s'", query)
            prompt = self.social_template.format(question=query)
            answer = self.llm.generate(prompt, chat_history=chat_history)
            elapsed = time.time() - start
            return answer, [], [], elapsed

        # ---- FULL RAG PATH ----
        faiss_store = self._load_or_build_store(
            rebuild=rebuild, progress_callback=progress_callback,
        )

        if progress_callback:
            progress_callback(70, "🔍 Retrieving relevant documentation ...")
        retrieved_chunks, is_web = self._retrieve_with_fallback(query, faiss_store)

        if retrieved_chunks:
            used_rag = True
            confidence, confidence_label = _compute_confidence(retrieved_chunks)

            context = "\n\n-----\n\n".join(
                "Source: {filename} ({folder})\n{content}".format(
                    filename=chunk.metadata.get('filename', 'unknown'),
                    folder=chunk.metadata.get('folder', 'unknown'),
                    content=chunk.page_content,
                )
                for chunk in retrieved_chunks
            )

            prompt = self.rag_template.format(context=context, question=query)
            logger.info("RAG prompt — context=%d chars, confidence=%s", len(context), confidence)
        else:
            logger.info("No documents retrieved — answering from general knowledge")
            prompt = self.social_template.format(question=query)

        if progress_callback:
            progress_callback(85, "🤖 Generating answer ...")
        answer = self.llm.generate(prompt, chat_history=chat_history)

        sources = [
            {
                "filename": chunk.metadata.get("filename", "unknown"),
                "folder": chunk.metadata.get("folder", "unknown"),
                "chunk_number": idx + 1,
                "score": chunk.metadata.get("score", None),
                "source_type": "web" if chunk.metadata.get("source", "").startswith("http") else "documentation",
            }
            for idx, chunk in enumerate(retrieved_chunks)
        ] if retrieved_chunks else []

        sources.append({
            "confidence": confidence,
            "confidence_label": confidence_label,
            "used_rag": used_rag,
        })

        elapsed = time.time() - start
        logger.info("Done in %.2fs — answer=%d chars, confidence=%s", elapsed, len(answer), confidence_label)

        if progress_callback:
            progress_callback(100, "✅ Done")

        return answer, sources, retrieved_chunks, elapsed
