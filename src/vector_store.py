import logging
from pathlib import Path
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class FaissVectorStore:
    """Thin wrapper around a FAISS vector store that handles persistence."""

    def __init__(self, store_path: Path, embeddings: Embeddings):
        self.store_path = store_path
        self.embeddings = embeddings

    def exists(self) -> bool:
        """Return True when a previously-saved FAISS index is available."""
        if not self.store_path.exists():
            return False
        return any(self.store_path.iterdir())

    def load(self) -> FAISS:
        """Load a previously-persisted FAISS index from disk."""
        if not self.exists():
            raise FileNotFoundError(f"FAISS index not found at {self.store_path}")
        logger.info("Loading FAISS index from %s", self.store_path)
        store = FAISS.load_local(
            str(self.store_path),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("FAISS index loaded successfully — %d vectors", store.index.ntotal)
        return store

    def build(self, documents: List[Document]) -> FAISS:
        """Build a new FAISS index from *documents* and persist it."""
        self.store_path.mkdir(parents=True, exist_ok=True)
        logger.info("Building FAISS index from %d document chunks …", len(documents))
        vector_store = FAISS.from_documents(documents, self.embeddings)
        vector_store.save_local(str(self.store_path))
        logger.info(
            "FAISS index built and saved — %d vectors at %s",
            vector_store.index.ntotal,
            self.store_path,
        )
        return vector_store
