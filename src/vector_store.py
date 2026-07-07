from pathlib import Path
from typing import List
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
from langchain_core.documents import Document

class FaissVectorStore:
    def __init__(self, store_path: Path, embeddings: Embeddings):
        self.store_path = store_path
        self.embeddings = embeddings

    def exists(self) -> bool:
        if not self.store_path.exists():
            return False
        return any(self.store_path.iterdir())

    def load(self) -> FAISS:
        if not self.exists():
            raise FileNotFoundError(f"FAISS index not found at {self.store_path}")
        return FAISS.load_local(str(self.store_path), self.embeddings)

    def build(self, documents: List[Document]) -> FAISS:
        self.store_path.mkdir(parents=True, exist_ok=True)
        vector_store = FAISS.from_documents(documents, self.embeddings)
        vector_store.save_local(str(self.store_path))
        return vector_store
