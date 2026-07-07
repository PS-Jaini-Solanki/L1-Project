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


ProgressCallback = Callable[[int, str], None]


class PyDocRAG:
    def __init__(self, config: Config):
        self.config = config
        self.embeddings = create_embeddings()
        self.vector_store = FaissVectorStore(store_path=self.config.vector_store_path, embeddings=self.embeddings)
        self.llm = GroqLLM(api_key=self.config.groq_api_key, model_name=self.config.model_name)
        self.prompt_template = get_prompt_template()

    def _build_store(self, progress_callback: Optional[ProgressCallback] = None) -> FAISS:
        progress_callback and progress_callback(10, "Loading Python documentation files")
        documents = load_documents(self.config.docs_path)
        progress_callback and progress_callback(40, "Splitting documents into chunks")
        chunks = split_documents(
            documents,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        progress_callback and progress_callback(70, "Encoding chunks and building FAISS index")
        vector_store = self.vector_store.build(chunks)
        progress_callback and progress_callback(100, "FAISS index built successfully")
        return vector_store

    def _load_or_build_store(
        self, rebuild: bool = False, progress_callback: Optional[ProgressCallback] = None
    ) -> FAISS:
        if rebuild or not self.vector_store.exists():
            return self._build_store(progress_callback=progress_callback)

        try:
            return self.vector_store.load()
        except Exception:
            return self._build_store(progress_callback=progress_callback)

    def answer(
        self,
        query: str,
        rebuild: bool = False,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> tuple[str, List[Dict[str, str]], List[Document], float]:
        start = time.time()
        vector_store = self._load_or_build_store(rebuild=rebuild, progress_callback=progress_callback)
        retriever = DocRetriever(vector_store=vector_store, top_k=self.config.top_k)
        retrieved_chunks = retriever.retrieve(query)

        context = "\n\n".join(
            f"Source: {chunk.metadata.get('filename')} ({chunk.metadata.get('folder')})\n{chunk.page_content}"
            for chunk in retrieved_chunks
        )
        prompt = self.prompt_template.format(context=context, question=query)
        answer = self.llm.generate(prompt)

        sources = [
            {
                "filename": chunk.metadata.get("filename", "unknown"),
                "folder": chunk.metadata.get("folder", "unknown"),
                "chunk_number": index + 1,
            }
            for index, chunk in enumerate(retrieved_chunks)
        ]

        elapsed = time.time() - start
        return answer, sources, retrieved_chunks, elapsed
