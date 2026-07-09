import logging
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)


class DocRetriever:
    """Retrieve the most relevant document chunks from a FAISS vector store.

    This retriever uses `similarity_search_with_score` when available and
    attaches the raw similarity score to the document metadata under `score`.
    """

    def __init__(self, vector_store: FAISS, top_k: int = 5):
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str) -> List[Document]:
        logger.info("Retrieving top-%d chunks for query: '%s'", self.top_k, query)

        # Prefer API that also returns scores when available
        try:
            results: List[Tuple[Document, float]] = self.vector_store.similarity_search_with_score(
                query, k=self.top_k
            )
            docs = []
            for doc, score in results:
                # Attach score for downstream filtering/logging
                doc.metadata = dict(doc.metadata)
                doc.metadata["score"] = float(score)
                docs.append(doc)
        except Exception:
            # Fallback to score-less search
            docs = self.vector_store.similarity_search(query, k=self.top_k)

        logger.info(
            "Retrieved %d chunks — sources: %s",
            len(docs),
            [doc.metadata.get("filename", "?") for doc in docs],
        )
        return docs
