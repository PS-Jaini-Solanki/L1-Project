import logging

# pyrefly: ignore [missing-import]
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


def create_embeddings(model_name: str = "BAAI/bge-small-en-v1.5") -> HuggingFaceEmbeddings:
    """Create a HuggingFace embedding model.

    BGE models require normalized embeddings for cosine similarity to work
    correctly, so ``normalize_embeddings`` is enabled by default.
    """
    logger.info("Creating HuggingFace embeddings with model: %s", model_name)
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    logger.info("Embedding model loaded successfully")
    return embeddings
