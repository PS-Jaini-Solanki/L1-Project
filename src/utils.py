from dataclasses import dataclass
from dotenv import load_dotenv
from pathlib import Path
import logging
import os


@dataclass(frozen=True)
class Config:
    groq_api_key: str
    docs_path: Path
    model_name: str
    vector_store_path: Path
    top_k: int = 5
    chunk_size: int = 1000
    chunk_overlap: int = 200
    serpapi_key: str = ""
    min_score: float = 0.2


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def load_env() -> Config:
    env_path = Path(".env")
    if not env_path.exists():
        raise FileNotFoundError(
            ".env file is missing. Copy .env.example to .env and set groq_api_key, docs_path, and model_name."
        )

    load_dotenv(dotenv_path=env_path)
    groq_api_key = os.getenv("groq_api_key", "").strip()
    docs_path = os.getenv("docs_path", "").strip()
    model_name = os.getenv("model_name", "llama-3.3-70b-versatile").strip()
    vector_store_path = os.getenv("target_vector_store", "vector_store/faiss_store").strip()
    serpapi_key = os.getenv("serpapi_key", "").strip()
    try:
        min_score = float(os.getenv("min_score", "0.2"))
    except ValueError:
        min_score = 0.2

    if not groq_api_key:
        raise ValueError("Missing groq_api_key in .env")

    if not docs_path:
        raise ValueError("Missing docs_path in .env")

    docs_dir = Path(docs_path).expanduser().resolve()
    if not docs_dir.exists() or not docs_dir.is_dir():
        raise FileNotFoundError(f"Documentation directory not found: {docs_dir}")

    store_dir = Path(vector_store_path).expanduser().resolve()
    store_dir.parent.mkdir(parents=True, exist_ok=True)

    return Config(
        groq_api_key=groq_api_key,
        docs_path=docs_dir,
        model_name=model_name,
        vector_store_path=store_dir,
        serpapi_key=serpapi_key,
        min_score=min_score,
    )
