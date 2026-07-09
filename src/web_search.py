import logging
from typing import List, Optional

import requests
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def web_search_serpapi(query: str, api_key: str, num_results: int = 3) -> List[Document]:
    """Perform a simple web search using SerpAPI and return lightweight Documents.

    Returns a list of Documents where each document's `page_content` is the
    snippet/text and metadata contains `url`, `title` and `source`='web'.
    """
    if not api_key:
        raise ValueError("SerpAPI key is required for web search")

    search_url = "https://serpapi.com/search.json"
    params = {
        "q": query,
        "engine": "google",
        "num": num_results,
        "api_key": api_key,
    }

    try:
        resp = requests.get(search_url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.error("Web search failed: %s", exc, exc_info=True)
        return []

    results = []
    organic = data.get("organic_results") or data.get("organic") or []
    for item in organic[:num_results]:
        title = item.get("title") or item.get("link") or "(no title)"
        snippet = item.get("snippet") or item.get("snippet_highlighted") or ""
        link = item.get("link") or item.get("url") or ""

        metadata = {
            "source": link or "web",
            "filename": title,
            "folder": "web",
            "url": link,
        }

        results.append(Document(page_content=snippet or title, metadata=metadata))

    return results
