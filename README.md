# PyDoc AI

PyDoc AI is a Retrieval-Augmented Generation (RAG) assistant for the official Python documentation. It retrieves relevant Python docs and answers user questions using a Groq LLM.

## Overview

- Uses LangChain for retrieval and prompting
- Stores embeddings in FAISS
- Uses `BAAI/bge-small-en-v1.5` embeddings
- Uses Groq LLM with `llama-3.3-70b-versatile` by default
- Streamlit frontend for interactive use

## Architecture

- `app.py`: Streamlit application
- `src/loader.py`: recursive document loading
- `src/splitter.py`: text chunking
- `src/embeddings.py`: embedding model creation
- `src/vector_store.py`: FAISS index persistence
- `src/retriever.py`: query retrieval
- `src/llm.py`: Groq client integration
- `src/rag.py`: end-to-end answer generation
- `src/prompt.py`: prompt templates
- `src/utils.py`: environment and logging utilities

## Setup

1. Copy `.env.example` to `.env`
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set `groq_api_key` and `docs_path` in `.env`

## Usage

```bash
streamlit run app.py
```

## How it works

1. Load `.txt` files recursively from the docs folder
2. Split documents into chunks
3. Embed chunks with `BAAI/bge-small-en-v1.5`
4. Store vectors in FAISS
5. Retrieve top-5 chunks for queries
6. Generate answers using Groq and document context

## Folder structure

```
PyDoc-AI/
  app.py
  requirements.txt
  README.md
  .env.example
  data/
    python-3.14-docs-text/
  vector_store/
  src/
    loader.py
    splitter.py
    embeddings.py
    vector_store.py
    retriever.py
    llm.py
    rag.py
    prompt.py
    utils.py
```

## Future Improvements

- Add conversational memory across sessions
- Support multiple docs versions
- Add a dedicated API endpoint
- More advanced prompt engineering
- Add unit tests and CI
