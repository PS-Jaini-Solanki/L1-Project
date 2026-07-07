from pathlib import Path
from typing import List
from langchain_core.documents import Document


def load_documents(root_path: Path) -> List[Document]:
    base_path = root_path.expanduser().resolve()
    if not base_path.exists() or not base_path.is_dir():
        raise FileNotFoundError(f"Documentation folder not found: {base_path}")

    txt_files = sorted(base_path.rglob("*.txt"))
    documents: List[Document] = []

    for file_path in txt_files:
        if not file_path.is_file():
            continue
        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        folder = str(file_path.parent.relative_to(base_path))
        if folder == ".":
            folder = "root"

        metadata = {
            "source": str(file_path),
            "filename": file_path.name,
            "folder": folder,
        }

        documents.append(Document(page_content=content, metadata=metadata))

    if not documents:
        raise FileNotFoundError(f"No .txt documents found under {base_path}")

    return documents
