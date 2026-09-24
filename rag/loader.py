"""
Document loading and text cleaning.

Each loader returns LangChain `Document` objects. PyPDFLoader returns one Document
per page, which is what lets us cite "Page 12" later on.
"""

import re
from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

from .errors import DocumentLoadError

LOADERS = {
    ".pdf": lambda p: PyPDFLoader(p),
    ".txt": lambda p: TextLoader(p, autodetect_encoding=True),
    ".docx": lambda p: Docx2txtLoader(p),
}


def clean_text(text: str) -> str:
    """Normalise extracted text so chunks embed well (PDF extraction is messy)."""
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # re-join words hyphenated across lines
    text = re.sub(r"[ \t\u00a0]+", " ", text)          # collapse runs of spaces
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)             # keep paragraph breaks, drop the rest
    return text.strip()


def load_document(path: Path, display_name: str) -> tuple[list[Document], int | None]:
    """Load a file and return (cleaned page-level documents, page count or None)."""
    ext = path.suffix.lower()
    if ext not in LOADERS:
        raise DocumentLoadError(f"'{ext}' files are not supported. Upload a PDF, TXT or DOCX file.")

    try:
        raw_docs = LOADERS[ext](str(path)).load()
    except Exception as exc:
        raise DocumentLoadError(
            f"Couldn't read '{display_name}'. The file may be corrupted or password-protected."
        ) from exc

    docs = []
    for doc in raw_docs:
        content = clean_text(doc.page_content)
        if not content:
            continue
        page = doc.metadata.get("page")
        docs.append(Document(
            page_content=content,
            metadata={
                "source": display_name,
                # PyPDF pages are 0-indexed; humans count from 1.
                "page": page + 1 if isinstance(page, int) else None,
                "file_type": ext.lstrip(".").upper(),
            },
        ))

    if not docs:
        hint = " It may be a scanned PDF, which needs OCR." if ext == ".pdf" else ""
        raise DocumentLoadError(f"'{display_name}' has no readable text.{hint}")

    page_count = len(raw_docs) if ext == ".pdf" else None
    return docs, page_count
