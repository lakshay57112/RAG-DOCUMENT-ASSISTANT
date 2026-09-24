"""
Chunking.

LLM context windows are limited and embeddings work best on focused passages, so
each page is split into overlapping chunks. The overlap stops a sentence that
straddles a boundary from being lost to both neighbours.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int, doc_id: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=min(chunk_overlap, chunk_size // 2),
        # Try to break on paragraphs first, then lines, then sentences, then words.
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)  # page metadata is copied onto every chunk

    for i, chunk in enumerate(chunks):
        chunk.metadata["doc_id"] = doc_id
        chunk.metadata["chunk_id"] = f"{doc_id}-{i:04d}"
        chunk.metadata["chunk_index"] = i
    return chunks
