"""
Vector database (FAISS).

FAISS stores one vector per chunk and finds the nearest vectors to a query in
milliseconds. The index is saved to disk so documents survive a server restart.

Why bytes instead of FAISS.save_local(): on Windows, FAISS's C++ file writer
fails on paths with non-English characters or some OneDrive folders. We serialise
the index to bytes and let Python write the file, which handles any path.
"""

import shutil
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document

from .embeddings import get_embeddings
from .errors import EmbeddingError

INDEX_FILE = "index.bin"


class VectorStoreManager:
    def __init__(self, persist_dir: Path, embedding_model: str):
        self.persist_dir = Path(persist_dir)
        self.index_path = self.persist_dir / INDEX_FILE
        self.embedding_model = embedding_model
        self._store: FAISS | None = None

    @property
    def embeddings(self):
        return get_embeddings(self.embedding_model)

    def load(self) -> FAISS | None:
        if self._store is None and self.index_path.exists():
            # Safe here: we only ever load an index this app wrote itself.
            self._store = FAISS.deserialize_from_bytes(
                serialized=self.index_path.read_bytes(),
                embeddings=self.embeddings,
                allow_dangerous_deserialization=True,
            )
        return self._store

    def add_documents(self, chunks: list[Document]) -> None:
        ids = [c.metadata["chunk_id"] for c in chunks]
        try:
            store = self.load()
            if store is None:
                # Inner product on normalised vectors = cosine similarity (higher is better).
                self._store = FAISS.from_documents(
                    chunks, self.embeddings, ids=ids,
                    distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
                )
            else:
                store.add_documents(chunks, ids=ids)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Couldn't create embeddings for this document.") from exc

        try:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.index_path.with_suffix(".tmp")
            tmp.write_bytes(self._store.serialize_to_bytes())
            tmp.replace(self.index_path)  # atomic swap: never leaves a half-written index
        except Exception as exc:
            raise EmbeddingError(f"Couldn't save the search index to '{self.persist_dir}'.") from exc

    def clear(self) -> None:
        self._store = None
        if self.persist_dir.exists():
            shutil.rmtree(self.persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        (self.persist_dir / ".gitkeep").touch()
