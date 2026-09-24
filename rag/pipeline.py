"""
The RAG pipeline in one place. The Flask app only ever talks to this class.

    ingest():  file -> load -> clean -> chunk -> embed -> FAISS
    ask():     question -> embed -> retrieve -> filter -> LLM -> answer + sources
"""

import hashlib
import json
import shutil
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .errors import (ConfigurationError, DocumentLoadError, DuplicateDocumentError,
                     EmbeddingError, GenerationError, RAGError)
from .generator import NOT_FOUND, generate_answer, location_label
from .loader import load_document
from .retriever import retrieve
from .splitter import split_documents
from .vectorstore import VectorStoreManager

__all__ = ["RAGPipeline", "Answer", "Source", "RAGError", "ConfigurationError",
           "DocumentLoadError", "DuplicateDocumentError", "EmbeddingError", "GenerationError"]


@dataclass
class Source:
    name: str
    file_type: str
    location: str
    score_pct: int
    excerpt: str


@dataclass
class Answer:
    question: str
    text: str
    found: bool
    sources: list[Source] = field(default_factory=list)
    passages_used: int = 0
    retrieval_ms: int = 0
    generation_ms: int = 0


def _excerpt(text: str, limit: int = 420) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


class RAGPipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.registry_path = Path(cfg.REGISTRY_PATH)
        self.vectors = VectorStoreManager(cfg.VECTORSTORE_DIR, cfg.EMBEDDING_MODEL)
        Path(cfg.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)

    # --- document registry (what's been indexed) --------------------------------
    def documents(self) -> list[dict]:
        if not self.registry_path.exists():
            return []
        try:
            return json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []

    def _save_registry(self, docs: list[dict]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(docs, indent=2), encoding="utf-8")

    def has_documents(self) -> bool:
        return bool(self.documents())

    # --- ingestion ----------------------------------------------------------------
    def ingest(self, path: Path, display_name: str) -> dict:
        path = Path(path)
        digest = _sha256(path)
        if any(d["sha256"] == digest for d in self.documents()):
            raise DuplicateDocumentError(f"'{display_name}' is already in your library.")

        doc_id = uuid.uuid4().hex[:8]
        pages, page_count = load_document(path, display_name)
        chunks = split_documents(pages, self.cfg.CHUNK_SIZE, self.cfg.CHUNK_OVERLAP, doc_id)
        self.vectors.add_documents(chunks)

        info = {
            "id": doc_id,
            "name": display_name,
            "stored_as": path.name,
            "file_type": path.suffix.lstrip(".").upper(),
            "pages": page_count,
            "chunks": len(chunks),
            "characters": sum(len(p.page_content) for p in pages),
            "size_kb": round(path.stat().st_size / 1024, 1),
            "sha256": digest,
            "uploaded_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._save_registry(self.documents() + [info])
        return info

    # --- question answering -----------------------------------------------------------
    def ask(self, question: str) -> Answer:
        store = self.vectors.load()
        if store is None:
            raise RAGError("Upload a document first, then ask your question.")

        t0 = time.perf_counter()
        chunks = retrieve(store, self.vectors.embeddings, question, self.cfg)
        retrieval_ms = int((time.perf_counter() - t0) * 1000)

        # Nothing relevant enough: answer honestly without spending an LLM call.
        if not chunks:
            return Answer(question, NOT_FOUND, found=False, retrieval_ms=retrieval_ms)

        t1 = time.perf_counter()
        text = generate_answer(question, chunks, self.cfg)
        generation_ms = int((time.perf_counter() - t1) * 1000)

        found = NOT_FOUND.lower() not in text.lower()
        return Answer(
            question=question,
            text=text,
            found=found,
            sources=self._sources(chunks) if found else [],
            passages_used=len(chunks),
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
        )

    @staticmethod
    def _sources(chunks) -> list[Source]:
        """One entry per (file, page), keeping the best-scoring passage for each."""
        seen, sources = set(), []
        for c in chunks:
            meta = c.document.metadata
            key = (meta.get("source"), meta.get("page") or meta.get("chunk_id"))
            if key in seen:
                continue
            seen.add(key)
            sources.append(Source(
                name=meta.get("source", "Unknown"),
                file_type=meta.get("file_type", ""),
                location=location_label(meta).capitalize(),
                score_pct=max(0, min(100, round(c.score * 100))),
                excerpt=_excerpt(c.document.page_content),
            ))
        return sources

    # --- reset ------------------------------------------------------------------------
    def clear(self) -> None:
        self.vectors.clear()
        upload_dir = Path(self.cfg.UPLOAD_DIR)
        if upload_dir.exists():
            shutil.rmtree(upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        (upload_dir / ".gitkeep").touch()
        if self.registry_path.exists():
            self.registry_path.unlink()
