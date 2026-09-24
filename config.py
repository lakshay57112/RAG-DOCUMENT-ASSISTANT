"""
Application configuration.

Every tunable value lives here and can be overridden from `.env`, so the RAG
pipeline can be tuned (chunk size, top-k, retrieval mode...) without touching code.
"""

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


class Config:
    # --- Flask -------------------------------------------------------------
    SECRET_KEY = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
    MAX_UPLOAD_MB = _int("MAX_UPLOAD_MB", 20)
    MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024  # Flask rejects bigger uploads with 413

    # --- Storage -----------------------------------------------------------
    DATA_DIR = BASE_DIR / "data"
    UPLOAD_DIR = DATA_DIR / "uploads"
    VECTORSTORE_DIR = DATA_DIR / "vectorstore"
    REGISTRY_PATH = DATA_DIR / "documents.json"
    ALLOWED_EXTENSIONS = {"pdf", "txt", "docx"}

    # --- LLM (any OpenAI-compatible endpoint: OpenAI, Gemini, Groq, HF router...) ---
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").strip()  # "gemini" | "openai" | empty = auto-detect
    LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip().strip('"').strip("'")
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip() or None
    LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.0)  # 0 = factual, grounded answers

    # --- Embeddings --------------------------------------------------------
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # --- Chunking ----------------------------------------------------------
    CHUNK_SIZE = _int("CHUNK_SIZE", 1000)        # characters per chunk
    CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 150)   # shared characters between neighbours

    # --- Retrieval ---------------------------------------------------------
    SEARCH_TYPE = os.getenv("SEARCH_TYPE", "similarity").lower()  # "similarity" | "mmr"
    RETRIEVAL_K = _int("RETRIEVAL_K", 4)
    MMR_FETCH_K = _int("MMR_FETCH_K", 20)
    MMR_LAMBDA = _float("MMR_LAMBDA", 0.5)       # 1 = pure relevance, 0 = pure diversity
    # Cosine-similarity floor. Chunks below it are treated as irrelevant and dropped.
    RELEVANCE_THRESHOLD = _float("RELEVANCE_THRESHOLD", 0.25)

    # --- Server ------------------------------------------------------------
    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = _int("PORT", 5000)
    DEBUG = os.getenv("FLASK_DEBUG", "0") == "1"
