"""
Embedding model.

An embedding maps text to a vector so that passages with similar *meaning* end up
close together. This is what makes semantic search work: "LR model" can match
"logistic regression" even with no shared keywords.
"""

from functools import lru_cache

from .errors import EmbeddingError


@lru_cache(maxsize=2)
def get_embeddings(model_name: str):
    """Load the model once per process (it's ~90 MB and slow to initialise)."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=model_name,
            # Unit-length vectors make inner product == cosine similarity (range -1..1),
            # which gives us an interpretable relevance score.
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:
        raise EmbeddingError(
            f"Couldn't load the embedding model '{model_name}'. Check EMBEDDING_MODEL and your internet connection."
        ) from exc
