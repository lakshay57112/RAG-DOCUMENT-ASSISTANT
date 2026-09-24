"""
Retrieval: turn the question into a vector and pull back the closest chunks.

Two modes:
  * similarity - the top-k most similar chunks.
  * mmr        - Maximal Marginal Relevance. Fetches a larger pool, then picks
                 chunks that are relevant *and* different from each other, so the
                 LLM doesn't get four near-identical passages.

Chunks below RELEVANCE_THRESHOLD are dropped. If nothing survives, we skip the
LLM entirely and answer "not found": the cheapest hallucination is the one we
never ask the model to make.

(The LangChain one-liner equivalent is
 `vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 4})`; we call the
 lower-level methods so we also get the similarity scores for filtering and display.)
"""

from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from .errors import EmbeddingError


@dataclass
class RetrievedChunk:
    document: Document
    score: float  # cosine similarity, roughly 0 (unrelated) .. 1 (identical)


def retrieve(store: FAISS, embeddings, query: str, cfg) -> list[RetrievedChunk]:
    try:
        query_vector = embeddings.embed_query(query)
    except Exception as exc:
        raise EmbeddingError("Couldn't embed your question. Try again.") from exc

    if cfg.SEARCH_TYPE == "mmr":
        results = store.max_marginal_relevance_search_with_score_by_vector(
            query_vector,
            k=cfg.RETRIEVAL_K,
            fetch_k=max(cfg.MMR_FETCH_K, cfg.RETRIEVAL_K),
            lambda_mult=cfg.MMR_LAMBDA,
        )
    else:
        results = store.similarity_search_with_score_by_vector(query_vector, k=cfg.RETRIEVAL_K)

    chunks = [RetrievedChunk(doc, float(score)) for doc, score in results]
    relevant = [c for c in chunks if c.score >= cfg.RELEVANCE_THRESHOLD]
    return sorted(relevant, key=lambda c: c.score, reverse=True)
