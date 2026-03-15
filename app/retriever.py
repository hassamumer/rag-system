from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Tuple

import math

from .embeddings import embed_query
from .vector_store import query_documents


@dataclass
class RetrievedChunk:
    text: str
    metadata: Dict
    score: float


def _normalize_scores(scores: List[float]) -> List[float]:
    """Normalize a list of scores into [0, 1]."""
    if not scores:
        return []
    max_s = max(scores)
    min_s = min(scores)
    if math.isclose(max_s, min_s):
        return [1.0 for _ in scores]
    return [(s - min_s) / (max_s - min_s) for s in scores]


def _keyword_score(query: str, text: str) -> float:
    """
    Very lightweight keyword-overlap score.

    This is intentionally simple to avoid additional heavy dependencies.
    """
    if not query or not text:
        return 0.0
    query_tokens = {t.lower() for t in query.split() if t.strip()}
    if not query_tokens:
        return 0.0
    text_tokens = {t.lower() for t in text.split() if t.strip()}
    if not text_tokens:
        return 0.0
    overlap = query_tokens.intersection(text_tokens)
    return len(overlap) / len(query_tokens)


def retrieve_relevant_chunks(
    query: str,
    top_k: int = 3,
    use_hybrid: bool = True,
    vector_weight: float = 0.7,
    keyword_weight: float = 0.3,
) -> List[RetrievedChunk]:
    """
    Retrieve the most relevant chunks for a query.

    When `use_hybrid` is True, combine dense vector similarity with a
    simple keyword-overlap score for more robust retrieval.
    """
    q_emb = embed_query(query)
    docs, metadatas, distances = query_documents(q_emb, top_k=top_k * 5)

    if not docs:
        return []

    # Chroma returns distances; convert to similarity (inverse) for ranking.
    # Add a small epsilon to avoid division by zero.
    eps = 1e-6
    vector_scores = [1.0 / (d + eps) for d in distances]

    if use_hybrid:
        keyword_scores = [_keyword_score(query, doc) for doc in docs]
        v_norm = _normalize_scores(vector_scores)
        k_norm = _normalize_scores(keyword_scores)
        combined_scores = [
            vector_weight * v + keyword_weight * k for v, k in zip(v_norm, k_norm)
        ]
    else:
        combined_scores = vector_scores

    retrieved: List[RetrievedChunk] = []
    for text, meta, score in zip(docs, metadatas, combined_scores):
        retrieved.append(RetrievedChunk(text=text, metadata=meta, score=score))

    retrieved.sort(key=lambda x: x.score, reverse=True)
    return retrieved[:top_k]

