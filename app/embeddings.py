from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


_EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    """
    Lazily load and cache the sentence-transformers model.

    The model name is fixed per the assignment requirements.
    """
    global _model
    if _model is None:
        _model = SentenceTransformer(_EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Compute embeddings for a list of texts.

    Returns a list of float lists suitable for storage in ChromaDB.
    """
    if not texts:
        return []
    model = get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return embeddings.astype(np.float32).tolist()


def embed_query(query: str) -> List[float]:
    """Compute an embedding for a single query string."""
    return embed_texts([query])[0]

