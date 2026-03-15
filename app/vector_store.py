from typing import List, Dict, Tuple

import chromadb
from chromadb.config import Settings

from .utils import get_chroma_db_dir, ensure_directory


DEFAULT_COLLECTION_NAME = "rag_documents"


def get_chroma_client() -> chromadb.Client:
    """
    Create (or connect to) a persistent ChromaDB client.

    The persistence directory is controlled by the CHROMA_DB_DIR environment
    variable and defaults to data/chroma_db.
    """
    db_dir = get_chroma_db_dir()
    ensure_directory(db_dir)
    client = chromadb.PersistentClient(
        path=db_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    return client


def get_or_create_collection(collection_name: str = DEFAULT_COLLECTION_NAME):
    """Return a Chroma collection, creating it if needed."""
    client = get_chroma_client()
    collection = client.get_or_create_collection(name=collection_name)
    return collection


def add_documents(
    texts: List[str],
    embeddings: List[List[float]],
    metadatas: List[Dict],
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> None:
    """
    Add documents (chunks) with precomputed embeddings and metadata to ChromaDB.

    Each document is assigned a deterministic ID based on its metadata when
    possible to avoid accidental duplication.
    """
    if not texts:
        return
    if not (len(texts) == len(embeddings) == len(metadatas)):
        raise ValueError("texts, embeddings, and metadatas must have the same length")

    collection = get_or_create_collection(collection_name)

    ids: List[str] = []
    for meta in metadatas:
        filename = str(meta.get("filename", "unknown"))
        page_number = meta.get("page_number", 0)
        chunk_id = meta.get("chunk_id", 0)
        ids.append(f"{filename}_p{page_number}_c{chunk_id}")

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )


def query_documents(
    query_embedding: List[float],
    top_k: int = 3,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Tuple[List[str], List[Dict], List[float]]:
    """
    Query the vector store for the most similar documents to the query embedding.

    Returns:
        - documents: list of chunk texts
        - metadatas: list of metadata dicts
        - distances: list of distances/similarity scores from Chroma
    """
    collection = get_or_create_collection(collection_name)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    return documents, metadatas, distances

