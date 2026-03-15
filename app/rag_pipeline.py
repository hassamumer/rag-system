from __future__ import annotations

from typing import List, Dict, Optional, Tuple

import openai

from .embeddings import embed_texts
from .retriever import retrieve_relevant_chunks, RetrievedChunk
from .utils import get_openai_api_key, get_openai_model
from .vector_store import add_documents


SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions using ONLY the provided context. "
    "If the answer is not contained in the context, say you don't know.\n\n"
    "Guidelines:\n"
    "- Use concise, clear language.\n"
    "- Do not fabricate facts not present in the context.\n"
    "- If unsure, explicitly say you don't know.\n"
)


def format_context(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks into a context string for the LLM."""
    context_blocks = []
    for c in chunks:
        meta = c.metadata or {}
        filename = meta.get("filename", "unknown")
        page = meta.get("page_number", "?")
        chunk_id = meta.get("chunk_id", "?")
        header = f"[Source: {filename} | page {page} | chunk {chunk_id}]"
        context_blocks.append(f"{header}\n{c.text}")
    return "\n\n".join(context_blocks)


def format_chat_history(chat_history: List[Tuple[str, str]]) -> str:
    """
    Format the last few chat turns as additional context for the LLM.

    Each tuple is (user_message, assistant_message).
    """
    if not chat_history:
        return ""
    lines = ["Previous conversation:"]
    for i, (user_msg, assistant_msg) in enumerate(chat_history, start=1):
        lines.append(f"User ({i}): {user_msg}")
        lines.append(f"Assistant ({i}): {assistant_msg}")
    return "\n".join(lines)


def build_messages(
    question: str,
    retrieved_chunks: List[RetrievedChunk],
    chat_history: Optional[List[Tuple[str, str]]] = None,
) -> List[Dict[str, str]]:
    """
    Build messages for the OpenAI ChatCompletion API, including:
    - system instructions
    - previous conversation (last few turns)
    - retrieved context
    - user question
    """
    context_str = format_context(retrieved_chunks)
    history_str = format_chat_history(chat_history or [])

    user_content_parts = []
    if history_str:
        user_content_parts.append(history_str)
    user_content_parts.append("Context:\n" + context_str)
    user_content_parts.append(f"Question: {question}")

    user_content = "\n\n".join(user_content_parts)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    return messages


def generate_answer(
    question: str,
    chat_history: Optional[List[Tuple[str, str]]] = None,
    top_k: int = 3,
    use_hybrid: bool = True,
) -> Dict:
    """
    Run the full RAG pipeline for a single question.

    Returns a dictionary with:
        - answer: str
        - sources: List[Dict] with filename, page_number, chunk_id
        - raw_chunks: List[RetrievedChunk] (for debugging / evaluation)
    """
    openai.api_key = get_openai_api_key()
    model_name = get_openai_model()

    retrieved = retrieve_relevant_chunks(
        query=question,
        top_k=top_k,
        use_hybrid=use_hybrid,
    )

    if not retrieved:
        return {
            "answer": "I don't know. No relevant context could be retrieved.",
            "sources": [],
            "raw_chunks": [],
        }

    messages = build_messages(
        question=question,
        retrieved_chunks=retrieved,
        chat_history=chat_history,
    )

    response = openai.ChatCompletion.create(
        model=model_name,
        messages=messages,
        temperature=0.2,
    )
    answer = response.choices[0].message["content"].strip()

    sources = []
    for c in retrieved:
        meta = c.metadata or {}
        sources.append(
            {
                "filename": meta.get("filename", "unknown"),
                "page_number": meta.get("page_number", "?"),
                "chunk_id": meta.get("chunk_id", "?"),
            }
        )

    return {
        "answer": answer,
        "sources": sources,
        "raw_chunks": retrieved,
    }


def index_chunks(
    chunks: List[str],
    metadatas: List[Dict],
) -> None:
    """
    Compute embeddings for chunks and store them in the vector database.

    This is used during ingestion (e.g., after a user uploads documents).
    """
    if not chunks:
        return
    embeddings = embed_texts(chunks)
    add_documents(
        texts=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

