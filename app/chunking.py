from typing import List, Dict

import tiktoken


def _get_tokenizer(encoding_name: str = "cl100k_base"):
    """Return a reusable tiktoken tokenizer."""
    return tiktoken.get_encoding(encoding_name)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Return the number of tokens in a string."""
    enc = _get_tokenizer(encoding_name)
    return len(enc.encode(text))


def chunk_text_by_tokens(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    encoding_name: str = "cl100k_base",
) -> List[str]:
    """
    Split text into overlapping token-based chunks.

    Chunking is performed at the token level for more consistent LLM behavior.
    """
    if not text:
        return []

    enc = _get_tokenizer(encoding_name)
    tokens = enc.encode(text)

    chunks: List[str] = []
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)
        chunks.append(chunk_text)
        if end >= len(tokens):
            break
        start = end - chunk_overlap
        if start < 0:
            start = 0

    return chunks


def build_chunk_metadata(
    filename: str,
    page_number: int,
    chunks: List[str],
) -> List[Dict]:
    """
    Build metadata dictionaries for each chunk.

    Metadata fields:
    - filename
    - page_number
    - chunk_id
    """
    metadata: List[Dict] = []
    for idx, _ in enumerate(chunks):
        metadata.append(
            {
                "filename": filename,
                "page_number": page_number,
                "chunk_id": idx,
            }
        )
    return metadata

