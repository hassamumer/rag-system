import io
from pathlib import Path
from typing import List, Tuple, Dict

from pypdf import PdfReader

from .chunking import chunk_text_by_tokens, build_chunk_metadata


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def _read_pdf(path: Path) -> List[Tuple[int, str]]:
    """
    Extract text from each page of a PDF.

    Returns a list of (page_number, text) tuples where page_number is 1-based.
    """
    reader = PdfReader(str(path))
    pages: List[Tuple[int, str]] = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append((i + 1, text))
    return pages


def _read_txt(path: Path) -> List[Tuple[int, str]]:
    """
    Read a TXT file as a single "page".

    Returns a list with a single (page_number, text) tuple using page_number = 1.
    """
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [(1, text)]


def load_file(path: Path) -> List[Tuple[int, str]]:
    """Load a file and return per-page text with page numbers."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".txt":
        return _read_txt(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def ingest_file_to_chunks(
    file_bytes: bytes,
    filename: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> Tuple[List[str], List[Dict]]:
    """
    Ingest an uploaded file, chunk its content, and build metadata.

    This is designed for use from the Streamlit UI where files are uploaded
    as in-memory bytes rather than disk paths.
    """
    path = Path(filename)
    suffix = path.suffix.lower()

    # Write uploaded bytes to an in-memory buffer and then to a temporary file
    # when needed by libraries such as pypdf.
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        per_page: List[Tuple[int, str]] = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            per_page.append((i + 1, text))
    elif suffix == ".txt":
        text = file_bytes.decode("utf-8", errors="ignore")
        per_page = [(1, text)]
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    all_chunks: List[str] = []
    all_metadata: List[Dict] = []

    for page_number, text in per_page:
        page_chunks = chunk_text_by_tokens(
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not page_chunks:
            continue
        page_metadata = build_chunk_metadata(
            filename=filename,
            page_number=page_number,
            chunks=page_chunks,
        )
        all_chunks.extend(page_chunks)
        all_metadata.extend(page_metadata)

    return all_chunks, all_metadata


def ingest_path_to_chunks(
    path: Path,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> Tuple[List[str], List[Dict]]:
    """
    Ingest a file from disk, chunk its content, and build metadata.

    This variant is intended for offline ingestion (e.g., evaluation script).
    """
    per_page = load_file(path)

    all_chunks: List[str] = []
    all_metadata: List[Dict] = []

    for page_number, text in per_page:
        page_chunks = chunk_text_by_tokens(
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not page_chunks:
            continue
        page_metadata = build_chunk_metadata(
            filename=path.name,
            page_number=page_number,
            chunks=page_chunks,
        )
        all_chunks.extend(page_chunks)
        all_metadata.extend(page_metadata)

    return all_chunks, all_metadata

