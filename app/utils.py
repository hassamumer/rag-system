import os
from dotenv import load_dotenv


def load_env():
    """Load environment variables from a .env file if present."""
    load_dotenv()


def get_openai_api_key() -> str:
    """Return the OpenAI API key or raise a helpful error if missing."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. "
            "Create a .env file based on .env.example and set your API key."
        )
    return api_key


def get_openai_model() -> str:
    """Return the OpenAI chat model name, with a sensible default."""
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def get_chroma_db_dir() -> str:
    """Return the directory where ChromaDB will persist its data."""
    return os.getenv("CHROMA_DB_DIR", "data/chroma_db")


def ensure_directory(path: str) -> None:
    """Create a directory (and parents) if it does not exist."""
    os.makedirs(path, exist_ok=True)

