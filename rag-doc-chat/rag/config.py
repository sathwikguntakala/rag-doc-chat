"""Central configuration. Every value can be overridden with an environment variable."""
import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Config:
    # Chunking
    chunk_size: int = int(_env("RAG_CHUNK_SIZE", "800"))      # characters
    chunk_overlap: int = int(_env("RAG_CHUNK_OVERLAP", "150"))  # characters
    # Retrieval
    top_k: int = int(_env("RAG_TOP_K", "4"))
    # Embeddings: "sbert" (sentence-transformers, local) or "tfidf" (offline fallback)
    embedder: str = _env("RAG_EMBEDDER", "sbert")
    sbert_model: str = _env("RAG_SBERT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    # LLM: "ollama", "groq", "gemini" or "none" (retrieval only, no generation)
    llm_provider: str = _env("RAG_LLM", "ollama")
    ollama_url: str = _env("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = _env("OLLAMA_MODEL", "llama3.2")
    groq_model: str = _env("GROQ_MODEL", "llama-3.1-8b-instant")
    gemini_model: str = _env("GEMINI_MODEL", "gemini-2.0-flash")
    # Free-tier model names change over time; override the env vars above if one is retired.
    request_timeout: int = int(_env("RAG_TIMEOUT", "120"))
    index_dir: str = _env("RAG_INDEX_DIR", ".rag_index")
