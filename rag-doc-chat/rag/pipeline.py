"""End-to-end RAG pipeline: ingest -> chunk -> embed -> index -> retrieve -> generate."""
from dataclasses import dataclass, field
from pathlib import Path

from .chunker import chunk_pages
from .config import Config
from .embeddings import get_embedder
from .llm import SYSTEM_PROMPT, LLMError, build_user_prompt, get_llm
from .loader import load_bytes, load_path
from .store import VectorStore


@dataclass
class Answer:
    text: str
    sources: list[dict] = field(default_factory=list)
    generated: bool = True  # False when only retrieval ran (no LLM)


class RAGPipeline:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.embedder = get_embedder(self.cfg.embedder, self.cfg.sbert_model)
        self.store = VectorStore(self.embedder)
        self._pages: list[dict] = []
        self._llm = None

    # ---- ingestion -------------------------------------------------------
    def ingest_pages(self, pages: list[dict]) -> int:
        """Add pages and (re)build the index. Returns total number of chunks."""
        self._pages.extend(pages)
        chunks = chunk_pages(self._pages, self.cfg.chunk_size, self.cfg.chunk_overlap)
        self.store.build(chunks)
        return len(chunks)

    def ingest_paths(self, paths: list[str | Path]) -> int:
        pages = []
        for p in paths:
            pages.extend(load_path(p))
        return self.ingest_pages(pages)

    def ingest_directory(self, directory: str | Path) -> int:
        files = sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in {".pdf", ".txt", ".md"})
        if not files:
            raise FileNotFoundError(f"No .pdf/.txt/.md files in {directory}")
        return self.ingest_paths(files)

    def ingest_upload(self, name: str, data: bytes) -> int:
        return self.ingest_pages(load_bytes(name, data))

    def configure(self, llm_provider: str | None = None, top_k: int | None = None) -> None:
        """Change generation settings without rebuilding the index."""
        if llm_provider is not None and llm_provider != self.cfg.llm_provider:
            self.cfg.llm_provider = llm_provider
            self._llm = None
        if top_k is not None:
            self.cfg.top_k = top_k

    def reset(self) -> None:
        self._pages = []
        self.store = VectorStore(self.embedder)

    # ---- query -----------------------------------------------------------
    def retrieve(self, question: str, k: int | None = None) -> list[dict]:
        return self.store.search(question, k or self.cfg.top_k)

    def ask(self, question: str, k: int | None = None) -> Answer:
        contexts = self.retrieve(question, k)
        if self._llm is None and self.cfg.llm_provider != "none":
            self._llm = get_llm(self.cfg)
        if self.cfg.llm_provider == "none":
            top = contexts[0]
            return Answer(
                text=f"(retrieval only) Best match, {top['source']} p.{top['page']}:\n\n{top['text']}",
                sources=contexts,
                generated=False,
            )
        try:
            text = self._llm.generate(SYSTEM_PROMPT, build_user_prompt(question, contexts))
        except LLMError as e:
            return Answer(text=f"LLM error: {e}", sources=contexts, generated=False)
        return Answer(text=text, sources=contexts)
