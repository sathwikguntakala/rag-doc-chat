"""Sentence-aware chunking with overlap. Chunks never cross page boundaries,
so every chunk can be cited with an exact source and page number."""
import re

_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _sentences(text: str) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    return [s.strip() for s in _SPLIT.split(text) if s and s.strip()]


def chunk_pages(pages: list[dict], chunk_size: int = 800, overlap: int = 150) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks: list[dict] = []

    def emit(sents: list[str], page: dict) -> None:
        chunks.append({
            "id": len(chunks),
            "text": " ".join(sents),
            "source": page["source"],
            "page": page["page"],
        })

    for page in pages:
        current: list[str] = []
        length = 0
        for sent in _sentences(page["text"]):
            if current and length + len(sent) + 1 > chunk_size:
                emit(current, page)
                # carry trailing sentences forward as overlap
                keep: list[str] = []
                kept_len = 0
                for prev in reversed(current):
                    if kept_len + len(prev) > overlap:
                        break
                    keep.insert(0, prev)
                    kept_len += len(prev) + 1
                current, length = keep, kept_len
            current.append(sent)
            length += len(sent) + 1
        if current:
            emit(current, page)
    return chunks
