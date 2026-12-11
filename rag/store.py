"""FAISS vector store with cosine similarity (inner product on normalised vectors)."""
import json
from pathlib import Path

import faiss
import numpy as np


class VectorStore:
    def __init__(self, embedder):
        self.embedder = embedder
        self.index = None
        self.chunks: list[dict] = []

    def build(self, chunks: list[dict]) -> None:
        if not chunks:
            raise ValueError("No chunks to index")
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        self.embedder.fit(texts)
        vecs = self.embedder.encode(texts)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    def search(self, query: str, k: int = 4) -> list[dict]:
        if self.index is None:
            raise RuntimeError("Index is empty. Ingest documents first.")
        k = min(k, len(self.chunks))
        qvec = self.embedder.encode([query])
        scores, ids = self.index.search(qvec, k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            hit = dict(self.chunks[idx])
            hit["score"] = float(score)
            results.append(hit)
        return results

    def save(self, directory: str) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "chunks.json").write_text(json.dumps(self.chunks), encoding="utf-8")

    @classmethod
    def load(cls, directory: str, embedder) -> "VectorStore":
        """Chunks are persisted; vectors are rebuilt (fast for small corpora, and
        keeps the TF-IDF vocabulary consistent with the saved chunks)."""
        chunks = json.loads((Path(directory) / "chunks.json").read_text(encoding="utf-8"))
        store = cls(embedder)
        store.build(chunks)
        return store
