"""Embedding backends.

sbert  -> sentence-transformers, runs locally and free (downloads the model once).
tfidf  -> scikit-learn TF-IDF, fully offline. Used for tests/CI and as a keyword baseline.
"""
import numpy as np


class SbertEmbedder:
    name = "sbert"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> None:  # nothing to fit
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))
        self._fitted = False

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)
        self._fitted = True

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder must be fit() on the corpus first")
        mat = self.vectorizer.transform(texts).toarray().astype("float32")
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms


def get_embedder(kind: str, sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
    if kind == "sbert":
        return SbertEmbedder(sbert_model)
    if kind == "tfidf":
        return TfidfEmbedder()
    raise ValueError(f"Unknown embedder '{kind}' (use 'sbert' or 'tfidf')")
