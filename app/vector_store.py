"""Lightweight in-memory vector index with cosine-similarity search.

For a single uploaded document (up to a few thousand chunks) an exact NumPy
dot product over normalised vectors is fast (well under 10 ms) and has no index
to tune, so FAISS would add a dependency without a benefit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embeddings import TfidfEmbedder


@dataclass
class Hit:
    index: int  # position in the chunk list
    score: float


class VectorIndex:
    def __init__(self, embedder, texts: list[str]) -> None:
        self.embedder = embedder
        self.size = len(texts)
        if isinstance(embedder, TfidfEmbedder):
            self._tfidf = embedder.fit_embed(texts)
            self._matrix = None
        else:
            self._tfidf = None
            self._matrix = embedder.fit_embed(texts) if texts else None

    def similarities(self, query: str) -> np.ndarray:
        if self.size == 0:
            return np.zeros(0, dtype=np.float32)
        if self._tfidf is not None:
            return self._tfidf.similarities(query)
        q = self.embedder.embed_query(query)
        return self._matrix @ q

    def search(self, query: str, top_k: int) -> list[Hit]:
        sims = self.similarities(query)
        if sims.size == 0:
            return []
        k = min(top_k, sims.size)
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [Hit(index=int(i), score=float(sims[i])) for i in top]
