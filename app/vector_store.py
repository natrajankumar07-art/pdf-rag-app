"""Per-document search index: lexical concept coverage, plus dense vectors when available.

For a single uploaded document (up to a few thousand chunks) exact search is fast
(well under 10 ms) and has no index to tune, so FAISS would add a dependency
without a benefit.

* TF-IDF provider (no model, no key): chunks are ranked by lexical concept coverage
  (see ``lexical.py``); ``score`` is that coverage, in [0, 1].
* Dense providers (local bge / OpenAI): dense cosine and lexical rankings are merged
  with reciprocal rank fusion, so exact names ("Schneider Electric") that embeddings
  blur are still found. ``score`` is the dense cosine and ``lexical`` the coverage;
  a chunk is used if either one clears its threshold.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embeddings import TfidfEmbedder
from .lexical import LexicalIndex, parse_query

RRF_K = 60


@dataclass
class Hit:
    index: int      # position in the chunk list
    score: float    # primary score (dense cosine, or lexical coverage for TF-IDF)
    lexical: float = 0.0  # lexical concept coverage in [0, 1]


class VectorIndex:
    def __init__(self, embedder, texts: list[str]) -> None:
        self.embedder = embedder
        self.size = len(texts)
        self.lexical = LexicalIndex(texts)
        self.dense = not isinstance(embedder, TfidfEmbedder)
        self._matrix = embedder.fit_embed(texts) if (self.dense and texts) else None

    def similarities(self, query: str) -> np.ndarray:
        """Dense cosine similarities (dense providers only)."""
        if self.size == 0 or self._matrix is None:
            return np.zeros(self.size, dtype=np.float32)
        q = self.embedder.embed_query(query)
        return self._matrix @ q

    def search(self, query: str, top_k: int) -> list[Hit]:
        if self.size == 0:
            return []
        cov, bm25 = self.lexical.scores(parse_query(query))
        lex_order = sorted(range(self.size), key=lambda i: (-cov[i], -bm25[i], i))
        k = min(top_k, self.size)
        if not self.dense:
            return [Hit(index=i, score=float(cov[i]), lexical=float(cov[i])) for i in lex_order[:k]]

        sims = self.similarities(query)
        dense_order = list(np.argsort(-sims, kind="stable"))
        fused: dict[int, float] = {}
        for rank, i in enumerate(dense_order[:k]):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank)
        for rank, i in enumerate(lex_order[:k]):
            if cov[i] > 0:
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
        top = sorted(fused, key=lambda i: (-fused[i], -sims[i]))[:k]
        return [Hit(index=i, score=float(sims[i]), lexical=float(cov[i])) for i in top]
