"""Dense-embedding code path (used by the local and OpenAI providers), with a fake model."""
import numpy as np

from app.embeddings import _CachedDenseEmbedder, _normalise, tokenize
from app.vector_store import VectorIndex


class FakeDense(_CachedDenseEmbedder):
    name = "fake-dense"
    model = "hash-64"

    def __init__(self):
        super().__init__()
        self.calls = 0

    def _vec(self, text):
        v = np.zeros(64, dtype=np.float32)
        for t in tokenize(text):
            v[hash(t) % 64] += 1
        return v

    def _embed_passages(self, texts):
        self.calls += len(texts)
        return _normalise(np.vstack([self._vec(t) for t in texts]))

    def embed_query(self, text):
        return _normalise(self._vec(text)[None, :])[0]


def test_dense_index_search_and_cache():
    emb = FakeDense()
    texts = ["solar panel warranty is 25 years", "refund within 45 days", "support by phone and email"]
    idx = VectorIndex(emb, texts)
    hits = idx.search("how long is the panel warranty", top_k=2)
    assert hits[0].index == 0 and hits[0].score > hits[1].score
    assert -1.0001 <= hits[1].score <= 1.0001
    # Re-chunking with overlapping texts only embeds the new ones.
    VectorIndex(emb, texts + ["a brand new chunk"])
    assert emb.calls == 4
