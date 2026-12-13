"""Embedding providers.

* ``local``  - BAAI/bge-small-en-v1.5 running on CPU through fastembed (ONNX).
               No API key; the ~70 MB model downloads once on first use.
* ``openai`` - OpenAI embeddings API (text-embedding-3-small by default).
* ``tfidf``  - Built-in sparse TF-IDF vectors. No download, no key. Used
               automatically if the local model cannot be loaded (e.g. offline).

Every provider returns L2-normalised vectors, so cosine similarity is a dot product.
"""
from __future__ import annotations

import hashlib
import logging
import re
import threading
from typing import Protocol

import httpx
import numpy as np

from .config import Settings

log = logging.getLogger("rag.embeddings")


class Embedder(Protocol):
    name: str
    model: str
    corpus_dependent: bool  # True if vectors depend on the corpus (TF-IDF)

    def fit_embed(self, texts: list[str]): ...
    def embed_query(self, text: str): ...


def _normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


class _CachedDenseEmbedder:
    """Shared caching for dense providers: re-chunking only embeds new texts."""

    corpus_dependent = False

    def __init__(self) -> None:
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _embed_passages(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def fit_embed(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        with self._lock:
            missing = [(k, t) for k, t in zip(keys, texts) if k not in self._cache]
        if missing:
            uniq = dict(missing)
            vecs = self._embed_passages(list(uniq.values()))
            with self._lock:
                for k, v in zip(uniq.keys(), vecs):
                    self._cache[k] = v
                if len(self._cache) > 200_000:  # crude bound on memory
                    self._cache.clear()
        with self._lock:
            return np.vstack([self._cache[k] for k in keys]) if keys else np.zeros((0, 1), np.float32)


class LocalEmbedder(_CachedDenseEmbedder):
    name = "local"

    def __init__(self, model: str) -> None:
        super().__init__()
        from fastembed import TextEmbedding  # imported lazily: optional dependency

        self.model = model
        self._model = TextEmbedding(model_name=model)
        # Warm-up / download check so failures surface at start-up, not mid-request.
        list(self._model.embed(["warm up"]))

    def _embed_passages(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self._model.passage_embed(texts, batch_size=32)), dtype=np.float32)
        return _normalise(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        vec = np.array(list(self._model.query_embed([text]))[0], dtype=np.float32)[None, :]
        return _normalise(vec)[0]


class OpenAIEmbedder(_CachedDenseEmbedder):
    name = "openai"
    url = "https://api.openai.com/v1/embeddings"

    def __init__(self, api_key: str, model: str, timeout: int) -> None:
        super().__init__()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.model = model
        self._client = httpx.Client(
            timeout=timeout, headers={"Authorization": f"Bearer {api_key}"}
        )

    def _call(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), 256):
            resp = self._client.post(self.url, json={"model": self.model, "input": texts[i : i + 256]})
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            out.extend(d["embedding"] for d in data)
        return _normalise(np.array(out, dtype=np.float32))

    def _embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._call(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._call([text])[0]


# --- TF-IDF -------------------------------------------------------------------
_TOKEN = re.compile(r"[a-z0-9]+")


def _light_stem(tok: str) -> str:
    """Very small stemmer so 'refunds'/'refund', 'policies'/'policy' match."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    out = []
    for t in _TOKEN.findall(text.lower()):
        if t in ENGLISH_STOP_WORDS or (len(t) == 1 and not t.isdigit()):
            continue
        t = _light_stem(t)
        if t not in ENGLISH_STOP_WORDS:
            out.append(t)
    return out


_TINY_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "for", "and", "or", "do",
    "doe", "did", "what", "which", "who", "how", "when", "where", "why", "be", "it", "thi", "this",
    "that", "with", "as", "by", "at", "from", "i", "you", "we", "they", "my", "our", "your", "can",
}


def loose_tokens(text: str) -> set[str]:
    """Stemmed tokens with only a tiny stop list (keeps verbs like 'take', 'cost')."""
    return {
        _light_stem(t) for t in _TOKEN.findall(text.lower()) if _light_stem(t) not in _TINY_STOP
    }


class TfidfEmbedder:
    """Sparse TF-IDF (unigrams + bigrams, sublinear tf). Re-fit per chunk set."""

    name = "tfidf"
    model = "lexical coverage + BM25"
    corpus_dependent = True

    def __init__(self) -> None:
        self._vectorizer = None

    def _new_vectorizer(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        return TfidfVectorizer(
            tokenizer=tokenize,
            lowercase=False,
            token_pattern=None,
            ngram_range=(1, 2),
            sublinear_tf=True,
            norm="l2",
        )

    def fit_embed(self, texts: list[str]):
        vec = self._new_vectorizer()
        try:
            matrix = vec.fit_transform(texts)
        except ValueError:  # empty vocabulary
            vec = None
            matrix = None
        # Return the fitted vectorizer alongside the matrix: each document keeps
        # its own vocabulary, so this object stays stateless across documents.
        return _TfidfIndexed(vec, matrix)

    def embed_query(self, text: str):  # pragma: no cover - use _TfidfIndexed.query
        raise RuntimeError("Use the fitted index returned by fit_embed")


class _TfidfIndexed:
    def __init__(self, vectorizer, matrix) -> None:
        self.vectorizer = vectorizer
        self.matrix = matrix

    def similarities(self, query: str) -> np.ndarray:
        if self.vectorizer is None:
            return np.zeros(0 if self.matrix is None else self.matrix.shape[0], dtype=np.float32)
        q = self.vectorizer.transform([query])
        return np.asarray((self.matrix @ q.T).toarray()).ravel().astype(np.float32)


# --- factory -----------------------------------------------------------------
_embedder_lock = threading.Lock()
_embedder: Embedder | TfidfEmbedder | None = None
_embedder_note = ""


def get_embedder(settings: Settings):
    """Create (once) the configured embedder, falling back to TF-IDF on failure."""
    global _embedder, _embedder_note
    with _embedder_lock:
        if _embedder is not None:
            return _embedder
        want = settings.embedding_provider
        try:
            if want == "local":
                _embedder = LocalEmbedder(settings.local_embedding_model)
            elif want == "openai":
                _embedder = OpenAIEmbedder(
                    settings.openai_api_key, settings.openai_embedding_model, settings.llm_timeout_s
                )
            elif want == "tfidf":
                _embedder = TfidfEmbedder()
            else:
                raise RuntimeError(f"Unknown EMBEDDING_PROVIDER '{want}'")
        except Exception as exc:
            _embedder_note = (
                f"Embedding provider '{want}' unavailable ({type(exc).__name__}: {exc}). "
                "Using the built-in TF-IDF retriever instead."
            )
            log.warning(_embedder_note)
            _embedder = TfidfEmbedder()
        return _embedder


def embedder_note() -> str:
    return _embedder_note


def reset_embedder() -> None:
    """Testing hook."""
    global _embedder, _embedder_note
    with _embedder_lock:
        _embedder = None
        _embedder_note = ""
