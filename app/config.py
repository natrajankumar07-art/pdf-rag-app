"""Central configuration, read from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

try:  # .env support is optional
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float | None:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# Chunking limits (from the product spec)
CHUNK_SIZE_DEFAULT = 1000
CHUNK_SIZE_MIN = 100
CHUNK_SIZE_MAX = 5000
CHUNK_OVERLAP_DEFAULT = 200
CHUNK_OVERLAP_MIN = 0
CHUNK_OVERLAP_MAX = 1000

INSUFFICIENT_INFO_ERROR = (
    "ERROR: The uploaded document does not contain sufficient information to answer this question."
)

VERCEL_MAX_UPLOAD_MB = 4  # Vercel's request body limit is 4.5 MB, multipart overhead included

# Default minimum cosine similarity per embedding provider. Different models put
# scores on different scales, so one number cannot fit all of them.
DEFAULT_THRESHOLDS = {
    "local": 0.50,   # BAAI/bge-small-en-v1.5 via fastembed
    "openai": 0.30,  # text-embedding-3-small
    "tfidf": 0.50,   # lexical concept coverage (no model): see app/lexical.py
}

# Lexical concept coverage a chunk needs to be used even when its dense score is
# below the dense threshold (dense providers only). Same scale as "tfidf" above.
DEFAULT_LEXICAL_THRESHOLD = 0.50


@dataclass
class Settings:
    # LLM
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").lower())
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    anthropic_model: str = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"))
    anthropic_api_url: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_URL", "https://api.anthropic.com/v1/messages")
    )
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    openai_api_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_URL", "https://api.openai.com/v1/chat/completions")
    )
    llm_timeout_s: int = field(default_factory=lambda: _int("LLM_TIMEOUT_SECONDS", 60))

    # Embeddings
    embedding_provider: str = field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "local").lower())
    local_embedding_model: str = field(
        default_factory=lambda: os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    openai_embedding_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )

    # Retrieval
    top_k: int = field(default_factory=lambda: _int("TOP_K", 5))
    min_similarity: float | None = field(default_factory=lambda: _float("MIN_SIMILARITY", None))
    min_lexical_coverage: float | None = field(default_factory=lambda: _float("MIN_LEXICAL_COVERAGE", None))

    # Upload limits
    # Vercel Functions reject request bodies over 4.5 MB before the app sees them, so
    # on Vercel the default is 4 MB: the UI then refuses bigger files with a clear
    # message instead of a bare 413. MAX_UPLOAD_MB still overrides it.
    max_upload_mb: int = field(
        default_factory=lambda: _int("MAX_UPLOAD_MB", VERCEL_MAX_UPLOAD_MB if os.getenv("VERCEL") else 50)
    )
    max_pages: int = field(default_factory=lambda: _int("MAX_PAGES", 2000))
    max_documents: int = field(default_factory=lambda: _int("MAX_DOCUMENTS", 10))

    def threshold_for(self, provider: str) -> float:
        if self.min_similarity is not None:
            return self.min_similarity
        return DEFAULT_THRESHOLDS.get(provider, 0.3)

    def lexical_threshold(self) -> float:
        if self.min_lexical_coverage is not None:
            return self.min_lexical_coverage
        return DEFAULT_LEXICAL_THRESHOLD


settings = Settings()
