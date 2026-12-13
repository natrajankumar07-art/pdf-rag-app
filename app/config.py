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


def _int_or_none(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    try:
        return int(raw) if raw else None
    except ValueError:
        return None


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
    # Vercel functions should use the built-in lexical retriever by default:
    # downloading and loading the local ONNX model is unreliable in serverless
    # cold starts. Local development keeps the stronger local model by default.
    # An explicit EMBEDDING_PROVIDER value always takes precedence.
    embedding_provider: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_PROVIDER", "tfidf" if os.getenv("VERCEL") else "local"
        ).lower()
    )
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

    # Storage: "auto" uses Supabase when SUPABASE_URL and a secret key are set.
    storage_backend: str = field(default_factory=lambda: os.getenv("STORAGE_BACKEND", "auto").strip().lower())
    supabase_url: str = field(default_factory=lambda: os.getenv("SUPABASE_URL", "").strip())
    # New projects: an sb_secret_... key. Older projects: the service_role key.
    supabase_secret_key: str = field(
        default_factory=lambda: (os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    )
    # Optional public key (sb_publishable_... or anon). Only sent by the browser as
    # `apikey` with direct uploads; never needed for anything else.
    supabase_publishable_key: str = field(
        default_factory=lambda: (os.getenv("SUPABASE_PUBLISHABLE_KEY") or os.getenv("SUPABASE_ANON_KEY") or "").strip()
    )
    supabase_bucket: str = field(default_factory=lambda: os.getenv("SUPABASE_BUCKET", "documents").strip())
    document_ttl_hours: float = field(default_factory=lambda: _float("DOCUMENT_TTL_HOURS", 24.0))
    cron_secret: str = field(default_factory=lambda: os.getenv("CRON_SECRET", ""))

    # Upload limits. Leave MAX_UPLOAD_MB unset for the default:
    # * 50 MB locally, and with Supabase (browsers upload straight to Storage);
    # * 4 MB on Vercel without Supabase: Vercel rejects request bodies over
    #   4.5 MB before the app sees them, so the UI refuses bigger files up front.
    max_upload_mb: int | None = field(default_factory=lambda: _int_or_none("MAX_UPLOAD_MB"))
    max_pages: int = field(default_factory=lambda: _int("MAX_PAGES", 2000))
    max_documents: int = field(default_factory=lambda: _int("MAX_DOCUMENTS", 10))

    def __post_init__(self) -> None:
        if self.max_upload_mb is None:
            small = os.getenv("VERCEL") and not self.use_supabase
            self.max_upload_mb = VERCEL_MAX_UPLOAD_MB if small else 50

    @property
    def use_supabase(self) -> bool:
        if self.storage_backend == "memory":
            return False
        configured = bool(self.supabase_url and self.supabase_secret_key)
        if self.storage_backend == "supabase" and not configured:
            raise RuntimeError("STORAGE_BACKEND=supabase needs SUPABASE_URL and SUPABASE_SECRET_KEY.")
        return configured

    def threshold_for(self, provider: str) -> float:
        if self.min_similarity is not None:
            return self.min_similarity
        return DEFAULT_THRESHOLDS.get(provider, 0.3)

    def lexical_threshold(self) -> float:
        if self.min_lexical_coverage is not None:
            return self.min_lexical_coverage
        return DEFAULT_LEXICAL_THRESHOLD


settings = Settings()
