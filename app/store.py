"""Document stores.

``DocumentStore`` keeps documents in process memory (bounded LRU): the default for
local use and tests. ``app.supabase_store.SupabaseStore`` extends it so documents
survive restarts and are shared by every serverless instance; the in-memory LRU is
then only a per-instance cache.

Only the extracted page text and the chunk settings define a document: chunks and
the search index are rebuilt from them deterministically (milliseconds for the
lexical index), so nothing derived needs to be stored.
"""
from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

from .chunking import Chunk, build_document_text, split_text
from .pdf_extract import ExtractedPDF
from .vector_store import VectorIndex


@dataclass
class Document:
    id: str
    filename: str
    size_bytes: int
    extracted: ExtractedPDF
    embedder: object
    owner: str = ""  # SHA-256 of the uploading browser's session key (see auth.py)
    chunk_size: int = 0
    chunk_overlap: int = 0
    chunks: list[Chunk] = field(default_factory=list)
    index: VectorIndex | None = None
    version: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    rebuild_lock: threading.Lock = field(default_factory=threading.Lock)
    page_starts: list[int] = field(default_factory=list)
    page_numbers: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        _, self.page_starts, self.page_numbers = build_document_text(self.extracted.pages)

    @property
    def embedding_provider(self) -> str:
        return getattr(self.embedder, "name", "unknown")

    def rechunk(self, chunk_size: int, chunk_overlap: int, version: int | None = None) -> None:
        """Split + embed outside the read lock, then swap atomically.

        ``version`` is the stored version when a persistent store dictates it;
        otherwise the local counter is incremented.
        """
        with self.rebuild_lock:
            chunks = split_text(self.extracted.pages, chunk_size, chunk_overlap)
            index = VectorIndex(self.embedder, [c.text for c in chunks])
            with self.lock:
                self.chunks, self.index = chunks, index
                self.chunk_size, self.chunk_overlap = chunk_size, chunk_overlap
                self.version = self.version + 1 if version is None else version

    def info(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "page_count": self.extracted.page_count,
            "empty_pages": self.extracted.empty_pages,
            "char_count": self.extracted.char_count,
            "embedding_provider": self.embedding_provider,
            "embedding_model": getattr(self.embedder, "model", ""),
        }

    def chunk_payload(self) -> dict:
        with self.lock:
            return {
                "document_id": self.id,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "version": self.version,
                "total": len(self.chunks),
                "chunks": [c.to_dict() for c in self.chunks],
            }


def new_document_id() -> str:
    return uuid.uuid4().hex  # 128 random bits: the id is the only key to a document


class DocumentStore:
    """In-memory store. Restarting the process clears it."""

    mode = "memory"
    direct_upload = False

    def __init__(self, max_documents: int, embedder=None) -> None:
        self._docs: OrderedDict[str, Document] = OrderedDict()
        self._lock = threading.Lock()
        self._max = max_documents
        self.embedder = embedder

    # --- cache helpers -------------------------------------------------------------
    def _remember(self, doc: Document) -> None:
        with self._lock:
            self._docs[doc.id] = doc
            self._docs.move_to_end(doc.id)
            while len(self._docs) > self._max:
                self._docs.popitem(last=False)

    def _cached(self, doc_id: str) -> Document | None:
        with self._lock:
            doc = self._docs.get(doc_id)
            if doc:
                self._docs.move_to_end(doc_id)
            return doc

    def _forget(self, doc_id: str) -> bool:
        with self._lock:
            return self._docs.pop(doc_id, None) is not None

    # --- public API ------------------------------------------------------------------
    def create(self, *, filename: str, size_bytes: int, extracted: ExtractedPDF, chunk_size: int,
               chunk_overlap: int, owner: str, doc_id: str | None = None,
               storage_path: str | None = None) -> Document:
        """Index a newly extracted PDF and store it. Raises if indexing fails."""
        doc = Document(id=doc_id or new_document_id(), filename=filename, size_bytes=size_bytes,
                       extracted=extracted, embedder=self.embedder, owner=owner)
        doc.rechunk(chunk_size, chunk_overlap)
        self._remember(doc)
        return doc

    def get(self, doc_id: str) -> Document | None:
        return self._cached(doc_id)

    def rechunk(self, doc: Document, chunk_size: int, chunk_overlap: int) -> Document:
        doc.rechunk(chunk_size, chunk_overlap)
        return doc

    def delete(self, doc_id: str) -> bool:
        return self._forget(doc_id)

    def cleanup_expired(self) -> int:
        return 0  # memory documents disappear with the process
