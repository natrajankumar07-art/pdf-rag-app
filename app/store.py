"""In-memory document store (bounded LRU). Restarting the server clears it."""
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

    def rechunk(self, chunk_size: int, chunk_overlap: int) -> None:
        """Split + embed outside the read lock, then swap atomically."""
        with self.rebuild_lock:
            chunks = split_text(self.extracted.pages, chunk_size, chunk_overlap)
            index = VectorIndex(self.embedder, [c.text for c in chunks])
            with self.lock:
                self.chunks, self.index = chunks, index
                self.chunk_size, self.chunk_overlap = chunk_size, chunk_overlap
                self.version += 1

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


class DocumentStore:
    def __init__(self, max_documents: int) -> None:
        self._docs: OrderedDict[str, Document] = OrderedDict()
        self._lock = threading.Lock()
        self._max = max_documents

    def add(self, **kwargs) -> Document:
        doc = Document(id=uuid.uuid4().hex[:12], **kwargs)
        with self._lock:
            self._docs[doc.id] = doc
            while len(self._docs) > self._max:
                self._docs.popitem(last=False)
        return doc

    def get(self, doc_id: str) -> Document | None:
        with self._lock:
            doc = self._docs.get(doc_id)
            if doc:
                self._docs.move_to_end(doc_id)
            return doc

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            return self._docs.pop(doc_id, None) is not None
