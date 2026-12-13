"""Persistent document storage on Supabase (Storage for PDFs, Postgres for state).

Layout (see supabase/schema.sql):

* Storage bucket ``documents`` (private): the uploaded PDF at ``<owner>/<document id>.pdf``.
  Browsers upload straight to it with a signed upload URL, so PDFs never pass
  through the 4.5 MB Vercel request limit.
* Table ``public.documents``: one row per document with the extracted page text,
  the current chunk settings, a version number and an expiry time.

Every serverless instance can rebuild a document from its row; the in-memory LRU
of ``DocumentStore`` is a per-instance cache. Before serving a cached document the
store reads the row's version (a few bytes), so a re-chunk made on another
instance is picked up immediately. Re-chunks use optimistic concurrency
(``PATCH ... where version = N``).

Only the server talks to Supabase with the secret (service role) key; RLS is on
with no policies, so the public keys cannot read the table.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import httpx

from .pdf_extract import ExtractedPDF, PageText
from .store import Document, DocumentStore

log = logging.getLogger("rag.supabase")

TABLE = "documents"
FRESHNESS_FIELDS = "id,version,chunk_size,chunk_overlap,expires_at"


class StorageError(Exception):
    """Supabase request failed (network, auth, missing bucket or table)."""


class ObjectTooLarge(StorageError):
    pass


class ObjectNotFound(StorageError):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class SupabaseClient:
    """The handful of Supabase REST calls the app needs (httpx, no SDK)."""

    def __init__(self, url: str, secret_key: str, bucket: str, timeout: float = 30.0,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.url = url.rstrip("/")
        self.bucket = bucket
        headers = {"apikey": secret_key}
        # Legacy service_role keys are JWTs and go in Authorization as well. The newer
        # sb_secret_... keys are not JWTs and must only be sent as `apikey`.
        if secret_key.startswith("eyJ"):
            headers["Authorization"] = f"Bearer {secret_key}"
        self._http = httpx.Client(timeout=timeout, headers=headers, transport=transport)

    # --- helpers ---------------------------------------------------------------------
    def _check(self, resp: httpx.Response, what: str) -> httpx.Response:
        if resp.status_code >= 400:
            raise StorageError(f"Supabase {what} failed ({resp.status_code}): {resp.text[:200]}")
        return resp

    def _object_path(self, path: str) -> str:
        return f"{quote(self.bucket)}/{quote(path)}"

    # --- storage ---------------------------------------------------------------------
    def create_signed_upload_url(self, path: str) -> str:
        """Absolute URL (with ?token=) a browser can PUT the file to. Valid for 2 hours."""
        try:
            resp = self._http.post(f"{self.url}/storage/v1/object/upload/sign/{self._object_path(path)}", json={})
        except httpx.HTTPError as exc:
            raise StorageError(f"Supabase storage unreachable: {exc}") from exc
        rel = self._check(resp, "signed upload URL").json().get("url", "")
        if "token=" not in rel:
            raise StorageError("Supabase did not return an upload token.")
        return f"{self.url}/storage/v1{rel}"

    def download(self, path: str, max_bytes: int) -> bytes:
        url = f"{self.url}/storage/v1/object/{self._object_path(path)}"
        try:
            with self._http.stream("GET", url) as resp:
                if resp.status_code in (400, 404):
                    raise ObjectNotFound(path)
                self._check(resp, "download")
                declared = int(resp.headers.get("content-length") or 0)
                if declared > max_bytes:
                    raise ObjectTooLarge(path)
                buf = bytearray()
                for part in resp.iter_bytes():
                    buf.extend(part)
                    if len(buf) > max_bytes:
                        raise ObjectTooLarge(path)
                return bytes(buf)
        except httpx.HTTPError as exc:
            raise StorageError(f"Supabase storage unreachable: {exc}") from exc

    def remove(self, paths: list[str]) -> None:
        if not paths:
            return
        try:
            resp = self._http.request("DELETE", f"{self.url}/storage/v1/object/{quote(self.bucket)}",
                                      json={"prefixes": paths})
        except httpx.HTTPError as exc:
            raise StorageError(f"Supabase storage unreachable: {exc}") from exc
        self._check(resp, "delete objects")

    # --- table (PostgREST) -------------------------------------------------------------
    def _rest(self, method: str, params: dict | None = None, json=None, prefer: str | None = None) -> list:
        headers = {"Prefer": prefer} if prefer else {}
        try:
            resp = self._http.request(method, f"{self.url}/rest/v1/{TABLE}", params=params,
                                      json=json, headers=headers)
        except httpx.HTTPError as exc:
            raise StorageError(f"Supabase database unreachable: {exc}") from exc
        self._check(resp, f"{method} {TABLE}")
        return resp.json() if resp.content else []

    def select(self, doc_id: str, fields: str = "*") -> dict | None:
        rows = self._rest("GET", {"id": f"eq.{doc_id}", "select": fields})
        return rows[0] if rows else None

    def insert(self, row: dict) -> dict:
        return self._rest("POST", json=row, prefer="return=representation")[0]

    def update_if_version(self, doc_id: str, version: int, changes: dict) -> dict | None:
        rows = self._rest("PATCH", {"id": f"eq.{doc_id}", "version": f"eq.{version}"}, json=changes,
                          prefer="return=representation")
        return rows[0] if rows else None

    def delete_rows(self, ids: list[str]) -> None:
        if ids:
            self._rest("DELETE", {"id": f"in.({','.join(ids)})"})

    def expired(self, now: datetime, limit: int = 500) -> list[dict]:
        return self._rest("GET", {"expires_at": f"lt.{_iso(now)}", "select": "id,storage_path",
                                  "limit": str(limit)})


class SupabaseStore(DocumentStore):
    mode = "supabase"
    direct_upload = True

    def __init__(self, client: SupabaseClient, max_documents: int, ttl_hours: float, embedder=None) -> None:
        super().__init__(max_documents, embedder)
        self.client = client
        self.ttl = timedelta(hours=ttl_hours)

    @staticmethod
    def object_path(owner: str, doc_id: str) -> str:
        """Uploads live under the owner's hash, so a browser can only ever process
        (and so read) a PDF it uploaded itself, even if it learns another id."""
        return f"{owner}/{doc_id}.pdf"

    # --- direct upload ---------------------------------------------------------------
    def signed_upload_url(self, owner: str, doc_id: str) -> str:
        return self.client.create_signed_upload_url(self.object_path(owner, doc_id))

    def download_upload(self, owner: str, doc_id: str, max_bytes: int) -> bytes:
        return self.client.download(self.object_path(owner, doc_id), max_bytes)

    def discard_upload(self, owner: str, doc_id: str) -> None:
        try:
            self.client.remove([self.object_path(owner, doc_id)])
        except StorageError as exc:  # best effort: the daily cleanup retries
            log.warning("Could not delete upload %s: %s", doc_id, exc)

    # --- store API -------------------------------------------------------------------
    def create(self, *, filename, size_bytes, extracted: ExtractedPDF, chunk_size, chunk_overlap,
               owner, doc_id=None, storage_path=None) -> Document:
        doc = super().create(filename=filename, size_bytes=size_bytes, extracted=extracted,
                             chunk_size=chunk_size, chunk_overlap=chunk_overlap, owner=owner, doc_id=doc_id)
        now = _now()
        try:
            row = self.client.insert({
                "id": doc.id,
                "owner_hash": owner,
                "filename": filename,
                "size_bytes": size_bytes,
                "storage_path": storage_path,
                "page_count": extracted.page_count,
                "empty_pages": extracted.empty_pages,
                "pages": [{"number": p.number, "text": p.text} for p in extracted.pages],
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "version": 1,
                "created_at": _iso(now),
                "expires_at": _iso(now + self.ttl),
            })
        except StorageError:
            self._forget(doc.id)
            raise
        doc.version = row["version"]
        return doc

    def _expired(self, row: dict) -> bool:
        return _parse_ts(row["expires_at"]) <= _now()

    def get(self, doc_id: str) -> Document | None:
        cached = self._cached(doc_id)
        if cached is not None:
            meta = self.client.select(doc_id, FRESHNESS_FIELDS)
            if meta is None or self._expired(meta):
                self._forget(doc_id)
                return None
            if meta["version"] != cached.version:  # re-chunked on another instance
                cached.rechunk(meta["chunk_size"], meta["chunk_overlap"], version=meta["version"])
            return cached
        row = self.client.select(doc_id)
        if row is None or self._expired(row):
            return None
        return self._load(row)

    def _load(self, row: dict) -> Document:
        pages = [PageText(number=p["number"], text=p["text"]) for p in row["pages"]]
        extracted = ExtractedPDF(pages=pages, page_count=row["page_count"], empty_pages=row["empty_pages"])
        doc = Document(id=row["id"], filename=row["filename"], size_bytes=row["size_bytes"],
                       extracted=extracted, embedder=self.embedder, owner=row.get("owner_hash") or "")
        doc.rechunk(row["chunk_size"], row["chunk_overlap"], version=row["version"])
        self._remember(doc)
        return doc

    def rechunk(self, doc: Document, chunk_size: int, chunk_overlap: int) -> Document:
        """Apply new settings and persist them; retry if another instance got there first."""
        for _ in range(5):
            row = self.client.update_if_version(
                doc.id, doc.version,
                {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap, "version": doc.version + 1},
            )
            if row is not None:
                doc.rechunk(chunk_size, chunk_overlap, version=row["version"])
                return doc
            meta = self.client.select(doc.id, FRESHNESS_FIELDS)
            if meta is None:
                self._forget(doc.id)
                raise KeyError(doc.id)
            doc.version = meta["version"]  # lost the race: retry on top of the newer version
        raise StorageError("Could not save the chunk settings: too many concurrent changes.")

    def delete(self, doc_id: str) -> bool:
        self._forget(doc_id)
        row = self.client.select(doc_id, "id,storage_path")
        if row is None:
            return False
        if row.get("storage_path"):
            self.client.remove([row["storage_path"]])
        self.client.delete_rows([doc_id])
        return True

    def cleanup_expired(self) -> int:
        """Delete expired rows and their PDFs. Returns the number of documents removed."""
        total = 0
        while True:
            rows = self.client.expired(_now())
            if not rows:
                return total
            self.client.remove([r["storage_path"] for r in rows if r.get("storage_path")])
            self.client.delete_rows([r["id"] for r in rows])
            for r in rows:
                self._forget(r["id"])
            total += len(rows)
