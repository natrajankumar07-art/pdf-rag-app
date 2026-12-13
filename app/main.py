"""FastAPI application: REST API + static frontend."""
from __future__ import annotations

import hmac
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError, model_validator

from . import auth, config
from .config import settings
from .embeddings import embedder_note, get_embedder
from .llm import LLMError, make_llm
from .pdf_extract import PDFError, extract_pdf
from .rag import answer_question
from .store import DocumentStore, new_document_id
from .supabase_store import ObjectNotFound, ObjectTooLarge, StorageError, SupabaseClient, SupabaseStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag.api")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading embedding provider '%s'...", settings.embedding_provider)
    embedder = await run_in_threadpool(get_embedder, settings)
    app.state.embedder = embedder
    store.embedder = embedder
    if not hasattr(app.state, "llm"):
        app.state.llm = make_llm(settings)
    log.info(
        "Ready. embeddings=%s (%s) llm=%s storage=%s",
        embedder.name, getattr(embedder, "model", ""),
        f"{app.state.llm.name}:{app.state.llm.model}" if app.state.llm else "extractive (no API key)",
        store.mode,
    )
    yield


def make_store(s) -> DocumentStore:
    if s.use_supabase:
        client = SupabaseClient(s.supabase_url, s.supabase_secret_key, s.supabase_bucket)
        return SupabaseStore(client, s.max_documents, s.document_ttl_hours)
    return DocumentStore(s.max_documents)


app = FastAPI(title="PDF RAG", version="1.0.0", lifespan=lifespan)
auth.install(app)
store = make_store(settings)
_DOC_ID = re.compile(r"^[0-9a-f]{32}$")


# --- schemas -------------------------------------------------------------------
def _check_overlap(size: int, overlap: int) -> None:
    if overlap >= size:
        raise ValueError(f"Chunk overlap ({overlap}) must be smaller than chunk size ({size}).")


class ChunkSettings(BaseModel):
    chunk_size: int = Field(config.CHUNK_SIZE_DEFAULT, ge=config.CHUNK_SIZE_MIN, le=config.CHUNK_SIZE_MAX)
    chunk_overlap: int = Field(
        config.CHUNK_OVERLAP_DEFAULT, ge=config.CHUNK_OVERLAP_MIN, le=config.CHUNK_OVERLAP_MAX
    )

    @model_validator(mode="after")
    def _overlap_lt_size(self):
        _check_overlap(self.chunk_size, self.chunk_overlap)
        return self


class Question(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class UploadRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    size_bytes: int = Field(..., ge=0)


class ProcessRequest(ChunkSettings):
    filename: str = Field(..., min_length=1, max_length=255)


@app.exception_handler(StorageError)
async def _storage_handler(_: Request, exc: StorageError):
    log.error("Storage error: %s", exc)
    return JSONResponse(status_code=503,
                        content={"detail": "Document storage is unavailable right now. Please try again."})


@app.exception_handler(RequestValidationError)
async def _validation_handler(_: Request, exc: RequestValidationError):
    msgs = []
    for err in exc.errors():
        field = ".".join(str(p) for p in err.get("loc", [])[1:]) or "request"
        msg = str(err.get("msg", "Invalid value")).removeprefix("Value error, ")
        msgs.append(msg if field == "request" else f"{field}: {msg}")
    return JSONResponse(status_code=422, content={"detail": "; ".join(msgs)})


# --- routes -----------------------------------------------------------------
@app.get("/api/config")
def get_config():
    emb = app.state.embedder
    llm = app.state.llm
    return {
        "chunk_size": {"default": config.CHUNK_SIZE_DEFAULT, "min": config.CHUNK_SIZE_MIN, "max": config.CHUNK_SIZE_MAX},
        "chunk_overlap": {"default": config.CHUNK_OVERLAP_DEFAULT, "min": config.CHUNK_OVERLAP_MIN, "max": config.CHUNK_OVERLAP_MAX},
        "max_upload_mb": settings.max_upload_mb,
        "max_pages": settings.max_pages,
        "embedding": {"provider": emb.name, "model": getattr(emb, "model", ""), "note": embedder_note()},
        "llm": {"provider": llm.name, "model": llm.model} if llm else None,
        "mode": "llm" if llm else "extractive",
        "similarity_threshold": settings.threshold_for(emb.name),
        "top_k": settings.top_k,
        "error_message": config.INSUFFICIENT_INFO_ERROR,
        "storage": store.mode,
        "upload": "direct" if store.direct_upload else "multipart",
    }


@app.post("/api/documents")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    chunk_size: int = Form(config.CHUNK_SIZE_DEFAULT),
    chunk_overlap: int = Form(config.CHUNK_OVERLAP_DEFAULT),
):
    try:
        params = ChunkSettings(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    except ValidationError as exc:
        msgs = []
        for err in exc.errors():
            msg = str(err.get("msg", "Invalid value")).removeprefix("Value error, ")
            loc = ".".join(str(p) for p in err.get("loc", []))
            msgs.append(f"{loc}: {msg}" if loc else msg)
        raise HTTPException(422, "; ".join(msgs)) from exc

    name = file.filename or "document.pdf"
    if not name.lower().endswith(".pdf"):
        raise HTTPException(415, "Only PDF files are supported (.pdf).")

    limit = settings.max_upload_mb * 1024 * 1024
    buf = bytearray()
    while True:
        part = await file.read(1024 * 1024)
        if not part:
            break
        buf.extend(part)
        if len(buf) > limit:
            raise HTTPException(413, f"File is larger than the {settings.max_upload_mb} MB limit.")

    try:
        extracted = await run_in_threadpool(extract_pdf, bytes(buf), settings.max_pages)
    except PDFError as exc:
        raise HTTPException(422, str(exc)) from exc

    doc = await _index(name, len(buf), extracted, params, owner=request.state.owner)
    return {"document": doc.info(), **doc.chunk_payload()}


async def _index(name: str, size: int, extracted, params: ChunkSettings, owner: str, doc_id=None,
                 storage_path=None):
    try:
        return await run_in_threadpool(
            lambda: store.create(filename=name, size_bytes=size, extracted=extracted,
                                 chunk_size=params.chunk_size, chunk_overlap=params.chunk_overlap,
                                 owner=owner, doc_id=doc_id, storage_path=storage_path))
    except StorageError:
        raise
    except Exception as exc:
        log.exception("Indexing failed")
        raise HTTPException(500, f"Indexing failed: {exc}") from exc


def _pdf_name(name: str) -> str:
    name = name.strip().replace("\\", "/").rsplit("/", 1)[-1] or "document.pdf"
    if not name.lower().endswith(".pdf"):
        raise HTTPException(415, "Only PDF files are supported (.pdf).")
    return name


# --- direct upload (Supabase): the browser sends the PDF straight to Storage ------------
@app.post("/api/uploads")
async def create_upload(req: UploadRequest, request: Request):
    """Step 1: reserve a document id and return a signed URL to upload the PDF to."""
    if not store.direct_upload:
        raise HTTPException(404, "Direct upload is not enabled on this server; POST the file to /api/documents.")
    _pdf_name(req.filename)
    if req.size_bytes == 0:
        raise HTTPException(422, "The uploaded file is empty.")
    if req.size_bytes > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File is larger than the {settings.max_upload_mb} MB limit.")
    doc_id = new_document_id()
    url = await run_in_threadpool(store.signed_upload_url, request.state.owner, doc_id)
    headers = {"x-upsert": "false"}
    if settings.supabase_publishable_key:
        headers["apikey"] = settings.supabase_publishable_key
    return {"document_id": doc_id, "upload_url": url, "headers": headers, "expires_in": 7200}


@app.post("/api/documents/{doc_id}/process")
async def process_upload(doc_id: str, req: ProcessRequest, request: Request):
    """Step 2: after the browser uploaded the PDF, extract, chunk, index and store it."""
    if not store.direct_upload:
        raise HTTPException(404, "Direct upload is not enabled on this server.")
    if not _DOC_ID.match(doc_id):
        raise HTTPException(404, "Upload not found.")
    name = _pdf_name(req.filename)
    owner = request.state.owner
    existing = await run_in_threadpool(store.get, doc_id)
    if existing:  # repeated request: the document is already processed
        if not auth.same_owner(existing.owner, owner):
            raise HTTPException(404, "Upload not found.")
        return {"document": existing.info(), **existing.chunk_payload()}
    limit = settings.max_upload_mb * 1024 * 1024
    try:
        data = await run_in_threadpool(store.download_upload, owner, doc_id, limit)
    except ObjectNotFound as exc:
        raise HTTPException(404, "Upload not found. Please upload the file again.") from exc
    except ObjectTooLarge as exc:
        await run_in_threadpool(store.discard_upload, owner, doc_id)
        raise HTTPException(413, f"File is larger than the {settings.max_upload_mb} MB limit.") from exc
    try:
        extracted = await run_in_threadpool(extract_pdf, data, settings.max_pages)
    except PDFError as exc:
        await run_in_threadpool(store.discard_upload, owner, doc_id)
        raise HTTPException(422, str(exc)) from exc
    doc = await _index(name, len(data), extracted, req, owner=owner, doc_id=doc_id,
                       storage_path=store.object_path(owner, doc_id))
    return {"document": doc.info(), **doc.chunk_payload()}


_NOT_FOUND = "Document not found. It may have expired; please upload it again."


async def _get_doc(doc_id: str, request: Request):
    """The document, if it exists and belongs to this browser. Someone else's document
    gets the same 404 as a missing one, so ids cannot be probed."""
    doc = await run_in_threadpool(store.get, doc_id) if _DOC_ID.match(doc_id) else None
    if not doc or not auth.same_owner(doc.owner, request.state.owner):
        raise HTTPException(404, _NOT_FOUND)
    return doc


@app.get("/api/documents/{doc_id}")
async def get_document(doc_id: str, request: Request):
    doc = await _get_doc(doc_id, request)
    return {"document": doc.info(), **doc.chunk_payload()}


@app.post("/api/documents/{doc_id}/chunks")
async def rechunk_document(doc_id: str, params: ChunkSettings, request: Request):
    doc = await _get_doc(doc_id, request)
    try:
        await run_in_threadpool(store.rechunk, doc, params.chunk_size, params.chunk_overlap)
    except KeyError as exc:
        raise HTTPException(404, _NOT_FOUND) from exc
    return doc.chunk_payload()


@app.post("/api/documents/{doc_id}/ask")
async def ask(doc_id: str, q: Question, request: Request):
    doc = await _get_doc(doc_id, request)
    question = q.question.strip()
    if not question:
        raise HTTPException(422, "Please enter a question.")
    try:
        result = await run_in_threadpool(answer_question, doc, question, settings, app.state.llm)
    except LLMError as exc:
        log.warning("LLM failure: %s", exc)
        raise HTTPException(502, f"The language model request failed: {exc}") from exc
    return result.to_dict()


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str, request: Request):
    await _get_doc(doc_id, request)
    await run_in_threadpool(store.delete, doc_id)
    return {"deleted": doc_id}


@app.get("/api/maintenance/cleanup")
def cleanup(request: Request):
    """Delete expired documents. Called daily by the Vercel cron (vercel.json), which
    sends `Authorization: Bearer $CRON_SECRET`."""
    if not settings.cron_secret:
        raise HTTPException(503, "Cleanup is disabled: set CRON_SECRET.")
    sent = request.headers.get("authorization", "")
    if not hmac.compare_digest(sent.encode(), f"Bearer {settings.cron_secret}".encode()):
        raise HTTPException(401, "Unauthorized.")
    return {"deleted": store.cleanup_expired()}


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
