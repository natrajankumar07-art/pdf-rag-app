"""FastAPI application: REST API + static frontend."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError, model_validator

from . import config
from .config import settings
from .embeddings import embedder_note, get_embedder
from .llm import LLMError, make_llm
from .pdf_extract import PDFError, extract_pdf
from .rag import answer_question
from .store import DocumentStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag.api")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading embedding provider '%s'...", settings.embedding_provider)
    embedder = await run_in_threadpool(get_embedder, settings)
    app.state.embedder = embedder
    if not hasattr(app.state, "llm"):
        app.state.llm = make_llm(settings)
    log.info(
        "Ready. embeddings=%s (%s) llm=%s",
        embedder.name, getattr(embedder, "model", ""),
        f"{app.state.llm.name}:{app.state.llm.model}" if app.state.llm else "extractive (no API key)",
    )
    yield


app = FastAPI(title="PDF RAG", version="1.0.0", lifespan=lifespan)
store = DocumentStore(settings.max_documents)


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
    }


@app.post("/api/documents")
async def upload_document(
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

    doc = store.add(filename=name, size_bytes=len(buf), extracted=extracted, embedder=app.state.embedder)
    try:
        await run_in_threadpool(doc.rechunk, params.chunk_size, params.chunk_overlap)
    except Exception as exc:
        store.delete(doc.id)
        log.exception("Indexing failed")
        raise HTTPException(500, f"Indexing failed: {exc}") from exc
    return {"document": doc.info(), **doc.chunk_payload()}


def _get_doc(doc_id: str):
    doc = store.get(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found. It may have expired; please upload it again.")
    return doc


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str):
    doc = _get_doc(doc_id)
    return {"document": doc.info(), **doc.chunk_payload()}


@app.post("/api/documents/{doc_id}/chunks")
async def rechunk_document(doc_id: str, params: ChunkSettings):
    doc = _get_doc(doc_id)
    await run_in_threadpool(doc.rechunk, params.chunk_size, params.chunk_overlap)
    return doc.chunk_payload()


@app.post("/api/documents/{doc_id}/ask")
async def ask(doc_id: str, q: Question):
    doc = _get_doc(doc_id)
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
def delete_document(doc_id: str):
    if not store.delete(doc_id):
        raise HTTPException(404, "Document not found.")
    return {"deleted": doc_id}


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
