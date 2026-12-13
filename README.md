# DocQA: strictly grounded PDF question answering

Upload a PDF, inspect and tune how it is chunked, and ask questions. Answers come **only** from the retrieved text. Every answer cites chunk IDs, verbatim passages and page numbers. When the document does not contain the answer, the app returns exactly:

```
ERROR: The uploaded document does not contain sufficient information to answer this question.
```

## Quick start

Requirements: Python 3.10+.

```bash
cd pdf-rag-app
cp .env.example .env          # add ANTHROPIC_API_KEY (or OPENAI_API_KEY)
./run.sh                      # creates .venv, installs deps, starts the server
# open http://localhost:8000
```

To run it by hand:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

On the first start, the local embedding model (BAAI/bge-small-en-v1.5, about 70 MB) is downloaded once. A sample document is included at `sample/northwind-solar-handbook.pdf`.

**No API key?** The app still works in **extractive mode**: instead of generating text, it answers with verbatim passages from the document (sentences, bullet points, or a whole section when the question names a heading such as a company on a CV), under a strict rule: every key term of the question, or a listed synonym, must appear in the document. Add `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` (locally in `.env`, on a host such as Vercel as a server-side environment variable) to get complete natural-language answers; their citations are still verified against the document.

**Deploying to Vercel:** see [DEPLOYMENT.md](DEPLOYMENT.md) for the configuration, environment variables and persistent storage with Supabase (documents survive restarts, uploads up to 50 MB).

## How it works

```
PDF ─► PyMuPDF text extraction (per page) ─► page-aware chunker ─► embeddings ─► in-memory index
                                                                                   │
question ─► dense cosine + lexical concept coverage ─► top-k ─► relevance threshold ┘
                                                          │ none pass → ERROR (LLM is not called)
                                                          ▼
                                     LLM (strict system prompt, JSON with quotes per citation)
                                                          │
                                  citation verification: every quote must exist in the cited chunk
                                                          │ nothing verifiable → ERROR
                                                          ▼
                                         answer + citations (chunk ID, passage, pages)
```

### Grounding safeguards (three gates)

1. **Relevance threshold.** Chunks below the threshold are discarded. If no chunk passes, the exact error is returned and the LLM is never called.
2. **Strict prompt.** The LLM receives the required system instruction word for word. It must return JSON, with a verbatim quote for each citation, or the exact error.
3. **Citation verification.** Every quote is located in the real text of the chunk it cites (whitespace and quote characters are normalised, with up to 10% tolerance for small transcription slips). Citations pointing at non-existent or non-retrieved chunks, or at quotes that are not in the chunk, are dropped. If no citation survives, the answer is withheld and the exact error is returned. The passage shown to the user is always taken from the document, never from the model.

### Retrieval scoring

Every question is turned into *concepts*: its content words, each with its word forms (a light stemmer maps `managed`/`manage`, `cutting`/`cut`) and a small synonym group (`study` → `education`, `degree`, `university`; `currently` → `present`). Words that only frame the question (`tell me about`, `share`, `outline`) are ignored; meta-words (`the candidate`, `his experience`, `which company`) and qualifiers (`key`, `main`, `important`) are *soft*: they help ranking but are never required. A question about two topics (`responsibilities and achievements`) is also searched topic by topic, and when no passage answers both at once, extractive mode answers each topic from its own passage; if one topic is not in the document, the exact error is returned and the reason names it. The lists live in `app/lexical.py`; extend `SYNONYM_GROUPS` for your domain.

- **Lexical coverage** of a chunk is the IDF-weighted share of the question's required concepts it contains, from 0 to 1. Unlike TF-IDF cosine it does not shrink as chunks grow (TF-IDF scored the same CV section 0.25, 0.105 and 0.06 at chunk sizes 300, 1000 and 2000). BM25 breaks ties.
- **TF-IDF provider** (no model, no key): the score is lexical coverage; default threshold **0.50**.
- **Dense providers** (local bge, OpenAI): dense cosine and lexical rankings are merged with reciprocal rank fusion, and a chunk is used if its cosine clears `MIN_SIMILARITY` *or* its coverage clears `MIN_LEXICAL_COVERAGE` (0.50), so exact names that embeddings blur ("Schneider Electric") are still found.

Calibration (`python -m tests.retrieval_cases` prints the per-question scores): over 31 answerable and 14 unanswerable questions on a CV and the handbook, at chunk sizes 300, 1000 and 2000, the chunk holding the answer scored 1.0 in 90 of 93 cases (the other three are 300-character runs where the answer is a section continued from the previous chunk, which the answer stage follows). Single-topic unanswerable questions scored 0–0.65, so above 0.65 they are all rejected at retrieval; 0.50 is used instead so a paraphrase with one unmatched word still reaches the LLM. A two-topic question can score 1.0 through the topic the document does cover ("projects and salary"). The answer stage rejects the remaining unanswerable questions (in extractive mode, terms the document never mentions, such as "revenue", "Texas" or "salary", are reported in the reason).

### Chunking

The chunker is a sliding window over the whole document, so continuity across page breaks is preserved:

- Each cut is pulled back to the best natural boundary in the last half of the window: paragraph, then sentence end, then clause punctuation, then whitespace. Words are only split when a single "word" is longer than half the chunk, such as a giant URL.
- The next chunk starts `overlap` characters earlier, snapped forward to a sentence start (if one falls in the first half of the overlap) or a word start. The overlap is therefore a **maximum**, never exceeded.
- Every chunk records its character offsets in the document, so its page numbers are exact. Citation page numbers are computed for the quoted passage itself, not the whole chunk.
- Changing chunk size or overlap in the UI regenerates the chunks and the index (debounced, atomic swap). Answers given under older settings are flagged, and their citations still find the passage.

## Technology choices

| Concern | Choice | Why |
|---|---|---|
| Backend | FastAPI | One small Python process serving the API and the UI, with request validation built in. |
| Frontend | Plain HTML/CSS/JS served by FastAPI | No build step and no second server, so `./run.sh` is the whole setup. |
| PDF extraction | PyMuPDF | Fast on large files (milliseconds per page) and gives text blocks, so paragraphs are kept. Licensed AGPL-3.0; swap in `pdfplumber` if that matters for your distribution. |
| Embeddings | fastembed + bge-small-en-v1.5 (default), OpenAI, or built-in TF-IDF | Local ONNX model on CPU with no key and no PyTorch. TF-IDF is the automatic offline fallback. |
| Vector search | Exact cosine similarity in NumPy | For one document (thousands of chunks), exact search takes milliseconds. FAISS would add a dependency with no gain. |
| LLM | Anthropic (default) or OpenAI over HTTPS with httpx | Keys stay on the server and are read from environment variables. |

## Configuration (`.env`)

See `.env.example` for every variable. The important ones:

| Variable | Default | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | empty | With no key, the app runs in extractive mode. |
| `LLM_PROVIDER` | `auto` | `anthropic`, `openai` or `none`. |
| `ANTHROPIC_MODEL` / `OPENAI_MODEL` | `claude-sonnet-5-5` / `gpt-4o-mini` | Any chat model ID your account can use. |
| `EMBEDDING_PROVIDER` | `local` | `local`, `openai` or `tfidf`. |
| `MIN_SIMILARITY` | per provider | Defaults: local 0.50, openai 0.30 (cosine), tfidf 0.50 (lexical coverage). Raise it for stricter retrieval, lower it if valid questions are rejected. |
| `MIN_LEXICAL_COVERAGE` | 0.50 | Dense providers only: coverage that admits a chunk whose cosine is below `MIN_SIMILARITY`. |
| `TOP_K` | 5 | Number of chunks retrieved per question. |
| `MAX_UPLOAD_MB` / `MAX_PAGES` | 50 / 2000 | Upload limits. |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/config` | Limits, active providers, threshold |
| POST | `/api/documents` | Multipart `file`, `chunk_size`, `chunk_overlap`. Returns document info and chunks. |
| GET | `/api/documents/{id}` | Document info and current chunks |
| POST | `/api/documents/{id}/chunks` | `{chunk_size, chunk_overlap}`. Regenerates chunks and the index. |
| POST | `/api/documents/{id}/ask` | `{question}`. Returns `status` (`answered`/`insufficient`), `answer`, `citations[]`, `retrieved[]`, `reason`. |
| DELETE | `/api/documents/{id}` | Removes the document |
| POST | `/api/uploads` | Supabase only. `{filename, size_bytes}`. Returns a signed URL the browser uploads the PDF to. |
| POST | `/api/documents/{id}/process` | Supabase only. `{filename, chunk_size, chunk_overlap}` after the upload. Same response as `POST /api/documents`. |
| GET | `/api/maintenance/cleanup` | Deletes expired documents. Needs `Authorization: Bearer $CRON_SECRET` (the Vercel cron sends it). |

**Access control.** There are no accounts. The first API response gives each browser a random 256-bit key in an `HttpOnly`, `SameSite=Lax` cookie (`Secure` over HTTPS). A document belongs to the browser that uploaded it: the server stores only the SHA-256 of the key as its owner and answers every document request from another browser with the same 404 as for a document that does not exist. Knowing a document id is therefore not enough to read it. API clients must keep the cookie between requests.

Without Supabase, documents live in memory (the 10 most recent by default) and are cleared on restart. With Supabase they persist for `DOCUMENT_TTL_HOURS` (see [DEPLOYMENT.md](DEPLOYMENT.md)).

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q                                   # offline (TF-IDF + fake LLM); browser tests need Chromium

# Browser end-to-end flow (server must be running)
python -m playwright install chromium
python tests/e2e_browser.py http://127.0.0.1:8000 /tmp/e2e
```

| # | Required scenario | Test |
|---|---|---|
| 1 | Valid PDF upload and extraction | `test_01_upload_valid_pdf_extracts_text` |
| 2 | Default chunks (≤1000 chars, overlap ≤200) | `test_02_default_chunking` |
| 3 | Chunk size change regenerates | `test_03_change_chunk_size_regenerates`, E2E |
| 4 | Overlap change regenerates, plus validation | `test_04_*`, E2E |
| 5–6 | Answerable question, supported by chunks | `test_05_06_*`, `test_llm_answer_with_verified_citation` |
| 7–8 | Unanswerable question, exact error | `test_07_08_*`, `test_hallucinated_citations_are_rejected`, `test_below_threshold_never_calls_llm` |
| 9 | Citations and page numbers | `test_09_citation_page_references`, E2E citation click |
| 10 | Invalid, corrupted, empty, blank and scanned PDFs | `test_10_*` |

Also covered: a 300-page PDF, randomised property tests for the chunker, the Anthropic/OpenAI request formats, and the dense-embedding path.

`tests/test_retrieval_quality.py` asks a fictional CV (`tests/fixtures/cv.pdf`) about companies, experience, projects, achievements and skills, with wording that differs from the source, plus questions it cannot answer, at chunk sizes 300, 1000 and 2000. `tests/test_ask_flow.py` drives the real UI in Chromium (Ask button state, Enter / Shift+Enter, answers, citations, the error message).

## Limitations

- **Scanned PDFs** are detected and rejected with a clear message. OCR is not built in; run `ocrmypdf` first. Pages without text inside an otherwise text-based PDF are skipped and listed in the UI.
- **Extractive mode** (no API key) is conservative. It never answers without support. It understands word forms and the synonym list in `app/lexical.py`, but not meaning in general, so a question worded very differently from the document can still return the error. Use an LLM key for natural-language answers.
- **Thresholds** depend on the embedding model. The defaults were calibrated on the test documents. Run `python -m tests.retrieval_cases` and tune `MIN_SIMILARITY` / `MIN_LEXICAL_COVERAGE` on your own documents.
- Storage is in memory unless Supabase is configured (see [DEPLOYMENT.md](DEPLOYMENT.md)): then PDFs and their text persist for `DOCUMENT_TTL_HOURS` and are shared by all instances.
- **Documents are private to one browser, not to a person.** Another device, another browser, a private window or cleared cookies start a new, empty session; documents uploaded elsewhere cannot be opened there. Anyone using the same browser profile can see its documents. There is no sign-in, so anyone who can reach the site can upload and ask questions (and use your LLM key): keep the URL private or turn on Vercel Deployment Protection (see [DEPLOYMENT.md](DEPLOYMENT.md#restrict-who-can-use-the-site-vercel-deployment-protection)).
