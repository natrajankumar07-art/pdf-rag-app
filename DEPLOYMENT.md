# Deploying DocQA on Vercel

DocQA runs on Vercel's native Python runtime as a single FastAPI function. Vercel
finds the app on its own (a top-level `app` in `app/main.py`), and the same function
serves the API (`/api/...`) and the frontend (`static/`, mounted at `/`). No build
step and no Node code are needed.

## Before you deploy: two limits to know

| Limit | What it means for DocQA |
|---|---|
| **Request body: 4.5 MB** | Vercel rejects larger uploads before the app runs. On Vercel the upload limit therefore defaults to **4 MB** (instead of 50 MB locally), and the UI refuses bigger files with a clear message. A plain 413 from the platform also gets a readable message. |
| **No shared memory between instances** | Uploaded documents and their chunks are kept **in the memory of the instance that processed the upload**. Vercel (Fluid compute) usually sends one user's follow-up requests to the same warm instance, but after a cold start, a redeploy or a scale-out the next request can land on an instance that has never seen the document. The app then shows *"Document not found. It may have expired; please upload it again."* and returns to the upload screen. Nothing is lost except the need to re-upload. Persistent storage (Supabase Storage + Postgres, or Vercel Blob plus a database) is the fix; it is not implemented yet. |

Other limits (Fluid compute, as of the Vercel docs in late 2026): 300 s maximum duration on Hobby
(800 s on Pro), 2 GB memory / 1 vCPU by default, 500 MB uncompressed bundle for Python
functions. A 300-page PDF is extracted and indexed in about 0.3 s, so duration is not a concern;
the slowest request is an LLM answer (`LLM_TIMEOUT_SECONDS`, default 60 s).

## Files in this repository

| File | Purpose |
|---|---|
| `vercel.json` | Configures the `app/main.py` function: `maxDuration` 300 s (the Hobby maximum; an LLM call can take up to 60 s, plus one retry) and `excludeFiles` so tests, fixtures, the sample PDF and local caches are not bundled. Memory is not set here: with Fluid compute it is set in the dashboard. |
| `.vercelignore` | Keeps `.env`, `.env.*` and `.venv/` out of `vercel deploy` uploads from your machine. Git-based deployments only use committed files, and `.env` is gitignored. |
| `.python-version` | Pins Python **3.12** (Vercel's default; 3.13 and 3.14 also work, and the test suite passes on 3.12 and 3.13). |
| `requirements.txt` | Runtime dependencies Vercel installs (about 427 MB installed, under the 500 MB limit). Test-only packages are in `requirements-dev.txt`. |

## First deployment

1. Push the repository to GitHub (already done for `main`).
2. In Vercel: **Add New → Project → Import** the repository. Vercel detects **FastAPI**. Leave
   Root Directory, Build Command and Output Directory empty.
3. Set the environment variables below (**Settings → Environment Variables**), then **Deploy**.
4. Verify:
   ```bash
   curl https://<your-app>.vercel.app/api/config
   ```
   Check `mode` (`extractive` or `llm`), `embedding.provider`, `max_upload_mb` (4) and
   `similarity_threshold`. Then open the site, upload `sample/northwind-solar-handbook.pdf` and
   ask *"How many days do customers have to cancel for a full refund?"* (answer: 45 days, page 4).

With the GitHub integration, every push to `main` deploys to production, and every other branch
or pull request gets a preview URL. To test a change before production, push a branch and use
its preview URL.

Deploying from your machine instead: `npm i -g vercel`, `vercel` (preview) and `vercel --prod`.

## Environment variables

API keys are read only by the server. They are never sent to the browser: `/api/config`
reports the provider and model name, not the key. Mark keys as **Sensitive** in Vercel.

| Variable | Recommended on Vercel | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | optional | Enables natural-language answers with Claude. Without any key the app runs in **extractive mode** (verbatim quotes, no key needed). |
| `OPENAI_API_KEY` | optional | Alternative LLM; also needed for `EMBEDDING_PROVIDER=openai`. |
| `LLM_PROVIDER` | `auto` | `auto` uses Anthropic if its key is set, else OpenAI, else extractive. `none` forces extractive. |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | Any model ID your account can use. |
| `EMBEDDING_PROVIDER` | `tfidf` | `tfidf`: built-in lexical retrieval, no model, fastest cold start. `openai`: semantic embeddings (needs `OPENAI_API_KEY`). `local` (the default if unset) downloads the ~65 MB bge-small model into `/tmp` on every cold start; if that fails the app falls back to `tfidf` and shows a notice. |
| `MAX_UPLOAD_MB` | leave unset | Defaults to 4 on Vercel (Vercel sets `VERCEL=1`). Do not raise it above 4: the platform rejects bodies over 4.5 MB. |
| `MIN_SIMILARITY` | leave unset | Per-provider default (tfidf 0.50 lexical coverage; openai 0.30, local 0.50 cosine). A value set for the old TF-IDF scorer (for example 0.10) is now very permissive: remove it. |
| `MIN_LEXICAL_COVERAGE` | leave unset | 0.50. Dense providers only. |
| `TOP_K`, `MAX_PAGES`, `LLM_TIMEOUT_SECONDS` | defaults | See `.env.example`. |
| `MAX_DOCUMENTS` | default (10) | Documents kept per instance. |

After changing a variable, redeploy (**Deployments → … → Redeploy**); running instances keep
the old values.

## Running the checks before you deploy

```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
pytest -q                                   # unit, API, retrieval, deployment and browser tests

uvicorn app.main:app --port 8000 &
python tests/e2e_browser.py http://127.0.0.1:8000 /tmp/e2e
```

`tests/test_deployment.py` checks the Vercel setup: `vercel.json` targets the real entrypoint and
stays within plan limits, the bundle excludes tests but keeps `app/` and `static/`,
`.vercelignore` blocks secrets, the 4 MB upload default, API routes declared before the static
mount (on Vercel a route declared after the mount loses to the CDN copy), and that no key reaches
`/api/config` or the frontend. To mimic Vercel locally: `VERCEL=1 uvicorn app.main:app`.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| *"Document not found. It may have expired; please upload it again."* | The request reached an instance without the document (cold start, redeploy, scale-out). Upload again. See the storage limit above. |
| *"This PDF is larger than the server accepts"* or *"File is larger than the 4 MB limit"* | Vercel's 4.5 MB request limit. Compress the PDF or split it. |
| Toast *"Embedding fallback"* | `EMBEDDING_PROVIDER=local` could not load the model. Set `EMBEDDING_PROVIDER=tfidf` (or `openai`). |
| Answers are verbatim quotes, engine panel says *Extractive mode* | No LLM key is set, or the deployment predates it. Add `ANTHROPIC_API_KEY` and redeploy. |
| `502` *"The language model request failed"* | Wrong key, model ID or quota. Check the function logs (**Deployments → … → Logs**). |
| Build fails with *exceeded the unzipped maximum size* | The bundle passed 500 MB. Remove `fastembed` from `requirements.txt` if you use `tfidf` or `openai` embeddings (saves about 110 MB). |
| Valid questions return the error message | Check the *Retrieved chunks* panel under the answer and the reason line. Unset `MIN_SIMILARITY` if an old value is set; see *Retrieval scoring* in the README for tuning. |
