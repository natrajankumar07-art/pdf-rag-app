# Deploying DocQA on Vercel

DocQA runs on Vercel's native Python runtime as a single FastAPI function. Vercel
finds the app on its own (a top-level `app` in `app/main.py`), and the same function
serves the API (`/api/...`) and the frontend (`static/`, mounted at `/`). No build
step and no Node code are needed.

## Storage: memory or Supabase

| | Memory (default) | Supabase (recommended on Vercel) |
|---|---|---|
| Enabled by | nothing to set | `SUPABASE_URL` + `SUPABASE_SECRET_KEY` |
| Where documents live | the memory of the instance that processed the upload | Supabase: the PDF in a private Storage bucket, the extracted text and chunk settings in a Postgres table |
| After a cold start, redeploy or scale-out | the next request may land on an instance that never saw the document: *"Document not found... please upload it again"* | any instance loads the document from Supabase and rebuilds its chunks (milliseconds) |
| Upload path | browser → function (multipart) | browser → **Supabase Storage directly** (signed URL), then the function downloads and processes it |
| Upload limit | 4 MB on Vercel (its request body limit is 4.5 MB), 50 MB locally | **50 MB** (the Supabase Free plan per-file maximum) |
| Expiry | when the instance goes away | `DOCUMENT_TTL_HOURS` (default 24 h), removed by a daily cron |

Privacy: there are no accounts. Each browser gets a random key in an `HttpOnly` cookie, and a
document can only be read, re-chunked, asked or deleted with the cookie of the browser that
uploaded it (the table stores a SHA-256 of the key, not the key). In Supabase mode uploads are
also stored under that hash (`<owner>/<id>.pdf`), so another browser cannot process someone
else's upload even if it learns the id. To also keep strangers from using the site at all,
turn on Vercel Deployment Protection (see *Restrict who can use the site* below).

How persistence works: chunks and the search index are never stored. They are rebuilt from the
stored page text and chunk settings, so the table holds one small row per document. Before serving
a cached document an instance reads the row's `version`, so a re-chunk made on another instance
is picked up on the next request. Re-chunks save with `version = N` as a condition and retry on
top of a newer version, so concurrent changes are not lost.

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
| `requirements.txt` | Runtime dependencies Vercel installs (about 427 MB installed, under the 500 MB limit). Test-only packages are in `requirements-dev.txt`. Supabase is reached over its REST API with `httpx`: no extra dependency. |
| `supabase/schema.sql` | Creates the `documents` table (Row Level Security on, no policies) and the private `documents` bucket (PDF only, 50 MB per file). |
| `vercel.json` `crons` | Calls `GET /api/maintenance/cleanup` daily at 03:00 UTC to delete expired documents and their PDFs. Vercel sends `Authorization: Bearer $CRON_SECRET`. |

## Set up Supabase (persistent storage)

1. Create a project at [supabase.com](https://supabase.com) (the Free plan is enough).
2. **SQL Editor → New query**: paste `supabase/schema.sql` and run it. It is safe to run again.
   **Already set up Supabase before document privacy was added? Run it again**: it adds the
   `owner_hash` column. Until then, new uploads fail with *"Document storage is unavailable"*.
   Check **Storage**: a private bucket named `documents` now exists. (If your project rejects
   the `file_size_limit` / `allowed_mime_types` columns, create the bucket in the dashboard
   instead: private, 50 MB, MIME type `application/pdf`.)
3. **Project Settings → API Keys**: copy the project URL and a **secret** key (`sb_secret_...`).
   Older projects show a `service_role` key instead; it works too. This key bypasses Row Level
   Security: it goes only into Vercel's server-side environment variables, never into code or
   the browser.
4. In Vercel set `SUPABASE_URL`, `SUPABASE_SECRET_KEY` and `CRON_SECRET` (any long random
   string, for example `openssl rand -hex 32`), then redeploy.
5. Check `curl https://<your-app>.vercel.app/api/config`: `"storage": "supabase"`,
   `"upload": "direct"`, `"max_upload_mb": 50`.

To test against Supabase locally, put the same variables in `.env` and run `./run.sh`.

## First deployment

1. Push the repository to GitHub (already done for `main`).
2. In Vercel: **Add New → Project → Import** the repository. Vercel detects **FastAPI**. Leave
   Root Directory, Build Command and Output Directory empty.
3. Set the environment variables below (**Settings → Environment Variables**), then **Deploy**.
4. Verify:
   ```bash
   curl https://<your-app>.vercel.app/api/config
   ```
   Check `mode` (`extractive` or `llm`), `embedding.provider`, `storage`, `max_upload_mb`
   (50 with Supabase, otherwise 4) and `similarity_threshold`. Then open the site, upload `sample/northwind-solar-handbook.pdf` and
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
| `SUPABASE_URL` | your project URL | With a secret key, turns on persistent storage. |
| `SUPABASE_SECRET_KEY` | `sb_secret_...` (Sensitive) | Or `SUPABASE_SERVICE_ROLE_KEY` on older projects. Server-only. |
| `CRON_SECRET` | long random string (Sensitive) | Protects the daily cleanup. Without it, cleanup is disabled and expired rows stay (they are still refused). |
| `DOCUMENT_TTL_HOURS` | `24` | How long an uploaded document stays available (Supabase only). |
| `SUPABASE_BUCKET` | `documents` | Change only if you renamed the bucket. |
| `SUPABASE_PUBLISHABLE_KEY` | usually unset | Public key, only added to the browser's upload request. Set it if direct uploads fail with 401 (some gateways require an `apikey` header). |
| `STORAGE_BACKEND` | `auto` | `auto` = Supabase if configured, else memory. `memory` forces memory; `supabase` fails at startup if not configured. |
| `MAX_UPLOAD_MB` | leave unset | Defaults to 50 with Supabase, 4 on Vercel without it (Vercel sets `VERCEL=1`; it rejects function request bodies over 4.5 MB). Supabase Free caps files at 50 MB. |
| `MIN_SIMILARITY` | leave unset | Per-provider default (tfidf 0.50 lexical coverage; openai 0.30, local 0.50 cosine). A value set for the old TF-IDF scorer (for example 0.10) is now very permissive: remove it. |
| `MIN_LEXICAL_COVERAGE` | leave unset | 0.50. Dense providers only. |
| `TOP_K`, `MAX_PAGES`, `LLM_TIMEOUT_SECONDS` | defaults | See `.env.example`. |
| `MAX_DOCUMENTS` | default (10) | Documents kept in memory per instance (with Supabase: the cache size). |

After changing a variable, redeploy (**Deployments → … → Redeploy**); running instances keep
the old values.

## Restrict who can use the site (Vercel Deployment Protection)

Document privacy (each document is readable only from the browser that uploaded it) does not stop
strangers from using the site: anyone with the URL can upload PDFs and ask questions, which uses
your LLM key and Supabase quota. Vercel Deployment Protection puts a sign-in in front of the whole
deployment, pages and `/api/*` alike. The app needs no change: the browser's API calls go to the
same site, so they carry Vercel's access cookie.

| Method | Plans | What visitors do |
|---|---|---|
| **Vercel Authentication** | all, including Hobby (no extra cost) | Log in with a Vercel account that has access. Others can click to request access. |
| **Password Protection** | Pro ($20 per month per project) and Enterprise | Enter one shared password. No Vercel account needed. |
| Trusted IPs | Enterprise | Only listed IP ranges get in. |

### Hobby: Vercel Authentication

1. Project → **Settings → Deployment Protection**.
2. Turn on **Vercel Authentication** and choose **All Deployments**. The default, **Standard
   Protection**, protects preview URLs but leaves your production domain public, which is the
   one you want to protect.
3. **Save**, then open the production URL in a private window: you should see Vercel's login
   page instead of the app.
4. Give people access:
   - People in your Vercel team have access automatically.
   - Anyone else logs in with a (free) Vercel account and clicks **Request Access**. You approve
     the request from the notification or the dashboard. Hobby allows **one external user** per
     account.
   - Someone without a Vercel account: create a **Shareable Link** (same settings page). Anyone
     who has the link gets in, so treat it like a password. Hobby allows one link.

### Pro: Password Protection

Same page: turn on **Password Protection**, choose **All Deployments**, enter a password and
**Save**. Visitors enter it once per deployment URL and then get a cookie. Share the password
privately, and change it if it leaks.

### Check the daily cleanup cron

The Vercel docs do not say whether cron jobs get through Deployment Protection when it covers
production (with **Standard Protection** the production domain stays public, so cron is
unaffected). After enabling **All Deployments**:

1. Project → **Settings → Cron Jobs** → **Run** next to `/api/maintenance/cleanup`.
2. Open the function logs. A request that reached the app shows `200` and `{"deleted": N}` (or
   `401` / `503` from the app itself if `CRON_SECRET` is wrong or missing). If nothing reaches the
   function, protection blocked it.

If it is blocked, nothing breaks: expired documents are still refused on every request, they just
stay in Supabase until cleaned up. To clean up by hand (or from any scheduler), create a secret
under **Settings → Deployment Protection → Protection Bypass for Automation** and send it along
with the cron secret:

```bash
curl -H "x-vercel-protection-bypass: <bypass secret>" \
     -H "Authorization: Bearer <CRON_SECRET>" \
     https://<your-app>.vercel.app/api/maintenance/cleanup
```

The bypass secret skips the protection entirely: store it like an API key and never put it in
the frontend or in a URL you share.

### Testing a protected deployment

`curl` and scripts get Vercel's login page (or a `401`) unless they send the bypass header above.
For a browser session, open the site once with
`?x-vercel-protection-bypass=<bypass secret>&x-vercel-set-bypass-cookie=true`: Vercel sets a
cookie and later requests, including the app's API calls, get through. The same URL can be passed
to `tests/e2e_browser.py` as its base URL (not tried against a protected deployment yet).

## Running the checks before you deploy

```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
pytest -q                                   # unit, API, retrieval, deployment and browser tests

uvicorn app.main:app --port 8000 &
python tests/e2e_browser.py http://127.0.0.1:8000 /tmp/e2e
```

`tests/test_supabase_store.py` runs the persistent store against an in-memory fake of the
Supabase REST API: direct upload, a cold instance and a restart reading the same document, a
re-chunk on one instance seen by another, concurrent re-chunks, expiry and the cleanup cron,
delete, invalid and oversized uploads, an outage (503), and key handling. A browser test uploads
straight to the fake Storage and then asks a question on a fresh instance.

`tests/test_deployment.py` checks the Vercel setup: `vercel.json` targets the real entrypoint and
stays within plan limits, the bundle excludes tests but keeps `app/` and `static/`,
`.vercelignore` blocks secrets, the 4 MB upload default, API routes declared before the static
mount (on Vercel a route declared after the mount loses to the CDN copy), and that no key reaches
`/api/config` or the frontend. To mimic Vercel locally: `VERCEL=1 uvicorn app.main:app`.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| *"Document not found..."* on another device, in another browser or after clearing cookies | Expected: documents belong to the browser that uploaded them (session cookie). Upload the PDF again there. |
| *"Document not found. It may have expired; please upload it again."* | Memory mode: the request reached an instance without the document (cold start, redeploy, scale-out). Supabase mode: the document is older than `DOCUMENT_TTL_HOURS` or was deleted. Upload again; set up Supabase to stop the first case. |
| *"This PDF is larger than the server accepts"* or *"File is larger than the 4 MB limit"* | Memory mode on Vercel: the 4.5 MB request limit. Set up Supabase (50 MB), or compress or split the PDF. |
| *"This PDF is larger than the storage limit"* | Over the bucket's `file_size_limit` (50 MB). |
| *"Storage rejected the upload (401)"* or *(400)* | Set `SUPABASE_PUBLISHABLE_KEY`; check the bucket exists, is named like `SUPABASE_BUCKET` and allows `application/pdf`. |
| `503` *"Document storage is unavailable"* | The function could not reach Supabase or was refused: check `SUPABASE_URL`, the secret key, that the **latest** `schema.sql` ran (a missing `owner_hash` column fails every upload), and the function logs. Paused Free projects must be resumed in the Supabase dashboard. |
| Cron shows `401` / `503` | `CRON_SECRET` missing or different from the value Vercel sends. Set it and redeploy. |
| Visitors see a Vercel login page | Deployment Protection is on (intended). Approve their access request, share a Shareable Link, or switch the scope back to **Standard Protection** to make production public. |
| Production is still public after enabling protection | The scope is **Standard Protection**, which skips production domains. Choose **All Deployments**. |
| Cleanup cron never reaches the function | Deployment Protection may block it; see *Check the daily cleanup cron* above. |
| Toast *"Embedding fallback"* | `EMBEDDING_PROVIDER=local` could not load the model. Set `EMBEDDING_PROVIDER=tfidf` (or `openai`). |
| Answers are verbatim quotes, engine panel says *Extractive mode* | No LLM key is set, or the deployment predates it. Add `ANTHROPIC_API_KEY` and redeploy. |
| `502` *"The language model request failed"* | Wrong key, model ID or quota. Check the function logs (**Deployments → … → Logs**). |
| Build fails with *exceeded the unzipped maximum size* | The bundle passed 500 MB. Remove `fastembed` from `requirements.txt` if you use `tfidf` or `openai` embeddings (saves about 110 MB). |
| Valid questions return the error message | Check the *Retrieved chunks* panel under the answer and the reason line. Unset `MIN_SIMILARITY` if an old value is set; see *Retrieval scoring* in the README for tuning. |
