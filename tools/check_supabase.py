"""Check a Supabase project before pointing the app at it.

    python -m tools.check_supabase [--origin https://your-app.vercel.app]

Reads SUPABASE_URL, SUPABASE_SECRET_KEY (or SUPABASE_SERVICE_ROLE_KEY), optional
SUPABASE_PUBLISHABLE_KEY and SUPABASE_BUCKET from the environment or .env. Keys are
never printed. Everything it creates (a test object and a test row) is deleted.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import uuid
from datetime import datetime, timedelta, timezone

import httpx

OK, FAIL, WARN = "✓", "✗", "!"


class Checker:
    def __init__(self, url, secret, publishable, bucket, origin, transport=None):
        self.url = url.rstrip("/")
        self.bucket = bucket
        self.origin = origin
        self.publishable = publishable
        h = {"apikey": secret}
        if secret.startswith("eyJ"):
            h["Authorization"] = f"Bearer {secret}"
        self.server = httpx.Client(timeout=30, headers=h, transport=transport)
        self.anon = httpx.Client(timeout=30, transport=transport)  # like a browser: no secret
        self.failed = 0
        self.lines: list[str] = []

    def report(self, mark, text, hint=""):
        if mark == FAIL:
            self.failed += 1
        self.lines.append(f"{mark} {text}" + (f"\n    -> {hint}" if hint else ""))
        print(self.lines[-1])

    # --- individual checks --------------------------------------------------------
    def keys(self, secret):
        if not self.url.startswith("https://") or ".supabase." not in self.url:
            self.report(WARN, f"SUPABASE_URL looks unusual: {self.url}",
                        "Expected https://<project-ref>.supabase.co (Project Settings -> API).")
        else:
            self.report(OK, f"SUPABASE_URL {self.url}")
        role = None
        if secret.startswith("eyJ"):
            try:
                payload = secret.split(".")[1]
                role = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))).get("role")
            except Exception:
                role = "?"
        if secret.startswith("sb_publishable") or role == "anon":
            self.report(FAIL, "SUPABASE_SECRET_KEY is a public (publishable/anon) key",
                        "Use a secret key (sb_secret_...) or the service_role key.")
            return False
        kind = "secret key (sb_secret_...)" if secret.startswith("sb_secret") else f"JWT key, role={role}"
        self.report(OK, f"SUPABASE_SECRET_KEY present: {kind}")
        return True

    def table(self):
        r = self.server.get(f"{self.url}/rest/v1/documents",
                            params={"select": "id,owner_hash,pages,expires_at", "limit": "1"})
        if r.status_code == 200:
            self.report(OK, "Table public.documents exists with the owner_hash column")
            return True
        text = r.text[:200]
        if r.status_code == 401:
            self.report(FAIL, "Database refused the key (401)", "Check SUPABASE_SECRET_KEY and SUPABASE_URL.")
        elif "owner_hash" in text:
            self.report(FAIL, "Table exists but has no owner_hash column", "Run supabase/schema.sql again.")
        else:
            self.report(FAIL, f"Table public.documents not reachable ({r.status_code}): {text}",
                        "Run supabase/schema.sql in the SQL editor.")
        return False

    def table_roundtrip(self):
        row_id = "healthcheck" + uuid.uuid4().hex[:21]
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        row = {"id": row_id, "owner_hash": "healthcheck", "filename": "check.pdf", "size_bytes": 1,
               "page_count": 1, "empty_pages": [], "pages": [{"number": 1, "text": "check"}],
               "chunk_size": 1000, "chunk_overlap": 200, "version": 1, "expires_at": past}
        r = self.server.post(f"{self.url}/rest/v1/documents", json=row,
                             headers={"Prefer": "return=representation"})
        if r.status_code not in (200, 201):
            self.report(FAIL, f"Could not insert a test row ({r.status_code}): {r.text[:200]}")
            return
        p = self.server.patch(f"{self.url}/rest/v1/documents", params={"id": f"eq.{row_id}", "version": "eq.1"},
                              json={"version": 2}, headers={"Prefer": "return=representation"})
        self.server.delete(f"{self.url}/rest/v1/documents", params={"id": f"eq.{row_id}"})
        gone = self.server.get(f"{self.url}/rest/v1/documents", params={"id": f"eq.{row_id}", "select": "id"})
        if p.status_code == 200 and p.json() and gone.json() == []:
            self.report(OK, "Table insert, versioned update and delete work")
        else:
            self.report(FAIL, f"Table update/delete misbehaved ({p.status_code}, leftover={gone.text[:80]})")

    def rls(self):
        if not self.publishable:
            self.report(WARN, "Skipped the public-key check (SUPABASE_PUBLISHABLE_KEY not set)",
                        "Optional: set it to confirm the table is closed to the public key.")
            return
        r = self.anon.get(f"{self.url}/rest/v1/documents", params={"select": "id", "limit": "1"},
                          headers={"apikey": self.publishable})
        if r.status_code in (401, 403) or (r.status_code == 200 and r.json() == []):
            self.report(OK, "Public key cannot read the documents table (Row Level Security)")
        else:
            self.report(FAIL, f"Public key can read the table ({r.status_code})",
                        "Run: alter table public.documents enable row level security; and drop any policies.")

    def bucket_settings(self):
        r = self.server.get(f"{self.url}/storage/v1/bucket/{self.bucket}")
        if r.status_code != 200:
            self.report(FAIL, f"Bucket '{self.bucket}' not found ({r.status_code})",
                        "Run supabase/schema.sql, or create a private bucket named 'documents'.")
            return False
        b = r.json()
        if b.get("public"):
            self.report(FAIL, f"Bucket '{self.bucket}' is PUBLIC", "Make it private (Storage -> bucket -> Edit).")
        else:
            self.report(OK, f"Bucket '{self.bucket}' exists and is private")
        limit, mimes = b.get("file_size_limit"), b.get("allowed_mime_types")
        if limit:
            self.report(OK, f"Bucket file size limit: {int(limit) / 1048576:.0f} MB")
        else:
            self.report(WARN, "Bucket has no file size limit of its own (project limit applies)",
                        "Optional: set 50 MB in the bucket settings.")
        if mimes and "application/pdf" in mimes:
            self.report(OK, f"Bucket accepts only: {', '.join(mimes)}")
        else:
            self.report(WARN, "Bucket accepts any file type", "Optional: restrict it to application/pdf.")
        return True

    def cors(self, upload_url):
        r = self.anon.options(upload_url, headers={
            "Origin": self.origin, "Access-Control-Request-Method": "PUT",
            "Access-Control-Request-Headers": "x-upsert,apikey"})
        allow = r.headers.get("access-control-allow-origin", "")
        if allow in ("*", self.origin):
            self.report(OK, f"Browsers on {self.origin} may upload to Storage (CORS)")
        else:
            self.report(FAIL, f"CORS preflight from {self.origin} not allowed ({r.status_code})",
                        "Browser uploads would fail. Check Storage/API settings for allowed origins.")

    def storage_roundtrip(self):
        import pymupdf

        doc = pymupdf.open()
        doc.new_page().insert_text((72, 72), "DocQA storage check")
        data = doc.tobytes()
        path = f"_healthcheck/{uuid.uuid4().hex}.pdf"
        r = self.server.post(f"{self.url}/storage/v1/object/upload/sign/{self.bucket}/{path}", json={})
        if r.status_code != 200 or "token=" not in r.json().get("url", ""):
            self.report(FAIL, f"Could not create a signed upload URL ({r.status_code}): {r.text[:200]}")
            return
        upload_url = f"{self.url}/storage/v1{r.json()['url']}"
        self.report(OK, "Signed upload URL created")
        self.cors(upload_url)

        files = {"cacheControl": (None, "3600"), "": ("check.pdf", data, "application/pdf")}
        up = self.anon.put(upload_url, files=files, headers={"x-upsert": "false"})
        used_key = False
        if up.status_code in (400, 401, 403) and self.publishable and "signature" not in up.text.lower():
            up = self.anon.put(upload_url, files=files, headers={"x-upsert": "false", "apikey": self.publishable})
            used_key = up.status_code == 200
        if up.status_code != 200:
            hint = ("Set SUPABASE_PUBLISHABLE_KEY and run this again." if not self.publishable
                    else "Check the bucket's allowed MIME types and size limit.")
            self.report(FAIL, f"Browser-style upload failed ({up.status_code}): {up.text[:200]}", hint)
            return
        self.report(OK, "Browser-style upload works" + (" (needs SUPABASE_PUBLISHABLE_KEY: set it in Vercel too)"
                                                          if used_key else " without any key"))
        got = self.server.get(f"{self.url}/storage/v1/object/{self.bucket}/{path}")
        if got.status_code == 200 and got.content == data:
            self.report(OK, "Server can download the uploaded PDF")
        else:
            self.report(FAIL, f"Download failed ({got.status_code})")
        anon_get = self.anon.get(f"{self.url}/storage/v1/object/{self.bucket}/{path}")
        if anon_get.status_code == 200:
            self.report(FAIL, "The PDF is downloadable without a key", "Make the bucket private.")
        else:
            self.report(OK, "The PDF is not downloadable without the secret key")
        rm = self.server.request("DELETE", f"{self.url}/storage/v1/object/{self.bucket}", json={"prefixes": [path]})
        self.report(OK if rm.status_code == 200 else FAIL, "Test file deleted" if rm.status_code == 200
                    else f"Could not delete the test file {path} ({rm.status_code})")

    def run(self, secret):
        print(f"Checking Supabase for DocQA (bucket '{self.bucket}', origin {self.origin})\n")
        try:
            if self.keys(secret):
                if self.table():
                    self.table_roundtrip()
                self.rls()
                if self.bucket_settings():
                    self.storage_roundtrip()
        except httpx.HTTPError as exc:
            self.report(FAIL, f"Network error: {exc}", "Check SUPABASE_URL and your connection.")
        print("\nAll checks passed. Ready for Vercel." if not self.failed
              else f"\n{self.failed} check(s) failed. Fix them and run this again.")
        return 0 if not self.failed else 1


def main(argv=None, transport=None) -> int:
    from app.config import settings  # loads .env

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--origin", default="https://pdf-rag-app-seven.vercel.app",
                    help="the site that will upload (for the CORS check)")
    args = ap.parse_args(argv)
    if not settings.supabase_url or not settings.supabase_secret_key:
        print(f"{FAIL} SUPABASE_URL and SUPABASE_SECRET_KEY must be set (in .env or the environment).")
        return 1
    c = Checker(settings.supabase_url, settings.supabase_secret_key, settings.supabase_publishable_key,
                settings.supabase_bucket, args.origin, transport=transport)
    return c.run(settings.supabase_secret_key)


if __name__ == "__main__":
    sys.exit(main())
