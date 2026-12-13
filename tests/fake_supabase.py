"""In-memory stand-in for the Supabase REST endpoints the app uses.

Implements Storage (signed upload URL, upload to it, download, delete) and the
PostgREST subset for the `documents` table (select / insert / patch / delete with
eq, in and lt filters), and checks the auth headers on every server call.
"""
from __future__ import annotations

import email.parser
import json
import threading
from urllib.parse import parse_qs, unquote, urlparse

import httpx

URL = "https://fake-project.supabase.co"
SECRET = "sb_secret_test_0123456789"


class FakeSupabase:
    def __init__(self, bucket="documents", file_size_limit=50 * 1024 * 1024):
        self.bucket = bucket
        self.limit = file_size_limit
        self.objects: dict[str, bytes] = {}
        self.rows: dict[str, dict] = {}
        self.tokens: dict[str, str] = {}
        self.requests: list[tuple[str, str]] = []
        self.fail = False  # simulate an outage
        self.public = False  # bucket visibility (for the setup checker)
        self._lock = threading.RLock()

    # --- transport for the server-side client ----------------------------------------
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.requests.append((request.method, request.url.path))
            if self.fail:
                return httpx.Response(500, json={"message": "down"})
            path = unquote(request.url.path)
            sign = f"/storage/v1/object/upload/sign/{self.bucket}/"
            if path.startswith(sign) and request.method in ("OPTIONS", "PUT"):
                return self._browser(request)  # browsers use the signed token, not a key
            if request.headers.get("apikey") != SECRET:
                return httpx.Response(401, json={"message": "Invalid API key"})
            if "authorization" in request.headers:  # sb_secret keys must not be sent as Bearer
                return httpx.Response(401, json={"message": "Invalid JWT"})
            path = unquote(request.url.path)
            if path.startswith("/storage/v1/"):
                return self._storage(request, path[len("/storage/v1"):])
            if path == "/rest/v1/documents":
                return self._rest(request)
            return httpx.Response(404)

    def _browser(self, request):
        cors = {"access-control-allow-origin": "*", "access-control-allow-methods": "PUT, OPTIONS",
                "access-control-allow-headers": "*"}
        if request.method == "OPTIONS":
            return httpx.Response(200, headers=cors)
        status, body = self.browser_upload(str(request.url), dict(request.headers), request.read())
        return httpx.Response(status, content=body.encode(), headers=cors)

    # --- storage -------------------------------------------------------------------------
    def _storage(self, request, path):
        if request.method == "GET" and path == f"/bucket/{self.bucket}":
            return httpx.Response(200, json={"id": self.bucket, "name": self.bucket, "public": self.public,
                                             "file_size_limit": self.limit,
                                             "allowed_mime_types": ["application/pdf"]})
        sign = f"/object/upload/sign/{self.bucket}/"
        if request.method == "POST" and path.startswith(sign):
            name = path[len(sign):]
            token = f"tok-{len(self.tokens)}-{name}"
            self.tokens[token] = name
            return httpx.Response(200, json={"url": f"{sign}{name}?token={token}"})
        obj = f"/object/{self.bucket}/"
        if request.method == "GET" and path.startswith(obj):
            data = self.objects.get(path[len(obj):])
            if data is None:
                return httpx.Response(400, json={"statusCode": "404", "error": "not_found"})
            return httpx.Response(200, content=data, headers={"content-type": "application/pdf"})
        if request.method == "DELETE" and path == f"/object/{self.bucket}":
            for p in json.loads(request.content)["prefixes"]:
                self.objects.pop(p, None)
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    def browser_upload(self, url: str, headers: dict, body: bytes) -> tuple[int, str]:
        """What Storage does with the browser's PUT to a signed upload URL."""
        parsed = urlparse(url)
        token = parse_qs(parsed.query).get("token", [""])[0]
        name = self.tokens.get(token)
        if name is None or not unquote(parsed.path).endswith(name):
            return 400, '{"error":"invalid signature"}'
        if headers.get("x-upsert") != "false":
            return 400, '{"error":"x-upsert header missing"}'
        ctype = headers.get("content-type", "")
        msg = email.parser.BytesParser().parsebytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
        parts = [p for p in msg.get_payload() if p.get_param("name", header="content-disposition") == ""]
        if not parts:
            return 400, '{"error":"no file"}'
        part = parts[0]
        if part.get_content_type() != "application/pdf":
            return 415, '{"error":"invalid_mime_type"}'
        data = part.get_payload(decode=True)
        if len(data) > self.limit:
            return 413, '{"error":"Payload too large","message":"The object exceeded the maximum allowed size"}'
        if name in self.objects:
            return 409, '{"error":"Duplicate"}'
        with self._lock:
            self.objects[name] = data
        return 200, json.dumps({"Key": f"{self.bucket}/{name}"})

    def put_object(self, name: str, data: bytes) -> None:
        self.objects[name] = data

    # --- PostgREST -------------------------------------------------------------------------
    def _match(self, row, params):
        for key, values in params.items():
            if key in ("select", "limit"):
                continue
            op, _, arg = values[0].partition(".")
            val = row.get(key)
            if op == "eq" and str(val) != arg:
                return False
            if op == "in" and str(val) not in arg.strip("()").split(","):
                return False
            if op == "lt" and not (str(val) < arg):
                return False
        return True

    def _select(self, row, params):
        fields = params.get("select", ["*"])[0]
        return dict(row) if fields == "*" else {f: row.get(f) for f in fields.split(",")}

    def _rest(self, request):
        params = parse_qs(request.url.query.decode())
        want_rows = "return=representation" in request.headers.get("prefer", "")
        if request.method == "GET":
            fields = params.get("select", ["*"])[0]
            known = {"id", "owner_hash", "filename", "size_bytes", "storage_path", "page_count", "empty_pages",
                     "pages", "chunk_size", "chunk_overlap", "version", "created_at", "expires_at", "*"}
            if any(f not in known for f in fields.split(",")):
                return httpx.Response(400, json={"code": "42703", "message": f"column does not exist: {fields}"})
            rows = [self._select(r, params) for r in self.rows.values() if self._match(r, params)]
            return httpx.Response(200, json=rows[: int(params.get("limit", [10**6])[0])])
        if request.method == "POST":
            row = json.loads(request.content)
            if row["id"] in self.rows:
                return httpx.Response(409, json={"code": "23505", "message": "duplicate key"})
            self.rows[row["id"]] = row
            return httpx.Response(201, json=[row] if want_rows else [])
        if request.method == "PATCH":
            changes = json.loads(request.content)
            hit = [r for r in self.rows.values() if self._match(r, params)]
            for r in hit:
                r.update(changes)
            return httpx.Response(200, json=[dict(r) for r in hit] if want_rows else [])
        if request.method == "DELETE":
            for r in [r for r in self.rows.values() if self._match(r, params)]:
                del self.rows[r["id"]]
            return httpx.Response(204)
        return httpx.Response(405)
