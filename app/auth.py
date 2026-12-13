"""Anonymous browser sessions: documents belong to the browser that uploaded them.

There is no sign-up and no password. On its first API request a browser receives a
random 256-bit key in an HttpOnly cookie. Every document stores the SHA-256 of that
key as its owner, and every document request must come with the matching cookie,
so knowing a document id is not enough to read it.

* The key itself is never stored; a leaked database row does not grant access.
* HttpOnly: page scripts cannot read the cookie. SameSite=Lax: other sites cannot
  make the browser send it with their POST requests. Secure over HTTPS.
* Stateless: any server instance can check a request, nothing to configure.
* Trade-off: access is tied to that browser. Another device, a private window or
  cleared cookies start a new, empty session.
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets

from fastapi import FastAPI, Request

COOKIE = "docqa_session"
MAX_AGE = 30 * 24 * 3600  # seconds; documents themselves expire sooner (DOCUMENT_TTL_HOURS)
_TOKEN = re.compile(r"^[A-Za-z0-9_-]{43}$")  # 32 random bytes, base64url without padding


def new_token() -> str:
    return secrets.token_urlsafe(32)


def owner_of(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def same_owner(a: str, b: str) -> bool:
    return bool(a) and bool(b) and hmac.compare_digest(a, b)


def _is_https(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    return proto.split(",")[0].strip() == "https"


def install(app: FastAPI) -> None:
    """Attach the session to every /api request (request.state.owner)."""

    @app.middleware("http")
    async def session(request: Request, call_next):
        if not request.url.path.startswith("/api/"):
            return await call_next(request)
        token = request.cookies.get(COOKIE, "")
        fresh = not _TOKEN.match(token)
        if fresh:
            token = new_token()
        request.state.owner = owner_of(token)
        response = await call_next(request)
        if fresh:
            response.set_cookie(COOKIE, token, max_age=MAX_AGE, path="/", httponly=True,
                                samesite="lax", secure=_is_https(request))
        return response
