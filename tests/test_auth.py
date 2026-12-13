"""Documents belong to the browser that uploaded them (anonymous session cookie)."""
import hashlib

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.auth import COOKIE, owner_of
from app.main import app
from tests.conftest import pdf_bytes, upload
from tests.fake_supabase import FakeSupabase

ID_ONLY = "Document not found. It may have expired; please upload it again."


@pytest.fixture()
def other(client):
    """A second browser: same server, its own cookie jar."""
    with TestClient(app) as c:
        yield c


def _endpoints(doc_id):
    return [
        ("GET", f"/api/documents/{doc_id}", None),
        ("POST", f"/api/documents/{doc_id}/ask", {"question": "When was Northwind Solar founded?"}),
        ("POST", f"/api/documents/{doc_id}/chunks", {"chunk_size": 500, "chunk_overlap": 50}),
        ("DELETE", f"/api/documents/{doc_id}", None),
    ]


def test_first_request_sets_a_private_session_cookie(client):
    r = client.get("/api/config")
    header = r.headers["set-cookie"]
    assert header.startswith(f"{COOKIE}=")
    for attr in ("HttpOnly", "Path=/", "SameSite=lax", "Max-Age="):
        assert attr.lower() in header.lower()
    assert "secure" not in header.lower()  # plain http (local)
    assert len(client.cookies[COOKIE]) == 43
    assert "set-cookie" not in client.get("/api/config").headers  # kept, not reissued


def test_cookie_is_secure_behind_https(client):
    r = client.get("/api/config", headers={"x-forwarded-proto": "https"})
    assert "secure" in r.headers["set-cookie"].lower()


def test_static_files_do_not_get_a_cookie(client):
    assert "set-cookie" not in client.get("/").headers


def test_invalid_cookie_is_replaced(other):
    r = other.get("/api/config", headers={"Cookie": f"{COOKIE}=forged"})
    issued = r.headers["set-cookie"].split(";")[0].split("=", 1)[1]
    assert len(issued) == 43 and issued != "forged"


def test_owner_is_a_hash_of_the_key():
    token = "a" * 43
    assert owner_of(token) == hashlib.sha256(token.encode()).hexdigest() != token


def test_document_id_alone_gives_no_access(client, other):
    doc_id = upload(client).json()["document"]["id"]
    for method, path, body in _endpoints(doc_id):
        r = other.request(method, path, json=body)
        assert r.status_code == 404, (method, path, r.status_code)
        assert r.json()["detail"] == ID_ONLY  # same answer as for an id that does not exist
    # the owner is unaffected: nothing was changed or deleted by the other browser
    owner_view = client.get(f"/api/documents/{doc_id}").json()
    assert owner_view["chunk_size"] == 1000 and owner_view["version"] == 1
    res = client.post(f"/api/documents/{doc_id}/ask", json={"question": "When was Northwind Solar founded?"})
    assert "2011" in res.json()["answer"]


def test_owner_keeps_full_access(client):
    doc_id = upload(client).json()["document"]["id"]
    for method, path, body in _endpoints(doc_id):
        assert client.request(method, path, json=body).status_code == 200, (method, path)


def test_lost_cookie_means_lost_access(client):
    doc_id = upload(client).json()["document"]["id"]
    client.cookies.clear()
    assert client.get(f"/api/documents/{doc_id}").status_code == 404


def test_cross_site_requests_cannot_use_the_cookie(client):
    """SameSite=Lax keeps the cookie off other sites' POSTs; JSON endpoints would also
    need a CORS preflight, which the API never grants."""
    r = client.options("/api/uploads", headers={"Origin": "https://evil.example",
                                                "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r.headers


# ---------- Supabase mode ----------
def test_supabase_rows_record_the_owner_and_other_browsers_are_refused(client, other, monkeypatch):
    from tests.test_supabase_store import direct_upload, new_instance

    fake = FakeSupabase()
    monkeypatch.setattr(main, "store", new_instance(fake))
    doc_id = direct_upload(client, fake).json()["document"]["id"]
    assert fake.rows[doc_id]["owner_hash"] == owner_of(client.cookies[COOKIE])

    monkeypatch.setattr(main, "store", new_instance(fake))  # cold instance, loads from Supabase
    assert other.get(f"/api/documents/{doc_id}").status_code == 404
    assert client.get(f"/api/documents/{doc_id}").status_code == 200


def test_another_browser_cannot_process_or_steal_an_upload(client, other, monkeypatch):
    from tests.test_supabase_store import multipart, new_instance

    fake = FakeSupabase()
    monkeypatch.setattr(main, "store", new_instance(fake))
    ticket = client.post("/api/uploads", json={"filename": "cv.pdf", "size_bytes": 100}).json()
    body, ctype = multipart(pdf_bytes("cv.pdf"), "cv.pdf")
    assert fake.browser_upload(ticket["upload_url"], {**ticket["headers"], "content-type": ctype}, body)[0] == 200
    req = {"filename": "cv.pdf", "chunk_size": 1000, "chunk_overlap": 200}
    # The other browser knows the id but its uploads live under a different owner path.
    r = other.post(f"/api/documents/{ticket['document_id']}/process", json=req)
    assert r.status_code == 404 and fake.rows == {}
    assert client.post(f"/api/documents/{ticket['document_id']}/process", json=req).status_code == 200
    # After processing, the other browser still gets 404 (not the owner's document).
    assert other.post(f"/api/documents/{ticket['document_id']}/process", json=req).status_code == 404
