"""Persistent storage on Supabase, against an in-memory fake of its REST API.

Each SupabaseStore instance stands for one serverless instance: they share only
the (fake) Supabase project, like Vercel instances do.
"""
import json
import re

import httpx
import pytest

import app.main as main
from app.auth import COOKIE, owner_of
from app.config import Settings
from app.embeddings import TfidfEmbedder
from app.supabase_store import SupabaseClient, SupabaseStore
from tests.conftest import pdf_bytes, upload
from tests.fake_supabase import SECRET, URL, FakeSupabase

ERR = "ERROR: The uploaded document does not contain sufficient information to answer this question."


@pytest.fixture()
def fake():
    return FakeSupabase()


def new_instance(fake, ttl_hours=24.0):
    client = SupabaseClient(URL, SECRET, "documents", transport=fake.transport())
    return SupabaseStore(client, max_documents=10, ttl_hours=ttl_hours, embedder=TfidfEmbedder())


@pytest.fixture()
def instance_a(fake, client, monkeypatch):
    a = new_instance(fake)
    monkeypatch.setattr(main, "store", a)
    return a


def owner(client) -> str:
    """Owner hash of the test client's browser session (cookie set on first /api call)."""
    if COOKIE not in client.cookies:
        client.get("/api/config")
    return owner_of(client.cookies[COOKIE])


def use(monkeypatch, instance):
    monkeypatch.setattr(main, "store", instance)


def multipart(data: bytes, filename: str, content_type="application/pdf"):
    """The body a browser sends for FormData(cacheControl, "" -> file)."""
    boundary = "----docqa-test-boundary"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"cacheControl\"\r\n\r\n3600\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"\"; filename=\"{filename}\"\r\n"
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def direct_upload(client, fake, name="cv.pdf", data=None, size=1000, overlap=200, filename=None):
    data = pdf_bytes(name) if data is None else data
    filename = filename or name
    r = client.post("/api/uploads", json={"filename": filename, "size_bytes": len(data)})
    assert r.status_code == 200, r.text
    ticket = r.json()
    body, ctype = multipart(data, filename)
    status, text = fake.browser_upload(ticket["upload_url"], {**ticket["headers"], "content-type": ctype}, body)
    assert status == 200, text
    return client.post(f"/api/documents/{ticket['document_id']}/process",
                       json={"filename": filename, "chunk_size": size, "chunk_overlap": overlap})


def ask(client, doc_id, q):
    return client.post(f"/api/documents/{doc_id}/ask", json={"question": q})


# ---------- configuration ----------
def test_config_reports_direct_upload_and_full_size_limit(client, instance_a):
    cfg = client.get("/api/config").json()
    assert cfg["storage"] == "supabase" and cfg["upload"] == "direct"
    assert SECRET not in json.dumps(cfg)


def test_supabase_is_chosen_when_configured(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", URL)
    monkeypatch.setenv("SUPABASE_SECRET_KEY", SECRET)
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("MAX_UPLOAD_MB", raising=False)
    monkeypatch.delenv("STORAGE_BACKEND", raising=False)
    s = Settings()
    assert s.use_supabase and s.max_upload_mb == 50  # direct uploads skip Vercel's 4.5 MB limit
    assert isinstance(main.make_store(s), SupabaseStore)
    monkeypatch.setenv("STORAGE_BACKEND", "memory")
    assert not Settings().use_supabase
    monkeypatch.setenv("STORAGE_BACKEND", "supabase")
    monkeypatch.delenv("SUPABASE_SECRET_KEY")
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    with pytest.raises(RuntimeError):
        Settings().use_supabase


def test_service_role_jwt_is_also_sent_as_bearer():
    seen = {}

    def handler(request):
        seen.update(request.headers)
        return httpx.Response(200, json=[])

    jwt = "eyJhbGciOiJIUzI1NiJ9.e30.sig"
    SupabaseClient(URL, jwt, "documents", transport=httpx.MockTransport(handler)).select("x" * 32)
    assert seen["apikey"] == jwt and seen["authorization"] == f"Bearer {jwt}"


def test_memory_mode_has_no_direct_upload(client):
    assert client.get("/api/config").json()["upload"] == "multipart"
    assert client.post("/api/uploads", json={"filename": "a.pdf", "size_bytes": 10}).status_code == 404


# ---------- direct upload and persistence ----------
def test_direct_upload_flow_persists_document(client, fake, instance_a):
    r = direct_upload(client, fake)
    assert r.status_code == 200, r.text
    body = r.json()
    doc_id = body["document"]["id"]
    assert re.fullmatch(r"[0-9a-f]{32}", doc_id)
    assert body["total"] == len(body["chunks"]) > 0 and body["version"] == 1
    row = fake.rows[doc_id]
    path = f"{owner(client)}/{doc_id}.pdf"
    assert row["chunk_size"] == 1000 and row["storage_path"] == path and row["owner_hash"] == owner(client)
    assert path in fake.objects
    assert client.cookies[COOKIE] not in json.dumps(fake.rows)  # only the hash is stored
    assert "Schneider Electric" in "".join(p["text"] for p in row["pages"])

    res = ask(client, doc_id, "Tell me about Schneider Electric").json()
    assert res["status"] == "answered" and "EcoStruxure" in res["answer"]


def test_document_survives_restart_and_other_instances(client, fake, instance_a, monkeypatch):
    doc_id = direct_upload(client, fake).json()["document"]["id"]

    use(monkeypatch, new_instance(fake))  # cold instance (or restart): empty cache
    res = ask(client, doc_id, "What programming languages does the candidate know?").json()
    assert res["status"] == "answered" and "Python, SQL, Scala" in res["answer"]
    assert client.get(f"/api/documents/{doc_id}").json()["document"]["filename"] == "cv.pdf"


def test_rechunk_on_one_instance_is_seen_by_another(client, fake, instance_a, monkeypatch):
    doc_id = direct_upload(client, fake).json()["document"]["id"]
    client.get(f"/api/documents/{doc_id}")  # instance A caches version 1

    b = new_instance(fake)
    use(monkeypatch, b)
    r = client.post(f"/api/documents/{doc_id}/chunks", json={"chunk_size": 300, "chunk_overlap": 50})
    assert r.status_code == 200 and r.json()["version"] == 2

    use(monkeypatch, instance_a)  # A still holds the version-1 chunks in memory
    body = client.get(f"/api/documents/{doc_id}").json()
    assert (body["chunk_size"], body["chunk_overlap"], body["version"]) == (300, 50, 2)
    assert all(len(c["text"]) <= 300 for c in body["chunks"])
    res = ask(client, doc_id, "Tell me about Schneider Electric").json()
    assert res["chunk_version"] == 2 and "EcoStruxure" in res["answer"]


def test_concurrent_rechunk_does_not_lose_updates(client, fake, instance_a, monkeypatch):
    doc_id = direct_upload(client, fake).json()["document"]["id"]
    b = new_instance(fake)
    stale = instance_a.get(doc_id)
    b.rechunk(b.get(doc_id), 500, 100)          # B saves version 2
    instance_a.rechunk(stale, 800, 100)          # A still at version 1: conflict, retried on top
    assert fake.rows[doc_id]["version"] == 3 and fake.rows[doc_id]["chunk_size"] == 800
    assert stale.version == 3 and stale.chunk_size == 800


def test_multipart_upload_also_persists(client, fake, instance_a, monkeypatch):
    r = upload(client, "handbook.pdf")
    assert r.status_code == 200, r.text
    doc_id = r.json()["document"]["id"]
    assert fake.rows[doc_id]["storage_path"] is None
    use(monkeypatch, new_instance(fake))
    res = ask(client, doc_id, "When was Northwind Solar founded?").json()
    assert "2011" in res["answer"]


def test_process_is_idempotent(client, fake, instance_a):
    r = direct_upload(client, fake)
    doc_id = r.json()["document"]["id"]
    again = client.post(f"/api/documents/{doc_id}/process",
                        json={"filename": "cv.pdf", "chunk_size": 1000, "chunk_overlap": 200})
    assert again.status_code == 200 and again.json()["document"]["id"] == doc_id
    assert len(fake.rows) == 1


# ---------- upload validation ----------
def test_upload_request_validation(client, instance_a, monkeypatch):
    post = lambda **kw: client.post("/api/uploads", json=kw)  # noqa: E731
    assert post(filename="notes.txt", size_bytes=10).status_code == 415
    assert post(filename="a.pdf", size_bytes=0).status_code == 422
    assert post(filename="a.pdf", size_bytes=51 * 1024 * 1024).status_code == 413
    assert post(filename="a.pdf").status_code == 422


def test_invalid_pdf_upload_is_rejected_and_removed(client, fake, instance_a):
    r = direct_upload(client, fake, data=pdf_bytes("corrupted.pdf"), filename="broken.pdf")
    assert r.status_code == 422 and "corrupted" in r.json()["detail"]
    assert fake.objects == {} and fake.rows == {}

    r = direct_upload(client, fake, name="scanned.pdf")
    assert r.status_code == 422 and "No extractable text" in r.json()["detail"]
    assert fake.objects == {}


def test_oversized_object_is_rejected_and_removed(client, fake, instance_a, monkeypatch):
    monkeypatch.setattr(main.settings, "max_upload_mb", 1)
    doc_id = "a" * 32
    fake.put_object(f"{owner(client)}/{doc_id}.pdf", b"%PDF-1.4\n" + b"0" * (2 * 1024 * 1024))
    r = client.post(f"/api/documents/{doc_id}/process",
                    json={"filename": "big.pdf", "chunk_size": 1000, "chunk_overlap": 200})
    assert r.status_code == 413
    assert fake.objects == {}


def test_missing_or_invalid_upload_ids(client, fake, instance_a):
    body = {"filename": "a.pdf", "chunk_size": 1000, "chunk_overlap": 200}
    assert client.post(f"/api/documents/{'b' * 32}/process", json=body).status_code == 404
    calls = len(fake.requests)
    assert client.post("/api/documents/other-bucket.pdf/process", json=body).status_code == 404
    assert client.post("/api/documents/..%2Fsecrets/process", json=body).status_code in (404, 405)
    assert len(fake.requests) == calls  # ids that are not 32 hex chars never reach Storage
    assert client.post(f"/api/documents/{'c' * 32}/process",
                       json={**body, "chunk_overlap": 2000}).status_code == 422
    assert ask(client, "not-an-id", "hello?").status_code == 404


def test_storage_rejects_files_over_the_bucket_limit():
    fake = FakeSupabase(file_size_limit=1000)
    url = SupabaseClient(URL, SECRET, "documents", transport=fake.transport()).create_signed_upload_url("x.pdf")
    body, ctype = multipart(b"%PDF-" + b"0" * 2000, "x.pdf")
    status, text = fake.browser_upload(url, {"x-upsert": "false", "content-type": ctype}, body)
    assert status == 413 and "exceeded the maximum" in text


# ---------- expiry, cleanup, delete ----------
def test_expired_documents_are_gone(client, fake, monkeypatch):
    use(monkeypatch, new_instance(fake, ttl_hours=-1))  # already expired when created
    doc_id = direct_upload(client, fake).json()["document"]["id"]
    assert ask(client, doc_id, "Tell me about Schneider Electric").status_code == 404
    use(monkeypatch, new_instance(fake))
    assert client.get(f"/api/documents/{doc_id}").status_code == 404


def test_cleanup_endpoint_needs_the_cron_secret(client, fake, monkeypatch):
    use(monkeypatch, new_instance(fake, ttl_hours=-1))
    expired = direct_upload(client, fake).json()["document"]["id"]
    use(monkeypatch, new_instance(fake))
    alive = direct_upload(client, fake, name="handbook.pdf").json()["document"]["id"]

    monkeypatch.setattr(main.settings, "cron_secret", "")
    assert client.get("/api/maintenance/cleanup").status_code == 503
    monkeypatch.setattr(main.settings, "cron_secret", "s3cret")
    assert client.get("/api/maintenance/cleanup").status_code == 401
    assert client.get("/api/maintenance/cleanup", headers={"Authorization": "Bearer wrong"}).status_code == 401
    r = client.get("/api/maintenance/cleanup", headers={"Authorization": "Bearer s3cret"})
    assert r.status_code == 200 and r.json() == {"deleted": 1}
    assert set(fake.rows) == {alive} and set(fake.objects) == {f"{owner(client)}/{alive}.pdf"}
    assert expired not in fake.rows


def test_delete_removes_row_and_pdf(client, fake, instance_a):
    doc_id = direct_upload(client, fake).json()["document"]["id"]
    assert client.delete(f"/api/documents/{doc_id}").status_code == 200
    assert fake.rows == {} and fake.objects == {}
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404


# ---------- failures ----------
def test_supabase_outage_returns_503_with_readable_message(client, fake, instance_a, monkeypatch):
    doc_id = direct_upload(client, fake).json()["document"]["id"]
    use(monkeypatch, new_instance(fake))
    fake.fail = True
    r = ask(client, doc_id, "Tell me about Schneider Electric")
    assert r.status_code == 503 and "storage is unavailable" in r.json()["detail"]
    assert client.post("/api/uploads", json={"filename": "a.pdf", "size_bytes": 10}).status_code == 503


def test_publishable_key_is_only_handed_to_the_upload(client, instance_a, monkeypatch):
    monkeypatch.setattr(main.settings, "supabase_publishable_key", "sb_publishable_abc")
    ticket = client.post("/api/uploads", json={"filename": "a.pdf", "size_bytes": 10}).json()
    assert ticket["headers"]["apikey"] == "sb_publishable_abc"
    assert ticket["upload_url"].startswith(f"{URL}/storage/v1/object/upload/sign/documents/")
    assert SECRET not in json.dumps(ticket)
