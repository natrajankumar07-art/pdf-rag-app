"""The ten required test scenarios, run against the real HTTP API."""
from app.config import INSUFFICIENT_INFO_ERROR

from .conftest import FIXTURES, upload

ERR = INSUFFICIENT_INFO_ERROR


def _full_text(payload):
    # Reconstruct document text from chunk offsets to check coverage.
    return "".join(c["text"] for c in payload["chunks"])


# 1. Upload a valid PDF and extract its text --------------------------------
def test_01_upload_valid_pdf_extracts_text(handbook):
    doc = handbook["document"]
    assert doc["filename"] == "handbook.pdf"
    assert doc["page_count"] == 4
    assert doc["size_bytes"] == (FIXTURES / "handbook.pdf").stat().st_size
    assert doc["char_count"] > 2000
    assert doc["empty_pages"] == []
    text = _full_text(handbook)
    for phrase in ["Northwind Solar", "Maria Okafor", "45 days", "1-800-555-0142"]:
        assert phrase in text


# 2. Default chunking ----------------------------------------------------------
def test_02_default_chunking(handbook):
    assert handbook["chunk_size"] == 1000 and handbook["chunk_overlap"] == 200
    chunks = handbook["chunks"]
    assert handbook["total"] == len(chunks) >= 3
    ids = [c["id"] for c in chunks]
    assert ids == list(range(1, len(chunks) + 1))
    for c in chunks:
        assert 0 < c["char_count"] == len(c["text"]) <= 1000
        assert c["pages"] and all(1 <= p <= 4 for p in c["pages"])
        assert c["text"] == c["text"].strip()
    for a, b in zip(chunks, chunks[1:]):
        overlap = a["end"] - b["start"]
        assert 0 < overlap <= 200, "consecutive chunks should overlap by at most 200 chars"
        assert b["start"] > a["start"]


# 3. Changing chunk size regenerates chunks ---------------------------------
def test_03_change_chunk_size_regenerates(client, handbook):
    doc_id = handbook["document"]["id"]
    r = client.post(f"/api/documents/{doc_id}/chunks", json={"chunk_size": 300, "chunk_overlap": 50})
    assert r.status_code == 200, r.text
    small = r.json()
    assert small["version"] == handbook["version"] + 1
    assert small["chunk_size"] == 300
    assert small["total"] > handbook["total"]
    assert all(c["char_count"] <= 300 for c in small["chunks"])
    # GET returns the regenerated set
    assert client.get(f"/api/documents/{doc_id}").json()["total"] == small["total"]


# 4. Changing overlap regenerates chunks ------------------------------------
def test_04_change_overlap_regenerates(client, handbook):
    doc_id = handbook["document"]["id"]
    r = client.post(f"/api/documents/{doc_id}/chunks", json={"chunk_size": 1000, "chunk_overlap": 0})
    assert r.status_code == 200
    no_overlap = r.json()
    assert no_overlap["chunk_overlap"] == 0
    for a, b in zip(no_overlap["chunks"], no_overlap["chunks"][1:]):
        assert b["start"] >= a["end"]
    r = client.post(f"/api/documents/{doc_id}/chunks", json={"chunk_size": 1000, "chunk_overlap": 600})
    big = r.json()
    assert big["version"] == no_overlap["version"] + 1
    assert big["total"] > no_overlap["total"]
    assert any(a["end"] - b["start"] > 200 for a, b in zip(big["chunks"], big["chunks"][1:]))


def test_04b_invalid_chunk_settings_rejected(client, handbook):
    doc_id = handbook["document"]["id"]
    cases = [
        ({"chunk_size": 500, "chunk_overlap": 500}, "smaller than chunk size"),
        ({"chunk_size": 50, "chunk_overlap": 0}, "chunk_size"),
        ({"chunk_size": 6000, "chunk_overlap": 0}, "chunk_size"),
        ({"chunk_size": 2000, "chunk_overlap": 1500}, "chunk_overlap"),
        ({"chunk_size": 1000, "chunk_overlap": -1}, "chunk_overlap"),
    ]
    for body, msg in cases:
        r = client.post(f"/api/documents/{doc_id}/chunks", json=body)
        assert r.status_code == 422, body
        assert msg in r.json()["detail"], r.json()
    # Upload-time validation too
    r = upload(client, size=300, overlap=300)
    assert r.status_code == 422 and "smaller than chunk size" in r.json()["detail"]


# 5 + 6. Answerable question, answer supported by retrieved chunks ----------
def test_05_06_answerable_question_is_supported(client, handbook):
    doc_id = handbook["document"]["id"]
    chunk_by_id = {c["id"]: c for c in handbook["chunks"]}
    r = client.post(f"/api/documents/{doc_id}/ask", json={"question": "When was Northwind Solar founded?"})
    assert r.status_code == 200
    res = r.json()
    assert res["status"] == "answered"
    assert "2011" in res["answer"]
    assert res["citations"]
    used = {x["chunk_id"] for x in res["retrieved"] if x["passed"]}
    for c in res["citations"]:
        assert c["chunk_id"] in used
        chunk_text = chunk_by_id[c["chunk_id"]]["text"]
        assert chunk_text[c["offset"] : c["offset"] + len(c["quote"])] == c["quote"]
        assert c["quote"] in res["answer"]  # extractive answers are verbatim


# 7 + 8. Unanswerable questions return the exact error -----------------------
def test_07_08_unanswerable_questions_return_exact_error(client, handbook):
    doc_id = handbook["document"]["id"]
    for q in [
        "What is the capital of France?",
        "How do I bake sourdough bread?",
        "What is the price of a 7 kW system?",       # related words, but no price in the PDF
        "Does Northwind install systems in Texas?",  # Texas never appears
    ]:
        res = client.post(f"/api/documents/{doc_id}/ask", json={"question": q}).json()
        assert res["status"] == "insufficient", (q, res)
        assert res["answer"] == ERR
        assert res["citations"] == []


# 9. Citations and page references ------------------------------------------
def test_09_citation_page_references(client, handbook):
    doc_id = handbook["document"]["id"]
    expectations = {
        "When was Northwind Solar founded?": 1,
        "How long does the site survey take?": 2,
        "What percent of rated output is guaranteed for panels after 25 years?": 3,
        "How many days do customers have to cancel for a full refund?": 4,
    }
    for q, page in expectations.items():
        res = client.post(f"/api/documents/{doc_id}/ask", json={"question": q}).json()
        assert res["status"] == "answered", (q, res["reason"])
        assert all(c["pages"] == [page] for c in res["citations"]), (q, res["citations"])


# 10. Invalid PDFs and empty documents --------------------------------------
def test_10_invalid_and_empty_documents(client):
    cases = {
        "empty.pdf": "empty",
        "not_a_pdf.pdf": "not a valid PDF",
        "corrupted.pdf": "corrupted",
        "blank.pdf": "No extractable text",
        "scanned.pdf": "No extractable text",
    }
    for name, msg in cases.items():
        r = upload(client, name)
        assert r.status_code == 422, name
        assert msg in r.json()["detail"], (name, r.json())

    r = upload(client, data=b"hello", filename="notes.txt")
    assert r.status_code == 415

    r = client.post("/api/documents/doesnotexist/ask", json={"question": "hi"})
    assert r.status_code == 404
    r = client.post("/api/documents/doesnotexist/chunks", json={"chunk_size": 500, "chunk_overlap": 0})
    assert r.status_code == 404


def test_10b_oversized_upload_rejected(client, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "max_upload_mb", 0)
    r = upload(client)
    assert r.status_code == 413


def test_empty_question_rejected(client, handbook):
    doc_id = handbook["document"]["id"]
    assert client.post(f"/api/documents/{doc_id}/ask", json={"question": ""}).status_code == 422
    assert client.post(f"/api/documents/{doc_id}/ask", json={"question": "   "}).status_code == 422


def test_large_pdf_is_handled(client):
    import time

    t = time.perf_counter()
    r = upload(client, "large.pdf", size=500, overlap=100)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["document"]["page_count"] == 300
    assert body["total"] > 300
    res = client.post(
        f"/api/documents/{body['document']['id']}/ask",
        json={"question": "What is the reference code for record 120.3?"},
    ).json()
    assert time.perf_counter() - t < 60
    assert res["status"] == "answered"
    assert "RC-00842" in res["answer"]  # 120 * 7 + 2
    assert res["citations"][0]["pages"] == [120]
