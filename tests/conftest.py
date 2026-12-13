import os
from pathlib import Path

# Tests run fully offline and deterministically: TF-IDF retrieval and no real LLM.
os.environ["EMBEDDING_PROVIDER"] = "tfidf"
os.environ["LLM_PROVIDER"] = "none"
os.environ.pop("MIN_SIMILARITY", None)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


def _ensure_fixtures():
    if not (FIXTURES / "handbook.pdf").exists():
        from tests.make_pdfs import write_all

        write_all()


_ensure_fixtures()

from app.main import app  # noqa: E402


@pytest.fixture()
def client():
    app.state.llm = None
    with TestClient(app) as c:
        app.state.llm = None  # extractive mode unless a test installs a fake LLM
        yield c
    app.state.llm = None


def pdf_bytes(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def upload(client, name="handbook.pdf", data=None, size=1000, overlap=200, filename=None):
    data = pdf_bytes(name) if data is None else data
    return client.post(
        "/api/documents",
        files={"file": (filename or name, data, "application/pdf")},
        data={"chunk_size": str(size), "chunk_overlap": str(overlap)},
    )


@pytest.fixture()
def handbook(client):
    r = upload(client)
    assert r.status_code == 200, r.text
    return r.json()
