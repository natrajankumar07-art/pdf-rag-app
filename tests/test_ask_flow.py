"""Regression tests for the question-answering flow (Ask button stayed disabled after upload).

Root cause: after a successful upload the frontend set `state.doc` but never re-evaluated the
Ask button, so it stayed disabled until something else (only a re-chunk) refreshed it.

The API tests always run. The browser tests drive the real UI against a live server with
Playwright and are skipped when Playwright or its Chromium build is not installed
(`python -m playwright install chromium`).
"""
import socket
import threading
import time

import pytest

from app.config import Settings
from app.llm import make_llm
from app.main import app
from tests.conftest import FIXTURES

ERR = "ERROR: The uploaded document does not contain sufficient information to answer this question."


# ---------- API: extractive mode needs no key --------------------------------------------------
def test_no_api_key_means_extractive_mode(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    assert make_llm(Settings()) is None


def test_extractive_ask_end_to_end_without_key(client, handbook):
    cfg = client.get("/api/config").json()
    assert cfg["mode"] == "extractive" and cfg["llm"] is None
    doc_id = handbook["document"]["id"]

    res = client.post(f"/api/documents/{doc_id}/ask", json={"question": "When was Northwind Solar founded?"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "answered" and body["mode"] == "extractive"
    assert "2011" in body["answer"]
    assert body["citations"] and all(c["pages"] for c in body["citations"])

    res = client.post(f"/api/documents/{doc_id}/ask", json={"question": "What is the capital of France?"}).json()
    assert res["status"] == "insufficient" and res["answer"] == ERR and res["citations"] == []


def test_ask_unknown_document_is_404(client):
    r = client.post("/api/documents/does-not-exist/ask", json={"question": "anything?"})
    assert r.status_code == 404


# ---------- Browser: the real UI ---------------------------------------------------------------
sync_api = pytest.importorskip("playwright.sync_api")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server_url():
    import uvicorn

    port = _free_port()
    app.state.llm = None  # extractive mode: no API key involved
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started:
        if time.time() > deadline:
            pytest.fail("test server did not start")
        time.sleep(0.05)
    app.state.llm = None
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture()
def page(server_url):
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as e:  # Chromium not installed
            pytest.skip(f"Chromium unavailable: {e}")
        pg = browser.new_page(viewport={"width": 1440, "height": 900})
        pg.errors = []
        pg.on("pageerror", lambda e: pg.errors.append(str(e)))
        pg.on("console", lambda m: m.type == "error" and pg.errors.append(m.text))
        pg.goto(server_url)
        sync_api.expect(pg.locator("#engine")).to_contain_text("Extractive mode")
        yield pg
        browser.close()


def _upload(pg):
    pg.set_input_files("#file-input", str(FIXTURES / "handbook.pdf"))
    sync_api.expect(pg.locator("#workspace")).to_be_visible(timeout=20000)
    assert pg.locator(".chunk").count() >= 3  # chunks generated and displayed


def test_ask_button_enables_after_upload_without_rechunk(page):
    expect = sync_api.expect
    ask = page.locator("#ask-btn")
    _upload(page)
    expect(ask).to_be_disabled()            # empty question
    page.fill("#question", "   ")
    expect(ask).to_be_disabled()            # whitespace only
    page.fill("#question", "When was Northwind Solar founded?")
    expect(ask).to_be_enabled()             # the bug: this stayed disabled
    page.fill("#question", "")
    expect(ask).to_be_disabled()
    assert page.errors == []


def test_click_ask_shows_grounded_answer_and_citations(page):
    expect = sync_api.expect
    _upload(page)
    page.fill("#question", "How many days do customers have to cancel for a full refund?")
    page.click("#ask-btn")
    card = page.locator(".qa").first
    expect(card.locator(".qa-answer")).to_contain_text("45 days", timeout=20000)
    expect(card.locator(".cite").first).to_contain_text("p. 4")
    expect(card.locator(".qa-foot")).to_contain_text("extractive")
    expect(page.locator("#question")).to_have_value("")
    expect(page.locator("#ask-btn")).to_be_disabled()  # cleared input -> disabled again

    page.fill("#question", "What is the capital of France?")
    page.click("#ask-btn")
    expect(page.locator(".qa").first.locator(".qa-error")).to_have_text(ERR, timeout=20000)
    assert page.errors == []


def test_enter_submits_and_shift_enter_adds_newline(page):
    expect = sync_api.expect
    _upload(page)
    q = page.locator("#question")
    q.click()
    page.keyboard.type("When was Northwind")
    page.keyboard.press("Shift+Enter")
    page.keyboard.type("Solar founded?")
    expect(q).to_have_value("When was Northwind\nSolar founded?")
    assert page.locator(".qa").count() == 0  # Shift+Enter did not submit

    page.keyboard.press("Enter")
    expect(page.locator(".qa").first.locator(".qa-answer")).to_contain_text("2011", timeout=20000)
    expect(q).to_have_value("")
    assert page.errors == []


def test_cv_company_question_in_browser(page):
    """Extractive mode, no key: a company question returns the role with citations."""
    expect = sync_api.expect
    page.set_input_files("#file-input", str(FIXTURES / "cv.pdf"))
    sync_api.expect(page.locator("#workspace")).to_be_visible(timeout=20000)
    page.fill("#question", "Tell me about Schneider Electric")
    page.keyboard.press("Enter")
    card = page.locator(".qa").first
    answer = card.locator(".qa-answer")
    expect(answer).to_contain_text("Senior Data Engineer", timeout=20000)
    expect(answer).to_contain_text("EcoStruxure")
    assert card.locator(".cite").count() >= 3
    card.locator(".cite").first.click()
    expect(page.locator("mark.cite-mark")).to_contain_text("Schneider Electric")

    page.fill("#question", "What is the candidate's expected salary?")
    page.click("#ask-btn")
    expect(page.locator(".qa").first.locator(".qa-error")).to_have_text(ERR, timeout=20000)
    assert page.errors == []


def test_platform_413_shows_readable_message(page):
    """Vercel answers bodies over 4.5 MB with a plain 413 before the app runs."""
    expect = sync_api.expect
    page.route("**/api/documents", lambda route: route.fulfill(
        status=413, body="Request Entity Too Large", content_type="text/plain"))
    page.set_input_files("#file-input", str(FIXTURES / "handbook.pdf"))
    expect(page.locator(".toast.error")).to_contain_text("larger than the server accepts")
    expect(page.locator("#workspace")).to_be_hidden()


def _route_storage(page, fake):
    """Send the browser's upload to the signed URL to the fake Supabase Storage."""
    from tests.fake_supabase import URL

    cors = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "PUT, OPTIONS",
            "Access-Control-Allow-Headers": "*"}

    def handle(route, request):
        if request.method == "OPTIONS":
            route.fulfill(status=200, headers=cors)
            return
        status, body = fake.browser_upload(request.url, request.headers, request.post_data_buffer or b"")
        route.fulfill(status=status, body=body, headers={**cors, "Content-Type": "application/json"})

    page.route(f"{URL}/storage/v1/object/upload/sign/**", handle)


def test_direct_upload_to_supabase_in_browser(page, monkeypatch):
    """Persistent mode: the PDF goes straight to Storage, then survives an instance change."""
    import app.main as main
    from tests.fake_supabase import FakeSupabase
    from tests.test_supabase_store import new_instance

    expect = sync_api.expect
    fake = FakeSupabase()
    monkeypatch.setattr(main, "store", new_instance(fake))
    _route_storage(page, fake)
    page.reload()
    expect(page.locator("#engine")).to_contain_text("Extractive mode")

    page.set_input_files("#file-input", str(FIXTURES / "cv.pdf"))
    expect(page.locator("#workspace")).to_be_visible(timeout=20000)
    (doc_id,) = fake.rows
    assert [p.split("/")[1] for p in fake.objects] == [f"{doc_id}.pdf"]

    monkeypatch.setattr(main, "store", new_instance(fake))  # next request lands on a cold instance
    page.fill("#question", "Tell me about Schneider Electric")
    page.keyboard.press("Enter")
    expect(page.locator(".qa").first.locator(".qa-answer")).to_contain_text("EcoStruxure", timeout=20000)
    assert page.errors == []


def test_direct_upload_over_bucket_limit_in_browser(page, monkeypatch):
    import app.main as main
    from tests.fake_supabase import FakeSupabase
    from tests.test_supabase_store import new_instance

    fake = FakeSupabase(file_size_limit=1000)
    monkeypatch.setattr(main, "store", new_instance(fake))
    _route_storage(page, fake)
    page.reload()
    sync_api.expect(page.locator("#engine")).to_contain_text("Extractive mode")
    page.set_input_files("#file-input", str(FIXTURES / "handbook.pdf"))
    sync_api.expect(page.locator(".toast.error")).to_contain_text("larger than the storage limit")
    assert fake.rows == {} and fake.objects == {}


def test_document_is_private_to_the_uploading_browser(page, server_url):
    expect = sync_api.expect
    with page.expect_response("**/api/documents") as resp:
        page.set_input_files("#file-input", str(FIXTURES / "handbook.pdf"))
    doc_id = resp.value.json()["document"]["id"]
    expect(page.locator("#workspace")).to_be_visible(timeout=20000)

    (cookie,) = [c for c in page.context.cookies() if c["name"] == "docqa_session"]
    assert cookie["httpOnly"] and cookie["sameSite"] == "Lax"
    assert "docqa_session" not in page.evaluate("document.cookie")  # invisible to page scripts

    assert page.request.get(f"{server_url}/api/documents/{doc_id}").status == 200
    other = page.context.browser.new_context()  # another browser profile / device
    try:
        r = other.request.get(f"{server_url}/api/documents/{doc_id}")
        assert r.status == 404
        r = other.request.post(f"{server_url}/api/documents/{doc_id}/ask",
                               data={"question": "When was Northwind Solar founded?"})
        assert r.status == 404
    finally:
        other.close()
    assert page.errors == []
