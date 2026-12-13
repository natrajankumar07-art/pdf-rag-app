"""Browser end-to-end check of the full UI flow (needs a running server + Playwright).

    uvicorn app.main:app --port 8000 &
    python tests/e2e_browser.py [base_url] [screenshot_dir]
"""
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
SHOTS = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/e2e")
SHOTS.mkdir(parents=True, exist_ok=True)
FIX = Path(__file__).parent / "fixtures"
ERR = "ERROR: The uploaded document does not contain sufficient information to answer this question."


def main():
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: m.type == "error" and "status of 422" not in m.text and errors.append(m.text))  # 422 is the deliberate bad upload
        page.goto(BASE)
        expect(page.locator("#engine")).to_contain_text("Embeddings")
        page.screenshot(path=SHOTS / "01-empty.png")

        # Invalid file -> error toast, workspace stays hidden
        page.set_input_files("#file-input", str(FIX / "scanned.pdf"))
        expect(page.locator(".toast.error")).to_contain_text("No extractable text")
        expect(page.locator("#workspace")).to_be_hidden()
        page.screenshot(path=SHOTS / "02-scanned-error.png")

        # Valid upload
        page.set_input_files("#file-input", str(FIX / "handbook.pdf"))
        expect(page.locator("#workspace")).to_be_visible(timeout=20000)
        expect(page.locator("#doc-pages")).to_have_text("4")
        n_default = int(page.locator("#chunk-total").inner_text())
        assert n_default == page.locator(".chunk").count() >= 3

        # Change chunk size -> regenerated
        page.fill("#size-number", "300")
        page.fill("#overlap-number", "50")
        expect(page.locator("#chunk-sub")).to_contain_text("Chunk size 300", timeout=10000)
        n_small = int(page.locator("#chunk-total").inner_text())
        assert n_small > n_default, (n_small, n_default)

        # Invalid overlap -> inline validation, no request
        page.fill("#overlap-number", "400")
        expect(page.locator("#chunk-error")).to_contain_text("must be smaller than chunk size")
        page.fill("#overlap-number", "100")
        expect(page.locator("#chunk-sub")).to_contain_text("overlap 100", timeout=10000)

        # Search within chunks
        page.fill("#chunk-search", "refund")
        expect(page.locator("#search-count")).to_contain_text("of")
        assert page.locator(".chunk mark").count() >= 1
        page.fill("#chunk-search", "")

        # Reset to defaults
        page.click("#reset-chunking")
        expect(page.locator("#chunk-sub")).to_contain_text("Chunk size 1,000", timeout=10000)

        # Answerable question
        page.fill("#question", "How many days do customers have to cancel for a full refund?")
        page.keyboard.press("Enter")
        first = page.locator(".qa").first
        expect(first.locator(".qa-answer")).to_contain_text("45 days", timeout=20000)
        expect(first.locator(".cite").first).to_contain_text("p. 4")
        page.screenshot(path=SHOTS / "03-answer.png")

        # Click citation -> chunk expanded, quote highlighted
        first.locator(".cite").first.click()
        mark = page.locator("mark.cite-mark")
        expect(mark).to_be_visible()
        expect(mark).to_contain_text("45 days")
        assert "open" in mark.locator("xpath=ancestor::article").get_attribute("class")
        page.wait_for_timeout(600)
        page.screenshot(path=SHOTS / "04-citation-jump.png")

        # Unanswerable question -> exact error
        page.fill("#question", "What is the capital of France?")
        page.click("#ask-btn")
        expect(page.locator(".qa").first.locator(".qa-error")).to_have_text(ERR, timeout=20000)
        page.screenshot(path=SHOTS / "05-error-answer.png")

        # Expand / collapse all
        page.click("#expand-all")
        assert page.locator(".chunk.open").count() == page.locator(".chunk").count()
        page.click("#collapse-all")
        assert page.locator(".chunk.open").count() == 0

        # Mobile layout
        page.set_viewport_size({"width": 400, "height": 860})
        page.wait_for_timeout(300)
        page.screenshot(path=SHOTS / "06-mobile.png", full_page=True)
        browser.close()

    if errors:
        raise SystemExit("Browser errors: " + "; ".join(errors))
    print("E2E browser flow passed. Screenshots in", SHOTS)


if __name__ == "__main__":
    main()
