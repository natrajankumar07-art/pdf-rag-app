"""PDF validation and text extraction (PyMuPDF)."""
from __future__ import annotations

import re
from dataclasses import dataclass

import pymupdf

pymupdf.TOOLS.mupdf_display_errors(False)


class PDFError(Exception):
    """A user-facing problem with the uploaded file."""


@dataclass
class PageText:
    number: int  # 1-based page number
    text: str


@dataclass
class ExtractedPDF:
    pages: list[PageText]
    page_count: int
    empty_pages: list[int]  # pages with no extractable text (likely images/scans)

    @property
    def char_count(self) -> int:
        return sum(len(p.text) for p in self.pages)


_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t ]+")


def _clean_block(text: str) -> str:
    """Join the visual lines of one text block into a paragraph."""
    text = text.replace("\r", "")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # re-join words hyphenated at a line end
    text = text.replace("\n", " ")
    text = _SPACES.sub(" ", text)
    return text.strip()


def extract_pdf(data: bytes, max_pages: int) -> ExtractedPDF:
    """Validate ``data`` as a PDF and extract text page by page.

    Paragraph structure is kept as blank lines between text blocks so the chunker
    can prefer paragraph boundaries.
    """
    if not data:
        raise PDFError("The uploaded file is empty.")
    if not data.lstrip()[:5].startswith(b"%PDF-"):
        raise PDFError("This file is not a valid PDF (missing PDF header).")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupted / unreadable
        raise PDFError("The PDF could not be opened. It may be corrupted.") from exc

    try:
        if doc.needs_pass:
            raise PDFError("This PDF is password-protected. Please upload an unlocked copy.")
        if doc.page_count == 0:
            raise PDFError("The PDF has no readable pages. The file may be corrupted.")
        if doc.page_count > max_pages:
            raise PDFError(
                f"The PDF has {doc.page_count} pages; the limit is {max_pages}. "
                "Split the document or raise MAX_PAGES."
            )

        pages: list[PageText] = []
        empty: list[int] = []
        for index in range(doc.page_count):
            try:
                page = doc.load_page(index)
                blocks = page.get_text("blocks", sort=True)
            except Exception:
                blocks = []
            paragraphs = [
                _clean_block(b[4]) for b in blocks if len(b) > 6 and b[6] == 0  # type 0 = text block
            ]
            text = "\n\n".join(p for p in paragraphs if p)
            if not text.strip():
                empty.append(index + 1)
            pages.append(PageText(number=index + 1, text=text))

        page_count = doc.page_count
    finally:
        doc.close()

    total_alnum = sum(sum(ch.isalnum() for ch in p.text) for p in pages)
    if total_alnum < 20:
        raise PDFError(
            "No extractable text was found in this PDF. It is probably a scanned or image-only "
            "document. Run it through OCR first (for example, ocrmypdf) and upload the result."
        )
    return ExtractedPDF(pages=pages, page_count=page_count, empty_pages=empty)
