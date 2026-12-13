"""Page-aware sliding-window text splitter.

Strategy
--------
1. Concatenate all pages into one string, separated by a blank line, and remember
   the character offset where each page starts. Chunks may therefore span a page
   boundary (preserving continuity) while still knowing every page they touch.
2. Walk a window of ``chunk_size`` characters through the text. Before cutting,
   pull the end back to the best natural boundary inside the last half of the
   window, in priority order: paragraph break > sentence end > clause punctuation
   > any whitespace. Only if there is no whitespace at all (e.g. a giant URL) is a
   word cut mid-way.
3. The next window starts ``chunk_overlap`` characters before the previous end,
   moved forward to the start of a word so chunks never begin with half a word.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, asdict

from .pdf_extract import PageText

PAGE_SEPARATOR = "\n\n"

# Ordered from most to least preferred split point. Each pattern matches the
# separator; the cut happens right after it.
_BOUNDARIES = [
    re.compile(r"\n\s*\n"),                 # paragraph
    re.compile(r"[.!?][\"')\]]*\s"),        # sentence end
    re.compile(r"[;:,]\s"),                 # clause
    re.compile(r"\s"),                      # any whitespace
]
# A boundary immediately followed by the first character of a new sentence/paragraph.
_SENTENCE_START = re.compile(r"(?:\n\s*\n|[.!?][\"')\]]*\s+)(?=\S)")


@dataclass
class Chunk:
    id: int
    text: str
    start: int  # offset in the full document text (inclusive)
    end: int    # offset (exclusive)
    pages: list[int]
    char_count: int

    def to_dict(self) -> dict:
        return asdict(self)


def build_document_text(pages: list[PageText]) -> tuple[str, list[int], list[int]]:
    """Return full text, the start offset of each page, and the page numbers."""
    parts: list[str] = []
    starts: list[int] = []
    numbers: list[int] = []
    offset = 0
    for page in pages:
        if not page.text:
            continue
        if parts:
            parts.append(PAGE_SEPARATOR)
            offset += len(PAGE_SEPARATOR)
        starts.append(offset)
        numbers.append(page.number)
        parts.append(page.text)
        offset += len(page.text)
    return "".join(parts), starts, numbers


def _best_cut(text: str, lo: int, hi: int) -> int:
    """Best cut position in (lo, hi]; returns hi if nothing better is found."""
    window = text[lo:hi]
    for pattern in _BOUNDARIES:
        last = None
        for m in pattern.finditer(window):
            last = m
        if last is not None:
            return lo + last.end()
    return hi


def pages_for_span(start: int, end: int, page_starts: list[int], page_numbers: list[int]) -> list[int]:
    first = max(0, bisect.bisect_right(page_starts, start) - 1)
    last = max(0, bisect.bisect_right(page_starts, max(start, end - 1)) - 1)
    return page_numbers[first : last + 1]


def split_text(
    pages: list[PageText], chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    text, page_starts, page_numbers = build_document_text(pages)
    n = len(text)
    chunks: list[Chunk] = []
    pos = 0
    # Skip leading whitespace
    while pos < n and text[pos].isspace():
        pos += 1

    while pos < n:
        hard_end = min(pos + chunk_size, n)
        if hard_end < n:
            # Look for a boundary in the second half of the window so chunks
            # don't become tiny.
            end = _best_cut(text, pos + chunk_size // 2, hard_end)
        else:
            end = n

        # Trim whitespace at both edges, keeping offsets exact.
        s, e = pos, end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            chunk_text = text[s:e]
            chunks.append(
                Chunk(
                    id=len(chunks) + 1,
                    text=chunk_text,
                    start=s,
                    end=e,
                    pages=pages_for_span(s, e, page_starts, page_numbers),
                    char_count=len(chunk_text),
                )
            )

        if end >= n:
            break

        # Next start: step back by the overlap, then forward to a clean start.
        # Prefer a sentence/paragraph start if one sits in the first half of the
        # overlap region (so at least half the overlap is kept); otherwise the
        # next word start. The overlap is therefore a maximum, never exceeded.
        next_pos = max(end - chunk_overlap, pos + 1)
        if chunk_overlap > 0 and next_pos < end:
            lo = max(pos, next_pos - 2)  # catch a boundary that ends exactly at next_pos
            region_end = min(end, next_pos + max(1, chunk_overlap // 2))
            sentence = _SENTENCE_START.search(text, lo, region_end)
            if sentence:
                next_pos = max(next_pos, sentence.end())
            elif not text[next_pos - 1].isspace() and not text[next_pos].isspace():
                # Inside a word: move to the start of the next word.
                ws = re.search(r"\s", text[next_pos:end])
                next_pos = next_pos + ws.start() if ws else end
        while next_pos < n and text[next_pos].isspace():
            next_pos += 1
        pos = max(next_pos, pos + 1)

    return chunks
