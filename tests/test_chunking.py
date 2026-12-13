"""Property tests for the splitter: invariants hold across random inputs and settings."""
import random
import re

import pytest

from app.chunking import build_document_text, split_text
from app.pdf_extract import PageText

WORDS = ("solar panel warranty refund deposit installation inverter battery permit utility "
         "customer contract survey engineer roof crew support email phone schedule").split()


def _random_pages(rng: random.Random, n_pages: int) -> list[PageText]:
    pages = []
    for p in range(n_pages):
        paras = []
        for _ in range(rng.randint(1, 4)):
            sents = []
            for _ in range(rng.randint(1, 6)):
                words = [rng.choice(WORDS) for _ in range(rng.randint(3, 25))]
                if rng.random() < 0.05:
                    words.append("x" * rng.randint(50, 400))  # pathological long "word"
                sents.append(" ".join(words).capitalize() + rng.choice([".", ".", "?", "!"]))
            paras.append(" ".join(sents))
        text = "\n\n".join(paras) if rng.random() > 0.1 else ""  # some empty pages
        pages.append(PageText(number=p + 1, text=text))
    return pages


@pytest.mark.parametrize("seed", range(40))
def test_splitter_invariants(seed):
    rng = random.Random(seed)
    pages = _random_pages(rng, rng.randint(1, 6))
    size = rng.choice([100, 150, 300, 777, 1000, 2500, 5000])
    overlap = rng.choice([0, 10, 50, 200, 1000, size - 1])
    overlap = min(overlap, size - 1)
    text, starts, numbers = build_document_text(pages)
    chunks = split_text(pages, size, overlap)
    if not text.strip():
        assert chunks == []
        return
    assert chunks
    for c in chunks:
        assert 0 < len(c.text) <= size
        assert text[c.start:c.end] == c.text
        assert c.pages and c.pages == sorted(set(c.pages))
        # Chunks start at a word boundary (never in the middle of a word),
        # unless the previous cut had to split an over-long word.
        if c.start > 0 and not text[c.start - 1].isspace():
            prev = next(p for p in chunks if p.id == c.id - 1)
            assert prev.end >= c.start and re.search(r"\S{%d,}" % (size // 2), text[prev.start:prev.end + 1])
    for a, b in zip(chunks, chunks[1:]):
        assert b.start > a.start
        assert a.end - b.start <= overlap  # overlap never exceeds the setting
    # Every word of the document is in at least one chunk.
    covered = bytearray(len(text))
    for c in chunks:
        covered[c.start:c.end] = b"\x01" * (c.end - c.start)
    assert all(covered[i] or text[i].isspace() for i in range(len(text)))


def test_page_references_cross_boundary():
    pages = [PageText(1, "Alpha " * 30), PageText(2, ""), PageText(3, "Beta " * 30)]
    chunks = split_text(pages, 1000, 0)
    assert len(chunks) == 1 and chunks[0].pages == [1, 3]  # page 2 is empty and never referenced
    small = split_text(pages, 150, 40)
    assert {p for c in small for p in c.pages} == {1, 3}
    assert any(c.pages == [1] for c in small) and any(c.pages == [3] for c in small)


def test_rejects_bad_overlap():
    with pytest.raises(ValueError):
        split_text([PageText(1, "hello world")], 100, 100)
