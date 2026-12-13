"""Retrieval, answer generation and grounding checks."""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .config import INSUFFICIENT_INFO_ERROR, Settings
from .embeddings import loose_tokens, tokenize
from .llm import SYSTEM_PROMPT, LLMError, build_user_prompt, parse_llm_json
from .chunking import pages_for_span
from .store import Document

log = logging.getLogger("rag.pipeline")

# Words that carry no meaning for "does the document answer this?" checks.
_QUESTION_FILLER = {
    "tell", "explain", "describe", "know", "mean", "doe", "did", "please", "give", "list",
    "say", "according", "document", "pdf", "file", "mention", "mentioned", "state", "stated",
    "write", "written", "text", "uploaded", "kind", "type", "like", "exactly", "briefly",
    "long", "happen", "work",
}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])|\n\s*\n")


@dataclass
class Citation:
    chunk_id: int
    pages: list[int]
    quote: str      # exact text taken from the chunk
    offset: int     # where the quote starts inside the chunk text
    score: float    # retrieval similarity of the chunk

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Answer:
    status: str  # "answered" | "insufficient"
    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    mode: str = ""
    reason: str = ""
    threshold: float = 0.0
    chunk_version: int = 0
    elapsed_ms: int = 0

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["citations"] = [c.to_dict() for c in self.citations]
        return d


# --- helpers -----------------------------------------------------------------
_QUOTE_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                              "–": "-", "—": "-", " ": " "})


def _norm_with_map(text: str) -> tuple[str, list[int]]:
    """Lower-case, unify quotes/dashes, collapse whitespace; keep an index map."""
    out: list[str] = []
    idx: list[int] = []
    prev_space = False
    for i, ch in enumerate(text.translate(_QUOTE_CHARS)):
        if ch.isspace():
            if prev_space or not out:
                continue
            out.append(" ")
            idx.append(i)
            prev_space = True
        else:
            out.append(ch.lower())
            idx.append(i)
            prev_space = False
    return "".join(out), idx


def locate_quote(quote: str, chunk_text: str) -> tuple[int, str] | None:
    """Find ``quote`` in ``chunk_text``. Returns (offset, exact text from chunk).

    Exact match after normalisation first; otherwise accept a near-verbatim match
    where at least 90% of the quote appears as one contiguous block. The returned
    text always comes from the chunk itself, never from the model.
    """
    q_norm, _ = _norm_with_map(quote.strip().strip('"').strip())
    q_norm = q_norm.strip(" .…")
    if len(q_norm) < 8:
        return None
    c_norm, c_map = _norm_with_map(chunk_text)
    pos = c_norm.find(q_norm)
    if pos >= 0:
        start, end = c_map[pos], c_map[pos + len(q_norm) - 1] + 1
        return start, chunk_text[start:end]
    m = SequenceMatcher(None, c_norm, q_norm, autojunk=False).find_longest_match(
        0, len(c_norm), 0, len(q_norm)
    )
    if m.size >= 0.9 * len(q_norm) and m.size >= 8:
        start, end = c_map[m.a], c_map[m.a + m.size - 1] + 1
        return start, chunk_text[start:end]
    return None


def query_keywords(question: str) -> set[str]:
    return {t for t in tokenize(question) if t not in _QUESTION_FILLER}


def _split_sentences(text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    start = 0
    for m in _SENTENCE_SPLIT.finditer(text):
        seg = text[start : m.end()].strip()
        if seg:
            out.append((text.find(seg, start), seg))
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append((text.find(tail, start), tail))
    return out


def _citation(doc_pages, chunk, offset: int, quote: str, score: float) -> Citation:
    """Page numbers are computed for the quote itself, not the whole chunk."""
    starts, numbers = doc_pages
    start = chunk.start + offset
    pages = pages_for_span(start, start + len(quote), starts, numbers) or chunk.pages
    return Citation(chunk.id, pages, quote, offset, round(score, 4))


# --- pipeline ----------------------------------------------------------------
def answer_question(doc: Document, question: str, settings: Settings, llm) -> Answer:
    t0 = time.perf_counter()
    with doc.lock:  # snapshot a consistent chunk set
        chunks = doc.chunks
        index = doc.index
        version = doc.version
    doc_pages = (doc.page_starts, doc.page_numbers)
    provider = doc.embedding_provider
    threshold = settings.threshold_for(provider)
    mode = f"llm:{llm.name}:{llm.model}" if llm else "extractive"

    def done(ans: Answer) -> Answer:
        ans.mode, ans.threshold, ans.chunk_version = mode, threshold, version
        ans.elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return ans

    hits = index.search(question, settings.top_k)
    retrieved = [
        {
            "chunk_id": chunks[h.index].id,
            "pages": chunks[h.index].pages,
            "score": round(h.score, 4),
            "passed": h.score >= threshold,
            "text": chunks[h.index].text,
        }
        for h in hits
    ]
    passed = [(chunks[h.index], h.score) for h in hits if h.score >= threshold]

    if not passed:
        best = hits[0].score if hits else 0.0
        return done(Answer(
            status="insufficient", answer=INSUFFICIENT_INFO_ERROR, retrieved=retrieved,
            reason=f"No chunk reached the similarity threshold (best {best:.3f} < {threshold:.2f}).",
        ))

    keywords = query_keywords(question)
    if not keywords:
        return done(Answer(
            status="insufficient", answer=INSUFFICIENT_INFO_ERROR, retrieved=retrieved,
            reason="The question has no searchable content words.",
        ))

    if llm is None:
        return done(_extractive_answer(passed, keywords, retrieved, question, doc_pages))
    return done(_llm_answer(question, passed, retrieved, llm, doc_pages))


def _llm_answer(question, passed, retrieved, llm, doc_pages) -> Answer:
    ctx = [{"id": c.id, "pages": c.pages, "text": c.text} for c, _ in passed]
    by_id = {c.id: (c, s) for c, s in passed}
    try:
        raw = llm.complete(SYSTEM_PROMPT, build_user_prompt(question, ctx))
        result = parse_llm_json(raw)
    except LLMError:
        raise
    except Exception as exc:  # network etc.
        raise LLMError(f"LLM request failed: {exc}") from exc

    if not result.answer or INSUFFICIENT_INFO_ERROR in result.answer or result.answer.upper().startswith("ERROR"):
        return Answer(status="insufficient", answer=INSUFFICIENT_INFO_ERROR, retrieved=retrieved,
                      reason="The model judged the retrieved chunks insufficient.")

    verified: list[Citation] = []
    dropped = 0
    seen: set[tuple[int, int]] = set()
    for cite in result.citations:
        if cite.chunk_id not in by_id:
            dropped += 1
            continue
        chunk, score = by_id[cite.chunk_id]
        found = locate_quote(cite.quote, chunk.text)
        if not found:
            dropped += 1
            continue
        offset, exact = found
        if (chunk.id, offset) in seen:
            continue
        seen.add((chunk.id, offset))
        verified.append(_citation(doc_pages, chunk, offset, exact, score))

    if not verified:
        return Answer(status="insufficient", answer=INSUFFICIENT_INFO_ERROR, retrieved=retrieved,
                      reason="The model's answer could not be verified against the document text, "
                             "so it was withheld.")
    reason = f"{dropped} unverifiable citation(s) removed." if dropped else ""
    return Answer(status="answered", answer=result.answer, citations=verified,
                  retrieved=retrieved, reason=reason)


def _extractive_answer(passed, keywords: set[str], retrieved, question: str, doc_pages) -> Answer:
    """No-LLM fallback: quote the document verbatim, under a strict sufficiency rule.

    Without a language model we cannot judge meaning, so the rule is conservative:
    EVERY key term of the question must occur in one retrieved chunk (otherwise the
    exact error is returned). The answer is then the one or two sentences from that
    chunk that cover the most key terms. False "insufficient" results are possible
    (synonyms are not understood); unsupported answers are not.
    """
    best = None
    best_missing: set[str] = set(keywords)
    for chunk, score in passed:
        chunk_toks = set(tokenize(chunk.text))
        missing = keywords - chunk_toks
        if not missing:
            best = (chunk, score)
            break  # passed is ordered by similarity
        if len(missing) < len(best_missing):
            best_missing = missing
    if best is None:
        return Answer(status="insufficient", answer=INSUFFICIENT_INFO_ERROR, retrieved=retrieved,
                      reason="The retrieved text does not mention all key terms of the question "
                             f"(missing: {', '.join(sorted(best_missing))}).")

    chunk, score = best
    q_loose = loose_tokens(question)
    scored = []
    for offset, sent in _split_sentences(chunk.text):
        # Skip headings and fragments: short, or a few words without end punctuation.
        if len(sent) < 25 or (len(sent.split()) < 8 and not re.search(r"[.!?][\"')\]]*$", sent)):
            continue
        cov = keywords & set(tokenize(sent))
        loose = q_loose & loose_tokens(sent)
        if cov:
            scored.append((len(cov), len(loose), offset, sent, cov, loose))
    if not scored:
        return Answer(status="insufficient", answer=INSUFFICIENT_INFO_ERROR, retrieved=retrieved,
                      reason="No complete sentence in the retrieved text addresses the question.")
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    top = scored[0]
    if top[0] / len(keywords) < 0.5:
        return Answer(status="insufficient", answer=INSUFFICIENT_INFO_ERROR, retrieved=retrieved,
                      reason="No sentence in the retrieved text covers enough of the question.")
    chosen = [top]
    # Add one more sentence if it covers key terms the first one missed, or if it
    # is a close neighbour that adds other question words (e.g. "take" in
    # "how long does the survey take?").
    top_end = top[2] + len(top[3])
    for cand in scored[1:]:
        near = abs(cand[2] - top_end) <= 300 or abs(top[2] - (cand[2] + len(cand[3]))) <= 300
        if (cand[4] - top[4]) or (near and cand[5] - top[5]):
            chosen.append(cand)
            break
    chosen.sort(key=lambda x: x[2])
    answer = " ".join(c[3] for c in chosen)
    cites = [_citation(doc_pages, chunk, c[2], c[3], score) for c in chosen]
    return Answer(status="answered", answer=answer, citations=cites, retrieved=retrieved,
                  reason="Extractive mode (no LLM key configured): the answer is quoted verbatim "
                         "from the document.")
