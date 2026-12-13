"""Retrieval, answer generation and grounding checks."""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .config import INSUFFICIENT_INFO_ERROR, Settings
from .lexical import Query, matched, parse_query, terms
from .llm import SYSTEM_PROMPT, LLMError, build_user_prompt, parse_llm_json
from .chunking import pages_for_span
from .store import Document

log = logging.getLogger("rag.pipeline")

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
    lex_threshold = settings.lexical_threshold()
    mode = f"llm:{llm.name}:{llm.model}" if llm else "extractive"

    def done(ans: Answer) -> Answer:
        ans.mode, ans.threshold, ans.chunk_version = mode, threshold, version
        ans.elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return ans

    hits = index.search(question, settings.top_k)

    def ok(h) -> bool:  # dense providers: either signal may admit a chunk
        return h.score >= threshold or (index.dense and h.lexical >= lex_threshold)

    retrieved = [
        {
            "chunk_id": chunks[h.index].id,
            "pages": chunks[h.index].pages,
            "score": round(h.score, 4),
            "lexical": round(h.lexical, 4),
            "passed": ok(h),
            "text": chunks[h.index].text,
        }
        for h in hits
    ]
    passed = [(chunks[h.index], h.score) for h in hits if ok(h)]

    if not passed:
        best = hits[0].score if hits else 0.0
        return done(Answer(
            status="insufficient", answer=INSUFFICIENT_INFO_ERROR, retrieved=retrieved,
            reason=f"No chunk reached the relevance threshold (best {best:.3f} < {threshold:.2f}).",
        ))

    query = parse_query(question)
    if not query.concepts:
        return done(Answer(
            status="insufficient", answer=INSUFFICIENT_INFO_ERROR, retrieved=retrieved,
            reason="The question has no searchable content words.",
        ))

    if llm is None:
        ans = _extractive_answer(passed, query, index.lexical, retrieved, doc_pages, chunks)
        if ans.status != "answered" and query.parts:
            ans = _answer_parts(passed, query, index.lexical, retrieved, doc_pages, chunks, ans)
        return done(ans)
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


_BULLET = re.compile(r"(?:^|(?<=\s))[\u2022\u25aa\u25e6\u25cf\u2023\u25a0\u2043\u27a2\uf0b7]\s*")
_END_PUNCT = re.compile(r"[.!?;:][\"')\]]*$")
_LABEL_LINE = re.compile(r"^[^:]{2,40}:\s+\S")  # "Programming languages: Python, SQL"
MAX_SECTION_UNITS = 6
MAX_BLOCKS = 3
MAX_UNITS = 8


@dataclass
class _Unit:
    offset: int
    text: str
    heading: bool
    terms: set


def _units(text: str) -> list[_Unit]:
    """Split a chunk into answerable units: sentences, bullet items and short lines.

    Resumes and slide-like PDFs rarely use full sentences, so bullets and lines
    without end punctuation are kept. A short line that is not a bullet, a
    "Label: value" line or a sentence is marked as a heading.
    """
    out: list[_Unit] = []
    for para in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]*)*", text):
        p_start, p_text = para.start(), para.group()
        # (offset in paragraph, piece, is_bullet): text before the first bullet
        # marker is not a bullet; each marker starts a bullet piece.
        marks = list(_BULLET.finditer(p_text))
        bounds = [(0, False)] + [(m.end(), True) for m in marks]
        ends = [m.start() for m in marks] + [len(p_text)]
        for (off, is_bullet), stop in zip(bounds, ends):
            piece = p_text[off:stop]
            for s_off, sent in _split_sentences(piece):
                sent = sent.strip()
                if len(sent) < 3:
                    continue
                heading = (not is_bullet and len(sent.split()) <= 14 and not _END_PUNCT.search(sent)
                           and not _LABEL_LINE.match(sent))
                abs_off = text.find(sent, p_start + off + s_off)
                if abs_off >= 0:
                    out.append(_Unit(abs_off, sent, heading, set(terms(sent))))
    return out


@dataclass
class _Block:
    chunk: object
    score: float
    rank: int
    units: list
    covered: set          # indexes of required concepts covered by the block
    lead_cover: int       # required concepts covered by the first unit
    soft: int             # soft concepts covered
    section: bool = False  # a heading followed by its content


def _following_units(chunk, all_chunks, after: int):
    """Units of the chunks after ``chunk`` that start at or beyond document offset
    ``after`` (chunks overlap, so earlier text would repeat). Yields (chunk, unit)."""
    by_id = {c.id: c for c in all_chunks}
    nxt = by_id.get(chunk.id + 1)
    while nxt is not None:
        for u in _units(nxt.text):
            if nxt.start + u.offset >= after:
                yield nxt, u
        nxt = by_id.get(nxt.id + 1)


def _blocks_for_chunk(chunk, score, rank, query: Query, required, all_chunks) -> list[_Block]:
    units = _units(chunk.text)
    blocks = []
    soft = [c for c in query.concepts if c.soft]
    for i, u in enumerate(units):
        lead = {k for k, c in enumerate(required) if matched(c, u.terms)}
        if not lead:
            continue
        members = [(chunk, u)]
        body = 0
        if u.heading:  # a matching heading answers with its section
            # The section may run past the end of this chunk (small chunk sizes):
            # continue in the following chunks, skipping their overlap.
            last = units[-1]
            rest = [(chunk, x) for x in units[i + 1:]]
            rest += _following_units(chunk, all_chunks, chunk.start + last.offset + len(last.text))
            for owner, nxt in rest:
                if len(members) >= MAX_SECTION_UNITS or (nxt.heading and body):
                    break
                members.append((owner, nxt))
                body += not nxt.heading
            if len(members) == 1:
                continue  # a bare heading with nothing under it is not an answer
        all_terms = set().union(*(m.terms for _, m in members))
        covered = {k for k, c in enumerate(required) if matched(c, all_terms)}
        blocks.append(_Block(chunk, score, rank, members, covered, len(lead),
                             sum(matched(c, all_terms) for c in soft), section=body > 0))
    return blocks


def _answer_parts(passed, query: Query, lexical, retrieved, doc_pages, all_chunks, whole: Answer) -> Answer:
    """ "Responsibilities and achievements": when no passage answers both topics at
    once, answer each topic on its own. Every topic must be supported by the
    document; otherwise the exact error is returned, naming the unanswered part."""
    texts, cites, seen = [], [], set()
    for part in query.parts:
        ans = _extractive_answer(passed, part, lexical, retrieved, doc_pages, all_chunks)
        if ans.status != "answered":
            ans.reason = f"Part of the question is not answered (\u201c{part.text.strip(' ?.')}\u201d): {ans.reason}"
            return ans
        texts.extend(line for line in ans.answer.split("\n") if line not in texts)
        for c in ans.citations:
            if (c.chunk_id, c.offset) not in seen:
                seen.add((c.chunk_id, c.offset))
                cites.append(c)
    return Answer(status="answered", answer="\n".join(texts), citations=cites, retrieved=whole.retrieved,
                  reason=f"Extractive mode (no LLM key configured): the question's {len(query.parts)} topics "
                         "were answered separately, quoted verbatim from the document.")


def _extractive_answer(passed, query: Query, lexical, retrieved, doc_pages, all_chunks) -> Answer:
    """No-LLM fallback: answer with verbatim passages, under a strict sufficiency rule.

    1. Every required concept of the question (content words, with stems and
       synonyms; question meta-words such as "candidate" are not required) must
       occur somewhere in the document. Otherwise the exact error is returned.
    2. The answer is built from units (sentences, bullets, lines) of the retrieved
       chunks. A unit that matches a heading brings its section along, so
       "Tell me about Schneider Electric" returns that job and its bullet points.
    3. The chosen units together must cover every required concept. Up to three
       blocks that each cover the whole question are returned, so list-like
       questions ("What dashboards did he build?") get every matching item.
    False "insufficient" results are possible (meaning is not understood beyond
    the synonym list); unsupported answers are not.
    """
    required = query.required
    absent = [c.word for c in required if not lexical.in_document(c)]
    if absent:
        return Answer(status="insufficient", answer=INSUFFICIENT_INFO_ERROR, retrieved=retrieved,
                      reason="The document never mentions: " + ", ".join(absent) + ".")

    blocks: list[_Block] = []
    for rank, (chunk, score) in enumerate(passed):
        blocks.extend(_blocks_for_chunk(chunk, score, rank, query, required, all_chunks))
    if not blocks:
        return Answer(status="insufficient", answer=INSUFFICIENT_INFO_ERROR, retrieved=retrieved,
                      reason="No passage in the retrieved text addresses the question.")

    need = set(range(len(required)))

    def key(b: _Block):
        # A heading that names the topic ("Schneider Electric | Senior Data Engineer")
        # beats a passing mention of it elsewhere.
        return (-len(b.covered), -b.lead_cover, not b.section, -b.soft, b.rank, b.units[0][1].offset)

    full = sorted((b for b in blocks if b.covered == need), key=key)
    if full:
        chosen = [full[0]]
        # Extra passages only when they answer the whole question on their own first
        # line (another dashboard, another mention of the company). A section that
        # covers the question only together with its body is context, not an answer:
        # it would bury a precise sentence under the rest of the section.
        for b in full[1:]:
            if len(chosen) >= MAX_BLOCKS:
                break
            if b.lead_cover == len(required):
                chosen.append(b)
    else:
        # Combine passages from one chunk to cover the question (e.g. a sentence
        # naming the product and the next one giving the figure).
        chosen = []
        for rank in sorted({b.rank for b in blocks}):
            group = sorted((b for b in blocks if b.rank == rank), key=key)
            pick, got = [], set()
            for b in group:
                if b.covered - got:
                    pick.append(b)
                    got |= b.covered
                if got == need or len(pick) >= MAX_BLOCKS:
                    break
            if got == need:
                chosen = pick
                break
        if not chosen:
            best = max(blocks, key=lambda b: len(b.covered))
            missing = [required[k].word for k in sorted(need - best.covered)]
            return Answer(status="insufficient", answer=INSUFFICIENT_INFO_ERROR, retrieved=retrieved,
                          reason="The retrieved text does not cover every key term of the question "
                                 f"(missing: {', '.join(missing)}).")

    # Collect units, drop repeats (chunks overlap), keep document order per block.
    seen: set[str] = set()
    parts: list[tuple[object, float, _Unit]] = []
    for b in chosen:
        for owner, u in b.units:
            norm = " ".join(u.text.split()).lower()
            if norm in seen or len(parts) >= MAX_UNITS:
                continue
            seen.add(norm)
            parts.append((owner, b.score, u))
    # A section that continued into a chunk that was not retrieved: list that chunk
    # as used context so every citation points at a chunk shown as used.
    used = {r["chunk_id"] for r in retrieved if r["passed"]}
    for owner, _, _ in parts:
        if owner.id not in used:
            used.add(owner.id)
            retrieved.append({"chunk_id": owner.id, "pages": owner.pages, "score": 0.0, "lexical": 0.0,
                              "passed": True, "context": True, "text": owner.text})
    answer = "\n".join(u.text for _, _, u in parts)
    cites = [_citation(doc_pages, chunk, u.offset, u.text, score) for chunk, score, u in parts]
    return Answer(status="answered", answer=answer, citations=cites, retrieved=retrieved,
                  reason="Extractive mode (no LLM key configured): the answer is quoted verbatim "
                         "from the document.")
