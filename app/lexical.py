"""Lexical retrieval: concept coverage with query expansion, plus BM25 for ranking.

Why not raw TF-IDF cosine? Its value shrinks as a chunk gets longer (more distinct
terms in the chunk vector), so the same relevant chunk scores 0.25 at 300 characters
and 0.06 at 2,000. No fixed threshold can separate relevant from irrelevant chunks.

Instead the score of a chunk is the IDF-weighted share of the question's *concepts*
that the chunk contains, in [0, 1], independent of chunk length:

* a concept is one content word of the question plus its variants: a light stem
  (``managed``/``manage``) and a small synonym group (``study`` -> ``education``,
  ``degree``, ``university``...);
* question meta-words (``candidate``, ``he``, ``experience``, ``company``...) say what
  kind of answer is wanted, not what it is about, so they are *soft*: they count for
  ranking at a low weight but are never required;
* a concept that appears nowhere in the document gets the highest weight, so an
  off-topic question scores low.

BM25 over the same variants breaks ties between chunks with equal coverage.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

_TOKEN = re.compile(r"[a-z0-9]+")

# Function words. Deliberately smaller than scikit-learn's list, which also drops
# content words such as "system", "bill", "found", "fire", "part" and "top".
STOP = set("""
a about above across after afterwards again against all almost alone along already also although
always am among amongst an and another any anyhow anyone anything anyway anywhere are around as at
be became because become becomes been before beforehand behind being below beside besides between
beyond both but by can cannot could did do does doing done down during each eg either else elsewhere
enough etc even ever every everyone everything everywhere except few for former formerly from further
had has have having hence here hereafter hereby herein hereupon hers herself himself how however i ie
if in indeed into is it its itself just last latter latterly least less may me meanwhile might mine
more moreover most mostly must my myself namely neither never nevertheless next no nobody none noone
nor not nothing now nowhere of off often on once one only onto or other others otherwise our ours
ourselves out over own per perhaps please rather same seem seemed seeming seems several should since
so some somehow someone something sometime sometimes somewhere still such than that the their theirs
them themselves then thence there thereafter thereby therefore therein thereupon these they this those
though through throughout thru thus to together too toward towards under until up upon us very via was
we well were what whatever when whence whenever where whereafter whereas whereby wherein whereupon
wherever whether which while whither who whoever whole whom whose why will with within without would
yet you your yours yourself yourselves he she him his her hers they them their get gets got getting go goes going gone want wants let
""".split())

# Words that only frame the question ("tell me about...", "according to the document").
FILLER = set("""
tell explain describe know knows mean please give list say according document pdf file mention
mentioned state stated write written text uploaded kind type like exactly briefly happen summary
summarise summarize overview detail details information info anything
share show outline highlight elaborate discuss provide walk
""".split())

# Qualifiers ("key responsibilities", "main projects"): soft, and never required on
# their own, since the document rarely repeats them.
QUALIFIER = set("""
key main major important notable primary overall top biggest significant
""".split())

# Meta-words: they describe the answer type or the person, not the topic. Soft.
SOFT = set("""
candidate applicant person cv resume profile author
experience experienced background knowledge familiar skill skills expertise use used using
have has hold holds held company employer organisation organization firm role position title
work worked working works do did done big large many much size number long make makes made
""".split())

# Query expansion: each line is one group of interchangeable words. Kept small and
# general (CVs, reports, handbooks); extend it for your own domain if needed.
SYNONYM_GROUPS = [
    "role title position job designation",
    "current currently present now today ongoing",
    "study studied education degree university college school institute graduate graduated",
    "qualification qualified degree certification certificate certified diploma education",
    "conference speaker speak spoke spoken talk keynote summit meetup presentation",
    "award achieve achieved achievement accomplishment honour honor recognition prize received ranked won winner",
    "skill expertise proficient proficiency competency technical technology technologies tool stack strength",
    # A CV lists responsibilities as bullets under "Experience" and rarely uses the word.
    "responsibility responsibilities responsible duty duties experience",
    "career experience employment",
    "language languages programming coding",
    "build built create created develop developed design designed make made implement implemented",
    "manage managed management lead led mentor mentored supervise supervised head headed oversee oversaw",
    "reduce reduced cut cutting lower lowered decrease decreased",
    "faster speed quicker runtime cut cutting accelerate accelerated improve improved",
    "increase increased raise raised grow grew boost boosted improve improved",
    "job run runtime task workload",
    "company employer organisation organization firm corporation",
    "project projects portfolio",
    "outage outages downtime",
    "customer client",
    "salary compensation pay remuneration",
    "phd doctorate",
    "founded established started",
    "ceo chief executive",
]


def stem(tok: str) -> str:
    """Small suffix stemmer: plural, -ing, -ed, -ation and a final -e.

    It only has to map the forms of one word to the same key (``manage``,
    ``managed``, ``managing`` -> ``manag``); the keys do not need to be words.
    """
    if len(tok) <= 3 or tok.isdigit():
        return tok
    if tok.endswith(("ies", "ied")) and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("sses"):
        tok = tok[:-2]
    elif tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        tok = tok[:-1]
    for suf in ("ing", "ed"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            tok = tok[: -len(suf)]
            if len(tok) >= 3 and tok[-1] == tok[-2] and tok[-1] not in "lsz":
                tok = tok[:-1]  # planned -> plan, cutting -> cut
            break
    if tok.endswith("ation") and len(tok) > 7:
        tok = tok[:-5] + "at"  # migration -> migrat (= migrate)
    if tok.endswith("e") and len(tok) > 4:
        tok = tok[:-1]  # manage -> manag (= managed)
    return tok


def words(text: str) -> list[str]:
    """Lower-cased word tokens (no stemming, no stop-word removal)."""
    return _TOKEN.findall(text.lower())


def terms(text: str) -> list[str]:
    """Stemmed content terms of a passage."""
    return [stem(w) for w in words(text) if w not in STOP and (len(w) > 1 or w.isdigit())]


_SYNONYMS: dict[str, set[str]] = {}
for _line in SYNONYM_GROUPS:
    _group = {stem(w) for w in _line.split()}
    for _s in _group:
        _SYNONYMS.setdefault(_s, set()).update(_group)
_SOFT_STEMS = {stem(w) for w in SOFT}
_FILLER_STEMS = {stem(w) for w in FILLER}


@dataclass
class Concept:
    word: str              # as written in the question
    variants: frozenset    # stems that satisfy it
    soft: bool = False
    qualifier: bool = False


@dataclass
class Query:
    text: str
    concepts: list[Concept] = field(default_factory=list)
    # "responsibilities and achievements": one sub-query per coordinated topic.
    # Empty for a single-topic question.
    parts: list["Query"] = field(default_factory=list)

    @property
    def required(self) -> list[Concept]:
        """Concepts that must be answered. If a question only has meta-words
        ("What are his skills?"), those become required; qualifiers ("key") only
        when nothing else is left."""
        hard = [c for c in self.concepts if not c.soft]
        return hard or [c for c in self.concepts if not c.qualifier] or list(self.concepts)


_COORDINATION = re.compile(r"\b(?:and|as well as|plus|along with)\b|[,;&/]", re.I)


def parse_query(question: str) -> Query:
    q = _parse_one(question)
    parts = [p for p in (_parse_one(t) for t in _COORDINATION.split(question)) if p.concepts]
    if len(parts) >= 2:
        q.parts = parts
    return q


def _parse_one(question: str) -> Query:
    q = Query(question)
    seen: set[str] = set()
    for w in words(question):
        if w in STOP or (len(w) == 1 and not w.isdigit()):
            continue
        s = stem(w)
        if s in _FILLER_STEMS or w in FILLER or s in seen:
            continue
        seen.add(s)
        variants = frozenset({s} | _SYNONYMS.get(s, set()))
        qualifier = w in QUALIFIER
        q.concepts.append(Concept(w, variants, soft=(qualifier or s in _SOFT_STEMS or w in SOFT),
                                  qualifier=qualifier))
    return q


SOFT_WEIGHT = 0.3


class LexicalIndex:
    """Per-document lexical index over a list of chunk texts."""

    def __init__(self, texts: list[str]) -> None:
        self.size = len(texts)
        self._tf = [Counter(terms(t)) for t in texts]
        self._len = [sum(c.values()) for c in self._tf]
        self._avg = (sum(self._len) / self.size) if self.size else 0.0
        self._df: Counter = Counter()
        for c in self._tf:
            self._df.update(c.keys())
        self.vocabulary = set(self._df)

    def _idf(self, df: int) -> float:
        return math.log(1 + (self.size + 1) / (df + 0.5))

    def concept_df(self, concept: Concept) -> int:
        return sum(1 for tf in self._tf if any(v in tf for v in concept.variants))

    def in_document(self, concept: Concept) -> bool:
        return any(v in self.vocabulary for v in concept.variants)

    def scores(self, query: Query) -> tuple[list[float], list[float]]:
        """Return (coverage in [0, 1], BM25) for every chunk.

        Coverage counts only the required concepts: a meta-word the document never
        uses ("candidate") must not make a relevant chunk look irrelevant. Soft
        concepts still add to BM25, which orders chunks with equal coverage.
        """
        if not self.size or not query.concepts:
            return [0.0] * self.size, [0.0] * self.size
        if query.parts:
            # A chunk that fully answers one topic of "X and Y" is relevant even
            # though it says nothing about the other topic.
            cov, bm25 = self.scores(Query(query.text, query.concepts))
            for part in query.parts:
                p_cov, p_bm = self.scores(part)
                cov = [max(a, b) for a, b in zip(cov, p_cov)]
                bm25 = [max(a, b) for a, b in zip(bm25, p_bm)]
            return cov, bm25
        required = {id(c) for c in query.required}
        idf = {id(c): self._idf(self.concept_df(c)) for c in query.concepts}  # absent -> highest
        total = sum(idf[r] for r in required)
        cov, bm25 = [], []
        k1, b = 1.2, 0.75
        for tf, length in zip(self._tf, self._len):
            got = 0.0
            score = 0.0
            for c in query.concepts:
                f = sum(tf.get(v, 0) for v in c.variants)
                if f:
                    w = idf[id(c)]
                    if id(c) in required:
                        got += w
                    else:
                        w *= SOFT_WEIGHT
                    norm = k1 * (1 - b + b * length / self._avg) if self._avg else k1
                    score += w * f * (k1 + 1) / (f + norm)
            cov.append(got / total if total else 0.0)
            bm25.append(score)
        return cov, bm25


def matched(concept: Concept, text_terms: set[str]) -> bool:
    return not concept.variants.isdisjoint(text_terms)
