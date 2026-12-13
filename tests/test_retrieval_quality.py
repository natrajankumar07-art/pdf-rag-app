"""Retrieval quality: calibrated scores, query expansion and useful extractive answers.

Regression for: relevant CV chunks scoring 0.058 / 0.065 under a 0.10 TF-IDF threshold,
so "Tell me about Schneider Electric" was rejected. Runs offline (TF-IDF provider,
no LLM key) like the rest of the suite.
"""
import json

import numpy as np
import pytest

from app.config import INSUFFICIENT_INFO_ERROR as ERR
from app.embeddings import _CachedDenseEmbedder, _normalise
from app.lexical import LexicalIndex, parse_query, stem
from app.main import app
from app.vector_store import VectorIndex
from tests.conftest import upload
from tests.retrieval_cases import (
    CV_ANSWERABLE, CV_UNANSWERABLE, HANDBOOK_ANSWERABLE, HANDBOOK_UNANSWERABLE,
)

SIZES = [(300, 75), (1000, 200), (2000, 200)]


@pytest.fixture(params=SIZES, ids=lambda s: f"chunk{s[0]}")
def cv(client, request):
    size, overlap = request.param
    r = upload(client, "cv.pdf", size=size, overlap=overlap)
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(params=SIZES, ids=lambda s: f"chunk{s[0]}")
def handbook_sized(client, request):
    size, overlap = request.param
    return upload(client, size=size, overlap=overlap).json()


def ask(client, doc, q):
    r = client.post(f"/api/documents/{doc['document']['id']}/ask", json={"question": q})
    assert r.status_code == 200, r.text
    return r.json()


def assert_grounded(res, doc):
    """Every citation is verbatim chunk text, inside the answer, from a used chunk."""
    chunks = {c["id"]: c["text"] for c in doc["chunks"]}
    used = {r["chunk_id"] for r in res["retrieved"] if r["passed"]}
    assert res["citations"]
    for c in res["citations"]:
        assert c["chunk_id"] in used
        assert chunks[c["chunk_id"]][c["offset"]:c["offset"] + len(c["quote"])] == c["quote"]
        assert c["quote"] in res["answer"]
        assert c["pages"]


# ---------- CV: companies, experience, projects, achievements, skills, rewording ----------
@pytest.mark.parametrize("question,expect", CV_ANSWERABLE, ids=[q for q, _ in CV_ANSWERABLE])
def test_cv_answerable(client, cv, question, expect):
    res = ask(client, cv, question)
    assert res["status"] == "answered", res["reason"]
    for e in expect:
        assert e in res["answer"], (e, res["answer"])
    assert_grounded(res, cv)


@pytest.mark.parametrize("question", CV_UNANSWERABLE)
def test_cv_unanswerable_returns_exact_error(client, cv, question):
    res = ask(client, cv, question)
    assert res["status"] == "insufficient", res["answer"]
    assert res["answer"] == ERR and res["citations"] == []


@pytest.mark.parametrize("question,expect", HANDBOOK_ANSWERABLE, ids=[q for q, _ in HANDBOOK_ANSWERABLE])
def test_handbook_answerable(client, handbook_sized, question, expect):
    res = ask(client, handbook_sized, question)
    assert res["status"] == "answered", res["reason"]
    assert all(e in res["answer"] for e in expect)
    assert_grounded(res, handbook_sized)


@pytest.mark.parametrize("question", HANDBOOK_UNANSWERABLE)
def test_handbook_unanswerable(client, handbook_sized, question):
    res = ask(client, handbook_sized, question)
    assert res["answer"] == ERR and res["citations"] == []


def test_company_question_returns_the_whole_role(client):
    doc = upload(client, "cv.pdf").json()
    res = ask(client, doc, "Tell me about Schneider Electric")
    lines = res["answer"].split("\n")
    assert lines[0].startswith("Schneider Electric | Senior Data Engineer")  # the job, not the award line first
    for fact in ("EcoStruxure", "switchgear", "Kafka"):
        assert fact in res["answer"]
    assert "Innovation Award" in res["answer"]  # other passages naming the company are included too
    assert "Siemens" not in res["answer"]       # the section stops at the next role


# ---------- score calibration ----------
@pytest.mark.parametrize("size,overlap", SIZES)
def test_scores_do_not_shrink_with_chunk_size(client, size, overlap):
    """The old TF-IDF cosine fell from 0.25 to 0.06 as chunks grew. Coverage does not."""
    doc = upload(client, "cv.pdf", size=size, overlap=overlap).json()
    res = ask(client, doc, "Tell me about Schneider Electric")
    top = res["retrieved"][0]
    assert top["score"] == 1.0 and top["passed"]
    assert "Schneider Electric" in top["text"]
    assert res["threshold"] == 0.5


def test_offtopic_question_scores_zero(client):
    doc = upload(client, "cv.pdf").json()
    res = ask(client, doc, "Did the candidate work at Google?")
    assert all(r["score"] == 0.0 and not r["passed"] for r in res["retrieved"])


def test_reason_names_terms_the_document_never_mentions(client):
    doc = upload(client, "cv.pdf").json()
    res = ask(client, doc, "What was Schneider Electric's revenue in 2022?")
    assert res["answer"] == ERR and "revenue" in res["reason"]


# ---------- stemming and query expansion ----------
def test_stemmer_maps_word_forms_together():
    for a, b in [("managed", "manage"), ("cutting", "cut"), ("studies", "study"), ("reduced", "reduce"),
                 ("outages", "outage"), ("migration", "migrate"), ("analysed", "analyse"), ("planned", "plan")]:
        assert stem(a) == stem(b), (a, b)


def test_meta_words_are_soft_and_synonyms_expand():
    q = parse_query("Which company does the candidate currently work for?")
    assert [c.word for c in q.required] == ["currently"]
    assert stem("present") in q.required[0].variants
    q = parse_query("What are his skills?")  # only meta-words: they become required
    assert [c.word for c in q.required] == ["skills"]


def test_coverage_counts_synonyms_and_ignores_absent_meta_words():
    idx = LexicalIndex(["Education: M.Tech, Indian Institute of Technology Madras", "Kafka and Spark"])
    cov, _ = idx.scores(parse_query("Where did the candidate study?"))
    assert cov == [1.0, 0.0]


# ---------- dense providers: lexical matches rescue exact names ----------
class BlindDense(_CachedDenseEmbedder):
    """A dense model that has never heard of the company names (all names look alike)."""
    name = "fake-dense"
    model = "blind"

    def _embed_passages(self, texts):
        return _normalise(np.vstack([[1.0, 0.0] if "pipeline" in t else [0.0, 1.0] for t in texts]))

    def embed_query(self, text):
        return np.array([1.0, 0.0], dtype=np.float32)


def test_hybrid_search_finds_names_the_embedding_misses():
    texts = ["Built a data pipeline in Spark", "Schneider Electric | Senior Data Engineer", "Hobbies: chess"]
    idx = VectorIndex(BlindDense(), texts)
    hits = idx.search("Tell me about Schneider Electric", top_k=3)
    by_index = {h.index: h for h in hits}
    assert by_index[1].lexical == 1.0 and by_index[1].score == 0.0  # dense alone would drop it
    assert hits[0].index in (0, 1)


def test_hybrid_gate_admits_full_lexical_match(client):
    from app.main import store

    doc = upload(client, "cv.pdf").json()
    stored = store.get(doc["document"]["id"])
    stored.embedder = BlindDense()
    stored.rechunk(1000, 200)
    res = ask(client, {"document": doc["document"], "chunks": stored.chunk_payload()["chunks"]},
              "Tell me about Schneider Electric")
    assert res["status"] == "answered" and "EcoStruxure" in res["answer"]
    assert any(r["passed"] and r["score"] < res["threshold"] and r["lexical"] == 1.0 for r in res["retrieved"])


# ---------- optional LLM: natural-language answers, still verified ----------
class FakeLLM:
    name, model = "fake", "fake-1"

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.reply(user)


def test_llm_mode_gets_relevant_cv_chunks_and_answer_is_verified(client):
    doc = upload(client, "cv.pdf").json()
    quote = "Built a predictive maintenance model for medium-voltage switchgear"

    def reply(user):
        assert "Schneider Electric | Senior Data Engineer" in user
        cid = next(c["id"] for c in doc["chunks"] if quote in c["text"])
        return json.dumps({
            "answer": "At Schneider Electric he is a Senior Data Engineer. He moved the EcoStruxure "
                      "analytics pipeline to Azure Databricks and built a predictive maintenance model "
                      "for switchgear.",
            "citations": [{"chunk_id": cid, "quote": quote},
                          {"chunk_id": cid, "quote": "this sentence is not in the CV at all"}],
        })

    fake = FakeLLM(reply)
    app.state.llm = fake
    res = ask(client, doc, "Tell me about Schneider Electric")
    assert res["status"] == "answered" and res["mode"] == "llm:fake:fake-1"
    assert len(fake.calls) == 1
    assert [c["quote"] for c in res["citations"]] == [quote]  # invented quote dropped
    assert "1 unverifiable citation" in res["reason"]


def test_llm_not_called_for_offtopic_question(client):
    doc = upload(client, "cv.pdf").json()
    fake = FakeLLM(lambda user: "{}")
    app.state.llm = fake
    res = ask(client, doc, "Did the candidate work at Google?")
    assert res["answer"] == ERR and fake.calls == []


def test_system_prompt_asks_for_complete_natural_answers():
    from app.llm import SYSTEM_PROMPT

    assert "complete, well-organised answer in natural language" in SYSTEM_PROMPT
    assert "only the quotes must be verbatim" in SYSTEM_PROMPT


def test_precise_question_gets_the_sentence_not_the_whole_section(client):
    """Found while checking production: a specific question also returned the
    surrounding "Billing, Refunds and Support" section."""
    doc = upload(client).json()
    res = ask(client, doc, "How many days do customers have to cancel for a full refund?")
    assert res["answer"] == ("Customers may cancel within 45 days of signing the contract for a full "
                             "refund of the deposit.")
    assert len(res["citations"]) == 1 and res["citations"][0]["pages"] == [4]


def test_two_topic_question_answers_each_topic_with_citations(client):
    """ "Key responsibilities and achievements" used to return the error: no single
    passage covers both topics. Each topic is now answered from its own section."""
    doc = upload(client, "cv.pdf", size=300, overlap=75).json()
    res = ask(client, doc, "What are the key responsibilities and achievements mentioned in this document?")
    assert res["status"] == "answered", res["reason"]
    assert "EcoStruxure" in res["answer"] and "Innovation Award" in res["answer"]
    assert {p for c in res["citations"] for p in c["pages"]} == {1, 2}
    for c in res["citations"]:  # every line is quoted verbatim from its chunk
        assert c["quote"] in next(r["text"] for r in res["retrieved"] if r["chunk_id"] == c["chunk_id"])
    assert "answered separately" in res["reason"]


def test_two_topic_question_with_one_missing_topic_is_refused(client):
    doc = upload(client, "cv.pdf").json()
    res = ask(client, doc, "Tell me about his projects and salary")
    assert res["status"] == "insufficient" and res["answer"] == ERR
    assert "salary" in res["reason"] and res["citations"] == []


def test_framing_words_and_qualifiers_are_not_required():
    q = parse_query("Share about the key projects")
    assert [c.word for c in q.required] == ["projects"]
    q = parse_query("What are his key responsibilities?")
    assert [c.word for c in q.required] == ["responsibilities"]
    assert len(parse_query("responsibilities and achievements").parts) == 2
    assert parse_query("Tell me about Schneider Electric").parts == []
