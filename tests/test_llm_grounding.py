"""LLM-mode grounding: the model's output is verified before it reaches the user.

A fake LLM stands in for Anthropic/OpenAI so every failure mode can be forced.
"""
import json

import httpx

from app.config import INSUFFICIENT_INFO_ERROR, Settings
from app.llm import SYSTEM_PROMPT, AnthropicLLM, OpenAILLM, parse_llm_json
from app.main import app

ERR = INSUFFICIENT_INFO_ERROR


class FakeLLM:
    name = "fake"
    model = "fake-1"

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.reply(user) if callable(self.reply) else self.reply


def _ask(client, doc, q):
    return client.post(f"/api/documents/{doc['document']['id']}/ask", json={"question": q})


def test_system_prompt_contains_required_instruction_verbatim():
    required = (
        "You are a document-based question-answering assistant. Answer questions exclusively using "
        "the supplied retrieved document chunks. Do not use prior knowledge, assumptions, external "
        "information, or fabricated facts. If the retrieved chunks do not contain sufficient "
        "information to answer the question, return exactly: 'ERROR: The uploaded document does not "
        "contain sufficient information to answer this question.'"
    )
    assert SYSTEM_PROMPT.startswith(required)


def test_llm_answer_with_verified_citation(client, handbook):
    def reply(user):
        assert "When does Northwind refund" not in SYSTEM_PROMPT
        return json.dumps({
            "answer": "Customers can cancel within 45 days of signing for a full deposit refund.",
            "citations": [{"chunk_id": _chunk_with(handbook, "45 days"),
                           "quote": "Customers may cancel within 45 days of signing the contract for a full refund of the deposit."}],
        })

    fake = FakeLLM(reply)
    app.state.llm = fake
    res = _ask(client, handbook, "When can I get a refund of my deposit?").json()
    assert res["status"] == "answered", res
    assert res["mode"] == "llm:fake:fake-1"
    (cite,) = res["citations"]
    assert cite["pages"] == [4]
    chunk = next(c for c in handbook["chunks"] if c["id"] == cite["chunk_id"])
    assert chunk["text"][cite["offset"]:cite["offset"] + len(cite["quote"])] == cite["quote"]
    # only chunks above the threshold were sent to the model
    system, user = fake.calls[0]
    assert system == SYSTEM_PROMPT
    sent_ids = {r["chunk_id"] for r in res["retrieved"] if r["passed"]}
    for r in res["retrieved"]:
        assert (f'<chunk id="{r["chunk_id"]}"' in user) == (r["chunk_id"] in sent_ids)


def test_llm_error_reply_returns_exact_error(client, handbook):
    app.state.llm = FakeLLM(json.dumps({"answer": ERR, "citations": []}))
    res = _ask(client, handbook, "What warranty covers the inverter installation crew?").json()
    assert res["status"] == "insufficient"
    assert res["answer"] == ERR

    app.state.llm = FakeLLM(ERR)  # plain-text error, no JSON
    res = _ask(client, handbook, "What warranty covers the inverter installation crew?").json()
    assert res["answer"] == ERR


def test_hallucinated_citations_are_rejected(client, handbook):
    # Quote that is not in the document -> answer withheld.
    app.state.llm = FakeLLM(json.dumps({
        "answer": "Northwind offers a 40-year warranty on batteries.",
        "citations": [{"chunk_id": _chunk_with(handbook, "batteries"),
                       "quote": "Batteries are covered by a 40-year unconditional warranty."}],
    }))
    res = _ask(client, handbook, "What warranty do batteries have?").json()
    assert res["status"] == "insufficient" and res["answer"] == ERR
    assert "could not be verified" in res["reason"]

    # Citation to a chunk id that was not retrieved / does not exist -> rejected.
    app.state.llm = FakeLLM(json.dumps({
        "answer": "Ten years.",
        "citations": [{"chunk_id": 999, "quote": "Home batteries are covered for 10 years"}],
    }))
    res = _ask(client, handbook, "What warranty do batteries have?").json()
    assert res["answer"] == ERR

    # No citations at all -> rejected.
    app.state.llm = FakeLLM(json.dumps({"answer": "Ten years.", "citations": []}))
    assert _ask(client, handbook, "What warranty do batteries have?").json()["answer"] == ERR


def test_mixed_citations_keep_only_verified(client, handbook):
    cid = _chunk_with(handbook, "batteries")
    app.state.llm = FakeLLM("```json\n" + json.dumps({
        "answer": "Home batteries are covered for 10 years or 4,000 cycles.",
        "citations": [
            {"chunk_id": cid, "quote": "Home batteries are covered for 10 years or 4,000 full charge cycles"},
            {"chunk_id": cid, "quote": "Batteries are also covered against theft."},
        ],
    }) + "\n```")
    res = _ask(client, handbook, "What warranty do batteries have?").json()
    assert res["status"] == "answered"
    assert len(res["citations"]) == 1
    assert "1 unverifiable citation" in res["reason"]


def test_below_threshold_never_calls_llm(client, handbook):
    fake = FakeLLM(json.dumps({"answer": "Paris", "citations": []}))
    app.state.llm = fake
    res = _ask(client, handbook, "What is the capital of France?").json()
    assert res["answer"] == ERR
    assert fake.calls == []


def test_llm_failure_returns_502(client, handbook):
    class Broken(FakeLLM):
        def complete(self, system, user):
            raise RuntimeError("connection reset")

    app.state.llm = Broken(None)
    r = _ask(client, handbook, "What warranty do batteries have?")
    assert r.status_code == 502
    assert "language model request failed" in r.json()["detail"]


def test_parse_llm_json_variants():
    assert parse_llm_json('Sure! {"answer": "x", "citations": []} hope that helps').answer == "x"
    assert parse_llm_json(ERR).answer == ERR
    r = parse_llm_json('{"answer": "a", "citations": [{"chunk_id": "3", "quote": "q"}, {"bad": 1}]}')
    assert [(c.chunk_id, c.quote) for c in r.citations] == [(3, "q")]


def test_anthropic_and_openai_request_shapes():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        if "anthropic" in seen["url"]:
            return httpx.Response(200, json={"content": [{"type": "text", "text": '{"answer":"ok","citations":[]}'}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"answer":"ok","citations":[]}'}}]})

    s = Settings()
    s.anthropic_api_key, s.openai_api_key = "sk-ant-test", "sk-test"
    a = AnthropicLLM(s)
    a._client = httpx.Client(transport=httpx.MockTransport(handler), headers=a._client.headers)
    assert a.complete("SYS", "USER") == '{"answer":"ok","citations":[]}'
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["x-api-key"] == "sk-ant-test"
    assert seen["headers"]["anthropic-version"] == "2023-06-01"
    assert seen["body"]["system"] == "SYS" and seen["body"]["messages"][0]["content"] == "USER"
    assert seen["body"]["temperature"] == 0

    o = OpenAILLM(s)
    o._client = httpx.Client(transport=httpx.MockTransport(handler), headers=o._client.headers)
    assert o.complete("SYS", "USER") == '{"answer":"ok","citations":[]}'
    assert seen["headers"]["authorization"] == "Bearer sk-test"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "SYS"}
    assert seen["body"]["response_format"] == {"type": "json_object"}


def _chunk_with(payload, phrase):
    return next(c["id"] for c in payload["chunks"] if phrase in c["text"])
