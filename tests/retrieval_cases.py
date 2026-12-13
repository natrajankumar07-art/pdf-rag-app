"""Question sets for retrieval-quality tests and threshold calibration.

Each answerable case lists text that must appear in the answer. Unanswerable cases
must return the exact insufficient-information error. The CV is fictional
(tests/make_pdfs.py) and laid out like a real resume.

Run the calibration report:  python -m tests.retrieval_cases
"""
from __future__ import annotations

CV_ANSWERABLE = [
    # company-specific
    ("Tell me about Schneider Electric", ["Schneider Electric", "EcoStruxure"]),
    ("What did he do at Schneider Electric?", ["EcoStruxure"]),
    ("What was his role at Siemens Healthineers?", ["Data Analyst"]),
    ("Which company does the candidate currently work for?", ["Schneider Electric"]),
    ("What did the candidate work on at Infosys?", ["Spring Boot"]),
    # professional experience
    ("How many years of experience does the candidate have?", ["8 years"]),
    ("Describe his professional experience", ["Schneider Electric"]),
    ("What experience does he have with predictive maintenance?", ["switchgear"]),
    # projects and achievements
    ("What projects has the candidate built?", ["GridSense"]),
    ("Tell me about the GridSense project", ["anomaly detection"]),
    ("What awards or achievements has he received?", ["Innovation Award"]),
    ("Has the candidate spoken at any conferences?", ["PyData"]),
    # skills and technical expertise
    ("What programming languages does the candidate know?", ["Python, SQL, Scala"]),
    ("Which cloud platforms has he used?", ["Microsoft Azure"]),
    ("Does he have experience with Apache Kafka?", ["Kafka"]),
    ("What machine learning skills does he have?", ["PyTorch"]),
    # wording different from the source
    ("How much faster did the Databricks migration make the batch jobs?", ["62%"]),
    ("By how much were outages reduced?", ["18%"]),
    ("Where did he study?", ["Indian Institute of Technology Madras"]),
    ("What qualifications does he hold?", ["M.Tech"]),
    ("How big was the team he managed?", ["six engineers"]),
    ("What dashboards did he build?", ["Power BI"]),
    # reported from production: framing words, qualifiers and two-topic questions
    ("Share about projects", ["GridSense"]),
    ("What are the key responsibilities and achievements mentioned in this document?",
     ["EcoStruxure", "Innovation Award"]),
    ("What are his key responsibilities?", ["EcoStruxure"]),
    ("Give me an overview of his career", ["Schneider Electric"]),
    ("What are his main strengths?", ["Python"]),
]

CV_UNANSWERABLE = [
    "Tell me about his projects and salary",
    "What are his key responsibilities at Google?",
    "Tell me about Microsoft Research",
    "Did the candidate work at Google?",
    "What is the candidate's expected salary?",
    "What experience does he have with Kubernetes?",
    "What was Schneider Electric's revenue in 2022?",
    "Does he have a PhD?",
    "What is the capital of France?",
    "Which hospital did he work at as a nurse?",
]

HANDBOOK_ANSWERABLE = [
    ("When was Northwind Solar founded?", ["2011"]),
    ("How many days do customers have to cancel for a full refund?", ["45 days"]),
    ("Who is the chief executive officer?", ["Maria Okafor"]),
    ("Tell me about Northwind Solar", ["Northwind Solar"]),
]

HANDBOOK_UNANSWERABLE = [
    "What is the capital of France?",
    "How do I bake sourdough bread?",
    "What is the price of a 7 kW system?",
    "Does Northwind install systems in Texas?",
]


def run_report(chunk_sizes=(300, 1000, 2000)):  # pragma: no cover - manual tool
    """Print per-question retrieval scores so the threshold can be calibrated."""
    from fastapi.testclient import TestClient

    from app.main import app
    from tests.conftest import upload

    app.state.llm = None
    rows = []
    with TestClient(app) as c:
        app.state.llm = None
        for fixture, ok, bad in [
            ("cv.pdf", CV_ANSWERABLE, CV_UNANSWERABLE),
            ("handbook.pdf", HANDBOOK_ANSWERABLE, HANDBOOK_UNANSWERABLE),
        ]:
            for size in chunk_sizes:
                doc = upload(c, fixture, size=size, overlap=min(200, size // 4)).json()
                doc_id = doc["document"]["id"]
                for q, expect in ok:
                    r = c.post(f"/api/documents/{doc_id}/ask", json={"question": q}).json()
                    hit = r["status"] == "answered" and all(e in r["answer"] for e in expect)
                    rel = [x["score"] for x in r["retrieved"] if expect[0] in x["text"]]
                    rows.append((fixture, size, "ANS", hit, max(rel, default=0), r["threshold"], q, r.get("reason", "")))
                for q in bad:
                    r = c.post(f"/api/documents/{doc_id}/ask", json={"question": q}).json()
                    best = max((x["score"] for x in r["retrieved"]), default=0)
                    rows.append((fixture, size, "UNANS", r["status"] == "insufficient", best, r["threshold"], q, r.get("reason", "")))
    ok_n = sum(r[3] for r in rows)
    for f, size, kind, good, score, thr, q, reason in rows:
        flag = "ok " if good else "BAD"
        print(f"{flag} {f:13} {size:5} {kind:5} score={score:.3f} thr={thr:.2f}  {q}" + ("" if good else f"   [{reason}]"))
    print(f"\n{ok_n}/{len(rows)} correct")


if __name__ == "__main__":  # pragma: no cover
    import os

    os.environ.setdefault("EMBEDDING_PROVIDER", "tfidf")
    os.environ.setdefault("LLM_PROVIDER", "none")
    run_report()
