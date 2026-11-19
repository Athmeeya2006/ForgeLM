"""Privacy-preserving RAG: index, query, consistency edge cases, leakage canary,
session isolation, policy blocks, file permissions."""

from __future__ import annotations

import dataclasses
import json
import os
import stat

import pytest

from proxy.rag import consistency


@pytest.fixture
def rag(client, tmp_path, monkeypatch):
    monkeypatch.setenv("FORGELM_RAG_DIR", str(tmp_path / "rag"))
    import proxy.app as A
    A.settings.tier3_mode = "generate"   # stub engine = regex-quality redaction
    return client


def _index(c, name, docs):
    r = c.post("/v1/rag/index", json={"index": name, "documents": docs})
    assert r.status_code == 200, r.text
    return r.json()


def _upstream_user(c) -> str:
    body = json.loads(c._stub_upstream.last_raw)
    return body["messages"][-1]["content"]


DOCS = [
    {"id": "t1", "text": "Ticket 4417: customer Priya Sharma (priya.sharma@acme.com, 555-867-5309) "
                          "reports a delayed order. New delivery date is 12 March."},
    {"id": "t2", "text": "HR note: P. Sharma asked to update her bank account 123456789012."},
    {"id": "t3", "text": "Follow-up call: Ms Sharma confirmed the address. priya prefers email."},
    {"id": "t4", "text": "Invoice 88 for Kwame Mensah, card 4111 1111 1111 1111, paid in full."},
]
ORIGINALS = ["Priya Sharma", "priya.sharma@acme.com", "555-867-5309", "123456789012",
             "Kwame Mensah", "4111 1111 1111 1111", "P. Sharma", "Ms Sharma", "priya"]


def test_index_files_are_private(rag, tmp_path):
    _index(rag, "kb", DOCS)
    d = tmp_path / "rag" / "kb"
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(d / "chunks.jsonl").st_mode) == 0o600


def test_query_leaks_nothing_and_restores(rag):
    _index(rag, "kb", DOCS)
    r = rag.post("/v1/rag/query", json={"index": "kb", "k": 4,
                                       "question": "What is Priya Sharma's email and phone?"})
    assert r.status_code == 200, r.text
    raw = rag._stub_upstream.last_raw.decode()
    for v in ORIGINALS:
        assert v not in raw, f"leaked {v!r}"
    ans = r.json()["answer"]          # stub echoes the context: restored locally
    assert "priya.sharma@acme.com" in ans and "Priya Sharma" in ans
    assert r.json()["x_firewall"]["entities_redacted"] > 0


def test_name_variants_share_one_placeholder(rag):
    _index(rag, "kb", DOCS)
    rag.post("/v1/rag/query", json={"index": "kb", "k": 4, "question": "Who is Ms Sharma?"})
    user = _upstream_user(rag)
    toks = {t for t in __import__("re").findall(r"\[NAME_\d+\]", user)}
    # BM25 retrieves the three Sharma documents (the Kwame invoice shares no
    # term with the question): Priya Sharma / P. Sharma / Ms Sharma / priya
    # in question and chunks must all be ONE placeholder
    assert len(toks) == 1, user
    assert "Sharma" not in user and "priya" not in user.lower()


def test_entity_only_in_question(rag):
    _index(rag, "kb", [{"id": "a", "text": "The refund policy allows 30 days."}])
    rag.post("/v1/rag/query", json={"index": "kb", "question": "Can Anil Rao at anil@x.io get a refund?"})
    user = _upstream_user(rag)
    assert "anil@x.io" not in user and "[EMAIL_1]" in user


def test_entity_only_in_chunk(rag):
    _index(rag, "kb", [{"id": "a", "text": "Escalations go to Meera Iyer, meera@corp.in."}])
    rag.post("/v1/rag/query", json={"index": "kb", "question": "Who handles escalations?"})
    user = _upstream_user(rag)
    assert "meera@corp.in" not in user and "Meera" not in user


def test_paraphrased_placeholder_restores(rag):
    _index(rag, "kb", DOCS)

    def reply(m, p, body):
        return 200, {"choices": [{"index": 0, "message": {
            "role": "assistant", "content": "The customer is NAME_1, reachable at [email 1]."}}]}
    rag._stub_upstream.handler = reply
    r = rag.post("/v1/rag/query", json={"index": "kb", "question": "Who reported ticket 4417?"})
    ans = r.json()["answer"]
    assert "Priya Sharma" in ans and "priya.sharma@acme.com" in ans


def test_sessions_never_share_mappings(rag):
    _index(rag, "a", [{"id": "1", "text": "Owner: Alice Fernandez, alice@a.com"}])
    _index(rag, "b", [{"id": "1", "text": "Owner: Bob Okafor, bob@b.com"}])

    def reply(m, p, body):
        return 200, {"choices": [{"index": 0, "message": {"role": "assistant",
                                                          "content": "It is [NAME_1]."}}]}
    rag._stub_upstream.handler = reply
    ra = rag.post("/v1/rag/query", json={"index": "a", "question": "owner?",
                                        "session_id": "user-a-123456"}).json()
    rb = rag.post("/v1/rag/query", json={"index": "b", "question": "owner?",
                                        "session_id": "user-b-654321"}).json()
    assert "Alice Fernandez" in ra["answer"] and "Alice" not in rb["answer"]
    assert "Bob Okafor" in rb["answer"]
    rc = rag.post("/v1/rag/query", json={"index": "b", "question": "owner?"}).json()
    assert "Alice" not in rc["answer"]


def test_pseudonym_style_leaks_nothing(rag):
    _index(rag, "kb", DOCS)
    r = rag.post("/v1/rag/query", json={"index": "kb", "k": 4, "style": "pseudonym",
                                       "question": "Summarise the tickets"})
    assert r.status_code == 200
    raw = rag._stub_upstream.last_raw.decode()
    for v in ["Priya Sharma", "priya.sharma@acme.com", "555-867-5309", "Kwame Mensah"]:
        assert v not in raw


def test_policy_block_refuses(rag):
    from proxy import policy as P
    old = P.DEFAULTS
    P.set_defaults(dataclasses.replace(old, block=frozenset({"CARD"})))
    try:
        _index(rag, "kb", DOCS)
        rag._stub_upstream.last_raw = b""
        r = rag.post("/v1/rag/query", json={"index": "kb", "k": 4, "question": "invoice 88?"})
        assert r.status_code >= 400 and r.json()["error"]["code"] == "blocked_by_policy"
        assert rag._stub_upstream.last_raw == b""          # nothing forwarded
    finally:
        P.set_defaults(old)


def test_bad_requests(rag):
    assert rag.post("/v1/rag/index", json={"index": "../x", "documents": [{"text": "a"}]}).status_code == 400
    assert rag.post("/v1/rag/index", json={"index": "ok", "documents": []}).status_code == 400
    assert rag.post("/v1/rag/query", json={"index": "nope", "question": "q"}).status_code == 400
    _index(rag, "kb", DOCS)
    assert rag.post("/v1/rag/query", json={"index": "kb", "question": " "}).status_code == 400
    assert rag.post("/v1/rag/query", json={"index": "kb", "question": "q",
                                          "style": "block"}).status_code == 400


def test_upstream_error_wrapped(rag):
    _index(rag, "kb", DOCS)
    rag._stub_upstream.handler = lambda m, p, b: (500, {"error": "boom"})
    r = rag.post("/v1/rag/query", json={"index": "kb", "question": "q"})
    assert r.status_code == 500 and r.json()["error"]["code"] == "upstream_error"


# ----- unit: consistency -----

def test_canonical_names():
    vals = ["Priya Sharma", "P. Sharma", "Ms Sharma", "priya", "Sharma, Priya",
            "Ravi Sharma", "Sharma", "Kwame Mensah"]
    c = consistency.canonical_names(vals)
    assert c["P. Sharma"] == "Priya Sharma" and c["priya"] == "Priya Sharma"
    assert c["Sharma, Priya"] == "Priya Sharma"
    # "Sharma" alone fits two people -> stays itself; "Ms Sharma" likewise
    assert c["Sharma"] == "Sharma" and c["Ms Sharma"] == "Ms Sharma"
    assert c["Kwame Mensah"] == "Kwame Mensah"


def test_lenient_restore_does_not_touch_prose():
    mp = {"[NAME_1]": "Priya Sharma"}
    assert consistency.lenient_restore("name1 and the name list", mp) == "name1 and the name list"
    assert consistency.lenient_restore("Hi [Name 1]!", mp) == "Hi Priya Sharma!"
    assert consistency.lenient_restore("NAME_12 x", {"[NAME_12]": "A", "[NAME_1]": "B"}) == "A x"


def test_generated_corpus_subset_has_zero_leaks(rag, tmp_path):
    """CI leakage gate: the generated RAG corpus (20 people), 30 questions,
    both styles; no original PII string may reach the upstream."""
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = tmp_path / "corpus"
    subprocess.run([sys.executable, os.path.join(root, "tools", "rag", "gen_corpus.py"),
                    "--out", str(out), "--seed", "3", "--people", "20"], check=True,
                   capture_output=True)
    docs = [json.loads(l) for l in open(out / "docs.jsonl")]
    qs = [json.loads(l) for l in open(out / "questions.jsonl")][:30]
    pii = json.load(open(out / "truth.json"))["pii"]
    _index(rag, "corpus", [{"id": d["id"], "text": d["text"]} for d in docs])
    leaks = []
    for style in ("placeholder", "pseudonym"):
        for q in qs:
            r = rag.post("/v1/rag/query", json={"index": "corpus", "question": q["question"],
                                               "k": 4, "style": style, "retrieval": "bm25"})
            assert r.status_code == 200
            raw = rag._stub_upstream.last_raw.decode()
            leaks += [(style, q["id"], v) for v in pii if v in raw]
    assert leaks == [], leaks[:10]
