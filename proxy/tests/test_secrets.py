"""Tier 1 secret scanner tests (V2 Gate V2-1).

Per-pattern positive and negative cases, plus the seeded-corpus recall/precision
gate (recall 1.00, precision >= 0.95). Regenerate the corpus with
tools/make_secrets_corpus.py.
"""

from __future__ import annotations

import json
import os

from proxy import secrets

DATA = os.path.join(os.path.dirname(__file__), "data")


def types(text):
    return {(e["type"], e["value"]) for e in secrets.detect(text)}


def has_type(text, typ):
    return any(e["type"] == typ for e in secrets.detect(text))


# ---- positive cases (>= 3 patterns per family) -----------------------------

def test_aws_positive():
    assert has_type("key AKIAIOSFODNN7EXAMPLE here", "API_KEY")
    assert has_type("ASIAZ7XY2ABCDEFGHIJK rotated", "API_KEY")


def test_vendor_tokens_positive():
    for tok in ["sk-ant-api03-" + "a" * 40, "ghp_" + "b" * 36,
                "AIza" + "C" * 35, "sk_live_" + "d" * 24, "hf_" + "e" * 34,
                "xoxb-123456789012-" + "f" * 24]:
        assert has_type(f"token {tok} end", "API_KEY"), tok


def test_jwt_positive_and_bad_negative():
    import base64
    hdr = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip("=")
    good = f"{hdr}.{base64.urlsafe_b64encode(b'{}').decode().rstrip('=')}.sig123"
    assert has_type("auth " + good, "JWT")
    # three dotted segments but header is not JSON-with-alg -> not a JWT
    assert not has_type("abc.def.ghi is not a jwt", "JWT")


def test_pem_private_key():
    pem = ("-----BEGIN RSA PRIVATE KEY-----\n" + "MIIB" + "a" * 60
           + "\n-----END RSA PRIVATE KEY-----")
    dets = secrets.detect("here it is\n" + pem + "\ndone")
    assert any(e["type"] == "PRIVATE_KEY" for e in dets)


def test_password_and_conn_string():
    assert has_type("password=hunter2xyz", "PASSWORD")
    assert has_type("db postgres://u:pw12345678@h:5432/db here", "CONN_STRING")
    assert has_type("mongodb+srv://a:secret9999@c.mongodb.net use", "CONN_STRING")


def test_webhooks():
    assert has_type("post to https://hooks.slack.com/services/T00000000/B11111111/"
                    + "a" * 24, "WEBHOOK")


# ---- negative cases (precision) --------------------------------------------

def test_git_sha_not_flagged():
    assert secrets.detect("commit 9f2a1c4b8e3d7a6f5c0b1e2d3a4f5b6c7d8e9f0a fixed it") == []


def test_uuid_not_flagged():
    assert secrets.detect("order 550e8400-e29b-41d4-a716-446655440000 shipped") == []


def test_plain_prose_not_flagged():
    assert secrets.detect("The quick brown fox jumped over the lazy dog today.") == []


def test_low_entropy_word_not_flagged():
    # a long but low-entropy, non-keyworded string is not a secret
    assert secrets.detect("aaaaaaaaaaaaaaaaaaaaaaaa is just repeated letters") == []


def test_high_entropy_needs_keyword():
    tok = "Zk9Qw3Rt7Yx1Bv5Nm2Lp8Hs4Gd6Fj0Ac"
    assert not has_type(f"random blob {tok} in prose", "SECRET")
    assert has_type(f"api_key is {tok}", "SECRET")


# ---- corpus gate -----------------------------------------------------------

def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def test_seeded_corpus_recall_precision():
    # The corpus holds synthetic secrets and is gitignored; regenerate if absent.
    from tools import make_secrets_corpus
    make_secrets_corpus.ensure()
    text = open(os.path.join(DATA, "secrets_corpus.txt")).read()
    truth = json.load(open(os.path.join(DATA, "secrets_truth.json")))
    det = secrets.detect(text)
    gold = [(t["start"], t["end"]) for t in truth]
    pred = [(e["start"], e["end"]) for e in det]
    tp = sum(1 for g in gold if any(_overlap(g, p) for p in pred))
    fp = sum(1 for p in pred if not any(_overlap(p, g) for g in gold))
    recall = tp / len(gold)
    precision = (len(pred) - fp) / len(pred) if pred else 0.0
    assert recall == 1.0, f"recall {recall}"
    assert precision >= 0.95, f"precision {precision}"
