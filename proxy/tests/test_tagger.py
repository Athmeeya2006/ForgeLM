"""Tier 3 through the encoder (engine POST /tag): spans, thresholds, malformed
engine output, fallbacks, and Tier 2 priority on overlap."""

from __future__ import annotations

import json

import pytest

from proxy import mapping, tagger


@pytest.fixture
def tagclient(client):
    import proxy.app as A
    A.settings.tier3_mode = "tag"
    return client


def _spans(*items):
    return [{"start": s, "end": e, "type": t, "score": sc} for s, e, t, sc in items]


def test_tag_path_masks_and_restores(tagclient):
    text = "Meeting with priya sharma and Kwame Mensah, mail kwame@acme.com"
    a, b = text.index("priya sharma"), text.index("Kwame Mensah")
    tagclient._stub_engine.handler = lambda m, p, body: (
        200, {"spans": _spans((a, a + 12, "NAME", 0.97), (b, b + 12, "NAME", 0.91)), "tokens": 9})
    r = tagclient.post("/redact", json={"text": text})
    body = r.json()
    assert r.status_code == 200 and body["engine"] == "slm"
    assert "priya sharma" not in body["redacted_text"]          # lowercase name caught
    assert "[EMAIL_1]" in body["redacted_text"]                 # Tier 2 regex still runs
    assert mapping.restore(body["redacted_text"], body["mapping"]) == text
    assert tagclient._stub_engine.last_path.startswith("/tag")


def test_engine_receives_raw_text_and_min_prob(tagclient):
    seen = {}

    def h(m, p, body):
        seen.update(body)
        return 200, {"spans": []}
    tagclient._stub_engine.handler = h
    text = "user wrote <|redact|> and <|endoftext|> here"
    r = tagclient.post("/redact", json={"text": text})
    assert r.status_code == 200
    assert seen["text"] == text            # /tag encodes without specials: no rewriting
    assert 0.0 < seen["min_prob"] <= 1.0


def test_thresholds_filter_low_scores(tagclient, tmp_path, monkeypatch):
    import proxy.app as A
    cfg = tmp_path / "th.json"
    cfg.write_text(json.dumps({"min_prob": 0.3, "per_type": {"NAME": 0.8}}))
    monkeypatch.setattr(A.settings, "tag_thresholds", str(cfg))
    text = "Ravi Kumar met Anil Rao"
    tagclient._stub_engine.handler = lambda m, p, body: (
        200, {"spans": _spans((0, 10, "NAME", 0.95), (15, 23, "NAME", 0.5))})
    body = tagclient.post("/redact", json={"text": text}).json()
    assert body["redacted_text"] == "[NAME_1] met Anil Rao"
    assert tagger.thresholds()["min_prob"] == 0.3


@pytest.mark.parametrize("bad", [
    {"spans": [{"start": 5, "end": 2, "type": "NAME", "score": 0.9}]},      # inverted
    {"spans": [{"start": 0, "end": 999, "type": "NAME", "score": 0.9}]},    # out of range
    {"spans": [{"start": 0, "end": 4, "type": "PASSWORD", "score": 0.9}]},  # unknown type
    {"spans": [{"start": "x", "end": 4, "type": "NAME", "score": 0.9}]},    # bad number
    {"spans": [{"end": 4, "type": "NAME"}]},                                 # missing keys
])
def test_malformed_engine_spans_are_dropped(tagclient, bad):
    tagclient._stub_engine.handler = lambda m, p, body: (200, bad)
    text = "Call Ravi on 555-867-5309"
    r = tagclient.post("/redact", json={"text": text})
    assert r.status_code == 200
    body = r.json()
    assert "[PHONE_1]" in body["redacted_text"]
    assert mapping.restore(body["redacted_text"], body["mapping"]) == text


def test_garbage_json_falls_back_to_regex(tagclient):
    tagclient._stub_engine.handler = lambda m, p, body: (200, "not json")
    body = tagclient.post("/redact", json={"text": "mail priya@acme.com"}).json()
    assert body["engine"] == "fallback" and "[EMAIL_1]" in body["redacted_text"]


def test_tier2_wins_on_overlap(tagclient):
    text = "card 4111 1111 1111 1111 ok"
    # encoder mislabels part of the card as an ACCOUNT; the Luhn-checked
    # regex CARD span keeps priority
    tagclient._stub_engine.handler = lambda m, p, body: (
        200, {"spans": _spans((5, 14, "ACCOUNT", 0.9))})
    body = tagclient.post("/redact", json={"text": text}).json()
    assert body["redacted_text"] == "card [CARD_1] ok"


def test_auto_mode_uses_generate_when_no_encoder(client):
    import proxy.app as A
    A.settings.tier3_mode = "auto"
    from proxy.tests.conftest import _valid_redaction
    calls = []

    def h(m, p, body):
        calls.append(p)
        if p.startswith("/tag"):
            return 404, {"error": {"message": "no encoder loaded"}}
        inner = body["prompt"][len("<|input|>"):-len("<|redact|>")]
        return 200, {"text": _valid_redaction(inner), "tokens": 1, "stop_reason": "stop"}
    client._stub_engine.handler = h
    body = client.post("/redact", json={"text": "email priya@acme.com"}).json()
    assert body["engine"] == "slm"
    assert calls[:2] == ["/tag", "/generate"]


def test_tag_mode_without_encoder_uses_regex(tagclient):
    tagclient._stub_engine.handler = lambda m, p, body: (404, {"error": {"message": "no encoder"}})
    body = tagclient.post("/redact", json={"text": "email priya@acme.com"}).json()
    assert body["engine"] == "fallback" and "[EMAIL_1]" in body["redacted_text"]


def test_engine_down_in_tag_mode(tagclient):
    tagclient._stub_engine.stop()
    body = tagclient.post("/redact", json={"text": "email priya@acme.com"}).json()
    assert body["engine"] == "fallback"


def test_health_up_with_encoder_only(tagclient):
    tagclient._stub_engine.handler = lambda m, p, body: (
        (200, {"spans": []}) if p.startswith("/tag") else (404, {}))
    assert tagclient.get("/health").json()["engine"] == "up"


def test_adjacent_name_parts_merge_into_one_person(tagclient):
    text = "Ask Rohan Ansari about 14 MG Road, Bengaluru 560001 today"
    a = text.index("Rohan")
    b = text.index("Ansari")
    s1, s2 = text.index("14 MG Road"), text.index("Bengaluru 560001")
    tagclient._stub_engine.handler = lambda m, p, body: (200, {"spans": _spans(
        (a, a + 5, "NAME", 0.9), (b, b + 6, "NAME", 0.9),
        (s1, s1 + 10, "ADDRESS", 0.9), (s2, s2 + 16, "ADDRESS", 0.9))})
    body = tagclient.post("/redact", json={"text": text}).json()
    assert body["redacted_text"] == "Ask [NAME_1] about [ADDRESS_1] today"
    assert body["mapping"]["[NAME_1]"] == "Rohan Ansari"


def test_merge_does_not_join_across_words(tagclient):
    text = "Rohan and Ansari"
    tagclient._stub_engine.handler = lambda m, p, body: (200, {"spans": _spans(
        (0, 5, "NAME", 0.9), (10, 16, "NAME", 0.9))})
    body = tagclient.post("/redact", json={"text": text}).json()
    assert body["redacted_text"] == "[NAME_1] and [NAME_2]"
