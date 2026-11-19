"""Validator unit tests (docs/SPEC.md Section 12 / 9.1)."""

from proxy.validator import validate


def _types(res):
    return [(e.type, e.value) for e in res.entities]


def test_happy_path():
    S = "Contact Priya Sharma at priya@x.com now."
    R = "Contact [NAME] at [EMAIL] now."
    res = validate(S, R)
    assert res.ok
    assert _types(res) == [("NAME", "Priya Sharma"), ("EMAIL", "priya@x.com")]


def test_placeholder_at_position_zero():
    S = "Priya Sharma called."
    R = "[NAME] called."
    res = validate(S, R)
    assert res.ok
    assert res.entities[0].start == 0 and res.entities[0].value == "Priya Sharma"


def test_placeholder_at_end():
    S = "Call 555-123-4567"
    R = "Call [PHONE]"
    res = validate(S, R)
    assert res.ok
    assert res.entities[0].value == "555-123-4567"
    assert res.entities[0].end == len(S)


def test_model_dropped_a_word():
    # model omitted "now" after the email; alignment must fail (would not consume S)
    S = "Contact Priya Sharma at priya@x.com now."
    R = "Contact [NAME] at [EMAIL]."
    assert not validate(S, R).ok


def test_model_inserted_a_word():
    S = "Contact Priya Sharma today."
    R = "Contact [NAME] tomorrow."     # inserted/changed literal not in S
    assert not validate(S, R).ok


def test_model_reordered_clauses():
    S = "Priya Sharma, phone 555-123-4567, done."
    R = "phone [PHONE], [NAME], done."   # leading literal mismatch
    assert not validate(S, R).ok


def test_adjacent_placeholders_rejected():
    S = "Priya Sharma555-123-4567"
    R = "[NAME][PHONE]"
    res = validate(S, R)
    assert not res.ok and res.reason == "adjacent placeholders"


def test_unknown_placeholder_type_rejected():
    S = "Priya Sharma called."
    R = "[PERSON] called."
    res = validate(S, R)
    assert not res.ok and "unknown placeholder" in res.reason


def test_unicode_emoji_and_devanagari():
    S = "मेरा नाम Priya Sharma है 🎉 call priya@x.com"
    R = "मेरा नाम [NAME] है 🎉 call [EMAIL]"
    res = validate(S, R)
    assert res.ok
    assert _types(res) == [("NAME", "Priya Sharma"), ("EMAIL", "priya@x.com")]


def test_crlf_input():
    S = "Name: Priya Sharma\r\nMail: priya@x.com\r\n"
    R = "Name: [NAME]\r\nMail: [EMAIL]\r\n"
    assert validate(S, R).ok


def test_span_exactly_100_ok_and_101_rejected():
    v100 = "a" * 100
    S = "x" + v100 + "y"
    R = "x[NAME]y"
    ok = validate(S, R)
    assert ok.ok and len(ok.entities[0].value) == 100

    v101 = "a" * 101
    S2 = "x" + v101 + "y"
    assert not validate(S2, "x[NAME]y").ok


def test_empty_output_rejected():
    assert not validate("some text", "").ok


def test_no_pii_passthrough_and_altered_rejected():
    assert validate("hello world", "hello world").ok
    assert not validate("hello world", "hello there").ok
