"""Fallback regex detector unit tests (docs/SPEC.md Section 12 / 9.3)."""

from proxy import fallback


def _types(text):
    return {(e["type"], e["value"]) for e in fallback.detect(text)}


def _has(text, typ):
    return any(e["type"] == typ for e in fallback.detect(text))


def test_email_positive_and_negative():
    assert ("EMAIL", "a.b@example.com") in _types("mail a.b@example.com here")
    assert not _has("no email at all here", "EMAIL")


def test_phone_indian_and_us():
    assert _has("call +91 98765 43210", "PHONE")
    assert _has("call (415) 555-0182", "PHONE")
    assert not _has("the year 2024 was fine", "PHONE")


def test_card_luhn_accept_and_reject():
    # 4111 1111 1111 1111 is a valid Luhn test card
    assert _has("card 4111 1111 1111 1111 ok", "CARD")
    # 16 digits that fail Luhn must NOT be a card
    assert not _has("num 1234 5678 9012 3456 no", "CARD")


def test_ssn_positive_and_negative():
    assert _has("ssn 123-45-6789 done", "SSN")
    assert not _has("code 12-345-6789 nope", "SSN")


def test_id_aadhaar_pan_ifsc():
    assert _has("aadhaar 2345 6789 0123", "ID")
    assert _has("pan ABCDE1234F here", "ID")
    assert _has("ifsc HDFC0123456 branch", "ID")


def test_dob_positive_and_negative():
    assert _has("dob 12/05/1990 ok", "DOB")
    assert not _has("just a word here", "DOB")


def test_address_us_and_indian():
    assert _has("ship to 123 Maple St, Springfield, CA 90210 now", "ADDRESS")
    assert _has("addr 45, MG Road, Bengaluru 560001 done", "ADDRESS")


def test_name_best_effort():
    assert _has("Priya Sharma called", "NAME")


def test_nonoverlapping_and_ordered():
    text = "Priya Sharma at priya@x.com and +91 98765 43210"
    ents = fallback.detect(text)
    starts = [e["start"] for e in ents]
    assert starts == sorted(starts)
    for a, b in zip(ents, ents[1:]):
        assert a["end"] <= b["start"]


def test_keyword_account_beats_phone_shape():
    # a 10-digit number introduced as an account is an ACCOUNT, not a PHONE
    from proxy import fallback
    for text, val in (("bank account 0324005679.", "0324005679"),
                      ("A/C No: 9428824860 GST", "9428824860"),
                      ("acct #19777319696", "19777319696")):
        ents = fallback.detect(text)
        assert [(e["type"], e["value"]) for e in ents] == [("ACCOUNT", val)], ents
    # without the keyword the same shape stays a phone
    ents = fallback.detect("call 9428824860 today")
    assert [e["type"] for e in ents] == ["PHONE"]
