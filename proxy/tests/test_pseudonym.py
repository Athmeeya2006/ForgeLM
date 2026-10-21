"""Pseudonym style: realistic, format-preserving, consistent, and exactly
reversible."""

from __future__ import annotations

import re

from proxy import fallback, mapping, pseudonym
from proxy import policy as P
from proxy.redactor import redact_text
from proxy.session import RedactionSession


def _luhn(digits):
    total = 0
    for i, d in enumerate(reversed([int(c) for c in digits if c.isdigit()])):
        if i % 2:
            d *= 2
            d -= 9 if d > 9 else 0
        total += d
    return total % 10 == 0


def test_formats_preserved():
    assert re.fullmatch(r"\+91 [789]\d{4} \d{5}",
                        pseudonym.fake("PHONE", "+91 98765 43210"))
    card = pseudonym.fake("CARD", "4111 1111 1111 1111")
    assert re.fullmatch(r"4\d{3} \d{4} \d{4} \d{4}", card) and _luhn(card)
    assert card != "4111 1111 1111 1111"
    assert pseudonym.fake("SSN", "123-45-6789").startswith("9")   # never issued
    assert re.fullmatch(r"[A-Z]{3}P[A-Z]\d{4}[A-Z]",
                        pseudonym.fake("ID", "ABCPE1234F"))         # PAN, 4th kept
    assert re.fullmatch(r"[2-9]\d{3} \d{4} \d{4}",
                        pseudonym.fake("ID", "2345 6789 0123"))     # Aadhaar
    assert pseudonym.fake("EMAIL", "priya.sharma@acme.com").endswith(
        ("@example.com", "@example.org", "@example.net"))
    assert pseudonym.fake("DOB", "14/08/1990").endswith("/1990")    # year kept
    assert pseudonym.fake("API_KEY", "sk-xyz") is None              # placeholder


def test_locale_and_gender_follow_the_original():
    f = pseudonym.fake("NAME", "Priya Sharma")
    first, last = f.split()
    assert first in pseudonym.IN_FEMALE and last in pseudonym.IN_LAST
    f = pseudonym.fake("NAME", "James Walker")
    first, last = f.split()
    assert first in pseudonym.W_MALE and last in pseudonym.W_LAST
    assert re.search(r"\d{6}", pseudonym.fake("ADDRESS", "12, MG Road, Pune 411001"))


def test_deterministic_within_process():
    assert pseudonym.fake("NAME", "Priya Sharma") == pseudonym.fake("NAME", "Priya Sharma")


def test_roundtrip_identity_many_cases():
    texts = [
        "Contact Priya Sharma at +91 98765 43210 or priya@acme.com.",
        "Card 4111 1111 1111 1111, SSN 123-45-6789, PAN ABCPE1234F.",
        "Rahul Verma (DOB 14/08/1990) lives at 12, MG Road, Pune 411001.",
        "Priya Sharma emailed Priya Sharma's manager about 2345 6789 0123.",
    ]
    for t in texts:
        out = redact_text(t, None, style="pseudonym", pol=P.parse({}))
        red = out["redacted_text"]
        for e in fallback.detect(t):
            if pseudonym.fake(e["type"], e["value"]) is not None:
                assert e["value"] not in red, (e, red)
        assert mapping.restore(red, out["mapping"]) == t


def test_same_value_same_pseudonym_and_aliases():
    s = RedactionSession(P.parse({}), None, style="pseudonym")
    a = s.redact("Priya Sharma called.")
    b = s.redact("Later Priya Sharma wrote again.")
    fake = a.split(" called")[0]
    assert fake in b
    # the answer refers to the fake first name alone: restores to "Priya"
    first = fake.split()[0]
    assert s.restore(f"Dear {first}, thanks.") == "Dear Priya, thanks."


def test_pseudonym_never_collides_with_input():
    s = RedactionSession(P.parse({}), None, style="pseudonym")
    red = s.redact("Priya Sharma and Rahul Verma and Anita Rao met.")
    fakes = [k for k in s.mapping if " " in k]
    assert len(set(fakes)) == len(fakes)
    assert mapping.restore(red, s.mapping) == \
        "Priya Sharma and Rahul Verma and Anita Rao met."
