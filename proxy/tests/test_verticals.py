"""Vertical profiles: HIPAA Safe Harbor identifiers, DPDP quasi-identifiers,
coding / logs tuning, policy-as-code file, allowlist and blocking."""

from __future__ import annotations

import pytest

from proxy import phi, quasi
from proxy import policy as P
from proxy.redactor import redact_text


@pytest.fixture
def policy_file(tmp_path):
    made = []

    def make(text):
        p = tmp_path / "policy.yaml"
        p.write_text(text)
        d = P.load_file(str(p))
        P.set_defaults(d)
        made.append(d)
        return d
    yield make
    P.set_defaults(P.FileDefaults())


NOTE = ("Pt Rahul Verma, MRN: A1234567, Member ID: XYZ9876543, seen March 3, "
        "2024. Portal https://portal.cityhosp.org/p/88. Age 92 years old. "
        "Springfield, IL 62704. Diagnosed with type 2 diabetes.")


def test_hipaa_profile_removes_safe_harbor_identifiers():
    out = redact_text(NOTE, None, pol=P.parse({"profile": "hipaa"}))
    red = out["redacted_text"]
    for v in ("A1234567", "XYZ9876543", "March 3, 2024", "portal.cityhosp.org",
              "92", "62704", "Rahul Verma"):
        assert v not in red, v
    assert "MRN: [MRN_1]" in red
    assert "diabetes" in red          # clinical content is kept


def test_standard_profile_does_not_touch_phi_only_types():
    red = redact_text(NOTE, None, pol=P.parse({"profile": "standard"}))["redacted_text"]
    assert "XYZ9876543" in red and "March 3, 2024" in red and "62704" in red


def test_phi_keyword_gating():
    assert phi.detect("Order A1234567 shipped") == []
    assert phi.detect("aged 45 years") == []          # only ages over 89
    assert [e["value"] for e in phi.detect("she is 93-year-old")] == ["93"]


def test_quasi_identifier_needs_role_and_sensitive_attribute():
    hit = quasi.detect("The CFO of Acme who had the heart attack last week is out.")
    assert [e["value"] for e in hit] == ["The CFO of Acme"]
    assert quasi.detect("The CEO of Acme announced Q3 results.") == []
    out = redact_text("Our only female engineer on the platform team was "
                      "diagnosed with cancer.", None, pol=P.parse({"profile": "dpdp"}))
    assert "[QUASI_1]" in out["redacted_text"]
    assert "cancer" in out["redacted_text"]


def test_coding_profile_leaves_code_alone_but_catches_secrets_and_emails():
    code = ('const HOST = "10.0.0.12"; // build 2024-01-15, id 123456789012\n'
            'const owner = "Priya Sharma <priya@acme.com>";\n'
            'const KEY = "AKIAIOSFODNN7EXAMPLE";')
    red = redact_text(code, None, pol=P.parse({"profile": "coding"}))["redacted_text"]
    assert "10.0.0.12" in red and "2024-01-15" in red and "123456789012" in red
    assert "priya@acme.com" not in red and "AKIAIOSFODNN7EXAMPLE" not in red


def test_policy_file_defaults_allowlist_and_custom_terms(policy_file):
    policy_file("profile: dpdp\nexclude: [DOB]\n"
                "allow_values: [support@acme.com]\n"
                "allow_patterns: ['@example\\.com$']\n"
                "custom_terms: [Project Falcon]\n")
    pol = P.parse(None)
    assert pol.profile == "dpdp" and not pol.allows("DOB")
    red = redact_text("Mail support@acme.com, bob@example.com, priya@acme.com "
                      "about Project Falcon.", None, pol=pol)["redacted_text"]
    assert "support@acme.com" in red and "bob@example.com" in red
    assert "priya@acme.com" not in red
    assert "Project Falcon" not in red and "[CUSTOM_1]" in red


def test_policy_file_validation():
    with pytest.raises(P.PolicyError):
        P.load_file("/nonexistent/policy.yaml")


@pytest.mark.parametrize("bad", ["profile: nope", "block: [NOTATYPE]",
                                 "style: fancy", "unknown_key: 1",
                                 "allow_patterns: ['(']"])
def test_policy_file_rejects_bad_config(tmp_path, bad):
    p = tmp_path / "p.yaml"
    p.write_text(bad)
    with pytest.raises(P.PolicyError):
        P.load_file(str(p))


def test_block_rule_refuses_chat_request(client, policy_file):
    policy_file("block: [PRIVATE_KEY]\n")
    key = ("-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAu1SU1LfVLPHCozMxH2Mo\n"
           "4lgOEePzNm0tRgeLezV6ffAt0gunVTLw7onLRnrq0/IzW7yWR7QkrmBL7jTKEn5u\n"
           "-----END RSA PRIVATE KEY-----")
    before = client._stub_upstream.last_raw
    r = client.post("/v1/chat/completions", json={
        "model": "m", "messages": [{"role": "user", "content": "fix this " + key}]})
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "blocked_by_policy"
    assert client._stub_upstream.last_raw == before     # nothing forwarded
    r = client.post("/v1/messages", json={
        "model": "m", "max_tokens": 5,
        "messages": [{"role": "user", "content": key}]})
    assert r.status_code == 403
    assert r.json()["type"] == "error"
    assert r.json()["error"]["type"] == "permission_error"
