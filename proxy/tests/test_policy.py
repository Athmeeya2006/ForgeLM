"""Policy engine tests (V2 Gate V2-2)."""

from __future__ import annotations

import pytest

from proxy import policy as P
from proxy.redactor import redact_text


def test_profiles_exist():
    # the three V2 profiles keep their definitions; vertical profiles
    # (coding, logs, dpdp, hipaa, legal) were added on top
    assert {"secrets_only", "standard", "strict"} <= set(P.PROFILES)
    assert P.PROFILES["secrets_only"] == set(P.TIER1_TYPES)
    assert "NAME" in P.PROFILES["standard"]
    assert P.PROFILES["strict"] == set(P.ALL_TYPES)


def test_include_exclude():
    pol = P.parse({"profile": "standard", "exclude": ["NAME"], "include": ["HEALTH"]})
    assert not pol.allows("NAME")
    assert pol.allows("HEALTH")
    assert pol.allows("EMAIL")


def test_invalid_type_raises():
    with pytest.raises(P.PolicyError):
        P.parse({"include": ["NOTATYPE"]})
    with pytest.raises(P.PolicyError):
        P.parse({"profile": "nope"})


def test_exclude_name_keeps_names_but_catches_aws():
    # the binding V2-2 gate case
    text = "Priya Sharma deployed with AKIAIOSFODNN7EXAMPLE today"
    pol = P.parse({"profile": "standard", "exclude": ["NAME"]})
    out = redact_text("x", None, pol=pol)  # warm import
    out = redact_text(text, None, pol=pol)
    red = out["redacted_text"]
    assert "Priya Sharma" in red          # name left intact
    assert "AKIAIOSFODNN7EXAMPLE" not in red   # secret still caught
    assert "[API_KEY_1]" in red


def test_secrets_only_ignores_pii():
    text = "Priya Sharma priya@x.com key AKIAIOSFODNN7EXAMPLE"
    pol = P.parse({"profile": "secrets_only"})
    out = redact_text(text, None, pol=pol)
    assert "[API_KEY_1]" in out["redacted_text"]
    assert "priya@x.com" in out["redacted_text"]   # email not redacted
    assert "Priya Sharma" in out["redacted_text"]


def test_secret_mapping_withheld_by_default():
    text = "token AKIAIOSFODNN7EXAMPLE"
    out = redact_text(text, None, pol=P.parse({"profile": "secrets_only"}))
    # default RETURN_SECRET_MAPPING false -> secret value is None (withheld)
    key = out["entities"][0]["placeholder"]
    assert out["mapping"][key] is None
