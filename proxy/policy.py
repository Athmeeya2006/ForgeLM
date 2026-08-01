"""Policy engine (V2 Section 3): which types get redacted, per request.

Profiles:
  secrets_only - Tier 1 machine secrets only.
  standard     - Tier 1 + all structured PII + NAME, ADDRESS (default).
  strict       - everything, plus health keywords and optional org-confidential
                 terms (matched as whole words, emitted as type HEALTH / CUSTOM).
A request may pass {"profile","include","exclude"} to adjust per type.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

# Tier 1 (machine secrets) - never routed through the SLM.
TIER1_TYPES = ("API_KEY", "SECRET", "PRIVATE_KEY", "JWT", "PASSWORD",
               "CONN_STRING", "WEBHOOK")
# Tier 2 (rigid-format identifiers), V1 structured + V2 additions.
TIER2_TYPES = ("PHONE", "EMAIL", "ACCOUNT", "CARD", "SSN", "DOB", "ID",
               "IP", "MAC", "DEVICE_ID", "IBAN", "UPI", "CRYPTO", "GPS",
               "PLATE", "PASSPORT")
# Tier 3 (contextual, SLM + best-effort regex).
TIER3_TYPES = ("NAME", "ADDRESS")
# Keyword-driven (strict profile only).
KEYWORD_TYPES = ("HEALTH", "CUSTOM")

ALL_TYPES = TIER1_TYPES + TIER2_TYPES + TIER3_TYPES + KEYWORD_TYPES

PROFILES = {
    "secrets_only": set(TIER1_TYPES),
    "standard": set(TIER1_TYPES) | set(TIER2_TYPES) | set(TIER3_TYPES),
    "strict": set(ALL_TYPES),
}

RETURN_SECRET_MAPPING = os.environ.get("RETURN_SECRET_MAPPING", "false").lower() \
    in ("1", "true", "yes")

_HEALTH_FILE = os.path.join(os.path.dirname(__file__), "policies", "health_terms.txt")


class PolicyError(ValueError):
    pass


@dataclass
class Policy:
    profile: str
    types: set          # effective set of types to redact
    include: tuple = ()
    exclude: tuple = ()

    def allows(self, t: str) -> bool:
        return t in self.types

    def as_dict(self) -> dict:
        return {"profile": self.profile, "types": sorted(self.types),
                "include": list(self.include), "exclude": list(self.exclude)}


def parse(spec: dict | None) -> Policy:
    """Build a Policy from a request spec. Raises PolicyError (-> 400)."""
    spec = spec or {}
    profile = spec.get("profile", "standard")
    if profile not in PROFILES:
        raise PolicyError(f"unknown profile {profile!r}")
    include = tuple(spec.get("include", []) or [])
    exclude = tuple(spec.get("exclude", []) or [])
    for t in include + exclude:
        if t not in ALL_TYPES:
            raise PolicyError(f"unknown type {t!r}")
    types = set(PROFILES[profile])
    types |= set(include)
    types -= set(exclude)
    return Policy(profile, types, include, exclude)


def load_terms() -> list:
    """Health keyword list for the strict profile (whole-word match)."""
    try:
        with open(_HEALTH_FILE, encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    except FileNotFoundError:
        return []


_TERMS = None


def detect_terms(text: str, custom_terms=None) -> list:
    """Whole-word matches of health / custom terms (strict profile). Emits
    entities of type HEALTH (built-in list) or CUSTOM (user-provided)."""
    global _TERMS
    if _TERMS is None:
        _TERMS = load_terms()
    out = []
    for terms, typ in ((_TERMS, "HEALTH"), (list(custom_terms or []), "CUSTOM")):
        for term in terms:
            for m in re.finditer(r"\b" + re.escape(term) + r"\b", text, re.I):
                out.append({"type": typ, "start": m.start(), "end": m.end(),
                            "value": m.group(0)})
    return out
