"""Policy engine: which types get redacted, how, and what is never touched.

Profiles:
  secrets_only - Tier 1 machine secrets only.
  coding       - secrets + contact/financial/government identifiers, tuned
                 for coding assistants (no name/IP/date guessing inside code).
  logs         - secrets + identifiers that matter in log lines (emails,
                 phones, IPs, cards, ...), without the date / numeric-id
                 patterns that would fire on every timestamp.
  standard     - Tier 1 + all structured PII + NAME, ADDRESS (default).
  dpdp         - standard + quasi-identifiers (India DPDP Act 2023: any
                 data about an identifiable person, not only named ones).
  hipaa        - standard + the HIPAA Safe Harbor identifiers (MRN, health
                 plan ids, licenses, URLs, dates, ZIPs, ages over 89) +
                 quasi-identifiers. Diagnoses are NOT redacted: Safe Harbor
                 removes identifiers so the clinical content can be used.
  legal        - everything (eDiscovery production sets).
  strict       - everything, plus health keywords and org-confidential terms.

Policy-as-code: FIREWALL_POLICY_FILE points at a YAML file whose keys set the
deployment defaults (see policies/example.yaml):

  profile: dpdp
  include: [IP]
  exclude: [DOB]
  style: pseudonym          # placeholder | pseudonym | block | hash
  allow_values: [support@acme.com]
  allow_patterns: ['@example\\.(com|org)$']
  custom_terms: [Project Falcon]
  block: [PRIVATE_KEY]      # any hit -> the request is refused, not forwarded

A request may still pass {"profile","include","exclude"}; the file's
allowlist, custom terms and block list always apply (a client cannot opt out
of the organisation's blocking rules).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .phi import PHI_TYPES
from .quasi import QUASI_TYPES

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

ALL_TYPES = (TIER1_TYPES + TIER2_TYPES + TIER3_TYPES + KEYWORD_TYPES +
             PHI_TYPES + QUASI_TYPES)

_STANDARD = set(TIER1_TYPES) | set(TIER2_TYPES) | set(TIER3_TYPES)

PROFILES = {
    "secrets_only": set(TIER1_TYPES),
    "coding": set(TIER1_TYPES) | {"EMAIL", "PHONE", "CARD", "SSN", "ID",
                                  "IBAN", "UPI"},
    # log pipelines: no DOB/ACCOUNT/PLATE/PASSPORT/DEVICE_ID (timestamps and
    # numeric ids look like them) and no NAME guessing without the SLM
    "logs": set(TIER1_TYPES) | {"EMAIL", "PHONE", "IP", "MAC", "CARD", "SSN",
                                "ID", "IBAN", "UPI", "CRYPTO", "GPS"},
    "standard": set(_STANDARD),
    "dpdp": _STANDARD | set(QUASI_TYPES),
    "hipaa": _STANDARD | set(PHI_TYPES) | set(QUASI_TYPES),
    "legal": set(ALL_TYPES) - {"HEALTH"},
    "strict": set(ALL_TYPES),
}

STYLES = ("placeholder", "pseudonym", "block", "hash")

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
    style: str = "placeholder"
    allow_values: frozenset = frozenset()
    allow_patterns: tuple = ()          # compiled regexes
    custom_terms: tuple = ()
    block: frozenset = frozenset()

    def allows(self, t: str) -> bool:
        return t in self.types

    def allowlisted(self, value: str) -> bool:
        if value in self.allow_values:
            return True
        return any(p.search(value) for p in self.allow_patterns)

    def cache_key(self) -> tuple:
        return (tuple(sorted(self.types)), self.custom_terms,
                tuple(sorted(self.allow_values)),
                tuple(p.pattern for p in self.allow_patterns))

    def as_dict(self) -> dict:
        return {"profile": self.profile, "types": sorted(self.types),
                "include": list(self.include), "exclude": list(self.exclude),
                "style": self.style, "block": sorted(self.block),
                "allow_values": len(self.allow_values),
                "allow_patterns": [p.pattern for p in self.allow_patterns],
                "custom_terms": len(self.custom_terms)}


@dataclass
class FileDefaults:
    profile: str = "standard"
    include: tuple = ()
    exclude: tuple = ()
    style: str = "placeholder"
    allow_values: frozenset = frozenset()
    allow_patterns: tuple = ()
    custom_terms: tuple = ()
    block: frozenset = frozenset()
    source: str | None = None
    extra: dict = field(default_factory=dict)


def _check_types(names, where):
    for t in names:
        if t not in ALL_TYPES:
            raise PolicyError(f"unknown type {t!r} in {where}")


def load_file(path: str | None) -> FileDefaults:
    """Parse a policy YAML file. Missing path -> built-in defaults. A file
    that exists but is invalid raises PolicyError: a broken policy must stop
    the firewall from starting, never silently weaken it."""
    if not path:
        return FileDefaults()
    import yaml
    try:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except FileNotFoundError as e:
        raise PolicyError(f"policy file not found: {path}") from e
    except yaml.YAMLError as e:
        raise PolicyError(f"policy file is not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise PolicyError("policy file must be a mapping")
    known = {"profile", "include", "exclude", "style", "allow_values",
             "allow_patterns", "custom_terms", "block"}
    unknown = set(raw) - known
    if unknown:
        raise PolicyError(f"unknown policy keys: {sorted(unknown)}")
    profile = raw.get("profile", "standard")
    if profile not in PROFILES:
        raise PolicyError(f"unknown profile {profile!r} in {path}")
    include = tuple(raw.get("include") or ())
    exclude = tuple(raw.get("exclude") or ())
    block = tuple(raw.get("block") or ())
    _check_types(include + exclude + block, path)
    style = raw.get("style", "placeholder")
    if style not in STYLES:
        raise PolicyError(f"unknown style {style!r} in {path}")
    try:
        pats = tuple(re.compile(p) for p in (raw.get("allow_patterns") or ()))
    except re.error as e:
        raise PolicyError(f"bad allow_patterns regex: {e}") from e
    return FileDefaults(
        profile=profile, include=include, exclude=exclude, style=style,
        allow_values=frozenset(str(v) for v in raw.get("allow_values") or ()),
        allow_patterns=pats,
        custom_terms=tuple(str(t) for t in raw.get("custom_terms") or ()),
        block=frozenset(block), source=path)


DEFAULTS = load_file(os.environ.get("FIREWALL_POLICY_FILE"))


def set_defaults(d: FileDefaults):
    """Swap the deployment defaults (used by tests and the CLI --policy)."""
    global DEFAULTS
    DEFAULTS = d


def parse(spec: dict | None) -> Policy:
    """Build a Policy from a request spec layered over the file defaults.
    Raises PolicyError (-> 400)."""
    d = DEFAULTS
    spec = spec or {}
    if not isinstance(spec, dict):
        raise PolicyError("policy must be an object")
    has_profile = "profile" in spec
    profile = spec.get("profile", d.profile)
    if profile not in PROFILES:
        raise PolicyError(f"unknown profile {profile!r}")
    include = tuple(spec.get("include", []) or [])
    exclude = tuple(spec.get("exclude", []) or [])
    _check_types(include + exclude, "request")
    if not has_profile:
        # no explicit profile: the file's include/exclude refine its profile
        include = d.include + include
        exclude = d.exclude + exclude
    style = spec.get("style", d.style)
    if style not in STYLES:
        raise PolicyError(f"unknown style {style!r}")
    types = set(PROFILES[profile])
    types |= set(include)
    types -= set(exclude)
    # blocked types are always detected, otherwise they could not be blocked
    types |= set(d.block)
    if d.custom_terms:
        types.add("CUSTOM")
    return Policy(profile, types, include, exclude, style=style,
                  allow_values=d.allow_values, allow_patterns=d.allow_patterns,
                  custom_terms=d.custom_terms, block=d.block)


def load_terms() -> list:
    """Health keyword list for the strict profile (whole-word match)."""
    try:
        with open(_HEALTH_FILE, encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    except FileNotFoundError:
        return []


_TERMS = None


def detect_terms(text: str, custom_terms=None, health: bool = True) -> list:
    """Whole-word matches of health / custom terms. Emits entities of type
    HEALTH (built-in list) or CUSTOM (organisation-provided)."""
    global _TERMS
    if _TERMS is None:
        _TERMS = load_terms()
    out = []
    groups = [(list(custom_terms or []), "CUSTOM")]
    if health:
        groups.insert(0, (_TERMS, "HEALTH"))
    for terms, typ in groups:
        for term in terms:
            for m in re.finditer(r"\b" + re.escape(term) + r"\b", text, re.I):
                out.append({"type": typ, "start": m.start(), "end": m.end(),
                            "value": m.group(0)})
    return out
