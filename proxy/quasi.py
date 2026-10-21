"""Quasi-identifiers: text that names nobody yet identifies someone.

"The CFO of Acme who had the heart attack last week" contains no name, phone
or email, so every pattern detector (ours and Presidio's) passes it through,
but anyone at Acme knows who it is. GDPR and the DPDP Act both treat
"identifiable" people as personal data, not only named ones.

This is a rule layer, not the SLM: it flags a UNIQUE ROLE anchored to a
specific organisation or group ("the CFO of Acme", "our only female engineer",
"the head of cardiology at City Hospital") when the same sentence also carries
a SENSITIVE ATTRIBUTE (health, legal, financial, employment, family events).
The role phrase becomes a QUASI span, so the cloud model sees "[QUASI_1] who
had the heart attack" and can still help without learning who it is.

Requiring both halves keeps precision high: "the CEO of Acme announced Q3
results" is public, ordinary text and passes through. Recall is best-effort and
documented as such.
"""

from __future__ import annotations

import re

QUASI_TYPES = ("QUASI",)

_ROLES = (
    r"CEO|CFO|CTO|COO|CIO|CISO|CMO|VP|SVP|EVP|president|vice[- ]president|"
    r"chair(?:man|woman|person)?|founder|co-?founder|owner|director|"
    r"managing director|head|manager|team lead|lead|principal|dean|provost|"
    r"superintendent|headmaster|headmistress|coach|captain|"
    r"mayor|governor|senator|minister|MLA|MP|councillor|councilor|judge|"
    r"sheriff|chief|commissioner|pastor|priest|imam|rabbi|"
    r"doctor|surgeon|nurse|teacher|professor|engineer|accountant|"
    r"receptionist|intern|janitor|driver|treasurer|secretary|partner")

# "the CFO of Acme", "the head of cardiology at City Hospital",
# "our only female engineer", "the only Black partner at the firm"
# Article and role words are case-insensitive; the organisation must be
# capitalised (case-sensitive), so "of Acme who had" stops at "Acme".
_ROLE_OF = re.compile(
    r"\b(?i:the|our|their|its|his|her|a|an)\s+"
    r"(?:(?i:only|sole|first|new|former|current|interim|acting|youngest|oldest)\s+)?"
    r"(?:[A-Za-z-]+\s+){0,2}?"
    r"(?i:" + _ROLES + r")"
    r"(?:\s+of\s+[a-z][a-z-]+)?"
    r"\s+(?:at|of|in|for|from)\s+"
    r"(?:the\s+)?[A-Z][A-Za-z&.'-]*(?:\s+[A-Z][A-Za-z&.'-]*){0,4}")
_ONLY = re.compile(
    r"\b(?i:the|our|their)\s+(?i:only|sole)\s+(?:[A-Za-z-]+\s+){0,3}?"
    r"(?i:" + _ROLES + r"|person|woman|man|employee|member|student|patient|"
    r"resident|tenant|parent)"
    r"(?:\s+(?:at|on|in|of|from)\s+(?:the|our|this|my)?\s*"
    r"(?:[A-Z][A-Za-z&.'-]*(?:\s+[A-Z][A-Za-z&.'-]*){0,3}|[a-z]+))?")

_SENSITIVE = re.compile(
    r"\b(?:heart attack|stroke|cancer|tumou?r|chemo(?:therapy)?|diagnos\w+|"
    r"HIV|AIDS|pregnan\w+|miscarriage|abortion|rehab\w*|addict\w*|overdose|"
    r"depress\w+|anxiety|bipolar|schizophren\w+|suicid\w+|psychiatr\w+|"
    r"therapy|surgery|hospitali[sz]ed|ICU|disabilit\w+|STD|STI|"
    r"arrest\w*|charged|convicted|DUI|lawsuit|sued|indicted|probation|"
    r"harass\w+|assault\w*|affair|divorc\w+|custody|"
    r"fired|laid off|terminated|disciplin\w+|demoted|PIP|"
    r"bankrupt\w*|debt|loan default|foreclos\w+|salary|"
    r"sexual orientation|gay|lesbian|transgender|religio\w+|caste)\b", re.I)

_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")


def detect(text: str) -> list:
    """QUASI entities [{type,start,end,value}] for role phrases that share a
    sentence with a sensitive attribute."""
    out = []
    for sm in _SENTENCE.finditer(text):
        sent = sm.group(0)
        if not _SENSITIVE.search(sent):
            continue
        base = sm.start()
        taken = []
        for rx in (_ROLE_OF, _ONLY):
            for m in rx.finditer(sent):
                s, e = base + m.start(), base + m.end()
                if any(s < te and ts < e for ts, te in taken):
                    continue
                val = text[s:e].rstrip(" ,;:")
                e = s + len(val)
                taken.append((s, e))
                out.append({"type": "QUASI", "start": s, "end": e, "value": val})
    out.sort(key=lambda e: e["start"])
    return out
