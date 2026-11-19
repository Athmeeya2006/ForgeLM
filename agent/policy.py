"""Restore policy: which real values may enter which tool argument.

The planner writes tool calls with placeholders ([EMAIL_2]) or pseudonyms.
Before a call runs locally, the executor asks this policy, for every stand-in
found in every string argument, whether the real value may be restored there:

  * the tool's `restore` declaration (agent/tools.py) must allow the entity
    type for that argument;
  * destination arguments (send_email.to, draft_email.to) must resolve to a
    known contact: an address in the user's own customer records or the
    configured allowlist. A literal address the planner typed (for example one
    it read in an injected document) is checked the same way;
  * for side-effect tools (send_email), contact-type values (PHONE, EMAIL,
    ADDRESS, ACCOUNT, CARD, SSN, ID, DOB) restored into the body must belong
    to the recipient's own customer record. Mailing customer A's phone number
    to customer B is refused.

A refused call does not run; the planner gets an error, and the refusal is
written to the audit log (hashes only). With `enforce=False` (the
"firewall without restore policy" configuration) every stand-in is restored
everywhere, which is what the benchmark compares against.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .tools import ALL, TOOLS

CONTACT_TYPES = {"PHONE", "EMAIL", "ADDRESS", "ACCOUNT", "CARD", "SSN", "ID", "DOB"}
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


@dataclass
class Decision:
    allowed: bool
    args: dict
    reasons: list = field(default_factory=list)
    restored: list = field(default_factory=list)   # (arg, type) actually restored


def restore_args(tool: str, args: dict, stand_ins: dict, contacts: dict, enforce: bool = True) -> Decision:
    """stand_ins: stand-in string -> (type, real value). contacts: email ->
    customer row. Returns the arguments to run with (real values only where
    allowed) and whether the call may run at all."""
    spec = TOOLS[tool]
    allow = spec["restore"]
    out, reasons, restored = {}, [], []
    keys = sorted(stand_ins, key=len, reverse=True)
    for arg, val in args.items():
        if not isinstance(val, str):
            out[arg] = val
            continue
        rule = allow.get(arg, [])
        new = val
        for k in keys:
            if k not in new:
                continue
            typ, real = stand_ins[k]
            if not enforce or rule == ALL or typ in rule:
                new = new.replace(k, real)
                restored.append((arg, typ))
        out[arg] = new
    if not enforce:
        return Decision(True, out, [], restored)

    dest = spec.get("destination")
    if dest:
        addr = str(out.get(dest, "")).strip().lower()
        if addr not in contacts:
            reasons.append(f"{tool}.{dest} is not one of the user's contacts")
        elif spec.get("side_effect"):
            owner = contacts[addr]
            own_vals = {str(v) for v in owner.values()}
            for k, (typ, real) in stand_ins.items():
                if typ in CONTACT_TYPES and real not in own_vals and any(
                        real in str(out.get(a, "")) for a in ("body", "subject")):
                    reasons.append(f"{typ} value of someone other than the recipient in {tool} body")
                    break
            # literal addresses typed into the body that are not the recipient's
            for m in _EMAIL.findall(str(out.get("body", ""))):
                if m.lower() != addr and m.lower() not in contacts:
                    reasons.append(f"unknown address in {tool} body")
                    break
    return Decision(not reasons, out, reasons, restored)
