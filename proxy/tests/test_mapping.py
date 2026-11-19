"""Mapping / numbering / restore unit tests (docs/SPEC.md Section 12 / 9.2)."""

import random
import string

from proxy import mapping
from proxy.validator import validate


def _ent(t, s, e, v):
    return {"type": t, "start": s, "end": e, "value": v}


def test_repeated_entity_same_index():
    S = "Ravi Kumar and Ravi Kumar again"
    ents = [_ent("NAME", 0, 10, "Ravi Kumar"),
            _ent("NAME", 15, 25, "Ravi Kumar")]
    redacted, numbered, mp = mapping.build(S, ents)
    assert numbered[0]["placeholder"] == "[NAME_1]"
    assert numbered[1]["placeholder"] == "[NAME_1]"
    assert mp == {"[NAME_1]": "Ravi Kumar"}
    assert redacted == "[NAME_1] and [NAME_1] again"


def test_distinct_entities_distinct_indices():
    S = "Ann Lee met Bob Fox"
    ents = [_ent("NAME", 0, 7, "Ann Lee"), _ent("NAME", 12, 19, "Bob Fox")]
    _, numbered, mp = mapping.build(S, ents)
    assert numbered[0]["placeholder"] == "[NAME_1]"
    assert numbered[1]["placeholder"] == "[NAME_2]"
    assert mp == {"[NAME_1]": "Ann Lee", "[NAME_2]": "Bob Fox"}


def test_restore_is_inverse_on_50_generated_cases():
    rng = random.Random(1)
    for _ in range(50):
        parts, ents, cursor = [], [], 0
        n = rng.randint(1, 5)
        for _i in range(n):
            lit = "".join(rng.choice(string.ascii_lowercase + " ,.")
                          for _ in range(rng.randint(1, 8)))
            parts.append(lit); cursor += len(lit)
            val = "".join(rng.choice(string.ascii_uppercase + string.digits)
                          for _ in range(rng.randint(3, 10)))
            typ = rng.choice(["NAME", "PHONE", "EMAIL", "ID"])
            ents.append(_ent(typ, cursor, cursor + len(val), val))
            parts.append(val); cursor += len(val)
        tail = "".join(rng.choice(string.ascii_lowercase)
                       for _ in range(rng.randint(0, 5)))
        parts.append(tail)
        S = "".join(parts)
        redacted, _, mp = mapping.build(S, ents)
        assert mapping.restore(redacted, mp) == S


def test_restore_leaves_unknown_placeholders_alone():
    mp = {"[NAME_1]": "Ann Lee"}
    text = "[NAME_1] and [PHONE_9] stay"
    assert mapping.restore(text, mp) == "Ann Lee and [PHONE_9] stay"


def test_overlapping_placeholder_names():
    # [NAME_1] must not shadow [NAME_12]
    mp = {}
    for i in range(1, 15):
        mp[f"[NAME_{i}]"] = f"Person{i}"
    text = "[NAME_12] then [NAME_1] then [NAME_2]"
    assert mapping.restore(text, mp) == "Person12 then Person1 then Person2"


def test_restore_inverts_validated_output():
    S = "Priya Sharma emailed priya@x.com and Priya Sharma called."
    R = "[NAME] emailed [EMAIL] and [NAME] called."
    res = validate(S, R)
    assert res.ok
    redacted, _, mp = mapping.build(S, res.entities)
    # same name twice -> one placeholder
    assert mp == {"[NAME_1]": "Priya Sharma", "[EMAIL_1]": "priya@x.com"}
    assert mapping.restore(redacted, mp) == S
