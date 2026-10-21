"""Streaming restore: a placeholder split anywhere across chunks must come out
restored, and no partial placeholder may ever be emitted."""

from __future__ import annotations

import json
import random

from proxy import mapping
from proxy.stream_restore import StreamRestorer

MP = {"[NAME_1]": "Priya Sharma", "[NAME_12]": "Rahul Verma",
      "[EMAIL_1]": "priya@x.com", "[API_KEY_1]": None}


def _run(chunks, mp=MP, json_escape=False):
    r = StreamRestorer(mp, json_escape=json_escape)
    out = [r.feed(c) for c in chunks]
    out.append(r.flush())
    return out


def test_split_placeholder_every_position():
    text = "Hi [NAME_1], mail [EMAIL_1] and [NAME_12] now"
    want = mapping.restore(text, MP)
    for i in range(1, len(text)):
        outs = _run([text[:i], text[i:]])
        assert "".join(outs) == want
        # nothing emitted mid-way may contain a dangling partial placeholder
        assert "[NAM" not in outs[0] or "[NAME_1]" in text[:i]


def test_random_chunking_matches_batch_restore():
    rng = random.Random(7)
    text = ("[NAME_1] wrote to [EMAIL_1]. [NAME_12] replied; [NAME_1] again. "
            "Key [API_KEY_1] stays. Unknown [NAME_9] stays.") * 3
    want = mapping.restore(text, MP)
    for _ in range(300):
        cuts = sorted(rng.sample(range(1, len(text)), rng.randint(1, 25)))
        chunks = [text[a:b] for a, b in zip([0] + cuts, cuts + [len(text)])]
        assert "".join(_run(chunks)) == want


def test_one_char_at_a_time():
    text = "x[NAME_12]y[NAME_1]z"
    assert "".join(_run(list(text))) == "xRahul VermayPriya Sharmaz"


def test_withheld_secret_never_restored():
    assert "".join(_run(["key [API_", "KEY_1] end"])) == "key [API_KEY_1] end"


def test_pseudonym_keys_respect_word_boundaries():
    mp = {"Anita Rao": "Priya Sharma", "Anita": "Priya"}
    text = "Anita Rao met Anitas and Anita."
    want = "Priya Sharma met Anitas and Priya."
    assert mapping.restore(text, mp) == want
    for i in range(1, len(text)):
        assert "".join(_run([text[:i], text[i:]], mp)) == want


def test_json_escape_mode_keeps_json_valid():
    mp = {"[NAME_1]": 'Pri"ya \\ Sharma'}
    frag = '{"to": "[NAME_1]", "n": 1}'
    for i in range(1, len(frag)):
        s = "".join(_run([frag[:i], frag[i:]], mp, json_escape=True))
        assert json.loads(s)["to"] == 'Pri"ya \\ Sharma'


def test_no_mapping_is_passthrough():
    assert _run(["abc", "[NAME_1]"], {}) == ["abc", "[NAME_1]", ""]
