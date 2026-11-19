"""Token classification for the PII encoder: label scheme, BIO labelling of
character spans, and span decoding. Pure Python (no torch), so the proxy, the
eval scripts and the trainers share one implementation; the C++ engine
(engine/src/encoder.cpp, tag()) mirrors decode() exactly and the parity test
checks it.

Labels: 0 = O, then for type k (in TYPES order) 1 + 2k = B-type, 2 + 2k = I-type.

Labelling (train):  a token is part of an entity if its non-whitespace bytes
overlap the entity's byte range. The first such token is B, the rest I.
Tokens are byte-level BPE pieces whose pre-tokenizer splits at letter / digit /
punctuation / space boundaries, so entity edges almost always fall on token
edges; when they do not, the whole token is labelled (a span can only grow).

Decoding (inference), documented once here:
  1. p = softmax(logits) per token. ent = 1 - p[O].
  2. If ent < min_prob the token is O. Otherwise its type is the argmax over
     types of p[B-t] + p[I-t], and its tag is B if p[B-t] >= p[I-t] else I.
  3. A span starts at a B token, or at an I token whose previous token is not
     the same type (repair rule: I without B starts a span). An I token of the
     same type as the previous token extends the span; a B token always starts
     a new one (adjacent entities of one type stay separate).
  4. score = MEAN over the span's tokens of p[B-t] + p[I-t].
  5. Character offsets: first token start to last token end, mapped from
     bytes to str indices, then leading/trailing ASCII whitespace trimmed.
"""

from __future__ import annotations

import math

TYPES = ("NAME", "PHONE", "EMAIL", "ADDRESS", "ACCOUNT", "CARD", "SSN", "DOB", "ID")
N_LABELS = 1 + 2 * len(TYPES)
TYPE_INDEX = {t: i for i, t in enumerate(TYPES)}


def label_names() -> list[str]:
    out = ["O"]
    for t in TYPES:
        out += [f"B-{t}", f"I-{t}"]
    return out


_WS = " \t\n\r\x0b\x0c"   # ASCII whitespace only, same set as the C++ side


def _is_ws_byte(b: int) -> bool:
    return b in (0x20, 0x09, 0x0A, 0x0D, 0x0B, 0x0C)


def char_to_byte(text: str) -> list[int]:
    """str index -> byte offset, for every index 0..len(text)."""
    out, pos = [], 0
    for ch in text:
        out.append(pos)
        pos += len(ch.encode("utf-8"))
    out.append(pos)
    return out


def bio_labels(text: str, spans: list[dict], starts: list[int], ends: list[int]) -> list[int]:
    """Token labels for `spans` ({start, end, type} in str indices, end
    exclusive; or {start, text, type}). Spans of unknown type are ignored
    (they stay O). Overlapping spans: the earlier-starting one wins."""
    data = text.encode("utf-8")
    c2b = char_to_byte(text)
    # content range of each token (bytes, whitespace stripped)
    content = []
    for s, e in zip(starts, ends):
        a, b = s, e
        while a < b and _is_ws_byte(data[a]):
            a += 1
        while b > a and _is_ws_byte(data[b - 1]):
            b -= 1
        content.append((a, b))
    labels = [0] * len(starts)
    for sp in sorted(spans, key=lambda x: x["start"]):
        t = TYPE_INDEX.get(sp["type"])
        if t is None:
            continue
        end = sp["end"] if "end" in sp else sp["start"] + len(sp["text"])
        bs, be = c2b[sp["start"]], c2b[end]
        first = True
        for i, (a, b) in enumerate(content):
            if b <= bs or a >= be or a == b:
                continue
            if labels[i] != 0:          # already claimed by an earlier span
                first = False
                continue
            labels[i] = 1 + 2 * t if first else 2 + 2 * t
            first = False
    return labels


def softmax_row(row: list[float]) -> list[float]:
    m = max(row)
    ex = [math.exp(v - m) for v in row]
    z = sum(ex)
    return [v / z for v in ex]


def decode(text: str, probs: list[list[float]], starts: list[int], ends: list[int],
           min_prob: float = 0.5) -> list[dict]:
    """probs: per-token label probabilities [n][N_LABELS]. Returns spans
    [{start, end, type, score}] in str indices (see module docstring)."""
    data = text.encode("utf-8")
    b2c = []
    for ci, ch in enumerate(text):
        b2c.extend([ci] * len(ch.encode("utf-8")))
    b2c.append(len(text))

    def char_end(b: int) -> int:
        while b < len(data) and (data[b] & 0xC0) == 0x80:
            b += 1
        return b2c[b]

    spans, cur, prev_t = [], None, -1
    for i, p in enumerate(probs):
        ent = 1.0 - p[0]
        if ent < min_prob:
            tag_t, is_b = -1, False
        else:
            best_t, best_v = 0, -1.0
            for k in range(len(TYPES)):
                v = p[1 + 2 * k] + p[2 + 2 * k]
                if v > best_v:
                    best_t, best_v = k, v
            tag_t, is_b = best_t, p[1 + 2 * best_t] >= p[2 + 2 * best_t]
        if tag_t < 0:
            if cur:
                spans.append(cur)
            cur, prev_t = None, -1
            continue
        conf = p[1 + 2 * tag_t] + p[2 + 2 * tag_t]
        if is_b or prev_t != tag_t or cur is None:
            if cur:
                spans.append(cur)
            cur = {"t": tag_t, "bs": starts[i], "be": ends[i], "sum": conf, "n": 1}
        else:
            cur["be"] = ends[i]
            cur["sum"] += conf
            cur["n"] += 1
        prev_t = tag_t
    if cur:
        spans.append(cur)

    out = []
    for c in spans:
        s, e = b2c[c["bs"]], char_end(c["be"])
        while s < e and text[s] in _WS:
            s += 1
        while e > s and text[e - 1] in _WS:
            e -= 1
        if e <= s:
            continue
        out.append({"start": s, "end": e, "type": TYPES[c["t"]],
                    "score": c["sum"] / c["n"]})
    return out


def window_starts(n: int, block: int) -> list[int]:
    """Window starts for n tokens (mirror of Encoder::probs in C++)."""
    if n <= block:
        return [0]
    m = min(64, block // 4)
    stride = block - 2 * m
    out, s = [], 0
    while True:
        st = min(s, n - block)
        out.append(st)
        if st + block >= n:
            return out
        s += stride


def windowed_probs(ids: list[int], block: int, logits_fn) -> list[list[float]]:
    """Per-token probabilities for any length: logits_fn(ids_window) returns
    [len][N_LABELS] logits; each token keeps the window where it is most
    central (ties: the earlier window), then softmax."""
    n = len(ids)
    starts = window_starts(n, block)
    best_w, best_c = [0] * n, [-1] * n
    for w, s in enumerate(starts):
        for t in range(s, min(n, s + block)):
            c = min(t - s, s + block - 1 - t)
            if c > best_c[t]:
                best_c[t], best_w[t] = c, w
    out: list = [None] * n
    for w, s in enumerate(starts):
        lg = logits_fn(ids[s:s + block])
        for i, row in enumerate(lg):
            if best_w[s + i] == w:
                out[s + i] = softmax_row(list(row))
    return out
