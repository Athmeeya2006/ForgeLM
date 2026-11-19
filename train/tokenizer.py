"""Tokenizers: byte-level (v1) and from-scratch byte-level BPE (v2).

v2 is a GPT-2-style byte-level BPE written from scratch:
  - Pre-tokenizer: a hand-written scanner (NO regex) so the C++ side can mirror
    it line-for-line. Semantics match GPT-2's pattern for ASCII text:
    ` ?[letters]+ | ?[digits]+ | ?[punct]+ | whitespace-run` where a whitespace
    run followed by a word donates its last space to that word.
  - 256 base byte tokens + learned merges. Merge i creates token id 256+i, so
    the vocab is fully derived from the merge list (single source of truth).
  - Special tokens occupy the top ids (we use one: <|endoftext|>).

Artifact: `tokenizer.bin` (spec in docs/WEIGHT_FORMAT.md, magic 'FLT1'). The
C++ loader rebuilds the id->bytes table from the merges at load time.
"""

from __future__ import annotations

import struct

ENDOFTEXT = "<|endoftext|>"


# ---------------------------------------------------------------------------
# v1 - byte-level identity (kept for old configs)
# ---------------------------------------------------------------------------

class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# v2 - byte-level BPE
# ---------------------------------------------------------------------------

def _is_alpha(b: int) -> bool:
    return (0x41 <= b <= 0x5A) or (0x61 <= b <= 0x7A) or b >= 0x80

def _is_digit(b: int) -> bool:
    return 0x30 <= b <= 0x39

def _is_space(b: int) -> bool:
    return b in (0x20, 0x09, 0x0A, 0x0D, 0x0B, 0x0C)


def pretokenize(data: bytes) -> list[bytes]:
    """Split utf-8 bytes into pre-tokens. Mirrored exactly in C++ tokenizer.cpp.

    Non-ASCII bytes (>= 0x80) are treated as letters so multi-byte utf-8 chars
    stay inside word chunks. TinyStories is essentially pure ASCII anyway.
    """
    out: list[bytes] = []
    n = len(data)
    i = 0
    while i < n:
        c = data[i]
        # optional single leading space attached to a word/number/punct chunk
        lead = 1 if (c == 0x20 and i + 1 < n) else 0
        k = i + lead
        d = data[k] if k < n else 0
        if k < n and _is_alpha(d):
            j = k
            while j < n and _is_alpha(data[j]):
                j += 1
            out.append(data[i:j]); i = j
        elif k < n and _is_digit(d):
            j = k
            while j < n and _is_digit(data[j]):
                j += 1
            out.append(data[i:j]); i = j
        elif k < n and not _is_space(d):
            j = k
            while j < n and not _is_space(data[j]) and not _is_alpha(data[j]) \
                    and not _is_digit(data[j]):
                j += 1
            out.append(data[i:j]); i = j
        else:
            # whitespace run; donate a trailing ' ' to the next chunk if any
            j = i
            while j < n and _is_space(data[j]):
                j += 1
            if j < n and data[j - 1] == 0x20:
                # j-1 > i always holds: a lone ' ' before a word was consumed
                # by the lead-space branch above, so this run has length >= 2
                out.append(data[i:j - 1])
                i = j - 1  # the ' ' is re-scanned as the next chunk's lead
            else:
                out.append(data[i:j]); i = j
    return out


def byte_to_char(text: str) -> list[int]:
    """Map every byte offset 0..len(utf8) to a str index. A byte inside a
    multi-byte character maps to that character's index (so a span start
    rounds down); callers round span ends up with byte_to_char_end()."""
    out = []
    for ci, ch in enumerate(text):
        out.extend([ci] * len(ch.encode("utf-8")))
    out.append(len(text))
    return out


def byte_to_char_end(b2c: list[int], text_bytes: bytes, b: int) -> int:
    """str index for an exclusive byte END: rounds up past a split character."""
    while b < len(text_bytes) and (text_bytes[b] & 0xC0) == 0x80:
        b += 1
    return b2c[b]


class BPETokenizer:
    """Byte-level BPE. train() -> encode()/decode() -> save()/load()."""

    def __init__(self):
        self.merges: list[tuple[int, int]] = []      # merge i -> id 256+i
        self.ranks: dict[tuple[int, int], int] = {}  # pair -> merge index
        self.vocab: list[bytes] = [bytes([i]) for i in range(256)]
        self.special: dict[str, int] = {}
        self._cache: dict[bytes, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special)

    @property
    def eot_id(self) -> int:
        return self.special[ENDOFTEXT]

    # -- training ----------------------------------------------------------

    def train(self, text: str, vocab_size: int,
              specials: tuple[str, ...] = (ENDOFTEXT,), verbose: bool = False):
        n_merges = vocab_size - 256 - len(specials)
        assert n_merges > 0, "vocab_size too small"
        data = text.encode("utf-8")

        # word frequency table over pre-tokens
        freq: dict[bytes, int] = {}
        for w in pretokenize(data):
            freq[w] = freq.get(w, 0) + 1
        words: list[list[int]] = [list(w) for w in freq]
        counts: list[int] = list(freq.values())

        # pair counts + reverse index (which words contain a pair)
        pair_n: dict[tuple[int, int], int] = {}
        pair_w: dict[tuple[int, int], set[int]] = {}
        for wi, w in enumerate(words):
            c = counts[wi]
            for a, b in zip(w, w[1:]):
                pair_n[(a, b)] = pair_n.get((a, b), 0) + c
                pair_w.setdefault((a, b), set()).add(wi)

        for m in range(n_merges):
            if not pair_n:
                break
            # deterministic: max count, ties -> smallest pair ids
            best = min(pair_n, key=lambda p: (-pair_n[p], p))
            new_id = 256 + m
            self.merges.append(best)
            self.ranks[best] = m
            self.vocab.append(self.vocab[best[0]] + self.vocab[best[1]])
            if verbose and (m % 256 == 0 or m == n_merges - 1):
                print(f"  merge {m+1}/{n_merges}: {best} -> {new_id} "
                      f"({self.vocab[new_id]!r}, count {pair_n[best]})")

            for wi in list(pair_w.get(best, ())):
                w, c = words[wi], counts[wi]
                # remove this word's old pair contributions
                for a, b in zip(w, w[1:]):
                    pair_n[(a, b)] -= c
                    if pair_n[(a, b)] <= 0:
                        del pair_n[(a, b)]
                    s = pair_w.get((a, b))
                    if s is not None:
                        s.discard(wi)
                        if not s:
                            del pair_w[(a, b)]
                # apply the merge
                nw, j = [], 0
                while j < len(w):
                    if j + 1 < len(w) and (w[j], w[j + 1]) == best:
                        nw.append(new_id); j += 2
                    else:
                        nw.append(w[j]); j += 1
                words[wi] = nw
                # add back new contributions
                for a, b in zip(nw, nw[1:]):
                    pair_n[(a, b)] = pair_n.get((a, b), 0) + c
                    pair_w.setdefault((a, b), set()).add(wi)

        for i, s in enumerate(specials):
            self.special[s] = len(self.vocab) + i
        self._cache.clear()

    # -- encode / decode ----------------------------------------------------

    def _bpe(self, chunk: bytes) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk)
        while len(ids) > 1:
            # find the pair with the lowest merge rank (same loop in C++)
            best_rank, best_i = None, -1
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_rank is None:
                break
            a, b = ids[best_i], ids[best_i + 1]
            ids = ids[:best_i] + [256 + best_rank] + ids[best_i + 2:]
        if len(chunk) < 32:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        """Encode ordinary text (no special-token parsing)."""
        out: list[int] = []
        for chunk in pretokenize(text.encode("utf-8")):
            out.extend(self._bpe(chunk))
        return out

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[int], list[int]]:
        """Plain encode plus per-token BYTE offsets (starts, ends) into
        text.encode('utf-8'). Tokens concatenate back to the input, so offsets
        are the running sum of token byte lengths. Mirrored in C++
        (BPETokenizer::encode_with_offsets). Use byte_to_char() for str
        indices."""
        ids = self.encode(text)
        starts, ends, pos = [], [], 0
        for t in ids:
            starts.append(pos)
            pos += len(self.vocab[t])
            ends.append(pos)
        return ids, starts, ends

    def encode_with_specials(self, text: str) -> list[int]:
        """Encode text where literal special-token strings become their ids."""
        out: list[int] = []
        rest = text
        while rest:
            best_pos, best_s = None, None
            for s in self.special:
                p = rest.find(s)
                if p != -1 and (best_pos is None or p < best_pos):
                    best_pos, best_s = p, s
            if best_pos is None:
                out.extend(self.encode(rest))
                break
            out.extend(self.encode(rest[:best_pos]))
            out.append(self.special[best_s])
            rest = rest[best_pos + len(best_s):]
        return out

    def decode(self, ids: list[int]) -> str:
        inv = {v: k for k, v in self.special.items()}
        parts: list[bytes] = []
        for t in ids:
            if t in inv:
                parts.append(inv[t].encode("utf-8"))
            elif 0 <= t < len(self.vocab):
                parts.append(self.vocab[t])
        return b"".join(parts).decode("utf-8", errors="replace")

    # -- artifact (spec: docs/WEIGHT_FORMAT.md, magic FLT1) ------------------

    def save(self, path: str):
        with open(path, "wb") as f:
            f.write(b"FLT1")
            f.write(struct.pack("<IIIII", 1, self.vocab_size, 256,
                                len(self.merges), len(self.special)))
            for a, b in self.merges:
                f.write(struct.pack("<HH", a, b))
            for s, sid in sorted(self.special.items(), key=lambda kv: kv[1]):
                raw = s.encode("utf-8")
                f.write(struct.pack("<HH", sid, len(raw)))
                f.write(raw)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        t = cls()
        with open(path, "rb") as f:
            assert f.read(4) == b"FLT1", "bad tokenizer magic"
            ver, vs, base, nm, ns = struct.unpack("<IIIII", f.read(20))
            assert ver == 1 and base == 256
            for m in range(nm):
                a, b = struct.unpack("<HH", f.read(4))
                t.merges.append((a, b))
                t.ranks[(a, b)] = m
                t.vocab.append(t.vocab[a] + t.vocab[b])
            for _ in range(ns):
                sid, ln = struct.unpack("<HH", f.read(4))
                t.special[f.read(ln).decode("utf-8")] = sid
            assert t.vocab_size == vs, "tokenizer artifact size mismatch"
        return t


def get_tokenizer(name: str = "byte"):
    if name == "byte":
        return ByteTokenizer()
    if name.endswith(".bin"):
        return BPETokenizer.load(name)
    raise ValueError(f"unknown tokenizer: {name!r}")


if __name__ == "__main__":
    # self-test: train on a tiny corpus, round-trip, determinism
    corpus = ("Once upon a time there was a little girl named Lily. "
              "She liked to play in the park. One day, she saw a big dog. "
              "The dog said, \"Hello, Lily!\" and they became friends.\n") * 50
    tok = BPETokenizer()
    tok.train(corpus, vocab_size=512)
    for s in ["Once upon a time, Lily saw 123 dogs!",
              "  leading spaces\n\nand newlines\t tabs",
              "don't stop; it's fine (really).",
              "unicode: café 日本語 emoji 🎉"]:
        ids = tok.encode(s)
        rt = tok.decode(ids)
        assert rt == s, (s, rt, ids)
        print(f"ok  {len(s):3d} chars -> {len(ids):3d} tokens  {s[:40]!r}")
    ids = tok.encode_with_specials(f"doc one{ENDOFTEXT}doc two")
    assert tok.eot_id in ids
    tok.save("/tmp/tok_selftest.bin")
    tok2 = BPETokenizer.load("/tmp/tok_selftest.bin")
    assert tok2.encode(corpus[:500]) == tok.encode(corpus[:500])
    assert tok2.decode(tok2.encode(corpus[:500])) == corpus[:500]
    print("self-test passed:", tok.vocab_size, "vocab,",
          len(tok.merges), "merges")
