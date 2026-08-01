"""Chunk long documents for the SLM (V2 Section 4.3).

The model context is far smaller than a document. Tier 1 and Tier 2 (regex) run
on the FULL text (so nothing straddling a chunk boundary is missed); only Tier 3
(the SLM) runs per chunk. CHUNK_TOKENS is derived at import time from the model
block size (configs/slm.yaml) minus prompt overhead, never hardcoded. Splitting
is on sentence boundaries; a single over-long sentence is hard-split.
"""

from __future__ import annotations

import os
import re

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROMPT_OVERHEAD = 16   # <|input|> + <|redact|> + margin


def _block_size() -> int:
    try:
        import yaml
        with open(os.path.join(_ROOT, "configs", "slm.yaml")) as f:
            return int(yaml.safe_load(f).get("block_size", 256))
    except Exception:
        return 256


def _load_tokenizer():
    try:
        import sys
        if _ROOT not in sys.path:
            sys.path.insert(0, _ROOT)
        from train.tokenizer import BPETokenizer
        path = os.path.join(_ROOT, "weights", "tokenizer.bin")
        if os.path.exists(path):
            return BPETokenizer.load(path)
    except Exception:
        pass
    return None


_TOK = _load_tokenizer()
# input chunk plus its (similar-length) redacted output must fit the context
CHUNK_TOKENS = max(32, (_block_size() - _PROMPT_OVERHEAD) // 2)


def count_tokens(s: str) -> int:
    if _TOK is not None:
        return len(_TOK.encode(s))
    return max(1, len(s) // 4)   # fallback estimate


_SENT = re.compile(r"[^.!?\n]*[.!?\n]|\S+$", re.S)


def _sentences(text: str):
    """Yield (sentence_text, offset) covering the whole string in order."""
    pos = 0
    for m in _SENT.finditer(text):
        if m.group(0) == "":
            continue
        yield m.group(0), m.start()
        pos = m.end()
    if pos < len(text):
        yield text[pos:], pos


def chunk_text(text: str, max_tokens: int = CHUNK_TOKENS):
    """Return [(chunk_text, char_offset)] with each chunk <= max_tokens tokens,
    split on sentence boundaries (a lone over-long sentence is hard-split)."""
    chunks = []
    cur, cur_off, cur_tok = [], None, 0
    for sent, off in _sentences(text):
        st = count_tokens(sent)
        if st > max_tokens:
            # flush current, then hard-split this sentence by characters
            if cur:
                chunks.append(("".join(cur), cur_off))
                cur, cur_off, cur_tok = [], None, 0
            approx_chars = max(1, max_tokens * 4)
            for i in range(0, len(sent), approx_chars):
                chunks.append((sent[i:i + approx_chars], off + i))
            continue
        if cur_tok + st > max_tokens and cur:
            chunks.append(("".join(cur), cur_off))
            cur, cur_off, cur_tok = [], None, 0
        if cur_off is None:
            cur_off = off
        cur.append(sent)
        cur_tok += st
    if cur:
        chunks.append(("".join(cur), cur_off))
    return chunks or [("", 0)]
