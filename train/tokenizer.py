"""Byte-level tokenizer (vocab = 256).

The simplest possible reversible tokenizer: every byte is a token. No training,
no merges, no unknown tokens. This is the Phase-1 default so the C++ side only
needs an identity byte<->id map. A BPE upgrade can come later behind the same
encode/decode interface.
"""

from __future__ import annotations


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        # errors="replace" so partial multi-byte sequences during streaming
        # generation don't crash; final text is valid utf-8 when complete.
        return bytes(ids).decode("utf-8", errors="replace")


def get_tokenizer(name: str = "byte") -> ByteTokenizer:
    if name == "byte":
        return ByteTokenizer()
    raise ValueError(f"unknown tokenizer: {name!r}")
