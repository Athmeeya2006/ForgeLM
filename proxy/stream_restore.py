"""Placeholder-aware streaming restore.

An upstream LLM streams its answer in arbitrary fragments, so a placeholder can
arrive split across chunks ("[NAM" + "E_1]"). Restoring each fragment on its own
would leak the half placeholder to the user and never restore it. StreamRestorer
buffers only the shortest tail that could still become a mapping key, emits
everything before it restored, and flushes the tail when the stream (or content
block) ends.

The same class serves pseudonyms ("Anita Rao" -> "Priya Sharma"), since those
are just mapping keys with word-boundary rules (see mapping.key_pattern).

With json_escape=True the restored values are JSON-string-escaped, for streams
that carry partial JSON (Anthropic input_json_delta, OpenAI tool_call
arguments): a restored value containing a quote must not break the JSON.
"""

from __future__ import annotations

import json

from . import mapping as mapping_mod


class StreamRestorer:
    def __init__(self, mp: dict, json_escape: bool = False):
        live = mapping_mod.live_items(mp)
        if json_escape:
            live = {k: json.dumps(v, ensure_ascii=False)[1:-1]
                    for k, v in live.items()}
        self._live = live
        self._pattern = mapping_mod.key_pattern(live.keys())
        self._keys = list(live.keys())
        self._buf = ""
        self._prev = ""       # last emitted raw char, for lookbehind context

    def _hold_len(self) -> int:
        """Length of the longest buffer suffix that might still grow into a key
        match: a proper prefix of a key, or a whole key whose last char is a
        word char (its trailing boundary is not yet known)."""
        buf, best = self._buf, 0
        for k in self._keys:
            top = min(len(k), len(buf))
            for n in range(top, best, -1):
                tail = buf[-n:]
                if n < len(k) and k.startswith(tail):
                    best = n
                    break
                if n == len(k) and tail == k and k[-1].isalnum():
                    best = n
                    break
        return best

    def _render(self, upto: int, final: bool) -> str:
        """Restore buf[:upto], using the rest of the buffer only as lookahead."""
        buf = self._buf
        if self._pattern is None:
            return buf[:upto]
        ctx = self._prev
        text = ctx + buf
        off = len(ctx)
        out, cursor = [], 0
        cut = upto
        matches = list(self._pattern.finditer(text, off))
        if not final:
            for m in matches:
                s, e = m.start() - off, m.end() - off
                if s < cut < e:
                    cut = s
        for m in matches:
            s, e = m.start() - off, m.end() - off
            if e > cut:
                break
            out.append(buf[cursor:s])
            out.append(self._live[m.group(0)])
            cursor = e
        out.append(buf[cursor:cut])
        if cut > 0:
            self._prev = buf[cut - 1]
        self._buf = buf[cut:]
        return "".join(out)

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        if self._pattern is None:
            out, self._buf = self._buf, ""
            return out
        return self._render(len(self._buf) - self._hold_len(), final=False)

    def flush(self) -> str:
        if not self._buf:
            return ""
        return self._render(len(self._buf), final=True)

    @property
    def pending(self) -> bool:
        return bool(self._buf)
