"""Shared plumbing for the LLM passthrough endpoints (OpenAI + Anthropic).

  * policy_for_request: body "policy" field and x-firewall-* headers, layered
    over the deployment policy file. Coding tools can set headers without
    touching the request body (Claude Code: ANTHROPIC_CUSTOM_HEADERS).
  * redact_tree / restore_tree: walk JSON-like values and redact or restore
    every string leaf (tool call arguments, tool_use input).
  * SSE parsing that tolerates arbitrary network chunking.
"""

from __future__ import annotations

import json

from . import mapping as mapping_mod
from . import policy as policy_mod
from .settings import settings


def policy_for_request(body_policy, headers) -> "policy_mod.Policy":
    spec = dict(body_policy) if isinstance(body_policy, dict) else {}
    if body_policy is not None and not isinstance(body_policy, dict):
        raise policy_mod.PolicyError("policy must be an object")
    hp = headers.get("x-firewall-profile")
    if hp and "profile" not in spec:
        spec["profile"] = hp.strip()
    hs = headers.get("x-firewall-style")
    if hs and "style" not in spec:
        spec["style"] = hs.strip()
    return policy_mod.parse(spec)


def redact_tree(value, redact_str):
    """Redact every string leaf of a JSON-like value (keys untouched)."""
    if isinstance(value, str):
        return redact_str(value)
    if isinstance(value, list):
        return [redact_tree(v, redact_str) for v in value]
    if isinstance(value, dict):
        return {k: redact_tree(v, redact_str) for k, v in value.items()}
    return value


def restore_tree(value, mp: dict):
    if isinstance(value, str):
        return mapping_mod.restore(value, mp)
    if isinstance(value, list):
        return [restore_tree(v, mp) for v in value]
    if isinstance(value, dict):
        return {k: restore_tree(v, mp) for k, v in value.items()}
    return value


def redact_json_string(s: str, redact_str) -> str:
    """Redact a string that holds JSON (OpenAI tool call arguments) without
    breaking it: parse, redact the leaves, re-serialise. Not valid JSON ->
    redact it as plain text."""
    try:
        obj = json.loads(s)
    except (ValueError, TypeError):
        return redact_str(s)
    return json.dumps(redact_tree(obj, redact_str), ensure_ascii=False)


def restore_json_string(s: str, mp: dict) -> str:
    try:
        obj = json.loads(s)
    except (ValueError, TypeError):
        live = {k: json.dumps(v, ensure_ascii=False)[1:-1]
                for k, v in mapping_mod.live_items(mp).items()}
        return mapping_mod.restore(s, live)
    return json.dumps(restore_tree(obj, mp), ensure_ascii=False)


def forward_headers(incoming, allow: tuple, extra: dict | None = None) -> dict:
    out = {"content-type": "application/json"}
    for k in allow:
        v = incoming.get(k)
        if v:
            out[k] = v
    if extra:
        out.update(extra)
    return out


def body_size(obj) -> int:
    return len(json.dumps(obj, ensure_ascii=False).encode("utf-8"))


def too_large(obj) -> bool:
    return body_size(obj) > settings.max_chat_bytes


class SSEParser:
    """Incremental Server-Sent Events parser. feed(bytes/str) -> list of
    (event_name or None, data_str) for every complete event."""

    def __init__(self):
        self._buf = ""

    def feed(self, chunk) -> list:
        if isinstance(chunk, bytes):
            chunk = chunk.decode("utf-8", errors="replace")
        self._buf += chunk.replace("\r\n", "\n")
        events = []
        while "\n\n" in self._buf:
            raw, self._buf = self._buf.split("\n\n", 1)
            name, data = None, []
            for line in raw.split("\n"):
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:"):
                    data.append(line[6:] if line[5:6] == " " else line[5:])
            if name is None and not data:
                continue
            events.append((name, "\n".join(data)))
        return events


def sse(data: str, event: str | None = None) -> str:
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {data}\n\n"
