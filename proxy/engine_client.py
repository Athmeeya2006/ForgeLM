"""Client for the forge-engine C++ server (CLAUDE.md 5).

Builds the redaction prompt (<|input|> text <|redact|>), calls POST /generate
with greedy + stop, and returns the raw model text. Distinguishes "engine
unreachable / timed out" (-> fallback) from a normal response.
"""

from __future__ import annotations

import httpx

from .settings import settings


class EngineError(Exception):
    """Engine unreachable, timed out, or returned a non-200."""


class EngineClient:
    def __init__(self, base_url: str | None = None, timeout_s: float | None = None):
        self.base_url = (base_url or settings.engine_url).rstrip("/")
        self.timeout_s = timeout_s if timeout_s is not None else settings.engine_timeout_s

    def health(self) -> bool:
        try:
            r = httpx.post(f"{self.base_url}/generate",
                           json={"prompt": settings.input_tok + settings.redact_tok,
                                 "max_tokens": 1, "greedy": True,
                                 "stop": [settings.stop_token]},
                           timeout=min(2.0, self.timeout_s))
            return r.status_code == 200
        except Exception:
            return False

    def redact_raw(self, text: str) -> str:
        """Return the model's raw redacted output for `text` (may be invalid;
        the validator decides). Raises EngineError on transport failure."""
        prompt = settings.input_tok + text + settings.redact_tok
        payload = {"prompt": prompt, "max_tokens": settings.max_gen_tokens,
                   "greedy": True, "stop": [settings.stop_token]}
        try:
            r = httpx.post(f"{self.base_url}/generate", json=payload,
                           timeout=self.timeout_s)
        except httpx.TimeoutException as e:
            raise EngineError(f"engine timeout: {e}") from e
        except httpx.HTTPError as e:
            raise EngineError(f"engine unreachable: {e}") from e
        if r.status_code != 200:
            raise EngineError(f"engine status {r.status_code}")
        try:
            return r.json().get("text", "")
        except Exception as e:
            raise EngineError(f"engine bad json: {e}") from e
