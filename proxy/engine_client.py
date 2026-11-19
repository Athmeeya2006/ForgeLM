"""Client for the forge-engine C++ server (docs/SPEC.md 5).

Builds the redaction prompt (<|input|> text <|redact|>), calls POST /generate
with greedy + stop, and returns the raw model text. Distinguishes "engine
unreachable / timed out" (-> fallback) from a normal response.
"""

from __future__ import annotations

import httpx

from .settings import settings
from .specials import neutralize


class EngineError(Exception):
    """Engine unreachable, timed out, or returned a non-200."""


class NoTagger(EngineError):
    """The engine is up but has no encoder loaded (POST /tag -> 404)."""


def _max_tokens(text: str) -> int:
    """Generation budget for one redaction. A valid output re-emits the input
    with spans replaced by short placeholders, so it is never much longer than
    the input; an off-track generation is cut here instead of running to
    MAX_GEN_TOKENS (the validator rejects it either way)."""
    from .chunker import count_tokens
    return max(16, min(settings.max_gen_tokens, int(count_tokens(text) * 1.25) + 16))


_RETRYABLE = (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError, httpx.ConnectError)


class EngineClient:
    def __init__(self, base_url: str | None = None, timeout_s: float | None = None):
        self.base_url = (base_url or settings.engine_url).rstrip("/")
        self.timeout_s = timeout_s if timeout_s is not None else settings.engine_timeout_s
        # one pooled keep-alive client: a fresh TCP connection to the engine
        # costs ~31 ms per request (measured), more than the redaction itself
        self._http = httpx.Client(timeout=self.timeout_s,
                                  limits=httpx.Limits(max_connections=64,
                                                      max_keepalive_connections=32))

    def health(self) -> bool:
        """Up if the encoder (/tag) or the decoder (/generate) answers."""
        try:
            r = self._http.post(f"{self.base_url}/tag", json={"text": "hi"},
                                timeout=min(2.0, self.timeout_s))
            if r.status_code == 200:
                return True
        except Exception:
            pass
        try:
            r = self._http.post(f"{self.base_url}/generate",
                           json={"prompt": settings.input_tok + settings.redact_tok,
                                 "max_tokens": 1, "greedy": True,
                                 "stop": [settings.stop_token]},
                           timeout=min(2.0, self.timeout_s))
            return r.status_code == 200
        except Exception:
            return False

    def _post(self, path: str, payload: dict):
        """POST with one retry on a dropped connection (the engine closes each
        connection after one response; a request can race that close). Both
        engine endpoints are idempotent, so the retry is safe."""
        try:
            return self._http.post(f"{self.base_url}{path}", json=payload)
        except _RETRYABLE:
            return self._http.post(f"{self.base_url}{path}", json=payload)

    def tag(self, text: str, min_prob: float = 0.5) -> list:
        """Encoder spans [{start,end,type,score}] (str offsets into `text`).
        /tag encodes text WITHOUT special-token parsing, so no neutralization
        is needed. Raises NoTagger on 404, EngineError on transport failure."""
        try:
            r = self._post("/tag", {"text": text, "min_prob": min_prob})
        except httpx.TimeoutException as e:
            raise EngineError(f"engine timeout: {e}") from e
        except httpx.HTTPError as e:
            raise EngineError(f"engine unreachable: {e}") from e
        if r.status_code == 404:
            raise NoTagger("engine has no encoder loaded")
        if r.status_code != 200:
            raise EngineError(f"engine status {r.status_code}")
        try:
            spans = r.json()["spans"]
            if not isinstance(spans, list):
                raise ValueError("spans is not a list")
            return spans
        except Exception as e:
            raise EngineError(f"engine bad json: {e}") from e

    def tag_probs(self, text: str) -> tuple[list, list, list]:
        """(probs [n][labels], byte starts, byte ends) from one forward pass."""
        try:
            r = self._post("/tag", {"text": text, "return_probs": True})
        except httpx.HTTPError as e:
            raise EngineError(f"engine unreachable: {e}") from e
        if r.status_code != 200:
            raise EngineError(f"engine status {r.status_code}")
        d = r.json()
        return d["probs"], d["starts"], d["ends"]

    def redact_raw(self, text: str) -> str:
        """Return the model's raw redacted output for `text` (may be invalid;
        the validator decides). Raises EngineError on transport failure.

        `text` is neutralized here as well (idempotent), so no caller can put a
        special-token literal inside the prompt framing."""
        text = neutralize(text).text
        prompt = settings.input_tok + text + settings.redact_tok
        payload = {"prompt": prompt, "max_tokens": _max_tokens(text),
                   "greedy": True, "stop": [settings.stop_token]}
        try:
            r = self._post("/generate", payload)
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
