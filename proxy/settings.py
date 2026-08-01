"""Firewall configuration from environment (CLAUDE.md 10, 14)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Settings:
    engine_url: str = os.environ.get("ENGINE_URL", "http://127.0.0.1:8080")
    engine_timeout_s: float = float(os.environ.get("ENGINE_TIMEOUT_S", "10"))
    upstream_base_url: str = os.environ.get("UPSTREAM_BASE_URL",
                                            "https://api.openai.com")
    upstream_api_key: str = os.environ.get("UPSTREAM_API_KEY", "")
    upstream_timeout_s: float = float(os.environ.get("UPSTREAM_TIMEOUT_S", "120"))
    max_input_bytes: int = int(os.environ.get("MAX_INPUT_BYTES", str(32 * 1024)))
    # tokens to let the SLM generate for a redaction (output is ~ input length)
    max_gen_tokens: int = int(os.environ.get("MAX_GEN_TOKENS", "512"))
    stop_token: str = os.environ.get("STOP_TOKEN", "<|endoftext|>")
    input_tok: str = "<|input|>"
    redact_tok: str = "<|redact|>"


settings = Settings()
