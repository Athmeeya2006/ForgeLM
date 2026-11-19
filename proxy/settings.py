"""Firewall configuration from environment (docs/SPEC.md 10, 14)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Settings:
    engine_url: str = os.environ.get("ENGINE_URL", "http://127.0.0.1:8081")
    engine_timeout_s: float = float(os.environ.get("ENGINE_TIMEOUT_S", "10"))
    upstream_base_url: str = os.environ.get("UPSTREAM_BASE_URL",
                                            "https://api.openai.com")
    upstream_api_key: str = os.environ.get("UPSTREAM_API_KEY", "")
    upstream_timeout_s: float = float(os.environ.get("UPSTREAM_TIMEOUT_S", "120"))
    # Anthropic Messages API passthrough (/v1/messages)
    anthropic_base_url: str = os.environ.get("ANTHROPIC_UPSTREAM_BASE_URL",
                                             "https://api.anthropic.com")
    anthropic_api_key: str = os.environ.get("ANTHROPIC_UPSTREAM_API_KEY", "")
    # /redact and /redact_file inputs (docs/SPEC.md 10)
    max_input_bytes: int = int(os.environ.get("MAX_INPUT_BYTES", str(32 * 1024)))
    # whole chat request bodies: coding assistants send 100 KB+ of context
    max_chat_bytes: int = int(os.environ.get("MAX_CHAT_BYTES",
                                             str(16 * 1024 * 1024)))
    # image / audio / base64 document parts: "drop" (fail closed) or "pass"
    binary_parts: str = os.environ.get("FIREWALL_BINARY_PARTS", "drop")
    # public demo deployment (Vercel): no SLM engine, no LLM passthrough, no
    # file upload / sessions / scrub, smaller inputs, banner in the UI
    demo: bool = os.environ.get("FIREWALL_DEMO", "").lower() in ("1", "true", "yes")
    session_ttl_s: float = float(os.environ.get("FIREWALL_SESSION_TTL_S", "3600"))
    # tokens to let the SLM generate for a redaction (output is ~ input length)
    max_gen_tokens: int = int(os.environ.get("MAX_GEN_TOKENS", "512"))
    stop_token: str = os.environ.get("STOP_TOKEN", "<|endoftext|>")
    # Tier 3 (names, addresses, context-dependent PII): "auto" uses the encoder
    # (POST /tag) and falls back to the generative path if the engine has no
    # encoder loaded; "tag" / "generate" force one path (ablations).
    tier3_mode: str = os.environ.get("TIER3_MODE", "auto")
    tag_thresholds: str = os.environ.get(
        "TAG_THRESHOLDS", os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "configs", "tag_thresholds.json"))
    # default upstream model for /v1/rag/query and the agent planner
    rag_model: str = os.environ.get("RAG_MODEL", "gpt-4o-mini")
    input_tok: str = "<|input|>"
    redact_tok: str = "<|redact|>"


settings = Settings()
