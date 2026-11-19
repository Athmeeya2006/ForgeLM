"""Error responses. Firewall endpoints use {"error": {"code","message"}}
(docs/SPEC.md 10); the Anthropic-compatible endpoint uses Anthropic's shape so
SDKs and Claude Code surface the message to the user."""

from __future__ import annotations

from fastapi.responses import JSONResponse

STATUS = {
    "invalid_request": 400, "payload_too_large": 413,
    "upstream_error": 502, "upstream_timeout": 504, "internal": 500,
    "blocked_by_policy": 403, "not_found": 404,
}

_ANTHROPIC_TYPE = {
    "invalid_request": "invalid_request_error",
    "payload_too_large": "request_too_large",
    "blocked_by_policy": "permission_error",
    "not_found": "not_found_error",
    "upstream_timeout": "api_error",
    "upstream_error": "api_error",
    "internal": "api_error",
}


def err(code: str, message: str, status: int | None = None) -> JSONResponse:
    return JSONResponse(status_code=status or STATUS.get(code, 400),
                        content={"error": {"code": code, "message": message}})


def anthropic_err(code: str, message: str, status: int | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status or STATUS.get(code, 400),
        content={"type": "error",
                 "error": {"type": _ANTHROPIC_TYPE.get(code, "api_error"),
                           "message": f"[privacy firewall] {message}"}})
