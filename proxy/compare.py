"""POST /compare: run one text through ForgeLM, regex-only, and (if installed)
Microsoft Presidio, for the demo page's side-by-side table.

Presidio is optional (eval-only dependency, docs/SPEC.md 14). When it is not
installed the response says so instead of inventing a result.
"""

from __future__ import annotations

import threading
import time

from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool

from . import policy as policy_mod
from .errors import err
from .redactor import redact_text
from .settings import settings

router = APIRouter()

# Presidio entity labels -> our type names (same map as eval/run_presidio.py)
PRESIDIO_MAP = {
    "PERSON": "NAME", "PHONE_NUMBER": "PHONE", "EMAIL_ADDRESS": "EMAIL",
    "LOCATION": "ADDRESS", "CREDIT_CARD": "CARD", "US_SSN": "SSN",
    "DATE_TIME": "DOB", "US_BANK_NUMBER": "ACCOUNT", "IN_AADHAAR": "ID",
    "IN_PAN": "ID", "IP_ADDRESS": "IP", "IBAN_CODE": "IBAN", "URL": "URL",
    "CRYPTO": "CRYPTO", "US_PASSPORT": "PASSPORT", "MEDICAL_LICENSE": "LICENSE",
}

_presidio = None
_presidio_err = None
_lock = threading.Lock()


def _analyzer():
    global _presidio, _presidio_err
    with _lock:
        if _presidio is None and _presidio_err is None:
            try:
                from presidio_analyzer import AnalyzerEngine
                _presidio = AnalyzerEngine()
            except Exception as e:      # not installed / no spaCy model
                _presidio_err = f"{type(e).__name__}: {e}"
        return _presidio


def _spans(text, entities):
    return [{"type": e["type"], "start": e["start"], "end": e["end"],
             "text": text[e["start"]:e["end"]]} for e in entities]


def run(text: str, pol, engine) -> dict:
    out = {}
    t0 = time.perf_counter()
    r = redact_text(text, engine, pol=pol)
    out["forgelm"] = {"available": True, "engine": r["engine"],
                      "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                      "entities": _spans(text, r["entities"])}
    t0 = time.perf_counter()
    r = redact_text(text, None, pol=pol)
    out["regex"] = {"available": True, "engine": "fallback",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "entities": _spans(text, r["entities"])}
    an = _analyzer()
    if an is None:
        out["presidio"] = {"available": False,
                           "reason": "presidio-analyzer is not installed "
                                     "(pip install presidio-analyzer && "
                                     "python -m spacy download en_core_web_sm)"}
    else:
        t0 = time.perf_counter()
        res = an.analyze(text=text, language="en")
        ents = sorted(({"type": PRESIDIO_MAP.get(x.entity_type, x.entity_type),
                        "start": x.start, "end": x.end} for x in res),
                      key=lambda e: e["start"])
        out["presidio"] = {"available": True, "engine": "presidio",
                           "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                           "entities": _spans(text, ents)}
    return out


@router.post("/compare")
async def compare(request: Request):
    from . import app as app_mod
    app_mod.metrics.hit("/compare")
    try:
        body = await request.json()
    except Exception:
        return err("invalid_request", "body must be JSON")
    if not isinstance(body, dict) or not isinstance(body.get("text"), str) \
            or not body["text"].strip():
        return err("invalid_request", "field 'text' (non-empty string) is required")
    if len(body["text"].encode("utf-8")) > settings.max_input_bytes:
        return err("payload_too_large",
                   f"input exceeds {settings.max_input_bytes // 1024} KB")
    try:
        pol = policy_mod.parse(body.get("policy"))
    except policy_mod.PolicyError as e:
        return err("invalid_request", str(e))
    return await run_in_threadpool(run, body["text"], pol, app_mod.engine)
