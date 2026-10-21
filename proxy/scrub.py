"""Log scrubbing: line-oriented redaction for log pipelines.

Logs are where personal data piles up silently (request dumps, exception
messages with customer emails, auth headers). Two entry points share this code:

  * the `forge-redact` CLI (stdin -> stdout filter, see cli.py)
  * POST /v1/scrub  {"lines": [...]} or NDJSON body -> scrubbed lines, for
    collectors that can call HTTP (Vector `http` sink + `exec`, Fluent Bit,
    Logstash `http` filter)

Defaults are tuned for logs: profile "logs" and style "hash", so the same
customer email always becomes the same [EMAIL:3fa9c2b1] token. You can still
grep "everything this user did" without the log containing who they are. JSON
log lines are parsed and only string VALUES are scrubbed, so the line stays
valid JSON for the next stage of the pipeline.
"""

from __future__ import annotations

import json
import re

from fastapi import APIRouter, Request

from . import policy as policy_mod
from .errors import err
from .session import RedactionSession
from .settings import settings
from .upstream import redact_tree

router = APIRouter()

# NANP area codes and Indian mobiles never start with 0/1, but epoch seconds
# (1700000000) do: drop bare 10-digit "phones" starting with 0/1 in logs.
_EPOCHISH = re.compile(r"[01]\d{9}")


class Scrubber:
    """Stateful line scrubber. Keeps one RedactionSession and rotates it every
    `rotate_every` lines so a never-ending stream cannot grow memory without
    bound (hash tokens are stateless, so rotation changes nothing for them)."""

    def __init__(self, pol, engine=None, style: str = "hash",
                 json_mode: str = "auto", rotate_every: int = 5000):
        self.pol = pol
        self.engine = engine
        self.style = style
        self.json_mode = json_mode
        self.rotate_every = rotate_every
        self.lines = 0
        self.totals: dict = {}
        self._new_session()

    def _new_session(self):
        if getattr(self, "session", None) is not None:
            for t, n in self.session.counts.items():
                self.totals[t] = self.totals.get(t, 0) + n
        self.session = RedactionSession(self.pol, self.engine, style=self.style)
        self._orig_render = self.session.render
        self.session.render = self._render

    def _render(self, text, entities):
        ents = [e for e in entities
                if not (e["type"] == "PHONE" and _EPOCHISH.fullmatch(e["value"]))]
        return self._orig_render(text, ents)

    def counts(self) -> dict:
        out = dict(self.totals)
        for t, n in self.session.counts.items():
            out[t] = out.get(t, 0) + n
        return out

    def line(self, line: str) -> str:
        self.lines += 1
        if self.lines % self.rotate_every == 0:
            self._new_session()
        if not line.strip():
            return line
        body, nl = (line[:-1], "\n") if line.endswith("\n") else (line, "")
        if self.json_mode != "off" and body.lstrip().startswith(("{", "[")):
            try:
                obj = json.loads(body)
            except ValueError:
                obj = None
            if obj is not None:
                out = redact_tree(obj, self.session.redact)
                return json.dumps(out, ensure_ascii=False,
                                  separators=(",", ":")) + nl
        return self.session.redact(body) + nl


@router.post("/v1/scrub")
async def scrub_endpoint(request: Request):
    """Scrub a batch of log lines. Body: {"lines": [...], "profile"?, "style"?}
    or raw NDJSON / plain text (one record per line). Responds in kind."""
    from starlette.concurrency import run_in_threadpool
    from . import app as app_mod
    app_mod.metrics.hit("/v1/scrub")
    raw = await request.body()
    if len(raw) > settings.max_chat_bytes:
        return err("payload_too_large", "batch too large")
    ctype = request.headers.get("content-type", "")
    profile = request.query_params.get("profile") or \
        request.headers.get("x-firewall-profile") or "logs"
    style = request.query_params.get("style") or \
        request.headers.get("x-firewall-style") or "hash"
    as_json = "application/json" in ctype
    if as_json:
        try:
            body = json.loads(raw)
        except ValueError:
            return err("invalid_request", "body must be JSON")
        if not isinstance(body, dict) or not isinstance(body.get("lines"), list) \
                or not all(isinstance(x, str) for x in body["lines"]):
            return err("invalid_request", "field 'lines' (array of strings) required")
        lines = body["lines"]
        profile = body.get("profile", profile)
        style = body.get("style", style)
    else:
        lines = raw.decode("utf-8", errors="replace").splitlines()
    try:
        pol = policy_mod.parse({"profile": profile, "style": style})
    except policy_mod.PolicyError as e:
        return err("invalid_request", str(e))
    engine = app_mod.engine if pol.types & {"NAME", "ADDRESS"} else None
    sc = Scrubber(pol, engine, style=style)
    out = await run_in_threadpool(lambda: [sc.line(x) for x in lines])
    if as_json:
        return {"lines": out, "counts": sc.counts()}
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse("\n".join(out) + ("\n" if out else ""),
                             media_type=ctype or "text/plain")
