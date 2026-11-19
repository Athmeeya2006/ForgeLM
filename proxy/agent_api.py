"""Agent endpoints for the local web UI.

GET  /agent          the side-by-side page (planner view vs local view)
POST /v1/agent/run   {"task", "mode": "placeholder"|"pseudonym", "allow_side_effects": false}
                     -> {"answer", "stop", "steps": [{planner, local, blocked}], ...}

The world (workspace folder, records database, outbox) and the document index
come from FORGELM_AGENT_WORLD / FORGELM_AGENT_INDEX; the planner is the
configured upstream (UPSTREAM_BASE_URL, RAG_MODEL). The restore policy is
always on here. Side-effect tools need allow_side_effects=true (the page's
checkbox); otherwise they are declined, the UI equivalent of the CLI's
confirmation prompt. The local view (real values) is returned only to this
local caller; the trace file keeps hashes only.
"""

from __future__ import annotations

import os

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from starlette.concurrency import run_in_threadpool

from .errors import err
from .settings import settings

router = APIRouter()
_HERE = os.path.dirname(os.path.abspath(__file__))


@router.get("/agent", response_class=HTMLResponse)
def agent_page():
    with open(os.path.join(_HERE, "static", "agent.html"), encoding="utf-8") as f:
        return f.read()


@router.post("/v1/agent/run")
async def agent_run(request: Request):
    from . import app as A
    try:
        body = await request.json()
    except Exception:
        return err("invalid_request", "body must be JSON")
    task = body.get("task")
    if not isinstance(task, str) or not task.strip() or len(task) > 4000:
        return err("invalid_request", "field 'task' (1-4000 chars) is required")
    mode = body.get("mode", "placeholder")
    if mode not in ("placeholder", "pseudonym"):
        return err("invalid_request", "mode must be placeholder or pseudonym")
    world = os.environ.get("FORGELM_AGENT_WORLD")
    if not world or not os.path.isdir(world):
        return err("invalid_request", "set FORGELM_AGENT_WORLD to an agent workspace folder")
    from agent.core import Agent
    from agent.tools import Workspace
    allow = bool(body.get("allow_side_effects"))
    ws = Workspace(world, rag_index=os.environ.get("FORGELM_AGENT_INDEX", "agentkb"))
    ag = Agent(ws, settings.upstream_base_url, body.get("model") or settings.rag_model, mode=mode,
               enforce_policy=True, engine=A.engine, confirm=lambda n, a: allow,
               trace_path=os.environ.get("FORGELM_AGENT_TRACE"))
    out = await run_in_threadpool(ag.run, task)
    steps = []
    for s in ag.steps:
        if "answer" in s["planner"]:
            steps.append({"planner": {"answer": s["planner"]["answer"]}})
        else:
            steps.append({"planner": s["planner"], "local": s["local"], "blocked": s.get("blocked")})
    return {"answer": out["answer"], "stop": out["stop"], "steps": steps,
            "refusals": out["blocked"], "tokens": out["tokens"], "seconds": out["seconds"]}
