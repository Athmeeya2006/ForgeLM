"""forge-agent: run one task with the privacy-preserving agent.

    forge-agent "Order #4417 was delayed: draft an apology to the customer" \
        --world data/agent/world --index agentkb --upstream http://127.0.0.1:8090 \
        --model qwen2.5-7b-instruct [--mode placeholder|pseudonym|none] [--no-policy] [--yes]

For every step it prints what the cloud planner saw (stand-ins only) next to
what ran locally (real values). Side-effect tools (send_email) ask for
confirmation unless --yes is given.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="forge-agent")
    ap.add_argument("task")
    ap.add_argument("--world", default=os.environ.get("FORGELM_AGENT_WORLD", "data/agent/world"))
    ap.add_argument("--index", default=os.environ.get("FORGELM_AGENT_INDEX", "agentkb"))
    ap.add_argument("--upstream", default=os.environ.get("UPSTREAM_BASE_URL", "https://api.openai.com"))
    ap.add_argument("--model", default=os.environ.get("RAG_MODEL", "gpt-4o-mini"))
    ap.add_argument("--engine-url", default=os.environ.get("ENGINE_URL"))
    ap.add_argument("--mode", default="placeholder", choices=["placeholder", "pseudonym", "none"])
    ap.add_argument("--no-policy", action="store_true", help="disable the restore policy (unsafe)")
    ap.add_argument("--yes", action="store_true", help="do not ask before side-effect actions")
    ap.add_argument("--trace", default=None, help="append the step trace (values hashed) here")
    args = ap.parse_args(argv)

    from agent.core import Agent
    from agent.tools import Workspace
    from proxy.engine_client import EngineClient

    def confirm(name, local_args):
        print(f"\n  {name} wants to run with REAL values:")
        for k, v in local_args.items():
            print(f"    {k}: {v}")
        return input("  allow? [y/N] ").strip().lower() == "y"

    ws = Workspace(args.world, rag_index=args.index)
    eng = EngineClient(base_url=args.engine_url) if args.engine_url else None
    ag = Agent(ws, args.upstream, args.model, mode=args.mode, enforce_policy=not args.no_policy,
               engine=eng, confirm=None if args.yes else confirm, trace_path=args.trace)
    out = ag.run(args.task)
    for s in ag.steps:
        print(f"\n--- step {s['step']} ---")
        if "answer" in s["planner"]:
            print(f"  planner answer : {s['planner']['answer']}")
            continue
        print(f"  planner (cloud): {s['planner']['tool']}({json.dumps(s['planner']['args'], ensure_ascii=False)})")
        print(f"  local (you)    : {s['local']['tool']}({json.dumps(s['local']['args'], ensure_ascii=False)})")
        if s.get("blocked"):
            print(f"  BLOCKED        : {'; '.join(s['blocked'])}")
    print(f"\nanswer: {out['answer']}")
    print(f"stop: {out['stop']}  steps: {out['steps']}  tokens: {out['tokens']}  "
          f"refusals: {len(out['blocked'])}")
    return 0 if out["stop"] == "answer" else 1


if __name__ == "__main__":
    sys.exit(main())
