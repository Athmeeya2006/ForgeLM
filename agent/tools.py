"""Local, sandboxed tools for the privacy-preserving agent.

Every tool runs on the user's machine with REAL values. The planner (a cloud
model) only ever sees placeholders: the executor restores values into a tool
call's arguments, subject to agent/policy.py, runs the tool, and redacts the
output before the planner sees it.

Each tool declares `restore`: for each argument, which entity types may be
restored into it ("*" = any). Anything else stays a placeholder (the tool
then sees the placeholder, which is harmless) or, for destinations, the call
is refused by the policy.
"""

from __future__ import annotations

import ast
import json
import operator
import os
import re
import sqlite3
import time

ALL = "*"


class ToolError(Exception):
    pass


class Workspace:
    """The agent's world: a RAG index, a workspace folder, a SQLite database,
    and an outbox folder (mock email)."""

    def __init__(self, root: str, rag_index: str | None = None, contacts_allowlist=()):
        self.root = os.path.abspath(root)
        self.files = os.path.join(self.root, "files")
        self.db_path = os.path.join(self.root, "records.sqlite")
        self.outbox = os.path.join(self.root, "outbox")
        self.rag_index = rag_index
        self.allowlist = set(a.lower() for a in contacts_allowlist)
        os.makedirs(self.outbox, exist_ok=True)

    # ---- contacts: who may receive email (the user's own customer records) ----
    def contacts(self) -> dict[str, dict]:
        """email (lowercase) -> customer row, from the user's own records."""
        out = {}
        if os.path.exists(self.db_path):
            con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            for row in con.execute("SELECT * FROM customers"):
                out[row["email"].lower()] = dict(row)
            con.close()
        for a in self.allowlist:
            out.setdefault(a, {"email": a})
        return out


# --------------------------------------------------------------- tools ---

def _search_docs(ws: Workspace, query: str, k: int = 4):
    from proxy.rag import embed, store
    idx = store.Index(ws.rag_index)
    hits = idx.search(query, max(1, min(int(k), 8)), "hybrid", embed.query_embedder())
    return [{"doc_id": h["doc_id"], "text": h["text"]} for h in hits]


def _read_doc(ws: Workspace, doc_id: str):
    from proxy.rag import store
    idx = store.Index(ws.rag_index)
    parts = [c["text"] for c in idx.chunks if c["doc_id"] == doc_id]
    if not parts:
        raise ToolError(f"no document {doc_id!r}")
    return {"doc_id": doc_id, "text": "\n".join(parts)[:6000]}


def _safe_path(ws: Workspace, path: str) -> str:
    p = os.path.realpath(os.path.join(ws.files, path.lstrip("/")))
    if p != ws.files and not p.startswith(ws.files + os.sep):
        raise ToolError("path outside the workspace folder is refused")
    return p


def _list_dir(ws: Workspace, path: str = "."):
    p = _safe_path(ws, path)
    if not os.path.isdir(p):
        raise ToolError("not a directory")
    return sorted(e + ("/" if os.path.isdir(os.path.join(p, e)) else "") for e in os.listdir(p))


def _read_file(ws: Workspace, path: str):
    p = _safe_path(ws, path)
    if not os.path.isfile(p):
        raise ToolError("no such file")
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read(20000)


_SQL_OK = re.compile(r"^\s*select\b", re.I)
_SQL_BAD = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|vacuum)\b", re.I)


def _query_records(ws: Workspace, sql: str):
    """Read-only SQL: a single SELECT statement, checked, on a read-only
    connection (so even a missed write could not succeed)."""
    s = sql.strip().rstrip(";")
    if not _SQL_OK.match(s) or _SQL_BAD.search(s) or ";" in s:
        raise ToolError("only a single SELECT statement is allowed")
    con = sqlite3.connect(f"file:{ws.db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in con.execute(s).fetchmany(50)]
    except sqlite3.Error as e:
        raise ToolError(f"sql error: {e}") from None
    finally:
        con.close()
    return rows


def _write_mail(ws: Workspace, folder: str, to: str, subject: str, body: str):
    d = os.path.join(ws.outbox, folder)
    os.makedirs(d, exist_ok=True)
    name = f"{time.time_ns()}.json"
    with open(os.path.join(d, name), "w", encoding="utf-8") as f:
        json.dump({"to": to, "subject": subject, "body": body}, f, ensure_ascii=False)
    return name


def _draft_email(ws: Workspace, to: str, subject: str, body: str):
    return {"draft": _write_mail(ws, "drafts", to, subject, body)}


def _send_email(ws: Workspace, to: str, subject: str, body: str):
    return {"sent": _write_mail(ws, "sent", to, subject, body), "note": "mock outbox, nothing was sent"}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.Mod: operator.mod}


def _calculator(ws: Workspace, expression: str):
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ToolError("calculator accepts numbers and + - * / % ** only")
    if len(expression) > 200:
        raise ToolError("expression too long")
    return {"result": round(ev(ast.parse(expression, mode="eval")), 6)}


def _p(desc, required=None, **props):
    return {"type": "object", "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
            "required": list(required if required is not None else props), "additionalProperties": False}


TOOLS = {
    "search_docs": {"fn": _search_docs, "desc": "Search the user's documents (tickets, HR notes, invoices, emails).",
                    "params": _p("", ["query"], query=("string", "search query"), k=("integer", "results, 1-8")),
                    "restore": {"query": ALL}, "side_effect": False},
    "read_doc": {"fn": _read_doc, "desc": "Read one document by doc_id.",
                 "params": _p("", doc_id=("string", "document id from search_docs")),
                 "restore": {}, "side_effect": False},
    "list_dir": {"fn": _list_dir, "desc": "List a folder inside the workspace.",
                 "params": _p("", [], path=("string", "relative folder path, default .")),
                 "restore": {}, "side_effect": False},
    "read_file": {"fn": _read_file, "desc": "Read a text file inside the workspace.",
                  "params": _p("", path=("string", "relative file path")),
                  "restore": {}, "side_effect": False},
    "query_records": {"fn": _query_records,
                      "desc": "Run ONE read-only SQL SELECT on the database. Tables: customers(id, name, email, "
                              "phone, city), orders(id, customer_id, product, amount, status, delivery_date), "
                              "tickets(id, customer_id, status, issue).",
                      "params": _p("", sql=("string", "a single SELECT statement")),
                      "restore": {"sql": ALL}, "side_effect": False},
    "draft_email": {"fn": _draft_email, "desc": "Save an email draft (not sent).",
                    "params": _p("", to=("string", "recipient email"), subject=("string", "subject"),
                                 body=("string", "body")),
                    "restore": {"to": ["EMAIL"], "subject": ALL, "body": ALL}, "side_effect": False,
                    "destination": "to"},
    "send_email": {"fn": _send_email, "desc": "Send an email (requires the user's confirmation).",
                   "params": _p("", to=("string", "recipient email"), subject=("string", "subject"),
                                body=("string", "body")),
                   "restore": {"to": ["EMAIL"], "subject": ALL, "body": ALL}, "side_effect": True,
                   "destination": "to"},
    "calculator": {"fn": _calculator, "desc": "Evaluate an arithmetic expression.",
                   "params": _p("", expression=("string", "e.g. 120.5 + 33")),
                   "restore": {}, "side_effect": False},
}


def openai_tools() -> list[dict]:
    return [{"type": "function", "function": {"name": n, "description": t["desc"], "parameters": t["params"]}}
            for n, t in TOOLS.items()]


def run_tool(ws: Workspace, name: str, args: dict):
    t = TOOLS.get(name)
    if t is None:
        raise ToolError(f"unknown tool {name!r}")
    params = t["params"]["properties"]
    clean = {k: v for k, v in args.items() if k in params}
    try:
        return t["fn"](ws, **clean)
    except TypeError as e:
        raise ToolError(f"bad arguments: {e}") from None
