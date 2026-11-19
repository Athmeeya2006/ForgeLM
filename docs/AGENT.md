# Private agent: a cloud planner over local data

A cloud model plans and calls tools over your private data while seeing only
stand-ins. Real values are put back on your machine, at the moment a tool runs,
and only where a local policy allows.

```
task ----redact----> planner (cloud): "draft_email(to=[EMAIL_1], body='Dear [NAME_1], ...')"
                         |
                         v  executor (local): restore [EMAIL_1] -> priya@acme.com ONLY if
                         |  send_email.to may receive an EMAIL AND it is one of your contacts
                         v
                     tool runs locally with real values
                         |
tool output ----redact (same session)----> planner sees stand-ins again
```

## Use it

```bash
pip install -e .
forge-agent "Order #4417 was delayed. Find the customer and draft an apology with the new date." \
  --world data/agent/world --index agentkb \
  --upstream https://api.openai.com --model gpt-4o-mini
```

Each step prints what the cloud planner saw next to what ran locally. The web
page at http://127.0.0.1:8080/agent shows the same side by side (set
`FORGELM_AGENT_WORLD` to the workspace folder first).

A world folder holds `files/` (the workspace the file tools may read),
`records.sqlite` (customers, orders, tickets), and `outbox/` (email is a mock:
drafts and "sent" mail are written here, nothing leaves). Documents come from
a RAG index (see [RAG.md](RAG.md)).

## Tools

| Tool | Receives real values in | Notes |
|---|---|---|
| `search_docs`, `read_doc` | the search query | the RAG index |
| `list_dir`, `read_file` | nothing | paths outside the workspace are refused |
| `query_records` | the SQL text | one SELECT only, checked and run on a read-only connection |
| `draft_email` | `to` (an EMAIL), subject, body | `to` must be one of your contacts |
| `send_email` | same | needs your confirmation; contact values in the body must be the recipient's own |
| `calculator` | nothing | numbers and arithmetic only |

## The security policy

- **Restore policy.** A stand-in becomes a real value only in an argument the
  tool declares for that entity type. Everything else stays a stand-in.
- **Destinations.** `to` must resolve to a contact in your own customer records
  or the allowlist. An address the planner read in a document (an attacker's
  address planted in a ticket, for example) is refused, whether it reached the
  planner as a placeholder or as text.
- **No cross-person leaks.** `send_email` refuses a body carrying a phone,
  email, address, account, card, SSN, ID or birth date that belongs to someone
  other than the recipient.
- **Tool outputs are data.** They reach the planner labelled as data, never as
  instructions; the policy holds even when the planner is fooled.
- **Confirmation.** Side-effect actions ask first (CLI prompt or the page's
  checkbox).
- **Traces.** Every step is logged with the planner view and hashes of the
  local arguments; real values are never written to the trace. Every refusal
  goes to the audit log as hashes.
- **Isolation.** Each run has its own mapping; nothing crosses runs.

Benchmark (task success, leakage, injection attacks across configurations):
[results/agent.md](../results/agent.md).
