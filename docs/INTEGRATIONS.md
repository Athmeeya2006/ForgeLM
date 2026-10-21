# Integrations

Every surface below talks to the same local firewall process
(`forge-firewall`, default `http://127.0.0.1:8080`). Text is redacted on your
machine; only the redacted version reaches the provider, the log, or the
colleague. Replies are restored locally.

- [Start the firewall](#start-the-firewall)
- [Claude Code](#claude-code)
- [Continue, Aider, any OpenAI SDK](#continue-aider-any-openai-sdk)
- [Anthropic and OpenAI Python SDKs](#anthropic-and-openai-python-sdks)
- [Browser extension (ChatGPT, Claude, Gemini)](#browser-extension)
- [Logs: pipes, Kubernetes, Vector, Fluent Bit](#logs)
- [CI: block PII and secrets in pull requests](#ci-gate)
- [Policy-as-code](#policy-as-code)
- [Audit log](#audit-log)
- [Choosing a profile and a style](#profiles-and-styles)
- [Security notes](#security-notes)

## Start the firewall

```bash
# from a clone of this repo
pip install -e .                    # editable, so it finds build/ and weights/; add [files] for uploads
forge-firewall                      # starts the C++ engine too if build/server + weights exist
forge-firewall --policy policies/coding.yaml --port 8080

# or in Docker (engine + firewall in one container)
docker compose -f deploy/docker-compose.yml up -d
curl -s localhost:8080/health
```

Without the engine binary or weights the firewall still runs: secrets and
structured identifiers are pattern-based and do not need the model (`/health`
reports `"engine": "down"`).

## Claude Code

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_CUSTOM_HEADERS="x-firewall-profile: coding" \
claude
```

What happens on every request to `/v1/messages`:

- `system`, every message's text, **tool results** (file contents, command
  output: where `.env` files and customer emails in logs end up) and tool_use
  input are redacted.
- Earlier assistant turns are redacted again: they carry the restored originals
  back from the client.
- `thinking` / `redacted_thinking` blocks are forwarded byte-identical; they are
  signed, and any change would make the API reject the conversation. For the
  same reason the model's thinking is shown with placeholders, not restored.
- Streaming is real. Placeholders split across events (`[EMA` + `IL_1]`) are
  held back until complete, then restored, for text and tool-use JSON.
- `count_tokens`, query strings (`?beta=true`) and upstream errors (429/529
  with `retry-after`) pass through, so client retries keep working.
- Redaction is deterministic and cached by content hash, so the unchanged
  history of a long session costs nothing on later turns and the provider's
  prompt cache still hits.

To keep your provider key out of every client, set
`ANTHROPIC_UPSTREAM_API_KEY` on the firewall instead.

## Continue, Aider, any OpenAI SDK

Point the OpenAI base URL at `http://127.0.0.1:8080/v1`:

| Tool | Setting |
|---|---|
| OpenAI SDKs / most tools | `OPENAI_BASE_URL=http://127.0.0.1:8080/v1` |
| Aider | `aider --openai-api-base http://127.0.0.1:8080/v1` |
| Continue | `"apiBase": "http://127.0.0.1:8080/v1"` in the model config |
| LibreChat / Open WebUI | custom OpenAI endpoint |

All roles are redacted (including `tool` results and assistant history), tool
call arguments are redacted and restored as JSON, `stream: true` streams for
real, and `GET /v1/models` is passed through. Upstream:
`UPSTREAM_BASE_URL` (default `https://api.openai.com`), key from the incoming
`Authorization` header or `UPSTREAM_API_KEY`. Pick a profile per client with
the `x-firewall-profile` header, or `"policy": {"profile": "coding"}` in the
body (removed before forwarding).

Not supported:

- **Cursor**: it sends custom-model requests from Cursor's own servers, so they
  can never reach a firewall on your `127.0.0.1`. Exposing the firewall
  publicly to make that work would defeat its purpose.
- The OpenAI Responses API (`/v1/responses`, used by Codex CLI).

## Anthropic and OpenAI Python SDKs

```python
from anthropic import Anthropic
client = Anthropic(base_url="http://127.0.0.1:8080",
                   default_headers={"x-firewall-style": "pseudonym"})

from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1")
```

Responses carry `x_firewall: {engine, entities_redacted}` (non-streaming) or
`x-firewall-engine` / `x-firewall-entities` headers (streaming).

## Browser extension

For chat UIs where there is no base URL to change (most leaks happen here).

1. Start the firewall (above).
2. Open `chrome://extensions`, enable Developer mode, "Load unpacked", choose
   the `extension/` folder of this repo. Works in Chrome, Edge, Brave, Arc.
3. Use chatgpt.com, claude.ai or gemini.google.com as usual.

- **Paste:** clipboard text is redacted before it lands in the composer.
- **Send:** Enter or the send button scans the composer first; if anything is
  found it is replaced and you review it (toggle "Review before sending" off to
  send immediately).
- **Replies:** placeholders in the page are shown with your originals again,
  on this device only. The mapping lives in the tab and in the firewall's
  memory (`session_id` per tab, expires after an hour idle).
- **Fail closed:** if the firewall is not running, pastes and sends are blocked
  (toggle in the popup).

The extension only has permission to talk to `127.0.0.1` / `localhost`.
Site selectors live in `extension/sites.js`; chat UIs change often, so that is
the file to update when a site redesign breaks the send-button hook.

## Logs

`forge-redact` is a stdin to stdout filter. It runs fully offline by default
(secrets + structured identifiers, no model, no network) with profile `logs`
and style `hash`: the same customer email becomes the same `[EMAIL:3fa9c2b1]`
on every line, so you can still follow one user's requests without the log
containing who they are. Set `FIREWALL_HASH_KEY` to keep tokens stable across
restarts and machines.

```bash
kubectl logs -f deploy/api | forge-redact
tail -n0 -F /var/log/app.log | forge-redact >> /var/log/app.scrubbed.log
forge-redact app.log --stats > app.scrubbed.log
forge-redact --profile dpdp --engine-url http://127.0.0.1:8081 < tickets.txt   # use the SLM for names
```

JSON lines stay valid JSON (only string values are scrubbed). Timestamps,
numeric ids and epoch seconds are left alone by the `logs` profile.

- **Kubernetes sidecar:** [deploy/k8s/log-scrub-sidecar.yaml](../deploy/k8s/log-scrub-sidecar.yaml):
  the app writes to a shared volume, the sidecar writes the scrubbed copy, and
  your shipper reads only the scrubbed directory.
- **Vector:** [deploy/logging/vector.toml](../deploy/logging/vector.toml) (`exec` source in streaming mode).
- **Fluent Bit:** [deploy/logging/fluent-bit.conf](../deploy/logging/fluent-bit.conf) (tail the scrubbed copy).
- **HTTP:** `POST /v1/scrub` with `{"lines": [...]}` or an NDJSON body.

## CI gate

`--fail-on-find` exits 3 when anything was redacted. Copy
[deploy/ci/pii-gate.yml](../deploy/ci/pii-gate.yml) into your repository to
fail pull requests that add keys or personal data:

```bash
git diff --unified=0 origin/main...HEAD | grep '^+' | grep -v '^+++' \
  | forge-redact --profile coding --fail-on-find --stats > /dev/null
```

## Policy-as-code

`FIREWALL_POLICY_FILE=policies/dpdp.yaml` (or `forge-firewall --policy ...`)
sets the deployment defaults. See [policies/example.yaml](../policies/example.yaml)
for every key: base profile, include/exclude types, style, `allow_values`,
`allow_patterns`, organisation `custom_terms`, and `block` (types that make the
firewall refuse the request with 403 instead of forwarding it). An invalid file
stops the firewall from starting; it never silently weakens. Clients can pick
a profile per request but cannot override the file's allowlist, custom terms
or block list.

Ready-made: `coding.yaml`, `logs.yaml`, `dpdp.yaml`, `hipaa.yaml`, `legal.yaml`.

## Audit log

`FIREWALL_AUDIT_LOG=/data/audit.jsonl` appends one JSON line per request:
time, endpoint, policy, engine, per-type counts, blocked types, latency,
upstream status, and `values`: keyed HMAC-SHA256 hashes of each redacted value
(`FIREWALL_HASH_KEY`). Never the values themselves. An auditor holding the key
can answer "was this customer's email ever sent upstream?" by hashing it; the
log alone discloses nothing. The file is created `0600` and written with one
atomic append per event.

## Profiles and styles

| Profile | Redacts | Use for |
|---|---|---|
| `secrets_only` | API keys, tokens, private keys, passwords, connection strings, webhooks | the lightest touch |
| `coding` | secrets + email, phone, card, SSN, Aadhaar/PAN/IFSC, IBAN, UPI | coding assistants (no name/IP/date guessing in code) |
| `logs` | secrets + email, phone, IP, MAC, card, SSN, ids, IBAN, UPI, crypto, GPS | log pipelines |
| `standard` | everything structured + names and addresses | default |
| `dpdp` | standard + quasi-identifiers | India DPDP Act 2023 |
| `hipaa` | standard + MRN, health plan ids, licenses, URLs, dates, ZIPs, ages over 89 + quasi | HIPAA Safe Harbor (diagnoses are kept) |
| `legal` | everything | eDiscovery productions |
| `strict` | everything + health keywords | maximum |

| Style | Example | Reversible |
|---|---|---|
| `placeholder` | `[NAME_1]` | yes |
| `pseudonym` | `Anita Rao`, `+91 82795 87599`, Luhn-valid fake card, SSN in the never-issued 9xx range | yes; best upstream answer quality |
| `hash` | `[EMAIL:3fa9c2b1]` | yes in-session; stable across sessions with a fixed key |
| `block` | `███████` | no |

Secrets always get a placeholder whose original is withheld from the mapping
(unless `RETURN_SECRET_MAPPING=true`), so a key can never round-trip back.

## Security notes

- The firewall sees your plaintext. Bind it to `127.0.0.1` (the default and
  what `deploy/docker-compose.yml` does); do not expose it without auth.
- Mappings live in process memory only and are never written to disk; browser
  sessions expire after `FIREWALL_SESSION_TTL_S` (default 3600 s) idle.
- Error messages never echo exception text, which could contain the values
  being redacted.
- Images, audio and base64 documents in chat requests are replaced with a text
  marker (fail closed) unless `FIREWALL_BINARY_PARTS=pass`.
- The public demo at https://forgelm-firewall.vercel.app runs in the cloud
  (pattern tiers only, no passthrough, no uploads). It exists to show the
  behaviour; do not paste real data there.
