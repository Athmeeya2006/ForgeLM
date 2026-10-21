#!/usr/bin/env bash
# End-to-end with the OFFICIAL anthropic + openai SDKs:
#   SDK -> firewall -> fake provider (localhost). No real API key, no usage.
# Checks restore (plain + streamed text + streamed tool-use JSON + pseudonyms)
# and that the provider never received the personal data.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-.venv/bin/python}"
TMP="$(mktemp -d)"
"$PY" -m venv "$TMP/venv" && "$TMP/venv/bin/pip" install -q anthropic openai
"$PY" tools/e2e/fake_provider.py 18401 "$TMP/provider.log" & P1=$!
ANTHROPIC_UPSTREAM_BASE_URL=http://127.0.0.1:18401 UPSTREAM_BASE_URL=http://127.0.0.1:18401 \
  "$PY" -m uvicorn proxy.app:app --port 18400 --log-level warning & P2=$!
trap 'kill $P1 $P2 2>/dev/null || true; rm -rf "$TMP"' EXIT
for i in $(seq 1 30); do curl -sf localhost:18400/health >/dev/null && break; sleep 0.5; done
"$TMP/venv/bin/python" tools/e2e/sdk_e2e.py http://127.0.0.1:18400 "$TMP/provider.log"
