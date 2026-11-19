#!/usr/bin/env bash
# Real Anthropic-protocol CLI client -> firewall -> fake provider (localhost).
# The client is the `claude` CLI, configured only through ANTHROPIC_BASE_URL.
# No real key (apiKeyHelper echoes a fake one), isolated config dir, no usage.
# Passes when the provider never receives the planted personal data.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-.venv/bin/python}"
TMP="$(mktemp -d)"
"$PY" tools/e2e/fake_provider.py 18411 "$TMP/provider.log" & P1=$!
ANTHROPIC_UPSTREAM_BASE_URL=http://127.0.0.1:18411 \
  "$PY" -m uvicorn proxy.app:app --port 18410 --log-level warning & P2=$!
trap 'kill $P1 $P2 2>/dev/null || true; [ -n "${KEEP:-}" ] && echo "kept $TMP" || rm -rf "$TMP"' EXIT
for i in $(seq 1 30); do curl -sf localhost:18410/health >/dev/null && break; sleep 0.5; done
mkdir -p "$TMP/cfg" "$TMP/work"
(cd "$TMP/work" && CLAUDE_CONFIG_DIR="$TMP/cfg" ANTHROPIC_BASE_URL=http://127.0.0.1:18410 \
  DISABLE_TELEMETRY=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
  claude -p "My customer is Priya Sharma, email priya.sharma@acme.com, card 4111 1111 1111 1111. Say hi." \
    --settings '{"apiKeyHelper":"echo sk-ant-fake-not-real"}' < /dev/null > "$TMP/out.txt")
fail=0
for v in "Priya" "priya.sharma@acme.com" "4111 1111 1111 1111"; do
  n=$(grep -c "$v" "$TMP/provider.log" || true)
  echo "provider saw '$v': $n"; [ "$n" = "0" ] || fail=1
done
grep -q "priya.sharma@acme.com" "$TMP/out.txt" && echo "client output restored: yes" || { echo "client output restored: NO"; tail -c 600 "$TMP/out.txt"; fail=1; }
exit $fail
