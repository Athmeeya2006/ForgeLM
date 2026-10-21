#!/usr/bin/env bash
# Extension tests: content.js in headless Chrome (harness.html, stubbed
# runtime) and background.js in Node against a live firewall.
#   bash extension/test/run.sh [firewall-url]
set -euo pipefail
cd "$(dirname "$0")/../.."
URL="${1:-http://127.0.0.1:8080}"
CHROME="${CHROME:-$(command -v google-chrome || command -v chromium || command -v chromium-browser)}"
PROFILE="$(mktemp -d)"
trap 'rm -rf "$PROFILE"' EXIT
out=$("$CHROME" --headless=new --disable-gpu --no-sandbox --user-data-dir="$PROFILE" \
      --allow-file-access-from-files --virtual-time-budget=5000 \
      --dump-dom "file://$PWD/extension/test/harness.html" 2>/dev/null \
      | sed -n '/id="result"/,/<\/pre>/p' | sed 's/<[^>]*>//g')
echo "$out"
echo "$out" | grep -q "^DONE" || { echo "harness did not finish"; exit 1; }
if echo "$out" | grep -q "^FAIL"; then exit 1; fi
node extension/test/background.test.mjs "$URL"
