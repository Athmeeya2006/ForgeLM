#!/usr/bin/env bash
# Assemble the public demo bundle for Vercel in dist/vercel/ (secrets + pattern
# tiers, no SLM, no passthrough; see proxy/settings.py `demo`). Deploy with:
#   bash tools/build_vercel.sh && cd dist/vercel && vercel deploy
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=dist/vercel
# keep the Vercel project link (.vercel/) across rebuilds
find "$OUT" -mindepth 1 -maxdepth 1 ! -name .vercel -exec rm -rf {} + 2>/dev/null || true
mkdir -p "$OUT/api"
rsync -a --exclude tests --exclude __pycache__ proxy "$OUT/"
mkdir -p "$OUT/configs" && cp configs/slm.yaml "$OUT/configs/slm.yaml"
cat > "$OUT/api/index.py" <<'PY'
"""Vercel entry point: the firewall app in public-demo mode."""
import os
import sys

os.environ["FIREWALL_DEMO"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proxy.app import app  # noqa: E402,F401
PY
cat > "$OUT/requirements.txt" <<'TXT'
fastapi>=0.110
httpx>=0.27
pyyaml>=6.0
python-multipart>=0.0.9
TXT
cat > "$OUT/vercel.json" <<'JSON'
{
  "functions": { "api/index.py": { "maxDuration": 10 } },
  "headers": [
    {
      "source": "/(.*)",
      "headers": [
        { "key": "X-Content-Type-Options", "value": "nosniff" },
        { "key": "Referrer-Policy", "value": "no-referrer" },
        { "key": "X-Frame-Options", "value": "DENY" }
      ]
    }
  ]
}
JSON
echo "built $OUT ($(du -sh "$OUT" | cut -f1))"
