#!/usr/bin/env bash
# Zip the browser extension for "Load unpacked" sharing or a store upload.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
VER=$(python3 -c "import json;print(json.load(open('extension/manifest.json'))['version'])")
OUT="dist/forgelm-extension-$VER.zip"
rm -f "$OUT"
(cd extension && zip -qr "../$OUT" . -x 'test/*')
echo "$OUT ($(du -h "$OUT" | cut -f1))"
