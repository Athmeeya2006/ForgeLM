#!/usr/bin/env bash
# Build ONE executable that bundles the C++ engine, the weights and the
# firewall (Python runtime included): dist/forgelm-<os>-<arch>.
# Needs build/server + weights/{encoder,model,tokenizer}.bin and PyInstaller
# (build-time only; DECISIONS.md). The result runs on Linux hosts with a glibc
# at least as new as the build machine's and libgomp present.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python3}"
OUT="forgelm-$(uname -s | tr A-Z a-z)-$(uname -m)"
[ -x build/server ] || { echo "build the engine first: cmake --build build"; exit 1; }
"$PY" -m PyInstaller --onefile --clean --noconfirm --name "$OUT" \
  --distpath dist --workpath build/pyinstaller --specpath build/pyinstaller \
  --paths . \
  --collect-submodules proxy --collect-submodules uvicorn \
  --hidden-import proxy.app \
  --add-binary "$PWD/build/server:build" \
  --add-data "$PWD/weights/encoder.bin:weights" \
  --add-data "$PWD/weights/model.bin:weights" \
  --add-data "$PWD/weights/tokenizer.bin:weights" \
  --add-data "$PWD/configs/slm.yaml:configs" \
  --add-data "$PWD/configs/tag_thresholds.json:configs" \
  --add-data "$PWD/train/tokenizer.py:train" \
  --add-data "$PWD/proxy/static:proxy/static" \
  --add-data "$PWD/proxy/policies:proxy/policies" \
  --add-data "$PWD/policies:policies" \
  tools/forgelm_bin.py
ls -la "dist/$OUT"
