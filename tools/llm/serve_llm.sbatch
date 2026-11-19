#!/usr/bin/env bash
#SBATCH --job-name=forge-llm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
# Evaluation-only upstream LLM on one cluster GPU: an OpenAI-compatible
# endpoint (chat completions with tool calling) used as the "cloud" model for
# the RAG and agent benchmarks, so those runs cost nothing. NOT part of the
# firewall or engine/: llama.cpp is built here from source only to host the
# evaluation model.
#
#   sbatch -A <acct> -p <part> tools/llm/serve_llm.sbatch
#
# Model: Qwen2.5-7B-Instruct, Q4_K_M GGUF (Apache 2.0), from
# bartowski/Qwen2.5-7B-Instruct-GGUF. The endpoint URL is written to
# $FORGE_SHARE/llm/endpoint, with the llama.cpp commit and the model sha256.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
. tools/slurm/common.sh
SCR="$(forge_scratch)" || exit 1
W="$SCR/forgelm_llm"
mkdir -p "$W" "$FORGE_SHARE/llm"
PORT="${LLM_PORT:-8090}"
MODEL_URL="${LLM_MODEL_URL:-https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf}"
MODEL="$W/$(basename "$MODEL_URL")"
REF="${LLAMA_CPP_REF:-master}"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
export PATH="/usr/local/cuda/bin:$PATH"

if [ ! -x "$W/llama.cpp/build/bin/llama-server" ]; then
  rm -rf "$W/llama.cpp"
  git clone -q --depth 1 --branch "$REF" https://github.com/ggml-org/llama.cpp "$W/llama.cpp"
  cmake -S "$W/llama.cpp" -B "$W/llama.cpp/build" -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="61;75" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "$W/llama.cpp/build" -j "${SLURM_CPUS_PER_TASK:-6}" --target llama-server >/dev/null
fi
COMMIT="$(git -C "$W/llama.cpp" rev-parse HEAD)"
# refuse to serve on CPU: some nodes have a broken CUDA stack, and llama.cpp
# would silently fall back to CPU (about 7 tokens/s for this model)
if ! "$W/llama.cpp/build/bin/llama-server" --list-devices 2>&1 | grep -q CUDA; then
  echo "no usable CUDA device on $(hostname); exclude this node" >&2
  exit 1
fi

if [ ! -s "$MODEL" ]; then
  curl -fsSL -o "$MODEL.part" "$MODEL_URL" && mv "$MODEL.part" "$MODEL"
fi
SHA="$(sha256sum "$MODEL" | cut -d' ' -f1)"

cat > "$FORGE_SHARE/llm/endpoint.json" <<EOF
{"url": "http://$(hostname):$PORT", "model": "qwen2.5-7b-instruct-q4_k_m",
 "gguf": "$(basename "$MODEL")", "gguf_sha256": "$SHA", "source": "$MODEL_URL",
 "license": "Apache-2.0", "llama_cpp_commit": "$COMMIT",
 "gpu": "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)",
 "slurm_job": "${SLURM_JOB_ID:-}", "started": "$(date -Is)"}
EOF
echo "http://$(hostname):$PORT" > "$FORGE_SHARE/llm/endpoint"
cat "$FORGE_SHARE/llm/endpoint.json"
exec "$W/llama.cpp/build/bin/llama-server" -m "$MODEL" --host 0.0.0.0 --port "$PORT" \
  -ngl 99 -c 32768 --parallel 4 --jinja --temp 0 --alias qwen2.5-7b-instruct
