# ForgeLM

A small GPT-style language model trained from scratch in PyTorch, and a CPU
inference engine for it written from scratch in C++. No `llama.cpp`, `ggml`,
ONNX, or libtorch is used for inference - the matmuls, attention, KV-cache,
int4 quantizer, sampler, and server are all in this repo.

The goal was to start with a naive forward pass and make it fast one step at a
time, checking after each step that the output still matches the PyTorch model
and that the speedup actually shows up in a benchmark.

On the 0.86M-parameter byte-level model here, single-stream decode goes from
20 tok/s (naive, recompute the whole sequence every token) to about 6,360 tok/s
after adding a KV-cache and hand-written AVX2 kernels - roughly 312x. On top of
that: 4-bit quantization makes the weights ~7x smaller, there's a paged
KV-cache with continuous batching for serving several requests at once, and
greedy speculative decoding whose output matches plain greedy decoding exactly.
The full table is in [BENCHMARKS.md](BENCHMARKS.md).

The 0.86M model is a development model: byte-level, trained on a small synthetic
corpus so it trains in a couple of minutes on a CPU. Its samples are simple and
repetitive. The engine doesn't care about model size - the loader reads all the
dimensions from the file header, so a bigger model (say TinyStories at 10-30M,
trained on a GPU) drops in by re-exporting `model.bin`, no code changes.

## Run it

The weights load from a single `model.bin` file. Start the server:

```bash
./build/server --weights weights/model.bin --port 8080
```

Then send it a prompt over HTTP:

```bash
curl -s -X POST localhost:8080/generate \
     -d '{"prompt":"Once upon a time","max_tokens":80}'
# {"text":", Leo the brave frog lived near the house. The bird said, ...","tokens":80}
```

It's a byte-level model, so any string works as a prompt and the reply is raw
text. For a one-off generation without running a server, use the bench binary:

```bash
./build/bench --weights weights/model.bin --prompt "Once upon a time" --n 80
```

## Results

Intel i7 (AVX2), g++ 13 `-O3 -march=native` (no `-ffast-math`), prompt
`"Once upon a time"`, greedy, seed 1337, single core. Decode tok/s is the main
number.

| Phase | Engine | Decode tok/s | Speedup vs naive | Correctness check |
|------:|--------|-------------:|-----------------:|-------------------|
| 2 | Naive C++ (no cache) | 20.4 | 1.0x | logits match PyTorch, max\|delta\|=1.3e-5 |
| 3 | + KV-cache | 2,620 | 128.6x | identical to naive (delta=0) |
| 4 | + 4-bit quant (int4, group 64) | 1,621 | 79.6x | 7.11x smaller weights, perplexity +1.37% |
| 5 | + AVX2/FMA kernels | 6,359 | 312x | logits match, max\|delta\|=1.2e-5 |
| 6 | + speculative decoding | 4,169 | 0.87x | output identical to greedy, accept 50.6% |
| 7 | + paged cache + continuous batching | 8,362 (16 requests) | 1.21x (under load) | paged matches contiguous, 9.5e-6 |

A few things worth knowing about these numbers:

- The two real single-stream wins are the KV-cache (algorithmic, ~128x) and the
  AVX2/FMA kernels (~2.4x). The kernel win is real because g++ won't vectorize a
  float sum on its own without `-ffast-math` (it would change the rounding), so
  writing the SIMD by hand actually helps.
- 4-bit quantization is a memory win, not a speed win on this model. The weights
  fit in cache, so decode is compute-bound and unpacking the 4-bit values just
  adds work. It speeds up decode on larger models where loading the weights from
  memory is the bottleneck.
- Speculative decoding is correct (same output as greedy) and does half as many
  big-model forward passes, but it isn't faster in wall-clock here for the same
  reason as above: on a tiny CPU model the verify step is compute-bound. It pays
  off when the big model's forward pass is the bottleneck (large models, or GPUs
  that verify several tokens at once).
- Continuous batching is the win under load: 16 requests run together hit
  8,362 tok/s aggregate vs 6,921 run one at a time, because the weights are read
  once per batched step instead of once per request.

## What's written from scratch

- Engine (C++17): mmap weight loader, scalar and AVX2 matmul, LayerNorm,
  tanh-GELU, causal multi-head attention, contiguous and paged KV-cache, grouped
  int4 quantization with dequant in the matmul, greedy/temperature/top-k/top-p
  sampling, speculative decoding, and the batching serve loop. The only thing
  borrowed is the HTTP socket handling.
- Training (PyTorch): the GPT-2-style architecture in
  [train/model.py](train/model.py) is hand-written. PyTorch handles autograd.

## Layout

```
train/    PyTorch: model.py (the GPT), tokenizer, train, export, reference
engine/   C++ engine: src/ (kernels, model, kv/paged cache, quant, sampler,
          speculative, server), tests/ (parity), bench/, tools/
docs/     WEIGHT_FORMAT.md - the binary format shared by the exporter and loader
configs/  tiny.yaml (the model), draft.yaml (the speculative draft model)
```

## Build and reproduce

```bash
# training side (Python)
python3 -m venv .venv && . .venv/bin/activate
pip install numpy pyyaml
pip install torch --index-url https://download.pytorch.org/whl/cpu

python tools/gen_sample.py                                   # makes data/sample.txt
python train/train.py  --config configs/tiny.yaml            # trains the model -> ckpt/best.pt
python train/train.py  --config configs/draft.yaml           # trains the speculative draft
python train/export.py --ckpt ckpt/best.pt        --out weights/model.bin
python train/export.py --ckpt ckpt_draft/best.pt  --out weights/draft.bin
python train/reference.py --ckpt ckpt/best.pt --prompt "Once upon a time" \
       --out tests/golden_logits.bin                         # reference logits for the test

# engine side (C++)
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure                  # checks C++ output vs PyTorch

# benchmarks
taskset -c 0 ./build/bench --weights weights/model.bin --n 256 --cache 0   # naive baseline
taskset -c 0 ./build/bench --weights weights/model.bin --n 256             # KV-cache + AVX2
./build/quant_eval --weights weights/model.bin --data data/sample.txt      # int4 quality + size
OMP_NUM_THREADS=1 ./build/spec_bench  --target weights/model.bin --draft weights/draft.bin --K 2
OMP_NUM_THREADS=1 ./build/serve_bench --weights weights/model.bin --reqs 16 --n 128
```
