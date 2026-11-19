# WEIGHT_FORMAT.md - binary specs (v2)

Contracts between the Python side (`train/export.py`, `train/tokenizer.py`)
and the C++ loaders (`engine/src/model.cpp`, `engine/src/tokenizer.cpp`).
If you change anything here, change both sides **in the same commit** and bump
the version. v1 (GPT-2-style: learned positions, LayerNorm, GELU, biases) is
retired; see git history for its spec.

There are two artifacts:

| File            | Magic  | Written by           | Read by                  |
|-----------------|--------|----------------------|--------------------------|
| `model.bin`     | `FLM2` | `train/export.py`    | `engine/src/model.cpp`   |
| `tokenizer.bin` | `FLT1` | `train/tokenizer.py` | `engine/src/tokenizer.cpp` |

All multi-byte values are **little-endian**. All model tensor data is
**float32**, row-major, contiguous, exactly as `nn.Linear`/`nn.Embedding`
store it in PyTorch.

---

## `model.bin` (FLM2)

Architecture: decoder-only, Llama-style. **RoPE** positions (no learned wpe),
**RMSNorm** (no bias), **SwiGLU** MLP, no biases anywhere, embeddings tied to
`lm_head`.

### Header (256 bytes, zero-padded)

| Offset | Type      | Field            | Meaning                                   |
|-------:|-----------|------------------|-------------------------------------------|
|   0    | char[4]   | `magic`          | `'F','L','M','2'`                          |
|   4    | int32     | `version`        | `2`                                        |
|   8    | int32     | `vocab_size`     | token vocabulary size (incl. specials)     |
|  12    | int32     | `n_layer`        | transformer blocks                         |
|  16    | int32     | `n_head`         | attention heads (divides `n_embd`)         |
|  20    | int32     | `n_embd`         | model dim `C`                              |
|  24    | int32     | `block_size`     | max context (rope table length)            |
|  28    | int32     | `ffn_hidden`     | SwiGLU hidden dim `H`                      |
|  32    | int32     | `tie_embeddings` | always `1`                                 |
|  36    | float32   | `rms_eps`        | RMSNorm epsilon (`1e-5`)                   |
|  40    | float32   | `rope_theta`     | RoPE base (`10000.0`)                      |
|  44    | byte[212] | `_pad`           | zeros. Total header = 256 bytes.           |

### Tensor data - fixed order

`C = n_embd`, `H = ffn_hidden`, `V = vocab_size`, `L = n_layer`.
`nn.Linear(in, out)` weight is `[out, in]` row-major; `y = x @ W^T` (no bias).

```
wte            [V, C]      token embedding (tied lm_head)

for layer in 0..L-1:
    rms_1.weight        [C]
    attn.c_attn.weight  [3C, C]   fused QKV projection
    attn.c_proj.weight  [C, C]    attention output proj
    rms_2.weight        [C]
    mlp.w_gate.weight   [H, C]    SwiGLU gate
    mlp.w_up.weight     [H, C]    SwiGLU up
    mlp.w_down.weight   [C, H]    SwiGLU down

rms_f.weight   [C]        final RMSNorm
```

Total float count: `V*C + L*(C + 3C*C + C*C + C + H*C + H*C + C*H) + C`.
Exporter asserts bytes written match; loader asserts file size matches
(the drift trip-wire).

### Architecture conventions (must match in C++)

- **RMSNorm**: `y = x * rsqrt(mean(x^2) + rms_eps) * weight`. Biased mean over
  the `C` channels, per token. No mean subtraction, no bias.
- **RoPE** (half-split / rotate-half form): `hd = C / n_head`, `half = hd/2`.
  Tables, computed in float32 at load:
  `inv_freq[i] = rope_theta^(-2i/hd)` for `i in [0, half)`;
  `cos[p][i] = cos(p * inv_freq[i])`, `sin[p][i] = sin(p * inv_freq[i])`.
  Applied to **q and k only**, per head, at that token's absolute position `p`:
  ```
  out[i]        = x[i]      * cos[p][i] - x[i+half] * sin[p][i]
  out[i+half]   = x[i+half] * cos[p][i] + x[i]      * sin[p][i]
  ```
  Cached k is stored **post-rope** (rotation depends only on k's own position).
- **Attention**: causal multi-head. Scores `= q.k / sqrt(hd)` (post-rope),
  mask positions `> t` to `-inf`, softmax over keys, weighted sum of v.
- **SwiGLU**: `y = w_down( silu(w_gate(x)) * w_up(x) )`,
  `silu(x) = x * sigmoid(x) = x / (1 + e^(-x))` - exact, not approximated.
- **Block**: pre-norm residual: `x += attn(rms_1(x)); x += mlp(rms_2(x))`.
- **Positions**: RoPE only. `h = wte[token]` (no positional embedding added).
- Final logits: `rms_f(x) @ wte^T` (weight tying).
- No dropout at inference.

---

## `tokenizer.bin` (FLT1)

Byte-level BPE. 256 base byte tokens; merge `i` creates id `256+i`; special
tokens occupy the top ids. The id->bytes vocab is **derived from the merges**
at load time (single source of truth). Pre-tokenizer and merge-loop semantics
are defined by the mirrored implementations in `train/tokenizer.py` and
`engine/src/tokenizer.cpp`, enforced by the `tokenizer_roundtrip` ctest.

```
char[4]  magic     'F','L','T','1'
u32      version   1
u32      vocab_size          # 256 + n_merges + n_special
u32      n_base    256
u32      n_merges
u32      n_special
n_merges  x (u16 left, u16 right)         # merge i -> id 256+i
n_special x (u16 id, u16 len, byte[len])  # utf-8 name, e.g. <|endoftext|>
```

Special ids must be contiguous after the merge ids. `<|endoftext|>` is the
document separator / stop token.

---

## `encoder.bin` (FLE1): PII tagging encoder

Written by `train/encoder.py export`, read by `engine/src/encoder.cpp`.
Bidirectional version of the v2 blocks (RoPE, RMSNorm, SwiGLU, no biases in
the trunk, no causal mask), untied input embedding, and a linear tagging head
with bias.

### Header (256 bytes, zero-padded)

| Offset | Type    | Field        | Meaning                                         |
|-------:|---------|--------------|-------------------------------------------------|
|   0    | char[4] | `magic`      | `'F','L','E','1'`                                |
|   4    | int32   | `version`    | `1`                                              |
|   8    | int32   | `vocab_size` | must equal the tokenizer's vocab                 |
|  12    | int32   | `n_layer`    |                                                  |
|  16    | int32   | `n_head`     |                                                  |
|  20    | int32   | `n_embd`     | `C`                                              |
|  24    | int32   | `block_size` | max tokens per window (rope table length)        |
|  28    | int32   | `ffn_hidden` | `H`                                              |
|  32    | int32   | `n_labels`   | `1 + 2 * K` (O, then B-/I- per type)             |
|  36    | float32 | `rms_eps`    |                                                  |
|  40    | float32 | `rope_theta` |                                                  |
|  44    | int32   | `types_len`  | byte length of the type list                     |
|  48    | bytes   | `types`      | comma-separated type names, e.g. `NAME,PHONE,...` |

### Tensor data (float32, this order)

```
wte            [V, C]
per layer:     rms_1 [C], c_attn [3C, C], c_proj [C, C], rms_2 [C],
               w_gate [H, C], w_up [H, C], w_down [C, H]
rms_f          [C]
head.weight    [n_labels, C]
head.bias      [n_labels]
```

Label `0` is O; label `1 + 2k` is `B-types[k]`, `2 + 2k` is `I-types[k]`.
Decoding (thresholds, repair of I without B, score = mean token probability,
byte to code point offsets) is specified in `train/tagging.py` and mirrored by
`Encoder::decode`. Sequences longer than `block_size` run in windows with a
`min(64, block_size / 4)` token margin; each token takes the window where it is
most central. Parity: `engine/tests/test_encoder.cpp` (logits and windowed
probabilities < 1e-4, identical spans).
