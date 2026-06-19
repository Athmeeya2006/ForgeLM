# WEIGHT_FORMAT.md - `model.bin` binary spec (v1)

This is the **contract** between the Python exporter (`train/export.py`) and the
C++ loader (Phase 2, `engine/src/model.cpp`). If you change anything here,
change both sides **in the same commit** and bump the version.

The file is: a fixed-size **header**, followed by **raw tensor data** in a
**documented fixed order**. There is no per-tensor table - offsets are derived
from the config (the same computation on both sides). The exporter asserts that
the bytes it writes equal the bytes the order implies; the loader asserts the
file size equals the implied size. This is the drift trip-wire.

All multi-byte values are **little-endian** (x86). All tensor data is
**float32**, **row-major**, **contiguous**, exactly as `nn.Linear`/`nn.Embedding`
store it in PyTorch.

## Header (256 bytes, zero-padded)

| Offset | Type      | Field            | Meaning                                            |
|-------:|-----------|------------------|----------------------------------------------------|
|   0    | char[4]   | `magic`          | `'F','L','M','1'` (0x464C4D31 as bytes)            |
|   4    | int32     | `version`        | `1`                                                |
|   8    | int32     | `vocab_size`     | token vocabulary size (256 for byte-level)         |
|  12    | int32     | `n_layer`        | number of transformer blocks                       |
|  16    | int32     | `n_head`         | attention heads (must divide `n_embd`)             |
|  20    | int32     | `n_embd`         | embedding / model dim                              |
|  24    | int32     | `block_size`     | max context length (positions in `wpe`)            |
|  28    | int32     | `ffn_hidden`     | MLP hidden dim (typically `4 * n_embd`)            |
|  32    | int32     | `tie_embeddings` | `1` if lm_head shares `wte` (we always tie -> 1)    |
|  36    | float32   | `ln_eps`         | LayerNorm epsilon (we use `1e-5`)                  |
|  40    | byte[216] | `_pad`           | zeros; reserved. Total header = 256 bytes.         |

Header is padded to 256 bytes so tensor data starts 64-byte aligned relative to
a page-aligned `mmap` base (256 % 64 == 0). Loaders should still use unaligned
SIMD loads (`_mm256_loadu_ps`) to be safe.

## Tensor data - fixed order

Let `C = n_embd`, `H = ffn_hidden`, `V = vocab_size`, `L = n_layer`,
`T = block_size`. PyTorch `nn.Linear(in, out)` weight has shape `[out, in]`
row-major, and computes `y = x @ W^T + b`. We store the weight exactly as
`[out, in]` so each output row is a contiguous dot-product over the input - the
natural layout for our matmul kernels.

Tensors are written **in this exact order**:

```
wte            [V, C]      token embedding            (nn.Embedding.weight)
wpe            [T, C]      positional embedding        (nn.Embedding.weight)

for layer in 0..L-1:
    ln_1.weight   [C]
    ln_1.bias     [C]
    attn.c_attn.weight  [3C, C]   fused QKV projection   (out=3C, in=C)
    attn.c_attn.bias    [3C]
    attn.c_proj.weight  [C, C]    attention output proj  (out=C, in=C)
    attn.c_proj.bias    [C]
    ln_2.weight   [C]
    ln_2.bias     [C]
    mlp.c_fc.weight     [H, C]    MLP up projection      (out=H, in=C)
    mlp.c_fc.bias       [H]
    mlp.c_proj.weight   [C, H]    MLP down projection    (out=C, in=H)
    mlp.c_proj.bias     [C]

ln_f.weight    [C]        final LayerNorm
ln_f.bias      [C]
```

`lm_head` is **tied** to `wte` (`tie_embeddings == 1`): logits = `x @ wte^T`.
No separate lm_head tensor is stored.

Total float count:
`V*C + T*C + L*(2C + 3C*C + 3C + C*C + C + 2C + H*C + H + C*H + C) + 2C`.
The exporter computes this and asserts it matches bytes written / 4.

## Architecture conventions (must match in C++)

- **LayerNorm**: `y = (x - mean) / sqrt(var + ln_eps) * weight + bias`, where
  `var` is the **biased** variance (divide by `C`, not `C-1`), computed per
  token over the `C` channels. `ln_eps` from the header.
- **Attention**: causal, multi-head. `head_dim = C / n_head`. Split the fused
  QKV output into Q,K,V each `[T, C]`, reshape to `[n_head, T, head_dim]`.
  Scores = `Q*K^T / sqrt(head_dim)`, causal mask (positions `> t` set to `-inf`),
  softmax over keys, then `* V`. Concat heads -> `c_proj`.
- **GELU**: the **tanh approximation** (GPT-2), used in both Python and C++ so
  parity holds:
  `gelu(x) = 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 * x^3) ))`.
  Do **not** use the exact erf-based GELU.
- **Block**: pre-norm residual. `x = x + attn(ln_1(x)); x = x + mlp(ln_2(x))`.
- **Positions**: learned absolute. `h = wte[token] + wpe[pos]`.
- **No dropout at inference** (eval mode).
- Final logits: `ln_f(x) @ wte^T` (weight tying).

## Versioning

`version = 1` is this layout. Any structural change (new field, reordered
tensors, different layout, quantized payload) bumps the version and updates this
doc + both reader/writer in the same commit.
