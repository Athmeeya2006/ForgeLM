// Grouped int4 weight quantization (Phase 4). Symmetric per-group scales,
// dequant-on-the-fly in the matmul. Lossy by design - validated by output
// quality (perplexity / coherence), not bit-parity. Our own code.
//
// Layout for a weight matrix W[out, in] (nn.Linear convention):
//   - the `in` axis of each output row is split into ngroups = in/group blocks
//   - each block has one float32 scale and `group` signed-4-bit codes
//   - codes are packed 2-per-byte: even index -> low nibble, odd -> high nibble
//   - code c in [-7,7] stored as nibble (c+8); dequant w ~= (nibble-8) * scale
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

namespace flm {

struct QuantMatrix {
    int out = 0, in = 0, group = 0, ngroups = 0;
    std::vector<float> scales;    // [out * ngroups]
    std::vector<uint8_t> packed;  // [out * in/2]
    size_t bytes() const { return scales.size() * sizeof(float) + packed.size(); }
};

// Quantize W[out, in] (row-major). Requires in % group == 0 and group even.
QuantMatrix quantize_q4(const float* W, int out, int in, int group);

// y[rows, out] = x[rows, in] @ dequant(q)^T + bias.  Dequant happens inline.
void matmul_q4(float* y, const float* x, const QuantMatrix& q,
               const float* bias, int rows);

// Dequantize a single output row (e.g. an embedding row) into dst[in].
void dequant_row(float* dst, const QuantMatrix& q, int row);

}  // namespace flm
