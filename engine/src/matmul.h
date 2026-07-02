// Core math kernels for the inference engine. Phase 2: scalar reference
// implementations. These define the numerical behavior every later (SIMD /
// fused) kernel must match. Nothing here is borrowed from any inference lib.
#pragma once
#include <cstddef>

namespace flm {

// Dot product of two length-n float vectors (AVX2+FMA when available).
float dot(const float* a, const float* b, int n);

// y = x @ W^T + b
//   x: [rows, in]   (row-major)
//   W: [out, in]    (row-major; each output row is a contiguous dot-product)
//   b: [out] or nullptr
//   y: [rows, out]  (row-major)
// This is the nn.Linear convention: y[r,o] = sum_i x[r,i]*W[o,i] + b[o].
void linear(float* y, const float* x, const float* W, const float* b,
            int rows, int in, int out);

// LayerNorm over the last dimension `dim`, per row. Biased variance (/dim),
// eps inside the sqrt - matches torch.nn.LayerNorm.
//   y[r,c] = (x[r,c]-mean_r)/sqrt(var_r+eps) * w[c] + b[c]
void layernorm(float* y, const float* x, const float* w, const float* b,
               int rows, int dim, float eps);

// RMSNorm over the last dimension `dim`, per row (v2 / Llama-style).
//   y[r,c] = x[r,c] * rsqrt(mean_r(x^2) + eps) * w[c]
// Biased mean (/dim), no mean subtraction, no bias. Matches model.py RMSNorm.
void rmsnorm(float* y, const float* x, const float* w,
             int rows, int dim, float eps);

// In-place GPT-2 tanh-approximation GELU over n elements.
void gelu_tanh(float* x, int n);

// SwiGLU combine, in place on g: g[i] = silu(g[i]) * u[i], over n elements.
// silu(x) = x / (1 + e^-x) - exact sigmoid, matches F.silu.
void silu_mul(float* g, const float* u, int n);

// Numerically-stable softmax over `n` elements, in place (subtract max).
void softmax(float* x, int n);

}  // namespace flm
